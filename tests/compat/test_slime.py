"""The two files of slime's --dump-details, written by slime's own conversion, split and dump code."""

import os
from types import SimpleNamespace

import pytest

from rewardcheck import parity

pytestmark = pytest.mark.compat
GATE = parity.Gate(max_p99=0.15, max_tail_rate=0.01)
ARGS = SimpleNamespace(
    custom_reward_post_process_path=None,
    custom_convert_samples_to_train_data_path=None,
    rollout_data_transport="object-store",
    advantage_estimator="grpo",
    rewards_normalization=True,
    grpo_std_normalization=True,
    reward_key=None,
    n_samples_per_prompt=4,
    rollout_batch_size=4,
    use_dynamic_batch_size=False,
    micro_batch_size=2,
    max_tokens_per_gpu=None,
    balance_data=False,
    balance_by_flops=False,
    num_experts=8,
    num_layers=3,
    moe_router_topk=2,
    use_rollout_routing_replay=False,
)


@pytest.fixture(autouse=True)
def upstream(monkeypatch):
    monkeypatch.syspath_prepend(os.environ["SLIME_DIR"])


def rollout(drop=(), size=None):
    """16 samples in slime's own type, tokens drawn from the engine's distribution."""
    import torch
    from slime.utils.types import Sample

    gen = torch.Generator().manual_seed(0)
    samples, actor = [], []
    for i in range(16):
        count = size or int(torch.randint(20, 41, (1,), generator=gen))
        logits = torch.randn(count, 50, generator=gen) * 2.5
        engine = logits.log_softmax(-1)
        trainer = (logits + 0.02 * torch.randn(logits.shape, generator=gen)).log_softmax(-1)
        ids = torch.multinomial(engine.exp(), 1, generator=gen)
        prompt = torch.randint(1, 50, (5 + i // 4,), generator=gen).tolist()
        shape = (len(prompt) + count - 1, 3, 2)
        sample = Sample(
            group_index=i // 4,
            index=100 + i,
            tokens=prompt + ids[:, 0].tolist(),
            response_length=count,
            reward=float(i % 3),
            weight_versions=["7"],
            rollout_log_probs=engine.gather(-1, ids)[:, 0].tolist(),
            rollout_routed_experts=torch.randint(1, 8, shape, generator=gen, dtype=torch.uint8),
            status=Sample.Status.COMPLETED,
        )
        if i in drop:
            sample.remove_sample, sample.rollout_routed_experts = True, None
        samples.append(sample)
        actor.append(trainer.gather(-1, ids)[:, 0])
    return samples, actor


def dump(folder, samples, actor, per_step=16, edit=None):
    """Everything slime does between generation and the two files, on two DP ranks."""
    import torch
    from slime.data import batch_builder
    from slime.observability import rollout_data_utils, train_data_utils

    template = str(folder / "rollout_{rollout_id}.pt")
    rollout_data_utils.save_debug_rollout_data(template, samples, rollout_id=0, evaluation=False)
    builder = batch_builder.BatchBuilder(SimpleNamespace(**vars(ARGS), global_batch_size=per_step))
    builder.train_parallel_config = {
        "dp_size": 2,
        "cp_size": 1,
        "vpp_size": 1,
        "microbatch_group_size_per_vp_stage": 1,
    }
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(batch_builder.ray, "put", lambda value: value)  # no cluster needed
        ranks = [box.inner for box in builder.split_by_dp(builder.convert(samples))]
    shards = []
    for rank, data in enumerate(ranks):
        data["log_probs"] = [actor[i] for i in data["partition"]]
        # The trainer reads the lengths of its own samples, the manager sends all of them.
        data["total_lengths"] = [data["total_lengths"][i] for i in data["partition"]]
        if edit:
            edit(rank, data)
        full = train_data_utils.restore_context_parallel_fields_to_cpu(
            data, lambda x, total, response: x, keep_restored=True
        )
        shards.append({"rank": rank, "data_parallel_rank": rank, "rollout_data": full})
    payload = train_data_utils._build_dump_payload(shards, rollout_id=0, writer_rank=0)
    torch.save(payload, folder / "train_0.pt")
    return [torch.load(folder / f"{k}_0.pt", weights_only=True) for k in ("rollout", "train")]


SAID = parity.Evidence(actor_revision="7", raw_t1_unfiltered=True)


def test_both_dumps_pair_up_and_complete_the_evidence(tmp_path):
    samples, actor = rollout(drop=(5,))
    case = parity.from_slime(*dump(tmp_path, samples, actor), evidence=SAID)
    evidence = case.evidence
    assert (evidence.rollout_revision, evidence.inputs_matched) == ("7", True)
    assert evidence.source == "pre_update_forward" and evidence.routes
    assert not case.problems and [row.key for row in case.rows] == [str(i) for i in range(16)]
    result = parity.check(case, gate=GATE)
    assert result.ok and result.metrics["all tokens"].tokens == sum(
        s.response_length for i, s in enumerate(samples) if i != 5
    ), result


def test_stored_responses_replayed_to_the_trainer_are_the_same_case(tmp_path):
    from slime.observability.rollout_data_utils import load_debug_rollout_data

    samples, actor = rollout(drop=(5,))
    first, again = tmp_path / "first", tmp_path / "again"
    first.mkdir()
    again.mkdir()
    was = parity.from_slime(*dump(first, samples, actor), evidence=SAID)
    # What --load-debug-rollout-data does with the file --dump-details wrote.
    stored = load_debug_rollout_data(str(first / "rollout_{rollout_id}.pt"), rollout_id=0)
    moved = [scores - 1.5 * (i % 3 == 0) for i, scores in enumerate(actor)]
    now = parity.from_slime(*dump(again, stored, moved), evidence=SAID)
    assert not now.problems and now.evidence == was.evidence and now.evidence.routes
    for one, two in zip(was.rows, now.rows, strict=True):
        assert (one.key, one.tokens, one.context) == (two.key, two.tokens, two.context)
        assert (one.mask, one.rollout) == (two.mask, two.rollout)
    assert parity.check(was, gate=GATE).ok and parity.check(now, gate=GATE).status == "FAIL"


def test_defects_between_the_two_dumps(tmp_path):
    samples, actor = rollout()

    def shift(rank, data):
        if rank == 0:
            data["tokens"][1] = data["tokens"][1].roll(1)

    def unmask(rank, data):
        if rank == 1:
            data["loss_masks"][0][3] = 0

    for name, edit, said in (
        ("shift", shift, "hold different tokens from here on"),
        ("unmask", unmask, "the loss mask changed on the way to training"),
    ):
        folder = tmp_path / name
        folder.mkdir()
        case = parity.from_slime(*dump(folder, samples, actor, edit=edit), evidence=SAID)
        result = parity.check(case, gate=GATE)
        assert result.next_probe == "fix_first_input_divergence" and said in str(result), result


def test_scores_gathered_in_the_wrong_order(tmp_path):
    samples, actor = rollout(size=30)  # slime itself refuses scores of the wrong length

    def swap(rank, data):
        if rank == 1:
            scores = data["log_probs"]
            scores[0], scores[2] = scores[2], scores[0]

    case = parity.from_slime(*dump(tmp_path, samples, actor, edit=swap), evidence=SAID)
    result = parity.check(case, gate=GATE)
    assert result.next_probe == "fix_token_or_row_alignment", result


def test_scores_from_a_later_step_are_not_taken_for_the_old_policy(tmp_path):
    case = parity.from_slime(*dump(tmp_path, *rollout(), per_step=8), evidence=SAID)
    assert case.evidence.source == "unknown"
    result = parity.check(case, gate=GATE)
    assert result.status == "UNKNOWN" and result.next_probe == "collect_frozen_recompute", result
