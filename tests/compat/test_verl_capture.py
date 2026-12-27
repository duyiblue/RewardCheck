"""patches/verl-capture.patch on verl's main branch, with its real batch, config and unpadding."""

import ast
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from rewardcheck import parity

pytestmark = pytest.mark.compat
PATCH = Path(__file__).parents[2] / "patches" / "verl-capture.patch"
SCRIPT = "scripts/rollout_logprob_diff.py"
GATE = parity.Gate(max_p99=0.15, max_tail_rate=0.01)


@pytest.fixture(scope="module")
def upstream(tmp_path_factory):
    """The functions the patch adds, with the imports they need and none of the cluster setup."""
    source, home = Path(os.environ["VERL_DIR"]), tmp_path_factory.mktemp("patched")
    (home / "scripts").mkdir()
    shutil.copy(source / SCRIPT, home / SCRIPT)
    subprocess.run(["git", "apply", str(PATCH)], cwd=home, check=True)
    tree = ast.parse((home / SCRIPT).read_text())
    added = [n for n in tree.body if getattr(n, "name", "") in ("flat_options", "save_capture")]
    used = {n.id for part in added for n in ast.walk(part) if isinstance(n, ast.Name)}
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    wanted = [n for n in imports if used & {alias.asname or alias.name for alias in n.names}]
    (home / "capture.py").write_text(ast.unparse(ast.Module([*wanted, *added], [])))
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(source)
        from hydra import compose, initialize_config_dir

        spec = importlib.util.spec_from_file_location("capture", home / "capture.py")
        capture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(capture)
        config_dir = str(source / "verl" / "trainer" / "config")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            options = ["model_engine=megatron", "actor_rollout_ref.rollout.name=sglang"]
            options += ["actor_rollout_ref.rollout.n=2", "actor_rollout_ref.rollout.top_k=-1"]
            config = compose(config_name="ppo_trainer", overrides=options)
        yield capture.save_capture, config, capture.DataProto


def batch(DataProto, rows=16, width=40, wide=12, version=0):
    import numpy as np
    import torch

    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(rows, width, 50, generator=gen) * 2.5
    engine = logits.log_softmax(-1)
    trainer = (logits + 0.02 * torch.randn(logits.shape, generator=gen)).log_softmax(-1)
    ids = torch.multinomial(engine.exp().view(-1, 50), 1, generator=gen).view(rows, width, 1)
    lengths = torch.randint(width // 2, width + 1, (rows, 1), generator=gen)
    starts = torch.randint(0, wide // 2, (rows, 1), generator=gen)
    left = (torch.arange(wide)[None] >= starts).long()
    right = (torch.arange(width)[None] < lengths).long()
    prompts = torch.randint(1, 50, (rows, wide), generator=gen) * left
    seen = torch.cat([left, right], -1)
    responses = ids[..., 0] * right
    last = seen.cumsum(-1) == seen.sum(-1, keepdim=True)
    experts = torch.randint(1, 8, (rows, wide + width, 3, 2), generator=gen, dtype=torch.int16)
    tensors = {
        "prompts": prompts,
        "responses": responses,
        "input_ids": torch.cat([prompts, responses], -1),
        "attention_mask": seen,
        "position_ids": (seen.cumsum(-1) - 1).clamp(min=0),
        "response_mask": right,
        "rollout_log_probs": engine.gather(-1, ids)[..., 0] * right,
        "old_log_probs": trainer.gather(-1, ids)[..., 0] * right,
        "routed_experts": experts * (seen.bool() & ~last)[..., None, None],
    }
    stamp = np.empty(rows, dtype=object)
    stamp[:] = version
    steps = {"min_global_steps": stamp, "max_global_steps": stamp.copy()}
    return DataProto.from_dict(tensors=tensors, non_tensors=steps)


def test_the_capture_reads_back_as_the_batch_it_came_from(upstream, tmp_path):
    save, config, DataProto = upstream
    data = batch(DataProto)
    save(data, config, 0, str(tmp_path))
    case = parity.load(tmp_path)
    direct = parity.from_verl(data, keys=[f"s{i}" for i in range(16)], evidence=case.evidence)
    for ours, theirs in zip(case.rows, direct.rows, strict=True):
        size = len(ours.mask)
        assert (ours.tokens, ours.context) == (theirs.tokens[:size], theirs.context)
        assert ours.rollout == theirs.rollout[:size] and ours.actor == theirs.actor[:size]
        assert not any(theirs.mask[size:])
    evidence = case.evidence
    assert (evidence.rollout_revision, evidence.actor_revision) == ("0", "0")
    assert evidence.inputs_matched is True and evidence.raw_t1_unfiltered is True
    assert evidence.routes and evidence.routes == parity.from_verl(data).evidence.routes
    result = parity.check(case, gate=GATE)
    assert result.ok, result
    shared = (tmp_path / "manifest.json").read_text()
    assert '"context": [' not in shared and '"tokens"' not in shared


def test_what_the_capture_cannot_vouch_for_stays_open(upstream, tmp_path):
    save, config, DataProto = upstream
    save(batch(DataProto, version=None), config, 0, str(tmp_path / "unstamped"))
    save(batch(DataProto, version=3), config, 4, str(tmp_path / "behind"))
    hole = batch(DataProto)
    hole.batch["routed_experts"][2, 14] = 0
    save(hole, config, 0, str(tmp_path / "hole"))
    open_ends = {
        name: parity.check(parity.load(tmp_path / name), gate=GATE)
        for name in ("unstamped", "behind", "hole")
    }
    assert open_ends["unstamped"].next_probe == "record_weight_revisions"
    assert "sampled with weights 3, the trainer scored with 4" in str(open_ends["behind"])
    assert open_ends["hole"].ok and parity.load(tmp_path / "hole").evidence.routes is None


def test_the_plan_reads_the_options_verl_resolved(upstream, tmp_path):
    save, config, DataProto = upstream
    data = batch(DataProto)
    data.batch["old_log_probs"][:, 5:20:3] -= 1.5
    save(data, config, 0, str(tmp_path))
    case = parity.load(tmp_path)
    todo = parity.plan(case, parity.check(case, gate=GATE), allow=["r3"])
    assert todo.recipe == (
        "actor_rollout_ref.rollout.enable_rollout_routing_replay=True",
        "actor_rollout_ref.actor.megatron.router_replay.mode=R3",
    ), todo.notes


def test_a_temperature_both_sides_divide_by_is_declared(upstream, tmp_path):
    from omegaconf import open_dict

    save, config, DataProto = upstream
    rollout = config.actor_rollout_ref.rollout
    with open_dict(config):
        for name, temperature, top_p in (("warm", 0.7, 1.0), ("cut", 1.0, 0.9)):
            rollout.temperature, rollout.top_p = temperature, top_p
            save(batch(DataProto), config, 0, str(tmp_path / name))
        rollout.temperature, rollout.top_p = 1.0, 1.0
    warm = parity.check(parity.load(tmp_path / "warm"), gate=GATE)
    assert warm.ok and "both after temperature=0.7" in warm.boundary, warm
    # vLLM renormalizes what top-p leaves and the actor does not, so nothing is declared.
    cut = parity.check(parity.load(tmp_path / "cut"), gate=GATE)
    assert cut.status == "UNKNOWN" and cut.next_probe == "recapture_raw_scores_at_temperature_1"


def test_the_nested_batch_of_the_transfer_queue_needs_no_padding(upstream):
    """verl's trainers keep one jagged row per sample, padding only appears for their metrics."""
    import torch
    from tensordict import TensorDict

    *_, DataProto = upstream
    data = batch(DataProto)
    names = {"prompts": 0, "responses": 1, "response_mask": 1}
    names |= {"rollout_log_probs": 1, "old_log_probs": 1}
    kept = data.batch["attention_mask"].bool().split([12, 40], dim=-1)
    rows = {
        name: torch.nested.as_nested_tensor(
            [row[seen] for row, seen in zip(data.batch[name], kept[side], strict=True)],
            layout=torch.jagged,
        )
        for name, side in names.items()
    }
    rows["routed_experts"] = torch.nested.as_nested_tensor(
        [
            x[seen.bool()]
            for x, seen in zip(
                data.batch["routed_experts"], data.batch["attention_mask"], strict=True
            )
        ],
        layout=torch.jagged,
    )
    steps = {"rollout_revision": "0", "actor_revision": "0", "source": "frozen_recompute"}
    evidence = parity.Evidence(**steps, inputs_matched=True, raw_t1_unfiltered=True)
    jagged = parity.from_verl(TensorDict(rows, batch_size=[16]), evidence=evidence)
    padded = parity.from_verl(data, evidence=evidence)
    assert [row.context for row in jagged.rows] == [row.context for row in padded.rows]
    one, two = parity.check(jagged, gate=GATE), parity.check(padded, gate=GATE)
    assert one.ok and one.metrics == two.metrics
    assert jagged.evidence.routes and jagged.evidence.routes == padded.evidence.routes
