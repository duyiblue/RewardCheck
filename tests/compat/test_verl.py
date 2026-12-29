"""verl's own advantage estimators, debug metrics and rollout correction, called on CPU."""

import math
from dataclasses import replace

import pytest

from rewardcheck import gae, grpo, parity

pytestmark = pytest.mark.compat
GROUPS, SIZE, WIDTH = 6, 5, 7


def batch(seed, lone=False):
    """Shuffled samples with one outcome score each, placed on the last response token."""
    import numpy as np
    import torch

    gen = torch.Generator().manual_seed(seed)
    count = GROUPS * SIZE
    scores = torch.rand(count, generator=gen) * 4 - 1
    lengths = torch.randint(1, WIDTH + 1, (count,), generator=gen)
    mask = (torch.arange(WIDTH)[None, :] < lengths[:, None]).float()
    token_rewards = torch.zeros(count, WIDTH)
    token_rewards[torch.arange(count), lengths - 1] = scores
    order = torch.randperm(count, generator=gen)
    uid = np.array([f"uid-{int(i) // SIZE}" for i in order])
    if lone:
        uid[0] = "uid-alone"
    return scores, token_rewards, mask, uid


@pytest.mark.parametrize("name", ["grpo", "grpo_vectorized"])
@pytest.mark.parametrize("normalize", [True, False])
def test_grpo_estimators(name, normalize):
    from verl.trainer.ppo import core_algos

    estimator = core_algos.get_adv_estimator_fn(name)
    scores, token_rewards, mask, uid = batch(1, lone=name == "grpo")
    advantages, _ = estimator(token_rewards, mask, uid, norm_adv_by_std_in_grpo=normalize)
    said = {"scale": "group" if normalize else "none", "eps": 1e-6, "singleton": "raw"}
    common = {"rewards": scores, "mask": mask, "groups": uid, "source": f"verl {name}"}
    report = grpo.check_arrays(advantages=advantages, **common, **said)
    assert report.ok and "30 advantages match" in str(report), report

    first, second = (int((uid == group).nonzero()[0][0]) for group in ("uid-1", "uid-2"))
    swapped = advantages.clone()
    swapped[first] = advantages[second, 0] * mask[first]
    swapped[second] = advantages[first, 0] * mask[second]
    broken = grpo.check_arrays(advantages=swapped, **common, **said)
    assert [f.position for f in broken.findings if f.status == "FAIL"] == sorted(
        [f"group=uid-1 sample={first}", f"group=uid-2 sample={second}"],
        key=lambda position: int(position.rsplit("=", 1)[1]),
    )

    other = "none" if normalize else "group"
    wrong = grpo.check_arrays(advantages=advantages, **common, **{**said, "scale": other})
    assert wrong.status == "FAIL" and f"scale={said['scale']}" in wrong.note, wrong


@pytest.mark.parametrize("name", ["rloo", "rloo_vectorized"])
def test_leave_one_out_estimators(name):
    from verl.trainer.ppo import core_algos

    scores, token_rewards, mask, uid = batch(2)
    advantages, _ = core_algos.get_adv_estimator_fn(name)(token_rewards, mask, uid)
    common = {"rewards": scores, "advantages": advantages, "mask": mask, "groups": uid}
    report = grpo.check_arrays(**common, scale="none", eps=0.0, baseline="leave_one_out")
    assert report.ok, report
    as_mean = grpo.check_arrays(**common, scale="none", eps=0.0)
    assert as_mean.status == "FAIL" and "baseline=leave_one_out" in as_mean.note


def test_token_level_gae_skips_masked_tokens():
    import torch
    from verl.trainer.ppo import core_algos

    gen = torch.Generator().manual_seed(3)
    rows, gamma, lam = 8, 0.99, 0.95
    rewards = torch.rand(rows, WIDTH, generator=gen) - 0.5
    values = torch.rand(rows, WIDTH, generator=gen) - 0.5
    lengths = torch.randint(3, WIDTH + 1, (rows,), generator=gen)
    mask = (torch.arange(WIDTH)[None, :] < lengths[:, None]).float()
    mask[:, 1] = 0.0  # an observation token inside the response
    ends = torch.zeros(rows, WIDTH)
    ends[torch.arange(rows), lengths - 1] = 1.0
    whitened, returns = core_algos.compute_gae_advantage_return(rewards, values, mask, gamma, lam)
    said = {"gamma": gamma, "gae_lambda": lam, "dones": ends, "mask": mask, "time_major": False}
    common = {"rewards": rewards, "values": values, **said, "source": "verl gae"}
    report = gae.check_arrays(returns=returns, **common)
    assert report.ok and f"{int(mask.sum())} coordinates match" in str(report), report
    standardized = gae.check_arrays(advantages=whitened, **common)
    assert standardized.status == "FAIL" and "standardized" in standardized.note
    assert gae.check_arrays(returns=returns, **{**common, "mask": None}).status == "FAIL"
    late = rewards.clone()
    late[5, 2] += 0.25
    edited = gae.check_arrays(returns=returns, **{**common, "rewards": late})
    assert [f.position for f in edited.findings if f.status == "FAIL"] == ["env=5 t=2"]


def test_values_from_an_autocast_critic_and_results_cast_to_half_precision():
    import torch
    from verl.trainer.ppo import core_algos

    gen = torch.Generator().manual_seed(4)
    rows, gamma, lam = 8, 1.0, 0.95
    rewards = torch.rand(rows, WIDTH, generator=gen) - 0.5
    values = (torch.rand(rows, WIDTH, generator=gen) - 0.5).to(torch.bfloat16)
    mask = torch.ones(rows, WIDTH)
    ends = torch.zeros(rows, WIDTH)
    ends[:, -1] = 1.0
    _, returns = core_algos.compute_gae_advantage_return(rewards, values, mask, gamma, lam)
    said = {"gamma": gamma, "gae_lambda": lam, "dones": ends, "mask": mask, "time_major": False}
    common = {"rewards": rewards, "values": values, **said, "source": "verl gae"}
    assert returns.dtype == torch.float32  # torch widens the estimate
    assert gae.check_arrays(returns=returns, **common).ok
    cast = gae.check_arrays(returns=returns.to(torch.bfloat16), **common)
    assert cast.status == "UNKNOWN" and "returns are bfloat16, too coarse" in str(cast), cast


def rollout(seed=5, rows=24, width=64):
    """Scores of a DataProto batch: tokens drawn from the engine's own distribution."""
    import torch
    from verl import DataProto

    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, width, 50, generator=gen) * 2.5
    engine = logits.log_softmax(-1)
    trainer = (logits + 0.02 * torch.randn(logits.shape, generator=gen)).log_softmax(-1)
    ids = torch.multinomial(engine.exp().view(-1, 50), 1, generator=gen).view(rows, width, 1)
    lengths = torch.randint(width // 2, width + 1, (rows,), generator=gen)
    mask = (torch.arange(width)[None, :] < lengths[:, None]).long()
    prompts = torch.randint(1, 50, (rows, 8), generator=gen)
    tensors = {
        "prompts": prompts,
        "responses": ids[..., 0],
        "attention_mask": torch.cat([torch.ones_like(prompts), mask], -1),
        "response_mask": mask,
        "rollout_log_probs": engine.gather(-1, ids)[..., 0] * mask,
        "old_log_probs": trainer.gather(-1, ids)[..., 0] * mask,
    }
    return DataProto.from_dict(tensors=tensors)


EVIDENCE = parity.Evidence("3", "3", "frozen_recompute", True, True)
GATE = parity.Gate(max_p99=0.15, max_tail_rate=0.01)


def test_logprob_capture_agrees_with_the_debug_metrics():
    import torch
    from verl.utils.debug.metrics import calculate_debug_metrics

    batch = rollout()
    result = parity.check(parity.from_verl(batch, evidence=EVIDENCE), gate=GATE)
    assert result.ok, result
    theirs = calculate_debug_metrics(batch)
    whole = result.metrics["all tokens"]
    assert whole.tokens == int(batch.batch["response_mask"].sum())
    assert whole.largest == pytest.approx(theirs["training/rollout_logprobs_diff_max"], rel=1e-4)

    # The engine stores the best token's score for every fifth first token.
    batch.batch["rollout_log_probs"][::5, 0] = -0.01
    late = batch.batch["old_log_probs"][::5, 0]
    expected = [i for i, x in zip(range(0, len(batch), 5), late, strict=True) if x < -0.8]
    broken = parity.check(parity.from_verl(batch, evidence=EVIDENCE), gate=GATE)
    assert broken.status == "FAIL" and set(broken.first.values()) == {0}, broken
    assert sorted(map(int, broken.first)) == expected

    # Bypass mode hands the engine's scores to the loss. Its metrics are perfect and say nothing.
    batch.batch["old_log_probs"] = batch.batch["rollout_log_probs"].clone()
    assert calculate_debug_metrics(batch)["training/rollout_logprobs_mismatch_count"] == 0
    copy = replace(EVIDENCE, source="bypass_copy")
    assert parity.check(parity.from_verl(batch, evidence=copy), gate=GATE).status == "UNKNOWN"
    unaware = parity.check(parity.from_verl(batch, evidence=EVIDENCE), gate=GATE)
    assert unaware.status == "UNKNOWN" and "bit" in str(unaware), unaware
    assert torch.equal(batch.batch["old_log_probs"], batch.batch["rollout_log_probs"])


@pytest.mark.parametrize(
    "config, rule",
    [
        ({"rollout_is": "token", "rollout_is_threshold": 1.02}, {"cap": 1.02}),
        ({"rollout_is": "token", "rollout_is_threshold": "0.97_1.05"}, {"cap": (0.97, 1.05)}),
        # token_k1 bounds log(rollout / trainer) using the original thresholds.
        (
            {
                "rollout_is": "token",
                "rollout_is_threshold": 2.0,
                "rollout_rs": "token_k1",
                "rollout_rs_threshold": "0.95_1.04",
            },
            {"cap": 2.0, "inverse_keep": (0.95, 1.04)},
        ),
        (
            {"rollout_is": None, "rollout_rs": "token_k1", "rollout_rs_threshold": "0.95_1.04"},
            {"inverse_keep": (0.95, 1.04)},
        ),
    ],
)
def test_rollout_correction(config, rule):
    from verl.trainer.config.algorithm import RolloutCorrectionConfig
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

    batch = rollout(6)
    before = batch.batch["response_mask"].clone()
    batch, _ = compute_rollout_correction_and_add_to_batch(batch, RolloutCorrectionConfig(**config))
    weights, mask = batch.batch.get("rollout_is_weights", None), batch.batch["response_mask"]
    late = parity.from_verl(batch, evidence=EVIDENCE)
    if weights is not None:
        assert late.problems, "the mask was rewritten"
    else:  # a job that only rejects leaves nothing but the holes in its mask
        said = parity.check(late, gate=GATE)
        assert said.ok and "and the verdict holds with them" in said.note, said
    case = parity.from_verl(batch, evidence=EVIDENCE, mask=before)
    report = parity.check_correction(case, weights=weights, mask=mask, **rule)
    assert report.ok, report

    assert mask[4, 7], "pick a token that survives rejection"
    if weights is None:
        mask[4, 7] = 0
    else:
        weights[4, 7] = weights[4, 7] + 0.5
    edited = parity.check_correction(case, weights=weights, mask=mask, **rule)
    assert [f.position for f in edited.findings] == ["sample=4 response_token=7"], edited


def test_a_fault_that_the_rejection_hides_does_not_pass():
    """verl drops the tokens that disagree and writes the mask back, so what is left looks sound."""
    import torch
    from verl.trainer.config.algorithm import RolloutCorrectionConfig
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

    batch = rollout(7)
    wrong = torch.rand(batch.batch["old_log_probs"].shape, generator=torch.Generator()) < 0.2
    batch.batch["old_log_probs"] -= 1.5 * wrong * batch.batch["response_mask"]
    assert parity.check(parity.from_verl(batch, evidence=EVIDENCE), gate=GATE).status == "FAIL"
    rule = RolloutCorrectionConfig(
        rollout_is=None, rollout_rs="token_k1", rollout_rs_threshold="0.9_1.1"
    )
    batch, _ = compute_rollout_correction_and_add_to_batch(batch, rule)
    after = parity.check(parity.from_verl(batch, evidence=EVIDENCE), gate=GATE)
    assert after.metrics["all tokens"].largest < 0.11
    assert after.status == "UNKNOWN" and "pass the mask from before it" in str(after), after


@pytest.mark.parametrize(
    "precision, upper", [("float32", 2.0), ("float64", 2.0), ("float32", 1.02)]
)
@pytest.mark.parametrize("rule", ["cap", "keep"])
def test_rollout_correction_at_inclusive_thresholds(precision, upper, rule):
    """IcePop compares exp(gap) to the bounds. token_k1 compares the log values."""
    import torch
    from verl import DataProto
    from verl.trainer.config.algorithm import RolloutCorrectionConfig
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

    dtype = getattr(torch, precision)
    z = torch.tensor(math.log(upper), dtype=dtype)
    outside = torch.nextafter(z, torch.full_like(z, math.inf))
    gaps = torch.stack([-outside, -z, z, outside, z - z])[None, :]
    a, c = -gaps.clamp_min(0), gaps.clamp_max(0)
    case = parity.from_arrays(rollout=a, actor=c)
    tensors = {"old_log_probs": c, "rollout_log_probs": a, "response_mask": torch.ones_like(c)}
    if rule == "cap":
        config = RolloutCorrectionConfig(rollout_is="token", rollout_is_threshold=f"0.5_{upper}")
    else:
        config = RolloutCorrectionConfig(
            rollout_is=None, rollout_rs="token_k1", rollout_rs_threshold=f"{1 / upper}_2"
        )
    batch, _ = compute_rollout_correction_and_add_to_batch(
        DataProto.from_dict(tensors=tensors), config
    )
    weights, mask = batch.batch.get("rollout_is_weights", None), batch.batch["response_mask"]
    selected = weights if rule == "cap" else mask
    assert selected[0, 1] and selected[0, 2]  # on the two boundaries when upper is 2
    if upper == 1.02:
        # One float32 step above log(1.02) still rounds to 1.02 in the exp domain.
        assert bool(selected[0, 3]) == (rule == "cap")
        ratio_mask = (gaps.exp() >= 0.5) & (gaps.exp() <= upper)
        direct = {"keep": (0.5, upper), "precision": precision}
        assert parity.check_correction(case, mask=ratio_mask, **direct).ok
        if rule == "keep":
            assert parity.check_correction(case, mask=mask, **direct).status == "FAIL"
    bounds = {"cap": (0.5, upper)} if rule == "cap" else {"inverse_keep": (1 / upper, 2.0)}
    args = {"mask": mask, "weights": weights, "precision": precision, **bounds}
    report = parity.check_correction(case, **args)
    assert report.ok, report
    selected[0, 2] = 0
    changed = parity.check_correction(case, **args)
    assert changed.status == "FAIL"
    assert [f.position for f in changed.findings] == ["sample=0 response_token=2"]


def test_token_k1_at_a_float64_threshold_that_changes_on_inversion():
    import torch
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_rejection_mask

    low, high = 0.95, 1.04
    a = torch.tensor([[math.log(low), 0.0]], dtype=torch.float64)
    c = torch.tensor([[0.0, -math.log(high)]], dtype=torch.float64)
    mask, _ = compute_rollout_rejection_mask(c - a, torch.ones_like(c), "token_k1", f"{low}_{high}")
    assert mask.tolist() == [[1.0, 1.0]]
    case = parity.from_arrays(rollout=a, actor=c)
    report = parity.check_correction(case, mask=mask, inverse_keep=(low, high), precision="float64")
    assert report.ok, report
