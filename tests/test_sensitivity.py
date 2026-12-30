"""Counterfactuals on one fixed rollout. The reference sums TD residuals forward."""

import math
from dataclasses import FrozenInstanceError

import pytest

from rewardcheck import gae, sensitivity
from rewardcheck.terms import check_arrays as check_terms


def example(**replace):
    data = {
        "terms": {"bonus": [4, -3, 0, 1], "base": [-1, 1, 1, 0]},
        "rewards": [3, -2, 1, 1], "values": [0] * 4, "advantages": [3, -2, 1, 1],
        "dones": [True] * 4, "gamma": 1, "gae_lambda": 1,
    }  # fmt: skip
    return sensitivity.check_arrays(**(data | replace))


def test_signed_delta_and_flips_are_immutable_and_exclude_ties():
    report = example()
    assert report.ok and "fixed" in report.boundary
    bonus = report.metrics["bonus"]
    assert bonus.delta == ((4,), (-3,), (0,), (1,))
    assert bonus.rms == pytest.approx(math.sqrt(26 / 4))
    assert (bonus.resolved, bonus.valid, bonus.flips) == (3, 4, 2)
    assert "bonus  RMS ΔA 2.54951  resolved 3/4  flips 2" in str(report)
    assert report.metrics["base"].flips == 0
    with pytest.raises(TypeError):
        report.metrics["other"] = bonus
    with pytest.raises(FrozenInstanceError):
        bonus.flips = 0
    with pytest.raises(TypeError):
        bonus.delta[0][0] = 10


class Array:
    def __init__(self, data):
        self.data = data

    def tolist(self):
        return self.data


@pytest.mark.parametrize("mode", ["cut", "bootstrap", "zero"])
@pytest.mark.parametrize("returns", [False, True])
@pytest.mark.parametrize("time_major", [False, True])
def test_removal_matches_recomputing_gae_across_masks_and_resets(mode, returns, time_major):
    gamma, lam = 0.91, 0.75
    visible = [[1, 0], [0, 1], [1, 1], [1, 1], [1, 0], [0, 1], [1, 0]]
    end = [[0, 0], [0, 0], [0, 1], [0, 0], [1, 0], [0, 0], [0, 0]]
    cut = [[0, 0], [0, 0], [1, 0], [0, 1], [0, 0], [0, 0], [0, 0]]
    steps, envs = range(len(visible)), range(2)

    def grid(f):
        return [[f(t, e) if visible[t][e] else math.nan for e in envs] for t in steps]

    def array(rows):
        rows = rows if time_major else zip(*rows, strict=True)
        return Array([[[x] for x in row] for row in rows])

    terms = {"move": grid(lambda t, e: t + e + 1), "cost": grid(lambda t, e: -t / 2 - 1)}
    values = grid(lambda t, e: 3 - t + e)
    next_values = grid(lambda t, e: (t + 2) * (e + 1))

    def reward(exclude):
        return grid(lambda t, e: sum(v[t][e] for k, v in terms.items() if k != exclude))

    def target(r, start, e):
        total, factor = 0, 1
        for t in range(start, len(visible)):
            if not visible[t][e]:
                continue
            if cut[t][e] and mode == "zero":
                break
            boot = not end[t][e] and (not cut[t][e] or mode == "bootstrap")
            total += factor * (r[t][e] - values[t][e] + boot * gamma * next_values[t][e])
            if cut[t][e] or end[t][e]:
                break
            factor *= gamma * lam
        return total + (values[start][e] if returns else 0)

    rewards = reward(None)
    stored = grid(lambda t, e: target(rewards, t, e))
    result = sensitivity.check_arrays(
        terms={name: array(term) for name, term in terms.items()},
        rewards=array(rewards), values=array(values), next_values=array(next_values),
        terminated=array(end), truncated=array(cut), truncation=mode, time_major=time_major,
        mask=array(visible), gamma=Array(gamma), gae_lambda=Array(lam),
        **{"returns" if returns else "advantages": array(stored)},
    )  # fmt: skip
    assert result.ok, result
    for name, metric in result.metrics.items():
        removed, changes = reward(name), []
        for t in steps:
            for e in envs:
                if not visible[t][e]:
                    assert metric.delta[t][e] is None
                    continue
                difference = stored[t][e] - target(removed, t, e)
                assert metric.delta[t][e] == pytest.approx(difference)
                changes.append(difference)
        assert metric.valid == len(changes)
        assert metric.rms == pytest.approx(math.hypot(*changes) / math.sqrt(len(changes)))


@pytest.mark.parametrize("gamma,lam", [(0, 1), (1, 0), (1, 1), (0.75, 0.25)])
def test_episode_starts_and_dones_have_identical_credit_at_terminal_and_open_ends(gamma, lam):
    factor = gamma * lam
    data = {
        "terms": {"award": [0, 2, 0, 3]}, "rewards": [0, 2, 0, 3], "values": [0] * 4,
        "advantages": [factor * 2, 2, factor * (3 + gamma), 3 + gamma],
        "gamma": gamma, "gae_lambda": lam, "last_values": 1,
    }  # fmt: skip
    done = sensitivity.check_arrays(**data, dones=[0, 1, 0, 0])
    starts = sensitivity.check_arrays(**data, episode_starts=[0, 0, 1, 0], last_dones=[0])
    assert done.ok and starts.ok and done.metrics == starts.metrics
    assert done.metrics["award"].delta == ((factor * 2,), (2,), (factor * 3,), (3,))


def test_removing_a_bonus_below_resolution_does_not_imply_a_sign_change():
    tiny = gae.ATOL / 10
    result = sensitivity.check_arrays(
        terms={"plus": [tiny], "minus": [-tiny / 2]}, rewards=[tiny / 2],
        values=[0], returns=[tiny / 2], dones=[1], gamma=1, gae_lambda=1,
    )  # fmt: skip
    assert result.ok, result
    term = result.metrics["plus"]
    assert term.rms == tiny and (term.resolved, term.flips) == (0, 0)


def test_resolution_follows_the_same_discounted_path_as_the_removed_term():
    result = sensitivity.check_arrays(
        terms={"plus": [0, 0, 0, 5e-5], "minus": [0, 0, 0, -2.5e-5]},
        rewards=[0, 0, 0, 2.5e-5], values=[0] * 4, advantages=[2.5e-5] * 4,
        dones=[0, 0, 0, 1], gamma=1, gae_lambda=1,
    )  # fmt: skip
    assert result.ok, result
    plus = result.metrics["plus"]
    assert plus.resolved == 4 and plus.flips == 2
    assert result.metrics["minus"].resolved == 2


def test_summing_in_double_precision_does_not_make_the_critic_more_precise():
    result = sensitivity.check_arrays(
        terms={"small": [0.0002], "rest": [0.9998]}, rewards=[1],
        values=[1000], last_values=999.0001, advantages=[0.0001],
        dones=[0], gamma=1, gae_lambda=1, precision="float64",
    )  # fmt: skip
    assert result.ok, result
    small = result.metrics["small"]
    assert small.rms == 0.0002 and small.resolved == small.flips == 0


def test_the_same_tensor_snapshot_is_used_for_both_checks_and_removal():
    class Once(Array):
        def tolist(self):
            assert self.data is not None
            out, self.data = self.data, None
            return out

    result = example(
        terms={"reward": Once([3, -2, 1, 1]), "absent": Once([0] * 4)},
        rewards=Once([3, -2, 1, 1]),
        advantages=Once([3, -2, 1, 1]),
        mask=Once([0, 1, 1, 0]),
    )
    assert result.ok, result
    off = result.metrics["absent"]
    assert off.rms == off.resolved == off.flips == 0 and off.valid == 2
    assert result.metrics["reward"].delta == ((None,), (-2,), (1,), (None,))


@pytest.mark.parametrize("field", ["rewards", "advantages", "terms"])
def test_capturing_arrays_does_not_hide_half_precision(field):
    coarse = Array([3, -2, 1, 1])
    coarse.dtype = "float16"
    result = example(**{field: {"reward": coarse} if field == "terms" else coarse})
    assert result.status == "UNKNOWN" and not result.metrics and "float16" in str(result)


@pytest.mark.sb3
@pytest.mark.parametrize("precision", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("target", ["advantages", "returns"])
def test_rounding_the_reward_does_not_invent_a_gae_failure(precision, target):
    import numpy as np
    import torch

    # Compute targets from the original rewards. Only the logged rewards were cast.
    raw = np.array([0.1, -0.1], dtype=np.float32)
    logged = (
        torch.tensor(raw, dtype=torch.bfloat16)
        if precision == "bfloat16"
        else raw.astype(precision)
    )
    data = {
        "terms": {"earned": raw}, "rewards": logged, "values": [0.25, 0.25],
        "dones": [1, 1], "gamma": 0.99, "gae_lambda": 0.95,
    }  # fmt: skip
    stored = raw.copy() if target == "returns" else raw - 0.25
    clean = sensitivity.check_arrays(**data, **{target: stored})
    assert clean.status == ("PASS" if precision == "float32" else "UNKNOWN"), clean
    assert bool(clean.metrics) == clean.ok
    stored[1] += 1
    broken = sensitivity.check_arrays(**data, **{target: stored})
    assert broken.status == "FAIL" and not broken.metrics
    assert [f.position for f in broken.findings if f.status == "FAIL"] == ["env=0 t=1"]


@pytest.mark.sb3
@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_power_of_two_reward_rounding_is_asymmetric_for_both_signs(precision):
    import torch

    dtype = getattr(torch, precision)
    # Just below 1 the representable numbers are twice as close as just above 1.
    shift = 0.375 * torch.finfo(dtype).eps
    raw = torch.tensor([1 + shift, 1 - shift, -1 - shift, -1 + shift])
    recorded = torch.tensor([1, 1, -1, -1], dtype=dtype)
    assert (raw.to(dtype) != recorded).tolist() == [False, True, False, True]
    result = sensitivity.check_arrays(
        terms={"earned": raw}, rewards=recorded, values=[0] * 4, advantages=raw,
        dones=[1] * 4, gamma=1, gae_lambda=1,
    )  # fmt: skip
    failures = [f.position for f in result.findings if f.status == "FAIL"]
    assert failures == ["env=0 t=1", "env=0 t=3"], result


@pytest.mark.sb3
def test_reward_precision_follows_each_visible_cell_in_a_mixed_capture():
    import torch

    half = torch.tensor(0.1, dtype=torch.float16)
    coarse = torch.tensor(0.1, dtype=torch.bfloat16)
    single = torch.tensor(0.1, dtype=torch.float32)
    # The first environment skips a masked hole. The only real error is smaller
    # than the bfloat16 rounding allowance but was recorded in float32.
    result = sensitivity.check_arrays(
        terms={"earned": [[0.1] * 3, [0.1] * 3]}, rewards=[[half, math.nan, coarse], [single] * 3],
        values=[[0] * 3] * 2, advantages=[[0.2, math.nan, 0.1], [0.1, 0.1002, 99]],
        dones=[[0, 0, 1], [1, 1, 0]], mask=[[1, 0, 1], [1, 1, 0]], time_major=False,
        gamma=1, gae_lambda=1,
    )  # fmt: skip
    assert result.status == "FAIL" and not result.metrics
    assert [f.position for f in result.findings if f.status == "FAIL"] == ["env=1 t=1"], result


@pytest.mark.parametrize(
    "edit,status",
    [
        ({"advantages": [0, 0, 0, 0]}, "FAIL"),
        ({"terms": {"bonus": [4, -3, 0, 1]}}, "FAIL"),
        ({"terms": {"bonus": [4, -3, 0, math.inf]}}, "FAIL"),
        ({"terms": {"bonus": [1, 2]}}, "UNKNOWN"),
        ({"terms": {}}, "UNKNOWN"),
        ({"terms": None}, "UNKNOWN"),
        ({"values": None}, "UNKNOWN"),
        ({"rewards": None}, "UNKNOWN"),
        ({"gamma": None}, "UNKNOWN"),
        ({"advantages": None}, "UNKNOWN"),
        ({"returns": [3, -2, 1, 1]}, "UNKNOWN"),
        ({"mask": [0, 0, 0, 0]}, "UNKNOWN"),
        ({"dones": [1, 1, 1, 0]}, "UNKNOWN"),
        ({"gamma": -1}, "UNKNOWN"),
        ({"complete": False}, "UNKNOWN"),
        ({"expected_terms": ["base", "bonus", "missing"]}, "UNKNOWN"),
        ({"resolution": 1e-15}, "UNKNOWN"),
        ({"precision": "float16"}, "UNKNOWN"),
        ({"additive": False}, "UNKNOWN"),
        ({"raw": False}, "UNKNOWN"),
    ],
)
def test_both_checks_and_the_counterfactual_assumptions_are_required(edit, status):
    result = example(**edit)
    assert result.status == status and not result.metrics, result


def test_copying_for_removal_does_not_make_a_reused_total_independent():
    reward = [3, -2, 1, 1]
    report = example(rewards=reward, terms={"only": reward})
    assert report.status == "UNKNOWN" and not report.metrics


@pytest.mark.sb3
@pytest.mark.parametrize("where", ["terms", "rewards", "values", "advantages", "dones"])
def test_vectors_nested_in_an_object_array_use_one_layout_throughout(where):
    import numpy as np

    rows = [[2, 3], [1, 4]]
    inputs = {
        "terms": {"bonus": [r[:] for r in rows]}, "rewards": rows, "values": [[0, 0], [0, 0]],
        "advantages": rows, "dones": [[1, 1], [1, 1]], "gamma": 1, "gae_lambda": 1,
    }  # fmt: skip
    vectors = np.empty(2, dtype=object)
    vectors[:] = [np.array(r) for r in (rows if where == "terms" else inputs[where])]
    inputs[where] = {"bonus": vectors} if where == "terms" else vectors
    good = sensitivity.check_arrays(**inputs)
    assert good.ok and good.metrics["bonus"].delta == ((2, 3), (1, 4))
    vectors[1] = np.array([1])
    bad = sensitivity.check_arrays(**inputs)
    assert bad.status == "UNKNOWN" and not bad.metrics


def test_nested_arrays_without_dtype_use_the_flag_value_instead_of_object_truthiness():
    result = sensitivity.check_arrays(
        terms={"move": [1, 2]}, rewards=[1, 2], values=Array([Array([0]), Array([0])]),
        advantages=[3, 2], dones=Array([Array([0]), Array([1])]), gamma=1, gae_lambda=1,
    )  # fmt: skip
    assert result.ok and result.metrics["move"].delta == ((3,), (2,))


@pytest.mark.parametrize("fault", ["alias", "coarse_term", "coarse_total", "coarse_target"])
def test_either_check_can_fail_even_if_the_other_is_unknown(fault):
    reward = [1, 2]
    coarse = Array(reward)
    coarse.dtype = "float16"
    columns = {
        "alias": reward, "coarse_term": coarse, "coarse_total": [1, 2], "coarse_target": [1, 9],
    }  # fmt: skip
    parts = {"only": columns[fault]}
    data = {
        "rewards": coarse if fault == "coarse_total" else reward,
        "values": [0, 0], "advantages": coarse if fault == "coarse_target" else [1, 9],
        "dones": [1, 1], "gamma": 1, "gae_lambda": 1,
    }  # fmt: skip
    observed = gae.check_arrays(**data)
    accounted = check_terms(terms=parts, rewards=data["rewards"])
    assert {observed.status, accounted.status} == {"UNKNOWN", "FAIL"}
    result = sensitivity.check_arrays(terms=parts, **data)
    assert result.status == "FAIL" and not result.metrics
    assert result.findings == observed.findings + accounted.findings


@pytest.mark.parametrize("field", ["returns", "mask", "next_values", "terminated", "truncated"])
def test_a_supplied_missing_array_is_not_an_omitted_argument(field):
    # A masked scalar such as numpy.ma.masked converts to None.
    result = example(**{field: Array(None)})
    assert result.status == "UNKNOWN" and not result.metrics and field in str(result)


def test_fixed_zero_targets_stop_credit_but_still_have_a_storage_tolerance():
    # The exact first advantage is negative both with and without the bonus.
    # The stored zero target and its predecessor each have a legal +9e-6 residual.
    result = sensitivity.check_arrays(
        terms={"bonus": [4e-5, 1], "cost": [-4.3e-5, 0]}, rewards=[-3e-6, 1],
        values=[0, 0], advantages=[15e-6, 9e-6], gamma=1, gae_lambda=1,
        terminated=[0, 0], truncated=[0, 1], truncation="zero",
    )  # fmt: skip
    assert result.ok, result
    bonus = result.metrics["bonus"]
    assert bonus.delta == ((4e-5,), (0.0,)) and bonus.resolved == 1 and bonus.flips == 0


def test_use_raw_returns_when_the_optimizer_received_standardized_advantages():
    raw = [3, -2, 1, 1]
    mean = sum(raw) / len(raw)
    std = math.sqrt(sum((a - mean) ** 2 for a in raw) / (len(raw) - 1))
    normalized = example(advantages=[(a - mean) / std for a in raw])
    assert normalized.status == "FAIL" and "standardized" in normalized.note
    assert not normalized.metrics
    assert example(advantages=None, returns=raw).metrics == example().metrics


def test_unrepresentable_removal_is_not_a_finite_effect_even_with_exact_cancellation():
    result = sensitivity.check_arrays(
        terms={"x": [6e307] * 3, "offset": [-6e307] * 3},
        rewards=[0] * 3,
        values=[0] * 3,
        advantages=[0] * 3,
        dones=[0, 0, 1],
        gamma=1,
        gae_lambda=1,
        precision="float64",
        resolution=1e300,
    )
    assert result.status == "UNKNOWN" and not result.metrics
    assert "exceeds numeric range" in str(result)


@pytest.mark.sb3
def test_logged_reward_and_the_actual_gae_input_have_distinct_evidence():
    import numpy as np

    reward = np.array([0.1], dtype=np.float32)
    logged = reward.astype(np.float16)
    args = {
        "rewards": logged,
        "advantages": reward,
        "values": [0],
        "dones": [1],
        "gamma": 1,
        "gae_lambda": 1,
    }
    # If the trainer actually consumed the half value, 0.1 is an incorrect target.
    actual = gae.check_arrays(**args)
    assert actual.status == "FAIL" and not actual.note
    # For a log recorded after computing the targets, the same difference is ambiguous.
    result = sensitivity.check_arrays(terms={"goal": reward.copy()}, **args)
    assert result.status == "UNKNOWN" and not result.metrics and not result.note
    assert not any(f.status == "FAIL" for f in result.findings)
    assert "rounding" in str(result)


@pytest.mark.sb3
def test_truncation_zero_has_no_reward_rounding_allowance():
    import numpy as np

    report = sensitivity.check_arrays(
        terms={"goal": [1]},
        rewards=np.array([1], dtype=np.float16),
        values=[0],
        advantages=[0.0002],
        terminated=[0],
        truncated=[1],
        truncation="zero",
        gamma=1,
        gae_lambda=1,
    )
    assert report.status == "FAIL" and "requires zero advantage" in str(report)
