"""Reward accounting up to, but independent of, the GAE boundary."""

import math
import runpy
import struct
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from rewardcheck import terms


def test_missing_bonus_before_gae_is_caught_at_exactly_ten_actions(capsys):
    example = Path(__file__).parents[1] / "examples/robotics/missing_bonus.py"
    data = runpy.run_path(str(example), run_name="__main__")
    printed = capsys.readouterr().out
    assert "GAE PASS   reward sum FAIL" in printed and "GAE PASS   reward sum PASS" in printed
    assert "advantage std 0.091541" in printed
    assert "1000/10000" in printed
    _, _, lost = data["rollout"](False)
    assert lost.status == "FAIL"
    assert lost.coverage == {"sum": "FAIL", "payments": "PASS"}
    assert [(f.position, f.expected, f.observed) for f in lost.findings if f.status == "FAIL"] == [
        (f"env={i} t=99", 2, 1) for i in range(10)
    ]
    s = lost.metrics["success"]
    assert s.abs_share == pytest.approx(10 / 10010)
    assert (s.active, s.valid, s.episodes_hit, s.episodes, s.paid, s.eligible) == (
        10,
        10000,
        10,
        100,
        10,
        10,
    )


def test_cancellation_constant_and_disabled_are_distinguishable():
    table = terms.describe(terms={"alive": [1, 1, 1], "cost": [-1, -1, -1], "off": [0, 0, 0]})
    assert not hasattr(table, "ok")
    assert not table.findings
    assert list(table) == ["alive", "cost", "off"]
    assert len(table) == 3
    assert table["alive"].std == 0 and table["alive"].abs_share == 0.5
    assert table["cost"].dominant == 0
    assert table["cost"].mean == -1 and table["cost"].mean_abs == 1
    off = table["off"]
    assert off.active == 0 and off.active_mean_abs is off.active_peak is None
    assert off.episodes is off.eligible is None
    assert terms.describe(terms={"off": [0, 0]})["off"].abs_share is None
    with pytest.raises(TypeError):
        table.rows["x"] = off
    with pytest.raises(FrozenInstanceError):
        off.mean = 2


def test_population_statistics_keep_rare_peaks_and_signed_mean():
    table = terms.describe(terms={"x": [-2, 0, 1, 5], "other": [2, 0, 0, 0]}, epsilon={"x": 1})
    s = table["x"]
    assert (s.mean, s.mean_abs, s.abs_share) == pytest.approx((1, 2, 0.8))
    assert s.std == pytest.approx(math.sqrt(26 / 4))
    assert (s.peak, s.peak_at, s.dominant) == (5, (3, 0), 2)
    assert (s.active, s.valid, s.active_peak, s.active_mean_abs) == (2, 4, 5, 3.5)
    assert "2/4" in str(table) and "eps" in str(table)


@pytest.mark.parametrize(
    "amounts, winner",
    [
        ((0, 0, 0), None),
        ((-9, 3, 6), None),
        ((1.0, -math.nextafter(1.0, 0.0)), 0),
        ((0.5, -1.0, math.nextafter(0.5, 0.0)), 1),  # rounded sum is exactly 1
        ((0.5, -1.0, math.nextafter(0.5, 1.0)), None),
        ((2**53, -(2**53 + 1)), 1),
        ((-1.7e308, 1e308, -6e307), 0),  # total magnitude exceeds float64
        ((1.7e308, 1.7e308, 1.7e308), None),
    ],
)
def test_dominant_requires_a_strict_majority_of_absolute_contributions(amounts, winner):
    stats = terms.describe(terms={str(i): [x] for i, x in enumerate(amounts)})
    assert [s.dominant for s in stats.values()] == [int(i == winner) for i in range(len(amounts))]


def test_appending_unrelated_steps_preserves_dominance_counts():
    # A peak of 11 used to break the tie at t=0. A larger peak can erase a tiny reward.
    parts = {"a": [9, 0, 0, 0], "b": [-3, 0, math.ulp(0.0), 0], "c": [6, 11, 0, 1e308]}
    for stop, expected in enumerate([(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 2)], start=1):
        stats = terms.describe(terms={name: v[:stop] for name, v in parts.items()})
        assert tuple(s.dominant for s in stats.values()) == expected


@pytest.mark.parametrize("time_major", [False, True])
def test_trailing_singleton_masked_nan_and_env_identity(time_major):
    def grid(data):
        return [[[x] for x in row] for row in (data if time_major else zip(*data, strict=True))]

    parts = {
        "forward": grid([[1, 2], [3, math.nan], [4, 5]]),
        "cost": grid([[0, -1], [0, None], [0, 0]]),
    }
    total = grid([[1, 1], [3, math.inf], [4, 4]])
    report = terms.check_arrays(
        terms=parts, rewards=total, time_major=time_major, mask=grid([[1, 1], [1, 0], [1, 1]])
    )
    assert report.status == "FAIL"
    assert [(f.position, f.expected, f.observed) for f in report.findings] == [("env=1 t=2", 5, 4)]
    assert report.totals == ((1, 1), (3, None), (4, 5)) and report.tolerance[1][1] is None
    assert report.metrics["forward"].peak_at == (2, 1)
    assert report.metrics["forward"].valid == 5
    assert report.coverage["payments"] == "NOT_CHECKED"
    assert parts["cost"][1][1] == [None]


def test_episode_denominator_excludes_open_ends_and_mask_holes_per_env():
    args = {
        "terms": {"x": [[9, 0], [0, 2], [1, 0], [0, 1], [9, 1]]},
        "dones": [[1, 0], [0, 1], [1, 0], [0, 1], [0, 0]],
        "episode_starts": [[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]],
    }
    stats = terms.describe(**args)["x"]
    assert (stats.episodes_hit, stats.episodes) == (3, 3)
    # Without a witnessed start, wait for the first observed boundary in each slot.
    del args["episode_starts"]
    stats = terms.describe(**args)["x"]
    assert (stats.episodes_hit, stats.episodes) == (2, 2)
    stats = terms.describe(**args, mask=[[1, 1], [0, 1], [1, 1], [1, 1], [1, 1]])["x"]
    assert (stats.episodes_hit, stats.episodes) == (1, 1)
    short = terms.describe(terms={"x": [1, 1]}, dones=[0, 0])["x"]
    assert short.episodes == 0 and short.eligible is None


def test_payment_rule_catches_shared_omission_and_duplicate_and_respects_sign():
    args = {"terms": {"goal": [0, 0, 3, -1]}, "rewards": [0, 0, 3, -1]}
    assert terms.check_arrays(**args).ok
    r = terms.check_arrays(**args, payments={"goal": terms.Payment([0, 1, 0, 1])})
    assert r.coverage == {"sum": "PASS", "payments": "FAIL"}
    assert [f.position for f in r.findings if f.status == "FAIL"] == [
        f"env=0 t={t}" for t in (1, 2, 3)
    ]
    assert (r.metrics["goal"].paid, r.metrics["goal"].eligible) == (0, 2)
    penalty = terms.check_arrays(
        terms={"cost": [1e-8, -1]},
        rewards=[1e-8, -1],
        epsilon=1e-6,
        payments={"cost": terms.Payment([0, 1], "negative")},
    )
    assert penalty.ok and penalty.metrics["cost"].paid == 1


def test_no_opportunity_is_distinct_from_no_evidence_or_no_activation():
    data = {"terms": {"goal": [0, 0]}, "rewards": [0, 0]}
    result = terms.check_arrays(**data, payments={"goal": terms.Payment([0, 0])})
    assert result.status == "UNKNOWN" and result.coverage == {"sum": "PASS", "payments": "UNKNOWN"}
    assert result.metrics["goal"].eligible == 0
    assert terms.check_arrays(**data).metrics["goal"].eligible is None
    assert terms.check_arrays(**data, payments={"goal": terms.Payment([1, 0])}).status == "FAIL"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"terms": {}},
        {"terms": None},
        {"terms": {"": [1, 2]}},
        {"terms": {"x": [[1], []]}},
        {"terms": {"x": [1, 2], "lost": [1]}},
        {"terms": {"x": [1, True]}},
        {"rewards": None},
        {"rewards": [1]},
        {"mask": [0, 0]},
        {"mask": [0]},
        {"mask": [1, 2]},
        {"epsilon": math.inf},
        {"epsilon": {"typo": 1}},
        {"epsilon": -1},
        {"precision": "float16"},
        {"resolution": 0},
        {"time_major": "True"},
        {"expected_terms": ["x", "x"]},
        {"expected_terms": ["x", "bonus"]},
        {"expected_terms": "x"},
        {"expected_terms": [[]]},
        {"expected_terms": 123},
        {"complete": False},
        {"payments": {"x": terms.Payment([1, 2])}},
        {"payments": {"x": terms.Payment(None)}},
        {"payments": {"x": terms.Payment([1, 1], "wrong")}},
        {"payments": {"absent": terms.Payment([1, 1])}},
        {"payments": 42},
        {"episode_starts": [1, 0]},
        {"dones": [0, 1], "episode_starts": [1, 1]},
    ],
)
def test_invalid_or_incomplete_evidence_never_passes(kwargs):
    result = terms.check_arrays(**({"terms": {"x": [1, 2]}, "rewards": [1, 2]} | kwargs))
    assert result.status == "UNKNOWN" and not result.ok, result


def test_invalid_mask_cannot_establish_optional_coverage():
    result = terms.check_arrays(
        terms={"x": [1, 2]}, rewards=[1, 8], mask=[1, 2], payments={"x": terms.Payment([1, 1])}
    )
    assert result.coverage == {"sum": "UNKNOWN", "payments": "UNKNOWN"}


def test_missing_terms_are_not_zero_filled_even_when_the_total_matches():
    r = terms.check_arrays(terms={"alive": [1]}, rewards=[1], expected_terms=["alive", "bonus"])
    assert not r.ok and r.coverage["sum"] == "UNKNOWN"
    assert r.metrics["alive"].abs_share == 1
    assert terms.check_arrays(terms={"x": [1]}, rewards=[1], expected_terms={"x"}).ok


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("side", ["parts", "total"])
def test_nonfinite_active_values_are_located_and_do_not_hide_other_mismatches(value, side):
    part = [1, value if side == "parts" else 2]
    reward = [2, value if side == "total" else 2]
    result = terms.check_arrays(terms={"x": part}, rewards=reward)
    assert result.status == "FAIL" and result.coverage["sum"] == "FAIL"
    assert {f.position for f in result.findings if f.status == "FAIL"} == {"env=0 t=0", "env=0 t=1"}


def test_float_accumulation_cancellation_and_resolution_limit():
    def single(x):
        return struct.unpack("f", struct.pack("f", x))[0]

    recorded = single(single(0.1) + single(0.2))
    args = {"terms": {"a": [0.1], "b": [0.2]}, "rewards": [recorded]}
    assert terms.check_arrays(**args).ok
    assert terms.check_arrays(**args, precision="float64").status == "FAIL"
    assert terms.check_arrays(terms={"x": [1e-40]}, rewards=[single(1e-40)]).ok
    parts = {"x": [1e8], "y": [1], "z": [-1e8]}
    uncertain = terms.check_arrays(terms=parts, rewards=[0])
    assert uncertain.status == "UNKNOWN" and uncertain.totals == ((1.0,),)
    assert "resolution" in str(uncertain) and uncertain.tolerance[0][0] > 1
    assert terms.check_arrays(terms=parts, rewards=[0], precision="float64").status == "FAIL"
    assert terms.check_arrays(terms=parts, rewards=[1], precision="float64").ok
    assert terms.check_arrays(terms=parts, rewards=[200]).status == "FAIL"


def test_out_of_range_cannot_create_a_pass_or_crash_the_table():
    huge = terms.check_arrays(terms={"x": [1e308, -1e308]}, rewards=[1e308, -1e308])
    assert huge.status == "UNKNOWN" and huge.metrics["x"].std == 1e308
    r = terms.check_arrays(terms={"x": [1e308], "y": [1e308]}, rewards=[0], precision="float64")
    assert r.status == "UNKNOWN" and "numeric" in str(r)


def test_half_precision_capture_is_insufficient():
    class Half:
        dtype = "torch.bfloat16"

        def tolist(self):
            return [1]

    assert terms.check_arrays(terms={"x": Half()}, rewards=[1]).status == "UNKNOWN"
    assert terms.check_arrays(terms={"x": [1]}, rewards=Half()).status == "UNKNOWN"


def test_an_invalid_event_cannot_erase_an_independent_contradiction():
    result = terms.check_arrays(
        terms={"x": [9, 2]}, rewards=[9, 2], payments={"x": terms.Payment([0, None])}
    )
    assert result.coverage == {"sum": "PASS", "payments": "FAIL"}
    assert "events" in result.next_probe
    assert any(f.status == "FAIL" and f.position == "env=0 t=0" for f in result.findings)


def test_reusing_a_mutable_array_does_not_create_independent_evidence():
    values = [1, 0]
    partial = terms.check_arrays(terms={"x": values}, rewards=values)
    assert partial.status == "UNKNOWN" and partial.next_probe
    same = terms.check_arrays(
        terms={"x": values}, rewards=values.copy(), payments={"x": terms.Payment(values)}
    )
    assert same.coverage == {"sum": "PASS", "payments": "UNKNOWN"}
    assert terms.check_arrays(terms={"x": values}, rewards=values.copy()).next_probe == ""


def test_clipping_needs_a_separate_comparison_before_the_transform():
    args = {"terms": {"x": [-1, 3]}, "rewards": [0, 3]}
    assert terms.check_arrays(**args, additive=False).status == "UNKNOWN"
    assert "scaling" in terms.check_arrays(**args).next_probe


def test_underflow_is_not_evidence_of_payment():
    result = terms.check_arrays(
        terms={"x": [1e-60]}, rewards=[0.0], payments={"x": terms.Payment([1])}
    )
    assert result.status == "UNKNOWN" and result.coverage == {
        "sum": "UNKNOWN",
        "payments": "UNKNOWN",
    }
    assert "rounds to zero" in str(result)


@pytest.mark.sb3
def test_numpy_views_are_not_independent_reward_evidence():
    import numpy as np

    amount = np.array([1.0, 0.0])
    result = terms.check_arrays(
        terms={"x": amount}, rewards=amount[:], payments={"x": terms.Payment(amount.view())}
    )
    assert result.coverage == {"sum": "UNKNOWN", "payments": "UNKNOWN"}
    assert terms.check_arrays(terms={"x": amount}, rewards=amount.copy()).ok


def test_one_missing_contribution_cannot_hide_a_missed_payment_in_another_environment():
    report = terms.check_arrays(
        terms={"goal": [[0, None]], "alive": [[1, 1]]},
        rewards=[[1, 1]],
        payments={"goal": terms.Payment([[1, 0]])},
    )
    assert report.coverage == {"sum": "UNKNOWN", "payments": "FAIL"}
    assert any(f.position == "env=0 t=0" and f.status == "FAIL" for f in report.findings)
    assert "goal" not in report.metrics  # no invented denominator


def test_a_malformed_first_column_preserves_independent_event_evidence():
    r = terms.check_arrays(
        terms={"torque": None, "goal": [0, 1]},
        rewards=[0, 1],
        payments={"goal": terms.Payment([1, 1])},
    )
    assert r.coverage == {"sum": "UNKNOWN", "payments": "FAIL"}
    assert r.metrics["goal"].paid == 1


def test_invalid_masks_do_not_conceal_known_valid_contradictions():
    result = terms.check_arrays(
        terms={"x": [1, 2, 3]},
        rewards=[8, 2, 3],
        mask=[1, 2, 0],
        payments={"x": terms.Payment([0, 1, 1])},
    )
    assert result.coverage == {"sum": "FAIL", "payments": "FAIL"}
    assert {f.position for f in result.findings if f.status == "FAIL"} == {"env=0 t=0"}
    assert result.totals == ((1,), (None,), (None,))


@pytest.mark.parametrize(
    "edit",
    [
        {"complete": False},
        {"additive": False},
        {"precision": "float16"},
        {"expected_terms": ["x", "y"]},
    ],
)
def test_unsupported_addition_does_not_make_a_nonfinite_observed_reward_acceptable(edit):
    result = terms.check_arrays(terms={"x": [1, 1]}, rewards=[1, float("inf")], **edit)
    assert result.coverage["sum"] == "FAIL" and "env=0 t=1" in str(result)


@pytest.mark.sb3
def test_real_half_precision_nan_and_scalar_configuration():
    import numpy as np
    import torch

    bad = terms.check_arrays(
        terms={"x": [1, 2]}, rewards=torch.tensor([1, float("nan")], dtype=torch.float16)
    )
    assert bad.status == "FAIL" and "env=0 t=1" in str(bad)
    assert terms.check_arrays(terms={"x": [1, 2]}, rewards=[1, 2], resolution=np.float32(0.01)).ok
    assert terms.check_arrays(
        terms={"x": [1, 2]}, rewards=[1, 2], resolution=torch.tensor(0.001)
    ).ok


@pytest.mark.parametrize("bad_first", [True, False])
def test_partial_columns_use_the_recorded_reward_layout_regardless_of_key_order(bad_first):
    partial = {"bad": [0], "goal": [[0, 1]]}
    report = terms.check_arrays(
        terms=partial if bad_first else dict(reversed(list(partial.items()))),
        rewards=[[float("nan"), 1]],
        payments={"goal": terms.Payment([[1, 1]])},
    )
    assert report.coverage == {"sum": "FAIL", "payments": "FAIL"}
    assert not report.totals


def test_eligibility_cannot_be_the_measured_total():
    total = [0, 1]
    result = terms.check_arrays(
        terms={"x": [0, 1]}, rewards=total, payments={"x": terms.Payment(total)}
    )
    assert result.coverage == {"sum": "PASS", "payments": "UNKNOWN"}
    assert result.metrics["x"].paid is result.metrics["x"].eligible is None
    assert terms.check_arrays(
        terms={"x": [0, 1]}, rewards=total, payments={"x": terms.Payment([0, 1])}
    ).ok


@pytest.mark.sb3
@pytest.mark.parametrize("dtype", ["<f2", ">f2"])
def test_half_precision_cannot_prove_a_missing_or_a_successful_payment(dtype):
    import numpy as np

    source = np.array([1e-8, 1], dtype="f4")
    recorded = source.astype(dtype)
    assert recorded.tolist() == [0, 1]
    rules = {"goal": terms.Payment([1, 1])}
    assert terms.check_arrays(terms={"goal": source.copy()}, rewards=source, payments=rules).ok
    low = terms.check_arrays(terms={"goal": recorded}, rewards=source, payments=rules)
    assert low.coverage == {"sum": "UNKNOWN", "payments": "UNKNOWN"}
    assert low.metrics["goal"].paid is low.metrics["goal"].eligible is None
    assert (
        terms.check_arrays(
            terms={"goal": recorded[1:]}, rewards=[1], payments={"goal": terms.Payment([1])}
        ).coverage["payments"]
        == "UNKNOWN"
    )
    assert terms.check_arrays(
        terms={"goal": source}, rewards=recorded, payments=rules
    ).coverage == {"sum": "UNKNOWN", "payments": "PASS"}


def test_precision_is_per_term_and_does_not_hide_independent_failures():
    class Half:
        dtype = "torch.bfloat16"

        def tolist(self):
            return [0, 0]

    rules = {"bonus": terms.Payment([1, 0]), "goal": terms.Payment([0, 1])}
    result = terms.check_arrays(
        terms={"bonus": Half(), "goal": [0, 0]}, rewards=[0, 0], payments=rules
    )
    assert result.coverage == {"sum": "UNKNOWN", "payments": "FAIL"}
    assert [f.position for f in result.findings if f.status == "FAIL"] == ["env=0 t=1"]
    assert result.metrics["goal"].eligible == 1 and result.metrics["bonus"].eligible is None
    assert (
        terms.check_arrays(
            terms={"bonus": Half()},
            rewards=[0, 0],
            payments={"bonus": terms.Payment([float("nan"), 0])},
        ).coverage["payments"]
        == "FAIL"
    )


def test_missing_value_does_not_remove_its_column_from_other_dominance_comparisons():
    table = terms.describe(terms={"a": [3, 0, 0], "b": [6, None, 1], "c": [9, 11, 2]})
    assert table.findings and "b" not in table
    # 9 ties, 11 has an unknown competitor, only 2 has a verified majority.
    assert table["c"].dominant == 1


@pytest.mark.parametrize("unreadable", [None, [1], [[1], [2, 3]]])
def test_a_column_without_a_usable_layout_prevents_any_verified_majority(unreadable):
    report = terms.check_arrays(
        terms={"lost": unreadable, "goal": [3, 1], "speed": [1, 3]}, rewards=[4, 4]
    )
    assert report.status == "UNKNOWN"
    assert report.metrics["goal"].dominant == report.metrics["speed"].dominant == 0
    assert report.metrics["goal"].mean == report.metrics["speed"].mean == 2


def test_reusing_a_captured_column_does_not_read_it_twice_or_verify_the_event():
    class Sensor:
        reads = 0

        def tolist(self):
            self.reads += 1
            assert self.reads == 1
            return [1, 0]

    for same_total in (False, True):
        term, total = Sensor(), Sensor()
        event = total if same_total else term
        check = terms.check_arrays(
            terms={"goal": term}, rewards=total, payments={"goal": terms.Payment(event)}
        )
        assert check.coverage == {"sum": "PASS", "payments": "UNKNOWN"}


@pytest.mark.sb3
@pytest.mark.parametrize("layout", ["list", "object", "chunks"])
def test_padding_precision_does_not_hide_a_payment_or_block_a_sum(layout):
    import numpy as np

    def capture(x):
        row, pad = np.float32(x), np.float16(np.nan)
        if layout == "chunks":
            return [np.array([[v]]) for v in (row, pad)]
        if layout == "object":
            return np.array([row, pad], dtype=object)
        return [row, pad]

    for amount in [0, 1]:
        result = terms.check_arrays(
            terms={"goal": capture(amount)},
            rewards=capture(amount),
            mask=[1, 0],
            payments={"goal": terms.Payment([1, 0])},
        )
        assert result.coverage == {"sum": "PASS", "payments": "PASS" if amount else "FAIL"}
        assert result.metrics["goal"].eligible == 1
        if not amount:
            assert [f.position for f in result.findings if f.status == "FAIL"] == ["env=0 t=0"]


@pytest.mark.sb3
def test_half_precision_payment_in_another_env_cannot_erase_a_known_miss():
    import torch

    mixed = [torch.tensor([0, 1], dtype=torch.float16), torch.tensor([0, 1], dtype=torch.float32)]
    result = terms.check_arrays(
        terms={"goal": mixed},
        rewards=[[0, 1], [0, 1]],
        time_major=False,
        payments={"goal": terms.Payment([[1, 1], [1, 1]])},
    )
    assert result.coverage == {"sum": "UNKNOWN", "payments": "FAIL"}
    assert [f.position for f in result.findings if f.status == "FAIL"] == ["env=1 t=0"]


@pytest.mark.sb3
def test_partial_precision_does_not_weaken_an_independent_sum():
    import numpy as np

    result = terms.check_arrays(terms={"x": [0, 0]}, rewards=[np.float16(0), np.float32(1)])
    assert result.status == "FAIL"
    assert [f.position for f in result.findings if f.status == "FAIL"] == ["env=0 t=1"]
