"""CPU fixtures for the actor -> buffer -> split -> loss boundaries."""

from dataclasses import FrozenInstanceError

import pytest

from rewardcheck import Report, rollout


class Array:
    """Read a whole column once. A per-step tolist would synchronize the device."""

    def __init__(self, data):
        self.data, self.reads = data, 0

    def tolist(self):
        self.reads += 1
        assert self.reads == 1
        return self.data

    def __bool__(self):
        raise AssertionError("array truth is ambiguous")


def compare(actor, stored, ids, **kwargs):
    return rollout.check_observations(actor, stored, actor_ids=ids, stored_ids=ids, **kwargs)


def test_actions_align_across_a_reset_and_out_of_order_storage():
    keys = [(0, 0, 8, 3), (0, 1, 7, 3), (0, 0, 9, 0)]
    actor = {"camera": Array([[[0, 1]], [[2, 3]], [[4, 5]]]), "start": [False, False, True]}
    camera = [[[4, 5]], [[0, 1]], [[2, 3]]]
    stored = {"start": [True, False, False], "camera": camera}
    order = [keys[2], keys[0], keys[1]]
    result = rollout.check_observations(actor, stored, actor_ids=keys, stored_ids=Array(order))
    assert isinstance(result, Report) and result.ok and not result.next_probe
    assert result.expected == result.observed == 3
    assert result.coverage["observations"] == "PASS"
    assert result.coverage["loss"] == "NOT_CHECKED"
    with pytest.raises(FrozenInstanceError):
        result.expected = 7
    actor["camera"] = actor["camera"].data
    camera[2][0][1] = 1
    result = rollout.check_observations(actor, stored, actor_ids=keys, stored_ids=order)
    assert result.status == "FAIL" and result.next_probe
    wrong = result.findings[0]
    assert wrong.position == "worker=0 env=1 episode=7 t=3 field=camera[0][1]"
    assert (wrong.expected, wrong.observed) == (3, 1)
    assert "delta=-2" in str(result)


@pytest.mark.parametrize("other", [1, 2])
def test_exact_match_in_another_step_or_environment_is_a_hint(other):
    keys = [(0, 7, 3, 9), (0, 7, 3, 10), (0, 8, 3, 9)]
    actor = [[10, 20], [11, 20], [10, 30]]
    stored = [row[:] for row in actor]
    stored[0] = actor[other][:]
    report = compare(actor, stored, keys)
    assert report.status == "FAIL"
    hint = report.findings[0].reason
    assert "matches" in hint
    assert ("env=7 episode=3 t=10" if other == 1 else "env=8 episode=3 t=9") in hint
    assert not compare([3, 7, 7], [7, 7, 7], keys).findings[0].reason


def test_independent_constant_snapshots_only_establish_content_equality():
    actor = [0, 0]
    report = compare(actor, actor.copy(), range(2))
    assert report.ok and "timing" in report.note
    for shared in (actor, Array(actor), {"frame": actor}):
        report = compare(shared, shared, range(2))
        assert report.status == "UNKNOWN" and "clone" in str(report)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, True, None])
def test_explicit_tolerances_require_finite_nonnegative_numbers(bad):
    a, b = [100], [101]
    assert compare(a, b, [0]).status == "FAIL"
    assert compare(a, b, [0], atol=1).ok
    assert compare(a, b, [0], rtol=0.01).ok
    assert compare(a, b, [0], atol=bad).status == "UNKNOWN"
    assert compare(a, b, [0], rtol=bad).status == "UNKNOWN"


@pytest.mark.parametrize(
    "actor,stored,ids",
    [
        ([], [], []),
        ([1], [1], None),
        ([0, 1], [1, 0], [5, 5]),
        ([1], [1], [True]),
        ([1], [1], [2.0]),
        ([1], [1], [(1, 2)]),
        ([1], [1], [1, 2]),
        ([[1], [2, 3]], [[1], [2, 3]], [1, 2]),
        ([[1, 2]], [[[1, 2]]], [1]),
        ([[]], [[]], [1]),
        ({"a": [1]}, {"b": [1]}, [1]),
        ({}, {}, [1]),
    ],
)
def test_malformed_or_ambiguous_captures_cannot_pass(actor, stored, ids):
    report = compare(actor, stored, ids)
    assert report.status == "UNKNOWN" and report.next_probe


def test_incomplete_records_do_not_hide_independent_contradictions():
    actor = {"lost": [0] * 4, "x": [0, 1, 2, 3]}
    stored = {"x": [0, 0, 4]}
    result = rollout.check_observations(
        actor, stored, actor_ids=[2, 2, 3, 4], stored_ids=[None, 2, 4]
    )
    assert result.status == "FAIL"
    assert result.findings[0].position == "id=4 field=x"
    assert "ambiguous" in str(result)
    bad = compare([[None, 1]], [[0, float("inf")]], [20])
    assert bad.status == "FAIL" and bad.findings[0].position == "id=20 field=obs[1]"
    assert "finite" in str(bad)


def trajectories():
    # Two environments, six steps each. The first resets after its second action.
    lengths = [2, 4, 6]
    ids = [
        (0, env, episode, t)
        for (env, episode), n in zip([(0, 0), (0, 1), (1, 0)], lengths, strict=True)
        for t in range(n)
    ]
    mask = [[t < n for n in lengths] for t in range(6)]
    padded = [
        [ids[start + t] if t < n else None for start, n in zip((0, 2, 6), lengths, strict=True)]
        for t in range(6)
    ]
    return lengths, ids, mask, padded


def test_mask_only_never_claims_ids_or_loss_coverage():
    lengths, ids, mask, padded = trajectories()
    report = rollout.check_padding(Array(mask), lengths=Array(lengths))
    assert report.ok and report.expected == report.observed == 12
    assert report.coverage["padding"] == "PASS" and "18 cells" in str(report)
    assert all(report.coverage[k] == "NOT_CHECKED" for k in ("loss", "padded_ids", "restored_ids"))
    checked = rollout.check_padding(
        mask, lengths=lengths, expected_ids=ids, padded_ids=padded, restored_ids=ids.copy()
    )
    assert checked.ok
    assert checked.coverage["padded_ids"] == checked.coverage["restored_ids"] == "PASS"
    assert checked.coverage["loss"] == "NOT_CHECKED"


def test_terminal_action_replaced_by_padding_even_when_counts_match():
    lengths, ids, mask, padded = trajectories()
    mask[1][0], mask[2][0] = False, True
    result = rollout.check_padding(mask, lengths=lengths, padded_ids=padded, expected_ids=ids)
    assert result.expected == result.observed == 12
    assert result.status == "FAIL" and result.coverage["padded_ids"] == "PASS"
    assert [f.position for f in result.findings if f.check == "padding"] == [
        "trajectory=0 t=1",
        "trajectory=0 t=2",
    ]
    assert "real action dropped" in str(result) and "padding included" in str(result)


def test_good_mask_is_independent_of_split_and_restored_order():
    lengths, ids, mask, padded = trajectories()
    padded[0][1], padded[0][2] = padded[0][2], padded[0][1]
    result = rollout.check_padding(
        mask, lengths=lengths, padded_ids=padded, expected_ids=ids, restored_ids=ids[::-1]
    )
    assert result.coverage["padding"] == "PASS"
    assert result.coverage["padded_ids"] == result.coverage["restored_ids"] == "FAIL"
    assert "index=2" in str(result) and "index=0" in str(result)
    short = rollout.check_padding(mask, lengths=lengths, expected_ids=ids, restored_ids=ids[:-1])
    assert short.status == "FAIL" and "action count" in str(short)
    assert short.coverage["padded_ids"] == "NOT_CHECKED"


@pytest.mark.parametrize(
    "mask,lengths,options",
    [
        ([[0]], [0], {}),
        ([], [], {}),
        ([[1]], None, {}),
        ([[1]], [True], {}),
        ([[1]], [1.0], {}),
        ([[1]], [-1], {}),
        ([[1]], [2], {}),
        ([[1], [0, 0]], [1], {}),
        ([[0.5]], [1], {}),
        ([[1]], [1], {"padded_ids": [[7]]}),
        ([[1]], [1], {"expected_ids": [7]}),
        ([[1]], [1], {"expected_ids": [7], "padded_ids": [7]}),
        ([[1]], [1], {"expected_ids": [7], "restored_ids": [None]}),
        ([[1, 1]], [1, 1], {"expected_ids": [7, 7], "restored_ids": [7, 7]}),
    ],
)
def test_incomplete_or_ambiguous_padding_contracts(mask, lengths, options):
    report = rollout.check_padding(mask, lengths=lengths, **options)
    assert report.status == "UNKNOWN" and report.next_probe


def test_partial_rollout_can_include_empty_columns_and_fully_valid_ones():
    assert rollout.check_padding([[[0], [1]], [[0], [1]]], lengths=[0, 2]).ok
    assert rollout.check_padding([[float("nan")]], lengths=[1]).status == "FAIL"


def test_loss_uses_the_declared_multiplicities_and_its_own_selection():
    ids = [1, 2, 3]
    assert rollout.check_loss("critic", expected_ids=ids, consumed_ids=Array([3, 1, 2])).ok
    assert rollout.check_loss("actor", expected_ids=[2, 3], consumed_ids=[3, 2]).ok
    repeat = rollout.check_loss("two epochs", expected_ids=ids * 2, consumed_ids=sorted(ids * 2))
    assert repeat.ok and repeat.expected == repeat.observed == 6
    wrong = rollout.check_loss("actor", expected_ids=ids, consumed_ids=[1, 1, 3])
    assert wrong.status == "FAIL" and "actor" in wrong.boundary
    assert [(f.position, f.expected, f.observed) for f in wrong.findings] == [
        ("id=1", 1, 2),
        ("id=2", 1, 0),
    ]
    assert "denominator" in wrong.note and wrong.coverage["padding"] == "NOT_CHECKED"


def test_loss_requires_post_selection_ids_and_catches_even_zero_padding():
    ids = list(range(12))
    assert rollout.check_loss("rnd", expected_ids=ids).status == "UNKNOWN"
    assert rollout.check_loss("rnd", expected_ids=[], consumed_ids=[]).status == "UNKNOWN"
    assert rollout.check_loss("rnd", expected_ids=ids, consumed_ids=[]).status == "FAIL"
    assert (
        rollout.check_loss("rnd", expected_ids=ids, consumed_ids=ids[:-1] + [None]).status
        == "UNKNOWN"
    )
    result = rollout.check_loss("rnd", expected_ids=ids, consumed_ids=ids + [0] * 6)
    assert result.status == "FAIL" and result.coverage["loss"] == "FAIL"
    assert result.expected == 12 and result.observed == 18
    assert "id=0" in str(result) and "extra uses" in str(result)


def test_same_reference_does_not_hide_a_definite_id_mismatch():
    observations = Array([0, 3])
    report = rollout.check_observations(
        observations, observations, actor_ids=[1, 2], stored_ids=[2, 1]
    )
    assert report.status == "FAIL" and report.findings[0].position == "id=1 field=obs"
    assert "clone" in str(report)


def test_four_parallel_environments_are_not_composite_ids_without_explicit_tuples():
    grid = [[1, 2, 3, 4], [5, 6, 7, 8]]
    assert compare([0, 0], [0, 0], grid).status == "UNKNOWN"
    assert (
        rollout.check_loss("actor", expected_ids=grid, consumed_ids=Array(grid)).status == "UNKNOWN"
    )
    keys = list(map(tuple, grid))
    assert rollout.check_loss("actor", expected_ids=keys, consumed_ids=keys[::-1]).ok


def test_weight_pairing_allows_reordering_and_repeated_uses_but_never_crosses_ids():
    keys = [(0, 1, 0, 0), (0, 2, 0, 0)]
    options = {
        "expected_ids": [keys[0], keys[1], keys[0]],
        "consumed_ids": [keys[0], keys[0], keys[1]],
        "expected_weights": [0.25, 1, 0.5],
    }
    ok = rollout.check_loss("actor", consumed_weights=Array([0.5, 0.25, 1]), **options)
    assert ok.ok and ok.coverage["loss_weights"] == "PASS"
    assert ok.coverage["denominator"] == "NOT_CHECKED"
    wrong = rollout.check_loss("actor", consumed_weights=[1, 0.25, 0.5], **options)
    assert wrong.status == "FAIL" and wrong.coverage["loss"] == "PASS"
    assert wrong.coverage["loss_weights"] == "FAIL"
    issue = next(f for f in wrong.findings if f.status == "FAIL")
    assert issue.position == "worker=0 env=1 episode=0 t=0"
    assert (issue.expected, issue.observed) == (0.5, 1)


def test_correct_zero_weights_can_still_use_the_wrong_divisor():
    options = {
        "expected_ids": range(18),
        "consumed_ids": range(18),
        "expected_weights": [1] * 12 + [0] * 6,
        "consumed_weights": [1] * 12 + [0] * 6,
        "expected_denominator": 12,
    }
    wrong = rollout.check_loss("rnd", denominator=Array(18), **options)
    assert wrong.status == "FAIL" and wrong.coverage["denominator"] == "FAIL"
    assert wrong.coverage["loss_weights"] == wrong.coverage["loss"] == "PASS"
    assert "expected=12 observed=18" in str(wrong)
    assert rollout.check_loss("rnd", denominator=12, **options).ok
    assert rollout.check_loss("rnd", denominator=0, atol=100, **options).status == "FAIL"


def test_checks_use_independent_evidence_and_a_missing_consumer_never_passes():
    report = rollout.check_loss(
        "value",
        expected_ids=[1],
        expected_weights=[1],
        consumed_weights=[1],
        expected_denominator=1,
        denominator=0,
    )
    assert report.status == "FAIL" and report.coverage["denominator"] == "FAIL"
    assert report.coverage["loss_weights"] == report.coverage["loss"] == "UNKNOWN"
    count = rollout.check_loss(
        "value", expected_ids=[1], consumed_ids=[2], expected_weights=[1], consumed_weights=[1]
    )
    assert count.status == "FAIL" and count.coverage["loss_weights"] == "UNKNOWN"


@pytest.mark.parametrize(
    "options,coverage",
    [
        ({"expected_weights": [1]}, "loss_weights"),
        ({"consumed_weights": [1]}, "loss_weights"),
        ({"expected_weights": [1], "consumed_weights": [[1]]}, "loss_weights"),
        ({"expected_weights": [1], "consumed_weights": []}, "loss_weights"),
        ({"expected_weights": [1], "consumed_weights": [True]}, "loss_weights"),
        ({"expected_denominator": 1}, "denominator"),
        ({"denominator": 1}, "denominator"),
        ({"expected_denominator": 0, "denominator": 0}, "denominator"),
        ({"expected_denominator": 1, "denominator": [1]}, "denominator"),
    ],
)
def test_optional_checks_require_both_measurements_and_the_right_shape(options, coverage):
    report = rollout.check_loss("value", expected_ids=[7], consumed_ids=[7], **options)
    assert report.status == "UNKNOWN" and report.coverage[coverage] == "UNKNOWN"
    assert report.coverage["loss"] == "PASS" and report.next_probe


def test_tolerance_is_opt_in_and_never_masks_nonfinite_values():
    options = {
        "expected_ids": [1],
        "consumed_ids": [1],
        "expected_weights": [1],
        "consumed_weights": [1.00001],
        "expected_denominator": 1,
        "denominator": 1.00001,
    }
    exact = rollout.check_loss("value", **options)
    assert exact.coverage["loss_weights"] == exact.coverage["denominator"] == "FAIL"
    assert rollout.check_loss("value", atol=0.0001, **options).ok
    assert rollout.check_loss("value", rtol=0.0001, **options).ok
    assert rollout.check_loss("value", atol=float("nan"), **options).status == "UNKNOWN"
    options.update(consumed_weights=[float("inf")], denominator=float("nan"))
    bad = rollout.check_loss("value", atol=1, **options)
    assert bad.coverage["loss_weights"] == bad.coverage["denominator"] == "FAIL"


def test_bad_mask_and_ambiguous_ids_cannot_hide_an_independent_restoration_error():
    result = rollout.check_padding(
        [[1, 0]], lengths=[3], expected_ids=[9, 9, 7], restored_ids=[9, 9, 8]
    )
    assert result.coverage["padding"] == "UNKNOWN"
    assert result.coverage["restored_ids"] == "FAIL"
    assert "index=2" in str(result)


def test_matching_float_vectors_still_require_consistent_shapes_and_finite_values():
    a = [[0.1, 0.2], [0.3, 0.4]]
    assert compare(a, [r.copy() for r in a], range(2)).ok
    a[1].pop()
    assert compare(a, [r.copy() for r in a], range(2)).status == "UNKNOWN"
    a[1].append(float("inf"))
    assert compare(a, [r.copy() for r in a], range(2)).status == "FAIL"


@pytest.mark.sb3
def test_detach_and_view_do_not_freeze_an_actor_frame():
    import torch

    frame = torch.tensor([[1.0], [2.0]])
    alias, frozen = frame.detach(), frame.clone()
    frame.copy_(frame.flip(0))
    assert compare(alias, frame.view_as(frame), [1, 2]).status == "UNKNOWN"
    assert compare(frozen, frame, [1, 2]).status == "FAIL"


def test_an_unknown_action_does_not_hide_a_different_weight_on_a_known_one():
    kwargs = {
        "expected_ids": [1, 2, 3],
        "consumed_ids": [1, 2, None],
        "expected_weights": [1, 1, 1],
        "consumed_weights": [0, 1, 1],
    }
    report = rollout.check_loss("rnd", **kwargs)
    assert report.coverage["loss_weights"] == "FAIL"
    assert any(f.position == "id=1" for f in report.findings if f.status == "FAIL")
    kwargs["expected_ids"] = [1, 2, None]
    assert rollout.check_loss("rnd", **kwargs).status == "UNKNOWN"


@pytest.mark.parametrize(
    "actor,stored,actor_ids,stored_ids",
    [
        ([None], [float("nan")], [1], [1]),
        ([[1]], [[1, float("inf")]], [1], [1]),
        ([1], [float("-inf")], [1], [2]),
        ({"x": [1]}, {"x": [1], "velocity": [float("nan")]}, [1], [1]),
        ([float("nan")], [0], [None], [None]),
    ],
)
def test_nonfinite_snapshots_are_defects_even_if_the_pair_is_incomplete(
    actor, stored, actor_ids, stored_ids
):
    report = rollout.check_observations(actor, stored, actor_ids=actor_ids, stored_ids=stored_ids)
    assert report.status == "FAIL" and "finite" in str(report)
    assert "field=" in report.findings[0].position


def test_bad_length_cannot_hide_a_dropped_terminal_action_in_another_trajectory():
    report = rollout.check_padding([[1, 1], [0, 0]], lengths=[2, None])
    assert report.status == "FAIL"
    assert "trajectory=0 t=1" in str(report)


def test_order_is_independent_of_missing_mask_evidence():
    report = rollout.check_padding(None, lengths=[1, 1], expected_ids=[1, 2], padded_ids=[[2, 1]])
    assert report.coverage["padding"] == "UNKNOWN"
    assert report.coverage["padded_ids"] == "FAIL"
    report = rollout.check_padding([[1, 1]], lengths=None, expected_ids=[1, 2], restored_ids=[2, 1])
    assert report.coverage["restored_ids"] == "FAIL"


def test_an_unknown_id_can_supply_at_most_one_missing_use():
    wrong = rollout.check_loss("policy", expected_ids=[1, 2, 3, None], consumed_ids=[None, 4, 5, 6])
    assert wrong.status == "FAIL"
    possible = rollout.check_loss(
        "policy", expected_ids=[1, 2, 3, None], consumed_ids=[None, 3, 4, 1]
    )
    assert possible.status == "UNKNOWN"
    assert (
        rollout.check_loss("policy", expected_ids=[1], consumed_ids=[None, None]).status == "FAIL"
    )


def test_consumed_nonfinite_weight_with_a_missing_id_is_still_invalid():
    report = rollout.check_loss(
        "policy",
        expected_ids=[1, 2],
        consumed_ids=[1, None],
        expected_weights=[1, 1],
        consumed_weights=[1, float("nan")],
    )
    assert report.coverage["loss"] == "UNKNOWN"
    assert report.coverage["loss_weights"] == "FAIL"


@pytest.mark.sb3
def test_permuted_composite_ids_with_channel_axes_and_framework_scalar_tolerances():
    import numpy as np
    import torch

    frames = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    stored = frames.flip(0).numpy()
    stored[1, 0, 3] += 0.0001
    ids = [(0, 0, 1, t) for t in range(3)]
    report = rollout.check_observations(frames, stored, actor_ids=ids, stored_ids=ids[::-1])
    assert report.status == "FAIL" and "field=obs[0][3]" in str(report)
    for tolerance in (np.float32(1e-3), torch.tensor(1e-3)):
        close = rollout.check_observations(
            frames, stored, actor_ids=ids, stored_ids=ids[::-1], atol=tolerance
        )
        assert close.ok
        loss = rollout.check_loss(
            "actor",
            expected_ids=ids,
            consumed_ids=ids[::-1],
            expected_denominator=3,
            denominator=3.0001,
            atol=tolerance,
        )
        assert loss.ok


def test_ragged_time_slice_cannot_hide_definite_errors_in_another_slice():
    report = rollout.check_padding(
        [[0, 1], [1]], lengths=[1, 2], expected_ids=[1, 2, 3], padded_ids=[[2, 1], [3]]
    )
    assert report.coverage["padding"] == report.coverage["padded_ids"] == "FAIL"
    assert report.observed is None


def test_nonfinite_loss_inputs_are_failures_even_before_pairing():
    report = rollout.check_loss(
        "value",
        expected_ids=[4, 5],
        consumed_ids=None,
        consumed_weights=[0, float("inf")],
        denominator=float("nan"),
    )
    assert report.coverage["loss"] == "UNKNOWN"
    assert report.coverage["loss_weights"] == report.coverage["denominator"] == "FAIL"


def test_missing_observation_feature_does_not_hide_nan_in_its_partner():
    report = rollout.check_observations([[None]], [[float("nan")]], actor_ids=[2], stored_ids=[2])
    assert report.status == "FAIL"


def test_check_named_observation_and_loss_boundaries_before_assuming_matches():
    mixed = rollout.check_observations({"policy": [1]}, [1], actor_ids=[1], stored_ids=[1])
    assert mixed.status == "UNKNOWN"
    assert rollout.check_loss("", expected_ids=[2], consumed_ids=[2]).status == "UNKNOWN"


def test_distinct_observation_fields_do_not_guarantee_independent_captures():
    shared = [1.0, 2.0]
    actor = {"frame": shared, "history": shared.copy()}
    stored = {"frame": shared.copy(), "history": shared.copy()}
    assert compare(actor, stored, [4, 5]).ok
    stored["history"] = shared
    report = compare(actor, stored, [4, 5])
    assert report.status == "UNKNOWN" and "clone" in str(report)
    stored["frame"][1] += 1
    wrong = compare(actor, stored, [4, 5])
    assert wrong.status == "FAIL" and wrong.findings[0].position == "id=5 field=frame"
    assert "clone" in str(wrong)


@pytest.mark.parametrize("invalid", [{"rtol": -1}, {"atol": float("nan")}, {"rtol": None}])
def test_bad_tolerance_does_not_hide_bad_loss_inputs(invalid):
    args = {
        "expected_ids": [4, 5],
        "consumed_ids": [5, 4],
        "expected_weights": [1, 1],
        "consumed_weights": [1, 2],
        "expected_denominator": 2,
        "denominator": 3,
    }
    uncertain = rollout.check_loss("actor", **args, **invalid)
    assert uncertain.status == "UNKNOWN" and "atol and rtol" in str(uncertain)
    args.update(consumed_weights=[1, float("nan")], denominator=float("inf"))
    bad = rollout.check_loss("actor", **args, **invalid)
    assert bad.coverage["loss_weights"] == bad.coverage["denominator"] == "FAIL"
    assert "id=4" in str(bad) and "not finite" in str(bad)
    unpaired = rollout.check_loss("actor", **{**args, "consumed_ids": None}, **invalid)
    assert unpaired.status == "FAIL" and "consumed[1]" in str(unpaired)


def test_cross_field_alias_is_read_once_before_checking_for_a_contradiction():
    frame = Array([1, 2])
    actor = {"current": frame, "previous": [0, 1]}
    stored = {"current": [1, 2], "previous": frame}
    report = compare(actor, stored, [10, 11])
    assert report.status == "FAIL" and report.findings[0].position == "id=10 field=previous"


@pytest.mark.sb3
def test_interleaved_field_views_can_cross_between_torch_and_numpy():
    import torch

    frames = torch.zeros(5, 2)
    actor = {"current": frames[:-1, 0], "previous": frames[1:, 1]}
    stored = {"current": frames[:-1, 1].numpy(), "previous": frames[1:, 0].numpy()}
    assert compare(actor, stored, range(4)).status == "UNKNOWN"
    assert compare(actor, {k: v.copy() for k, v in stored.items()}, range(4)).ok
