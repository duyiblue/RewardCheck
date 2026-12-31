"""A one-unit perturbation reveals the coefficient on every term in a scalar target."""

import math

import pytest

from rewardcheck import td


def check(**changes):
    batch = {
        "rewards": [[1.0, 2, 3], [4], [5, 6, float("nan")]],
        "lengths": [3, 1, 2],
        "bootstrap": [8, None, 4],
        "allowed": [True, False, True],
        "gamma": 0.5,
        "targets": [3.75, 4, 9],
    }
    return td.check_arrays(**{**batch, **changes})


def test_independent_discount_and_mask_evidence():
    result = check()
    result.assert_ok(require=("target",))
    assert result.discounts == (0.125, 0.5, 0.25)
    assert result.coefficients == (0.125, 0, 0.25)
    assert result.deltas == (0, 0, 0)
    with pytest.raises(AssertionError, match="discount=NOT_CHECKED"):
        result.assert_ok(require=("discount", "bootstrap_coefficient"))
    check(discounts=[0.125, 0.5, 0.25], coefficients=[0.125, 0, 0.25]).assert_ok(
        require=("discount", "bootstrap_coefficient", "target")
    )
    wrong = check(discounts=[0.125, 0.5, 0.125], coefficients=[0.125, 0.5, 0.25])
    assert wrong.coverage == {"discount": "FAIL", "bootstrap_coefficient": "FAIL", "target": "PASS"}
    assert "discount draw=2 expected=0.25 observed=0.125" in str(wrong)
    assert "bootstrap_coefficient draw=1 expected=0 observed=0.5" in str(wrong)


@pytest.mark.parametrize("j", range(3))
def test_reward_intervention(j):
    row = [1, 2, 3]
    row[j] += 1
    result = check(rewards=[row, [4], [5, 6]])
    assert result.deltas == (-(0.5**j), 0, 0)
    assert "FAIL target draw=0" in str(result)
    check(rewards=[row, [4], [5, 6]], targets=[3.75 + 0.5**j, 4, 9]).assert_ok()


def test_bootstrap_intervention():
    result = check(bootstrap=[9, 1, 5])
    assert result.deltas == (-0.125, 0, -0.25)
    assert [f.position for f in result.findings if f.status == "FAIL"] == ["draw=0", "draw=2"]
    check(bootstrap=[9, 1, 5], targets=[3.875, 4, 9.25]).assert_ok()


@pytest.mark.parametrize("gamma", [0, 1])
def test_one_step_and_endpoint_discounts(gamma):
    td.check_arrays(
        rewards=[2.0, 3.0],
        lengths=[1, 1],
        bootstrap=[[4], [None]],
        allowed=[1, 0],
        gamma=gamma,
        targets=[[2 + 4 * gamma], [3.0]],
    ).assert_ok()


@pytest.mark.parametrize(
    "changes",
    [
        {"rewards": [[1], [4], [5, 6]]},
        {"lengths": [True, 1, 2]},
        {"lengths": [0, 1, 2]},
        {"lengths": []},
        {"bootstrap": [None, None, 4]},
        {"gamma": 1.5},
        {"atol": math.inf},
        {"allowed": [0.25, 0, 1]},
        {"targets": [0, 0]},
        {"targets": [[1, 2], [3, 4], [5, 6]]},
        {"targets": None},
    ],
)
def test_missing_or_ambiguous_evidence(changes):
    result = check(**changes)
    assert result.coverage["target"] == "UNKNOWN" and result.next_probe


def test_no_pass_for_shared_target_storage():
    readings = [1, 2]
    result = td.check_arrays(
        rewards=readings, lengths=[1, 1], bootstrap=None, allowed=[0, 0], gamma=1, targets=readings
    )
    assert result.status == "UNKNOWN"


def test_missing_and_nonfinite_inputs_do_not_hide_other_failures():
    result = check(rewards=[[1, math.nan, 3], [4], [5, 6]], targets=[3.75, None, 5])
    assert result.status == "FAIL"
    assert "draw=0 offset=1" in str(result)
    assert "UNKNOWN target draw=1" in str(result)
    assert "FAIL target draw=2 expected=9 observed=5" in str(result)


def test_bad_row_does_not_hide_other_rows_or_an_invalid_target():
    report = check(
        bootstrap=[[None], [None], [4]],
        targets=[[math.inf], [4, 5], [8]],
        coefficients=[[0.125], [0.5], [0.25]],
    )
    assert "FAIL target draw=0" in str(report)
    assert "UNKNOWN target draw=1" in str(report)
    assert "FAIL target draw=2 expected=9 observed=8" in str(report)
    assert "FAIL bootstrap_coefficient draw=1" in str(report)


def test_discount_does_not_need_a_boundary_or_value():
    result = check(allowed=None, bootstrap=None, discounts=[0.125, 0.5, 0.25])
    assert result.coverage["discount"] == "PASS"
    assert result.coverage["target"] == "UNKNOWN"
    assert result.deltas == (None, None, None)


@pytest.mark.parametrize(
    "changes",
    [
        {"allowed": None},
        {"gamma": None},
        {"rtol": -1},
        {"lengths": [2, 1, 2]},  # incomplete first row
    ],
)
def test_missing_inputs_cannot_hide_an_active_nonfinite_reward(changes):
    kwargs = {"lengths": [1, 1, 2], "rewards": [[math.nan], [4], [5, 6, math.nan]]}
    result = check(**{**kwargs, **changes})
    assert result.coverage["target"] == "FAIL"
    assert "FAIL target draw=0 offset=0 reward is not finite" in str(result)
    assert "draw=2 offset=2" not in str(result)  # padding
    assert result.deltas[0] is None


def test_invalid_gamma_does_not_hide_nonfinite_measurements():
    result = check(gamma=None, targets=[3, math.inf, 9], discounts=[math.nan, 0.5, 0.25])
    assert "FAIL target draw=1" in str(result)
    assert "FAIL discount draw=0" in str(result)
