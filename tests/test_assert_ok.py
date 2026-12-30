"""Public assertions on trainer, parity and component reports, including optimized Python."""

import subprocess
import sys

import pytest

from rewardcheck import Finding, Report, gae, rollout, terms
from rewardcheck.parity.compare import Result as ParityResult


@pytest.mark.parametrize("status", ["UNKNOWN", "ERROR", "FAIL"])
def test_assertion_identifies_the_boundary_and_stored_contradiction(status):
    report = Report((Finding(status, "reward_sum", "env=2 t=4", 3, 1),), "pre-GAE")
    with pytest.raises(AssertionError) as raised:
        report.assert_ok()
    assert str(raised.value) == str(report)
    assert f"{status} reward_sum env=2 t=4 expected=3 observed=1 delta=-2" in str(raised.value)


def test_no_findings_is_not_a_success():
    with pytest.raises(AssertionError, match="UNKNOWN"):
        Report(()).assert_ok()


def test_optional_payment_must_run_if_required():
    batch = {"terms": {"goal": [0, 1]}, "rewards": [0, 1]}
    result = terms.check_arrays(**batch)
    assert result.assert_ok() is None and result.ok
    with pytest.raises(AssertionError, match="payments=NOT_CHECKED"):
        result.assert_ok(require=("sum", "payments"))
    assert result.ok  # requiring evidence did not change the underlying claim
    paid = terms.check_arrays(**batch, payments={"goal": terms.Payment([0, 1])})
    assert paid.assert_ok(require=["sum", "payments"]) is None


def test_selecting_a_passing_category_does_not_hide_an_independent_failure():
    result = terms.check_arrays(
        terms={"goal": [0]}, rewards=[0], payments={"goal": terms.Payment([1])}
    )
    assert result.coverage == {"sum": "PASS", "payments": "FAIL"}
    with pytest.raises(AssertionError, match="FAIL reward_payment env=0 t=0") as caught:
        result.assert_ok(require=("sum",))
    assert result.next_probe in str(caught.value)


def test_required_evidence_is_result_specific():
    report = gae.check_arrays(
        rewards=[1], values=[0], advantages=[1], dones=[1], gamma=1, gae_lambda=1
    )
    report.assert_ok()
    with pytest.raises(ValueError, match="unknown coverage"):
        report.assert_ok(require=("sum",))
    compared = ParityResult((Finding("PASS", "parity"),))
    compared.assert_ok(require=("scores",))
    with pytest.raises(AssertionError, match="sampling=UNKNOWN, correction=NOT_CHECKED"):
        compared.assert_ok(require=("sampling", "correction"))
    with pytest.raises(ValueError, match="samplng"):
        compared.assert_ok(require=("samplng",))
    missing = rollout.check_observations([0], [1], actor_ids=[2], stored_ids=[2])
    with pytest.raises(AssertionError) as caught:
        missing.assert_ok(require=("observations",))
    assert str(caught.value).count(missing.next_probe) == 1


@pytest.mark.parametrize("bad", ["sum", "", None, True, iter(["payments"])])
def test_require_cannot_silently_skip_a_name(bad):
    with pytest.raises(TypeError, match="collection"):
        Report((Finding("PASS", "test"),)).assert_ok(require=bad)


def test_assertion_survives_optimized_python(tmp_path):
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-O",
            "-c",
            "from rewardcheck import Report; Report(()).assert_ok()",
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and "AssertionError: UNKNOWN" in proc.stderr
