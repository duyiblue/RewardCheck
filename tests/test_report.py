from rewardcheck import Finding, Report
from rewardcheck.grpo import Capture, assess


def test_error_has_priority_and_unknown_blocks():
    items = tuple(Finding(s, "test") for s in ["PASS", "UNKNOWN", "FAIL", "ERROR"])
    for end, status in enumerate(["UNKNOWN", "PASS", "UNKNOWN", "FAIL", "ERROR"]):
        r = Report(items[:end], "observation")
        assert r.status == status and r.ok == (end == 1)
        assert "observation" in str(r)
    assert not Report((Finding("UNRECOGNIZED", "test"),)).ok


def test_optional_checks_are_not_counted():
    a, b = ("q", "left"), ("q", "right")
    arm = Capture([(a, 0), (b, 1)], None, [(b, 0.5), (a, -0.5)], "digest")
    report = assess({"q": ["left", "right"]}, arm, scale_rewards="none")
    assert report.ok
    assert [f.check for f in report.findings] == ["identity", "advantage"]
    assert "compute_loss entry" in str(report)
    assert "untested" in report.boundary


def test_truncated_batch_shows_the_decisive_violation_without_reordering_evidence():
    partial = (Finding("UNKNOWN", "mask"),) * 40
    late = Finding("FAIL", "reward_sum", "env=42 t=17")
    report = Report((*partial, late))
    assert "FAIL reward_sum env=42 t=17" in str(report)
    assert report.findings[-1] is late and "21 more" in str(report)
