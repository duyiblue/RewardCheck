"""Controlled changes to a multi-version response and a checkpoint's work ledger."""

from dataclasses import replace

import pytest

from rewardcheck.async_rollout import Event, Span, Use, Work, check_resume, check_versions

STEPS = {"v10": 10, "v11": 11}
PREFIX = Span("r", 1, 0, 3, "v10", ready=10)
TAIL = Span("r", 1, 3, 5, "v11", ready=11)
USE = Use("r", 1, step=11, length=5)


def versions(spans=(TAIL, PREFIX), uses=(USE,), steps=STEPS):
    return check_versions(spans, steps, uses, max_age=1)


def test_age_is_per_segment_and_per_use_after_aligning_attempts():
    # The rejected attempt and the other request reuse offsets, never their clocks.
    other = Span("s", 1, 0, 2, "v11", ready=11)
    spans = [TAIL, replace(PREFIX, attempt=0), other, PREFIX]
    uses = [Use("s", 1, 12, 2), USE]
    versions(spans, uses).assert_ok(require=("intervals", "age", "availability"))
    late = versions(spans, [*uses, replace(USE, step=12)])
    faults = [f for f in late.findings if f.status == "FAIL"]
    assert len(faults) == 1
    assert faults[0].position == "request=r attempt=1 step=12 token=0 version=v10"
    assert (faults[0].check, faults[0].expected, faults[0].observed) == ("age", 1, 2)
    versions(spans, uses).assert_ok()


@pytest.mark.parametrize(
    ("spans", "reason", "token"),
    [
        ([replace(PREFIX, start=1), TAIL], "gap", 0),
        ([PREFIX, replace(TAIL, start=4)], "gap", 3),
        ([PREFIX, replace(TAIL, start=2)], "overlap", 2),
        ([PREFIX, replace(TAIL, start=0)], "overlap", 0),
        ([PREFIX, replace(TAIL, end=3)], "invalid", 3),
        ([PREFIX, replace(TAIL, end=6)], "length", 5),
        ([PREFIX, replace(TAIL, attempt=0)], "length", 3),
    ],
)
def test_continuation_offsets_use_independent_length(spans, reason, token):
    report = versions(spans)
    failure = next(f for f in report.findings if f.status == "FAIL")
    assert failure.check == "intervals" and reason in failure.reason
    assert f"token={token}" in failure.position
    with pytest.raises(AssertionError, match="intervals=FAIL"):
        report.assert_ok(require=("intervals",))


def test_future_revision_and_impossible_ready_times_are_separate():
    early = versions(uses=[replace(USE, step=10)])
    assert early.coverage == {"intervals": "PASS", "age": "FAIL", "availability": "FAIL"}
    assert "future" in str(early) and "token=3" in str(early)
    for ready in (10, 12):
        wrong = versions([PREFIX, replace(TAIL, ready=ready)])
        assert wrong.coverage == {"intervals": "PASS", "age": "PASS", "availability": "FAIL"}


def test_partial_capture_does_not_hide_a_stale_prefix():
    report = versions(steps={"v10": 10}, uses=[replace(USE, step=12)])
    assert report.coverage["age"] == "FAIL"
    assert any(f.status == "UNKNOWN" and "token=3" in f.position for f in report.findings)
    assert report.next_probe in str(report)


def test_availability_is_optional_but_incomplete_capture_cannot_pass():
    no_clock = versions([replace(p, ready=None) for p in (TAIL, PREFIX)])
    no_clock.assert_ok(require=("age", "intervals"))
    with pytest.raises(AssertionError, match="availability=NOT_CHECKED"):
        no_clock.assert_ok(require=("availability",))
    assert versions([replace(PREFIX, ready=None), TAIL]).coverage["availability"] == "UNKNOWN"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spans": []},
        {"uses": []},
        {"uses": [replace(USE, attempt=7)]},
        {"uses": [replace(USE, length=None)]},
        {"uses": [replace(USE, step=True)]},
        {"spans": [PREFIX, replace(TAIL, version=None)]},
        {"steps": None},
        {"steps": {"v10": False, "v11": 11}},
    ],
)
def test_incomplete_clocks_coordinates_or_lengths_are_unknown(kwargs):
    assert versions(**kwargs).status == "UNKNOWN"


PLAN = [
    Work("a", "committed", 1, updates=(9,)),
    Work("b", "retained", 2),
    Work("c", "regenerate", 1),
    Work("d", "discardable", 3),
]
EVENTS = [
    Event("c", 2, kind="attempt"),
    Event("c", 3, kind="attempt"),
    Event("c", 3, update=12),
    Event("b", 2, update=11),
]


def resume(events=EVENTS, plan=PLAN, reuse=1):
    return check_resume(plan, events, reuse=reuse, checkpoint_step=10)


def test_retries_do_not_commit_and_reuse_needs_distinct_updates():
    resume().assert_ok(require=("membership", "attempts", "commits", "boundary"))
    resume([*EVENTS, Event("d", 3, 11)]).assert_ok()
    more = [*EVENTS, Event("a", 1, 12), Event("b", 2, 12)]
    resume(more, reuse=2).assert_ok()
    stale = resume(more)
    assert stale.coverage["commits"] == "FAIL"
    assert "request=a" in str(stale) and "request=b" in str(stale)
    replay = resume([*EVENTS, Event("b", 2, 11)], reuse=2)
    assert "duplicate" in str(replay) and "update=11" in str(replay)


@pytest.mark.parametrize(
    ("replacement", "check", "key"),
    [
        ([], "membership", "b"),
        ([Event("x", 2, 11)], "membership", "x"),
        ([Event("b", 1, 11)], "attempts", "b"),
        ([Event("b", 2, 10)], "boundary", "b"),
        ([Event("b", 2, 11), Event("c", 4, 13)], "attempts", "c"),
    ],
)
def test_recovery_fault_and_repair(replacement, check, key):
    bad = resume(EVENTS[:-1] + replacement, reuse=2)
    assert any(
        f.status == "FAIL" and f.check == check and f"request={key}" in f.position
        for f in bad.findings
    )
    resume().assert_ok()


def test_regenerated_work_cannot_commit_the_cancelled_attempt():
    bad = resume([Event("c", 1, 12), EVENTS[-1]])
    assert "FAIL attempts request=c attempt=1" in str(bad)
    before = [replace(PLAN[0], updates=(11,)), *PLAN[1:]]
    assert resume(plan=before).coverage["boundary"] == "FAIL"


def test_missing_manifest_still_exposes_duplicate_commits():
    missing = resume(plan=None)
    assert missing.coverage["membership"] == missing.status == "UNKNOWN"
    double = resume([*EVENTS, Event("c", 2, 12)], plan=None, reuse=2)
    assert double.coverage["membership"] == "UNKNOWN"
    assert double.coverage["commits"] == "FAIL"
    assert "duplicate" in str(double)


def test_no_log_no_work_or_ambiguous_records_cannot_certify_resume():
    assert resume(events=None).status == "UNKNOWN"
    assert resume(events=[]).coverage["membership"] == "FAIL"
    assert resume(events=[], plan=[]).status == "UNKNOWN"
    assert resume(plan=[*PLAN, PLAN[0]]).status == "UNKNOWN"
    assert resume([*EVENTS, Event("b", 2, kind="other")]).status == "UNKNOWN"
    with pytest.raises(AssertionError, match="boundary=NOT_CHECKED"):
        check_resume(PLAN, EVENTS, reuse=1).assert_ok(require=("boundary",))


def test_partial_spans_still_expose_a_known_overlap_without_guessing_about_missing_tokens():
    hole = replace(TAIL, start=None, end=None)
    assert versions([PREFIX, hole]).status == "UNKNOWN"
    bad = versions([PREFIX, replace(TAIL, start=2, end=4), hole])
    faults = [f for f in bad.findings if f.status == "FAIL"]
    assert len(faults) == 1 and faults[0].reason == "overlap"
    assert "token=2" in faults[0].position


def test_regenerated_attempt_must_be_in_the_supplied_attempt_log():
    report = resume([*EVENTS[:2], Event("c", 99, 12), EVENTS[-1]])
    assert report.coverage["attempts"] == "FAIL"
    assert "request=c attempt=99" in str(report)
    resume(events=EVENTS[2:]).assert_ok()  # only commits were recorded


def test_permitted_drop_does_not_certify_unmeasured_attempts_or_update_numbers():
    result = resume(plan=[PLAN[-1]], events=[])
    result.assert_ok(require=("membership", "commits"))
    assert result.coverage["attempts"] == result.coverage["boundary"] == "NOT_CHECKED"
    with pytest.raises(AssertionError, match="boundary=NOT_CHECKED"):
        result.assert_ok(require=("boundary",))


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_invalid_clock_or_reuse_configuration(bad):
    with pytest.raises(ValueError, match="max_age"):
        check_versions([PREFIX], STEPS, [USE], max_age=bad)
    with pytest.raises(ValueError, match="reuse"):
        resume(reuse=bad)
    with pytest.raises(ValueError, match="checkpoint_step"):
        check_resume(PLAN, EVENTS, checkpoint_step=bad)
