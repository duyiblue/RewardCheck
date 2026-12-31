"""A fixed target after a replaced packed sample or episode."""

from dataclasses import replace

import pytest

from rewardcheck import isolation

A, ALT, B = [2, 3], [2, 5], [1, 4, 8]
REQUIRE = ("control", "intervention", "target_isolation")


def probe(run, boundary="independent", **kwargs):
    return isolation.check(
        run=run, prefix=A, alternate_prefix=ALT, target=B, boundary=boundary, **kwargs
    )


def packed(prefix, target, *, leak=False):
    # The second and third queries can wrongly attend to the previous sample.
    ids, positions = [42, 40, 41], [2, 0, 1]  # stored out of order
    scores = [sum(target[: i + 1]) + (sum(prefix) if i and leak else 0) for i in positions]
    return isolation.Capture(
        prefix, [target[i] for i in positions], ids, positions, scores, "model-3/eval/start"
    )


def test_packed_scores_align_by_id_and_report_first_change_in_logical_order():
    calls = []

    def run(prefix, target):
        calls.append((prefix, target))
        trace = packed(prefix, target, leak=leak)
        if len(calls) % 3 == 1:
            return trace
        return replace(
            trace,
            ids=trace.ids[::-1],
            positions=trace.positions[::-1],
            target=trace.target[::-1],
            outputs=trace.outputs[::-1],
        )

    for leak in (False, True, False):
        report = probe(run)
        assert calls[-3:] == [(A, B), (A, B), (ALT, B)]
        if leak:
            assert report.coverage == {
                "control": "PASS",
                "intervention": "PASS",
                "target_isolation": "FAIL",
            }
            fault = next(f for f in report.findings if f.status == "FAIL")
            assert fault.position == "id=41 position=1"
            assert (fault.expected, fault.observed) == (10, 12)
            with pytest.raises(AssertionError, match="target_isolation=FAIL"):
                report.assert_ok(require=REQUIRE)
        else:
            report.assert_ok(require=REQUIRE)
            assert not report.next_probe


def test_recurrent_reset_and_intentional_carry_with_recycled_buffers():
    output = [[0, 0] for _ in B]

    def recurrent(prefix, target):
        state = sum(prefix)
        if reset:
            state = 0
        for i, x in enumerate(target):
            state += x
            output[i][1] = state
        ids = [(0, 3, 11, t) for t in range(len(target))]
        return isolation.Capture(prefix, target, ids, range(len(target)), output, "v1/eval")

    reset = True
    probe(recurrent).assert_ok(require=REQUIRE)
    reset = False
    failed = probe(recurrent)
    assert failed.status == "FAIL"
    assert "worker=0 env=3 episode=11 t=0 position=0 component=1" in str(failed)
    allowed = probe(recurrent, boundary="continuation")
    allowed.assert_ok(require=("control", "intervention"))
    with pytest.raises(AssertionError, match="target_isolation=NOT_CHECKED"):
        allowed.assert_ok(require=REQUIRE)


@pytest.mark.parametrize(
    "changes",
    [
        {"prefix": A},  # alternate truncated away
        {"prefix": [1]},
        {"target": [9, 1, 4]},
        {"positions": [0, 1, 2]},
        {"ids": [42, 40, 42]},
        {"ids": [42, 40, 43]},
        {"ids": None},
        {"context": "v2/eval/start"},
        {"context": ""},
        {"outputs": [8, 1]},
        {"outputs": [8, 1, float("nan")]},
        {"outputs": [[8], [1], [4]]},
    ],
)
def test_uncontrolled_intervention_never_looks_like_a_leak_or_pass(changes):
    def run(prefix, target):
        trace = packed(prefix, target, leak=True)
        return replace(trace, **changes) if prefix == ALT else trace

    report = probe(run)
    assert report.status == "UNKNOWN" and report.next_probe
    assert report.coverage["control"] == "PASS"
    with pytest.raises(AssertionError, match="target_isolation=UNKNOWN"):
        report.assert_ok(require=REQUIRE)


def test_a_change_outside_the_repeat_noise_is_needed():
    def run(prefix, target):
        return replace(packed(prefix, target), outputs=[0.0, 0.0, next(values)])

    for repeat, alternate, expected in [
        (2, 8, "UNKNOWN"),
        (1, 2, "UNKNOWN"),
        (1, 3, "FAIL"),
        (0, 1, "PASS"),
    ]:
        values = iter([0, repeat, alternate])
        report = probe(run, atol=1, rtol=0)
        assert report.status == report.coverage["target_isolation"] == expected
        assert report.coverage["control"] == ("UNKNOWN" if repeat > 1 else "PASS")


@pytest.mark.parametrize("kwargs", [{"atol": -1}, {"rtol": float("inf")}, {"boundary": "typo"}])
def test_invalid_rule_does_not_execute_fixture(kwargs):
    assert probe(lambda *_: pytest.fail("called"), **kwargs).status == "UNKNOWN"


def test_empty_evidence():
    def empty(prefix, target):
        return isolation.Capture(prefix, [], [], [], [], "v1/eval")

    assert probe(empty).status == "UNKNOWN"


def test_callback_error_is_private_and_preserves_completed_control(monkeypatch):
    def run(prefix, target):
        if prefix == ALT:
            raise RuntimeError("private prompt")
        return packed(prefix, target)

    monkeypatch.delenv("REWARDCHECK_DEBUG", raising=False)
    report = probe(run)
    assert "private" not in str(report)
    assert report.coverage["control"] == "PASS"
    assert report.coverage["intervention"] == report.status == "ERROR"
    monkeypatch.setenv("REWARDCHECK_DEBUG", "1")
    with pytest.raises(RuntimeError, match="private prompt"):
        probe(run)
