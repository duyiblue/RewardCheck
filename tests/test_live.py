"""Exercise live reporting without importing a trainer."""

import sys
from io import StringIO
from types import SimpleNamespace

import pytest

from rewardcheck import Finding, Report, RewardCheckError
from rewardcheck._live import LiveCheck


def test_once_and_only_once_even_after_a_second_request(capsys):
    guard = LiveCheck("trainer", strict=True)
    assert guard.pending and guard.report is None
    report = Report((Finding("PASS", "gae_local"),), "rollout=1 steps=10")
    guard.run(lambda: report)
    guard.run(lambda: pytest.fail("ran twice"))
    assert guard.report is report and not guard.pending
    assert capsys.readouterr().out.splitlines() == ["RewardCheck trainer PASS [rollout=1 steps=10]"]


def test_unknown_stops_strict_training_including_retries(capsys):
    guard = LiveCheck("trainer", strict=True)
    with pytest.raises(RewardCheckError, match="bootstrap missing") as raised:
        guard.unknown("bootstrap missing")
    assert raised.value.report is guard.report
    with pytest.raises(RewardCheckError, match="UNKNOWN capture"):
        guard.run(lambda: pytest.fail("cannot pass on a retry"))
    assert capsys.readouterr() == ("", "")


def test_invalid_policy_is_a_configuration_error():
    with pytest.raises(TypeError, match="boolean"):
        LiveCheck("trainer", strict="false")


def test_no_strict_distributed_stopping(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    LiveCheck("trainer", strict=False)
    with pytest.raises(ValueError, match="single-process"):
        LiveCheck("trainer", strict=True)
    monkeypatch.delenv("WORLD_SIZE")
    guard = LiveCheck("trainer", strict=True)
    distributed = SimpleNamespace(
        is_available=lambda: True, is_initialized=lambda: True, get_world_size=lambda: 2
    )
    monkeypatch.setitem(sys.modules, "torch.distributed", distributed)
    with pytest.raises(ValueError, match="single-process"):
        guard.run(lambda: pytest.fail("no rank-local strict checks"))


@pytest.mark.parametrize("capture", [False, True])
def test_internal_errors_are_sanitized_and_never_pass(capsys, monkeypatch, capture):
    def fault():
        raise ValueError("private value")

    def run(guard):
        if capture:
            guard.error(ValueError("private value"))
        else:
            guard.run(fault)

    monkeypatch.delenv("REWARDCHECK_DEBUG", raising=False)
    observed = LiveCheck("trainer", strict=False)
    run(observed)
    assert observed.report.status == "ERROR"
    err = capsys.readouterr().err
    assert "ValueError" in err and "private value" not in err
    with pytest.raises(RewardCheckError, match="ERROR capture") as exc:
        run(LiveCheck("trainer", strict=True))
    assert "private value" not in str(exc.value)
    monkeypatch.setenv("REWARDCHECK_DEBUG", "1")
    with pytest.raises(ValueError, match="private value"):
        run(LiveCheck("trainer", strict=False))


def test_interrupt_is_never_swallowed():
    def interrupt():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        LiveCheck("trainer", strict=False).run(interrupt)


@pytest.mark.parametrize("status,stream", [("PASS", "stdout"), ("FAIL", "stderr")])
@pytest.mark.parametrize("broken", ["write", "flush", "closed"])
def test_broken_logging_cannot_abort_training_or_lose_the_report(
    monkeypatch, status, stream, broken
):
    def disconnected(*args):
        raise BrokenPipeError

    sink = StringIO()
    if broken == "closed":
        sink.close()
    else:
        setattr(sink, broken, disconnected)
    guard = LiveCheck("SB3", strict=False)
    with monkeypatch.context() as patch:
        patch.setattr(sys, stream, sink)
        guard.run(lambda: Report((Finding(status, "returns"),)))
        guard.run(lambda: pytest.fail("logging failure triggered another check"))
    assert guard.report.status == status
