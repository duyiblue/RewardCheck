"""Run one check inside a trainer. Keep capture policy out of numerical checks."""

import os
import sys
from collections.abc import Callable
from typing import Any

from .report import Finding, Report, debugging


class RewardCheckError(RuntimeError):
    """A strict live check stopped training before the first update."""

    def __init__(self, report: Report):
        self.report = report
        super().__init__(f"RewardCheck stopped training before update 1\n{report}")


def _single_process() -> None:
    # A launcher may set WORLD_SIZE before the trainer initializes its process group.
    dist: Any = sys.modules.get("torch.distributed")
    active = dist is not None and dist.is_available() and dist.is_initialized()
    if os.environ.get("WORLD_SIZE", "1") != "1" or (active and dist.get_world_size() > 1):
        raise ValueError("strict live checks require single-process training")


class LiveCheck:
    """Record the first verdict once. A blocked update must stay blocked on retry."""

    def __init__(self, trainer: str, *, strict: bool):
        if not isinstance(strict, bool):
            raise TypeError("strict must be a boolean")
        if strict:
            _single_process()
        self.trainer = trainer
        self.strict = strict
        self.report: Report | None = None

    @property
    def pending(self) -> bool:
        return self.report is None

    def run(self, check: Callable[[], Report]) -> None:
        """Run only checker code here. Trainer calls and callbacks must propagate errors."""
        if self.report is not None:
            self._enforce()
            return
        if self.strict:
            _single_process()
        try:
            report = check()
        except Exception as exc:
            if debugging():
                raise
            report = self._error_report(exc)
        self.report = report
        self._enforce()
        stream = sys.stdout if report.ok else sys.stderr
        message = f"PASS [{report.boundary}]" if report.ok else f"before update 1\n{report}"
        try:
            print(f"RewardCheck {self.trainer} {message}", file=stream, flush=True)
        except (OSError, ValueError):
            # Closed streams and disconnected collectors must not change the verdict.
            pass

    def _enforce(self) -> None:
        if self.strict and self.report is not None and not self.report.ok:
            raise RewardCheckError(self.report) from None

    def unknown(self, reason: str) -> None:
        self.run(lambda: self._problem("UNKNOWN", reason))

    def error(self, exc: Exception) -> None:
        if debugging():
            raise exc
        self.run(lambda: self._error_report(exc))

    def _error_report(self, exc: Exception) -> Report:
        why = f"{type(exc).__name__} in live check, set REWARDCHECK_DEBUG=1 to see it"
        return self._problem("ERROR", why)

    def _problem(self, status: str, reason: str) -> Report:
        return Report((Finding(status, "capture", reason=reason),), self.trainer)
