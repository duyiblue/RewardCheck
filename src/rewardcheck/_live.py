"""Run one check inside a trainer. Keep capture policy out of numerical checks."""

import os
import sys
from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from typing import Any

from .report import Finding, Report, _requirements, debugging


@dataclass(frozen=True)
class RolloutReport(Report):
    """Evidence for one rollout. Unmeasured optional checks do not imply failure."""

    trainer: str = "SB3"

    @property
    def coverage(self) -> dict[str, str]:
        """A group passes only when all inputs required by this adapter were checked."""
        rsl = self.trainer == "RSL-RL"
        policy = ("actions", "actions_log_prob", "advantages") if rsl else ("actions", "log_probs")
        inputs = self._check_status(*policy)
        if inputs == "PASS" and any(self._check_status(k) != "PASS" for k in policy):
            inputs = "UNKNOWN"
        gae = self._check_status("gae_local", "gae_input", "finite", "bootstrap")
        timeout = self._check_status("time_outs")
        if rsl and timeout == "NOT_CHECKED" and self._check_status("reward_sum") != "NOT_CHECKED":
            timeout = "UNKNOWN"
        return {
            "gae": gae,
            # RSL-RL's GAE check reconstructs the raw signal from returns - values.
            "returns": gae if rsl else self._check_status("returns"),
            "policy_inputs": inputs,
            "observations": self._check_status("observations"),
            "timeouts": timeout,
            "reward_sum": self._check_status("reward_sum"),
            "dones": self._check_status("dones"),
            "values": self._check_status("values"),
        }

    def __str__(self) -> str:
        details = " ".join(f"{k}={v}" for k, v in self.coverage.items())
        return f"{super().__str__()}\n  coverage: {details}"


class RewardCheckError(RuntimeError):
    """A strict live check stopped training before the first update."""

    def __init__(self, report: RolloutReport):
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

    def __init__(self, trainer: str, *, strict: bool, require: Collection[str] = ()):
        if not isinstance(strict, bool):
            raise TypeError("strict must be a boolean")
        if strict:
            _single_process()
        self.trainer = trainer
        self.strict = strict
        self.require = _requirements(require, RolloutReport((), trainer=trainer).coverage)
        self.report: RolloutReport | None = None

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
            result = check()
            report = RolloutReport(result.findings, result.boundary, result.note, self.trainer)
            if self.require:
                coverage = report.coverage
                missing = tuple(
                    Finding("UNKNOWN", "coverage", reason=f"required {key}={coverage[key]}")
                    for key in self.require
                    if coverage[key] in ("UNKNOWN", "NOT_CHECKED")
                )
                if missing:
                    report = replace(report, findings=report.findings + missing)
        except Exception as exc:
            if debugging():
                raise
            report = self._error_report(exc)
        self.report = report
        self._enforce()
        stream = sys.stdout if report.ok else sys.stderr
        if report.ok:
            message = f"PASS [{report.boundary}]"
            if self.trainer == "RSL-RL":
                coverage = report.coverage
                for name in ("observations", "timeouts"):
                    message += f" {name}={coverage[name]}"
        else:
            message = f"before update 1\n{report}"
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

    def _error_report(self, exc: Exception) -> RolloutReport:
        why = f"{type(exc).__name__} in live check, set REWARDCHECK_DEBUG=1 to see it"
        return self._problem("ERROR", why)

    def _problem(self, status: str, reason: str) -> RolloutReport:
        issue = Finding(status, "capture", reason=reason)
        return RolloutReport((issue,), self.trainer, trainer=self.trainer)
