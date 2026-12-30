"""One passive check between SB3's first rollout and train()."""

from collections.abc import Collection
from typing import Any

import stable_baselines3 as sb3
from stable_baselines3.common.callbacks import CallbackList, ProgressBarCallback

from ._live import LiveCheck, RolloutReport
from .report import Report
from .sb3 import TESTED, _bootstrap, _callbacks, _snapshot, _standard


class FirstRollout(CallbackList):  # type: ignore[misc]
    """Pass callback=FirstRollout(callbacks) directly to standard PPO or A2C learn().

    A fresh instance checks raw GAE, returns and finite policy inputs once, after
    all supplied callbacks finish the first rollout. Set strict=True to stop training
    on any non-PASS result. The caller retains ownership of the model and environment.
    """

    def __init__(
        self, callbacks: Any = None, *, strict: bool = False, require: Collection[str] = ()
    ) -> None:
        super().__init__(_callbacks(callbacks))
        self._check = LiveCheck("SB3", strict=strict, require=require)
        self._bootstrap: tuple[list[float], list[bool]] | None = None
        self._capture_error: Exception | None = None

    @property
    def report(self) -> RolloutReport | None:
        """The first report, or None before the check runs."""
        return self._check.report

    def _init_callback(self) -> None:
        if self.locals or not self._check.pending:
            raise RuntimeError("use a fresh FirstRollout for each learn() call")
        super()._init_callback()

    def _on_training_start(self) -> None:
        model, root = self.model, self.locals.get("callback")
        # SB3 adds its own progress bar outside the caller's callback.
        if root is not self and not (
            type(root) is CallbackList
            and len(root.callbacks) == 2
            and root.callbacks[0] is self
            and type(root.callbacks[1]) is ProgressBarCallback
        ):
            self._check.unknown("pass callback=FirstRollout(callbacks) directly to learn()")
        elif sb3.__version__ not in TESTED or sb3.__version__ in ("2.0.0", "2.1.0"):
            self._check.unknown("SB3 release lacks a verified rollout-end bootstrap capture")
        elif not _standard(model):
            self._check.unknown("requires standard PPO or A2C collection and RolloutBuffer")
        else:
            self._env, self._buffer = model.get_env(), model.rollout_buffer
            self._settings = (model.gamma, model.gae_lambda, model.n_envs, model.n_steps)
        super()._on_training_start()

    def _on_training_end(self) -> None:
        super()._on_training_end()
        if self._check.pending:
            self._check.unknown("training ended before one complete rollout")

    def update_child_locals(self, locals_: dict[str, Any]) -> None:
        # SB3 sends one last refresh after GAE. Children can edit values or dones
        # in update_locals itself, before any on_rollout_end callback runs.
        if (
            self._check.pending
            and self.n_calls == self._settings[3]
            and locals_.get("rollout_buffer") is self._buffer
            and locals_.get("n_steps") == self.n_calls
        ):
            try:
                self._bootstrap = _bootstrap(locals_["values"], locals_["dones"])
            except Exception as exc:  # noqa: BLE001 - defer capture errors until callbacks finish
                self._capture_error = exc
        super().update_child_locals(locals_)

    def _on_rollout_end(self) -> None:
        super()._on_rollout_end()
        if self._check.pending:
            if self._capture_error is not None:
                error, self._capture_error = self._capture_error, None
                self._check.error(error)
            elif self._bootstrap is None:
                self._check.unknown("incomplete rollout or stale final bootstrap inputs")
            else:
                self._check.run(self._inspect)

    def _inspect(self) -> Report:
        result = _snapshot(
            self.model, self._env, self._buffer, self._settings, self._bootstrap, full=True
        )
        scope = f"{sb3.__version__} {type(self.model).__name__} {result.boundary}"
        return Report(result.findings, scope, result.note)
