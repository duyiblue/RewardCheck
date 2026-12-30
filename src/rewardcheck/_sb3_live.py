"""One passive check between SB3's first rollout and train()."""

from typing import Any

import numpy as np
import stable_baselines3 as sb3
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    ConvertCallback,
    ProgressBarCallback,
)
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm

from ._live import LiveCheck
from .report import Finding, Report
from .sb3 import TESTED, _snapshot


def _returns(buffer: Any) -> Finding:
    # Standard SB3 computes this exact float32 sum and consumes both columns in train().
    actual = buffer.returns
    if getattr(actual, "shape", None) != buffer.values.shape:
        return Finding("UNKNOWN", "returns", reason="returns must match the rollout shape")
    if any(x.dtype != np.float32 for x in (buffer.advantages, buffer.values, actual)):
        return Finding("UNKNOWN", "returns", reason="expected standard float32 targets and values")
    with np.errstate(invalid="ignore", over="ignore"):
        expected = buffer.advantages + buffer.values
        bad = ~np.isfinite(actual) | (actual != expected)
    if not bad.any():
        return Finding("PASS", "returns", reason="returns match raw advantages plus values")
    t, e = np.unravel_index(bad.argmax(), bad.shape)
    return Finding(
        "FAIL",
        "returns",
        f"env={e} t={t}",
        float(expected[t, e]),
        float(actual[t, e]),
        "check writes to returns, advantages and values after GAE",
    )


def _loss_inputs(buffer: Any) -> tuple[Finding, ...]:
    checks = [_returns(buffer)]
    for name in ("actions", "log_probs"):
        values = getattr(buffer, name)
        shape = buffer.values.shape + ((buffer.action_dim,) if name == "actions" else ())
        if getattr(values, "shape", None) != shape:
            checks.append(Finding("UNKNOWN", name, reason="unexpected rollout layout"))
            continue
        bad = ~np.isfinite(values)
        if bad.any():
            t, e = np.unravel_index(bad.argmax(), bad.shape)[:2]
            checks.append(Finding("FAIL", name, f"env={e} t={t}", reason="nonfinite policy input"))
        else:
            checks.append(Finding("PASS", name, reason="finite policy input"))
    return tuple(checks)


class FirstRollout(CallbackList):  # type: ignore[misc]
    """Pass callback=FirstRollout(callbacks) directly to standard PPO or A2C learn().

    A fresh instance checks raw GAE, returns and finite policy inputs once, after
    all supplied callbacks finish the first rollout. Set strict=True to stop training
    on any non-PASS result. The caller retains ownership of the model and environment.
    """

    def __init__(self, callbacks: Any = None, *, strict: bool = False) -> None:
        if isinstance(callbacks, BaseCallback):
            callbacks = [callbacks]
        elif callable(callbacks):
            callbacks = [ConvertCallback(callbacks)]
        super().__init__([] if callbacks is None else list(callbacks))
        self._check = LiveCheck("SB3", strict=strict)

    @property
    def report(self) -> Report | None:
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
        elif (
            type(model) not in (sb3.PPO, sb3.A2C)
            or type(model).collect_rollouts is not OnPolicyAlgorithm.collect_rollouts
            or "collect_rollouts" in vars(model)
            or type(model.rollout_buffer) is not RolloutBuffer
            or "compute_returns_and_advantage" in vars(model.rollout_buffer)
        ):
            self._check.unknown("requires standard PPO or A2C collection and RolloutBuffer")
        else:
            self._env, self._buffer = model.get_env(), model.rollout_buffer
            self._settings = (model.gamma, model.gae_lambda, model.n_envs, model.n_steps)
        super()._on_training_start()

    def _on_training_end(self) -> None:
        super()._on_training_end()
        if self._check.pending:
            self._check.unknown("training ended before one complete rollout")

    def _on_rollout_end(self) -> None:
        if not self._check.pending:
            super()._on_rollout_end()
            return

        data = self.locals
        if (
            data.get("rollout_buffer") is not self._buffer
            or data.get("n_steps") != self.n_calls
            or self.n_calls != self._settings[3]
            or data.get("values") is None
            or data.get("dones") is None
        ):
            self._check.unknown("incomplete rollout or stale final bootstrap inputs")
            super()._on_rollout_end()
            return

        # Child callbacks can edit both locals and storage. Keep the actual bootstrap
        # and inspect storage only after the last child has finished.
        try:
            final = data["values"].detach().cpu().flatten().tolist()
            dones = data["dones"].tolist()
        except Exception as error:  # noqa: BLE001 - isolate capture errors, never callback failures
            self._check.error(error)
            super()._on_rollout_end()
            return
        super()._on_rollout_end()
        self._check.run(lambda: self._inspect(final, dones))

    def _inspect(self, final: list[float], dones: list[bool]) -> Report:
        b = self._buffer
        _, _, envs, steps = self._settings
        scope = f"{sb3.__version__} {type(self.model).__name__} rollout=1 steps={steps} envs={envs}"
        columns = (b.rewards, b.values, b.advantages, b.episode_starts)
        if (
            b.buffer_size != steps
            or b.n_envs != envs
            or any(getattr(x, "shape", None) != (steps, envs) for x in columns)
        ):
            return Report((Finding("UNKNOWN", "rollout", reason="rollout shape changed"),), scope)
        result = _snapshot(
            self.model, self._env, b, self._settings, [(final, dones)], extra_checks=_loss_inputs
        )
        scope += " raw GAE, returns, finite actions and log_probs"
        return Report(result.findings, scope, result.note)
