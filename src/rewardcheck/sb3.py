"""SB3 live first-rollout check and isolated on-policy preflight."""

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from ._live import RolloutReport
from ._state import preserve_state
from .gae import check_arrays
from .report import Finding, Report, debugging

if TYPE_CHECKING:
    from ._sb3_live import FirstRollout

__all__ = ["TESTED", "FirstRollout", "check_gae", "check_rollout"]


def __getattr__(name: str) -> Any:
    # Import the native callback base only when the live adapter is requested.
    if name == "FirstRollout":
        from ._sb3_live import FirstRollout

        return FirstRollout
    raise AttributeError(name)


# Releases on which the SB3 lane ran. Other releases still run and the report says so.
TESTED = (
    *("2.0.0", "2.1.0", "2.2.1", "2.3.2", "2.4.1", "2.5.0"),
    *("2.6.0", "2.7.0", "2.7.1", "2.8.0", "2.9.0", "2.9.2"),
)
_DEBUG = "set REWARDCHECK_DEBUG=1 to see it"


def _stop(reason: str, status: str = "ERROR") -> Report:
    return Report((Finding(status, "rollout", reason=reason),), "SB3 preflight")


def _digest(model: Any) -> bytes:
    digest = sha256()
    for name, tensor in model.policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.digest()


def check_gae(make_model: Callable[[], Any], *, callbacks: Sequence[Any] = ()) -> Report:
    """Run exactly one rollout and check the stored, unnormalized GAE.

    Provide a factory for a short local simulation. We close its environment
    even on failure. The supplied callbacks run before the final observer.
    This stops before training, so on_training_end hooks may not run.
    Covers PPO, A2C and the other on-policy algorithms that keep the standard
    GAE of the rollout buffer, with any policy, vectorized environment and wrapper.
    """
    return _preflight(make_model, callbacks, full=False)


def check_rollout(make_model: Callable[[], Any], *, callbacks: Any = ()) -> RolloutReport:
    """Check raw GAE, returns and finite policy inputs on a disposable PPO or A2C.

    Accept the same callbacks as FirstRollout. This checks the same buffer
    fields, closes the environment and blocks optimization.
    """
    result = _preflight(make_model, callbacks, full=True)
    return RolloutReport(result.findings, result.boundary, result.note)


def _callbacks(callbacks: Any) -> list[Any]:
    from stable_baselines3.common.callbacks import BaseCallback, ConvertCallback

    if isinstance(callbacks, BaseCallback):
        return [callbacks]
    if callable(callbacks):
        return [ConvertCallback(callbacks)]
    return [] if callbacks is None else list(callbacks)


def _preflight(make_model: Callable[[], Any], callbacks: Any, *, full: bool) -> Report:
    try:
        release = version("stable-baselines3")
        import stable_baselines3  # noqa: F401
    except (ImportError, PackageNotFoundError):
        return _stop("check the optional SB3 dependencies")
    try:
        with preserve_state(), ExitStack() as lifetime:
            callbacks = _callbacks(callbacks)
            if any(getattr(cb, "n_calls", 0) for cb in callbacks):
                return _stop("provide fresh callbacks")
            model = make_model()
            env = model.get_env()
            if env is None:
                return _stop("missing simulation environment", "UNKNOWN")
            lifetime.callback(_close, model, env)
            if full and (release not in TESTED or not _standard(model)):
                return _stop("requires tested standard PPO or A2C and RolloutBuffer", "UNKNOWN")
            return _collect(model, callbacks, lifetime, release, full=full)
    except Exception as error:
        if debugging():
            raise
        where = "the model factory, callbacks or environment cleanup"
        return _stop(f"{type(error).__name__} in {where}, {_DEBUG}")


def _close(model: Any, original: Any) -> None:
    from stable_baselines3.common.vec_env import VecEnvWrapper

    current = model.get_env()
    parent = current
    while isinstance(parent, VecEnvWrapper) and parent is not original:
        parent = parent.venv
    try:
        if current is not None:
            current.close()
    finally:
        if parent is not original:
            original.close()


def _standard(model: Any) -> bool:
    from stable_baselines3 import A2C, PPO
    from stable_baselines3.common.buffers import RolloutBuffer
    from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm

    return (
        type(model) in (PPO, A2C)
        and type(model).collect_rollouts is OnPolicyAlgorithm.collect_rollouts
        and "collect_rollouts" not in vars(model)
        and type(model.rollout_buffer) is RolloutBuffer
        and "compute_returns_and_advantage" not in vars(model.rollout_buffer)
    )


def _collect(
    model: Any, callbacks: Sequence[Any], lifetime: ExitStack, release: str, *, full: bool
) -> Report:
    from stable_baselines3.common.buffers import RolloutBuffer
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    buffer = getattr(model, "rollout_buffer", None)
    if not isinstance(model, OnPolicyAlgorithm) or not isinstance(buffer, RolloutBuffer):
        return _stop("requires an on-policy SB3 algorithm with a rollout buffer", "UNKNOWN")
    name = "compute_returns_and_advantage"
    if getattr(type(buffer), name) is not getattr(RolloutBuffer, name) or name in vars(buffer):
        return _stop("custom advantage computation, standard GAE does not apply", "UNKNOWN")
    if buffer.gamma != model.gamma or buffer.gae_lambda != model.gae_lambda:
        return _stop("the rollout buffer does not share the model's gamma and lambda", "UNKNOWN")

    env = model.get_env()
    settings = (model.gamma, model.gae_lambda, model.n_envs, model.n_steps)
    protected = {id(p) for p in model.policy.parameters()}
    # Keep the first computation on the full buffer. Even update_locals can recompute
    # with edited inputs before on_rollout_end, and older collectors have stale locals.
    bootstrap: tuple[list[float], list[bool]] | None = None
    compute = buffer.compute_returns_and_advantage

    def record(last_values: Any, dones: Any) -> None:
        nonlocal bootstrap
        if bootstrap is None and buffer.full:
            bootstrap = _bootstrap(last_values, dones)
        compute(last_values=last_values, dones=dones)

    class Captured(Exception):
        pass

    class Observer(BaseCallback):  # type: ignore[misc]
        result: Report | None = None

        def _on_step(self) -> bool:
            return True

        def _on_rollout_end(self) -> None:
            # SB3 ignores this callback's return value. Leave before train().
            if self.result is not None:
                raise RuntimeError("repeated rollout callback")
            self.result = _snapshot(model, env, buffer, settings, bootstrap, full=full)
            raise Captured

    attempts = 0

    def block(opt: Any, *args: Any) -> None:
        nonlocal attempts
        if not any(id(p) in protected for group in opt.param_groups for p in group["params"]):
            return
        attempts += 1
        raise RuntimeError("optimizer step blocked")

    observer = Observer()
    before = _digest(model), model._n_updates, getattr(model.policy, "optimizer", None)
    guard = register_optimizer_step_pre_hook(block)
    setattr(buffer, name, record)
    try:
        model.learn(model.n_steps * model.n_envs, callback=[*callbacks, observer])
    except Captured:
        pass
    except Exception as error:
        if debugging():
            raise
        if attempts:
            return _stop("optimizer step blocked")
        return _stop(f"rollout interrupted by {type(error).__name__}, {_DEBUG}")
    else:
        return _stop("rollout ended before the observer ran")
    finally:
        vars(buffer).pop(name, None)
        try:
            lifetime.close()
        finally:
            guard.remove()
    after = _digest(model), model._n_updates, getattr(model.policy, "optimizer", None)
    if attempts or before[:2] != after[:2] or before[2] is not after[2]:
        return _stop("cannot verify zero parameter updates")
    if observer.result is None or observer.n_calls != settings[3]:
        return _stop("expected one complete rollout")
    label = f"SB3 {release} {type(model).__name__} {model.device.type.upper()}"
    if release not in TESTED:
        label += ", release outside the tested set"
    return Report(
        observer.result.findings, f"{observer.result.boundary}, {label}", observer.result.note
    )


def _bootstrap(values: Any, dones: Any) -> tuple[list[float], list[bool]]:
    import numpy as np

    return values.detach().cpu().flatten().tolist(), np.asarray(dones).tolist()


def _column(buffer: Any, name: str, shape: tuple[int, ...]) -> Any:
    import numpy as np

    arr = getattr(buffer, name, None)
    if arr is None or type(arr) not in (np.ndarray, np.ma.MaskedArray) or arr.shape != shape:
        return None
    kinds = "biuf" if name == "episode_starts" else "iuf"
    if arr.dtype.kind not in kinds or arr.itemsize > 8 or not arr.dtype.isnative:
        return None
    # SB3 converts the underlying data to Torch. A NumPy mask cannot hide it.
    return np.asarray(arr)


def _returns(actual: Any, values: Any, advantages: Any) -> Finding:
    import numpy as np

    finite = _finite_input("returns", actual)
    if finite.status != "PASS":
        return finite
    if any(x is None or x.dtype != np.float32 for x in (advantages, values, actual)):
        return Finding("UNKNOWN", "returns", reason="expected standard float32 targets and values")
    # Standard SB3 computes this exact sum and consumes both columns in train().
    with np.errstate(invalid="ignore", over="ignore"):
        expected = advantages + values
        bad = actual != expected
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


def _finite_input(name: str, values: Any) -> Finding:
    import numpy as np

    if values is None:
        return Finding("UNKNOWN", name, reason="unsupported loss input array or shape")
    bad = ~np.isfinite(values)
    if bad.any():
        t, e = np.unravel_index(bad.argmax(), bad.shape)[:2]
        return Finding("FAIL", name, f"env={e} t={t}", reason="nonfinite loss input")
    if name == "log_probs" and values.dtype != np.float32:
        return Finding("UNKNOWN", name, reason="expected standard float32 log probabilities")
    return Finding("PASS", name, reason="finite loss input")


def _snapshot(
    model: Any,
    env: Any,
    buffer: Any,
    settings: tuple[Any, ...],
    bootstrap: tuple[list[float], list[bool]] | None,
    *,
    full: bool,
) -> Report:
    if model.get_env() is not env or settings != (
        model.gamma,
        model.gae_lambda,
        model.n_envs,
        model.n_steps,
    ):
        return _stop("environment or rollout configuration replaced", "UNKNOWN")
    if buffer is not model.rollout_buffer or not buffer.full or buffer.generator_ready:
        return _stop("expected a complete, unshuffled rollout", "UNKNOWN")
    if buffer.gamma != model.gamma or buffer.gae_lambda != model.gae_lambda:
        return _stop("GAE configuration changed during rollout", "UNKNOWN")
    if bootstrap is None:
        return _stop("the advantage computation was not observed", "UNKNOWN")
    envs, steps = settings[2:]
    if buffer.buffer_size != steps or buffer.n_envs != envs:
        return _stop("rollout dimensions changed", "UNKNOWN")
    shape = (steps, envs)
    keys = ("rewards", "values", "advantages", "episode_starts")
    data = {name: _column(buffer, name, shape) for name in keys}
    if any(x is None for x in data.values()):
        issue = Finding("UNKNOWN", "gae_input", reason="unsupported GAE array or shape")
        raw = Report((issue,), "SB3 rollout end")
    else:
        raw = check_arrays(
            **data,
            last_values=bootstrap[0],
            last_dones=bootstrap[1],
            gamma=float(model.gamma),
            gae_lambda=float(model.gae_lambda),
            source="SB3 rollout end",
        )
    if not full:
        return raw
    checks = (
        _returns(_column(buffer, "returns", shape), data["values"], data["advantages"]),
        _finite_input("actions", _column(buffer, "actions", (*shape, buffer.action_dim))),
        _finite_input("log_probs", _column(buffer, "log_probs", shape)),
    )
    scope = f"rollout=1 steps={steps} envs={envs} raw GAE, returns, finite actions and log_probs"
    return Report((*raw.findings, *checks), scope, raw.note)
