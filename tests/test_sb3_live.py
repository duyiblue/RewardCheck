"""Real first rollouts with no disposable model or optimizer interception in the adapter."""

from importlib.metadata import version

import pytest

from rewardcheck import RewardCheckError

pytestmark = pytest.mark.sb3


def stale_locals():
    return version("stable-baselines3") in {"2.0.0", "2.1.0"}


@pytest.fixture
def build(request):
    import stable_baselines3 as sb3
    from stable_baselines3.common.env_util import make_vec_env

    def make(algo="PPO"):
        env = make_vec_env("Pendulum-v1", n_envs=2, seed=23, env_kwargs={"max_episode_steps": 5})
        request.addfinalizer(env.close)
        options = {"batch_size": 16, "n_epochs": 2} if algo == "PPO" else {}
        model = getattr(sb3, algo)("MlpPolicy", env, n_steps=8, seed=23, device="cpu", **options)
        steps = []
        hook = model.policy.optimizer.register_step_pre_hook(lambda *args: steps.append(1))
        request.addfinalizer(hook.remove)
        return model, steps

    return make


def callback(on_end):
    from stable_baselines3.common.callbacks import BaseCallback

    class Callback(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_end(self):
            on_end(self)

    return Callback()


@pytest.mark.parametrize("algo", ["PPO", "A2C"])
def test_once_in_two_rollouts_matches_unchecked_training(build, algo, capsys):
    import random

    import numpy as np
    import torch

    from rewardcheck.sb3 import FirstRollout

    def run(checked):
        model, steps = build(algo)
        order = []
        callbacks = [callback(lambda _: order.append(1)), callback(lambda _: order.append(2))]
        observer = FirstRollout(callbacks)
        assert observer.report is None
        model.learn(32, callback=observer if checked else callbacks)
        assert model.num_timesteps == 32 and order == [1, 2, 1, 2] and steps
        assert all(c.n_calls == 16 for c in callbacks)
        if checked:
            report = observer.report
            if stale_locals():
                assert report.status == "UNKNOWN" and "bootstrap" in str(report)
            else:
                assert report.ok, report
                assert {f.check for f in report.findings} == {
                    "gae_local",
                    "returns",
                    "actions",
                    "log_probs",
                }
                assert "steps=8 envs=2" in report.boundary
        return (
            steps,
            list(model.policy.parameters()),
            torch.get_rng_state(),
            random.getstate(),
            np.random.get_state(),
        )

    base, live = run(False), run(True)
    assert base[0] == live[0] and base[3] == live[3]
    assert all(torch.equal(x, y) for x, y in zip(base[1], live[1], strict=True))
    assert torch.equal(base[2], live[2])
    assert np.array_equal(base[4][1], live[4][1]) and base[4][2:] == live[4][2:]
    out = capsys.readouterr()
    assert (out.out + out.err).count("RewardCheck SB3") == 1


@pytest.mark.parametrize("algo", ["PPO", "A2C"])
@pytest.mark.parametrize("column", ["rewards", "advantages", "returns"])
def test_strict_gates_the_first_optimizer_step_after_callbacks(build, algo, column):
    from rewardcheck.sb3 import FirstRollout

    def edit(c):
        getattr(c.model.rollout_buffer, column)[3, 1] += 0.5

    model, steps = build(algo)
    observer = FirstRollout(callback(edit), strict=True)
    with pytest.raises(RewardCheckError) as error:
        model.learn(32, callback=observer)
    assert not steps and observer.report is error.value.report
    if stale_locals():
        assert observer.report.status == "UNKNOWN"
    else:
        assert model.num_timesteps == 16
        assert "env=1 t=3" in str(error.value)
        expected = "returns" if column == "returns" else "gae_local"
        assert any(f.check == expected and f.status == "FAIL" for f in observer.report.findings)
    with pytest.raises(RuntimeError, match="fresh"):
        model.learn(32, callback=observer)
    assert not steps


@pytest.mark.pinned
@pytest.mark.parametrize("column", ["log_probs", "actions"])
def test_nonfinite_policy_input_stops_before_optimizer(build, column):
    from rewardcheck.sb3 import FirstRollout

    def edit(c):
        getattr(c.model.rollout_buffer, column)[3, 1] = float("nan")

    model, steps = build()
    with pytest.raises(RewardCheckError, match=f"FAIL {column} env=1 t=3"):
        model.learn(32, callback=FirstRollout(callback(edit), strict=True))
    assert not steps


@pytest.mark.pinned
def test_observe_only_reports_first_fault_and_keeps_training(build, capsys):
    from rewardcheck.sb3 import FirstRollout

    def edit(c):
        if c.n_calls == 8:
            c.model.rollout_buffer.returns[2, 0] += 1

    model, steps = build()
    observer = FirstRollout(callback(edit))
    model.learn(32, callback=observer)
    assert len(steps) == 4 and observer.report.status == "FAIL"
    out = capsys.readouterr()
    assert "env=0 t=2" in out.err and out.err.count("RewardCheck SB3") == 1
    assert "PASS" not in out.out


@pytest.mark.pinned
def test_freeze_the_actual_bootstrap_before_child_callbacks(build):
    from rewardcheck.sb3 import FirstRollout

    def redo(c):
        c.locals["values"] += 0.5
        c.model.rollout_buffer.compute_returns_and_advantage(c.locals["values"], c.locals["dones"])

    model, steps = build()
    with pytest.raises(RewardCheckError, match="env=0 t=7"):
        model.learn(32, callback=FirstRollout(callback(redo), strict=True))
    assert not steps


@pytest.mark.pinned
def test_functional_callback_can_stop_collection_without_a_false_pass(build):
    from rewardcheck.sb3 import FirstRollout

    model, steps = build()
    observer = FirstRollout(lambda local, _: local["n_steps"] < 2, strict=True)
    with pytest.raises(RewardCheckError, match="before one complete rollout"):
        model.learn(32, callback=observer)
    assert model.num_timesteps == 6 and not steps and observer.report.status == "UNKNOWN"


@pytest.mark.pinned
def test_user_exception_is_never_reclassified_as_checker_error(build):
    from rewardcheck.sb3 import FirstRollout

    def crash(_):
        raise LookupError("broken callback")

    model, steps = build()
    observer = FirstRollout(callback(crash))
    with pytest.raises(LookupError, match="broken callback"):
        model.learn(32, callback=observer)
    assert observer.report is None and not steps


@pytest.mark.pinned
@pytest.mark.parametrize(
    "cause",
    ["nested", "custom", "reshape", "log_shape", "cast", "truncated", "settings", "empty", "stale"],
)
def test_unsupported_capture_never_passes(build, cause):
    from rewardcheck.sb3 import FirstRollout

    def change(c):
        b = c.model.rollout_buffer
        if cause == "reshape":
            b.returns = b.returns.flatten()
        if cause == "log_shape":
            b.log_probs = b.log_probs[..., None]
        if cause == "cast":
            b.values = b.values.astype("float64")  # silent promotion would change exact sums
        if cause == "truncated":
            b.rewards = b.rewards[:-1]
        if cause == "settings":
            c.model.gamma = 0.1

    model, steps = build()
    if cause == "custom":
        model.collect_rollouts = model.collect_rollouts
    observer = FirstRollout(callback(change), strict=True)
    if cause == "stale":
        # Simulate an upstream collector that no longer refreshes final-step locals.
        original = observer.update_locals
        observer.update_locals = lambda loc: original(loc) if loc["n_steps"] < 8 else None
    with pytest.raises(RewardCheckError, match="UNKNOWN"):
        model.learn(
            0 if cause == "empty" else 32, callback=[observer] if cause == "nested" else observer
        )
    assert not steps


@pytest.mark.pinned
def test_failed_bootstrap_copy_still_runs_original_callbacks_in_observe_mode(build, capsys):
    from rewardcheck.sb3 import FirstRollout

    model, steps = build()
    order = []
    observer = FirstRollout(callback(lambda _: order.append(1)))
    update = observer.update_locals

    def change(loc):
        if loc["n_steps"] == 8:
            loc = dict(loc, values="private")
        update(loc)

    observer.update_locals = change
    model.learn(32, callback=observer)
    assert observer.report.status == "ERROR" and order == [1, 1] and len(steps) == 4
    assert "private" not in capsys.readouterr().err
