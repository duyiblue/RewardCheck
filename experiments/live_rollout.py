"""Exercise live checks inside two actual training iterations, then corrupt rollout one.

Run PYTHONPATH=src python experiments/live_rollout.py --trainer sb3 --device cuda
or use --trainer rsl with rsl-rl-lib 6.1.0. Each trainer runs independently.
"""

import argparse
import io
import os
import random
from contextlib import redirect_stdout
from importlib.metadata import version

import numpy as np
import torch

from rewardcheck import RewardCheckError

STEPS = 32
REQUIRE = ("gae", "returns", "policy_inputs")


def seed():
    random.seed(23)
    np.random.seed(23)
    torch.manual_seed(23)


def train(device, optimizer, learn, expected_steps, check, fault=None):
    """Check parameter bytes and RNG state, plus the exact optimizer boundary."""
    params = [p for group in optimizer.param_groups for p in group["params"]]
    assert params and all(p.device.type == device for p in params)

    def snapshot():
        arrays = [p.detach().cpu().numpy() for p in params]
        assert all(np.isfinite(a).all() for a in arrays)
        return tuple(a.tobytes() for a in arrays)

    before = snapshot()
    calls = []
    with optimizer.register_step_pre_hook(lambda *_: calls.append(1)):
        try:
            learn()
        except RewardCheckError as exc:
            if not fault:
                raise
            assert not calls and before == snapshot()
            assert exc.report is check.report
            position = {"gae_local": f"env=0 t={STEPS - 1}", "time_outs": "t=0"}
            expected = position.get(fault, "env=1 t=3")
            assert any(
                f.check == fault and f.status == "FAIL" and f.position == expected
                for f in exc.report.findings
            ), exc.report
            print(f"{fault} {expected} blocked before optimizer step 1")
            return
    assert not fault, f"{fault} reached the optimizer"
    assert len(calls) == expected_steps, len(calls)
    if check is not None:
        check.report.assert_ok()
    after = snapshot()
    assert before != after
    algo, keys, *rest = np.random.get_state()
    gpu = torch.cuda.get_rng_state().numpy().tobytes() if device == "cuda" else None
    return (
        after,
        random.getstate(),
        algo,
        keys.tobytes(),
        rest,
        torch.get_rng_state().numpy().tobytes(),
        gpu,
    )


def sb3(device):
    from stable_baselines3 import A2C, PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env

    from rewardcheck.sb3 import FirstRollout, check_rollout

    class Writer(BaseCallback):
        def __init__(self, edit):
            super().__init__()
            self.edit = edit
            self.fired = False

        def _on_step(self):
            assert self.locals["values"].device.type == device
            return True

        def update_locals(self, data):
            super().update_locals(data)
            if data.get("n_steps") != STEPS or self.n_calls != STEPS:
                return
            if self.edit in ("locals", "gae_local"):
                # SB3 has already consumed the bootstrap. Editing only the scratch
                # tensor must be harmless, recomputing GAE from it must be detected.
                assert not data["dones"].any()
                data["values"].add_(0.5)
                if self.edit == "gae_local":
                    self.model.rollout_buffer.compute_returns_and_advantage(
                        data["values"], data["dones"]
                    )
                self.fired = True

        def _on_rollout_end(self):
            buf = self.model.rollout_buffer
            assert isinstance(buf.rewards, np.ndarray)
            if self.n_calls == STEPS and self.edit in ("returns", "log_probs", "actions"):
                column = getattr(buf, self.edit)
                column[3, 1] = np.nan
                setattr(buf, self.edit, np.ma.masked_invalid(column))
                self.fired = True

    def run(algo, checked, edit=None):
        seed()

        def make_model():
            env = make_vec_env(
                "Pendulum-v1", n_envs=8, seed=23, env_kwargs={"max_episode_steps": 13}
            )
            config = {"batch_size": 128, "n_epochs": 2} if algo is PPO else {}
            return algo("MlpPolicy", env, device=device, seed=23, n_steps=STEPS, **config)

        model = make_model()
        try:
            writer = Writer(edit)
            check = FirstRollout([writer], strict=True, require=REQUIRE) if checked else None

            def learn():
                model.learn(2 * STEPS * model.n_envs, callback=check or [writer])

            result = train(
                device,
                model.policy.optimizer,
                learn,
                8 if algo is PPO else 2,
                check,
                None if edit == "locals" else edit,
            )
            assert writer.fired == bool(edit)
            if checked:
                ci = check_rollout(make_model, callbacks=Writer(edit))
                assert ci.findings == check.report.findings, ci
                assert ci.coverage == check.report.coverage, ci
            return result
        finally:
            model.get_env().close()

    for algo in (PPO, A2C):
        baseline = run(algo, False)
        for edit in (None, "locals", "gae_local", "returns", "log_probs", "actions"):
            result = run(algo, True, edit)
            if result is not None:
                assert result == baseline
        print(
            f"{algo.__name__} CI/live findings match, parameters and RNG identical after 2 updates"
        )


def rsl(device):
    from rsl_rl.env import VecEnv
    from rsl_rl.runners import OnPolicyRunner
    from tensordict import TensorDict

    class Joints(VecEnv):
        def __init__(self, truncate):
            self.num_envs, self.num_actions, self.max_episode_length = 2048, 4, 12
            self.device, self.cfg, self.step_dt = device, {}, 0.05
            self.slots = torch.arange(self.num_envs, device=device)
            self.episode_length_buf = torch.full_like(self.slots, self.max_episode_length - 1)
            self.q = torch.randn(self.num_envs, self.num_actions, device=device) * 0.1
            self.v = torch.zeros_like(self.q)
            self.truncate = truncate
            self.timeouts = []

        @property
        def unwrapped(self):
            return self

        def get_observations(self):
            return TensorDict({"policy": torch.cat((self.q, self.v), -1)}, [self.num_envs])

        def step(self, actions):
            assert actions.device.type == device
            self.v = 0.98 * self.v + self.step_dt * (actions.clamp(-1, 1) - self.q.sin())
            self.q += self.step_dt * self.v
            reward = -(self.q.square() + 0.01 * actions.square()).mean(-1)
            self.episode_length_buf += 1
            done = self.episode_length_buf == self.max_episode_length
            self.episode_length_buf.masked_fill_(done, 0)
            self.q = torch.where(done[:, None], 0.1 * torch.randn_like(self.q), self.q)
            self.v.masked_fill_(done[:, None], 0)
            timeout = done & (self.slots % 2 == 0)
            # All slots end together. A one-element flag broadcasts across both
            # true terminations and timeouts without triggering a PyTorch error.
            flags = timeout[:1] if self.truncate else timeout
            self.timeouts.append(flags)
            return self.get_observations(), reward, done.float(), {"time_outs": flags.float()}

    def run(checked, truncate=False):
        seed()
        model = {"class_name": "MLPModel", "hidden_dims": [64, 64], "activation": "elu"}
        alg = {"class_name": "PPO", "num_learning_epochs": 2, "num_mini_batches": 2}
        if checked:
            alg.update(
                class_name="rewardcheck.rsl_rl:CheckedPPO",
                rewardcheck_strict=True,
                rewardcheck_require=[*REQUIRE, "observations", "reward_sum", "timeouts"],
            )
        cfg = {
            "num_steps_per_env": STEPS,
            "save_interval": 100,
            "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
            "algorithm": alg,
            "actor": {**model, "distribution_cfg": {"class_name": "GaussianDistribution"}},
            "critic": model,
        }
        env = Joints(truncate)
        with redirect_stdout(io.StringIO()):
            runner = OnPolicyRunner(env, cfg, log_dir=None, device=device)
        ppo = runner.alg
        assert ppo.storage.rewards.device.type == device
        result = train(
            device,
            ppo.optimizer,
            lambda: runner.learn(2),
            8,
            ppo if checked else None,
            "time_outs" if truncate else None,
        )
        assert torch.stack(env.timeouts).any()
        return result

    baseline = run(False)
    observed = run(True)
    assert baseline == observed
    print("RSL-RL parameters and RNG identical after 2 updates")
    run(True, truncate=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", choices=("sb3", "rsl"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    package = "stable-baselines3" if args.trainer == "sb3" else "rsl-rl-lib"
    hardware = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
    print(f"{package} {version(package)}, torch {torch.__version__}, {hardware}")
    (sb3 if args.trainer == "sb3" else rsl)(args.device)
