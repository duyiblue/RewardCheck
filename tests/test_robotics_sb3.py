"""Audit a real Pendulum-v1 PPO rollout across the supported SB3 releases (-m sb3)."""

from contextlib import ExitStack
from copy import deepcopy

import pytest

pytestmark = pytest.mark.sb3


def collect(*, reset_as_terminal=False):
    import gymnasium as gym
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    from rewardcheck import gae
    from rewardcheck.sb3 import check_gae

    class Costs(gym.Wrapper):
        def step(self, action):
            # Pendulum charges for pre-step angle and velocity, and the applied torque.
            angle, speed = self.unwrapped.state
            obs, reward, terminated, truncated, info = self.env.step(action)
            wrapped = (angle + np.pi) % (2 * np.pi) - np.pi
            info["costs"] = (-(wrapped**2), -0.1 * speed**2, -0.001 * self.unwrapped.last_u**2)
            return obs, reward, terminated, truncated, info

    frames, actions, costs = [], [], []
    external, endings, next_values = [], [], []

    class Capture(BaseCallback):
        @torch.no_grad()
        def _on_step(self):
            # This callback precedes SB3's addition of gamma * V(terminal_observation).
            infos, new_obs = self.locals["infos"], self.locals["new_obs"]
            external.append(self.locals["rewards"].copy())
            endings.append(self.locals["dones"].copy())
            costs.append([info["costs"] for info in infos])
            following = new_obs.copy()
            for e, info in enumerate(infos):
                if info["TimeLimit.truncated"]:
                    following[e] = info["terminal_observation"]
                    if reset_as_terminal and self.n_calls == 6 and e == 0:
                        info["terminal_observation"] = new_obs[e].copy()
            values = self.model.policy.predict_values(torch.as_tensor(following))
            next_values.append(values.flatten().numpy())
            return True

    def make_model():
        env = DummyVecEnv(
            [
                lambda: Costs(gym.make("Pendulum-v1", max_episode_steps=3)),
                lambda: Costs(gym.make("Pendulum-v1", max_episode_steps=5)),
            ]
        )
        model = PPO(
            "MlpPolicy",
            env,
            n_steps=8,
            batch_size=8,
            device="cpu",
            seed=23,
            policy_kwargs={"net_arch": [8, 8], "log_std_init": 1.0},
        )
        hooks.enter_context(
            model.policy.register_forward_pre_hook(
                lambda module, args: frames.append(args[0].clone())
            )
        )
        hooks.enter_context(
            model.policy.register_forward_hook(
                lambda module, args, out: actions.append(out[0].clone())
            )
        )
        return model

    probe = Capture()
    with ExitStack() as hooks:
        report = check_gae(make_model, callbacks=[probe])
    assert report.ok, report  # even a wrong bootstrap is consistent once folded into rewards
    assert probe.model._n_updates == 0
    buf, dones = probe.model.rollout_buffer, np.stack(endings)
    # At the environment boundary, independent final frames reveal the same mistake.
    raw = gae.check_arrays(
        rewards=np.stack(external),
        values=buf.values,
        advantages=buf.advantages,
        gamma=buf.gamma,
        gae_lambda=buf.gae_lambda,
        terminated=np.zeros_like(dones),
        truncated=dones,
        truncation="bootstrap",
        next_values=np.stack(next_values),
    )
    if reset_as_terminal:
        assert [f.position for f in raw.findings if f.status == "FAIL"] == ["env=0 t=5"]
    else:
        assert raw.ok, raw
    parts = dict(zip(("angle", "speed", "torque"), np.moveaxis(costs, -1, 0), strict=True))
    parts["timeout"] = np.where(dones, buf.gamma * np.stack(next_values), 0)
    return buf, parts, dones, torch.as_tensor(next_values[-1]), frames, actions


@pytest.mark.parametrize("reset_as_terminal", [False, True])
def test_pendulum_reward_and_fixed_rollout_removal(reset_as_terminal):
    import numpy as np

    from rewardcheck import sensitivity, terms

    buf, parts, dones, last, _, _ = collect(reset_as_terminal=reset_as_terminal)
    assert np.argwhere(dones).tolist() == [[2, 0], [4, 1], [5, 0]]
    np.testing.assert_array_equal(buf.episode_starts[1:], dones[:-1])
    accounting = terms.check_arrays(
        terms=parts,
        rewards=buf.rewards,
        dones=dones,
        episode_starts=buf.episode_starts,
    )
    effect = sensitivity.check_arrays(
        terms=parts,
        rewards=buf.rewards,
        values=buf.values,
        advantages=buf.advantages,
        episode_starts=buf.episode_starts,
        last_dones=dones[-1],
        last_values=last,
        gamma=buf.gamma,
        gae_lambda=buf.gae_lambda,
    )
    if reset_as_terminal:
        assert [f.position for f in accounting.findings if f.status == "FAIL"] == ["env=0 t=5"]
        assert effect.status == "FAIL" and not effect.metrics
        return
    assert accounting.ok and accounting.metrics["timeout"].episodes_hit == 3, accounting
    assert effect.ok, effect
    # Recompute with SB3 itself, fixing actions, critic, boundaries and the two open tails.
    for name, amount in parts.items():
        replay = deepcopy(buf)
        replay.rewards -= amount
        replay.compute_returns_and_advantage(last_values=last, dones=dones[-1])
        np.testing.assert_allclose(
            effect.metrics[name].delta, buf.advantages - replay.advantages, atol=1e-5, rtol=1e-5
        )


def test_sampled_actions_pair_frozen_inputs_with_shuffled_sb3_observations():
    import torch

    from rewardcheck import rollout
    from rewardcheck._state import preserve_state

    buf, _, _, _, frames, actions = collect()
    # The environment clips torques, but the buffer stores the original Gaussian samples.
    samples = torch.cat(actions).flatten().tolist()
    assert len(set(samples)) == 16 and max(map(abs, samples)) > 2
    keys = [(0, e, t // limit, t) for t in range(8) for e, limit in enumerate((3, 5))]
    by_action = dict(zip(samples, keys, strict=True))

    def compare():
        with preserve_state():
            batches = list(deepcopy(buf).get(batch_size=4))
        stored = torch.cat([b.observations for b in batches])
        used = torch.cat([b.actions for b in batches]).flatten().tolist()
        return rollout.check_observations(
            torch.cat(frames), stored, actor_ids=keys, stored_ids=[by_action[a] for a in used]
        )

    assert compare().ok
    buf.observations[6, 0] = buf.observations[5, 0]  # stale frame after the second reset
    bad = compare()
    assert bad.status == "FAIL" and "env=0 episode=2 t=6" in bad.findings[0].position
