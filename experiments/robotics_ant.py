"""Capture real Gymnasium Ant-v5 transitions, then check them offline on CPU.

Run with Gymnasium 1.4.0, MuJoCo 4.2.0 and NumPy 2.4.6. A fixed random
controller exercises data plumbing. The reach bonus is a test wrapper.
"""

import resource
import sys
from time import perf_counter

import gymnasium as gym
import numpy as np

from rewardcheck import rollout, terms

FIELDS = ("reward_ctrl", "reward_contact", "reward_forward", "reward_survive")
T, N = 96, 8


def capture(mode):
    """Store the step return separately from the component streams in info."""
    setup = {"ctrl_cost_weight": 0.0} if mode == "disabled" else {}
    envs = [gym.make("Ant-v5", max_episode_steps=32, **setup) for _ in range(N)]
    rng = np.random.default_rng(17)
    parts = {name: np.empty((T, N)) for name in FIELDS}
    total = np.empty((T, N))
    first, done, event = (np.zeros((T, N), dtype=bool) for _ in range(3))
    bonus = np.zeros_like(total)
    actor = np.empty((T, N, *envs[0].observation_space.shape))
    stored = np.empty_like(actor)
    actions, written = [], []
    copies = 0.0
    start = perf_counter()
    for e, env in enumerate(envs):
        episode = 0
        for t in range(T):
            if t == 0 or done[t - 1, e]:
                frame, info = env.reset(seed=100 * e + episode)
                episode += 1
                first[t, e] = True
                goal, reached, step = info["x_position"] + 0.05, False, 0
            key = (0, e, episode, step)
            before = perf_counter()
            actor[t, e] = frame  # freeze before step
            actions.append(key)
            copies += perf_counter() - before
            action = rng.uniform(-1, 1, size=env.action_space.shape).astype(np.float32)
            new_frame, reward, terminated, truncated, info = env.step(action)
            before = perf_counter()
            stored[t, e] = frame  # read at the buffer boundary
            written.append(key)
            for name in FIELDS:
                parts[name][t, e] = info[name]
            copies += perf_counter() - before
            if mode == "goal":
                event[t, e] = not reached and info["x_position"] >= goal
                reached |= event[t, e]
                if event[t, e]:
                    bonus[t, e] = 1.0
                    reward += 1.0
            total[t, e] = reward
            done[t, e] = terminated or truncated
            frame = new_frame
            step += 1
        env.close()
    elapsed = perf_counter() - start
    if mode == "goal":
        parts["reach"] = bonus
    check = {
        "terms": parts,
        "rewards": total,
        "episode_starts": first,
        "dones": done,
        "payments": {"reach": terms.Payment(event)} if mode == "goal" else None,
        "precision": "float64",
        "source": "Ant-v5",
    }
    paired = {
        "actor": actor.transpose(1, 0, 2).reshape(T * N, -1),
        "stored": stored.transpose(1, 0, 2).reshape(T * N, -1),
        "actor_ids": actions,
        "stored_ids": written,
    }
    before = perf_counter()
    report = terms.check_arrays(**check)
    audit = perf_counter() - before
    before = perf_counter()
    matched = rollout.check_observations(**paired)
    pairing = perf_counter() - before
    assert report.ok and matched.ok, (str(report), str(matched))
    print(
        f"{mode}   {T * N} transitions   {int(done.sum())} episodes   rollout {elapsed * 1000:.1f} ms   "
        f"copies {copies * 1000:.1f} ms   terms {audit * 1000:.1f} ms   observations {pairing * 1000:.1f} ms"
    )
    print(report.metrics)
    if mode == "goal":
        assert report.metrics["reach"].paid > 0
        lost = total.copy()
        t, e = np.argwhere(event)[0]
        lost[t, e] -= 1.0
        broken = terms.check_arrays(**(check | {"rewards": lost}))
        assert broken.status == "FAIL" and any(
            f.position == f"env={e} t={t}" for f in broken.findings
        )
    if mode == "disabled":
        assert report.metrics["reward_ctrl"].active == 0
        parts["reward_ctrl"][0, 0] = -1.0  # stale contribution after disabling a term
        assert terms.check_arrays(**check).status == "FAIL"
    paired["stored"][0] = paired["stored"][1]
    shifted = rollout.check_observations(**paired)
    assert shifted.status == "FAIL" and "env=0" in shifted.findings[0].position


if __name__ == "__main__":
    for mode in ("normal", "goal", "disabled"):
        capture(mode)
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"Process peak RSS {kb / (1024**2 if sys.platform == 'darwin' else 1024):.1f} MiB")
