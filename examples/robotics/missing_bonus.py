"""Run with Python 3.10+ and RewardCheck. No training framework or GPU required."""

from statistics import pstdev

from rewardcheck import gae, sensitivity, terms


def rollout(pay):
    """A fixed critic predicts only the discounted survival reward."""
    steps = envs = 100
    gamma, lam = 0.99, 0.95
    alive = [[1.0] * envs for _ in range(steps)]
    first = [[t == 0] * envs for t in range(steps)]
    done = [[t == steps - 1] * envs for t in range(steps)]
    reached = [[done[t][e] and e < 10 for e in range(envs)] for t in range(steps)]
    bonus = [[float(hit) for hit in row] for row in reached]
    # This is the reward used to compute targets. The bug happens before GAE.
    reward = [[2.0 if pay and hit else 1.0 for hit in row] for row in reached]
    values = [[0.0] * envs for _ in range(steps)]
    advantages = [[0.0] * envs for _ in range(steps)]
    for t in reversed(range(steps)):
        for e in range(envs):
            v = 0.0 if done[t][e] else values[t + 1][e]
            a = 0.0 if done[t][e] else advantages[t + 1][e]
            values[t][e] = 1.0 + gamma * v
            advantages[t][e] = (reward[t][e] + gamma * v - values[t][e]) + gamma * lam * a
    data = {
        "rewards": reward,
        "advantages": advantages,
        "values": values,
        "gamma": gamma,
        "gae_lambda": lam,
        "dones": done,
    }
    parts = {"alive": alive, "success": bonus}
    audit = terms.check_arrays(
        terms=parts,
        rewards=reward,
        episode_starts=first,
        dones=done,
        payments={"success": terms.Payment(reached)},
        source="simulator",
    )
    return data, parts, audit


def main():
    for pay in (False, True):
        data, parts, audit = rollout(pay)
        targets = gae.check_arrays(**data)
        flat = [x for row in data["advantages"] for x in row]
        label = "Paid" if pay else "Dropped"
        print(
            f"{label}   GAE {targets.status}   reward sum {audit.coverage['sum']}   advantage std {pstdev(flat):.6f}"
        )
        assert targets.ok, targets
        if not pay:
            faults = [f for f in audit.findings if f.status == "FAIL"]
            assert [f.position for f in faults] == [f"env={e} t=99" for e in range(10)]
            print(f"{len(faults)} mismatches. First one follows.")
            print(faults[0])
    assert audit.ok, audit
    print(audit.metrics)
    effects = sensitivity.check_arrays(terms=parts, **data)
    assert effects.ok, effects
    change = effects.metrics["success"]
    assert sum(x != 0 for row in change.delta for x in row) == 1_000
    print(
        f"Removing success changes {change.resolved}/{change.valid} raw advantages above numerical resolution."
    )


if __name__ == "__main__":
    main()
