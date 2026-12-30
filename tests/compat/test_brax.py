"""Brax's own compute_gae, the estimator behind Brax PPO and MuJoCo Playground, on CPU.

Brax zeroes the lambda-accumulator on truncated steps. Its second output, "advantages", is the
one-step advantage against the next lambda-return, so the GAE quantity is vs - values.
"""

from importlib.metadata import version

import pytest

pytestmark = pytest.mark.compat

G, L, T, N = 0.97, 0.9, 40, 6


def batch(seed):
    import jax.numpy as jnp
    import numpy as np
    from brax.training.agents.ppo.losses import compute_gae

    rng = np.random.default_rng(seed)
    termination = (rng.random((T, N)) < 0.08).astype(np.float32)
    data = {
        "rewards": rng.normal(size=(T, N)).astype(np.float32),
        "values": rng.normal(size=(T, N)).astype(np.float32),
        "terminated": termination,
        "truncated": ((rng.random((T, N)) < 0.08) * (1 - termination)).astype(np.float32),
        "last_values": rng.normal(size=(N,)).astype(np.float32),
    }
    vs, advantages = compute_gae(
        truncation=jnp.asarray(data["truncated"]),
        termination=jnp.asarray(data["terminated"]),
        rewards=jnp.asarray(data["rewards"]),
        values=jnp.asarray(data["values"]),
        bootstrap_value=jnp.asarray(data["last_values"]),
        lambda_=L,
        discount=G,
    )
    return data, vs, advantages


def check(data, **signal):
    from rewardcheck.gae import check_arrays

    source = f"Brax {version('brax')} compute_gae"
    return check_arrays(**data, **signal, gamma=G, gae_lambda=L, truncation="zero", source=source)


@pytest.mark.parametrize("seed", [5, 6])
def test_value_targets_are_consistent_and_a_late_edit_is_located(seed):
    data, vs, _ = batch(seed)
    assert data["terminated"].any() and data["truncated"].any()
    report = check(data, returns=vs)  # a jax array goes in as it is
    assert report.ok, report

    data["rewards"][17, 4] += 1.0
    late = check(data, returns=vs)
    assert [f.position for f in late.findings if f.status == "FAIL"] == ["env=4 t=17"]


def test_the_policy_advantage_is_a_different_quantity():
    data, _, advantages = batch(5)
    report = check(data, advantages=advantages)
    assert report.status == "FAIL"
    assert sum(f.status == "FAIL" for f in report.findings) > T * N // 2


def test_fixed_rollout_removal_matches_brax_even_at_truncations():
    import jax.numpy as jnp
    import numpy as np
    from brax.training.agents.ppo.losses import compute_gae

    from rewardcheck import sensitivity

    raw, _, _ = batch(19)
    data = {k: jnp.asarray(v) for k, v in raw.items()}
    tracking = data.pop("rewards")
    cost = -0.02 * jnp.square(data["values"])
    total = tracking + cost

    def targets(reward):
        vs, _ = compute_gae(
            truncation=data["truncated"],
            termination=data["terminated"],
            rewards=reward,
            values=data["values"],
            bootstrap_value=data["last_values"],
            lambda_=L,
            discount=G,
        )
        return vs

    original = targets(total)
    effect = sensitivity.check_arrays(
        **data,
        rewards=total,
        terms={"tracking": tracking, "cost": cost},
        returns=original,
        gamma=G,
        gae_lambda=L,
        truncation="zero",
    )
    assert effect.ok, effect
    cut = np.asarray(data["truncated"], dtype=bool)
    assert cut.any()
    for name, remaining in (("tracking", cost), ("cost", tracking)):
        observed = np.asarray(effect.metrics[name].delta)
        np.testing.assert_allclose(observed, original - targets(remaining), atol=1e-5, rtol=0)
        assert np.all(observed[cut] == 0)
