# Check the first rollout or test your project in CI

Use the trainer's own rollout to check this run. Use a deterministic test to exercise
a specific failure on every PR, including events that may never occur in the first
rollout. Neither path needs a separate RewardCheck command.

Install RewardCheck into the environment that runs the trainer. From a checkout,
`python -m pip install .` installs only the checker. You can also install
`'.[sb3]'`, `'.[trl]'` or `'.[rsl]'` in a fresh environment. Pin the project revision and
trainer version in CI. The live adapters below were tested on CPU.

## Stable-Baselines3

For standard PPO or A2C, wrap the callbacks you already pass to `learn()`.

```python
from rewardcheck.sb3 import FirstRollout

check = FirstRollout(callbacks)
model.learn(total_timesteps=1_000_000, callback=check)
```

Use `FirstRollout()` without callbacks. Pass the wrapper directly as the top-level
callback. Use a fresh instance for each `learn()` call. It accepts a single SB3
callback, a function or a list of SB3 callbacks. The wrapper preserves the final
bootstrap inputs, runs your callbacks in order, then reads the complete buffer
before training shuffles it. Putting a checker first in a list could miss a reward
written by a later callback.

```text
RewardCheck SB3 PASS [2.7.0 PPO rollout=1 steps=8 envs=2 raw GAE, returns, finite actions and log_probs]
```

The adapter compares raw advantages with the GAE equation and recorded returns
with the standard float32 sum of advantages and values. It checks that actions
and stored log probabilities are finite, without rescoring them. A consistent buffer can
still contain the wrong rewards. Use [independent event records](robotics.md) to
check for a missed bonus.

The [live callback](../src/rewardcheck/_sb3_live.py) supports the standard
`RolloutBuffer` and collection path on SB3 2.2.1, 2.3.2, 2.4.1, 2.5.0, 2.6.0,
2.7.0, 2.7.1, 2.8.0, 2.9.0 and 2.9.2. Versions 2.0.0 and 2.1.0 provide stale
final-step inputs. Unverified versions, custom collectors, dictionary buffers,
an interrupted first rollout and unsupported callback placement give UNKNOWN.
The [isolated preflight](README.md#stable-baselines3) supports a wider range of
on-policy algorithms. It starts a new rollout and closes the environment, so
always give it a factory for a disposable model.

## RSL-RL

In the config for a standard RSL-RL 6.1.0 PPO runner, change the algorithm class
before constructing `OnPolicyRunner`. Leave all training hyperparameters intact.

```python
cfg["algorithm"]["class_name"] = "rewardcheck.rsl_rl:CheckedPPO"
```

[CheckedPPO](../src/rewardcheck/rsl_rl.py) records the first 16 environments
(or all if fewer) for every step of the first rollout. Before the first
`update()` consumes storage it checks these measurements.

- Compare incoming actions, log probabilities, values and done flags with their storage slots.
  A corrupted done flag can otherwise produce internally consistent returns.
- Reconcile the PPO input reward plus the declared time-limit adjustment with
  the stored reward. The adjustment uses the current transition's value in 6.1.0.
  `declared_timeouts=0` means no declared event in the sample. `unreported` means
  the environment supplied no timeout signal. Neither verifies a timeout occurred.
- Use stored returns and values to check raw GAE, with the actual final critic
  output. The adapter makes no extra critic call. It also verifies the policy's
  advantages are finite and unchanged between target computation and update.
  It does not recompute global normalization or validate the loss.
- Compare vector observations captured before the environment step with stored
  observations for a standard MLP actor. The selected fields must fit a 16 MiB
  capture budget. `obs_fields=0` means observations were left unchecked.

Only use this class with single-process, uncompiled, feedforward PPO without
RND or symmetry. It rejects incompatible configurations. Keep your own algorithm
class for custom PPO and use the [array APIs](frameworks.md) at the equivalent
capture points. Validation can synchronize the device on the first update.

## Reporting and stopping

The live adapters observe by default. A successful first check prints one line.
A non-PASS report goes to standard error and training continues. Inspect
`check.report` on SB3 or `runner.alg.report` on RSL-RL. Both start as `None`.
The check runs once. Later batches have no verdict.

For single-process jobs that must stop before an unchecked first update, use
`FirstRollout(callbacks, strict=True)` or set
`cfg["algorithm"]["rewardcheck_strict"] = True` before creating the runner.
A FAIL, UNKNOWN or ERROR raises `rewardcheck.RewardCheckError` with the original
`.report`. Do not catch it and continue training. Strict checks cannot coordinate
a distributed stop. Exceptions from your trainer or callbacks still propagate.
Invalid configuration can raise immediately in either mode.

For a [CleanRL PPO loop](../examples/integration/cleanrl_ppo.py.txt), insert
the snippet after returns are computed and before flattening. It calls
`assert_ok()` on the first complete rollout and stops on any non-PASS.
CleanRL stores episode starts in the variable named `dones`.

## Test the project in CI

Copy a [plain pytest template](../examples/integration/README.md) and point its
imports at your own factories, scorer or simulator. Use an offline, deterministic
case with an independent expectation. For TRL, a scorer with the wrong sign can
agree with every computed advantage. Include an answer pair whose order you know.

```python
from rewardcheck import terms

report = terms.check_arrays(
    terms={"alive": [1, 1], "goal": [0, 1]},
    rewards=[1, 2],
    payments={"goal": terms.Payment([False, True])},
)
report.assert_ok(require=("sum", "payments"))
```

`report.assert_ok()` raises `AssertionError` on any overall non-PASS, even under
`python -O`. A required coverage item must also be PASS. An unknown name raises
`ValueError`. Only results with a `coverage` mapping support named requirements.
For example, `require=("sampling",)` makes missing sampling evidence block a
parity test. Check actual loss correction with `check_correction` separately.

Coverage reflects the rules you supplied. A passing payment check for another
term says nothing about the goal bonus. Name the goal rule explicitly and
check the expected event count in a fixed case. Avoid `assert report` and
`return report.ok` in pytest. Neither makes a failing report fail the test.

Before relying on a new CI check, break the project code locally, confirm
the expected failure and coordinate, then restore it. Keep the test in the
project's usual pytest collection. For mandatory checks, ensure the job
fails on a skipped or missing case. See the [downstream tests](../tests/test_integration_templates.py)
and the repository's [CI checks](../scripts/verify.py).
