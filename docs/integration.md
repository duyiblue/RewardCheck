# Check the first rollout or test your project in CI

Use the trainer's own rollout to check this run. Use a deterministic test to exercise
a specific failure on every PR, including events that may never occur in the first
rollout. Neither path needs a separate RewardCheck command.

Install RewardCheck into the environment that runs the trainer. From a checkout,
`python -m pip install .` installs only the checker. You can also install
`'.[sb3]'`, `'.[trl]'` or `'.[rsl]'` in a fresh environment. Pin the project revision and
trainer version in CI. The live adapters below were tested on CPU and
[CUDA](validation/README.md#first-rollout-checks).

## Stable-Baselines3

For standard PPO or A2C, wrap the callbacks you already pass to `learn()`.

```python
from rewardcheck.sb3 import FirstRollout

check = FirstRollout(callbacks)
model.learn(total_timesteps=1_000_000, callback=check)
```

Use `FirstRollout()` without callbacks. Pass the wrapper directly as the top-level
callback. Use a fresh instance for each `learn()` call. It accepts a single SB3
callback, a function or a list of SB3 callbacks. The wrapper copies the final
bootstrap inputs before forwarding them to your callbacks' `update_locals`.
It runs the rollout-end callbacks in order, then reads the complete buffer
before training shuffles it. Putting a checker first in a list could miss a reward
written by a later callback.

```text
RewardCheck SB3 PASS [2.7.0 PPO rollout=1 steps=8 envs=2 raw GAE, returns, finite actions and log_probs]
```

The adapter compares raw advantages with the GAE equation and recorded returns
with the standard float32 sum of advantages and values. It checks that actions
and stored log probabilities are finite, without rescoring them. Checks read
the underlying array even for NumPy masked inputs, since SB3 consumes those
values. A consistent buffer can still contain the wrong rewards.
Use [independent event records](robotics.md) to
check for a missed bonus.

The [live callback](../src/rewardcheck/_sb3_live.py) supports the standard
`RolloutBuffer` and collection path on SB3 2.2.1, 2.3.2, 2.4.1, 2.5.0, 2.6.0,
2.7.0, 2.7.1, 2.8.0, 2.9.0 and 2.9.2. Versions 2.0.0 and 2.1.0 provide stale
final-step inputs. Unverified versions, custom collectors, dictionary buffers,
an interrupted first rollout and unsupported callback placement give UNKNOWN.

For a pytest check of the same buffer fields, use the
[SB3 template](../examples/integration/sb3_preflight.py).

```python
from rewardcheck.sb3 import check_rollout

report = check_rollout(make_model, callbacks=make_callbacks())
report.assert_ok(require=("gae", "returns", "policy_inputs"))
```

Supply a disposable model factory and fresh callbacks. The preflight reads the
bootstrap at the GAE call, stops before optimization and closes the environment.
It also supports SB3 2.0.0 and 2.1.0. For other on-policy algorithms,
[`check_gae`](README.md#stable-baselines3) checks raw advantages alone.

## RSL-RL

In the config for a standard RSL-RL 6.1.0 PPO runner, change the algorithm class
before constructing `OnPolicyRunner`. Leave all training hyperparameters intact.

```python
cfg["algorithm"]["class_name"] = "rewardcheck.rsl_rl:CheckedPPO"
```

[CheckedPPO](../src/rewardcheck/rsl_rl.py) checks tensor shapes across all
environments before sampling. Rewards, dones and any supplied `time_outs`
must each have shape `(num_envs,)`. A singleton flag could otherwise broadcast
and give several environments the same timeout adjustment.
For numerical comparisons it records the first 16 environments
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
A non-PASS report goes to standard error and training continues. A closed log
stream leaves the report available. Inspect
`check.report` on SB3 or `runner.alg.report` on RSL-RL. Both start as `None`.
The check runs once. Later batches have no verdict.

For single-process jobs that must stop before an unchecked first update, use
`FirstRollout(callbacks, strict=True)` or set
`cfg["algorithm"]["rewardcheck_strict"] = True` before creating the runner.
A FAIL, UNKNOWN or ERROR raises `rewardcheck.RewardCheckError` with the original
`.report`. Do not catch it and continue training. Strict checks cannot coordinate
a distributed stop. Exceptions from your trainer or callbacks still propagate.
Invalid configuration can raise immediately in either mode.

### Require evidence for a particular check

Use `report.coverage` to see which checks ran. A required item must be
`PASS`. Missing evidence makes an otherwise passing live report `UNKNOWN`.
Use strict mode to block the update. Unrecognized names raise `ValueError`
at setup.

```python
# SB3
check = FirstRollout(callbacks, strict=True, require=("gae", "returns", "policy_inputs"))

# RSL-RL, for a test run designed to include a timeout in the sample
cfg["algorithm"]["rewardcheck_strict"] = True
cfg["algorithm"]["rewardcheck_require"] = ["observations", "reward_sum", "timeouts"]
```

| Coverage key | SB3 PPO / A2C | RSL-RL PPO |
|---|---|---|
| `gae`, `returns` | Raw GAE, then returns equal to values plus advantages | Both reflect the same GAE check on returns minus values |
| `policy_inputs` | Finite actions and log probabilities | Finite and unchanged actions, log probabilities and policy advantages |
| `observations` | `NOT_CHECKED` | Actor fields matched to storage, or `NOT_CHECKED` when omitted |
| `reward_sum`, `dones`, `values` | `NOT_CHECKED` | Incoming rewards with declared adjustments, flags and critic values matched to storage |
| `timeouts` | `NOT_CHECKED` | Requires a declared event with compensation distinguishable above rounding tolerance |

For RSL-RL, absent flags, zero events or adjustments too small to resolve
leave `timeouts=UNKNOWN` on a healthy sample. A PASS only covers declared
adjustments in the sample. Use an independent event record to catch a missing
declaration. Requirements never expand the sampled environments or rollout count.

### CleanRL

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
