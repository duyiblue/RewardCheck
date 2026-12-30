# Find a missing reward before GAE

A trainer can compute perfectly consistent advantages from the wrong rewards. Record the
individual contributions at the point of addition, then read the total that actually left
the simulator. Keep those two measurements independent.

## A two-step test

```python
from rewardcheck import gae, terms

parts = {"alive": [1, 1], "success": [0, 1]}
stored = [1, 1]  # the environment forgot the bonus
targets = gae.check_arrays(
    rewards=stored, values=[0, 0], advantages=[2, 1],
    gamma=1, gae_lambda=1, dones=[False, True],
)
assert targets.ok, targets
report = terms.check_arrays(terms=parts, rewards=stored)
assert report.status == "FAIL"
print(report.findings[0])  # env=0 t=1 expected=2 observed=1
print(report.metrics)
```

Fix the sum in the environment, recompute the targets, then assert both reports in CI.
The [full CPU example](../examples/robotics/missing_bonus.py) reproduces this with
100 environments and 100 steps each.

```bash
python examples/robotics/missing_bonus.py
```

| Same fixed critic | GAE | Reward sum | Population standard deviation of raw advantages |
|---|---|---|---|
| Success omitted from total | PASS | FAIL at t=99 in envs 0–9 | 0 |
| Success paid | PASS | PASS | 0.091541 |

The critic exactly predicts the discounted survival reward. The bonus contributes just
10 / 10,010 of the absolute reward mass. Removing it changes 1,000 of 10,000 advantages.
This constructed case shows why a small reward share alone cannot justify dropping a term.

## Read the table

```python
from rewardcheck import terms

parts = {"alive": [1, 1, 1, 1], "goal": [0, 1, 0, 0], "torque": [0, 0, 0, 0]}
events = [False, True, False, False]  # from the task state machine
report = terms.check_arrays(
    terms=parts, rewards=[1, 2, 1, 1], expected_terms=["alive", "goal", "torque"],
    episode_starts=[1, 0, 1, 0], dones=[0, 1, 0, 1],
    payments={"goal": terms.Payment(events)}, epsilon={"torque": 1e-7},
)
assert report.ok, report
goal = report.metrics["goal"]
assert (goal.active, goal.valid) == (1, 4)
assert (goal.episodes_hit, goal.episodes) == (1, 2)
assert (goal.paid, goal.eligible) == (1, 1)
```

- `terms.describe(terms=parts, mask=...)` returns a table without a training verdict.
  Print it, index it by term, and inspect `table.findings` for invalid data. A subset's
  shares are relative to the supplied usable terms. `check_arrays` includes the same table
  in `report.metrics`. Use `report.coverage` to separate the sum and payment checks.
- Supply signed **contributions** after applying weights and any time scaling. Use
  `[T]`, `[T, N]` or `[N, T]` with `time_major=False`. A trailing singleton is accepted.
  False mask entries are excluded even if they hold NaNs. An empty selection gives UNKNOWN.
- `mean`, `mean_abs` and population `std` measure direction, size and variation.
  `abs_share` divides each sum of magnitudes by the sum across terms. It is undefined
  when all contributions are zero. `dominant` counts steps where the magnitude exceeds
  that of all other terms combined. `peak_at` is a zero-based `(time, env)` pair.
- `active` counts steps with magnitude strictly above `epsilon`, zero by default.
  `active_mean_abs` and `active_peak` are undefined without an activation. Zero can
  mean a disabled term, no opportunity or a broken trigger. Check the raw signal and
  weight separately before choosing an explanation. Split curriculum phases if needed.
- `dones` marks the last valid action of each episode. Without `episode_starts`, counting
  begins at the first visible reset after a done. A gap in the mask ends a visible run.
  Only complete episodes count. An unmeasured denominator is `None`.
- A `Payment` expects a positive contribution exactly on the eligible steps. Pass
  `direction="negative"` for a cost. Mark **only the due step**, such as the first success
  in each episode. If the simulator pays one step later, align the event flags first.
  A missing, reversed or extra payment fails. No opportunities leave the requested
  check UNKNOWN. If the term and total both lose a bonus, the independent event can
  still catch it. Deriving flags from the bonus itself destroys that evidence.

## Reconcile one stage at a time

1. Read contributions during the simulator's existing reward computation. Re-evaluating
   a stateful term can change the next measurement. Compare with the returned total.
   `check_arrays` assumes a complete set by default. Declare `complete=False` for a
   subset, or pass `expected_terms` from the configuration to catch omitted columns.
2. Check the trainer's own addition separately. For example, compare the environment
   reward, intrinsic reward and timeout adjustment against the stored reward. Give each
   call a descriptive `source`. A rate needs multiplication by the step duration once.
   If the code clips a subtotal, compare before clipping and start the next check with
   the clipped subtotal. Use `additive=False` for an unaccounted transform to return UNKNOWN.
3. Pass actual buffer rewards to [GAE](frameworks.md#advantages-from-a-value-function).
   When a timeout bootstrap is already included in the reward, use `truncation="cut"`
   to avoid counting it twice. For a separate bootstrap, capture the final observation's
   value before reset. A reset frame can satisfy the equation and still be the wrong input.

The per-cell reference uses `math.fsum`. The tolerance for n terms uses
`k / (1 - k) * sum(abs(contribution))`, with `k = (n + 1) * u` and unit roundoff
`u = 2**-24` for float32 or `2**-53` for float64. Float32 also allows subnormal
rounding. A nonzero contribution that would round to zero gives UNKNOWN. Choose `precision` for the actual accumulation. Set `resolution` to the
largest acceptable error in reward units, by default 0.001. A discrepancy beyond the
bound fails. A match requiring a larger bound than the chosen resolution is UNKNOWN.
`report.totals` and `report.tolerance` retain time-major grids with skipped cells set
to `None`. Shared bugs in weights and cancelling errors can survive an exact match.

## Remove a term on the recorded rollout

```python
from rewardcheck import sensitivity

effect = sensitivity.check_arrays(
    terms={"alive": [1, 1], "success": [0, 1]}, rewards=[1, 2],
    values=[2, 1], advantages=[1, 1], gamma=1, gae_lambda=1, dones=[0, 1],
)
assert effect.ok, effect
assert effect.metrics["success"].delta == ((1.0,), (1.0,))
```

The calculation requires both the sum and GAE checks to pass. Keep the rollout, critic and
boundary flags fixed. At each valid step the change in raw advantage equals this step's
contribution plus `gamma * gae_lambda` times the next visible change in that environment.
An ending stops propagation. A forced zero target also removes the current contribution.
`delta` holds the original minus the counterfactual, in time-major order. `resolved`
counts changes above the accumulated numerical tolerance, and `flips` counts sign
changes with both sides outside it. RMS values can overlap. They cannot be added as
percentages. Use raw advantages or unnormalized returns. Set `raw=False` or
`additive=False` to decline unsupported removal. This calculation cannot predict how
the policy would train without the term.

## Match observations to actions

```python
from rewardcheck import rollout

ids = [(0, 2, 8, 5), (0, 2, 9, 0)]  # worker, env, episode, step
pair = rollout.check_observations(
    {"policy": [[0.1, 0.3], [0.2, 0.4]]},
    {"policy": [[0.2, 0.4], [0.1, 0.3]]},
    actor_ids=ids, stored_ids=ids[::-1],
)
assert pair.ok, pair
```

Use unique integers or a flat list of Python four-tuples. Freeze the actor input **before**
`env.step` using a copy or clone. Read back the buffer with its own action IDs after
writing. Select a few fixed environments for consecutive steps and copy whole arrays to
the host after capture. A shared mutable reference can lose the old frame before checking.
Use `tensor.detach().clone()` for a tensor. The checker flags obvious shared references
and matching storage addresses. Distinct starting addresses can still overlap.
Compare the same predetermined preprocessing stage on each side. Check privileged critic
inputs separately. Each array starts with the sample dimension and retains its feature axes.

Order can differ. A mismatch identifies the first field and feature index and may name a
matching frame elsewhere. Repeated or absent IDs make pairing ambiguous. Numeric comparisons
are exact unless you specify `atol` or `rtol` for `math.isclose`. Equal contents cannot
prove the age of a constant frame. To test for stale actor inputs, capture an independent
environment frame or frame counter as well. Keep the terminal action. For next-step reset
exclude reset-only calls once, before assigning action IDs.

## Trace padding through each loss

```python
from rewardcheck import rollout

# Each column is a trajectory. The first episode ends after two actions.
lengths = [2, 4, 6]
mask = [[1, 1, 1], [1, 1, 1], [0, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 1]]
padded = [[1, 3, 7], [2, 4, 8], [0, 5, 9], [0, 6, 10], [0, 0, 11], [0, 0, 12]]
layout = rollout.check_padding(
    mask, lengths=lengths, padded_ids=padded, expected_ids=range(1, 13),
    restored_ids=list(range(1, 13)),
)
assert layout.ok and layout.coverage["loss"] == "NOT_CHECKED"
loss = rollout.check_loss(
    "policy", expected_ids=[1, 2, 3], consumed_ids=[3, 1, 2],
    expected_weights=[1, 0.5, 1], consumed_weights=[1, 1, 0.5],
    expected_denominator=2.5, denominator=2.5,
)
assert loss.ok, loss
```

Read lengths **before** padding, then check the actual right-padded `[time, trajectory]`
mask. Send IDs through the real split and inverse transform. Flatten the original IDs
in trajectory order, all valid rows of column 0 followed by column 1 and so on.
A rollout cutoff can end a segment without ending the episode. Zero observations can be
real. This layout check is independent of GAE's more general mask with holes.

For each loss, list the intended IDs including repetitions, excluding permitted burn-in
or inactive agents. Capture consumed IDs **after** selection. An upstream mask alone
cannot establish loss membership. Repeated weights are compared as a multiset per ID.
If padding has zero weight but still increases the divisor, only a separate denominator
check can detect that error. Omitted optional checks show `NOT_CHECKED` in `coverage`.
Requesting a comparison with one side missing gives UNKNOWN.

## Reproduce the integrations

The [RSL-RL 6.1.0 tests](../tests/compat/test_rsl_rl.py) run a real CPU PPO runner on
a synthetic vector environment. They freeze the actor input, reconcile intrinsic and
timeout rewards, and follow 12 action IDs through 18 padded slots. They inspect
both RND networks after masking and stop before the optimizer step.

The [Ant-v5 probe](../experiments/robotics_ant.py) uses MuJoCo physics and a seeded
random controller. It runs a regular rollout, a test wrapper paying for crossing a
position threshold, and a run with control cost disabled. Each run checks 768 actions.
It also injects a stale contribution, a missing bonus and a shifted observation.
Timings and peak process RSS include machine-specific overhead. These runs measure
data integrity, without training a policy or controlling physical hardware.

```bash
uv run --python 3.11 --with 'gymnasium[mujoco]==1.4.0' --with 'mujoco==4.2.0' --with 'numpy==2.4.6' python experiments/robotics_ant.py
```

### One measured CPU run

On a Linux CPU worker with Python 3.11, all three seeded runs matched at the reward
and observation boundaries. The wrapper recorded 19 payments in 19 opportunities.
Seventeen were in the 24 complete episodes. The others fell in unfinished episodes.
With control cost disabled, its activation count fell from 768 to zero.

| Scenario | Rollout including capture | Timed copies | Reward check | Observation check |
|---|---:|---:|---:|---:|
| Regular | 211.7 ms | 3.7 ms | 9.7 ms | 20.1 ms |
| Position bonus | 211.5 ms | 3.4 ms | 10.3 ms | 17.4 ms |
| Control cost disabled | 220.0 ms | 2.9 ms | 8.0 ms | 17.9 ms |

The process peaked at 89.3 MiB including the simulator. Copy times cover the two
observation writes, IDs and component extraction. Validation ran after collection.
The copy column is part of rollout time. This single run used no GPU and measures
neither device synchronization nor the slowdown of a training job.
