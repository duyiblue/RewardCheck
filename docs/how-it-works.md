# How RewardCheck checks a training signal

[Quickstart](../README.md#quickstart) · [Trainer examples](README.md) · [Find your trainer](frameworks.md) · [Engine and trainer parity](parity.md) · [Validation](validation/README.md) · [Run the upstream tests](../CONTRIBUTING.md#check-against-upstream-code)

RewardCheck compares stored advantages with an independent calculation from the trainer's inputs. It needs neither the best action in a simulation nor the correct answer to a prompt.

| Check | Evidence | Where it stops |
|---|---|---|
| [SB3 rollout](#ppo-and-a2c) | Rewards, values, episode flags and raw advantages | After your rollout-end callbacks |
| [TRL replay](#grpo) | Grader scores and independently decoded loss inputs | First entry to `compute_loss` |
| [Stored arrays](#stored-arrays) | A snapshot and your declared estimator settings | The batch you provide |
| [Log probability parity](#log-probability-parity) | Two scores per sampled token and where each came from | The tokens you captured |

## PPO and A2C

The [SB3 adapter](../src/rewardcheck/sb3.py) runs one rollout on a fresh model from your factory. It records the final done flags and bootstrap values when SB3 computes returns. After your callbacks run, an observer checks each stored advantage against its neighbors in the same environment.

```text
expected[t] = reward[t] - value[t]
            + gamma * keep[t] * (value[t+1] + lambda * advantage[t+1])
```

`keep[t]` is zero if the next step starts a new episode and one otherwise. At the end of the rollout, the [GAE check](../src/rewardcheck/gae.py) uses the recorded final flags and values, with zero for the next advantage. It reads SB3's stored reward, including any timeout adjustment.

**Why use the stored next advantage?** If a callback changes only the reward at step 6, only the equation at step 6 breaks. Recomputing the entire rollout backwards could spread that discrepancy to earlier steps. A failure identifies an inconsistent equation. Inspect nearby values and episode flags as well as the reward to find the cause.

The check allows at least `1e-5` absolute error and scales the float32 rounding allowance with the largest contribution. If that allowance exceeds the [reward-dependent limit](#stored-arrays), the SB3 check reports **UNKNOWN** at that coordinate. A separate [first-minibatch test](../tests/test_sb3_minibatch.py) follows a controlled example beyond the public observer.

## GRPO

The [TRL adapter](../src/rewardcheck/trl.py) feeds fixed answers through a [small CPU trainer](../src/rewardcheck/_runner.py). It records each scorer's outputs, then independently decodes prompt and answer tokens using their masks at the first loss call. Matching by prompt and answer text preserves identity when rows move. Repeated answers under the same prompt are ambiguous.

The [independent calculation](../src/rewardcheck/grpo.py) follows the eligibility rule in the tested TRL releases starting at 1.6.0. A row with no scores is excluded from group statistics and should have zero advantage. On eligible rows, the trainer sums weighted scores, counting missing terms as zero. Weights default to one. A zero-weight metric can make a row eligible when all primary scorers abstain.

Every mode subtracts the **group mean**. Batch scaling changes only the divisor.

```text
none     expected = score - group_mean
group    expected = (score - group_mean) / (group_sample_std + 1e-4)
batch    expected = (score - group_mean) / (batch_sample_std + 1e-4)
```

The check allows at least `2e-6` absolute error and accounts for float32 rounding in the weighted sum. Each group needs at least two eligible, numerically distinguishable scores to pass.

Two optional checks test assumptions that the equations alone cannot establish.

- `monitor_only` repeats the rollout with an extra metric weighted at zero. RewardCheck matches initial parameters, texts and primary scores across runs. The report separates inferred eligibility changes from measured advantage changes.
- `prefer=(prompt, i, j)` requires answer `i` to score strictly above answer `j`. An exact tie fails. A missing score or a gap below numerical resolution gives **UNKNOWN**. Without a declared preference, a consistent but reversed grader can pass.

## Stored arrays

Both array checks run without starting a trainer. A mask has different effects in the two calculations.

- [GAE](frameworks.md#advantages-from-a-value-function) skips padding when looking for the next step. At a timeout, the bootstrap can come from the observation before reset. The rounding allowance is capped at `0.001 * max(1, largest absolute reward)` over relevant steps. With `truncation="zero"`, the target at the limit is zero, only the absolute tolerance applies, and that reward cannot raise the cap elsewhere.
- [Group baselines](frameworks.md#advantages-from-a-group-baseline) include every scored row in the statistics. Only visible tokens provide evidence about advantages. At least one group must show a resolvable difference between visible samples to pass. With leave-one-out scaling, each sample uses the spread of the other scores and keeps the raw difference when they are identical.

## Log probability parity

The [parity check](parity.md) compares A, the score the engine recorded while sampling, with C, the trainer's score of the same token. For every sampled token `d = C - A`. The importance ratio is `exp(d)`, the old policy over the policy that sampled. It is not the ratio inside PPO's loss, which divides the current policy by the old one.

**Comparability comes before error.** The [capture](../src/rewardcheck/parity/capture.py) must show that both sides read the same tokens, held the same weights and scored them the same way, and that C was computed and not copied. Anything else is `UNKNOWN`, whatever the numbers say. If the engine reports both the raw score and the one it drew the token with, the two have to agree.

The [comparison](../src/rewardcheck/parity/compare.py) then applies four rules in this order.

1. **Limits on the batch.** The 99th percentile of the absolute gap, the share of tokens beyond a factor and, if set, the largest gap.
2. **Places where an average hides a defect.** First and last tokens, short and long prefixes, declared buckets and the densest stretch in each response. Each is compared with the rest of the batch. It fails only if chance would produce it less than once in 10,000 reports.
3. **The mean ratio.** The expected value of `exp(d)` over tokens sampled from the engine's scores is the sum of the trainer's probabilities. Over the full vocabulary that is one, for any weights that have not learned from these tokens. Below one, the engine could not pick some tokens, as with top-p. Above one, the recorded scores are not the ones the tokens were drawn from. This finds a filter that moves every score by a few hundredths.
4. **Copies.** Two implementations do not agree to the last bit by accident. Unless the stack promises that, a response with identical scores on both sides is `UNKNOWN`. The same holds when all scores of one side are those of the other with fewer digits, in half precision or cut to a few decimals. Scores that merely come close do not count as one. In three of the 71 sound captures from [real projects](validation/parity-bugs.md) at least 89% of the uncertain tokens agree to a millionth.

**A pass has to survive two more questions.** Does it rest on enough different prompts? The tokens of one response are not independent samples, and neither are the turns of one conversation. And does it still hold with the tokens the mask leaves out? Rollout correction hides exactly the tokens that disagree, so a mask saved after it makes a faulty batch look sound.

One search runs beside them. If the trainer's scores of a response fit its neighboring tokens or another response, the report fails even without recorded weights. It computes how often wrong and sound scores would fit that well by accident, given all scores of the batch, and speaks only below one in 10,000.

After a failure, [triage](../src/rewardcheck/parity/triage.py) looks at the failing tokens only. It first asks whether either side repeats its own numbers. Then B decides: near A means the gap opens between engine and trainer, near C means it opens inside the engine. Where A and C agree, a supplied B is held to the same limits. Known patterns such as a temperature or a placeholder value are named as leads. They choose the next measurement and never the verdict.

A pass covers the sampled tokens of one batch. It is no estimate of the divergence over the vocabulary, and B equal to A does not prove the trainer wrong. An engine that missed a weight update also agrees with itself.

## Stopping and interpretation

Both trainer adapters interrupt execution, guard optimizer steps and compare parameter digests. A broken observer can allow gradient computation before the guard fires. Run trusted code in a dedicated process. Callbacks and graders still execute and can have external effects.

The [report](../src/rewardcheck/report.py) gives priority to **ERROR**, then **FAIL**, then **UNKNOWN**. Only a nonempty report with all checks passing sets `report.ok` to true. A pass covers the observed signal up to the stated boundary. Gradients and eventual policy quality remain untested.

[Read a finding](frameworks.md#reading-the-result) · [Runnable examples](../examples) · [CPU timings](benchmarks/README.md)
