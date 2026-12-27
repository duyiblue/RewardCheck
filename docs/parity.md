# Compare the engine's log probabilities with the trainer's

[Quickstart](../README.md#quickstart) · [Find your trainer](frameworks.md) · [How it works](how-it-works.md#log-probability-parity) · [Real bugs and results](validation/parity.md) · [Sample cases](../examples/parity)

An LLM trainer assumes that its tokens were sampled from the policy it is about to update. The inference engine and the trainer compute that policy with different code. If the two disagree, importance ratios are wrong and no error is raised.

`rewardcheck.parity` compares the two scores of every sampled token. It names the first token out of limits in each response, the side to look at and **the next measurement to take**.

| Score | Taken from | What it answers |
|---|---|---|
| **A** | The engine, while it sampled | Which probability was recorded? |
| **B** | The same engine, scoring the finished response in one prefill | Does the engine agree with itself? |
| **C** | The trainer, same tokens, same frozen weights | Does the trainer agree with the engine? |

Start with A and C. The report asks for B when it would help.

- [Check one batch](#check-one-batch)
- [Record what the comparison needs](#record-what-the-comparison-needs)
- [Set the limits](#set-the-limits)
- [Capture a batch](#capture-a-batch) from verl, slime or another trainer
- [Follow the next step](#follow-the-next-step)
- [Test a fix before you adopt it](#test-a-fix-before-you-adopt-it)
- [Not covered](#not-covered)

## Check one batch

```python
from rewardcheck import parity

case = parity.from_arrays(
    rollout=[[-0.11, -0.69, -0.02, -1.20]],  # A, one row per response
    actor=[[-0.11, -0.70, -1.52, -1.21]],  # C, the same tokens
    evidence=parity.Evidence(
        rollout_revision="step17",
        actor_revision="step17",
        source="frozen_recompute",
        inputs_matched=True,
        raw_t1_unfiltered=True,
    ),
)
report = parity.check(case, gate=parity.Gate(max_p99=0.15, max_tail_rate=0.05, min_tokens=4))
print(report)
```

```text
FAIL [arrays, A engine vs C trainer, responses=1, tokens=4, weights=step17, limits p99 0.15 and 5.00% beyond x2 (engineering limits)]
  FAIL parity_p99 expected=0.15 observed=1.5 delta=+1.35 99% of the tokens should stay within this gap
  FAIL parity_tail expected=0.05 observed=0.25 delta=+0.2 share of tokens whose probability changed by more than x2
  FAIL parity_token sample=0 response_token=2 expected=-0.02 observed=-1.52 delta=-1.5 the only token off by more than 0.693
  next: collect_prefill_B_and_repeats
```

Set `source="bypass_copy"` and the same numbers give **UNKNOWN**. There the trainer reuses the engine's scores, so even a difference of zero proves nothing.

From a shell, check a saved case. This [sample](../examples/parity) comes from a small model whose engine started four responses from prompt states cached before the last weight update.

```bash
rewardcheck parity check examples/parity/stale-prefix-cache --baseline examples/parity/limits.json
```

```text
FAIL [arrays, A engine vs C trainer, responses=8, tokens=768, weights=7, limits p99 0.161164 and 0.26% beyond x2 (4 healthy runs, 9216 tokens)]
  FAIL parity_p99 expected=0.161164 observed=0.436607 delta=+0.275443 99% of the tokens should stay within this gap
  FAIL parity_tail expected=0.00260643 observed=0.00390625 delta=+0.00129982 share of tokens whose probability changed by more than x2
  FAIL parity_token sample=s7 response_token=11 expected=-0.689271 observed=-1.75032 delta=-1.06105 the only token off by more than 0.693
  FAIL parity_token sample=s4 response_token=0 expected=-0.869394 observed=-1.85453 delta=-0.985132 the only token off by more than 0.693
  FAIL parity_token sample=s5 response_token=2 expected=-3.58612 observed=-4.28139 delta=-0.69527 the only token off by more than 0.693
  note: prefill agrees with the trainer at 27 of 27 tokens beyond the limit, so look at the generation path, its cache and what it records as the score
  next: compare_score_definition_first_token_and_cache
```

The command also writes `report.json` next to the case. Exit codes suit a CI job.

| Code | Status | Meaning |
|---:|---|---|
| 0 | PASS | The scores stay within the limits on this batch |
| 1 | FAIL | The report names a contradiction |
| 2 | UNKNOWN | Evidence is missing, nothing was decided |
| 3 | ERROR | The command could not run |

## Record what the comparison needs

Different weights, other input tokens or another definition of the score all look like a defect. RewardCheck asks for this evidence before it judges a number. **What you leave out never turns into a pass.**

| `Evidence` | What to record |
|---|---|
| `rollout_revision`, `actor_revision` | The weights each side scored with. If the job does not number them, give both the same name only when you know they were equal. |
| `source` | `"frozen_recompute"` for a separate pass with the old weights, `"pre_update_forward"` for a training forward before the first optimizer step. `"bypass_copy"` and `"live_forward"` cannot stand in for C. |
| `inputs_matched` | `True` once the token IDs of prompt and response were compared. Pass `engine_ids` to have RewardCheck compare them. |
| `raw_t1_unfiltered` | `True` for temperature 1 without top-p, top-k, penalties or dropout. |
| `transform` | Instead of raw scores, what both sides applied, such as `"temperature=0.8"`. |
| `environment` | Devices, precision, commits and parallel layout. Limits only apply where they were measured. |
| `synchronous` | `True` if the job promises equal weights. Different revisions are then a FAIL instead of UNKNOWN. |
| `bitwise` | `True` if the stack promises bit-identical scores. Otherwise a response whose scores are identical on both sides is treated as a copy. |

Fillers such as `None`, `"unknown"` or SGLang's `"default"` count as not recorded. A copy that was altered on the way cannot be recognized, so state `source` as it is.

Three findings do not wait for the weight revisions, because no other weights explain them.

- The two sides hold different tokens, lengths or masks.
- The trainer's scores fit the neighboring token or another response far better than chance allows. The report names the response.
- The mean of `exp(C - A)` is above one. Tokens drawn from the recorded scores average to one for any trainer that has not learned from these tokens yet. This finding needs `source` and the sampling options.

## Set the limits

Rounding differs between devices, engines and precisions. Take limits from runs you trust and fix them before you look for a fault.

```bash
rewardcheck parity baseline runs/healthy1 runs/healthy2 runs/healthy3 --output healthy.json
rewardcheck parity check runs/step17 --baseline healthy.json
```

Use three or more healthy runs with different prompts, each about as large as the batches you will check. All need complete evidence and the same `environment`. Without a history, set limits by hand with `parity.Gate` or `--max-p99` and `--max-tail-rate`. The report then calls them engineering limits. Without any limits you get the measurements and **UNKNOWN**.

| Limit | What it bounds | `baseline` sets it to |
|---|---|---|
| `max_p99` | The gap <code>&#124;C - A&#124;</code> that 99% of the tokens stay within | 1.5 times the worst run |
| `max_tail_rate` | The share of tokens whose probability changes by more than `ratio`, 2 by default | 1.5 times the worst run, plus three tokens of the smallest run |
| `max_gap` | The gap of any single token | 3 times the largest, at least a factor of `ratio` squared |
| `min_tokens`, `min_prompts` | The least evidence for a verdict, also for each of your `buckets`. A single long response is not many samples. | 256 and 1 |

Averages hide small defects. The check also looks at first and last tokens, short and long prefixes, your own `buckets` and the densest stretch inside each response. It compares each with the rest of the batch and allows for the number of places it looked at.

**Calibrated limits find what limits set by hand allow.** With a tail rate of 2%, a fault in one token of 200 is within the limits. In [simulated batches](validation/parity.md#numerical-stress) limits from four healthy runs found nearly all such faults without a false alarm.

## Capture a batch

Copy the scores after the trainer has scored the old policy and **before** rollout correction, which overwrites the mask.

### verl

Set `actor_rollout_ref.rollout.calculate_log_probs=True` and leave bypass mode off. In [`_compute_old_log_prob`](https://github.com/verl-project/verl/blob/8cbf2fe24c5eaf359170a88ca4c6ef715411b9d3/verl/trainer/ppo/v1/trainer_base.py#L1905) call `save_case(self, batch, tq)` right after `metrics.update(calculate_debug_metrics(data))`.

```python
from rewardcheck import parity


def save_case(trainer, batch, tq):
    names = ["prompts", "responses", "response_mask", "rollout_log_probs", "old_log_probs"]
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=names)
    steps = {tag[name] for tag in batch.tags for name in ("min_global_steps", "max_global_steps")}
    rollout = trainer.config.actor_rollout_ref.rollout
    evidence = parity.Evidence(
        rollout_revision=str(steps.pop()) if len(steps) == 1 else None,
        actor_revision=str(trainer.global_steps - 1),
        source="frozen_recompute",
        inputs_matched=True,  # the trainer reads the IDs the agent loop sent and received
        raw_t1_unfiltered=rollout.temperature == rollout.top_p == 1 and rollout.top_k in (-1, 0),
        environment="8x H100, verl 8cbf2fe2, SGLang tp=2, Megatron tp=4",
    )
    case = parity.from_verl(data, keys=batch.keys, evidence=evidence)
    parity.save(case, f"runs/step{trainer.global_steps}", framework="verl")
```

If the engine records the experts of a mixture-of-experts model, add `"routed_experts"` to `names`.

Both sides divide by the temperature, so at another temperature declare `transform="temperature=0.8"`. By default verl asks vLLM for processed scores. Those are normalized again after top-p or top-k, while the trainer's are not. The two then differ by definition.

`from_verl` also reads a padded `DataProto`, a `TensorDict` or a plain dictionary with the same names. To test engine and trainer without training, [this patch](../patches/verl-capture.patch) adds an optional `--capture-dir` to verl's own `scripts/rollout_logprob_diff.py`. It also numbers the script's weight updates, so that a capture can name them.

### slime

Start the job with `--dump-details runs/dump --get-mismatch-metrics`. The second option makes slime score the old policy in a pass of its own.

```python
import torch

from rewardcheck import parity

kinds = ("rollout_data", "train_data")
rollout, train = (torch.load(f"runs/dump/{kind}/0.pt", weights_only=True) for kind in kinds)
evidence = parity.Evidence(
    actor_revision="1",
    source="frozen_recompute",
    raw_t1_unfiltered=True,
    environment="8x H100, slime 7acc8813, SGLang tp=2, Megatron tp=4",
)
case = parity.from_slime(rollout, train, evidence=evidence)
parity.save(case, "runs/rollout0", framework="slime")
```

Samples are matched by their rollout position, never by the order in which ranks were gathered. Tokens, lengths and masks of both dumps are compared on the way. slime stores the engine's weight version on every sample but not the trainer's. In a synchronous run from step zero that sends weights after each rollout, rollout `N` trains on version `N + 1`.

Without `--get-mismatch-metrics` the dump holds the scores of the training forward. They count as C only when each rollout takes one optimizer step, which RewardCheck reads from the dump.

### Another trainer

Pass rows of any length to `from_arrays`. It reads lists, NumPy and JAX arrays, and Torch tensors, nested ones included.

- `mask` leaves out padding and tool output. Without one, 16 equal pairs of scores in a row at either end of a response are taken for padding and the result is **UNKNOWN**.
- `responses`, `prompts` and `engine_ids` have the token IDs compared. Only all three together prove `inputs_matched`. Without `prompts` a difference in the response is still found.
- `keys` names the responses and `buckets` groups them, for example by length or task.

### Score B

`sglang_requests` builds one `/generate` payload per response. Send them to the engine that sampled, then hand the replies to `read_sglang`.

```python
payloads = parity.sglang_requests(case)
outputs = {
    key: requests.post(f"{url}/generate", json=payload).json() for key, payload in payloads.items()
}
report = parity.check(case, gate=gate, prefill=parity.read_sglang(case, outputs))
```

For another engine, pass `prefill={key: [(score, token_id), ...]}` with one pair per response token. Engines score a prompt without the sampling transform, so B needs raw scores. Pass a second prefill as `prefill_again` and a second trainer pass as `actor_again`. If one side does not repeat its own numbers, the report asks you to stabilize it first.

B is optional, but it is never ignored. Where A and C agree, B has to agree too, otherwise the report fails on `parity_prefill`. The batch itself is consistent then. The engine's prefill returned scores of other tokens or of another request, and nothing should be built on them. You may leave responses out. A response whose scores are incomplete or belong to other token IDs makes the report **UNKNOWN**.

The command line reads the same data from `prefill.json`, `prefill_again.json` and `actor_again.json` next to the case.

## Follow the next step

| `next_probe` | What to do |
|---|---|
| `compare_input_ids`, `fix_first_input_divergence` | Compare the token IDs both sides read. The report names the first one that differs. |
| `collect_frozen_recompute` | Score the tokens again with the old weights, without a copy and before an update. |
| `record_weight_revisions`, `resync_same_revision_and_rescore` | Stamp both sides with a weight version. If they differ, send the weights again and repeat. |
| `recapture_raw_scores_at_temperature_1` | One side applied a temperature, a filter or a penalty. Record raw scores or declare the shared transform. |
| `calibrate_on_healthy_runs`, `collect_more_responses` | The limits do not cover this case yet. |
| `complete_the_capture`, `fix_invalid_scores` | Scores are missing, not finite or placeholders. |
| `fix_token_or_row_alignment` | Scores belong to a neighboring token or another response. Look at offsets and the order of gathered rows. |
| `fix_response_mask` | The mask leaves out the token that ended each response. |
| `collect_prefill_B_and_repeats` | Get B for the failing responses, twice. |
| `fix_prefill_scoring` | B is incomplete, or it contradicts A and C while they agree. Check that the prefill scored these tokens with the same weights, then the engine's prompt scoring. |
| `stabilize_engine_then_repeat`, `stabilize_trainer_then_repeat` | This side moves between two passes. Pin the worker, batch and layout. |
| `compare_score_definition_first_token_and_cache` | B agrees with the trainer. Look at the generation path: prefix cache, first token, recorded value. |
| `check_weights_then_compare_layers_and_routing` | B agrees with A. **Check the weights on both sides first.** An engine that never received an update agrees with itself too. Then compare layers. |
| `shrink_to_one_sample_and_recapture` | Both gaps are large. Reduce the case to one response. |

### Compare layers

Dump a few layers of one failing response on both sides with [SGLang's comparator](https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/debug_utils/comparator), then read its report.

```python
print(parity.read_layers("runs/probe/layers.jsonl", names=["mlp_output"], layers=range(4)))
```

It names the earliest compared tensor that differs. Tensors that were skipped or missing are listed, because the real start may be among them. A report that was cut short is **UNKNOWN**. An error can shrink in later layers, so a match further down proves nothing about earlier ones.

## Test a fix before you adopt it

Mixture-of-experts models can route a token to different experts on each side. Routing replay (R3) lets the trainer reuse the engine's choice. RewardCheck certifies that option only when all of this holds.

1. The same responses fail without replay, pass with it and **fail again** once it is off, by more than the runs differ among themselves.
2. New short and long prompts at the production batch size stay within the limits.
3. Scores still agree after a real update and weight transfer.
4. Throughput keeps at least 95% and memory stays under the limit you gave.

### Plan the runs

Save the failing case with **every option the job was started with**. Without that list nobody can tell whether replay is on already.

```python
options = ["model_engine=megatron", "actor_rollout_ref.rollout.temperature=1.0"]  # and the rest
parity.save(case, "runs/step17", framework="verl", options=options)
```

```bash
rewardcheck parity check runs/step17 --baseline healthy.json
rewardcheck parity plan runs/step17 --allow prefill,layer_diff,r3 --max-peak-gib 75
```

`plan` proposes replay only when the case holds a complete record of the experts, the option is off and nothing simpler is left to fix. Otherwise it says why not. The adapters read the experts where the batch holds them, `routed_experts` in verl and `rollout_routed_experts` in slime. For another trainer, name them with `parity.route_id` and pass the result as `Evidence.routes`.

`plan.json` is a list for people to read. It names the samples and the options of each step and holds no commands. If the case changes, plan again. **RewardCheck starts no process and the default budget is zero.**

### Store the runs

Run the steps with your own launcher. Each one gets a directory `runs/step17/trials/<step>/` with a `receipt.json` that states its `gpu_minutes`.

| Step | Store next to the receipt | Also in the receipt |
|---|---|---|
| `prefill` | `prefill.json`, `prefill_again.json`, `actor_again.json` | |
| `layer_diff` | `layers.jsonl` from the comparator | |
| `r3_control`, `r3_replay`, `r3_rollback` | A capture of the same responses, tokens and engine scores | |
| `holdout_short_original`, `holdout_short_recipe`, the same for `long` | A capture of new prompts, the same ones for both | `production_batch` |
| `after_update` | A capture after one optimizer step and weight transfer | `update_finite`, `weights_changed`, `loss_inputs` |
| `performance` | | `tokens_per_s` with `original` and `recipe`, `peak_gib` |

Write captures with `parity.save` and pass it the options the step ran with. They must equal those in `plan.json`. Each capture needs a `run_id` of its own and the `environment` of the case. `loss_inputs` is the report of [`grpo.check_arrays`](frameworks.md#advantages-from-a-group-baseline) or [`check_correction`](#check-the-correction-that-reaches-the-loss) on that step.

```python
from dataclasses import asdict

receipt = {
    "gpu_minutes": 12.5,
    "update_finite": True,  # no NaN in the loss, the gradients and the new weights
    "weights_changed": True,  # the engine's weights differ from before
    "loss_inputs": {"findings": [asdict(finding) for finding in report.findings]},
}
```

### Get the decision

```bash
rewardcheck parity verify plan.json --runner local --gpu-minutes 60
```

After a pass `artifacts/` holds `recipe.patch` with the options that differ, `replay.json` with the pinned versions, `report.json` and `trials.jsonl`. The label reads `COMPATIBLE_ON_PROBES`. In every other case it is `KEEP_ORIGINAL`, no recipe is written and the report names what is missing.

To drive your own cluster, implement the two methods of [`parity.Runner`](../src/rewardcheck/parity/recipe.py) and call `parity.verify` from Python. A temperature change, wider limits, skipped samples or copied scores are never proposed.

## Check the correction that reaches the loss

Truncated importance weights soften a mismatch. `check_correction` recomputes token-level weights and rejection from A and C, and compares them with what the loss received.

```python
report = parity.check_correction(case, weights=weights, cap=2.0, mask=mask, keep=(0.5, 2.0))
```

`cap` truncates `exp(C - A)`. `keep` rejects tokens whose ratio leaves its range, and `mask` is the response mask after that. For a job that only rejects tokens, leave out `weights` and `cap`. Copy the weights before they are cast to half precision.

verl's `rollout_is_threshold` maps to `cap`. Its token-level rejection bounds the inverse ratio, so pass `keep=(1 / upper, 1 / lower)`. A pass means the rule was applied as declared. The two sides still disagree.

## Share a case

`save` writes `manifest.json` with scores, positions, versions and options. Samples are renamed `s0`, `s1` and so on. Token IDs can spell the text, so they go to `tokens.json`. **Keep that file private.** The manifest alone reproduces the verdict. Only the prefill comparison needs the tokens.

Read `context` and `environment` before you share a manifest. They hold what you passed in.

## Not covered

- Faults smaller than the limits. They pass when they hit few tokens without a pattern, or when every gap stays within the noise of healthy runs.
- Tokens drawn at one temperature while the engine records raw scores at temperature 1. Both columns agree, and nothing in them shows how the tokens were drawn.
- The full vocabulary. Only sampled tokens are compared, so no exact divergence is computed.
- A verdict on which side is right. B equal to A and different from C is also what stale weights in the engine look like.
- Asynchronous jobs whose responses span several weight versions. They give **UNKNOWN**.
- Speculative decoding with a draft model, which was not tested. N-gram speculation passed on [a live engine](validation/parity.md#a-live-engine).
- Multimodal inputs. Responses with several generated turns are compared once tool output is masked, but no live multi-turn job was tested.
- Sequence-level or batch-normalized importance weights.
