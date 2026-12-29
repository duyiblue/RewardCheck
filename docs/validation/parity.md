# Parity validation

[Use the check](../parity.md) · [All 93 bugs](parity-bugs.md) · [Raw results](parity.json) · [Sample cases](../../examples/parity) · [Run it again](#run-it-again)

Does the [parity check](../parity.md) find real defects, and does it leave sound runs alone? The table summarizes four CPU experiments from December 26 and 27, 2026. A [separate GPU replay](#offline-gpu-replay) below checks the revised reporting rules.

| Evidence | What ran | Result |
|---|---|---|
| [Real bugs](#real-bugs) | Upstream code from before and after 70 fixes in 10 projects, equal weights declared where a job recorded none | 71 of 71 sound captures pass, 61 of 62 faulty ones fail |
| [Live engine](#a-live-engine) | vLLM 0.36.0 while it samples, updates its weights and changes adapters | 26 of 26 sound runs pass, 32 of 36 faulty ones fail |
| [Injected faults](#injected-faults) | A trained mixture-of-experts model with 5M parameters | 24 of 24 sound runs pass, 40 of 42 faulty ones fail |
| [Numerical stress](#numerical-stress) | 4,500 simulated batches | No false alarm in 660 healthy batches of 1,024 tokens or more |

These are archived measurements from [714f397](https://github.com/tomtommyyuan/RewardCheck/tree/714f397). Subsequent checks treat a mean shift alone as UNKNOWN and retain the suggested next measurement. The live, injected and stress counts below use the earlier rule. The historical captures remain regression fixtures. The check was improved after each blind run below, and the blind numbers are lower. Gaps are differences between two log probabilities. *p99* is the gap that 99% of the tokens stay within.

## Offline GPU replay

Run `rewardcheck parity demo` to check the [96-token fixture](../../src/rewardcheck/parity/qwen.json) with only the installed package. The command checks the same response twice. The first comparison deliberately declares temperature 1 and supplies only raw scores. The second adds the processed scores at temperature 0.7. A successful reproduction exits 0. The demo uses one prompt, a 96-token minimum, p99 of 0.15 nat and a 5% tail limit beyond a factor of two. These are illustrative limits.

The fixture contains only selected-token scores from Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`, batch 30, row 0, sampling seed 107729. We matched prompt IDs and all response IDs across raw and processed vLLM 0.11.0 runs. The trainer column comes from a separate frozen Transformers 4.57.1 forward pass. Scores are stored as natural logarithms. Position 4 has the largest absolute gap between recorded and sampling log probabilities.

The wider replay covered Qwen3-0.6B and SmolLM2-135M in FP16 on a single V100 with PyTorch 2.8.0. Each model and score mode used four calibration batches with different seeds. They shared an engine process. For the temperature and top-p comparisons, 280 of 288 responses matched in full across runs. The same controls appear in several comparisons.

| Comparison | Result across the two models |
|---|---|
| Raw scores with engine prefill and frozen recomputation, temperature 1 | 40/40 batches of 96-token responses and 12/12 of 256-token responses passed |
| Temperature 0.7 or top-p 0.95, falsely declared unmodified, matching responses only | 24/24 passed on raw scores alone with sampling UNKNOWN. Adding processed scores gave 24/24 sampling failures |
| Unmodified generation with both scores and an identical trainer repeat | 4/4 passed |
| Only the trainer rescored at 0.7, with engine prefill available | 40/40 failed and recommended checking temperature first |
| One injected threefold change at response position 47 in one row per healthy batch | 0/40 detected by the calibrated limits. Manual limits of 0.15, 5% and `--max-gap 1.0` detected 40/40 |

Paired responses may favor easy-to-reproduce sequences. These are diagnostics on frozen models. They do not test an optimizer step, distributed synchronization or routing replay.

## Real bugs

Three agents searched the history of ten projects for fixes to log probability bugs. They read each diff and wrote a script that runs the upstream code from the commit before the fix and from the fix. That gave [71 cases for 70 fixes](parity-bugs.md). Another 23 fixes were read but not run. The agents were told not to look at this repository, and they labeled every capture before anything was judged. Of the 142 captures, 71 are sound, 62 are faulty and 9 hold too little evidence for a verdict.

The check and its limits, p99 0.15 and 5% of tokens beyond a factor of two, were frozen and hashed first. The verdicts were stored before the labels were opened. After each group the code was improved, so only the first look at a group counts as blind. The scripts run one or a few prompts, so one prompt and four tokens are enough for a verdict here. The defaults ask for 8 and 256.

Rechecking the fixtures with the revised code, including prefill where recorded, gives 71 healthy passes and 61 of 62 fault detections with the short-fixture settings and equal revisions declared. The remaining fault is UNKNOWN. Keeping the recorded revisions and requiring the default sample counts gives 7 healthy passes, 22 fault detections and 40 undecided faults. No labeled fault passed in either comparison. This is a regression test on known cases.

| Group | Captures | Blind | Blind, equal weights declared | Archived code, equal weights declared |
|---|---:|---|---|---|
| TRL, NeMo RL, AReaL, OpenRLHF, Megatron-LM | 48 | 31 as labeled, 16 undecided, 1 other | weights were recorded | 48 as labeled |
| verl, slime, Miles | 50 | 11 as labeled, 39 undecided | 48 as labeled, 1 undecided, **1 fault passed** | 49 as labeled, 1 undecided |
| SGLang, vLLM | 44 | 15 as labeled, 28 undecided, 1 other | 41 as labeled, 1 other, **2 faults passed** | 43 as labeled, 1 other |

*Undecided* means UNKNOWN where the label asks for a verdict. *Other* means FAIL where the label says UNKNOWN. That happened when one side held fillers or a single score for a whole response, and both answers are defensible. **No sound capture failed in any of these runs.**

What the blind runs taught:

- **Most jobs do not record which weights scored a token.** That kept 66 captures of the last two groups undecided. The report gives the numbers and withholds the verdict. Declaring equal weights settles them. This second pass was planned in advance for the engines, but for verl, slime and Miles only after their labels were open.
- **The first version refused a temperature that both sides share.** That left 16 captures undecided. `transform` now declares it.
- **An engine's prefill can be wrong while A and C agree.** Two engine faults passed because B was not read in that case. B now has to agree as well.
- **Rounding is smaller than the noise.** [slime #245](https://github.com/THUDM/slime/pull/245) stored the engine's scores in half precision, off by up to 0.022. Two sound engines differ by more. The first version passed it. Now it stays undecided, because the engine's scores are the trainer's with fewer digits, and a copy looks the same. In a run with noise it would pass with the remark that every score is a bfloat16 number.

In 53 failing captures the report names a first token out of limits. It is the first wrong token in 20, a later wrong one in 30 and a sound one in 3.

**The same check confirms the repair.** Of the 62 cases that fail before the upstream fix, 61 pass after it. The last one is labeled undecidable. Since [its fix](https://github.com/inclusionAI/AReaL/pull/1569) the record shows that a response spans two weight versions.

### Next to verl's own metrics

verl already logs numbers about this mismatch, without limits. Ten of them were computed on the same captures. Each got a limit that suits it: 1.5 times its worst value on all sound captures.

| | Found, of 62 faulty captures |
|---|---:|
| `parity.check` | 61 |
| Any of the ten metrics | 58 |
| The best single one | 58 |

**A well-chosen limit on the largest gap finds most of these bugs.** The metrics cannot see a wrong prefill or a mask that drops the final token. What the report adds is a position, a side to look at, a next step and no verdict where the comparison means nothing.

## A live engine

vLLM 0.36.0 ran from its CPU build with its own scheduler, prefix cache, sampler, weight reload and LoRA manager. Each run sampled 24 responses of 96 tokens in bfloat16. The engine stamped them with its weight version, named the experts it used and scored the finished text again for B. Transformers took the trainer's part. Limits come from four sound runs of the same engine and model, which are not counted here.

| Sound runs | Passed | p99 |
|---|---:|---|
| New prompts | 8 of 8 | 0.09 to 0.14 |
| Prompts from the prefix cache, two responses per prompt, prefill in chunks of 32 tokens | 6 of 6 | 0.08 to 0.12 |
| Preemption, 28 times, and n-gram speculation, 981 draft tokens accepted | 4 of 4 | 0.08 to 0.13 |
| Weights updated in the running engine, prefix cache cleared, with [one fix added](#an-update-that-silently-broke-the-engine) for the mixture-of-experts model | 4 of 4 | 0.03 to 0.13 |
| A new LoRA adapter under the old name | 4 of 4 | 0.03 |

| Faulty runs | Found | p99 |
|---|---:|---|
| Sampling options nobody recorded: temperature 0.7, top-p 0.95, top-k 20, min-p 0.05, repetition penalty 1.1 | 10 of 10 | 0.12 to 1.13 |
| Trainer with a cleared router, two experts swapped, another rotary base, logits one position late or two rows swapped | 10 of 10 | 0.44 to 11.2 |
| Engine one weight update behind, at learning rates 1e-3 and 1e-4 | 4 of 4 | 0.30 to 4.39 |
| Prefix cache kept across a weight update | 2 of 2 | 0.31 to 0.36 |
| Weight update in vLLM 0.36.0 [as released](#an-update-that-silently-broke-the-engine) | 2 of 2 | 16.0 to 16.9 |
| Tied output head keeps its old weights, as before [vLLM #67782](https://github.com/vllm-project/vllm/pull/67782) | 2 of 2 | 0.12 to 0.13 |
| Cache of the previous LoRA adapter reused, as before [vLLM #59335](https://github.com/vllm-project/vllm/pull/59335) | 2 of 2 | 0.15 to 0.17 |
| The same with two adapters that are almost alike | **0 of 2** | 0.03 to 0.04 |
| Rotary frequencies rounded to bfloat16 | **0 of 2** | 0.09 to 0.17 |

Each fault was made in the computation of one side, no score was edited. An update is one optimizer step. A second small model with a tied output head served the LoRA and output head cases.

**The four missed runs lie within the noise of sound ones.** Whether a stale cache shows depends on how far the policy moved. The two adapters disagreed by a p99 of 1.0 and 1.4 in the runs that failed and 0.12 in the runs that passed. Only the weak pair was tried at first. The strong pair was added when it showed nothing.

### Raw scores hide how the tokens were drawn

vLLM can report raw scores while a temperature or a filter draws the tokens. The policy on record is then not the one that sampled, and yet both columns agree. The check passed all 10 runs of this kind, with p99 0.06 to 0.10.

An engine reports one kind of score. So a second engine sampled with the same seeds, drew the same tokens and reported the scores after temperature and filters. [With both kinds](../parity.md#another-trainer) all 10 runs fail, and the two runs that drew from the raw scores still pass.

### An update that silently broke the engine

In vLLM 0.36.0, reloading a mixture-of-experts model on a CPU leaves it broken. No error appeared. The responses carried the new weight version, and B agreed with A. Only the trainer disagreed, by up to 25.8 on a single token. The report asked to check the weights and then to compare layers. Next to a freshly started engine, the first layer output that differed came from the experts of layer 0.

vLLM packs expert weights for its CPU kernel at startup and skips that step when it reloads them. The kernel then reads the new weights in the wrong layout. With the step added, the update passes, and all 56 recorded module outputs match a fresh start bit for bit. The defect needs `VLLM_RELOAD_MODE=layerwise`. The default mode refuses to reload this model on a CPU.

This experiment found the defect on its own, though not first. [An open pull request](https://github.com/vllm-project/vllm/pull/70729) has described the cause since November 30, 2026. On December 27 it was not merged, and vLLM's main branch still skipped the step.

## Injected faults

A Qwen3 mixture-of-experts model with 5M parameters learned the source code of Python's standard library. It sampled in padded batches with a key-value cache and scored the same tokens again in full forward passes. Each case changes one thing in that computation. The limits come from four sound runs: p99 0.161 and 0.26% of tokens beyond a factor of two.

| Sound runs | Passed | p99 |
|---|---:|---|
| New prompts | 20 of 20 | 0.07 to 0.10 |
| Trainer in float32, or its log-softmax in bfloat16 | 4 of 4 | 0.05 to 0.09 |

| Faulty runs | Found | p99 |
|---|---:|---|
| Temperature 0.7 or 1.3 not recorded, or raw samples recorded at 0.7 | 6 of 6 | 1.03 to 2.38 |
| Top-p 0.95 and 0.99 | 4 of 4 | 0.09 to 0.10 |
| Top-k 20 and min-p 0.05 | 4 of 4 | 0.28 to 0.33 |
| Prefix cache from before a weight update | 2 of 2 | 0.17 to 0.33 |
| Engine one weight update behind, at learning rates 1e-3 and 1e-4 | 4 of 4 | 0.31 to 3.20 |
| Engine weights rounded to 4 bits | 2 of 2 | 0.57 to 0.58 |
| A cleared router or two experts swapped | 4 of 4 | 2.09 to 3.93 |
| Router weights rounded to 4 and to 5 bits | **3 of 4** | 0.16 to 0.28 |
| Another rotary base or norm epsilon | 4 of 4 | 0.55 to 1.07 |
| Padding counted as positions, logits one position late, two rows swapped | 6 of 6 | 0.36 to 11.1 |
| Rotary frequencies rounded to bfloat16 | **1 of 2** | 0.11 to 0.23 |

**Top-p leaves every gap as small as in a sound run.** Only the mean ratio exposes it. The trainer gives some probability to tokens the engine could not have picked.

Two more runs drew at temperature 0.7 and recorded raw scores. They pass with p99 0.06, because both columns agree. Once the scores [after temperature](../parity.md#another-trainer) are recorded as well, both runs fail and all 24 sound ones still pass.

verl's metrics got the same rule for their limits, 1.5 times the worst of the same four sound runs.

| | Found, of 42 faulty runs | False alarms, of 24 sound runs |
|---|---:|---:|
| `parity.check` | 40 | 0 |
| `rollout_probs_diff_mean`, the best single metric without a false alarm | 39 | 0 |
| `rollout_probs_diff_max` | 24 | 1 |
| Any of the ten | 42 | 5 |

### Where the report points

A failure is easier to fix when the report says where to look. A next step fits when it leads to the side and the part that was changed.

| What was wrong, here and in the live engine | Runs that fail | Fitting next step from A and C alone | After B was added |
|---|---:|---:|---:|
| Sampling options nobody recorded | 24 | 24 | 24 |
| Two rows swapped | 4 | 4 | 4 |
| Weights or computation of one side | 38 | asks for B | 38 |
| Cached prompt states from other weights | 6 | asks for B | 5 |

Where A and C are not enough, the report asks for B. That costs one prefill of the responses that fail. No training step was repeated and no option was changed to get there. verl's metrics describe the batch as a whole. They name no response, token or side.

### Routing replay

The engine's experts were replayed in the trainer, both offline and with the live engine, and judged by the [rule for adopting that option](../parity.md#test-a-fix-before-you-adopt-it).

- **Replay repairs a router that is slightly off.** With the trainer's router rounded to 5 bits, some close calls between experts fall the other way. Replay removes the gap, and both runs pass. With 4 bits, the router's scores are off as well. Replay halves the gap, which is not enough, and both runs fail.
- Of 30 runs with another fault in the trainer, 28 fail. Better numbers under replay did not hide the defect. The other 2 have rounded rotary frequencies, which the check also missed in those runs.
- Of 28 sound runs, 26 stay UNKNOWN, because they are within the limits without replay. In the other 2, close calls between experts alone broke the limits, which come from replayed runs and are stricter here. Replay removed those gaps, so they pass.

## Numerical stress

The scores are simulated, with noise and rare bursts. Batches hold between one response and 128. The limits are p99 0.25 and 2%, set by hand, and one prompt is enough for a pass.

| Sound batches | Passed |
|---|---:|
| 1,024 tokens or more | 660 of 660 |
| 256 to 1,023 tokens | 200 of 203 |
| Under 256 tokens | 130 of 137 |

`min_tokens` is 256 by default. The last row shows why.

| Faulty batches | Found of 100 |
|---|---:|
| Last token of every response; engine stores a wrong first score; two rows swapped; scores one token late; other weights, logits off by 0.4; top-p 0.95; top-p 0.8; temperature 0.8 | 100 |
| Half of one response | 99 |
| First token of every response | 98 |
| Other weights, logits off by 0.12 | 95 |
| 10 tokens of one response | 81 |
| First token of every fourth response | 62 |

Without a weight version, another 700 batches stay UNKNOWN whether they are sound or not, since other weights could explain every gap. Swapped rows and scores that sit one token late still fail without one, 100 of 100 each. So do 69 of 100 batches of raw samples stored at temperature 0.7.

### Faults in very few tokens

Here the trainer scored a few tokens in the wrong context, in batches of 32 responses. Each batch was judged with the limits above and with limits that `baseline` took from four sound batches.

| Wrong tokens | Found of 100, limits set by hand | Found of 100, limits from sound batches |
|---|---:|---:|
| 1 token in 1,000 | 0 | 100 |
| 1 token in 200 | 0 | 100 |
| Second token of every response | 1 | 100 |
| First token of every tenth response | 52 | 97 |
| 4 tokens of one response | 0 | 100 |

**Take the limits from healthy runs.** A tail rate of 2% allows such faults, and it has to where nothing is known about a stack. In a stack whose noise was measured they stand out. The 100 sound batches of the same size passed under both.

## What this does not show

- **No GPU and no production job.** All models are tiny. In the bug cases, Ray, servers, CUDA and compiled kernels were replaced by stand-ins. The size of a gap says nothing about real runs.
- **No routing replay recipe was certified on a real workload.** `plan` and `verify` were tested with recorded trials.
- **One live engine on one machine.** SGLang was not run as a server. vLLM's logits were widened to float32 before sampling, because its bfloat16 kernel could not be compiled for this CPU. The kernel begins with the same conversion.
- **Faults smaller than the noise of sound runs pass.** Rounded rotary frequencies were missed in 3 of 4 runs and a router rounded to 5 bits in 1 of 2.

## Run it again

The stored captures replay in seconds with the [base environment](../../CONTRIBUTING.md#run-your-first-test).

```bash
.venv/bin/python -m pytest -q tests/test_parity_bugs.py tests/test_parity_examples.py
```

The labels are part of the repository now, so this is a regression test and no longer blind. To run the upstream code itself, follow the [reproduction guide](../../experiments/parity_bugs). [CONTRIBUTING](../../CONTRIBUTING.md#repeat-the-parity-experiments) explains how to repeat the other experiments.
