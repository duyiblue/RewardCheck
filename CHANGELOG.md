# Changelog

## Unreleased

### Array checks

- Check GAE and returns directly with [`rewardcheck.gae.check_arrays`](docs/frameworks.md#advantages-from-a-value-function). Pass time limits, bootstrap values and padding masks for single-agent, multi-agent and token rollouts.
- Check group baselines with [`rewardcheck.grpo.check_arrays`](docs/frameworks.md#advantages-from-a-group-baseline). Use `baseline="leave_one_out", scale="leave_one_out"` to compute both the mean and standard deviation over each sample's peers.
- Both checks accept lists, NumPy arrays, JAX arrays and Torch tensors without importing a trainer.

### Log probability parity

- Compare the inference engine's log probability of every sampled token with the trainer's using [`rewardcheck.parity`](docs/parity.md) or `rewardcheck parity check`. The report names the first token out of limits in each response and the next measurement to take.
- A pass needs evidence. Missing weight versions, copied scores, sampling options that are not raw, uncalibrated limits, too few prompts and a mask that hides disagreeing tokens return `UNKNOWN`.
- Read batches from verl, slime or plain arrays. An [opt-in patch](patches/verl-capture.patch) lets verl's own diagnostic script save a capture.
- `rewardcheck parity plan` proposes the experiments that would separate the remaining causes, and `verify` judges recorded trials. A routing replay recipe is written only after it passed every constraint, including a reversal and a real update. The limits are fixed before the first trial. No command starts a process.
- Raw scores can be compared with those after temperature and filters. Only that shows tokens which the engine drew from another policy than the one it recorded.
- `parity.check_correction` recomputes truncated importance weights and rejection masks from the scores and compares them with what the loss received.
- `rewardcheck parity share` copies a case without token IDs, options and your names for samples, prompts and buckets. The copy gives the same verdict.
- A run whose options differ from those of the job says so in its report.
- Tested on upstream code from before and after [70 real fixes](docs/validation/parity-bugs.md), on a [live vLLM engine](docs/validation/parity.md#a-live-engine) and on injected faults.

### Trainer adapters

- [Stable-Baselines3](docs/README.md#stable-baselines3) now captures the bootstrap arguments used by the trainer. This covers releases before 2.2 and RecurrentPPO. The adapter accepts fresh, trained and loaded on-policy models with the standard rollout computation. Tested releases span 2.0.0 to 2.9.2.
- [TRL](docs/README.md#trl) now accepts chat prompts, asynchronous scorers, weighted reward functions, extra columns, batch scaling and fields up to 8,192 UTF-8 bytes. The tested combinations span TRL 1.6.0 to 1.20.0 and Transformers 4.56.2 to 5.27.1.
- Other trainer releases can run with a version warning. The TRL report flags a known difference in how 1.5.1 handles rows with no score.

### Numerical checks and reports

- A fully masked group batch returns `UNKNOWN`. A pass requires at least one visible contrast above the numerical tolerance.
- GAE checks a zero target at a time limit independently of the reward magnitude and bootstrap value. Ignored rewards cannot inflate the rounding allowance at other steps.
- The checks account for float32 rounding and return `UNKNOWN` when precision is insufficient. The array checks also detect float16 and bfloat16 results inside lists.
- Printed reports show at most 20 findings. Use `report.findings` for the full list and `REWARDCHECK_DEBUG=1` to investigate an exception locally.

### Testing and packaging

- Added [upstream checks](CONTRIBUTING.md#check-against-upstream-code) for PureJaxRL, MAPPO and NVIDIA NeMo RL, and [opt-in CUDA tests](CONTRIBUTING.md#cuda-checks) for PPO, A2C, RecurrentPPO and tensor inputs.
- The package now installs a `rewardcheck` command. Its size limit moved from 2,200 to 5,500 lines.
- Tested the base package on Python 3.10 through 3.14. The optional dependencies start at `stable-baselines3>=2.0.0` and `trl>=1.6.0`.
- Adopted the [Apache License 2.0](LICENSE). Both the wheel and source distribution include the license and README metadata.
- Added a [trainer guide](docs/README.md), [security guidance](SECURITY.md) and issue forms for bug reports and framework requests.

### Initial implementation

- Check a disposable PPO or A2C rollout for inconsistent advantages at specific environments and time steps.
- Compare fixed GRPO scores with actual loss inputs, test a zero-weight metric and check a declared preference.
- Use the same pytest assertion and four report states across both adapters.
- Record [internal blind cases](docs/validation/README.md) and [installed CPU timings](docs/benchmarks/README.md).
