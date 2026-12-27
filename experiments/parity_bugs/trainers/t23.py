"""NeMo RL #2443: with force_on_policy_ratio, prev_logprobs changes from a real re-score to a block of zeros.

This is a deliberate upstream change, not a bug: the loss ignores the stored prev_logprobs in this mode and uses the
detached current values instead. It is here because the same exported field stops being evidence from one version to the next.
Upstream: the inline logprob block of grpo_train (nemo_rl/algorithms/grpo.py) at 477ab021 (before) and e7266a92 (after).
Harness:  the policy object behind it (tiny random Qwen2 in float32), the engine (bf16), the batch and the config dict.
"""
from contextlib import nullcontext
from types import SimpleNamespace

from _common import *

BEFORE = "477ab021306437e6adb52d3d34ba60fa181c7927"
AFTER = "e7266a92f7f4761f1d3821c910744967102414c2"
GRPO = "nemo_rl/algorithms/grpo.py"


class Dict(dict):
    def __class_getitem__(cls, item):
        return cls


def main():
    args = arguments()
    model = tiny_lm(seed=123, eos_bias=4.0)
    engine = as_engine(model)
    prompts = random_prompts(8, 256, seed=124)
    responses, A = generate(engine, prompts, 40, seed=23, eos=2)
    truth = score_all(model, prompts, responses)
    lengths = [len(p) + len(r) for p, r in zip(prompts, responses)]
    ids, width = right_pad([p + r for p, r in zip(prompts, responses)], 0)
    generation = torch.tensor(right_pad([[0.0] * len(p) + a for p, a in zip(prompts, A)], 0.0)[0])
    loss_mask = torch.tensor(right_pad([[0] * len(p) + [1] * len(r) for p, r in zip(prompts, responses)], 0)[0])

    def get_logprobs(data, timer=None):
        att = (torch.arange(width)[None] < data["input_lengths"][:, None]).long()
        with torch.no_grad():
            logps = model(input_ids=data["input_ids"], attention_mask=att, use_cache=False).logits[:, :-1].log_softmax(-1)
        picked = logps.gather(-1, data["input_ids"][:, 1:, None])[..., 0]
        return {"logprobs": torch.cat([torch.zeros(len(picked), 1), picked], 1)}

    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        first = '                print("▶ Preparing for logprob inference...", flush=True)' if variant == "before" else "                # Skip prev_logprobs computation when force_on_policy_ratio=True"
        start = line_of("nemorl", sha, GRPO, first)
        end = next(n for k in range(9) if (n := line_of("nemorl", sha, GRPO, "del extra_multimodal_data", k)) > start)
        block = load_block("nemorl", sha, GRPO, start, end, ["train_data", "extra_multimodal_data"], dict(
            torch=torch, BatchedDataDict=Dict, ClippedPGLossDataDict=dict, print=lambda *a, **k: None, timer=SimpleNamespace(time=lambda name: nullcontext()),
            master_config={"loss_fn": {"force_on_policy_ratio": True}, "grpo": {"skip_reference_policy_logprobs_calculation": True}},
            policy=SimpleNamespace(prepare_for_lp_inference=lambda: None, get_logprobs=get_logprobs),
            flat_messages={"token_loss_mask": loss_mask}, repeated_batch={"loss_multiplier": torch.ones(len(prompts))}))
        train_data = {"input_ids": torch.tensor(ids), "input_lengths": torch.tensor(lengths), "generation_logprobs": generation}
        block(train_data, {})
        C = [train_data["prev_logprobs"][i, len(p) : lengths[i]].tolist() for i, p in enumerate(prompts)]
        keys = [f"g{i}" for i in range(len(prompts))]
        finish(args, "t23", "nemorl-2443", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses], rollout_log_probs=A, old_log_probs=C,
            prefill=None, rollout_revision="step-2", actor_revision="step-2", source="frozen_recompute", temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous run with force_on_policy_ratio enabled. old_log_probs is the batch field prev_logprobs."),
            verdict="PASS" if variant == "before" else "UNKNOWN", faulty_side="none", true_logps=truth,
            explanation=(
                "prev_logprobs is a real re-score with the frozen weights. A and C agree."
                if variant == "before" else
                "Nothing is wrong with this run. The trainer no longer re-scores in this mode and fills prev_logprobs with zeros, so C is a placeholder and says nothing about A. "
                "The source label is what an exporter written for the earlier version would still write."))


if __name__ == "__main__":
    main()
