"""TRL #7866: trainer logprobs over the whole vocabulary, engine logprobs over the top-k/top-p candidates.

Upstream: the real `trl` package at bc28640e (before) and 9f86f15c (after): add_fused_lm_head as GRPOTrainer
          installs it, and GRPOTrainer._get_per_token_logps_and_entropies, which computes old_per_token_logps.
Harness:  the engine (tiny random Qwen2 in bf16; it reports processed logprobs, as TRL configures vLLM, and
          the candidate set of every token, as vLLM >= 0.28 does), padding, and a GRPOTrainer object
          created without __init__ and given only the attributes this method reads.
"""
from contextlib import nullcontext
from types import SimpleNamespace

from _common import *
from _package import use_trl

BEFORE = "bc28640e62eb1c8033090ea636655a480d06633f"
AFTER = "9f86f15c8a033c23f8821ef10400cbc60f78f0e6"
T, K, P = 0.9, 10, 0.9


@torch.no_grad()
def candidates(model, prompt, response):
    """Token ids left after temperature, top-k and top-p at each response position."""
    logits = model(input_ids=torch.tensor([prompt + response]), use_cache=False).logits[0].float()
    rows = filter_logits(logits[len(prompt) - 1 : len(prompt) + len(response) - 1], T, K, P)
    return [torch.nonzero(r > -math.inf).flatten().tolist() for r in rows]


def main():
    args = arguments()
    model = tiny_lm(seed=113, eos_bias=1.0)
    engine = as_engine(model)
    prompts = random_prompts(8, 256, seed=114)
    responses, A = generate(engine, prompts, 48, seed=13, temperature=T, top_k=K, top_p=P, eos=2, processed=True)
    sets = [[sorted({*c, t}) for c, t in zip(candidates(engine, p, r), r)] for p, r in zip(prompts, responses)]
    lefts, width = left_pad(prompts, 0)
    rights, length = right_pad(responses, 0)
    ids = torch.tensor([a + b for a, b in zip(lefts, rights)])
    att = torch.tensor([[int(width - len(p) <= j < width + len(r)) for j in range(width + length)] for p, r in zip(prompts, responses)])
    support = torch.full((8, length, max(len(c) for s in sets for c in s)), -1)
    for i, row in enumerate(sets):
        for t, c in enumerate(row):
            support[i, t, : len(c)] = torch.tensor(c)
    truth = []  # float32 weights, normalised over the engine's candidate set
    for p, r, s in zip(prompts, responses, sets):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([p + r]), use_cache=False).logits[0].float() / T
        truth.append([float((logits[len(p) - 1 + t][c]).log_softmax(-1)[c.index(r[t])]) for t, c in enumerate(s)])
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        load = use_trl(sha)
        GRPOTrainer = load("trl.trainer.grpo_trainer").GRPOTrainer
        trainer = GRPOTrainer.__new__(GRPOTrainer)
        trainer.accelerator = SimpleNamespace(autocast=nullcontext, is_main_process=True)
        trainer.args, trainer.state = SimpleNamespace(report_to=[]), SimpleNamespace(global_step=0)
        scored = copy.deepcopy(model)
        load("trl.trainer.utils").add_fused_lm_head(scored, temperature=T, cast_lm_head_to_fp32=False, outputs=("log_probs", "entropy"))
        extra = {"sampling_mask": support} if variant == "after" else {}
        with torch.no_grad():
            logps, _, _ = trainer._get_per_token_logps_and_entropies(scored, ids, att, length, **extra)
        C = [logps[i, : len(r)].tolist() for i, r in enumerate(responses)]
        keys = [f"c{i}" for i in range(8)]
        bad = variant == "before"
        finish(args, "t13", "trl-7866", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses], rollout_log_probs=A, old_log_probs=C,
            prefill=None, rollout_revision="global_step-30", actor_revision="global_step-30", source="frozen_recompute",
            temperature=T, top_p=P, top_k=K,
            notes="Synchronous run. The engine reports processed logprobs."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=truth, tol=0.25,
            explanation=(
                "The engine reports each token's logprob within the top-k/top-p candidate set it was sampled from. The trainer divides by the temperature but normalises over the whole vocabulary, "
                "so C is too low on every token by -log(probability mass of the candidate set). positions lists the tokens where that is more than 0.25."
                if bad else "The trainer normalises over the candidate sets returned by the engine. A and C agree up to bf16 noise."))


if __name__ == "__main__":
    main()
