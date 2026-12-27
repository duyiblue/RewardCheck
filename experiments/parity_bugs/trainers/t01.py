"""Megatron-LM !3718: the dynamic engine gathers each logprob at the INPUT token of the step.

Upstream: DynamicInferenceContext.calculate_log_probs and DynamicInferenceEngine.post_process_requests,
          before (410222b3e) and after (1b075299e). The per-token list is prompt_log_probs +
          generated_log_probs, as examples/inference/gpt/gpt_dynamic_inference.py joins them.
Harness:  the forward pass (tiny random Qwen2 in bf16 with KV caches), sampling and admission
          (_megatron_engine.py); C is a separate float32 forward.
          B is the same upstream engine code asked to score prompt+response as a prompt.
"""
from itertools import repeat
from typing import Dict, List, Optional, Tuple

import torch.nn.functional as F
from types import SimpleNamespace

import _megatron_engine as eng
from _common import *

BEFORE = "410222b3ec5e05f53871e7371e02128eff38c7e8"
AFTER = "1b075299e346ff987114b28f79f993fda6674405"
CTX = "megatron/core/inference/contexts/dynamic_context.py"
ENG = "megatron/core/inference/engines/dynamic_engine.py"


def main():
    args = arguments()
    model = tiny_lm(seed=101)
    engine = as_engine(model)
    prompts = random_prompts(8, 256, seed=11)
    # Two requests stay active to the end: the old code crashes on a step with a single active token.
    limits = [24, 31, 18, 40, 27, 22, 34, 29]
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        ns = dict(torch=torch, F=F, repeat=repeat, Status=SimpleNamespace(COMPLETED="completed"))
        calc, = load_defs("megatron", sha, CTX, ["DynamicInferenceContext.calculate_log_probs"], ns)
        post, = load_defs("megatron", sha, ENG, ["DynamicInferenceEngine.post_process_requests"], ns)
        kw = dict(passes_new_tokens=variant == "after", returns_tuple=False, new_style=False)
        done = eng.run(engine, prompts, limits, 7, calc, post, **kw)
        responses = [done[i].generated_tokens for i in range(8)]
        joined = [done[i].prompt_log_probs + done[i].generated_log_probs for i in range(8)]
        A = [row[len(p) - 1 :] for row, p in zip(joined, prompts)]
        # B: the saved prompt+response goes back in as a prompt.
        full = [p + r for p, r in zip(prompts, responses)]
        scored = eng.run(engine, full, [1] * 8, 7, calc, post, **kw)
        B = [scored[i].prompt_log_probs[len(prompts[i]) - 1 : len(full[i]) - 1] for i in range(8)]
        C = score_all(model, prompts, responses)
        keys = [f"req-{i}" for i in range(8)]
        bad = variant == "before"
        finish(args, "t01", "megatron-3718", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
            rollout_log_probs=A, old_log_probs=C, prefill=prefill_field(keys, responses, B),
            rollout_revision="iteration-12", actor_revision="iteration-12", source="frozen_recompute",
            temperature=1.0, top_p=None, top_k=None,
            notes="Synchronous run. The trainer scored the same tokens in a separate no-grad pass before the update."),
            verdict="FAIL" if bad else "PASS", faulty_side="A" if bad else "none", true_logps=C, tol=0.25, also_wrong=("B",) if bad else (),
            explanation=(
                "Engine logprob i was read at the token fed into step i instead of the token sampled at step i, so A is the "
                "probability of repeating the previous token. B is wrong in the same way because the engine's prompt scoring uses the same gather."
                if bad else "Gather uses the left-shifted ids plus the newly sampled token. A, B and C agree up to bf16 noise."))


if __name__ == "__main__":
    main()
