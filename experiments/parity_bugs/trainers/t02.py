"""Megatron-LM #3777: chunked prefill leaks prompt logprobs into the generated list.

Upstream: DynamicInferenceEngine.post_process_requests and DynamicInferenceContext.calculate_log_probs at
          1d5e68b07 (before) and 46227e0a9 (after), and megatron/rl/rl_utils.py
          align_unpacked_inference_logprobs, which attaches the list to the training tokens.
          Megatron RL asks for skip_prompt_log_probs=True (megatron/rl/inference/megatron.py).
Harness:  the forward pass, sampling, admission and the prompt chunk budget (_megatron_engine.py);
          C is a separate float32 forward. B is the same upstream engine with skip_prompt_log_probs=False.
"""
from itertools import repeat
from typing import Any, Dict, List, Optional, Tuple

import torch.nn.functional as F
from types import SimpleNamespace

import _megatron_engine as eng
from _common import *

BEFORE = "1d5e68b0749f0fc075250fae4e36081d972379a8"
AFTER = "46227e0a967aed733f38eb5ebe5d413b39a5b43a"
CTX = "megatron/core/inference/contexts/dynamic_context.py"
ENG = "megatron/core/inference/engines/dynamic_engine.py"
RL = "megatron/rl/rl_utils.py"


def main():
    args = arguments()
    model = tiny_lm(seed=102)
    engine = as_engine(model)
    # Two prompts are longer than the chunk budget; the rest are not.
    prompts = random_prompts(6, 256, seed=21, lo=6, hi=12) + random_prompts(2, 256, seed=22, lo=34, hi=44)
    prompts = [prompts[i] for i in (0, 1, 6, 2, 3, 7, 4, 5)]
    limits = [26, 33, 30, 21, 28, 36, 24, 31]
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        ns = dict(torch=torch, F=F, repeat=repeat, Status=SimpleNamespace(COMPLETED="completed"),
                  DynamicInferenceEvent=lambda **k: SimpleNamespace(timestamp=0.0),
                  DynamicInferenceEventType=SimpleNamespace(GENERATED_TOKEN="generated_token"))
        calc, = load_defs("megatron", sha, CTX, ["DynamicInferenceContext.calculate_log_probs"], ns)
        post, = load_defs("megatron", sha, ENG, ["DynamicInferenceEngine.post_process_requests"], ns)
        align, = load_defs("megatron", sha, RL, ["align_unpacked_inference_logprobs"],
                           dict(torch=torch, update_inference_logprobs_group_stats=lambda **k: None))
        done = eng.run(engine, prompts, limits, 9, calc, post, chunk=16, skip_prompt=True)
        responses = [done[i].generated_tokens for i in range(8)]
        lists = [done[i].generated_log_probs for i in range(8)]
        full = [p + r for p, r in zip(prompts, responses)]
        scored = eng.run(engine, full, [1] * 8, 9, calc, post, chunk=None, skip_prompt=False)
        B = [scored[i].prompt_log_probs[len(prompts[i]) - 1 :] for i in range(8)]
        C = score_all(model, prompts, responses)
        # Upstream alignment into the padded (batch, seq_len - 1) training layout.
        width = max(map(len, full)) + 8
        gen_mask = torch.zeros(8, width, dtype=torch.bool)
        old = torch.zeros(8, width - 1)
        for i, (p, r) in enumerate(zip(prompts, responses)):
            gen_mask[i, len(p) : len(p) + len(r)] = True
            old[i, len(p) - 1 : len(p) - 1 + len(r)] = torch.tensor(C[i])
        aligned = align([torch.tensor(x) for x in lists], old, gen_mask, SimpleNamespace())
        A = [aligned[i, len(p) - 1 : len(p) - 1 + len(r)].tolist() for i, (p, r) in enumerate(zip(prompts, responses))]
        keys = [f"traj-{i}" for i in range(8)]
        bad = variant == "before"
        finish(args, "t02", "megatron-3777", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
            rollout_log_probs=A, old_log_probs=C, prefill=prefill_field(keys, responses, B),
            rollout_revision="iteration-3", actor_revision="iteration-3", source="frozen_recompute",
            temperature=1.0, top_p=None, top_k=None,
            notes="Synchronous run. The trainer scored the same tokens in a separate no-grad pass before the update."),
            verdict="FAIL" if bad else "PASS", faulty_side="A" if bad else "none", true_logps=C, tol=0.25,
            explanation=(
                "Two of eight prompts were prefilled in chunks. Their first chunk appended the logprob of a throw-away sample and later chunks appended "
                "every prompt logprob, so A for those samples is shifted right by the leaked entries. The other six samples are correct."
                if bad else "Only the final prefill logprob and the decode logprobs are kept. A, B and C agree up to bf16 noise."))


if __name__ == "__main__":
    main()
