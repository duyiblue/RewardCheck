"""OpenRLHF #634: the trainer takes log_softmax of bf16 logits, so C is rounded to bf16.

Upstream: the whole Actor class and log_probs_from_logits at bf1a1e9b (before) and dfd840cb (after).
Harness:  the engine (tiny random Qwen2 in bf16), padding, and the policy handed to Actor: the same weights in
          bf16, the Actor's default precision.
"""
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union

from _common import *

BEFORE = "bf1a1e9b941e7f1528564c9ef8515347ae965742"
AFTER = "dfd840cb852aa068549f73b89be83af80ce1f1ff"


def main():
    args = arguments()
    model = tiny_lm(seed=121, eos_bias=4.0)
    with torch.no_grad():
        model.get_output_embeddings().bias[0] = -40.0  # never sample the pad token
    engine = as_engine(model)
    eos, pad = 2, 0
    prompts = random_prompts(24, 256, seed=122)
    responses, A = generate(engine, prompts, 60, seed=21, eos=eos)
    keep = [i for i, r in enumerate(responses) if r[-1] == eos and len(r) >= 10][:10]
    prompts, responses, A = ([x[i] for i in keep] for x in (prompts, responses, A))
    B, truth = score_all(engine, prompts, responses), score_all(model, prompts, responses)
    lefts, width = left_pad(prompts, pad)
    rights, num_actions = right_pad(responses, pad)
    scored = {}
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        ns = dict(torch=torch, nn=nn, F=F, dist=dist, Optional=Optional, Tuple=Tuple, Union=Union)
        load_defs("openrlhf", sha, "openrlhf/models/utils.py", ["log_probs_from_logits"], ns)
        Actor, = load_defs("openrlhf", sha, "openrlhf/models/actor.py", ["Actor"], ns)
        actor = Actor(as_engine(model))
        actor.packing_samples = False
        seqs, att, action_mask = actor.process_sequences(torch.tensor([a + b for a, b in zip(lefts, rights)]), width, eos, pad)
        with torch.no_grad():
            logps = actor(seqs, num_actions, att)
        scored[variant] = ([logps[i, : len(r)].float().tolist() for i, r in enumerate(responses)],
                           [action_mask[i, : len(r)].long().tolist() for i, r in enumerate(responses)])
    # Same bf16 forward in both variants, so the difference between them is the rounding alone.
    rounding = [abs(x - y) for p, q in zip(scored["before"][0], scored["after"][0]) for x, y in zip(p, q)]
    same = sum(a == c for p, q in zip(A, scored["after"][0]) for a, c in zip(p, q))
    keys = [f"e{i}" for i in range(len(prompts))]
    for variant, (C, mask) in scored.items():
        finish(args, "t21", "openrlhf-634", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=mask, rollout_log_probs=A, old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="step-5", actor_revision="step-5", source="frozen_recompute",
            temperature=1.0, top_p=1.0, top_k=None, notes="Synchronous run. Engine and trainer both run in bf16."),
            verdict="PASS", faulty_side="none", true_logps=truth,
            explanation=(
                f"Upstream fixed this as a bug: log_softmax ran on bf16 logits, which rounds C to 8 significant bits. Here that moves C by at most {max(rounding):.3f} (mean {sum(rounding) / len(rounding):.4f}), "
                "less than ordinary bf16 engine noise, so the arrays hold no disagreement that can be told from noise."
                if variant == "before" else
                f"log_softmax runs in float32. C equals A exactly on {same} of {len(rounding)} tokens. It is still a separate forward pass, not a copy: both sides ran the same bf16 kernels on the same weights."))


if __name__ == "__main__":
    main()
