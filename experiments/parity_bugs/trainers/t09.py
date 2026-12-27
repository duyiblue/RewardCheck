"""OpenRLHF #218: no position_ids under left padding.

Upstream: the whole Actor class and log_probs_from_logits at ecfb6e870 (before) and 1e69ccd3e (after).
Harness:  the engine (tiny random GPT-2 in bf16, unpadded prompts), left/right padding, float32 policy.
          The model must have absolute positions: a uniform shift of rotary positions cancels out.
"""
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union

from _common import *

BEFORE = "ecfb6e8704a4e7d0c82f1f1134a96aa3b2b62d2d"
AFTER = "1e69ccd3e2f6cc52541c40d25114fec12366c5ca"
EOS_BIAS = 5.0


def main():
    args = arguments()
    model = tiny_lm(seed=109, kind="gpt2", eos_bias=EOS_BIAS)
    with torch.no_grad():
        model.transformer.wpe.weight.mul_(6.0)  # give positions a realistic share of the input
    engine = as_engine(model)
    eos, pad = 2, 0
    prompts = random_prompts(14, 256, seed=91, lo=4, hi=16)
    responses, A = generate(engine, prompts, 60, seed=4, eos=eos)
    keep = [i for i, r in enumerate(responses) if r[-1] == eos and len(r) >= 6][:8]
    prompts, responses, A = ([x[i] for i in keep] for x in (prompts, responses, A))
    n = len(keep)
    B = score_all(engine, prompts, responses)
    truth = score_all(model, prompts, responses)
    lefts, width = left_pad(prompts, pad)
    rights, num_actions = right_pad(responses, pad)
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        ns = dict(torch=torch, nn=nn, F=F, Optional=Optional, Tuple=Tuple, Union=Union)
        load_defs("openrlhf", sha, "openrlhf/models/utils.py", ["log_probs_from_logits"], ns)
        Actor, = load_defs("openrlhf", sha, "openrlhf/models/actor.py", ["Actor"], ns)
        actor = Actor(copy.deepcopy(model))
        seqs = torch.tensor([x + y for x, y in zip(lefts, rights)])
        seqs, att, action_mask = actor.process_sequences(seqs, width, eos, pad)
        with torch.no_grad():
            logps = actor(seqs, num_actions, att)
        C = [logps[i, : len(r)].tolist() for i, r in enumerate(responses)]
        mask = [action_mask[i, : len(r)].long().tolist() for i, r in enumerate(responses)]
        keys = [f"row{i}" for i in range(n)]
        bad = variant == "before"
        unpadded = sum(len(p) == width for p in prompts)
        finish(args, "t09", "openrlhf-218", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=mask, rollout_log_probs=A, old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="step-0", actor_revision="step-0",
            source="frozen_recompute", temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous run."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=truth, tol=0.25,
            explanation=(
                f"The trainer passed no position_ids, so left-padded rows were scored at positions shifted by their padding. Rows without padding ({unpadded} here) are correct."
                if bad else "Position ids follow the attention mask. A, B and C agree up to bf16 noise."))


if __name__ == "__main__":
    main()
