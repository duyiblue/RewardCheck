"""OpenRLHF #857: the trainer scores tokens at temperature 1 although they were sampled at T.

Upstream: the whole Actor class (openrlhf/models/actor.py) and log_probs_from_logits
          (openrlhf/models/utils.py) at f8440ba5f (before) and 45898fd76 (after). The after variant
          passes temperature= to the constructor, as the fixed ppo_actor.py does.
Harness:  the engine (tiny random Qwen2 in bf16, logprobs of the distribution it sampled from), batching,
          and the policy model handed to Actor (same weights, float32).
"""
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union

from _common import *

BEFORE = "f8440ba5f5da61b752f8c576f0acec8fa9cf8b05"
AFTER = "45898fd76f7e757da60a1dd65a23a4697b3f6b33"
EOS_BIAS = 4.0
T = 0.7


def main():
    args = arguments()
    model = tiny_lm(seed=107, eos_bias=EOS_BIAS)
    engine = as_engine(model)
    eos, pad = 2, 0
    prompts = random_prompts(40, 256, seed=71)
    responses, A = generate(engine, prompts, 60, seed=5, temperature=T, eos=eos, processed=True)
    keep = [i for i, r in enumerate(responses) if r[-1] == eos and len(r) >= 12][:8]
    prompts, responses, A = ([x[i] for i in keep] for x in (prompts, responses, A))
    n = len(keep)
    lefts, width = left_pad(prompts, pad)
    rights, num_actions = right_pad(responses, pad)
    truth = score_all(model, prompts, responses, temperature=T)
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        ns = dict(torch=torch, nn=nn, F=F, dist=dist, Optional=Optional, Tuple=Tuple, Union=Union)
        load_defs("openrlhf", sha, "openrlhf/models/utils.py", ["log_probs_from_logits"], ns)
        Actor, = load_defs("openrlhf", sha, "openrlhf/models/actor.py", ["Actor"], ns)
        actor = Actor(copy.deepcopy(model), **({"temperature": T} if variant == "after" else {}))
        actor.packing_samples = False
        seqs = torch.tensor([a + b for a, b in zip(lefts, rights)])
        seqs, att, action_mask = actor.process_sequences(seqs, width, eos, pad)
        with torch.no_grad():
            logps = actor(seqs, num_actions, att)
        C = [logps[i, : len(r)].tolist() for i, r in enumerate(responses)]
        mask = [action_mask[i, : len(r)].long().tolist() for i, r in enumerate(responses)]
        keys = [f"q{i}" for i in range(n)]
        bad = variant == "before"
        finish(args, "t07", "openrlhf-857", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=mask, rollout_log_probs=A, old_log_probs=C,
            prefill=None, rollout_revision="step-9", actor_revision="step-9", source="frozen_recompute",
            temperature=T, top_p=1.0, top_k=None,
            notes="Synchronous run. The engine reports logprobs of the distribution it sampled from."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=truth, tol=0.25,
            explanation=(
                "The trainer divides nothing by the temperature: C is log_softmax(logits) while tokens were drawn, and A was reported, at temperature 0.7."
                if bad else "Actor divides logits by the sampling temperature. A and C agree up to bf16 noise."))


if __name__ == "__main__":
    main()
