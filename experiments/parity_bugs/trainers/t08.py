"""OpenRLHF 01b8a23d: end-of-turn tokens inside the prompt are masked out of the trainer's forward.

Upstream: the whole Actor class (process_sequences builds the masks, forward scores) and
          log_probs_from_logits at 81309d41b (before) and 01b8a23d7 (after, "fix eos_token for llama3").
Harness:  prompts with chat-style end-of-turn tokens (id == EOS, as Llama 3 and Qwen 2 use), the engine
          (tiny random Qwen2 in bf16), left/right padding as _generate_vllm lays it out, float32 policy.
"""
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union

from _common import *

BEFORE = "81309d41b607c9b3579f713171dcc9e393a57983"
AFTER = "01b8a23d79a8b4e965084cdf7d0c769dc569dc82"
EOS_BIAS = 5.0


def main():
    args = arguments()
    model = tiny_lm(seed=108, eos_bias=EOS_BIAS)
    engine = as_engine(model)
    eos, pad = 2, 0
    a, b, c = (random_prompts(36, 256, seed=81 + k, lo=5, hi=10) for k in range(3))
    # Every third sample is single-turn; the others carry one or two earlier turns.
    prompts = [a[i] if i % 3 == 0 else a[i] + [eos] + b[i] if i % 3 == 1 else a[i] + [eos] + b[i] + [eos] + c[i] for i in range(36)]
    responses, A = generate(engine, prompts, 60, seed=8, eos=eos)
    keep = [i for i, r in enumerate(responses) if r[-1] == eos and len(r) >= 12][:9]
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
        keys = [f"p{i}" for i in range(n)]
        bad = variant == "before"
        multi = sum(eos in p for p in prompts)
        finish(args, "t08", "openrlhf-01b8a23d", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=mask, rollout_log_probs=A, old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="step-2", actor_revision="step-2",
            source="frozen_recompute", temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous run."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=truth, tol=0.25,
            explanation=(
                f"The trainer's attention mask was built as token != EOS and token != pad, so end-of-turn tokens inside {multi} of {n} prompts were invisible to the trainer "
                "(and every later position id shifted). C is wrong for those samples only."
                if bad else "Everything between the first real token and the final EOS is attended to. A, B and C agree up to bf16 noise."))


if __name__ == "__main__":
    main()
