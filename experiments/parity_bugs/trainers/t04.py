"""Megatron-LM #9697: a sampled end token is dropped from the packed batch when pad == eod.

Upstream: prepare_trajectories (megatron/rl/rl_utils.py), SequencePacker, get_actual_sequence_lengths,
          PackingInfo and pack_inference_logprobs (megatron/rl/sequence_packing_utils.py) at
          bd1fa83b3 (before) and bb4b8c5de (after).
Harness:  sampling from a tiny random Qwen2 in bf16, a tokenizer stub whose pad id equals its eod id
          (as the DeepSeek tokenizer in the upstream comment), C as a float32 forward over each packed
          sequence, and unpacking of the packed mask and C back to one row per sample.
          A is the engine's own list. Tokens that are missing from the packed batch get mask 0 and C 0.0.
"""
import copy
import logging
import typing
from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

from _common import *

BEFORE = "bd1fa83b3d70c40875b4f0cc9d0eaf01f67bd023"
AFTER = "bb4b8c5de3e9fdf8a576bfb395d53f702246436f"
EOS_BIAS = 5.0
RL = "megatron/rl/rl_utils.py"
PACK = "megatron/rl/sequence_packing_utils.py"


class TokenRollout(SimpleNamespace):
    pass


def main():
    args = arguments()
    model = tiny_lm(seed=104, eos_bias=EOS_BIAS)
    engine = as_engine(model)
    eod = 2
    prompts = random_prompts(8, 256, seed=41)
    responses, lps = generate(engine, prompts, 40, seed=6, eos=eod)
    ended = [r[-1] == eod for r in responses]
    assert any(ended) and not all(ended)
    B = score_all(engine, prompts, responses)
    true_C = score_all(model, prompts, responses)
    seq_length, bin_size = 64, 128
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        ns = dict(torch=torch, math=math, typing=typing, dataclass=dataclass, field=field, Counter=Counter, copy=copy,
                  List=List, Dict=Dict, Any=Any, Tuple=Tuple, Optional=Optional, logging=logging, __name__="upstream",
                  logger=logging.getLogger("t04"), log_single_rank=lambda *a, **k: None, TokenRollout=TokenRollout)
        sys.modules.setdefault("upstream", SimpleNamespace(__dict__=ns))
        load_defs("megatron", sha, "megatron/core/utils.py", ["round_up_to_nearest_multiple"], ns)
        load_defs("megatron", sha, RL, ["_to_list"], ns)
        prepare, = load_defs("megatron", sha, RL, ["prepare_trajectories"], ns)
        names = ["PackingInfo"] + (["get_actual_sequence_lengths"] if variant == "before" else []) + ["pack_inference_logprobs", "SequencePacker"]
        load_defs("megatron", sha, PACK, names, ns)
        tok = SimpleNamespace(library="stub", pad=eod, eod=eod, bos=None, vocab_size=256, detokenize=lambda ids: "")
        rows = [TokenRollout(trajectory=[p + r], generation_mask=[[False] * len(p) + [True] * len(r)], logprobs=[lp], env_id="env")
                for p, r, lp in zip(prompts, responses, lps)]
        prepared = prepare(rows, tok, seq_length, False)
        trajs, gen_masks, inf = prepared[:3]
        packer = ns["SequencePacker"](bin_size=bin_size, pad_token=eod, max_sequences_per_bin=4)
        extra = {"seq_lengths": prepared[3]} if len(prepared) > 3 else {}
        packed, pos, loss_mask, info = packer.pack_sequences(trajs, gen_masks, **extra)
        packed_A, filled = ns["pack_inference_logprobs"](inf, info, gen_masks, bin_size)
        mask, C = [None] * 8, [None] * 8
        for b, members in enumerate(info.bin_seq_indices):
            for slot, i in enumerate(members):
                start, n = info.seq_starts[b][slot], info.seq_lengths[i]
                ids = packed[b, start : start + n].tolist()
                p, r = len(prompts[i]), len(responses[i])
                assert ids == (prompts[i] + responses[i])[:n]
                c = score(model, ids[:p], ids[p:])
                m = loss_mask[b, start + p : start + n].long().tolist()
                C[i], mask[i] = c + [0.0] * (r - len(c)), m + [0] * (r - len(m))
                got = packed_A[b, start + p - 1 : start + n - 1].tolist()
                assert got == torch.tensor(lps[i][: len(got)]).tolist() and filled[b, start + p - 1 : start + n - 1].all()
        keys = [f"rollout-{i}" for i in range(8)]
        wrong = [[keys[i], t] for i in range(8) for t, m in enumerate(mask[i]) if not m]
        bad = variant == "before"
        assert bool(wrong) == bad
        finish(args, "t04", "megatron-9697", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=mask, rollout_log_probs=lps, old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="iteration-41", actor_revision="iteration-41",
            source="frozen_recompute", temperature=1.0, top_p=None, top_k=None,
            notes="Synchronous run with sequence packing. Single-turn responses: every response token was sampled by the engine."),
            verdict="FAIL" if bad else "PASS", faulty_side="mask" if bad else "none", true_logps=true_C, wrong=wrong,
            explanation=(
                f"{len(wrong)} of 8 responses end in a sampled end-of-text token whose id equals the pad id. The packer measured lengths by looking for the last non-pad token, "
                "so that token was cut off and never trained on. A, B and C agree on every token with mask 1; only the mask (and the missing C) is wrong, so a check "
                "limited to unmasked tokens cannot see it."
                if bad else "Lengths are taken before padding, so the sampled end token stays in the batch. A, B and C agree."))


if __name__ == "__main__":
    main()
