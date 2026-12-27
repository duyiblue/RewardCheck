"""NeMo RL #4154: under top-k/top-p, a -inf trainer logprob is stored as 0.0 with the mask left on.

Upstream: LogprobsPostProcessor, apply_temperature_scaling and
          apply_top_k_top_p_filtering_for_local_logits (nemo_rl/models/automodel/train.py),
          mask_out_neg_inf_logprobs (nemo_rl/algorithms/utils.py), logits_sampling_utils.py and
          to_cpu_int_tuple, at 7409c28e0 (before) and bc258c150 (after).
Harness:  tiny random Qwen2; the engine runs it in bf16 and samples with temperature 0.8, top-k 50,
          top-p 0.9 (vLLM order, "processed" logprobs), the trainer runs it in float32. Tokens that
          fall outside the trainer's nucleus do so by numerics alone; none is placed by hand. The sampling
          seed was picked because it contains some (15 of 24 seeds tried did, 1 to 4 tokens in 576).
          Under these settings the engine's prompt logprobs would be raw, so B is absent.
"""
from types import SimpleNamespace
from typing import Any, Optional, Sequence, Union

from _common import *

BEFORE = "7409c28e0071194af12fb8e36ca2dd7a6eb725c0"
AFTER = "bc258c1507cf50c0100fffcaf5357437a16f7138"
TRAIN = "nemo_rl/models/automodel/train.py"
T, K, P = 0.8, 50, 0.9


def main():
    args = arguments()
    model = tiny_lm(seed=106)
    engine = as_engine(model)
    n = 12
    prompts = random_prompts(n, 256, seed=61)
    responses, A = generate(engine, prompts, 48, seed=36, temperature=T, top_k=K, top_p=P, processed=True)
    lens = torch.tensor([len(p) + len(r) for p, r in zip(prompts, responses)])
    width = int(lens.max())
    ids = torch.zeros(n, width, dtype=torch.long)
    token_mask = torch.zeros(n, width)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        ids[i, : lens[i]] = torch.tensor(p + r)
        token_mask[i, len(p) : lens[i]] = 1
    with torch.no_grad():
        att = (torch.arange(width)[None] < lens[:, None]).long()
        base_logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        from torch.distributed.tensor import DTensor

        ns = dict(torch=torch, Any=Any, Optional=Optional, Union=Union, Sequence=Sequence, DTensor=DTensor)
        sampling = dict(__name__="logits_sampling_utils")
        exec(compile(upstream("nemorl", sha, "nemo_rl/algorithms/logits_sampling_utils.py"), "logits_sampling_utils", "exec"), sampling)
        ns.update({k: sampling[k] for k in ("need_top_k_or_top_p_filtering", "apply_top_k_top_p")})
        load_defs("nemorl", sha, "nemo_rl/utils/sequence_lengths.py", ["to_cpu_int_tuple"], ns)
        load_defs("nemorl", sha, "nemo_rl/algorithms/utils.py", ["mask_out_neg_inf_logprobs"], ns)
        scale, _ = load_defs("nemorl", sha, TRAIN, ["apply_temperature_scaling", "apply_top_k_top_p_filtering_for_local_logits"], ns)
        Post, = load_defs("nemorl", sha, TRAIN, ["LogprobsPostProcessor"], ns)
        params = sampling["TrainingSamplingParams"](top_k=K, top_p=P, temperature=T)
        post = Post(cfg={}, enable_seq_packing=False, sampling_params=params)
        data = {"input_lengths": lens, "input_ids": ids, "token_mask": token_mask, "sample_mask": torch.ones(n)}
        result = post(scale(base_logits.clone(), params), data, SimpleNamespace(seq_len=width, input_ids=ids), n, width, cp_sharder=None)
        prev, new_mask = result if isinstance(result, tuple) else (result, None)
        used = token_mask if new_mask is None else new_mask
        C, mask = [], []
        for i, (p, r) in enumerate(zip(prompts, responses)):
            C.append(prev[i, len(p) : lens[i]].tolist())
            mask.append(used[i, len(p) : lens[i]].long().tolist())
        truth = score_all(model, prompts, responses, temperature=T, top_k=K, top_p=P)
        keys = [f"{i:02d}" for i in range(n)]
        outside = [[keys[i], t] for i in range(n) for t, v in enumerate(truth[i]) if v == -math.inf]
        assert outside, "this seed must contain a token outside the trainer's nucleus"
        # The trainer's own value there is -inf. The probability the token was sampled with is the engine's.
        reference = [[a if v == -math.inf else v for a, v in zip(*pair)] for pair in zip(A, truth)]
        bad = variant == "before"
        record = finish(args, "t06", "nemorl-4154", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=mask, rollout_log_probs=A, old_log_probs=C,
            prefill=None, rollout_revision="step-4", actor_revision="step-4", source="frozen_recompute",
            temperature=T, top_p=P, top_k=K,
            notes="Synchronous run. The engine reports processed logprobs (temperature, top-k and top-p applied). The trainer applies the same sampling settings to its logits."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=reference,
            explanation=(
                f"{len(outside)} sampled tokens lie just outside the trainer's top-k/top-p set. Their trainer logprob is -inf, but 0.0 was stored and the token kept mask 1."
                if bad else f"The same {len(outside)} tokens are removed from the mask. A and C agree on every unmasked token."))

        assert record["positions"] == (outside if bad else [])


if __name__ == "__main__":
    main()
