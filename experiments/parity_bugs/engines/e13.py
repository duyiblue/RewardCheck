"""vLLM #30846: "raw" logprobs are modified in place under speculative decoding.

Upstream code executed (before 7b43db21, after 2ac85a45): RejectionSampler with its
kernels, Sampler, the GPUModelRunner bookkeeping, LogprobsProcessor. Harness: tiny
Qwen3, greedy self-drafts, sampling at temperature 0.6. In the default raw_logprobs mode
every returned value should be the unscaled log-softmax.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib as L
import _vllm as V

ID = "e13"
SHAS = {"before": "7b43db210c34023cb1e8bcec1d3c49537556856f", "after": "2ac85a4544cf9488037e61bf9ed7a87d0c3696bb"}


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=13)
    prompts = L.random_prompts(np.random.default_rng(13), 4, 512)
    keys, lengths = [f"s{i}" for i in range(4)], (24, 18, 21, 16)
    for variant, sha in SHAS.items():
        L.seed_everything(0)
        with torch.no_grad(), V.upstream(sha) as up:
            seqs = [V.Seq(k, p, n) for k, p, n in zip(keys, prompts, lengths)]
            eng = V.SpecEngine(up, engine, seqs, seed=13, logprobs=1, temperature=0.6)
            lps, ids = eng.run()
            loaded = list(up.loaded)
        responses, A = [s.out for s in seqs], [lps[k] for k in keys]
        assert all(ids[k] == r for k, r in zip(keys, responses))
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        wrong = [] if variant == "after" else [[k, t] for k in keys for t, d in enumerate(eng.from_draft[k]) if d]
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B, temperature=0.6,
            notes="Engine: vLLM, logprobs=1, logprobs_mode=raw_logprobs. The trainer scores "
                  "unscaled logits (temperature 1).",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C)},
        )
        print(variant, "upstream files:", loaded)


if __name__ == "__main__":
    main(L.outdir_from_argv())
