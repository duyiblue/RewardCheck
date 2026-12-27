"""vLLM #29216: logprob rows misaligned with speculative decoding + chunked prefill.

Upstream code executed (before 066209a0, after d44a63c6): RejectionSampler with its
kernels, Sampler, GPUModelRunner._calc_spec_decode_metadata and ._bookkeeping_sync,
LogprobsLists.slice, LogprobsProcessor. Harness: tiny Qwen3, greedy self-drafts, and a
long prompt (key s1) that is prefilled in chunks while the other requests decode.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib as L
import _vllm as V

ID = "e12"
SHAS = {"before": "066209a045216c87bd582be97830eae728a29369", "after": "d44a63c6d6e1a545aff270b3b85cf231ef779dab"}


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=12)
    rng = np.random.default_rng(12)
    prompts = L.random_prompts(rng, 4, 512)
    prompts[1] = [int(x) for x in rng.integers(8, 512, size=61)]
    keys, lengths = [f"s{i}" for i in range(4)], (22, 12, 20, 24)
    for variant, sha in SHAS.items():
        L.seed_everything(0)
        with torch.no_grad(), V.upstream(sha) as up:
            seqs = [V.Seq(k, p, n) for k, p, n in zip(keys, prompts, lengths)]
            lps, ids = V.SpecEngine(up, engine, seqs, seed=12, logprobs=1).run()
            loaded = list(up.loaded)
        responses, A = [s.out for s in seqs], [lps[k] for k in keys]
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        # a row is misplaced when the token it was computed for is not the token at that position
        wrong = [[k, t] for k, r in zip(keys, responses) for t in range(min(len(r), len(ids[k]))) if ids[k][t] != r[t]]
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            notes="Engine: vLLM, logprobs=1, prompt_logprobs=0 for the prefill scores.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "lens": [[len(a), len(r)] for a, r in zip(A, responses)]},
        )
        print(variant, "upstream files:", loaded)


if __name__ == "__main__":
    main(L.outdir_from_argv())
