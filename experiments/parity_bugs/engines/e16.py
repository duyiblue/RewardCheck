"""vLLM #30059: logprobs=0 treated as "no logprobs" on speculative decoding steps.

Upstream code executed (before f3237f3f, after d2c919dc): RejectionSampler with its
kernels, Sampler, the GPUModelRunner bookkeeping, LogprobsProcessor. Harness: tiny
Qwen3 and greedy self-drafts that stop at an unsure token, so some steps carry no draft
and go through the plain sampler, which did honour logprobs=0.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib as L
import _vllm as V

ID = "e16"
SHAS = {"before": "f3237f3f6b1ce3ea3b1881a059811c2695ffe650", "after": "d2c919dcc20b1ea77a94fa01e813ebbb31f8a66a"}


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=16)
    prompts = L.random_prompts(np.random.default_rng(16), 4, 512)
    keys, lengths = [f"s{i}" for i in range(4)], (20, 26, 15, 18)
    for variant, sha in SHAS.items():
        L.seed_everything(0)
        responses, A, ids = [], [], {}
        with torch.no_grad(), V.upstream(sha) as up:
            for i, (k, p, n) in enumerate(zip(keys, prompts, lengths)):  # one request at a time
                seq = V.Seq(k, p, n)
                lps, got = V.SpecEngine(up, engine, [seq], seed=160 + i, logprobs=0, min_confidence=0.45).run()
                responses.append(seq.out)
                A.append(lps[k])
                ids[k] = got[k]
            loaded = list(up.loaded)
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        wrong = [[k, t] for k, r in zip(keys, responses) for t in range(min(len(r), len(ids[k]))) if ids[k][t] != r[t]]
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            notes="Engine: vLLM, logprobs=0 (sampled token only), prompt_logprobs=0 for the prefill scores.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "lens": [[len(a), len(r)] for a, r in zip(A, responses)]},
        )
        print(variant, "upstream files:", loaded)


if __name__ == "__main__":
    main(L.outdir_from_argv())
