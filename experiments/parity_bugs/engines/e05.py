"""SGLang #8375: output logprobs exist only after temperature scaling.

Upstream code executed (before f1e9bbaf, after 839c93bd): Sampler.forward and its helper
functions with the pytorch sampling backend, on SamplingBatchInfo. Harness: tiny Qwen3,
decoded one token at a time; the environment variable RETURN_ORIGINAL_LOGPROB=1, which
the fix introduces and the older version ignores.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import types

import _lib as L
import _sgl

ID = "e05"
SHAS = {"before": "f1e9bbaff504975378e39a37c80158c7e8f2610f", "after": "839c93bd2d141f0064ded6d828eb7a479629edc9"}
NS = types.SimpleNamespace
T, TOP_P, TOP_K = 0.7, 1.0, -1


def generate(up, model, prompts, lengths, seed):
    import torch

    smp = up.load("sglang.srt.layers.sampler")
    sbi = up.load("sglang.srt.sampling.sampling_batch_info")
    lp = up.load("sglang.srt.layers.logits_processor")
    _sgl.configure(up.load("sglang.srt.managers.schedule_batch"), sampling_backend="pytorch", enable_nan_detection=False)
    sampler = smp.Sampler()
    torch.manual_seed(seed)  # the pytorch backend samples from the global generator
    n = len(prompts)
    decs = [L.Decoder(model, p) for p in prompts]
    toks, lps = [[] for _ in prompts], [[] for _ in prompts]
    for step in range(max(lengths)):
        out = lp.LogitsProcessorOutput(next_token_logits=torch.stack([d.logits for d in decs]).clone())
        info = sbi.SamplingBatchInfo(
            temperatures=torch.full((n, 1), T), top_ps=torch.full((n,), TOP_P), top_ks=torch.full((n,), 1 << 30, dtype=torch.int32),
            min_ps=torch.zeros(n), is_all_greedy=False, need_top_p_sampling=False, need_top_k_sampling=False,
            need_min_p_sampling=False, vocab_size=model.config.vocab_size, device="cpu",
        )
        ids = sampler(out, info, True, [0] * n, [None] * n)
        for i, d in enumerate(decs):
            if step < lengths[i]:
                toks[i].append(int(ids[i]))
                lps[i].append(float(out.next_token_logprobs[i]))
            d.step(int(ids[i]))
    return toks, lps


def main(outdir):
    import numpy as np
    import torch

    os.environ["RETURN_ORIGINAL_LOGPROB"] = "1"
    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=5)
    prompts, lengths = L.random_prompts(np.random.default_rng(5), 4, 512), (22, 17, 25, 12)
    keys = [f"s{i}" for i in range(4)]
    fakes = _sgl.fakes()
    fakes["sglang.srt.utils"].update(
        get_bool_env_var=lambda name, default="false": os.getenv(name, default).lower() in ("true", "1"),
        is_cuda=lambda: False, crash_on_warnings=lambda: False,
    )
    fakes["sglang.srt.distributed"].update(get_tp_group=lambda: NS(device_group=None))
    fakes["sglang.srt.layers.dp_attention"].update(is_dp_attention_enabled=lambda: False)
    for variant, sha in SHAS.items():
        with torch.no_grad(), L.Upstream("sglang", sha, real=[*_sgl.REAL, "sglang.srt.layers.sampler"], fakes=fakes) as up:
            responses, A = generate(up, engine, prompts, lengths, seed=5)
            loaded = list(up.loaded)
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            scaled = [L.reference_logprobs(trainer, p, r, T) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        wrong = [] if variant == "after" else [[k, t] for k, r in zip(keys, responses) for t in range(len(r))]
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B, temperature=T,
            notes="Engine: SGLang, return_logprob=true, RETURN_ORIGINAL_LOGPROB=1. The trainer scores unscaled logits (temperature 1).",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "gap_to_logprobs_at_T": L.max_gap(A, scaled),
                   "over_0.1": sum(abs(a - c) > 0.1 for x, y in zip(A, C) for a, c in zip(x, y)), "tokens": sum(lengths)},
        )
        print(variant, "upstream files:", loaded)


if __name__ == "__main__":
    main(L.outdir_from_argv())
