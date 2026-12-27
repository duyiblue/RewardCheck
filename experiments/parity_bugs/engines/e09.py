"""SGLang #33423: deterministic sampling can return a token that the engine masked.

Upstream code executed (before fc40684b, after 3fe65e06): Sampler.forward,
sampling_from_probs_torch, multinomial_with_seed, the murmur_hash32 kernel (through the
interpreter in _tl.py), DisallowedTokensLogitsProcessor, apply_custom_logit_processor and
OutputLogprobProcessor. Harness: tiny Qwen3 whose last 12 token ids are unused (LM head
bias -16) and disallowed, decoded one token at a time. Two requests carry a sampling_seed
that was solved for the rare hash value, as upstream's regression test does; with random
seeds the event has a chance of 12 / 2**32 per token here.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["TORCHDYNAMO_DISABLE"] = "1"  # torch.compile only wraps multinomial_with_seed
import types

import _lib as L

ID = "e09"
SHAS = {"before": "fc40684b3286255260e0f739cbcdceaff34cb741", "after": "3fe65e065475ebaffdaa2492ff20f9116309d5f2"}
NS = types.SimpleNamespace
VOCAB, UNUSED = 512, 12
HITS = {1: (6, 503), 3: (10, 508)}  # request -> (response index, unused token id whose hash is 2**32 - 1)
REAL = ["sglang.srt.layers.sampler", "sglang.srt.layers.logprob_processor", "sglang.srt.sampling.custom_logit_processor",
        "sglang.srt.sampling.sampling_batch_info", "sglang.srt.sampling.sampling_params", "sglang.kernels.ops.sampling.murmur_hash",
        "sglang.srt.utils.async_probe", "sglang.srt.environ"]

M = 0xFFFFFFFF
C1, C2, N = 0xCC9E2D51, 0x1B873593, 0xE6546B64


def solve_seed(position, column, low):
    """The 64-bit seed with low word `low` for which murmur3(seed, position, column) == 2**32 - 1.

    Every step of murmur3 can be undone, so exactly one high word works.
    """
    rot = lambda x, r: ((x << r) | (x >> (32 - r))) & M
    inv = lambda a: pow(a, -1, 1 << 32)
    key = lambda k: rot(k * C1 & M, 15) * C2 & M
    mix = lambda h, k: (rot(h ^ key(k), 13) * 5 + N) & M
    unmix = lambda h, k: rot((h - N) * inv(5) & M, 19) ^ key(k)

    def unshift(x, r):
        out = x
        for _ in range(32 // r + 1):
            out = x ^ (out >> r)
        return out

    h = unshift(unshift(unshift(M, 16) * inv(0xC2B2AE35) & M, 13) * inv(0x85EBCA6B) & M, 16) ^ 16
    h = unmix(unmix(h, column), position)  # state after both seed words
    k = rot((h - N) * inv(5) & M, 19) ^ mix(0, low)
    return (rot(k * inv(C2) & M, 17) * inv(C1) & M) << 32 | low


def generate(up, model, prompts, lengths, seeds):
    import torch

    sampler_mod = up.load("sglang.srt.layers.sampler")
    sbi = up.load("sglang.srt.sampling.sampling_batch_info")
    disallow = up.load("sglang.srt.sampling.custom_logit_processor").DisallowedTokensLogitsProcessor()
    top_k_all = up.load("sglang.srt.sampling.sampling_params").TOP_K_ALL
    sampler, n = sampler_mod.Sampler(), len(prompts)
    decs = [L.Decoder(model, p) for p in prompts]
    toks, lps = [[] for _ in prompts], [[] for _ in prompts]
    for step in range(max(lengths)):
        out = NS(next_token_logits=torch.stack([d.logits for d in decs]).clone(), next_token_logprobs=None)
        info = sbi.SamplingBatchInfo(
            temperatures=torch.ones(n, 1), top_ps=torch.ones(n), top_ks=torch.full((n,), top_k_all, dtype=torch.int32), min_ps=torch.zeros(n),
            is_all_greedy=False, is_any_greedy=False, need_top_p_sampling=False, need_top_k_sampling=False, need_min_p_sampling=False,
            vocab_size=VOCAB, device="cpu", sampling_seed=torch.tensor(seeds), has_custom_logit_processor=True,
            custom_logit_processor={0: (disallow, torch.ones(n, dtype=torch.bool))},
            custom_params=[{"token_ids": list(range(VOCAB - UNUSED, VOCAB))}] * n,
        )
        positions = torch.tensor([len(p) - 1 + step for p in prompts])
        ids = sampler(out, info, True, [0] * n, [None] * n, positions)
        for i, d in enumerate(decs):
            if step < lengths[i]:
                toks[i].append(int(ids[i]))
                lps[i].append(float(out.next_token_logprobs[i]))
            d.step(int(ids[i]))
    return toks, lps


def main(outdir):
    import _tl
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=9, vocab=VOCAB)
    for model in (engine, trainer):
        head = model.get_output_embeddings()
        head.bias = torch.nn.Parameter(torch.zeros(VOCAB, dtype=head.weight.dtype), requires_grad=False)
        head.bias[VOCAB - UNUSED :] = -16.0
    rng = np.random.default_rng(9)
    prompts, lengths = L.random_prompts(rng, 5, VOCAB - UNUSED), (14, 19, 11, 23, 16)
    keys = [f"s{i}" for i in range(5)]
    seeds = [int(x) for x in rng.integers(0, 1 << 63, size=5)]
    for i, (t, column) in HITS.items():
        low = seeds[i] & M
        while solve_seed(len(prompts[i]) - 1 + t, column, low) >> 63:  # keep it a signed 64-bit integer
            low += 1
        seeds[i] = solve_seed(len(prompts[i]) - 1 + t, column, low)
    no = lambda *a, **k: False
    config = NS(deterministic=NS(rl_on_policy_target=None, enable_deterministic_inference=True), kernel=NS(sampling_backend="pytorch"))
    fakes = {
        **_tl.FAKES,
        "sglang.srt.distributed": {"get_tp_group": lambda: NS(device_group=None)},
        "sglang.srt.layers.dp_attention": {"is_dp_attention_enabled": no},
        "sglang.srt.runtime_context": {"get_exec": lambda: config},
        "sglang.srt.utils.common": {"get_bool_env_var": no, "is_cuda": no, "is_hip": no, "is_musa": no, "is_npu": no},
    }
    for variant, sha in SHAS.items():
        with torch.no_grad(), L.Upstream("sglang", sha, real=REAL, fakes=fakes, stubs=("triton", "dill")) as up:
            responses, A = generate(up, engine, prompts, lengths, seeds)
            print(variant, "upstream files:", up.loaded)
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        wrong = [[k, t] for k, r in zip(keys, responses) for t, tok in enumerate(r) if tok >= VOCAB - UNUSED]
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            notes="Engine: SGLang, --enable-deterministic-inference, one sampling_seed per request. The vocabulary ends with "
                  "12 unused token ids, which a logits processor in the engine disallows.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "recorded": [[A[keys.index(k)][t], C[keys.index(k)][t]] for k, t in wrong],
                   "rest": max(abs(a - c) for k, x, y in zip(keys, A, C) for t, (a, c) in enumerate(zip(x, y)) if [k, t] not in wrong)},
        )


if __name__ == "__main__":
    main(L.outdir_from_argv())
