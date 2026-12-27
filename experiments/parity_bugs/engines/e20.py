"""vLLM #59335: prefix-cache blocks of a LoRA adapter survive re-pointing its name.

Upstream code executed (before d7c55116, after c055c1e0): block hashing with its extra
keys, KVCacheManager, Scheduler, Request, SamplingParams and the rest listed in
_sched.py. Harness: the model runner with per-block KV, and an adapter made of a random
low rank delta merged into the tiny Qwen3. The adapter keeps its name and moves from
/ckpt/step-1 to /ckpt/step-2 between two rollout rounds over partly the same prompts.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copy

import _lib as L
import _sched

ID = "e20"
SHAS = {"before": "d7c55116acabbecc6c588eec2467005d5fe6eb30", "after": "c055c1e075ed461cff922aa710d387281f651940"}


def with_adapter(base, seed, rank=4, scale=0.06):
    """base + B @ A on the attention and MLP projections, like a merged LoRA adapter."""
    import torch

    model, gen = copy.deepcopy(base).float(), L.generator(seed)
    for name, p in model.named_parameters():
        if name.endswith("_proj.weight"):
            a, b = torch.randn(rank, p.shape[1], generator=gen), torch.randn(p.shape[0], rank, generator=gen)
            p.add_(b @ a, alpha=scale / rank)
    return model.to(torch.bfloat16)


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    base = L.tiny_model("qwen3", seed=20, dtype=torch.bfloat16)
    with torch.no_grad():
        # step 2 is step 1 plus a smaller change, as after one more round of training
        step1 = with_adapter(base, 201)
        adapters = {"/ckpt/step-1": step1, "/ckpt/step-2": with_adapter(step1, 202, scale=0.01)}
    trainer = copy.deepcopy(adapters["/ckpt/step-2"]).float()
    engine = {k: copy.deepcopy(m) for k, m in adapters.items()}
    for m in engine.values():
        m.set_attn_implementation("eager")
    rng = np.random.default_rng(20)
    prompts = L.random_prompts(rng, 4, 512, lo=36, hi=60)
    keys, lengths = [f"s{i}" for i in range(4)], (18, 14, 20, 16)
    for variant, sha in SHAS.items():
        L.seed_everything(0)
        with torch.no_grad(), _sched.upstream(sha) as up:
            lora_cls = up.load("vllm.lora.request").LoRARequest
            old = lora_cls(lora_name="policy", lora_int_id=1, lora_path="/ckpt/step-1")
            new = lora_cls(lora_name="policy", lora_int_id=1, lora_path="/ckpt/step-2")
            eng = _sched.Engine(up, lambda lora: engine[lora.lora_path], block_size=16, prefix_caching=True, seed=20)
            for i in (0, 1, 3):  # round 1, adapter from step 1
                eng.add(f"r1-{i}", prompts[i], 6, old)
            eng.run()
            for k, p, n in zip(keys, prompts, lengths):  # round 2, same name, adapter from step 2
                eng.add(k, p, n, new)
            eng.run()
            responses, A = map(list, zip(*(eng.result(k) for k in keys)))
            hits = {k: eng.cached[k] for k in keys}
            B = {}
            for k, p, r in zip(keys, prompts, responses):  # rescoring requests on the same engine
                eng.add(f"b-{k}", p + r, 1, new, prompt_logprobs=0)
            eng.run()
            for k, p, r in zip(keys, prompts, responses):
                rows = eng.prompt_rows[f"b-{k}"]
                B[k] = [(float(rows.logprobs[len(p) - 1 + t, 0]), int(rows.logprob_token_ids[len(p) - 1 + t, 0])) for t in range(len(r))]
            loaded, b_hits = list(up.loaded), {k: eng.cached[f"b-{k}"] for k in keys}
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
        wrong = [] if variant == "after" else [[k, t] for k, r in zip(keys, responses) if hits[k] for t in range(len(r))]
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            rollout_revision="step-2", actor_revision="step-2",
            notes="Engine: vLLM with a LoRA adapter, logprobs=1. B from prompt_logprobs=0 requests to the same engine and adapter.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "cached_tokens": hits, "cached_tokens_in_rescoring": b_hits,
                   "over_0.1": sum(abs(a - c) > 0.1 for x, y in zip(A, C) for a, c in zip(x, y))},
        )
        print(variant, "upstream files:", loaded)


if __name__ == "__main__":
    main(L.outdir_from_argv())
