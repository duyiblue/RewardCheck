"""vLLM #37144: Model Runner V2 returns raw logprobs although processed ones were asked for.

Upstream code executed (before 2754231b, after 96efb914): everything under
vllm/v1/worker/gpu/sample/ that one sampling step uses (Sampler, SamplingStates,
LogitBiasState, PenaltiesState, BadWordsState and the temperature, Gumbel and
top-k-logprob kernels through the CPU interpreter in _tl.py), SamplingParams,
LogprobsTensors / LogprobsLists and the frontend's LogprobsProcessor. Harness: tiny Qwen3,
the loop that feeds logits to the sampler, and an ordinary CPU tensor in place of the
pinned host buffer that the GPU reads directly. The server runs with
logprobs_mode=processed_logprobs at temperature 0.7.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib as L
import _tl

ID = "e11"
SHAS = {"before": "2754231ba3a72f41e62922d1552c33e8f3f6a9d1", "after": "96efb91480cd973dbcffab25ccb4b3a119b9929e"}
SAMPLE = "vllm.v1.worker.gpu.sample."
REAL = [SAMPLE + m for m in ("sampler", "states", "min_p", "logit_bias", "penalties", "bad_words", "logprob", "gumbel", "output")] + [
    "vllm.v1.worker.gpu.buffer_utils", "vllm.v1.outputs", "vllm.v1.engine.logprobs", "vllm.v1.sample.ops.topk_topp_sampler",
    "vllm.logprobs", "vllm.sampling_params", "vllm.utils.math_utils",
]
T = 0.7


class HostBuffer:
    """UvaBuffer without pinning: host memory that the "device" sees as the same tensor."""

    def __init__(self, size, dtype):
        import torch

        self.cpu = torch.zeros(size, dtype=dtype)
        self.np, self.uva = self.cpu.numpy(), self.cpu


def generate(up, engine, prompts, lengths, seed):
    import types

    import numpy as np
    import torch

    NS = types.SimpleNamespace
    up.load("vllm.v1.worker.gpu.buffer_utils").UvaBuffer = HostBuffer
    params = up.load("vllm.sampling_params").SamplingParams
    frontend = up.load("vllm.v1.engine.logprobs").LogprobsProcessor
    cpu, n, vocab = torch.device("cpu"), len(prompts), engine.config.vocab_size
    req_states = NS(max_num_reqs=n, vocab_size=vocab, device=cpu)
    sampler = up.load(SAMPLE + "sampler").Sampler(n, vocab, cpu, req_states, logprobs_mode="processed_logprobs")
    for i, p in enumerate(prompts):
        sampler.add_request(i, len(p), params(temperature=T, max_tokens=lengths[i], logprobs=1, ignore_eos=True, seed=seed + i))
    sampler.apply_staged_writes()
    seqs = [L.Decoder(engine, p) for p in prompts]
    procs = [frontend(None, [], None, 0.0, 1, None) for _ in prompts]
    out = [[] for _ in prompts]
    while live := [i for i in range(n) if len(out[i]) < lengths[i]]:
        logits = torch.stack([seqs[i].logits for i in live]).to(torch.bfloat16)
        ids, m = np.array(live), len(live)
        batch = NS(
            num_reqs=m, idx_mapping_np=ids, expanded_idx_mapping=torch.tensor(live), cu_num_logits_np=np.arange(m + 1),
            expanded_local_pos=torch.zeros(m, dtype=torch.int32), logits_indices=torch.arange(m),
            positions=torch.tensor([len(prompts[i]) + len(out[i]) - 1 for i in live]),
            input_ids=torch.tensor([(prompts[i] + out[i])[-1] for i in live]), seq_lens=torch.ones(m, dtype=torch.int32),
        )
        res = sampler(logits, batch)
        rows, tokens = res.logprobs_tensors.tolists(), res.sampled_token_ids.tolist()
        for j, i in enumerate(live):
            out[i].extend(tokens[j])
            procs[i]._update_sample_logprobs(rows.slice_request(j, 1))
            if len(out[i]) < lengths[i]:
                seqs[i].step(tokens[j])
    # vLLM puts the sampled token first in each position's dict
    first = [[next(iter(d.items())) for d in p.logprobs] for p in procs]
    assert all([t for t, _ in row] == toks for row, toks in zip(first, out))
    return out, [[lp.logprob for _, lp in row] for row in first]


def main(outdir):
    import logging

    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=11)
    keys, lengths = [f"s{i}" for i in range(4)], (19, 23, 16, 21)
    prompts = L.random_prompts(np.random.default_rng(11), 4, 512)
    fakes = {
        **_tl.FAKES,
        "vllm.logger": {"init_logger": logging.getLogger},
        "vllm.envs": {"VLLM_COMPUTE_NANS_IN_LOGITS": False, "VLLM_MAX_N_SEQUENCES": 16384},
        "vllm.v1.serial_utils": {"PydanticMsgspecMixin": type("PydanticMsgspecMixin", (), {})},
        "vllm.utils.torch_utils": {
            "async_tensor_h2d": lambda data, dtype, device, pin_memory: torch.tensor(data, dtype=dtype)},
    }
    seen = {}
    for variant, sha in SHAS.items():
        L.seed_everything(0)
        with torch.no_grad(), L.Upstream("vllm", sha, real=REAL, fakes=fakes) as up:
            responses, A = generate(up, engine, prompts, lengths, seed=1100)
            files = sorted(up.loaded)
        seen[variant] = responses
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r, temperature=T) for p, r in zip(prompts, responses)]
            raw = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
        wrong = [] if variant == "after" else [[k, t] for k, r in zip(keys, responses) for t in range(len(r))]
        big = sum(abs(a - c) > 0.1 for x, y in zip(A, C) for a, c in zip(x, y))
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=None, temperature=T,
            notes="Engine: vLLM, logprobs=1, logprobs_mode=processed_logprobs. The trainer divides its logits by the "
                  "sampling temperature before the log-softmax. No prefill rescoring was requested.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "over_0.1": big, "tokens": sum(lengths),
                   "max_vs_raw": L.max_gap(A, raw)},
        )
        print(variant, "upstream files:", ", ".join(files))
    assert seen["before"] == seen["after"]  # the fix changes what is reported, not what is sampled


if __name__ == "__main__":
    main(L.outdir_from_argv())
