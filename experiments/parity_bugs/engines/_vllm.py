"""Harness around vLLM's V1 sampling and speculative decoding path (not upstream code).

Upstream, executed unmodified: Sampler, RejectionSampler and its Triton kernels (through
the CPU interpreter in _tl.py), SamplingMetadata, SpecDecodeMetadata, LogprobsTensors /
LogprobsLists, LogprobsProcessor, and the GPUModelRunner methods named in RUNNER.
Provided here: the model, the KV cache, the draft proposer (the model's own greedy
continuation) and the step loop that a scheduler would drive.
"""
from __future__ import annotations

import logging
import types

import _lib as L
import _tl

NS = types.SimpleNamespace

REAL = [
    "vllm.v1.outputs",
    "vllm.logprobs",
    "vllm.v1.engine.logprobs",
    "vllm.v1.sample.metadata",
    "vllm.v1.sample.sampler",
    "vllm.v1.sample.rejection_sampler",
    "vllm.v1.sample.ops.bad_words",
    "vllm.v1.sample.ops.logprobs",
    "vllm.v1.sample.ops.penalties",
    "vllm.v1.sample.ops.topk_topp_sampler",
    "vllm.v1.spec_decode.metadata",
]

RUNNER = [
    "GPUModelRunner._bookkeeping_sync",
    "GPUModelRunner._calc_spec_decode_metadata",
    "GPUModelRunner._get_cumsum_and_arange",
    "GPUModelRunner._to_list",
    "GPUModelRunner._get_prompt_logprobs_dict",
]


def fakes(up_source):
    """`up_source(path)` returns upstream text; two small helpers are lifted from big modules."""
    import torch

    platform = NS(is_cuda=lambda: False, is_cpu=lambda: False, simple_compile_backend="eager")
    helpers = {"torch": torch, "Any": object}
    L.extract(up_source("vllm/model_executor/layers/utils.py"), ["get_token_bin_counts_and_mask", "apply_penalties"], helpers)
    pads = {"torch": torch, "np": __import__("numpy")}
    L.extract(up_source("vllm/utils/torch_utils.py"), ["make_ndarray_with_pad", "make_tensor_with_pad"], pads)
    out = dict(_tl.FAKES)
    out.update({
        "vllm.logger": {"init_logger": logging.getLogger},
        "vllm.platforms": {"current_platform": platform},
        "vllm._aiter_ops": {"rocm_aiter_ops": NS(is_enabled=lambda: False)},
        "vllm.utils.platform_utils": {"is_pin_memory_available": lambda: False},
        "vllm.model_executor.layers.utils": {"apply_penalties": helpers["apply_penalties"]},
        "vllm.utils.torch_utils": {"make_tensor_with_pad": pads["make_tensor_with_pad"]},
    })
    return out


def upstream(sha, extra=()):
    return L.Upstream("vllm", sha, real=[*REAL, *extra], fakes=fakes(lambda p: L.source("vllm", sha, p)), stubs=())


class Seq:
    """One request: tokens plus the engine model's KV cache."""

    def __init__(self, key, prompt, max_tokens):
        self.key, self.prompt, self.max_tokens = key, list(prompt), max_tokens
        self.out, self.computed, self.cache = [], 0, None

    def forward(self, model, feed):
        import torch

        res = model(input_ids=torch.tensor([feed]), past_key_values=self.cache, use_cache=True)
        self.cache = res.past_key_values
        self.computed += len(feed)
        return res.logits[0]

    def rewind(self, n):
        if n != self.computed:
            self.cache.crop(n - self.computed)  # negative: number of tokens to drop
        self.computed = n


class SpecEngine:
    def __init__(self, up, model, seqs, *, num_spec=3, chunk=8, logprobs=0, seed=0, logprobs_mode="raw_logprobs",
                 repetition_penalty=1.0, frequency_penalty=0.0, temperature=1.0, min_confidence=0.0):
        import numpy as np
        import torch

        self.model, self.seqs, self.num_spec, self.chunk = model, seqs, num_spec, chunk
        self.logprobs, self.rep, self.freq = logprobs, repetition_penalty, frequency_penalty
        self.temperature, self.min_confidence = temperature, min_confidence
        self.vocab = model.config.vocab_size
        outputs = up.load("vllm.v1.outputs")
        self.meta_cls = up.load("vllm.v1.sample.metadata").SamplingMetadata
        self.sampler = up.load("vllm.v1.sample.sampler").Sampler(logprobs_mode)
        self.rejection = up.load("vllm.v1.sample.rejection_sampler").RejectionSampler(self.sampler)
        ns = {
            "np": np, "torch": torch, "envs": NS(VLLM_COMPUTE_NANS_IN_LOGITS=False),
            "LogprobsTensors": outputs.LogprobsTensors,
            "SpecDecodeMetadata": up.load("vllm.v1.spec_decode.metadata").SpecDecodeMetadata,
            "RejectionSampler": type(self.rejection),
        }
        up.extract("vllm/v1/worker/gpu_model_runner.py", RUNNER, ns)
        self.runner = type("Runner", (), {n.split(".")[1]: ns[n.split(".")[1]] for n in RUNNER})()
        self.runner.__dict__.update(
            device=torch.device("cpu"), use_async_scheduling=False, rejection_sampler=self.rejection, max_model_len=4096,
            num_prompt_logprobs={}, arange_np=np.arange(4096), sampled_token_ids_pinned_cpu=torch.zeros((64, 1), dtype=torch.int64),
            transfer_event=NS(record=lambda: None, synchronize=lambda: None),
        )
        proc = up.load("vllm.v1.engine.logprobs").LogprobsProcessor
        self.procs = {s.key: proc(None, [], None, 0.0, logprobs, None) for s in seqs}
        self.gens = {i: L.generator(seed * 1000 + i) for i in range(len(seqs))}
        self.from_draft = {s.key: [] for s in seqs}  # token came from a verified draft position

    def propose(self, s):
        """Greedy self-speculation that stops at an unsure token, then rewinds the cache."""
        k = min(self.num_spec, s.max_tokens - len(s.out) - 1)
        base, toks, last = s.computed, [], s.out[-1]
        for _ in range(max(k, 0)):
            probs = s.forward(self.model, [last])[-1].float().softmax(-1)
            if float(probs.max()) < self.min_confidence:
                break
            last = int(probs.argmax())
            toks.append(last)
        s.rewind(base)
        return toks

    def step(self):
        import numpy as np
        import torch

        batch = [s for s in self.seqs if len(s.out) < s.max_tokens]
        feeds, rows, drafts, discard = [], [], [], []
        for i, s in enumerate(batch):
            if s.computed < len(s.prompt):
                feed, draft = s.prompt[s.computed : s.computed + self.chunk], []
            else:
                draft = self.propose(s)
                feed = [s.out[-1], *draft]
            logits = s.forward(self.model, feed)
            if s.computed < len(s.prompt):
                discard.append(i)
            feeds.append(feed)
            drafts.append(draft)
            rows.append(logits[-(len(draft) + 1):])
        n = len(batch)
        gens = {i: self.gens[self.seqs.index(s)] for i, s in enumerate(batch)}
        width = max(len(s.prompt) for s in batch)
        meta = self.meta_cls(
            temperature=torch.full((n,), self.temperature), all_greedy=False, all_random=True, top_p=None, top_k=None, generators=gens,
            max_num_logprobs=self.logprobs, no_penalties=self.rep == 1.0 and self.freq == 0.0,
            prompt_token_ids=torch.tensor([s.prompt + [self.vocab] * (width - len(s.prompt)) for s in batch]),
            frequency_penalties=torch.full((n,), self.freq), presence_penalties=torch.zeros(n),
            repetition_penalties=torch.full((n,), self.rep), output_token_ids=[list(s.out) for s in batch],
            allowed_token_ids_mask=None, bad_words_token_ids={}, logitsprocs=NS(argmax_invariant=[], non_argmax_invariant=[]),
            spec_token_ids=[list(d) for d in drafts],
        )
        run = self.runner
        run.input_ids = NS(gpu=torch.tensor([t for f in feeds for t in f]))
        # requests whose prompt is not finished: index list in older versions, boolean mask in newer ones
        run.discard_request_indices, run.num_discarded_requests = NS(np=np.array(discard, dtype=np.int64)), len(discard)
        run.discard_request_mask = NS(np=np.isin(np.arange(n), discard))
        width = 4096
        run.requests = {s.key: NS(output_token_ids=list(s.out)) for s in batch}
        run.input_batch = NS(
            num_reqs=n, generators={}, req_ids=[s.key for s in batch], req_id_to_index={s.key: i for i, s in enumerate(batch)},
            vocab_size=self.vocab, prev_sampled_token_ids=None, num_prompt_logprobs={},
            num_tokens_no_spec=np.array([len(s.prompt) + len(s.out) for s in batch]),
            num_tokens=np.array([len(s.prompt) + len(s.out) for s in batch]),
            token_ids_cpu=np.zeros((n, width), dtype=np.int64), is_token_ids=np.zeros((n, width), dtype=bool),
        )
        logits = torch.cat(rows)
        spec = None
        if any(drafts):
            spec = run._calc_spec_decode_metadata(np.array([len(d) for d in drafts]), np.cumsum([len(f) for f in feeds]))
            out = self.rejection(spec, None, logits, meta)
        else:
            out = self.sampler(logits=logits, sampling_metadata=meta)
        res = run._bookkeeping_sync(NS(num_scheduled_tokens={s.key: len(f) for s, f in zip(batch, feeds)}), out, logits,
                                    torch.zeros(1), 0, spec)
        lists, tokens = res[1], res[2]
        for i, s in enumerate(batch):
            new = tokens[i]
            if not new:
                continue
            s.out.extend(new)
            self.from_draft[s.key].extend(j < len(drafts[i]) for j in range(len(new)))
            if s.computed != len(s.prompt) + len(s.out) - 1:
                s.rewind(len(s.prompt) + len(s.out) - 1)
            if lists is not None:  # scheduler.update_from_output, then the frontend's processor
                # the scheduler called slice(i, i + 1) until #29542, slice_request afterwards
                part = lists.slice(i, i + 1) if hasattr(lists, "slice") else lists.slice_request(i, len(new))
                self.procs[s.key]._update_sample_logprobs(part)

    def run(self):
        while any(len(s.out) < s.max_tokens for s in self.seqs):
            self.step()
        # vLLM puts the sampled token first in each position's dict
        lps = {s.key: [next(iter(d.values())).logprob for d in self.procs[s.key].logprobs] for s in self.seqs}
        ids = {s.key: [next(iter(d)) for d in self.procs[s.key].logprobs] for s in self.seqs}
        return lps, ids
