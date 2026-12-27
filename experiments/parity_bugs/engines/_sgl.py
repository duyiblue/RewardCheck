"""Harness around SGLang's 2025 scheduler data path (not upstream code).

Upstream, executed unmodified: Req, ScheduleBatch.prepare_for_extend, LogitsMetadata,
LogitsProcessor.forward, SamplingBatchInfo, SamplingParams, and the output processor
mixin. Provided here: the KV allocator, the prefix cache bookkeeping and the model.
"""
from __future__ import annotations

import types

import _lib as L

REAL = [
    "sglang.srt.managers.schedule_batch",
    "sglang.srt.managers.scheduler_output_processor_mixin",
    "sglang.srt.layers.logits_processor",
    "sglang.srt.model_executor.forward_batch_info",
    "sglang.srt.sampling.sampling_batch_info",
    "sglang.srt.sampling.sampling_params",
    "sglang.srt.sampling.penaltylib",
    "sglang.srt.sampling.penaltylib.orchestrator",
    "sglang.srt.sampling.penaltylib.frequency_penalty",
    "sglang.srt.sampling.penaltylib.presence_penalty",
    "sglang.srt.sampling.penaltylib.min_new_tokens",
]


def configure(schedule_batch, **server_args):
    """Server flags at their (falsy) defaults, except the ones a case sets."""
    d = schedule_batch.global_server_args_dict
    for key in d:
        d[key] = server_args.get(key, None)
    d.update(server_args)


def fakes():
    one = lambda *a, **k: 1
    return {
        "sglang.srt.utils": {
            "support_triton": lambda *a, **k: False,
            "use_intel_amx_backend": lambda *a, **k: False,
            "flatten_nested_list": lambda x: x,
        },
        "sglang.srt.distributed": {"get_tensor_model_parallel_world_size": one},
        "sglang.srt.distributed.parallel_state": {"get_tensor_model_parallel_rank": lambda: 0},
        "sglang.srt.metrics.collector": {"TimeStats": types.SimpleNamespace},
        "sglang.srt.layers.dp_attention": {"get_attention_dp_size": one, "get_attention_tp_size": one},
    }


class Allocator:
    page_size = 1

    def __init__(self):
        self.next = 1

    def alloc(self, n):
        import torch

        out = torch.arange(self.next, self.next + n)
        self.next += n
        return out

    def available_size(self):
        return 1 << 30

    def free(self, *_):
        pass


class ReqPool:
    def __init__(self, n=64, width=2048):
        import torch

        self.req_to_token = torch.zeros((n, width), dtype=torch.int64)
        self.next = 0
        self.device = "cpu"

    def alloc(self, n):
        out = list(range(self.next, self.next + n))
        self.next += n
        return out

    def write(self, indices, values):
        self.req_to_token[indices] = values


class NoCache:
    """Prefix cache that never hits, so every request is prefilled from token 0."""

    disable = True

    def cache_finished_req(self, *a, **k):
        pass

    cache_unfinished_req = cache_finished_req


def lm_head(model):
    return types.SimpleNamespace(weight=model.get_output_embeddings().weight)
