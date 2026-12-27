"""SGLang #48666: both halves of a split batch store their expert ids in the same rows.

Upstream code executed (before e25fae7c, after 59daec81): RoutedExpertsCapturer and
BaseTopkCapturer, the two-batch-overlap executor (batch_overlap/operations.py) with its
per-half ForwardContext, the rules that split a batch in two (two_batch_overlap.py) and
SchedulerBatchResultProcessor._maybe_collect_routed_experts. Harness: tiny Qwen3-MoE
layers run as "operations" of that executor, KV slots, a batch loop, a tensor-parallel
group of one (its all-gather is a copy) and a trainer that replays the returned ids.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import contextlib
import logging
import types

import _lib as L
import _moe

ID = "e10"
SHAS = {"before": "e25fae7cf279d18a8186f779390a6296207a71dd", "after": "59daec8136af36e2cfb9916eeb22e64708794b95"}
NS = types.SimpleNamespace
SRT = "python/sglang/srt/"
REAL = ["sglang.srt.batch_overlap.operations", "sglang.srt.model_executor.forward_context", "sglang.srt.model_executor.forward_mode",
        "sglang.srt.state_capturer.base", "sglang.srt.state_capturer.routed_experts"]
SPLIT = ["get_token_num_per_seq", "compute_split_seq_index", "compute_split_token_index", "_split_extend_seqs", "_is_two_chunk_split_enabled",
         "_split_array_by_cum_less_than_half", "_split_array_by_balanced_sum", "_model_forward_filter_inputs", "_model_forward_tbo_merge_key"]
CURRENT = NS(experts_capturer=None)


class TboAttnBackend:
    children = (None, None)


def fakes():
    import torch

    yes, no = (lambda *a, **k: True), (lambda *a, **k: False)
    backend = NS(is_deepep=yes, is_deepep_v2=no, is_ascend_ops=no)  # --moe-a2a-backend deepep
    return {
        "sglang.srt.utils": {"is_cuda": no, "is_hip": no},
        "sglang.srt.utils.nvtx_utils": {"operations_nvtx_range": lambda **k: contextlib.nullcontext()},
        "sglang.srt.mem_cache.pool_host.common": {
            "ALLOC_MEMORY_FUNCS": {"cpu": lambda shape, dtype, **k: torch.empty(shape, dtype=dtype)}, "HostTensorAllocator": lambda: None},
        "sglang.srt.layers.attention.tbo_backend": {"TboAttnBackend": TboAttnBackend},
        "sglang.srt.layers.dp_attention": {
            "is_dp_attention_enabled": no, "set_dp_buffer_len": lambda *a: None, "attn_tp_all_gather_into_tensor": lambda out, x: out.copy_(x)},
        "sglang.srt.layers.moe": {"get_moe_a2a_backend": lambda: backend},
        "sglang.srt.runtime_context": {
            "get_resources": lambda: CURRENT, "is_scheduler_io_rank": yes,
            "get_parallel": lambda: NS(num_dp_ranks=1, attn_tp_size=1),
            "get_schedule": lambda: NS(chunked_prefill_size=64), "get_exec": lambda: NS(features=NS(enable_return_routed_experts=True)),
        },
    }


class Server:
    def __init__(self, up, model):
        import torch

        self.model, cfg = model, model.config
        self.ops = up.load("sglang.srt.batch_overlap.operations")
        self.ctx = up.load("sglang.srt.model_executor.forward_context")
        self.mode = up.load("sglang.srt.model_executor.forward_mode").ForwardMode
        experts = up.load("sglang.srt.state_capturer.routed_experts")
        self.req_to_token = torch.arange(8 * 64).view(8, 64)
        CURRENT.experts_capturer = self.capturer = experts.RoutedExpertsCapturer.create(
            model=NS(shared_experts_config=NS(num_fused_shared_experts=0)), model_config=NS(hf_text_config=cfg),
            num_tokens=8 * 64, max_running_requests=8, device="cpu",
        )
        # 0.48 is the server's default --tbo-token-distribution-threshold
        ns = {"torch": torch, "ForwardMode": self.mode, "get_tbo_token_distribution_threshold": lambda: 0.48}
        self.split = NS(**{k: v for k, v in up.extract(SRT + "batch_overlap/two_batch_overlap.py", SPLIT, ns).items() if k in SPLIT})
        ns = {"get_global_experts_capturer": experts.get_global_experts_capturer, "logger": logging.getLogger("sgl")}
        name = "_maybe_collect_routed_experts"
        up.extract(SRT + "managers/scheduler_components/batch_result_processor.py", ["SchedulerBatchResultProcessor." + name], ns)
        self.collect = ns[name]
        self.operations = [op for layer in model.model.layers for op in (self.attention(layer), self.experts(layer), self.ops.YieldOperation())]

    # one decoder layer as two operations on the rows of one half batch
    def attention(self, layer):
        import torch

        def op(state, hidden_states, forward_batch, **rest):
            out = hidden_states.clone()
            for req, first, a, b in forward_batch.spans:
                h, pos = hidden_states[None, a:b], torch.arange(first, first + b - a)[None]
                mask = torch.full((1, 1, b - a, first + b - a), float("-inf"), dtype=h.dtype).triu(first + 1)
                out[a:b] += layer.self_attn(hidden_states=layer.input_layernorm(h), attention_mask=mask, cache=req.cache,
                                            position_embeddings=self.model.model.rotary_emb(h, pos))[0][0]
            return dict(hidden_states=out, forward_batch=forward_batch, **rest)

        return op

    def experts(self, layer):
        def op(state, hidden_states, **rest):
            if len(hidden_states):
                hidden_states = hidden_states + layer.mlp(layer.post_attention_layernorm(hidden_states)[None])[0]
            return dict(hidden_states=hidden_states, **rest)

        return op

    def forward(self, reqs, decode):
        """One scheduler step over all of `reqs`; returns each request's last-token logits."""
        import torch

        feeds = [r.out[-1:] if decode else r.prompt for r in reqs]
        lens = [len(f) for f in feeds]
        mode, total = self.mode.DECODE if decode else self.mode.EXTEND, sum(lens)
        starts = [sum(lens[:i]) for i in range(len(lens))]
        per_seq = self.split.get_token_num_per_seq(mode)
        seq = self.split.compute_split_seq_index(mode, total, None if decode else lens, per_seq)
        positions = torch.cat([torch.arange(r.done, r.done + n) for r, n in zip(reqs, lens)])
        cut = self.split.compute_split_token_index(seq, mode, None if decode else lens, per_seq)
        halves = []
        for s, e in ((0, cut), (cut, total)):
            spans = [(r, r.done + max(s - a, 0), max(a - s, 0), min(a + n, e) - s)
                     for r, a, n in zip(reqs, starts, lens) if a < e and a + n > s]
            halves.append(NS(tbo_parent_token_range=(s, e), tbo_parent_dp_offset=None, tbo_padded_len=e - s, spans=spans,
                             moe_num_token_non_padded=None, global_dp_buffer_len=None, global_num_tokens_cpu=None,
                             dp_padding_mode=NS(is_max_len=lambda: False)))
        hidden = self.model.model.embed_tokens(torch.tensor([t for f in feeds for t in f]))
        parts = [self.split._model_forward_filter_inputs(hidden, None, positions, half, i) for i, half in enumerate(halves)]
        with self.ctx.forward_context(self.ctx.ForwardContext(attn_backend=TboAttnBackend())):
            a, b = self.ops.execute_overlapped_operations(parts, [self.operations] * 2, [0, 2 if decode else 0])
        hidden = self.split._model_forward_tbo_merge_key(a, b, "hidden_states", total)
        slots = torch.cat([self.req_to_token[r.row, r.done : r.done + n] for r, n in zip(reqs, lens)])
        self.capturer.on_forward_end(NS(out_cache_loc=slots, out_cache_loc_virtual=None), False, None)
        for r, n in zip(reqs, lens):
            r.done += n
        last = [a + n - 1 for a, n in zip(starts, lens)]
        return self.model.lm_head(self.model.model.norm(hidden[last])).float()

    def finish(self, r):
        req = NS(rid=r.key, return_routed_experts=True, routed_experts_start_len=0, origin_input_ids=r.prompt, output_ids_through_stop=r.out,
                 kv=NS(req_pool_idx=r.row), seqlen=len(r.prompt) + len(r.out), cached_tokens=0, routed_experts=None)
        self.collect(NS(req_to_token_pool=NS(req_to_token=self.req_to_token)), req)
        return req.routed_experts.tolist()


def tap(model):
    """Report each block's expert choice, as upstream's gate operation does."""
    for i, block in enumerate(_moe.blocks(model)):

        def forward(hidden, gate=block.gate, layer=i):
            out = type(gate).forward(gate, hidden)
            if CURRENT.experts_capturer is not None:
                CURRENT.experts_capturer.capture(layer_id=layer, topk_indices=out[2].int())
            return out

        block.gate.forward = forward


def serve(up, model, keys, prompts, lengths, gen):
    import torch
    from transformers import DynamicCache

    server = Server(up, model)
    reqs = [NS(key=k, row=i, prompt=p, n=n, out=[], lps=[], done=0, cache=DynamicCache()) for i, (k, p, n) in enumerate(zip(keys, prompts, lengths))]
    live, decode = reqs, False
    while live:
        for r, row in zip(live, server.forward(live, decode)):
            r.out.append(L.sample(row, gen))
            r.lps.append(float(torch.log_softmax(row, -1)[r.out[-1]]))
        live, decode = [r for r in live if len(r.out) < r.n], True
    rows = [server.finish(r) for r in reqs]
    CURRENT.experts_capturer = None
    return [r.out for r in reqs], [r.lps for r in reqs], rows


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3_moe", seed=10)
    tap(engine)
    prompts, lengths = L.random_prompts(np.random.default_rng(10), 5, 512), (12, 20, 9, 17, 14)
    keys = [f"s{i}" for i in range(5)]
    out = {}
    for variant, sha in SHAS.items():
        with torch.no_grad(), L.Upstream("sglang", sha, real=REAL, fakes=fakes()) as up:
            responses, A, rows = serve(up, engine, keys, prompts, lengths, L.generator(10))
            print(variant, "upstream files:", up.loaded)
        with torch.no_grad():
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
            C = [_moe.replayed_logprobs(trainer, p, r, w) for p, r, w in zip(prompts, responses, rows)]
        out[variant] = dict(keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B, routes=rows,
                            notes="Engine: SGLang, enable_two_batch_overlap=true, routed experts returned. The trainer replays them: "
                                  "routes[i][t][layer] = expert ids for token t of prompt+response (none for the last token).")
    before, after = out["before"], out["after"]
    assert before["responses"] == after["responses"]
    wrong = _moe.changed(keys, before["C"], after["C"])
    truth = lambda v: {"max_abs_diff": L.max_gap(v["A"], v["C"]), "over_0.1": sum(abs(a - c) > 0.1 for x, y in zip(v["A"], v["C"]) for a, c in zip(x, y)),
                       "tokens": sum(lengths)}
    L.write_case(outdir, ID, "before", **before, truth={
        "positions": wrong, **truth(before), "ab": L.max_gap(before["A"], [[lp for lp, _ in before["B"][k]] for k in keys]),
        "wrong_rows": [f"{sum(x != y for x, y in zip(b, a))}/{len(a)}" for b, a in zip(before["routes"], after["routes"])]})
    L.write_case(outdir, ID, "after", **after, truth={"positions": [], **truth(after)})


if __name__ == "__main__":
    main(L.outdir_from_argv())
