"""SGLang #51942: a PD decode server returns expert rows for prompt tokens it never ran.

Upstream code executed (before f13bb0e0, after ccf41a8c): RoutedExpertsCapturer and
BaseTopkCapturer (capture, on_forward_end, get_topk, host cache), SchedulerBatchResult
Processor._maybe_collect_routed_experts and the disaggregation mode helpers.
Harness: a prefill and a decode worker around one tiny Qwen3-MoE, a first-in first-out KV
slot pool that wraps around, a client, and a trainer that replays the returned expert ids.
The client uses the decode response when it covers the sequence and otherwise puts the
prefill worker's rows in front, which is what SGLang's own router does.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logging
import types

import _lib as L
import _moe

ID = "e08"
SHAS = {"before": "f13bb0e00f015bd04128cd4bff7b3975bad7f020", "after": "ccf41a8c84a3185037ac28c74733c9e0ad63d926"}
NS = types.SimpleNamespace
PROCESSOR = "python/sglang/srt/managers/scheduler_components/batch_result_processor.py"
CURRENT = NS(experts_capturer=None, disaggregation_mode="null")  # the worker whose code is running


def fakes():
    import torch

    def alloc(shape, dtype, device, pin_memory, allocator):
        return torch.empty(shape, dtype=dtype)

    no = lambda *a, **k: False
    backend = NS(is_deepep=no, is_deepep_v2=no, is_ascend_ops=no)
    return {
        "sglang.srt.utils": {"is_cuda": no, "is_hip": no},
        "sglang.srt.mem_cache.pool_host.common": {"ALLOC_MEMORY_FUNCS": {"cpu": alloc}, "HostTensorAllocator": lambda: None},
        "sglang.srt.layers.dp_attention": {"is_dp_attention_enabled": no},
        "sglang.srt.layers.moe": {"get_moe_a2a_backend": lambda: backend},
        "sglang.srt.layers.moe.utils": {"get_num_fused_shared_experts": lambda: 0},
        "sglang.srt.model_executor.forward_context": {"has_forward_context": no},
        "sglang.srt.runtime_context": {
            "get_resources": lambda: CURRENT, "get_disagg": lambda: CURRENT, "is_scheduler_io_rank": lambda: True,
            "get_parallel": lambda: NS(pp_size=1, num_dp_ranks=1, attn_tp_size=1),
            "get_schedule": lambda: NS(chunked_prefill_size=64, launches_before_result=False),
            "get_exec": lambda: NS(features=NS(enable_return_routed_experts=True)),
        },
    }


class Worker:
    """One server: its role, its capturer and its KV slots."""

    def __init__(self, up, role, cfg, slots):
        import torch

        self.role, self.free, self.next_row = role, list(range(slots)), 0
        self.req_to_token = torch.zeros((32, 128), dtype=torch.int64)
        self.capturer = up.load("sglang.srt.state_capturer.routed_experts").RoutedExpertsCapturer.create(
            model_config=NS(hf_text_config=cfg), num_tokens=slots, max_running_requests=8, stage_start_layer=0,
            stage_end_layer=cfg.num_hidden_layers, device="cpu",
        )
        mode = up.load("sglang.srt.disaggregation.mode")
        ns = {"get_global_experts_capturer": up.load("sglang.srt.state_capturer.routed_experts").get_global_experts_capturer,
              "current_disaggregation_mode": mode.current_disaggregation_mode, "DisaggregationMode": mode.DisaggregationMode,
              "logger": logging.getLogger("sgl")}
        up.extract(PROCESSOR, ["SchedulerBatchResultProcessor._maybe_collect_routed_experts"], ns)
        self.collect = ns["_maybe_collect_routed_experts"]

    def run(self):
        CURRENT.experts_capturer, CURRENT.disaggregation_mode = self.capturer, self.role

    def admit(self, n):
        import torch

        slots, self.free = self.free[:n], self.free[n:]
        assert len(slots) == n
        row, self.next_row = self.next_row, self.next_row + 1
        self.req_to_token[row, :n] = torch.tensor(slots)
        return row, torch.tensor(slots)

    def store(self, slots):
        self.capturer.on_forward_end(NS(out_cache_loc=slots, out_cache_loc_virtual=None), False, None)

    def finish(self, rid, row, slots, prompt, output):
        """The last scheduler step of a request: collect its rows, then free its slots."""
        req = NS(rid=rid, return_routed_experts=True, routed_experts_start_len=0, origin_input_ids=list(prompt), output_ids_through_stop=list(output),
                 kv=NS(req_pool_idx=row), seqlen=len(prompt) + len(output), cached_tokens=0, routed_experts=None)
        self.collect(NS(req_to_token_pool=NS(req_to_token=self.req_to_token)), req)
        self.free += slots.tolist()
        return req.routed_experts.tolist()


def tap(model):
    """Report each block's expert choice to the running worker, as upstream's TopK layer does."""
    for i, block in enumerate(_moe.blocks(model)):

        def forward(hidden, gate=block.gate, layer=i):
            out = type(gate).forward(gate, hidden)
            if CURRENT.experts_capturer is not None:
                CURRENT.experts_capturer.capture(layer_id=layer, topk_indices=out[2].int())
            return out

        block.gate.forward = forward


def serve(up, model, prompts, lengths, gen):
    """Requests go through the prefill worker, then the decode worker, one after another."""
    import torch

    prefill, decode = (Worker(up, role, model.config, slots) for role, slots in (("prefill", 64), ("decode", 58)))
    toks, lps, rows, sizes = [], [], [], []
    for i, (prompt, n) in enumerate(zip(prompts, lengths)):
        p = len(prompt)
        prefill.run()
        row, slots = prefill.admit(p)
        dec = L.Decoder(model, prompt)
        prefill.store(slots)
        out = [L.sample(dec.logits, gen)]
        logprobs = [float(torch.log_softmax(dec.logits, -1)[out[0]])]
        prompt_rows = prefill.finish(f"r{i}", row, slots, prompt, out)

        decode.run()  # the prompt's KV arrives by transfer into newly allocated slots
        row, slots = decode.admit(p + n - 1)
        for t in range(n - 1):
            dec.step(out[-1])
            decode.store(slots[p + t : p + t + 1])
            out.append(L.sample(dec.logits, gen))
            logprobs.append(float(torch.log_softmax(dec.logits, -1)[out[-1]]))
        returned = decode.finish(f"r{i}", row, slots, prompt, out)
        sizes.append((len(prompt_rows), len(returned)))
        toks.append(out)
        lps.append(logprobs)
        rows.append(returned if len(returned) == p + n - 1 else prompt_rows + returned)
    CURRENT.experts_capturer = None
    return toks, lps, rows, sizes


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3_moe", seed=8)
    tap(engine)
    prompts, lengths = L.random_prompts(np.random.default_rng(8), 5, 512), (9, 16, 13, 18, 11)
    keys = [f"s{i}" for i in range(5)]
    out = {}
    for variant, sha in SHAS.items():
        with torch.no_grad(), L.Upstream("sglang", sha, real=["sglang.srt.state_capturer.base"], fakes=fakes()) as up:
            responses, A, rows, sizes = serve(up, engine, prompts, lengths, L.generator(8))
            print(variant, "upstream files:", up.loaded, "(prefill rows, decode rows):", sizes)
        with torch.no_grad():
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
            C = [_moe.replayed_logprobs(trainer, p, r, w) for p, r, w in zip(prompts, responses, rows)]
        out[variant] = dict(keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B, routes=rows,
                            notes="Engine: SGLang, prefill and decode on separate servers, routed experts returned. The trainer replays them: "
                                  "routes[i][t][layer] = expert ids for token t of prompt+response (none for the last token).")
    before, after = out["before"], out["after"]
    assert before["responses"] == after["responses"]
    wrong = _moe.changed(keys, before["C"], after["C"])
    bad_rows = [sum(x != y for x, y in zip(b, a)) for b, a in zip(before["routes"], after["routes"])]
    assert all(b[len(p):] == a[len(p):] for b, a, p in zip(before["routes"], after["routes"], prompts))  # response rows are right
    L.write_case(outdir, ID, "before", **before, truth={
        "positions": wrong, "max_abs_diff": L.max_gap(before["A"], before["C"]), "wrong_prompt_rows": bad_rows,
        "over_0.1": [sum(abs(a - c) > 0.1 for a, c in zip(x, y)) for x, y in zip(before["A"], before["C"])]})
    L.write_case(outdir, ID, "after", **after, truth={"positions": [], "max_abs_diff": L.max_gap(after["A"], after["C"])})


if __name__ == "__main__":
    main(L.outdir_from_argv())
