"""SGLang #20799: overlap spec decoding returns logprobs past max_new_tokens.

Upstream code executed (before e55a35fb, after b684b0b7): Req (including check_finished
and output_ids_through_stop) and SchedulerOutputProcessorMixin.process_batch_result_decode
/ stream_output_generation, from the verify result to the payload for the detokenizer.
Harness: tiny Qwen3 as the target model; the number of tokens accepted per verify step
is drawn at random; the client side concatenates the streamed deltas as TokenizerManager
does.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import types

import _lib as L

ID = "e03"
SHAS = {"before": "e55a35fbcd491eeb3743be9b021534512c6acf85", "after": "b684b0b72f81cbd251c40db717a992ff3c8a210e"}
NS = types.SimpleNamespace
REAL = [
    "sglang.srt.environ",
    "sglang.srt.managers.schedule_batch",
    "sglang.srt.managers.scheduler_output_processor_mixin",
    "sglang.srt.sampling.sampling_params",
]
STRIDE = 4  # tokens verified per step


def fakes(mods):
    return {
        "sglang.srt.managers.io_struct": {"BatchTokenIDOutput": NS},
        "sglang.srt.disaggregation.utils": {"DisaggregationMode": NS(NULL="null", PREFILL="prefill", DECODE="decode")},
        "sglang.srt.dllm.mixin.req": {"ReqDllmMixin": type("ReqDllmMixin", (), {"init_diffusion_llm": lambda self, cfg: None, "is_dllm": lambda self: False})},
        "sglang.srt.mem_cache.common": {"release_kv_cache": lambda req, tree: None},
        "sglang.srt.observability.req_time_stats": {"SchedulerReqTimeStats": L.Quiet},
    }


def serve(up, prompts, streams, limits, accepts):
    import torch

    sb = up.load("sglang.srt.managers.schedule_batch")
    sp = up.load("sglang.srt.sampling.sampling_params")
    mixin = up.load("sglang.srt.managers.scheduler_output_processor_mixin").SchedulerOutputProcessorMixin
    sent = {f"s{i}": ([], []) for i in range(len(prompts))}

    class Scheduler(mixin):
        is_generation, enable_overlap, enable_metrics, enable_hisparse = True, True, False, False
        num_generated_tokens = forward_ct_decode = _test_stream_output_count = 0
        stream_interval, attn_tp_rank, dp_rank, disaggregation_mode = 1, 0, 0, "null"
        tree_cache, spec_algorithm = None, NS(is_none=lambda: False)
        draft_worker = NS(speculative_num_draft_tokens=STRIDE)
        server_args = NS(disaggregation_decode_enable_offload_kvcache=False, enable_request_time_stats_logging=False)
        token_to_kv_pool_allocator = NS(free_group_begin=lambda: None, free_group_end=lambda: None)
        update_spec_metrics = report_decode_stats = maybe_collect_routed_experts = lambda self, *a, **k: None
        get_load = _get_cached_tokens_details = lambda self, *a: None

        class send_to_detokenizer:
            @staticmethod
            def send_output(out):  # what TokenizerManager appends to the request state
                for rid, ids, lps in zip(out.rids, out.output_ids, out.output_token_logprobs_val):
                    sent[rid][0].extend(ids)
                    sent[rid][1].extend(lps)

    sched, reqs = Scheduler(), []
    for i, (p, n) in enumerate(zip(prompts, limits)):
        params = sp.SamplingParams(max_new_tokens=n, temperature=1.0, ignore_eos=True)
        params.normalize(None)
        req = sb.Req(f"s{i}", "", list(p), params, return_logprob=True, vocab_size=512, stream=i % 2 == 1)
        req.logprob_start_len = len(p) - 1
        req.check_match_stop_str_prefix = lambda: False
        # first token comes from the prefill batch
        toks, lps = streams[i]
        req.output_ids.append(toks[0])
        req.output_token_logprobs_val.append(lps[0])
        req.output_token_logprobs_idx.append(toks[0])
        req.input_logprob_sent = True
        reqs.append(req)
    step = 0
    while any(not r.finished() for r in reqs):
        ids = torch.zeros((len(reqs), STRIDE), dtype=torch.int64)
        val = torch.zeros((len(reqs), STRIDE))
        lens = []
        for i, r in enumerate(reqs):
            n, k = accepts[i][step], len(r.output_ids)
            lens.append(n)
            if not r.finished():
                ids[i, :n] = torch.tensor(streams[i][0][k : k + n])
                val[i, :n] = torch.tensor(streams[i][1][k : k + n])
        result = NS(copy_done=None, next_token_ids=ids.flatten(), accept_lens=torch.tensor(lens), can_run_cuda_graph=False,
                    logits_output=NS(next_token_logprobs=val, next_token_top_logprobs_val=None, hidden_states=None,
                                     next_token_token_ids_logprobs_val=None, customized_info=None))
        batch = NS(reqs=reqs, return_logprob=True, is_spec_v2=True, spec_algorithm=NS(is_none=lambda: False), batch_size=lambda: len(reqs))
        sched.process_batch_result_decode(batch, result)
        step += 1
    return [sent[r.rid] for r in reqs]


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=3)
    rng = np.random.default_rng(3)
    prompts, limits = L.random_prompts(rng, 5, 512), (16, 12, 21, 9, 14)
    keys = [f"s{i}" for i in range(5)]
    accepts = rng.integers(1, STRIDE + 1, size=(5, 64)).tolist()
    with torch.no_grad():
        toks, lps, _ = L.rollout(engine, prompts, [n + STRIDE for n in limits], L.generator(3))
    for variant, sha in SHAS.items():
        with L.Upstream("sglang", sha, real=REAL, fakes=fakes(None)) as up:
            out = serve(up, prompts, list(zip(toks, lps)), limits, accepts)
            loaded = list(up.loaded)
        responses, A = [o[0] for o in out], [o[1] for o in out]
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            notes="Engine: SGLang, return_logprob=true, finish_reason=length for every sample.",
            truth={"positions": [], "max_abs_diff": L.max_gap(A, C), "lens": [[len(a), len(r)] for a, r in zip(A, responses)]},
        )
        print(variant, "upstream files:", loaded)


if __name__ == "__main__":
    main(L.outdir_from_argv())
