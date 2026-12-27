"""SGLang #26510: one logprob lost for requests retracted while their prefill is in flight.

Upstream code executed (before 5a7b26c6, after 779e593b): Req and
scheduler_components/output_streamer.py (SchedulerOutputStreamer._stream_output_generation
and _GenerationStreamAccumulator). Harness: tiny Qwen3 tokens and logprobs, the order of
scheduler events described in the upstream regression test (the in-flight prefill result
of a retracted request is skipped but still reaches stream_output), and the client side
concatenation of the deltas.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import types
from array import array

import _lib as L

ID = "e02"
SHAS = {"before": "5a7b26c636deb2def43640bab6c63146dbe536dc", "after": "779e593bd1f1b7b700dc295edd4eee856c5fb122"}
NS = types.SimpleNamespace
MODE = NS(NULL="null", PREFILL="prefill", DECODE="decode")
REAL = [
    "sglang.srt.environ",
    "sglang.srt.managers.schedule_batch",
    "sglang.srt.managers.scheduler_components.output_streamer",
    "sglang.srt.sampling.sampling_params",
]


def fakes():
    return {
        "zmq": {},
        "sglang.srt.managers.io_struct": {"BatchTokenIDOutput": NS, "wrap_as_pickle": lambda x: x},
        "sglang.srt.disaggregation.utils": {"DisaggregationMode": MODE, "FAKE_BOOTSTRAP_HOST": "2.2.2.2"},
        "sglang.srt.dllm.mixin.req": {"ReqDllmMixin": type("ReqDllmMixin", (), {"init_diffusion_llm": lambda self, cfg: None, "is_dllm": lambda self: False})},
        "sglang.srt.observability.req_time_stats": {"SchedulerReqTimeStats": L.Quiet},
        "sglang.srt.runtime_context": {
            "get_serving": lambda: NS(stream_interval=1),
            "get_observability": lambda: NS(enable_request_time_stats_logging=False),
            "get_disagg": lambda: NS(disaggregation_mode="null"),
        },
    }


def serve(up, prompts, streams, retracted):
    sb = up.load("sglang.srt.managers.schedule_batch")
    sp = up.load("sglang.srt.sampling.sampling_params")
    cls = up.load("sglang.srt.managers.scheduler_components.output_streamer").SchedulerOutputStreamer
    sent = [([], []) for _ in prompts]

    def deliver(out):
        for rid, ids, lps in zip(out.rids, out.output_ids, out.output_token_logprobs_val):
            i = int(rid[1:])
            sent[i][0].extend(ids)
            sent[i][1].extend(lps)

    streamer = cls.__new__(cls)
    fields = dict(is_generation=True, spec_algorithm=NS(is_none=lambda: True), disaggregation_mode="null", rust_server=None,
                  ps=NS(dp_rank=0, attn_tp_rank=0), send_to_detokenizer=NS(send_output=deliver), enable_hicache_storage=False,
                  tree_cache=None, _test_stream_output_count=0)
    for name, value in fields.items():
        setattr(streamer, name, value)
    reqs = []
    for i, (p, (toks, _)) in enumerate(zip(prompts, streams)):
        params = sp.SamplingParams(max_new_tokens=len(toks), temperature=1.0, ignore_eos=True)
        params.normalize(None)
        reqs.append(sb.Req(f"s{i}", "", array("q", p), params, return_logprob=True, vocab_size=512))
        reqs[-1].logprob_start_len = len(p) - 1

    emit = lambda batch: streamer._stream_output_generation(batch, True)
    # a prefill batch is in flight when some of its requests are retracted
    for i in retracted:
        reqs[i].is_retracted = True
    first = [r for i, r in enumerate(reqs) if i not in retracted]

    def append(r, t):
        toks, lps = streams[int(r.rid[1:])]
        r.output_ids.append(toks[t])
        r.logprob.output_token_logprobs_val.append(lps[t])
        r.logprob.output_token_logprobs_idx.append(toks[t])
        r.update_finish_state()

    for r in first:
        append(r, 0)
    emit(reqs)  # the retracted requests are still in batch.reqs, with zero outputs
    for i in retracted:  # prefilled again in a later batch
        reqs[i].is_retracted = False
        append(reqs[i], 0)
    emit([reqs[i] for i in retracted])
    while any(not r.finished() for r in reqs):
        live = [r for r in reqs if not r.finished()]
        for r in live:
            append(r, len(r.output_ids))
        emit(live)
    return sent


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=2)
    prompts, limits = L.random_prompts(np.random.default_rng(2), 6, 512), (18, 64, 25, 12, 57, 20)
    keys, retracted = [f"s{i}" for i in range(6)], (1, 3, 5)
    with torch.no_grad():
        toks, lps, _ = L.rollout(engine, prompts, limits, L.generator(2))
    for variant, sha in SHAS.items():
        with L.Upstream("sglang", sha, real=REAL, fakes=fakes(), stubs=("zmq",)) as up:
            out = serve(up, prompts, list(zip(toks, lps)), retracted)
            loaded = list(up.loaded)
        responses, A = [o[0] for o in out], [o[1] for o in out]
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        wrong = [] if variant == "after" else [[keys[i], t] for i in retracted for t in range(min(limits[i], len(A[i])))]
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            notes="Engine: SGLang, return_logprob=true, non-streaming /generate.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "lens": [[len(a), len(r)] for a, r in zip(A, responses)]},
        )
        print(variant, "upstream files:", loaded)


if __name__ == "__main__":
    main(L.outdir_from_argv())
