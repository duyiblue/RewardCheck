"""SGLang #21583: incremental streaming sends new tokens with all logprobs so far.

Upstream code executed (before 12272b67, after 3178f395): TokenizerManager.
_handle_batch_output, _wait_one_response, convert_logprob_style,
add_logprob_to_meta_info, detokenize_logprob_tokens, ReqState and, after the fix, the
two meta_info helpers. Harness: the batches a scheduler would send (stream_interval 4,
with an occasional backlog of two batches), and a client that concatenates the delta
fields `output_ids` and `meta_info["output_token_logprobs"]` of every chunk.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asyncio
import dataclasses
import http
import logging
import types
import typing

import _lib as L

ID = "e07"
SHAS = {"before": "12272b6791a3e5bd43cbd7c2787824d362ff6440", "after": "3178f3959fbf657bc0343529898d0b1f534890ad"}
NS = types.SimpleNamespace
PATH = "python/sglang/srt/managers/tokenizer_manager.py"
METHODS = ["_handle_batch_output", "_wait_one_response", "convert_logprob_style", "add_logprob_to_meta_info", "detokenize_logprob_tokens"]
INTERVAL = 4


class Batch(NS):
    """BatchTokenIDOutput with only the fields that this path reads."""


class Other:
    """Stands for the message types that are not used here."""


def stream(up, fixed, requests):
    ns = {n: getattr(typing, n) for n in ("Any", "Dict", "List", "Optional", "Union")}
    ns.update(
        asyncio=asyncio, dataclasses=dataclasses, HTTPStatus=http.HTTPStatus, logger=logging.getLogger("sgl"), fastapi=NS(Request=object),
        BatchTokenIDOutput=Batch, BatchStrOutput=Other, BatchEmbeddingOutput=Other, _REQUEST_STATE_WAIT_TIMEOUT=4,
    )
    helpers = ["_INCREMENTAL_STREAMING_META_INFO_KEYS", "_slice_streaming_output_meta_info", "_merge_incremental_stream_meta_info"]
    up.extract(PATH, ["ReqState", *(helpers if fixed else []), *(f"TokenizerManager.{m}" for m in METHODS)], ns)

    async def client(mgr, obj, state):
        ids, lps = [], []
        async for chunk in mgr._wait_one_response(obj, state):
            ids += chunk["output_ids"]
            lps += [lp for lp, _, _ in chunk["meta_info"]["output_token_logprobs"]]
        return ids, lps

    async def run():
        mgr = type("Manager", (), {m: ns[m] for m in METHODS})()
        mgr.__dict__.update(
            rid_to_state={}, enable_metrics=False, dump_requests_folder="", crash_dump_folder="", request_logger=L.Quiet(),
            request_metrics_exporter_manager=NS(exporter_enabled=lambda: False), convert_to_span_attrs=lambda *a: {},
            server_args=NS(incremental_streaming_output=True, weight_version="default", skip_tokenizer_init=True, enable_lora=False,
                           speculative_algorithm=None, dp_size=1),
        )
        stats = lambda: NS(first_token_time=0.0, response_sent_to_client_time=0.0, set_first_token_time=lambda: None, set_finished_time=lambda: None,
                           get_e2e_latency=lambda: 0.0, set_response_sent_to_client_time=lambda: None,
                           get_response_sent_to_client_realtime=lambda: 0.0, trace_ctx=NS(trace_set_root_attrs=lambda a: None))
        tasks = []
        for rid, (toks, _) in requests.items():
            obj = NS(rid=rid, stream=True, background=False, return_logprob=True, top_logprobs_num=0, token_ids_logprob=None,
                     return_text_in_logprobs=False, log_metrics=False)
            state = ns["ReqState"]([], False, asyncio.Event(), obj, stats())
            mgr.rid_to_state[rid] = state
            tasks.append(asyncio.ensure_future(client(mgr, obj, state)))
        await asyncio.sleep(0)
        longest = max(len(t) for t, _ in requests.values())
        for n, lo in enumerate(range(0, longest, INTERVAL)):
            live = [(r, t[lo : lo + INTERVAL], v[lo : lo + INTERVAL], len(t)) for r, (t, v) in requests.items() if lo < len(t)]
            k = len(live)
            mgr._handle_batch_output(Batch(
                rids=[r for r, *_ in live], output_ids=[list(t) for _, t, _, _ in live],
                finished_reasons=[{"type": "length", "length": n_all} if lo + INTERVAL >= n_all else None for *_, n_all in live],
                prompt_tokens=[0] * k, completion_tokens=[lo + len(t) for _, t, _, _ in live], reasoning_tokens=[0] * k, cached_tokens=[0] * k,
                retraction_counts=[0] * k, input_token_logprobs_val=[[]] * k, input_token_logprobs_idx=[[]] * k,
                output_token_logprobs_val=[list(v) for _, _, v, _ in live], output_token_logprobs_idx=[list(t) for _, t, _, _ in live],
            ))
            if n % 3 != 1:  # every third batch is still queued when the next one arrives
                for _ in range(4):
                    await asyncio.sleep(0)
        return await asyncio.gather(*tasks)

    return asyncio.run(run())


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=7)
    prompts, lengths = L.random_prompts(np.random.default_rng(7), 4, 512), (18, 4, 27, 11)
    keys = [f"s{i}" for i in range(4)]
    with torch.no_grad():
        toks, lps, _ = L.rollout(engine, prompts, lengths, L.generator(7))
    for variant, sha in SHAS.items():
        with L.Upstream("sglang", sha) as up:
            out = stream(up, variant == "after", dict(zip(keys, zip(toks, lps))))
        responses, A = [o[0] for o in out], [o[1] for o in out]
        assert responses == toks
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        wrong = [[k, t] for k, a, v in zip(keys, A, lps) for t in range(len(v)) if a[t] != v[t]]
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            notes="Engine: SGLang, return_logprob=true, stream=true, --incremental-streaming-output. Client appends each chunk's "
                  "output_ids and output_token_logprobs.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "lens": [[len(a), len(r)] for a, r in zip(A, responses)]},
        )
        print(variant, "upstream file:", PATH)


if __name__ == "__main__":
    main(L.outdir_from_argv())
