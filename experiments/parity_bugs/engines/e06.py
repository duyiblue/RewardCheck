"""SGLang #10702: n-gram speculative decoding records no logprobs for decoded tokens.

Upstream code executed (before 611a4fd0, after 6f084880): NGRAMWorker.
forward_batch_generation and add_logprob_values, NgramVerifyInput._fill_requests, Req and
SchedulerOutputProcessorMixin.process_batch_result_prefill / process_batch_result_decode.
Harness: tiny Qwen3 as the target model, drafts, and a CPU version of the compiled greedy
check (upstream uses greedy verification at every temperature). The arrays are the
request's output_ids and output_token_logprobs_val, which SGLang returns as they are.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import types

import _lib as L
import _sgl
import _vllm

ID = "e06"
SHAS = {"before": "611a4fd08ba0435f9ab08863e71620140bafe969", "after": "6f08488042eae6f05dccc6d7d5082a9e4c5a07b1"}
NS = types.SimpleNamespace
STRIDE = 4  # the last token plus three drafts


class Verify:
    """NgramVerifyInput with the compiled tree verification replaced by a plain loop."""

    draft_token_num = STRIDE

    def __init__(self, feeds, fill):
        self.feeds, self.fill = feeds, fill

    def verify(self, batch, logits_output, page_size):
        import torch

        self.predict = torch.cat([logits_output.next_token_logits.argmax(-1), torch.zeros(1, dtype=torch.int64)])
        self.accept_index = torch.full((len(self.feeds), STRIDE), -1)
        for i, feed in enumerate(self.feeds):
            n = 1
            while n < STRIDE and feed[n] == int(self.predict[i * STRIDE + n - 1]):
                n += 1
            self.accept_index[i, :n] = i * STRIDE + torch.arange(n)
        self.accept_length = (self.accept_index != -1).sum(dim=1) - 1
        self.fill(self, batch, logits_output)
        return logits_output, self.verified_id, int(self.accept_length.sum())


def serve(up, fixed, model, prompts, lengths, gen, rng):
    import torch

    sb = up.load("sglang.srt.managers.schedule_batch")
    sp = up.load("sglang.srt.sampling.sampling_params")
    mixin = up.load("sglang.srt.managers.scheduler_output_processor_mixin").SchedulerOutputProcessorMixin
    ns = {"torch": torch, "GenerationBatchResult": lambda **k: NS(copy_done=None, **k), "RETURN_ORIGINAL_LOGPROB": False,
          "ForwardMode": up.load("sglang.srt.model_executor.forward_batch_info").ForwardMode}
    names = ["forward_batch_generation"] + ["add_logprob_values"] * fixed
    up.extract("python/sglang/srt/speculative/ngram_worker.py", [f"NGRAMWorker.{n}" for n in names], ns)
    up.extract("python/sglang/srt/speculative/ngram_info.py", ["NgramVerifyInput._fill_requests"], ns)

    class Scheduler(mixin):
        is_generation, enable_overlap, is_mixed_chunk, page_size = True, False, False, 1
        num_generated_tokens = forward_ct_decode = 0
        tree_cache, model_config = _sgl.NoCache(), NS(is_multimodal_gen=False, vocab_size=512)
        token_to_kv_pool_allocator = NS(free_group_begin=lambda: None, free_group_end=lambda: None)
        server_args = NS(disaggregation_decode_enable_offload_kvcache=False, decode_log_interval=1 << 30)
        set_next_batch_sampling_info_done = stream_output = update_spec_metrics = lambda self, *a: None
        current_scheduler_metrics_enabled = lambda self: False

    sched, reqs, seqs = Scheduler(), [], {}
    for i, (p, n) in enumerate(zip(prompts, lengths)):
        params = sp.SamplingParams(max_new_tokens=n, temperature=1.0, ignore_eos=True)
        params.normalize(None)
        req = sb.Req(f"s{i}", "", list(p), params, return_logprob=True, vocab_size=512)
        req.logprob_start_len = len(p) - 1
        reqs.append(req)
        seqs[req.rid] = _vllm.Seq(req.rid, p, n)
    # prefill batch
    rows = torch.stack([seqs[r.rid].forward(model, r.origin_input_ids)[-1].float() for r in reqs])
    first = [L.sample(row, gen) for row in rows]
    out = NS(next_token_logprobs=torch.log_softmax(rows, -1)[range(len(reqs)), first], hidden_states=None,
             input_token_logprobs=torch.zeros(len(reqs)))  # one unused entry per request, dropped by upstream
    lens = [len(r.origin_input_ids) for r in reqs]
    sched.process_batch_result_prefill(
        NS(reqs=reqs, return_logprob=True, decoding_reqs=None),
        NS(copy_done=None, logits_output=out, next_token_ids=torch.tensor(first), extend_input_len_per_req=lens,
           extend_logprob_start_len_per_req=[n - 1 for n in lens]))

    live, accepted = list(reqs), []
    while live:
        feeds = []
        for r in live:
            seq = seqs[r.rid]
            start, feed = seq.computed, [r.output_ids[-1]]
            for good in rng.random(STRIDE - 1) < 0.7:  # drafts: often the model's own next token
                feed.append(int(seq.forward(model, feed[-1:])[-1].argmax()) if good else int(rng.integers(8, 512)))
                if not good:
                    seq.forward(model, feed[-2:-1])
            seq.rewind(start)
            feeds.append(feed)

        def target(batch, is_verify=False):
            logits = torch.cat([seqs[r.rid].forward(model, f) for r, f in zip(live, feeds)]).float()
            return NS(logits_output=NS(next_token_logits=logits, hidden_states=None), can_run_cuda_graph=False)

        batch = NS(reqs=live, return_logprob=True, top_logprobs_nums=[0] * len(live), token_ids_logprobs=[None] * len(live), is_v2_eagle=False,
                   spec_algorithm=NS(is_none=lambda: False, is_eagle=lambda: False), spec_info=Verify(feeds, ns["_fill_requests"]),
                   forward_mode=ns["ForwardMode"].TARGET_VERIFY, sampling_info=NS(temperatures=torch.ones(len(live), 1), device="cpu"),
                   batch_size=lambda: len(live))
        batch.get_model_worker_batch = lambda: batch
        worker = NS(target_worker=NS(forward_batch_generation=target), page_size=1, _prepare_for_speculative_decoding=lambda b: None,
                    _update_ngram_cache=lambda b: None)
        if fixed:
            worker.add_logprob_values = types.MethodType(ns["add_logprob_values"], worker)
        result = ns["forward_batch_generation"](worker, batch)
        accepted.append(result.num_accepted_tokens)
        sched.process_batch_result_decode(batch, result)
        for r in live:
            seqs[r.rid].rewind(len(r.origin_input_ids) + len(r.output_ids) - 1)
        live = [r for r in live if not r.finished()]
    return [r.output_ids for r in reqs], [r.output_token_logprobs_val for r in reqs], accepted


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=6)
    prompts, lengths = L.random_prompts(np.random.default_rng(6), 4, 512), (15, 21, 9, 18)
    keys = [f"s{i}" for i in range(4)]
    fakes = _sgl.fakes()
    fakes["sglang.srt.server_args"] = {"get_global_server_args": lambda: NS(speculative_algorithm="NGRAM", multi_item_scoring_delimiter=None)}
    fakes["sglang.srt.tracing.trace"] = {n: (lambda *a, **k: None) for n in ("trace_slice", "trace_slice_batch", "trace_slice_end")}
    for variant, sha in SHAS.items():
        with torch.no_grad(), L.Upstream("sglang", sha, real=[*_sgl.REAL, "sglang.srt.environ"], fakes=fakes) as up:
            responses, A, accepted = serve(up, variant == "after", engine, prompts, lengths, L.generator(6), np.random.default_rng(66))
            print(variant, "upstream files:", up.loaded, "drafts accepted per step:", accepted)
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            notes="Engine: SGLang, return_logprob=true. rollout_log_probs is meta_info.output_token_logprobs of each response.",
            truth={"positions": [], "max_abs_diff": L.max_gap(A, C), "lens": [[len(a), len(r)] for a, r in zip(A, responses)]},
        )


if __name__ == "__main__":
    main(L.outdir_from_argv())
