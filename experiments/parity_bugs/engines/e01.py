"""SGLang #9841: flat input-logprob cursor not advanced for requests without logprobs.

Upstream code executed (before f05c6873, after 25c73959): Req, prepare_for_extend,
LogitsProcessor.forward and SchedulerOutputProcessorMixin.process_batch_result_prefill.
Harness: tiny Qwen3, the KV allocator, and the composition of the prefill batch
(four rescoring requests plus two plain generation requests that arrived with them).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib as L
import _sgl

ID = "e01"
SHAS = {"before": "f05c68733ec8827fe3008866d23fc96735e76fb2", "after": "25c7395934a92a213596d8bd9d00410207074796"}


def rescoring(up, model, jobs):
    """jobs: [(rid, input_ids, return_logprob, logprob_start_len)] in one prefill batch."""
    import torch

    sb = up.load("sglang.srt.managers.schedule_batch")
    lp = up.load("sglang.srt.layers.logits_processor")
    fb = up.load("sglang.srt.model_executor.forward_batch_info")
    sp = up.load("sglang.srt.sampling.sampling_params")
    mixin = up.load("sglang.srt.managers.scheduler_output_processor_mixin").SchedulerOutputProcessorMixin
    vocab = model.config.vocab_size
    _sgl.configure(sb, attention_backend="none")

    reqs = []
    for rid, ids, want, start in jobs:
        params = sp.SamplingParams(max_new_tokens=0 if want else 16, temperature=1.0)
        params.normalize(None)
        req = sb.Req(rid, "", list(ids), params, return_logprob=want, vocab_size=vocab)
        # scheduler.handle_generate_request: without return_logprob the start is the last token
        req.logprob_start_len = start if want else len(ids) - 1
        req.init_next_round_input()
        reqs.append(req)

    batch = sb.ScheduleBatch(
        reqs=reqs, req_to_token_pool=_sgl.ReqPool(), token_to_kv_pool_allocator=_sgl.Allocator(),
        tree_cache=_sgl.NoCache(), model_config=_sgl.types.SimpleNamespace(vocab_size=vocab, is_encoder_decoder=False),
        return_logprob=any(r.return_logprob for r in reqs), device="cpu",
    )
    batch.alloc_token_slots = batch.token_to_kv_pool_allocator.alloc
    batch.prepare_for_extend()

    # model forward: one sequence after the other, hidden states concatenated like a real extend batch
    hidden, pt = [], 0
    for n in batch.extend_lens:
        ids = batch.input_ids[pt : pt + n]
        hidden.append(model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0])
        pt += n
    meta = lp.LogitsMetadata(
        forward_mode=fb.ForwardMode.EXTEND, extend_return_logprob=True,
        extend_seq_lens=torch.tensor(batch.extend_lens), extend_seq_lens_cpu=batch.extend_lens,
        extend_logprob_start_lens_cpu=batch.extend_logprob_start_lens,
        extend_logprob_pruned_lens_cpu=[n - s for n, s in zip(batch.extend_lens, batch.extend_logprob_start_lens)],
        top_logprobs_nums=batch.top_logprobs_nums, token_ids_logprobs=batch.token_ids_logprobs,
        extend_input_logprob_token_ids_gpu=batch.extend_input_logprob_token_ids,
    )
    out = lp.LogitsProcessor(model.config)(batch.input_ids, torch.cat(hidden), _sgl.lm_head(model), meta)
    out.next_token_logprobs = torch.log_softmax(out.next_token_logits, -1).max(-1).values
    next_ids = out.next_token_logits.argmax(-1)

    class Scheduler(mixin):
        is_generation, enable_overlap, is_mixed_chunk = True, False, False
        tree_cache, model_config = batch.tree_cache, batch.model_config
        token_to_kv_pool_allocator = batch.token_to_kv_pool_allocator

        def set_next_batch_sampling_info_done(self, *_):
            pass

        def stream_output(self, *_):
            pass

    result = _sgl.types.SimpleNamespace(
        logits_output=out, next_token_ids=next_ids, extend_input_len_per_req=batch.extend_lens,
        extend_logprob_start_len_per_req=batch.extend_logprob_start_lens,
    )
    Scheduler().process_batch_result_prefill(batch, result)
    return {r.rid: list(zip(r.input_token_logprobs_val, r.input_token_logprobs_idx)) for r in reqs if r.return_logprob}


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=11)
    rng, gen = np.random.default_rng(11), L.generator(11)
    prompts = L.random_prompts(rng, 4, 512)
    with torch.no_grad():
        responses, A, _ = L.rollout(engine, prompts, (14, 11, 17, 9), gen)
        C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
        others = L.random_prompts(rng, 2, 512)
        keys = [f"s{i}" for i in range(4)]
        jobs = [(k, p + r, True, len(p) - 1) for k, p, r in zip(keys, prompts, responses)]
        jobs = [jobs[0], ("x0", others[0], False, 0), jobs[1], jobs[2], ("x1", others[1], False, 0), jobs[3]]
        for variant, sha in SHAS.items():
            with L.Upstream("sglang", sha, real=_sgl.REAL, fakes=_sgl.fakes()) as up:
                rows = rescoring(up, engine, jobs)
                # the first row belongs to the last prompt token and is always None
                B = {k: rows[k][1:] for k in keys}
                loaded = list(up.loaded)
            wrong = [] if variant == "after" else [[k, t] for i, k in enumerate(keys) if i > 0 for t in range(len(responses[i]))]
            Bv = [[lp for lp, _ in B[k]] for k in keys]
            L.write_case(
                outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
                notes="Engine: SGLang. Prefill scores from /generate with max_new_tokens=0, return_logprob, logprob_start_len=len(prompt)-1.",
                truth={"positions": wrong, "max_abs_diff": L.max_gap(Bv, C), "ac": L.max_gap(A, C)},
            )
            print(variant, "upstream files:", loaded)


if __name__ == "__main__":
    main(L.outdir_from_argv())
