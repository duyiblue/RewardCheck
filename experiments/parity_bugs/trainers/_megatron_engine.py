"""Harness: a tiny stand-in for Megatron's dynamic inference engine loop.

Upstream code is passed in: `calculate_log_probs` (DynamicInferenceContext) and
`post_process_requests` (DynamicInferenceEngine). This file supplies only what surrounds them:
the forward pass with one KV cache per request, sampling, request admission and prompt chunking.
"""

from __future__ import annotations

from types import SimpleNamespace

from _common import torch


class Futures(dict):
    def __missing__(self, key):
        return SimpleNamespace(set_result=lambda value: None)


def run(model, prompts, responses_len, seed, calculate_log_probs, post_process, *, passes_new_tokens=True,
        returns_tuple=True, chunk=None, admit=3, skip_prompt=False, new_style=True, trace=None):
    """Drive the engine until every request is finished. Returns {request_id: request}."""
    from transformers import DynamicCache

    g = torch.Generator().manual_seed(seed)
    context = SimpleNamespace(paused_request_count=0, chunked_prefill_request_id=-1,
                              block_allocator=SimpleNamespace(enable_prefix_caching=False))
    context.is_decode_only = lambda: bool((context.request_query_lengths == 1).all()) and context.all_decode
    requests, finished = {}, {}
    engine = SimpleNamespace(
        requests=requests, finished_request_count=0, evicted_request_count=0, context=context,
        track_generated_token_events=False, num_speculative_tokens=0, waiting_request_ids=[],
        stop_word_being_finished_ids=set(), materialize_only_last_token_logits=False,
        controller=SimpleNamespace(tokenizer=SimpleNamespace(detokenize=lambda toks: "")),
        request_completion_futures=Futures(),
        _check_stop_words_for_request_post_append=lambda request: (False, 0),
    )
    engine.get_request = lambda rid: requests[rid].record[-1] if new_style else requests[rid]
    queue = list(range(len(prompts)))
    live = []
    while queue or live:
        while queue and len([r for r in live if r.done < len(r.prompt)]) < admit and len(live) < 6:
            rid = queue.pop(0)
            request = SimpleNamespace(
                request_id=rid, prompt_tokens=torch.tensor(prompts[rid]), generated_tokens=[], tpot=None, ttft=None,
                prompt_log_probs=None, generated_log_probs=None, status=None, generated_length=0,
                event_add_engine=SimpleNamespace(timestamp=0.0), add_event_finish=lambda: None,
                prompt_top_n_logprobs=None, generated_top_n_logprobs=None, routing_indices=None,
                sampling_params=SimpleNamespace(num_tokens_to_generate=responses_len[rid],
                                                skip_prompt_log_probs=skip_prompt))
            entry = SimpleNamespace(record=[request], future=SimpleNamespace(set_result=lambda v: None))
            requests[rid] = entry if new_style else request
            finished[rid] = request
            live.append(SimpleNamespace(rid=rid, prompt=prompts[rid], done=0, last=None,
                                        n=0, limit=responses_len[rid], cache=DynamicCache()))
        # One forward step over every active request: a prompt chunk, or the last sampled token.
        # Megatron allows a single request at a time to be split, and it goes last.
        pieces, budget = [], chunk
        context.chunked_prefill_request_id = -1
        batch = []
        for r in sorted(live, key=lambda r: r.done < len(r.prompt)):
            if r.done < len(r.prompt):
                left = len(r.prompt) - r.done
                take = left if budget is None else min(left, budget)
                if budget is not None:
                    budget -= take
                if take == 0:
                    continue
                pieces.append(r.prompt[r.done : r.done + take])
                if take < left:
                    context.chunked_prefill_request_id = r.rid
            else:
                pieces.append([r.last])
            batch.append(r)
        context.all_decode = all(r.done >= len(r.prompt) for r in batch)
        with torch.no_grad():
            logits = torch.cat([
                model(input_ids=torch.tensor([p]), past_key_values=r.cache, use_cache=True).logits
                for p, r in zip(pieces, batch)], dim=1)
        lengths = torch.tensor([len(p) for p in pieces])
        context.token_to_input_ids = torch.tensor([t for p in pieces for t in p])
        context.active_token_count = len(context.token_to_input_ids)
        context.request_query_lengths = lengths
        context.total_request_count = len(batch)
        last = logits[0, lengths.cumsum(0) - 1].float()
        sample = torch.multinomial(last.softmax(-1), 1, generator=g).view(-1)
        out = (calculate_log_probs(context, logits, sample.clone()) if passes_new_tokens
               else calculate_log_probs(context, logits))
        log_probs = out[0] if returns_tuple else out
        done_ids = []
        for r, piece, tok in zip(batch, pieces, sample.tolist()):
            if r.done < len(r.prompt):
                r.done += len(piece)
            if r.done >= len(r.prompt):
                r.last, r.n = tok, r.n + 1
                if r.n >= r.limit:
                    done_ids.append(r.rid)
        ids = torch.tensor([r.rid for r in batch])
        if new_style:
            post_process(engine, ids, torch.tensor(done_ids, dtype=torch.long), None, 0.0, sample, None, log_probs)
        else:
            post_process(engine, ids, torch.tensor(done_ids, dtype=torch.long), 0.0, sample, log_probs)
        live = [r for r in live if r.rid not in done_ids]
        if trace is not None:
            trace.append((len(batch), done_ids))
    return finished
