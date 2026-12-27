"""Harness that runs vLLM's real scheduler and KV cache manager on CPU (not upstream code).

Upstream, executed unmodified: Scheduler / AsyncScheduler, KVCacheManager with its
coordinator and BlockPool, block hashing, Request, SamplingParams, EngineCoreOutput,
LogprobsLists and the frontend's LogprobsProcessor.
Provided here: configuration values, and `Runner`, which stands in for the GPU worker. It
keeps KV tensors per PHYSICAL BLOCK ID, reads whatever blocks the scheduler assigned and
feeds the tokens the real runner would feed (after a preemption the scheduler's token
list, otherwise its own last sampled token, as GPUModelRunner._prepare_input_ids does).
"""
from __future__ import annotations

import collections.abc
import contextlib
import logging
import types
import typing
from collections import deque

import _lib as L

NS = types.SimpleNamespace

REAL = [
    "vllm.lora.request",
    "vllm.logprobs",
    "vllm.sampling_params",
    "vllm.utils.hashing",
    "vllm.utils.math_utils",
    "vllm.v1.core.block_pool",
    "vllm.v1.core.encoder_cache_manager",
    "vllm.v1.core.kv_cache_coordinator",
    "vllm.v1.core.kv_cache_manager",
    "vllm.v1.core.kv_cache_utils",
    "vllm.v1.core.sched.async_scheduler",
    "vllm.v1.core.sched.interface",
    "vllm.v1.core.sched.output",
    "vllm.v1.core.sched.request_queue",
    "vllm.v1.core.sched.scheduler",
    "vllm.v1.core.sched.utils",
    "vllm.v1.core.single_type_kv_cache_manager",
    "vllm.v1.engine",
    "vllm.v1.engine.logprobs",
    "vllm.v1.kv_cache_interface",
    "vllm.v1.kv_cache_spec_registry",
    "vllm.v1.metrics.stats",
    "vllm.v1.outputs",
    "vllm.v1.request",
]


def _text_only(features=(), *a, **k):
    """Multimodal helper: these requests carry no multimodal features."""
    features = k.get("mm_features", features)
    assert not features
    return []


def fakes(sha):
    import torch

    ns = {"Generic": typing.Generic, "T": typing.TypeVar("T"), "Sequence": collections.abc.Sequence, "overload": typing.overload}
    L.extract(L.source("vllm", sha, "vllm/v1/utils.py"), ["ConstantList"], ns)
    envs = NS(PYTHONHASHSEED=None, VLLM_USE_V1=True)
    return {
        "vllm.envs": {"VLLM_MAX_N_SEQUENCES": 16384, "VLLM_BATCH_INVARIANT": False, "VLLM_USE_V2_MODEL_RUNNER": False},
        "vllm": {"envs": envs},
        "vllm.logger": {"init_logger": logging.getLogger},
        "vllm.utils": {"length_from_prompt_token_ids_or_embeds": lambda ids, emb=None: len(ids)},
        "vllm.utils.torch_utils": {"get_dtype_size": lambda d: torch.empty(0, dtype=d).element_size()},
        "vllm.v1.utils": {"ConstantList": ns["ConstantList"], "record_function_or_nullcontext": lambda name: contextlib.nullcontext()},
        "vllm.distributed.kv_events": {"EventPublisherFactory": NS(create=lambda *a, **k: L.Quiet())},
        "vllm.multimodal": {"MULTIMODAL_REGISTRY": NS(supports_multimodal_inputs=lambda cfg: False)},
        "vllm.config": {"get_current_vllm_config_or_none": lambda: None},
        "vllm.platforms": {"current_platform": NS(register_custom_kv_cache_specs=lambda cfg: None, simple_compile_backend="eager", is_cuda=lambda: False, is_cpu=lambda: False)},
        "vllm.multimodal.utils": {"get_mm_features_in_window": lambda *a, **k: [], "strip_covered_mm_data": _text_only},
        "vllm.utils.mistral": {"is_mistral_tokenizer": lambda t: False},
        # upstream returns None when a request has no structured output constraint
        "vllm.v1.structured_output.request": {"StructuredOutputRequest": NS(from_sampling_params=lambda p: None)},
        "vllm.v1.serial_utils": {"PydanticMsgspecMixin": type("PydanticMsgspecMixin", (), {}), "UtilityResult": object},
    }


def upstream(sha):
    return L.Upstream("vllm", sha, real=REAL, fakes=fakes(sha))


class Runner:
    """Stand-in for the GPU worker: one transformers model, KV stored per physical block."""

    def __init__(self, up, weights, block_size, seed):
        self.weights = weights  # lora_request (or None) -> model holding the weights in use
        self.bs, self.gen = block_size, L.generator(seed)
        self.kv, self.state = {}, {}
        self.outputs = up.load("vllm.v1.outputs")
        self.fed = {}  # rid -> tokens the model really consumed, for inspection

    def _past(self, st, n):
        import torch
        from transformers import DynamicCache

        if n == 0:
            return None
        cache = DynamicCache()
        blocks = [self.kv[b] for b in st.blocks[: -(-n // self.bs)]]
        for layer in range(len(blocks[0])):
            k = torch.cat([b[layer][0] for b in blocks], dim=1)[None, :, :n]
            v = torch.cat([b[layer][1] for b in blocks], dim=1)[None, :, :n]
            cache.update(k.clone(), v.clone(), layer)
        return cache

    def _store(self, st, cache, start, end):
        import torch

        for b in range(start // self.bs, (end - 1) // self.bs + 1):
            lo, hi = b * self.bs, min((b + 1) * self.bs, end)
            block = []
            for layer in cache.layers:
                k, v = layer.keys[0, :, lo:hi], layer.values[0, :, lo:hi]
                pad = self.bs - (hi - lo)
                block.append(tuple(torch.nn.functional.pad(x, (0, 0, 0, pad)).clone() for x in (k, v)))
            self.kv[st.blocks[b]] = block

    def execute(self, so):
        import numpy as np
        import torch

        for r in so.scheduled_new_reqs:
            self.state[r.req_id] = NS(tokens=list(r.prompt_token_ids), prompt=len(r.prompt_token_ids), blocks=list(r.block_ids[0]),
                                      computed=r.num_computed_tokens, params=r.sampling_params, lora=r.lora_request, rows=[])
        c = so.scheduled_cached_reqs
        for i, rid in enumerate(c.req_ids):
            st, new = self.state[rid], c.new_block_ids[i]
            if rid in c.resumed_req_ids:
                st.blocks, st.tokens = list(new[0]), list(c.all_token_ids[rid])
            elif new:
                st.blocks.extend(new[0])
            st.computed = c.num_computed_tokens[i]
        rids = self.order(so)
        sampled, tok_ids, lps, ranks, hidden, cu = [], [], [], [], {}, [0]
        for rid in rids:
            st, n = self.state[rid], so.num_scheduled_tokens[rid]
            draft = list(so.scheduled_spec_decode_tokens.get(rid, ()))
            start, end = st.computed, st.computed + n
            feed = st.tokens[start : end - len(draft)] + draft
            assert len(feed) == n
            model = self.weights(st.lora)
            res = model.model(input_ids=torch.tensor([feed]), past_key_values=self._past(st, start), use_cache=True)
            self._store(st, res.past_key_values, start, end)
            hidden[rid] = res.last_hidden_state[0]
            new = []
            if end - len(draft) == len(st.tokens):  # otherwise a prefill chunk that samples nothing
                logits = model.lm_head(hidden[rid][-len(draft) - 1 :]).float()
                for j, row in enumerate(logits):  # sample at every position, stop at the first draft mismatch
                    new.append(L.sample(row, self.gen, 1.0))
                    if j < len(draft) and new[-1] != draft[j]:
                        break
                st.tokens.extend(new)
            sampled.append(new)
            for tok, row in zip(new or [0], logits if new else torch.zeros(1, model.config.vocab_size)):
                lp = torch.log_softmax(row, -1)
                tok_ids.append([tok])
                lps.append([float(lp[tok])])
                ranks.append(int((lp > lp[tok]).sum()) + 1)
            cu.append(len(tok_ids))
        lists = self.outputs.LogprobsLists(np.array(tok_ids), np.array(lps, dtype=np.float32), np.array(ranks), cu)
        return self.outputs.ModelRunnerOutput(
            req_ids=rids, req_id_to_index={r: i for i, r in enumerate(rids)}, sampled_token_ids=sampled, logprobs=lists,
            prompt_logprobs_dict=self.prompt_logprobs(so, rids, hidden), pooler_output=[],
        )

    def order(self, so):
        return list(so.num_scheduled_tokens)

    def prompt_logprobs(self, so, rids, hidden):
        """prompt_logprobs of the requests whose prompt completed in this step (harness version)."""
        import torch

        done = {}
        for rid in rids:
            st = self.state[rid]
            if st.params.prompt_logprobs is None or st.computed >= st.prompt:
                continue
            st.rows.append(hidden[rid])
            if st.computed + so.num_scheduled_tokens[rid] >= st.prompt:
                rows = torch.log_softmax(self.weights(st.lora).lm_head(torch.cat(st.rows)).float(), -1)[: st.prompt - 1]
                target = torch.tensor(st.tokens[1 : st.prompt])[:, None]
                chosen = rows.gather(1, target)
                done[rid] = self.outputs.LogprobsTensors(target, chosen, (rows > chosen).sum(-1) + 1)
        return done

    min_confidence = 0.0

    def drafts(self, rids, k):
        """Greedy continuation by the same model; stops early at an unsure token, so the
        number of drafts varies from step to step as with n-gram lookup."""
        import torch

        out = []
        for rid in rids:
            st, toks = self.state[rid], []
            for _ in range(k):
                res = self.weights(st.lora)(input_ids=torch.tensor([st.tokens + toks]), use_cache=False)
                probs = res.logits[0, -1].float().softmax(-1)
                if float(probs.max()) < self.min_confidence:
                    break
                toks.append(int(probs.argmax()))
            out.append(toks)
        return out


class Engine:
    def __init__(self, up, weights, *, asynchronous=False, block_size=4, num_blocks=512, prefix_caching=False, max_batched=256, max_seqs=16, seed=0,
                 num_spec=0, runner=None):
        import torch

        self.up, self.asynchronous, self.block_size, self.prefix_caching = up, asynchronous, block_size, prefix_caching
        self.sp = up.load("vllm.sampling_params")
        self.rq = up.load("vllm.v1.request")
        self.ku = up.load("vllm.v1.core.kv_cache_utils")
        ki = up.load("vllm.v1.kv_cache_interface")
        self.iface = up.load("vllm.v1.core.sched.interface")
        if prefix_caching:
            self.ku.init_none_hash(up.load("vllm.utils.hashing").sha256)
        cls = (up.load("vllm.v1.core.sched.async_scheduler").AsyncScheduler if asynchronous
               else up.load("vllm.v1.core.sched.scheduler").Scheduler)
        cfg = NS(
            scheduler_config=NS(max_num_seqs=max_seqs, max_num_scheduled_tokens=None, max_num_batched_tokens=max_batched, policy="fcfs",
                                scheduler_reserve_full_isl=False, async_scheduling=asynchronous, long_prefill_token_threshold=0,
                                enable_chunked_prefill=True, disable_chunked_mm_input=False, watermark=0.0, max_num_active_seqs=None,
                                long_prefill_token_threshold_adaptive=False),
            cache_config=NS(num_gpu_blocks=num_blocks, enable_prefix_caching=prefix_caching, mamba_cache_mode="all", mamba_block_size=None,
                            block_size=block_size, enable_mamba_shared_prefix_checkpoint=False),
            parallel_config=NS(data_parallel_index=0, data_parallel_rank=0, decode_context_parallel_size=1, prefill_context_parallel_size=1, pipeline_parallel_size=1),
            observability_config=NS(kv_cache_metrics=False, enable_mfu_metrics=False, enable_logging_iteration_details=False,
                                    per_request_spec_decode_metrics=False),
            model_config=NS(is_encoder_decoder=False, max_model_len=1024, enable_return_routed_experts=False, uses_mrope=False,
                            is_diffusion=False, return_sampling_mask=False, supports_multimodal_inputs=False),
            lora_config=NS(max_loras=4), kv_events_config=None, kv_transfer_config=None, ec_transfer_config=None,
            speculative_config=NS(num_speculative_tokens=num_spec, use_eagle=lambda: False, uses_draft_model=lambda: False) if num_spec else None,
            use_v2_model_runner=False, is_mm_encoder_only=False, aux_output_config=NS(enabled=False), max_in_flight_tokens=None,
            ec_manager_config=NS(get_encoder_cache_manager_obj=lambda: None), max_concurrent_batches=2 if asynchronous else 1,
            num_lookahead_tokens=0, num_prefill_lookahead_tokens=0, num_speculative_tokens=0,
        )
        spec = ki.FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
        kv_cfg = ki.KVCacheConfig(num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=[ki.KVCacheGroupSpec(["layer"], spec)])
        self.sched = cls(vllm_config=cfg, kv_cache_config=kv_cfg, structured_output_manager=NS(should_advance=lambda r: False, accept_tokens=lambda *a, **k: True), block_size=block_size)
        self.runner, self.num_spec = (runner or Runner)(up, weights, block_size, seed), num_spec
        self.queue, self.out, self.procs, self.prompt_rows = deque(), {}, {}, {}
        self.proc_cls = up.load("vllm.v1.engine.logprobs").LogprobsProcessor
        self.cached = {}

    def add(self, rid, prompt, max_tokens, lora=None, **params):
        p = self.sp.SamplingParams(max_tokens=max_tokens, temperature=1.0, ignore_eos=True, logprobs=1, **params)
        hasher = self.ku.get_request_block_hasher(self.block_size, self.up.load("vllm.utils.hashing").sha256) if self.prefix_caching else None
        req = self.rq.Request(request_id=rid, prompt_token_ids=list(prompt), sampling_params=p, pooling_params=None, lora_request=lora, block_hasher=hasher)
        self.out[rid], self.prompt_rows[rid] = [], None
        self.procs[rid] = self.proc_cls(None, [], None, 0.0, 1, None)
        self.sched.add_request(req)

    def _update(self):
        so, mo = self.queue.pop()
        for eco in (o for outs in self.sched.update_from_output(so, mo).values() for o in outs.outputs):
            self.out[eco.request_id].extend(eco.new_token_ids)
            if eco.new_logprobs is not None:
                self.procs[eco.request_id]._update_sample_logprobs(eco.new_logprobs)
            if eco.new_prompt_logprobs_tensors is not None:
                self.prompt_rows[eco.request_id] = eco.new_prompt_logprobs_tensors
        if self.num_spec:  # EngineCore.post_step hands the next drafts to the scheduler
            rids = [r for r, new in zip(mo.req_ids, mo.sampled_token_ids) if new and r in self.sched.requests]
            self.sched.update_draft_token_ids(self.runner.outputs.DraftTokenIds(rids, self.runner.drafts(rids, self.num_spec)))

    def step(self):
        """EngineCore.step / step_with_batch_queue with at most one batch in flight."""
        depth = 2 if self.asynchronous else 1
        if self.sched.has_requests():
            so = self.sched.schedule()
            if so.total_num_scheduled_tokens:
                for r in so.scheduled_new_reqs:
                    self.cached[r.req_id] = r.num_computed_tokens
                self.queue.appendleft((so, self.runner.execute(so)))
                if len(self.queue) < depth:
                    return
        if self.queue:
            self._update()

    def drain(self):
        while self.queue:
            self._update()

    def run(self):
        while self.sched.has_unfinished_requests() or self.queue:
            self.step()

    def result(self, rid):
        lps = self.procs[rid].logprobs
        return self.out[rid], [d[t].logprob for d, t in zip(lps, self.out[rid])]
