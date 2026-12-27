"""Harness for the vLLM routed-expert cases (e18, e22). Nothing in this file is upstream code.

A tiny Qwen3-MoE from transformers whose expert choice, and the recording of that choice, run
through upstream's code for the given commit. The code changed place twice in January 2026:
  - up to 2f03035a  FusedMoE._select_experts looks the capturer up on every call,
  - up to 15f40b20  FusedMoE.__init__ installs a hook that FusedMoE.forward_impl calls,
  - since 13b842f2  GPUModelRunner._bind_routed_experts_capturer installs it in the router.
The start-up order is upstream's: first the layers (load_model), then the capturer
(initialize_kv_cache). Mine: a CPU version of the compiled kernel ops.topk_softmax, the
capture buffer on the CPU, and the moment of the EPLB rebalance.
"""
from __future__ import annotations

import ast
import contextlib
import types

import _lib as L
import _moe

NS = types.SimpleNamespace
MOE = "vllm.model_executor.layers.fused_moe"
LAYER, KERNEL = "vllm/model_executor/layers/fused_moe/layer.py", "vllm/model_executor/layers/fused_moe/fused_moe.py"
ROUTERS = [f"{MOE}.router.fused_topk_router", f"{MOE}.router.base_router", f"{MOE}.router.fused_moe_router"]
REAL = [f"{MOE}.routed_experts_capturer", f"{MOE}.config", "vllm.distributed.eplb.eplb_state",
        "vllm.distributed.eplb.policy.abstract", "vllm.distributed.eplb.policy.default"]
RANKS = 4


class FusedMoE(NS):
    """Attribute holder on which the upstream methods run."""


def topk_softmax(weights, ids, token_expert_indices, logits, renormalize):
    """CPU version of the compiled kernel vllm._custom_ops.topk_softmax."""
    import torch

    top, idx = torch.topk(torch.softmax(logits.float(), dim=-1), weights.shape[1], dim=-1)
    weights.copy_(top / top.sum(-1, keepdim=True) if renormalize else top)
    ids.copy_(idx)


def upstream(sha):
    platform = NS(is_cuda_alike=lambda: True, simple_compile_backend="eager")
    fakes = {
        "vllm.platforms": {"current_platform": platform},
        "vllm._custom_ops": {"topk_softmax": topk_softmax},
        "vllm._aiter_ops": {"rocm_aiter_ops": NS(is_fused_moe_enabled=lambda: False)},
        "vllm.forward_context": {"get_forward_context": lambda: NS(dp_metadata=None)},
        "vllm.distributed": {"get_tensor_model_parallel_rank": lambda: 0},
        f"{MOE}.layer": {"FusedMoE": FusedMoE},
    }
    old = "def _select_experts" in L.source("vllm", sha, LAYER)
    return L.Upstream("vllm", sha, real=REAL + ([] if old else ROUTERS), fakes=fakes)


class Engine:
    """physical expert slot p holds the weights of logical expert phys2log[layer][p]"""

    def __init__(self, up, model, eplb, max_tokens=64):
        import torch

        cfg, blocks = model.config, _moe.blocks(model)
        self.up, self.model, self.eplb = up, model, eplb
        self.n_layers, self.n_experts, self.top_k, self.renorm = len(blocks), cfg.num_experts, cfg.num_experts_per_tok, cfg.norm_topk_prob
        self.state = up.load("vllm.distributed.eplb.eplb_state")
        initial = self.state.EplbState.build_initial_global_physical_to_logical_map(self.n_experts, 0)
        self.phys2log = torch.tensor([initial] * self.n_layers)
        self.log2phys = self.phys2log.clone().unsqueeze(-1)
        self.replicas = torch.ones(self.n_layers, self.n_experts, dtype=torch.int64)
        self.load = torch.zeros(self.n_layers, self.n_experts, dtype=torch.int32)
        self.capture = up.load(f"{MOE}.routed_experts_capturer").RoutedExpertsCapturer
        self.source = L.source("vllm", up.sha, LAYER)
        self.files = [LAYER]
        # load_model
        build = self._layers_until_2f03035a if "def _select_experts" in self.source else self._layers
        layers = build(blocks)
        # initialize_kv_cache -> init_routed_experts_capturer
        self.capturer = self.capture.create()
        self.capturer._device_buffer = torch.zeros((max_tokens, self.n_layers, self.top_k), dtype=torch.int32)
        self.capturer.dp_rank = 0
        runner = "vllm/v1/worker/gpu_model_runner.py"
        if "def _bind_routed_experts_capturer" in L.source("vllm", up.sha, runner):
            ns = up.extract(runner, ["GPUModelRunner._bind_routed_experts_capturer"], {})
            ns["_bind_routed_experts_capturer"](NS(compilation_config=NS(static_forward_context=layers)), self.capturer)
            self.files.append(runner)

    def _layers_until_2f03035a(self, blocks):
        import torch

        kernel = {"torch": torch, "rocm_aiter_ops": self.up.fakes["vllm._aiter_ops"]["rocm_aiter_ops"], "ops": NS(topk_softmax=topk_softmax),
                  "current_platform": self.up.fakes["vllm.platforms"]["current_platform"]}
        names = ["vllm_topk_softmax", "dispatch_topk_func", "fused_topk", "fused_topk_bias", "eplb_map_to_physical_and_record"]
        self.up.extract(KERNEL, names, kernel)
        self.up.fakes[f"{MOE}.fused_moe"] = {n: kernel[n] for n in names}
        ns = {"torch": torch, "envs": NS(VLLM_MOE_ROUTING_SIMULATION_STRATEGY=""), "RoutedExpertsCapturer": self.capture,
              "eplb_map_to_physical_and_record": kernel["eplb_map_to_physical_and_record"]}
        self.up.extract(LAYER, ["FusedMoE._select_experts", "FusedMoE.set_eplb_state"], ns)
        self.files.append(KERNEL)
        layers = {}
        for i, block in enumerate(blocks):
            moe = FusedMoE(
                layer_id=i, enable_eplb=self.eplb, quant_method=NS(supports_eplb=True, topk_indices_dtype=None), use_grouped_topk=False,
                e_score_correction_bias=None, custom_routing_function=None, top_k=self.top_k, renormalize=self.renorm,
                vllm_config=NS(model_config=NS(enable_return_routed_experts=True)),
            )
            ns["set_eplb_state"](moe, i, self.load, self.log2phys, self.replicas)
            layers[f"layers.{i}.mlp"] = moe

            def apply(moe, x, logits, experts=self._experts(block, i)):
                weights, ids = ns["_select_experts"](moe, x, logits)
                return experts(moe, x, weights, ids)

            block.forward = self._forward(block, moe, apply)
        return layers

    def _layers(self, blocks):
        import torch

        router = self.up.load(f"{MOE}.router.fused_topk_router")
        ns = {"torch": torch, "nullcontext": contextlib.nullcontext, "get_forward_context": lambda: NS(dp_metadata=None)}
        self.up.extract(LAYER, ["FusedMoE.forward_impl"], ns)
        hook = None
        if "enable_return_routed_experts" in self.source:
            hook = L.extract_statements(self.source, "FusedMoE.__init__", lambda n, s: isinstance(n, ast.If) and "enable_return_routed_experts" in s)
        layers = {}
        for i, block in enumerate(blocks):
            eplb = self.state.EplbLayerState(*((self.load[i], self.log2phys[i], self.replicas[i]) if self.eplb else ()))
            moe = FusedMoE(
                layer_id=i, shared_experts=None, gate=None, use_dp_chunking=False, dp_size=1, pcp_size=1,
                quant_method=NS(mk_owns_shared_expert=False, is_monolithic=False, supports_internal_mk=False, apply=self._experts(block, i)),
                ensure_moe_quant_config_init=lambda: None, ensure_dp_chunking_init=lambda: None, capture=None,
                _maybe_setup_shared_experts_stream=lambda *a: (False, None), vllm_config=NS(model_config=NS(enable_return_routed_experts=True)),
                router=router.FusedTopKRouter(self.top_k, self.n_experts, eplb, renormalize=self.renorm, enable_eplb=self.eplb),
            )
            if hook is not None:
                exec(hook, {"self": moe, "RoutedExpertsCapturer": self.capture})
            layers[f"layers.{i}.mlp"] = moe
            block.forward = self._forward(block, moe, ns["forward_impl"])
        return layers

    def _experts(self, block, i):
        def apply(layer, x, topk_weights, topk_ids):
            return block.experts(x, self.phys2log[i][topk_ids.long()], topk_weights.to(x.dtype))

        return apply

    @staticmethod
    def _forward(block, moe, forward_impl):
        def forward(hidden):
            flat = hidden.reshape(-1, hidden.shape[-1])
            return forward_impl(moe, flat, _moe.router_logits(block, flat)).reshape(hidden.shape)

        return forward

    def rows(self, n):
        """What save_captured_experts stores for the n tokens of this step; the next step starts with clear_buffer."""
        rows = self.capturer._device_buffer[:n].tolist()
        self.capturer.clear_buffer()
        return rows

    def rebalance(self):
        policy = self.up.load("vllm.distributed.eplb.policy.default").DefaultEplbPolicy
        new_phys2log, new_log2phys, new_count = policy.rebalance_experts(self.load, self.n_experts, 1, 1, RANKS, self.phys2log)
        self.phys2log.copy_(new_phys2log)
        self.log2phys.copy_(new_log2phys)
        self.replicas.copy_(new_count)


def generate(engine, prompts, lengths, start, gen, rebalance_at=None):
    """Requests join at step start[i]. Returns tokens, logprobs and the returned expert rows."""
    import torch

    n = len(prompts)
    toks, lps, rows, decs = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)], {}
    for step in range(max(s + m for s, m in zip(start, lengths))):
        if step == rebalance_at:
            engine.rebalance()
        for i in range(n):
            if step < start[i] or len(toks[i]) == lengths[i]:
                continue
            if step == start[i]:
                decs[i] = L.Decoder(engine.model, prompts[i])
                rows[i] += engine.rows(len(prompts[i]))
            else:
                decs[i].step(toks[i][-1])
                rows[i] += engine.rows(1)
            tok = L.sample(decs[i].logits, gen)
            toks[i].append(tok)
            lps[i].append(float(torch.log_softmax(decs[i].logits, -1)[tok]))
    return toks, lps, rows


def run(outdir, cid, shas, *, seed, lengths, start, eplb, rebalance_at, notes):
    """Both variants of one case. The fixed run returns the experts that really ran, so a
    response token is wrong in the old run if its replayed score differs between the runs."""
    import copy

    import numpy as np
    import torch

    L.seed_everything(0)
    base, trainer = L.engine_and_trainer("qwen3_moe", seed=seed)
    prompts = L.random_prompts(np.random.default_rng(seed), len(lengths), 512)
    keys, out, C, info = [f"s{i}" for i in range(len(lengths))], {}, {}, {}
    for variant, sha in shas.items():
        with torch.no_grad(), upstream(sha) as up:
            engine = Engine(up, copy.deepcopy(base), eplb)
            responses, A, rows = generate(engine, prompts, lengths, start, L.generator(seed), rebalance_at)
            B = {k: L.prefill_scores(engine.model, p, r) for k, p, r in zip(keys, prompts, responses)}
            info[variant] = f"{variant} upstream files: {', '.join([*up.loaded, *engine.files])} slots: {engine.phys2log.tolist()}"
        with torch.no_grad():
            C[variant] = [_moe.replayed_logprobs(trainer, p, r, w) for p, r, w in zip(prompts, responses, rows)]
        out[variant] = dict(keys=keys, prompts=prompts, responses=responses, A=A, C=C[variant], B=B, routes=rows, notes=notes)
    assert out["before"]["responses"] == out["after"]["responses"]
    wrong = _moe.changed(keys, C["before"], C["after"])
    for variant in shas:
        o = out[variant]
        big = sum(abs(a - c) > 0.1 for x, y in zip(o["A"], o["C"]) for a, c in zip(x, y))
        L.write_case(outdir, cid, variant, **o, truth={
            "positions": wrong if variant == "before" else [], "max_abs_diff": L.max_gap(o["A"], o["C"]), "over_0.1": big, "tokens": sum(lengths),
            "rows_wrong": [sum(a != b for a, b in zip(x, y)) for x, y in zip(o["routes"], out["after"]["routes"])]})
        print(info[variant])
