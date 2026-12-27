"""vLLM #67782: on CPU a tied LM head keeps scoring with the previous weights after a reload.

Upstream code executed (before db7b1a98, after 4aec12a4): VocabParallelEmbedding,
ParallelLMHead and UnquantizedEmbeddingMethod, dispatch_cpu_unquantized_gemm,
AutoWeightsLoader, process_weights_after_loading / finalize_model_weights, and the whole
in-place reload path behind the `reload_weights` RPC (model_loader/reload/inplace.py,
lifecycle.py, layerwise.py, meta.py, ...). Harness: the transformer blocks (a tiny Qwen3
from transformers, tied embeddings), and the compiled `create_onednn_mm` / `onednn_mm`,
replaced by the same oneDNN operation through torch: pack the weight into a private copy,
multiply with the copy. The CPU is declared to have no AMX so that the dispatcher takes the
oneDNN branch on every machine, as it does for an LM head of real size.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["TORCHDYNAMO_DISABLE"] = "1"
import copy
import types
from unittest import mock

import _lib as L

ID = "e21"
SHAS = {"before": "db7b1a98f0744ac4ab047fe056e6e46d0325d02d", "after": "4aec12a47e9ae0b72fff7dd830fdf945d91c4bd3"}
ME = "vllm.model_executor."
REAL = [ME + m for m in (
    "utils", "custom_op", "layers.utils", "layers.vocab_parallel_embedding", "layers.quantization.base_config",
    "models.utils", "model_loader.utils", "model_loader.weight_utils", "model_loader.weight_tying",
    "model_loader.reload", "model_loader.reload.inplace", "model_loader.reload.lifecycle", "model_loader.reload.direct",
    "model_loader.reload.layerwise", "model_loader.reload.meta", "model_loader.reload.sanitize",
    "model_loader.reload.types", "model_loader.reload.utils",
)]


def fakes():
    import torch

    log = L.Quiet()
    platform = types.SimpleNamespace(
        is_cpu=lambda: True, is_cuda=lambda: False, is_rocm=lambda: False, is_xpu=lambda: False, is_zen_cpu=lambda: False,
        is_cuda_alike=lambda: False, get_cpu_architecture=lambda: "x86", simple_compile_backend="eager",
        use_sync_weight_loader=lambda: False,
    )
    arch = types.SimpleNamespace(X86="x86", ARM="arm", POWERPC="powerpc")

    def create_onednn_mm(weight, primitive_cache_size=128):  # weight: [K, N]
        return torch.ops.mkldnn._reorder_linear_weight(weight.t().contiguous())

    def onednn_mm(handler, x, bias):
        return torch.ops.mkldnn._linear_pointwise(x, handler, bias, "none", [], "")

    cpu_ops = types.SimpleNamespace(_supports_onednn=True, create_onednn_mm=create_onednn_mm, onednn_mm=onednn_mm)
    envs = {"VLLM_RELOAD_MODE": "auto", "VLLM_BATCH_INVARIANT": False}  # vLLM's defaults
    return {
        "vllm": {"_cpu_ops": cpu_ops, "envs": types.SimpleNamespace(**envs)},
        "vllm.envs": envs,
        "vllm.logger": {"init_logger": lambda name: log},
        "vllm.platforms": {"current_platform": platform, "CpuArchEnum": arch},
        "vllm.config": {"get_current_vllm_config_or_none": lambda: None},
        "vllm.distributed": {
            "get_tensor_model_parallel_rank": lambda: 0, "get_tensor_model_parallel_world_size": lambda: 1,
            "divide": lambda a, b: a // b,
        },
        # returns at once unless the device is an integrated GPU
        "vllm.utils.mem_utils": {"release_device_memory_under_pressure": lambda device: False},
    }


def engine_model(up, hf):
    """Module tree and load_weights as in vLLM's qwen3.py, around transformers' decoder layers."""
    import torch

    vpe = up.load(ME + "layers.vocab_parallel_embedding")
    loader = up.load(ME + "models.utils").AutoWeightsLoader

    class Qwen3ForCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            cfg = hf.config
            assert cfg.tie_word_embeddings
            self.model = copy.deepcopy(hf.model)
            self.model.set_attn_implementation("eager")
            self.model.embed_tokens = vpe.VocabParallelEmbedding(cfg.vocab_size, cfg.hidden_size, torch.bfloat16)
            self.lm_head = vpe.ParallelLMHead(cfg.vocab_size, cfg.hidden_size, params_dtype=torch.bfloat16)
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        def load_weights(self, weights):
            return loader(self).load_weights(weights)

        def forward(self, input_ids, past_key_values=None, use_cache=False):
            out = self.model(input_ids=input_ids, past_key_values=past_key_values, use_cache=use_cache)
            logits = self.lm_head.quant_method.apply(self.lm_head, out.last_hidden_state)
            return types.SimpleNamespace(logits=logits, past_key_values=out.past_key_values)

    return Qwen3ForCausalLM()


def checkpoint(model):
    """What save_pretrained writes: a tied LM head has no entry of its own."""
    return [(n, p.clone()) for n, p in model.named_parameters()]


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    v0 = L.tiny_model("qwen3", seed=21, dtype=torch.bfloat16, tie_word_embeddings=True, initializer_range=0.15)
    v1 = L.train(v0, steps=30, lr=2e-3, seed=21)
    trainer = copy.deepcopy(v1).float()
    keys = [f"s{i}" for i in range(4)]
    prompts, lengths = L.random_prompts(np.random.default_rng(21), 4, 512), (18, 22, 15, 20)
    cpu = torch.device("cpu")
    model_config = types.SimpleNamespace(word_embeddings_untied_by_checkpoint=False, quantization=None, model="policy")
    vllm_config = types.SimpleNamespace(
        model_config=model_config, lora_config=None, load_config=types.SimpleNamespace(device=None),
        device_config=types.SimpleNamespace(device=cpu),
    )

    for variant, sha in SHAS.items():
        with torch.no_grad(), mock.patch.object(torch.cpu, "_is_amx_tile_supported", lambda: False), \
                L.Upstream("vllm", sha, real=REAL, fakes=fakes()) as up:
            # real function; the model has none of vLLM's attention classes
            up.fakes[ME + "layers.attention"] = up.extract(
                "vllm/model_executor/layers/attention/__init__.py", ["is_deferred_attention_layer"],
                {"torch": torch, "AttentionLayerBase": type("A", (), {}), "MMEncoderAttention": type("B", (), {})})
            loading = up.load(ME + "model_loader.utils")
            reload = up.load(ME + "model_loader.reload")
            # server start with version 0: the order of initialize_model and load_model
            engine = engine_model(up, v0)
            reload.record_metadata_for_reloading(engine)
            engine.load_weights(iter(checkpoint(v0)))
            loading.process_weights_after_loading(engine, model_config, cpu)
            served = L.full_logits(engine, prompts[0])
            assert torch.allclose(served, L.full_logits(v0, prompts[0]), atol=0.2)
            # llm.collective_rpc("reload_weights", kwargs={"weights_iterator": ...}) with version 1
            up.load(ME + "model_loader.reload.inplace").reload_weights(
                vllm_config, engine, iter(checkpoint(v1)), None, True)
            assert engine.lm_head.weight is engine.model.embed_tokens.weight
            assert all(torch.equal(p, q) for (_, p), (_, q) in zip(checkpoint(engine), checkpoint(v1)))
            responses, A, _ = L.rollout(engine, prompts, lengths, L.generator(210))
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
            files = sorted(up.loaded)
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
        wrong = [] if variant == "after" else [[k, t] for k, r in zip(keys, responses) for t in range(len(r))]
        big = sum(abs(a - c) > 0.1 for x, y in zip(A, C) for a, c in zip(x, y))
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            rollout_revision="1", actor_revision="1",
            notes="Engine: vLLM on CPU, logprobs=1. Weights are sent with reload_weights after every trainer step.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "over_0.1": big, "tokens": sum(lengths),
                   "ab": L.max_gap(A, [[lp for lp, _ in B[k]] for k in keys])},
        )
        print(variant, "upstream files:", ", ".join(files))


if __name__ == "__main__":
    main(L.outdir_from_argv())
