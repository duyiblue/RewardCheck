"""AReaL #940: the trainer's own MoE layer multiplies the router score into the expert's input.

Upstream: the real `areal` package at 23f058ab (before) and 1fd9f949 (after): the Archon Qwen3Model with its MoE,
          router and expert modules, built from the Hugging Face config by Qwen3ModelArgs.from_hf_config and
          loaded through Qwen3StateDictAdapter.from_hf. Without CUDA it runs experts in a loop.
Harness:  the engine (the same weights in the Hugging Face Qwen3-MoE model), sampling, packing the sequences into
          one row with cu_seqlens as Archon expects, and an integer torch.histc (missing on CPU; it only counts
          tokens per expert). The engine runs in float32 here, unlike the other cases, because in bf16 the
          router sometimes picks other experts. Measured on this model with correct code, that moved 48 of 2460
          logprobs by more than 0.25 (up to 3.1); replaying the engine's experts removed all of them.
"""
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

from _common import *
from _package import use_areal

ARCHON = "areal.experimental.models.archon"
BEFORE = "23f058abc27102f2f3dd8584de308fd38ab66bdd"
AFTER = "1fd9f9499d5cfdd5c09e08d8d1a335f4890c1487"


def histc(tensor, bins, min, max, _original=torch.histc):
    """torch.histc has no integer kernel on CPU. Upstream uses it only to count tokens per expert."""
    if tensor.is_floating_point():
        return _original(tensor, bins, min, max)
    assert min == 0 and max in (bins, bins - 1)
    return torch.bincount(tensor.flatten(), minlength=bins)


def build():
    config = AutoConfig.for_model(
        "qwen3_moe", vocab_size=256, hidden_size=64, intermediate_size=128, moe_intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, head_dim=16, num_experts=8, num_experts_per_tok=2, norm_topk_prob=True, decoder_sparse_step=1, tie_word_embeddings=False,
        max_position_embeddings=512, rope_parameters={"rope_type": "default", "rope_theta": 1000000.0}, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    torch.manual_seed(120)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").float().eval()
    with torch.no_grad():
        for name, p in model.model.named_parameters():
            if p.ndim > 1:
                p.mul_(4.0)
        model.lm_head.weight.mul_(18.0)
    return model


def main():
    args = arguments()
    torch.histc = histc
    model = build()
    engine = copy.deepcopy(model)
    prompts = random_prompts(8, 256, seed=130)
    responses, A = generate(engine, prompts, 36, seed=20, stops=[36, 20, 31, 12, 25, 36, 17, 28])
    B, truth = score_all(engine, prompts, responses), score_all(model, prompts, responses)
    rows = [p + r for p, r in zip(prompts, responses)]
    bounds = torch.tensor([0] + [len(r) for r in rows]).cumsum(0)
    tokens = torch.tensor([t for r in rows for t in r])[None]
    positions = torch.tensor([i for r in rows for i in range(len(r))])[None]
    with tempfile.TemporaryDirectory() as folder:  # the ordinary on-disk checkpoint, one tensor per expert
        model.save_pretrained(folder)
        hf_state = {k: v for f in sorted(Path(folder).glob("*.safetensors")) for k, v in load_file(f).items()}
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        load = use_areal(sha, skip_init=("areal", ARCHON, ARCHON + ".qwen3", ARCHON + ".qwen2"))
        for name in ("areal.models.tree_attn", "areal.models.tree_attn.module_archon"):  # attn_type="tree" only
            sys.modules[name] = MagicMock()
        base = ARCHON + ".qwen3.model."
        net_args = load(base + "args").Qwen3ModelArgs.from_hf_config(model.config, attn_type=ATTN)
        net = load(base + "model").Qwen3Model(net_args)
        adapter = load(base + "state_dict_adapter").Qwen3StateDictAdapter(model.config)
        missing, unexpected = net.load_state_dict(adapter.from_hf(hf_state), strict=False)
        assert not unexpected and not [m for m in missing if "rope_cache" not in m and "tokens_per_expert" not in m and "expert_bias" not in m], (missing, unexpected)
        net.init_buffers("cpu")
        net.float().eval()
        with torch.no_grad():
            logits = net(tokens, positions, bounds, int(bounds.diff().max()))[0].float()
        logps = logits.log_softmax(-1)
        C = []
        for i, (p, r) in enumerate(zip(prompts, responses)):
            start = int(bounds[i]) + len(p) - 1
            C.append(logps[torch.arange(start, start + len(r)), torch.tensor(r)].tolist())
        keys = [f"s{i}" for i in range(8)]
        bad = variant == "before"
        finish(args, "t20", "areal-940", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses], rollout_log_probs=A, old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="v0", actor_revision="v0", source="frozen_recompute", temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous run, first iteration. Engine and trainer were loaded from the same checkpoint."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=truth,
            explanation=(
                "The trainer's MoE layer scaled each expert's input by the router score instead of its output. Experts are non-linear (SwiGLU), so with identical weights the trainer's forward is a different function and C is wrong almost everywhere."
                if bad else "Router scores are applied to the expert outputs, as in the engine. A, B and C agree to float32 rounding, because the engine runs in float32 in this case."))


ATTN = "sdpa"

if __name__ == "__main__":
    main()
