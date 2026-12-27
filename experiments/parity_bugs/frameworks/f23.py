"""verl #9080 / issue #9063, https://github.com/verl-project/verl/pull/9080 (fix 86ffcab, before 33b54d4).

Upstream, run as is: apply_monkey_patch, FSDPEngine._build_model_optimizer (which decides whether the model gets the
sequence boundaries of a packed row) and FSDPEngineWithLMHead.forward_step with its input and output preparation. Before
the fix Qwen3.5 never received the boundaries, so the state of its linear-attention layers ran on from one packed
sample into the next.
Harness: a tiny random transformers Qwen3.5 text model, not wrapped in FSDP. Its float16 copy, unpacked, is the engine
(in bfloat16 this untrained linear attention rounds much worse than a trained model would).
"""
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "86ffcab9fd15a23542824acf9a230943382fccb3", "33b54d4359bd8e59d9c4b4f5a9b0286cdfbc1917"
PACKS = [[0, 1, 2], [3, 4, 5]]  # the micro-batches


def tiny_qwen35(seed, vocab=320, spread=2.6):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(vocab_size=vocab, hidden_size=48, intermediate_size=96, num_hidden_layers=4,
                            layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=4,
                            num_key_value_heads=2, head_dim=12, linear_conv_kernel_dim=4, linear_key_head_dim=12,
                            linear_value_head_dim=12, linear_num_key_heads=2, linear_num_value_heads=4,
                            initializer_range=0.1, tie_word_embeddings=False, attn_implementation="eager",
                            bos_token_id=0, eos_token_id=1, pad_token_id=2)
    cfg.use_cache = False
    model = Qwen3_5ForCausalLM(cfg).float().eval().requires_grad_(False)
    model.lm_head.weight.mul_(spread / model(input_ids=torch.randint(3, vocab, (4, 32))).logits.std())
    return model


def trainer_scores(sha, model, prompts, responses):
    cpu_as_cuda()
    one_process_group()
    import_verl(sha, "openai")
    from tensordict import TensorDict

    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.engine.fsdp.models.monkey_patch import apply_monkey_patch
    from verl.workers.engine.fsdp import transformer_impl
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead

    transformer_impl.get_device_name = lambda: "cpu"

    def build():
        apply_monkey_patch(model=model, ulysses_sp_size=1, use_remove_padding=True, use_fused_kernels=False)
        return model

    e = object.__new__(FSDPEngineWithLMHead)
    e.engine_config = SimpleNamespace(forward_only=True, batch_invariant=False)
    e.model_config = SimpleNamespace(use_fused_kernels=False)
    e.use_ulysses_sp, e.pad_to_length, e._is_lora, e.rank = False, False, False, 1
    e._autocast_dtype, e._build_module, e._build_fsdp_module = torch.float32, build, lambda m: m
    e._build_model_optimizer()
    rows = {}
    for pack in PACKS:
        seqs = [torch.tensor(prompts[i] + responses[i]) for i in pack]
        nested = lambda xs: torch.nested.as_nested_tensor(xs, layout=torch.jagged)  # noqa: E731
        td = TensorDict({"input_ids": nested(seqs), "position_ids": nested([torch.arange(len(s)) for s in seqs])},
                        batch_size=[len(pack)])
        tu.assign_non_tensor(td, use_remove_padding=True, temperature=1.0)
        with torch.no_grad():
            _, out = e.forward_step(td, None, True)
        for i, lp in zip(pack, out["model_output"]["log_probs"].unbind()):
            rows[i] = lp[len(prompts[i]) - 1:-1].tolist()
    return [rows[i] for i in range(len(prompts))], bool(e.pass_packed_cu_seqlens)


def main():
    model = tiny_qwen35(seed=231)
    engine = as_engine(model, torch.float16)
    prompts, keys = make_prompts(231, [7, 10, 6, 9, 5, 8], 320), [f"uid-{i}" for i in range(6)]
    out = [generate(engine, p, n, seed=2300 + i) for i, (p, n) in enumerate(zip(prompts, [21, 26, 18, 24, 30, 17]))]
    responses, a = [o[0] for o in out], [o[1] for o in out]
    ref = [score(model, p, r) for p, r in zip(prompts, responses)]
    (cb, fb), (ca, fa) = (isolated(trainer_scores, s, model, prompts, responses) for s in (BEFORE, FIX))
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, prefill=prefill(engine, prompts, responses, keys),
                notes="verl, FSDP backend, Qwen3.5 text model, use_remove_padding=True (samples of a micro-batch are "
                      "packed into one row). old_log_probs come from the actor's forward before the update of this "
                      "step. The server re-scored the saved token ids afterwards.")
    noise = gap(a, ca)
    finish("f23", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="verl-9080", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), boundaries_passed=[fb, fa], positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
