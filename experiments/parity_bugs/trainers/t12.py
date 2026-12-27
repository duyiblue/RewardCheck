"""TRL #8908: the fused LM head ignores the model's logit multiplier and scores padded vocabulary rows.

Upstream: the real `trl` package at 17993f1a (before) and ac4d8de8 (after). add_fused_lm_head patches the
          model; model(..., fused_lm_head=True) returns the per-token logprobs that GRPO stores as
          old_per_token_logps. Its plain-torch path runs on CPU.
Harness:  a tiny random Inkling text model from transformers (real architecture and config fields, as in
          the upstream test), the engine (the same model's own forward in bf16, unpadded vocabulary) and
          the batching. A model this small has nearly flat logits, so its LM head is scaled up.
"""
from transformers import AutoConfig, AutoModelForCausalLM

from _common import *
from _package import use_trl

BEFORE = "17993f1a4f46db8bbabc381d2911aa29e6898978"
AFTER = "ac4d8de895a5435b3ca39c9a4850bf518d1d3eae"


def build():
    config = AutoConfig.for_model(
        "inkling_text", vocab_size=288, unpadded_vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, head_dim=16, swa_num_attention_heads=4, swa_num_key_value_heads=4,
        swa_head_dim=16, moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=1,
        bos_token_id=1, eos_token_id=2, pad_token_id=0)
    torch.manual_seed(112)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").float().eval()
    with torch.no_grad():
        model.get_output_embeddings().weight.mul_(HEAD)
    return model


HEAD = 60.0


def main():
    args = arguments()
    model = build()
    engine = as_engine(model)
    prompts = random_prompts(8, 256, seed=113)
    responses, A = generate(engine, prompts, 32, seed=12)
    B, truth = score_all(engine, prompts, responses), score_all(model, prompts, responses)
    lefts, width = left_pad(prompts, 0)
    rights, length = right_pad(responses, 0)
    ids = torch.tensor([a + b for a, b in zip(lefts, rights)])
    att = torch.tensor([[int(j >= width - len(p)) for j in range(width + length)] for p in prompts])
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        utils = use_trl(sha)("trl.trainer.utils")
        trainer_model = copy.deepcopy(model)
        utils.add_fused_lm_head(trainer_model)
        labels = ids.masked_fill(att == 0, -100)
        labels[:, :-length] = -100
        with torch.no_grad():
            out = trainer_model(input_ids=ids, attention_mask=att, labels=labels, fused_lm_head=True)
        C = out.log_probs[:, -length:].tolist()
        keys = [f"g{i}" for i in range(8)]
        bad = variant == "before"
        finish(args, "t12", "trl-8908", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses], rollout_log_probs=A, old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="global_step-6", actor_revision="global_step-6",
            source="frozen_recompute", temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous run."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=truth,
            explanation=(
                f"The trainer's fused head skips the division of hidden states by logits_mup_width_multiplier ({model.config.logits_mup_width_multiplier}) and normalises over padded vocabulary rows, so C comes from a much sharper distribution."
                if bad else "The fused head applies the multiplier and scores only the real vocabulary. A, B and C agree up to bf16 noise."))


if __name__ == "__main__":
    main()
