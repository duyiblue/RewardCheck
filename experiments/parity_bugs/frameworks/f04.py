"""verl #6345 / issue #6278, https://github.com/verl-project/verl/pull/6345 (fix baccd33, before 50c36ba).

Upstream, run as is: left_right_2_no_padding, FSDPEngineWithLMHead.forward_step (prepare_model_inputs and
prepare_model_outputs with use_remove_padding=False), logprobs_from_logits, no_padding_2_padding. Before the fix the
attention mask of the whole sequence was built from the response-only loss mask.
Harness: a tiny Qwen2 as `engine.module`, a bfloat16 copy of it as the rollout engine.
"""
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "baccd33a0125735b497290e11beb28b1a13bd6ad", "50c36ba5f7aa47776d011c47ce2d1ba8bc10db06"


def trainer_scores(sha, model, prompts, responses):
    cpu_as_cuda()
    import_verl(sha)
    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

    engine = object.__new__(FSDPEngineWithLMHead)
    engine.module, engine.use_ulysses_sp, engine._autocast_dtype = model, False, torch.float32
    engine.engine_config = SimpleNamespace(entropy_checkpointing=False)
    data = left_right_2_no_padding(TensorDict(verl_batch(prompts, responses), batch_size=len(prompts)))
    tu.assign_non_tensor(data, use_remove_padding=False, use_fused_kernels=False, calculate_entropy=False,
                         temperature=1.0, pad_token_id=2)
    with torch.no_grad():
        _, output = engine.forward_step(data, loss_function=None, forward_only=True)
    return unpad_rows(no_padding_2_padding(output["model_output"]["log_probs"], data), responses)


def main():
    model = tiny_hf(seed=31)
    engine = as_engine(model)
    prompts = make_prompts(31, [14, 6, 10, 8, 5], model.config.vocab_size)
    keys = [f"uid-{i}" for i in range(5)]
    out = [generate(engine, p, n, seed=310 + i) for i, (p, n) in enumerate(zip(prompts, [9, 24, 16, 20, 13]))]
    responses, a = [o[0] for o in out], [o[1] for o in out]
    cb, ca = (trainer_scores(s, model, prompts, responses) for s in (BEFORE, FIX))
    ref = [score(model, p, r) for p, r in zip(prompts, responses)]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, prefill=prefill(engine, prompts, responses, keys),
                notes="verl, FSDP engine, model engine path. use_remove_padding=False, one micro-batch of five "
                      "samples. old_log_probs come from the actor's compute_log_prob before the update of this step. "
                      "The server re-scored the saved token ids afterwards.")
    noise = gap(a, ca)
    finish("f04", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="verl-6345", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
