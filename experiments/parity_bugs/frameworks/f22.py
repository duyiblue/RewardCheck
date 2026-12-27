"""verl #4250, https://github.com/verl-project/verl/pull/4250 (fix 1017574, before b9bd00e).

Upstream, run as is, on two gloo ranks with megatron-core's own context-parallel groups:
MegatronEngineWithLMHead.forward_step, gptmodel_forward_no_padding, preprocess_packed_seqs_no_padding,
postprocess_packed_seqs_no_padding, vocab_parallel_log_probs_from_logits. The old code shifted the labels inside each
rank's own piece of the packed row, so the last label of a chunk was the first token of whatever chunk lay next to it on
that rank. The fix takes that label from the full sequence.
Harness: a tiny Qwen2, its bfloat16 copy as the engine. The model call returns each rank's share of the logits of an
ordinary forward (see ring_attention), because ring attention itself needs GPUs.
"""
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "10175743f8ff4e5f2356c37baea1ad36bb024bd1", "b9bd00efba253ea90072555c45692054cf703de2"


def one_rank(sha, model, prompts, responses):
    mpu = megatron(context_parallel=2)
    import_verl(sha, "openai", "mbridge")
    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.megatron.transformer_impl import MegatronEngineWithLMHead

    e = object.__new__(MegatronEngineWithLMHead)
    e.model_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen2ForCausalLM"]))
    seqs = [torch.tensor(p + r) for p, r in zip(prompts, responses)]
    nested = lambda xs: torch.nested.as_nested_tensor(xs, layout=torch.jagged)  # noqa: E731
    td = TensorDict({"input_ids": nested(seqs), "position_ids": nested([torch.arange(len(s)) for s in seqs]),
                     "loss_mask": nested([torch.ones(len(s)) for s in seqs])}, batch_size=[len(seqs)])
    tu.assign_non_tensor(td, temperature=1.0, use_fused_kernels=False, calculate_entropy=False)
    with torch.no_grad():
        out, _ = e.forward_step(iter([td]), ring_attention(model, mpu), lambda *_, **__: None)
    return [lp[len(p) - 1:-1].tolist() for p, lp in zip(prompts, out["log_probs"].unbind())]


def main():
    model = tiny_hf(seed=221)
    engine = as_engine(model)
    prompts, keys = make_prompts(221, [9, 6, 13, 8, 11, 7], 320), [f"uid-{i}" for i in range(6)]
    out = [generate(engine, p, n, seed=2200 + i) for i, (p, n) in enumerate(zip(prompts, [31, 46, 22, 37, 28, 52]))]
    responses, a = [o[0] for o in out], [o[1] for o in out]
    ref = [score(model, p, r) for p, r in zip(prompts, responses)]
    (cb, other), (ca, _) = (on_ranks(2, one_rank, s, model, prompts, responses) for s in (BEFORE, FIX))
    assert cb == other  # both ranks hold the gathered rows
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, prefill=prefill(engine, prompts, responses, keys),
                notes="verl, Megatron engine, context_parallel_size 2. old_log_probs come from the actor's forward "
                      "before the update of this step. The server re-scored the saved token ids afterwards.")
    noise = gap(a, ca)
    finish("f22", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="verl-4250", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
