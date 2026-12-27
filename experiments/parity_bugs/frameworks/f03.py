"""verl #6268 / issue #6068, https://github.com/verl-project/verl/pull/6268 (fix 575d5a8, before 825c270).

Upstream, run as is in 2 gloo processes: left_right_2_no_padding, FSDPEngineWithLMHead.forward_step (with
prepare_model_inputs and prepare_model_outputs), dense_common.forward_with_torch_backend, FusedLinearForPPO, the
Ulysses pad/slice/gather helpers, no_padding_2_padding. Before the fix the fused forward rolled the labels inside
each sequence-parallel shard.
Harness: a tiny Qwen2 body. Ulysses attention needs flash-attn on a GPU, so the body gathers the shards' inputs, runs
the full sequence and returns this rank's slice of the hidden states, which is what Ulysses computes.
"""
import tempfile
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "575d5a8ab5f6a5a4e34d89bafafa23bb8e52c064", "825c2700c05b9722fd82bbd9966377c7a1424720"
SP = 2


def worker(rank, sha, init, micro, out):
    import torch.distributed as dist

    cpu_as_cuda()
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=SP)
    import_verl(sha)
    from tensordict import TensorDict

    import verl.models.transformers.dense_common as dc
    import verl.utils.ulysses as uly
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
    from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

    uly.set_ulysses_sequence_parallel_group(dist.group.WORLD)
    model = policy()
    body = model.model.forward

    class Out(SimpleNamespace):
        def __getitem__(self, i):
            return self.last_hidden_state if i == 0 else None

    def ulysses_body(input_ids=None, position_ids=None, **_):
        full = [uly.gather_outputs_and_unpad(x, gather_dim=1) for x in (input_ids, position_ids)]
        h = body(input_ids=full[0], position_ids=full[1], use_cache=False).last_hidden_state
        return Out(last_hidden_state=uly.slice_input_tensor(h, dim=1, padding=False), past_key_values=None,
                   hidden_states=None, attentions=None)

    model.model.forward = ulysses_body
    model.forward = types.MethodType(dc.forward_with_torch_backend, model)

    engine = object.__new__(FSDPEngineWithLMHead)
    engine.module, engine.use_ulysses_sp, engine.ulysses_sequence_parallel_size = model, True, SP
    engine._autocast_dtype, engine.engine_config = torch.float32, SimpleNamespace(entropy_checkpointing=False)

    rows = []
    for prompts, responses in micro:
        data = TensorDict(verl_batch(prompts, responses), batch_size=len(prompts))
        data = left_right_2_no_padding(data)
        tu.assign_non_tensor(data, use_remove_padding=True, use_fused_kernels=True, calculate_entropy=False,
                             temperature=1.0)
        with torch.no_grad():
            _, output = engine.forward_step(data, loss_function=None, forward_only=True)
        rows += unpad_rows(no_padding_2_padding(output["model_output"]["log_probs"], data), responses)
    if rank == 0:
        with open(out, "w") as f:
            json.dump(rows, f)
    dist.destroy_process_group()


def policy():
    return tiny_hf(seed=23)


def trainer_scores(sha, micro):
    import multiprocessing as mp

    with tempfile.TemporaryDirectory() as d:
        ctx = mp.get_context("fork")
        ps = [ctx.Process(target=worker, args=(r, sha, f"file://{d}/init", micro, f"{d}/out.json")) for r in range(SP)]
        [p.start() for p in ps]
        [p.join(50) for p in ps]
        assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
        with open(f"{d}/out.json") as f:
            return json.load(f)


def main():
    model = policy()
    engine = as_engine(model)
    prompts = make_prompts(23, [9, 6, 11, 8, 7, 10], model.config.vocab_size)
    keys = [f"uid-{i}" for i in range(6)]
    out = [generate(engine, p, n, seed=230 + i) for i, (p, n) in enumerate(zip(prompts, [14, 25, 19, 16, 28, 21]))]
    responses, a = [o[0] for o in out], [o[1] for o in out]
    micro = [(prompts[:3], responses[:3]), (prompts[3:], responses[3:])]
    cb, ca = trainer_scores(BEFORE, micro), trainer_scores(FIX, micro)
    ref = [score(model, p, r) for p, r in zip(prompts, responses)]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, prefill=prefill(engine, prompts, responses, keys),
                notes="verl, FSDP engine. use_remove_padding=True, use_fused_kernels=True, "
                      "ulysses_sequence_parallel_size=2, three samples per micro-batch in the order listed. "
                      "old_log_probs come from the actor's compute_log_prob before the update of this step. The "
                      "server re-scored the saved token ids afterwards.")
    noise = gap(a, ca)
    finish("f03", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="verl-6268", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
