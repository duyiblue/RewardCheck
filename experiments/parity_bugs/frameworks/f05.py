"""verl #7014 / issue #6782, https://github.com/verl-project/verl/pull/7014 (fix 6e3c39d, before d45a68d).

Upstream, run as is: apply_fsdp2, FSDPEngine.get_per_tensor_param (lora.merge=True), merged_lora_context and its
backup, merge and restore helpers, normalize_peft_param_name, convert_weight_keys. Before the fix the state dict built inside
merged_lora_context was handed out as a lazy generator and read after the context had restored the base weights.
Harness: a tiny Qwen2 with a peft LoRA on a one-process gloo mesh; three Adam steps on the adapter;
an "engine" that copies whatever get_per_tensor_param yields into its own model and then samples.
"""
import tempfile
from types import SimpleNamespace

from _common import *

FIX = "6e3c39d610c9537a6e03726ec1dd58029b1e3313"
BEFORE = "d45a68d588b46c1f308f21f93fce0708ad25b7b0"


def actor():
    """Base model + LoRA after three optimizer steps on random tokens."""
    from peft import LoraConfig, get_peft_model

    model = tiny_hf(seed=41)
    torch.manual_seed(41)
    peft = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                            target_modules=["q_proj", "v_proj", "o_proj", "down_proj"]))
    params = [p for p in peft.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=0.003)
    g = torch.Generator().manual_seed(7)
    for _ in range(3):
        ids = torch.randint(3, model.config.vocab_size, (4, 24), generator=g)
        peft(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        opt.step()
        opt.zero_grad()
    return peft.eval()


def synced_engine(sha, peft):
    """Weights as they arrive in the rollout engine."""
    cpu_as_cuda()
    import_verl(sha)
    import torch.distributed as dist

    from verl.utils.fsdp_utils import apply_fsdp2
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    apply_fsdp2(peft, dict(mesh=dist.init_device_mesh("cpu", (1,)), reshard_after_forward=False), {})
    engine = object.__new__(FSDPEngine)
    engine.module = peft
    engine.model_config = SimpleNamespace(lora={"merge": True})
    engine._uses_fsdp2_cpu_offload_policy = engine._is_offload_param = engine._qat_enabled = False
    weights, _ = engine.get_per_tensor_param(layered_summon=False, base_sync_done=True)

    served = as_engine(tiny_hf(seed=41))
    slots, seen = dict(served.named_parameters()), set()
    with torch.no_grad():
        for name, tensor in weights:
            slots[name].copy_(tensor)
            seen.add(name)
    assert seen == set(slots), sorted(set(slots) ^ seen)[:5]
    return served, engine.module


def main():
    import torch.distributed as dist

    keys, sizes = [f"uid-{i}" for i in range(5)], [17, 22, 14, 19, 16]
    recs, info = {}, {}
    with tempfile.TemporaryDirectory() as d:
        dist.init_process_group("gloo", init_method=f"file://{d}/init", rank=0, world_size=1)
        for tag, sha in (("before", BEFORE), ("after", FIX)):
            served, trainer = synced_engine(sha, actor())
            prompts = make_prompts(41, [8, 6, 11, 7, 9], 320)
            out = [generate(served, p, n, seed=410 + i) for i, (p, n) in enumerate(zip(prompts, sizes))]
            responses, a = [o[0] for o in out], [o[1] for o in out]
            c = [score(trainer, p, r) for p, r in zip(prompts, responses)]
            recs[tag] = record(
                keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, old_log_probs=c, prefill=prefill(served, prompts, responses, keys),
                rollout_revision="3", actor_revision="3",
                notes="verl, FSDP engine with a LoRA actor and lora.merge=True. Weights were pushed to the server at "
                      "global step 3 and the server reports global_steps=3 for every sample. old_log_probs come from "
                      "the actor before the next update.")
            info[tag] = (a, c, served)
        dist.destroy_process_group()
    noise = gap(*info["after"][:2])
    a, c, _ = info["before"]
    old = recs["before"]
    right = [score(info["after"][2], p, r) for p, r in zip(old["prompts"], old["responses"])]  # the engine, synced
    finish("f05", recs["before"], recs["after"],
           dict(catalogue_id="verl-7014", side="A", noise=noise, diff_before=gap(a, c), diff_after=noise,
                positions=wrong(keys, a, right, noise)))


if __name__ == "__main__":
    main()
