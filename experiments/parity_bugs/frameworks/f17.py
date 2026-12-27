"""verl #4708, https://github.com/verl-project/verl/pull/4708 (fix c790552, before 04a8490).

Upstream, run as is: MegatronPPOActor.compute_log_prob, imported from the real module with megatron-core. Before the fix
it left the model in whatever mode the last update had put it, so dropout layers were active while scoring.
Harness: forward_backward_batch, which on a cluster runs Megatron's pipeline, is replaced by a plain forward of a tiny
Qwen2 with a peft LoRA (lora_dropout 0.1) that is still in train mode after its last optimizer step. The bfloat16 engine
holds the merged weights.
"""
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "c790552988e656d58e45950a818fd368a1ee1758", "04a84906dc3f2552cf9f7a14a55c9763a92cf8dd"


def lora_actor():
    from peft import LoraConfig, get_peft_model

    model = tiny_hf(seed=171)
    torch.manual_seed(171)
    peft = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.1,
                                            target_modules=["q_proj", "v_proj", "o_proj", "down_proj"]))
    opt = torch.optim.Adam([p for p in peft.parameters() if p.requires_grad], lr=0.01)
    g = torch.Generator().manual_seed(172)
    for _ in range(6):
        ids = torch.randint(3, 320, (4, 24), generator=g)
        peft(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        opt.step()
        opt.zero_grad()
    return peft


def trainer_scores(sha, prompts, responses):
    megatron()
    import_verl(sha, "openai")
    from megatron.core.transformer.transformer_config import TransformerConfig
    from tensordict import TensorDict

    from verl import DataProto
    from verl.workers.actor.megatron_actor import MegatronPPOActor

    peft = lora_actor().train()
    torch.manual_seed(173)

    def forward_backward_batch(data, forward_only, post_process_fn, micro_batch_size, **_):
        outs = []
        for b in data.batch.split(micro_batch_size):
            logits = peft(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                          position_ids=b["position_ids"], use_cache=False).logits
            label = torch.roll(b["input_ids"], -1, 1)[..., None]
            outs.append(post_process_fn({"log_probs": torch.log_softmax(logits, -1).gather(-1, label)[..., 0]}, b))
        return {"output": outs}

    class Config(dict):
        __getattr__ = dict.__getitem__

    actor = object.__new__(MegatronPPOActor)
    actor.actor_module, actor.enable_routing_replay = torch.nn.ModuleList([peft]), False
    actor.config = Config(recompute_old_log_prob=True)
    actor.tf_config = TransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4)
    actor.forward_backward_batch = forward_backward_batch
    data = DataProto(batch=TensorDict(verl_batch(prompts, responses), len(prompts)), meta_info={"micro_batch_size": 3})
    log_probs = actor.compute_log_prob(data, calculate_entropy=False)[0]
    assert peft.training
    return unpad_rows(log_probs, responses)


def main():
    merged = lora_actor().eval().merge_and_unload()
    engine = as_engine(merged)
    prompts = make_prompts(171, [9, 7, 12, 6, 8, 10], 320)
    keys = [f"uid-{i}" for i in range(6)]
    out = [generate(engine, p, n, seed=1700 + i) for i, (p, n) in enumerate(zip(prompts, [17, 24, 20, 28, 15, 22]))]
    responses, a = [o[0] for o in out], [o[1] for o in out]
    cb, ca = (trainer_scores(s, prompts, responses) for s in (BEFORE, FIX))
    ref = [score(merged, p, r) for p, r in zip(prompts, responses)]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, prefill=prefill(engine, prompts, responses, keys),
                notes="verl, Megatron backend, LoRA actor (rank 8, dropout 0.1), weights merged before each push to the "
                      "server. old_log_probs come from the actor's compute_log_prob before the update of this step. "
                      "The server re-scored the saved token ids afterwards.")
    noise = gap(a, ca)
    finish("f17", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="verl-4708", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
