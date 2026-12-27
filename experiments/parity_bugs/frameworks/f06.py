"""Miles #645, https://github.com/radixark/miles/pull/645 (fix 3fcb6ab, before 5b59a52).

Upstream, run as is: replay_base.py (Replay, BaseReplayManager, routing_replay_manager), the Megatron actor's
_fill_replay_data, _register_replay_list_moe, slice_with_cp, DataIterator, get_batch, get_log_probs_and_entropy.
Before the fix a single -1 row in a micro-batch made the replayed top-k fall back to the trainer's own routing, and
the filler puts a -1 row after every sample.
Harness: a tiny MoE in plain torch whose routers call the upstream top-k; its bfloat16 copy is the engine.
"""
from argparse import Namespace

from _common import *

FIX, BEFORE = "3fcb6ab5a1e5ef74eae8c0452862549b6faf51b4", "5b59a5246a2eb1b0d944dda12b5c449ae44d2890"


def trainer_scores(sha, model, prompts, responses, routes, args):
    megatron()
    drop_modules("miles")
    stub("miles.backends.training_utils.parallel", ParallelState=object)
    stub("miles.utils")
    rb = module_from("miles", sha, "miles/utils/replay_base.py", "miles.utils.replay_base")
    ru = module_from("miles", sha, "miles/backends/megatron_utils/replay_utils.py", "miles_replay_utils")
    ppo = module_from("miles", sha, "miles/utils/ppo_utils.py", "miles.utils.ppo_utils")
    ns = {"torch": torch, "F": F, "Callable": __import__("collections.abc").abc.Callable,
          "calculate_log_probs_and_entropy": ppo.calculate_log_probs_and_entropy}
    tu = "miles/backends/training_utils/"
    cut("miles", sha, tu + "cp_utils.py", ["slice_with_cp", "get_logits_and_tokens_offset_with_cp"], ns)
    cut("miles", sha, tu + "data.py", ["DataIterator", "get_batch"], ns)
    cut("miles", sha, tu + "loss.py", ["get_responses", "get_log_probs_and_entropy"], ns)
    cut("miles", sha, "miles/backends/megatron_utils/actor.py", ["MegatronTrainRayActor._fill_replay_data"], ns)

    from megatron.core import mpu

    par = Namespace(cp_rank=0, cp_size=1, tp_rank=0, tp_size=1, tp_group=mpu.get_tensor_model_parallel_group())
    mgr = rb.routing_replay_manager
    mgr.enabled = True
    trainer = replay_model(model, lambda m: mgr.register_to_module(m, "routing_replay"),
                           mgr.get_topk_fn(lambda s, k: torch.topk(s, k, dim=1), return_probs=True))
    data = {"tokens": [torch.tensor(p + r) for p, r in zip(prompts, responses)],
            "total_lengths": [len(p) + len(r) for p, r in zip(prompts, responses)],
            "response_lengths": [len(r) for r in responses], "rollout_routed_experts": list(routes),
            "loss_masks": [torch.ones(len(r), dtype=torch.int) for r in responses]}
    it, steps = ns["DataIterator"](data, micro_batch_size=args.micro_batch_size), len(prompts) // args.micro_batch_size
    actor = Namespace(args=args, parallel_state=par, model=[Namespace(module=Namespace(config=moe_config(model)))])
    ns["_fill_replay_data"](actor, [it], [steps], data, mgr.data_key, mgr.replays,
                            ru.get_register_replay_list_func(mgr), if_sp_region=mgr.if_sp_region)
    mgr.stage = "replay_forward"
    rows = []
    with torch.no_grad():
        for _ in range(steps):
            b = ns["get_batch"](it, ["tokens", "loss_masks", "total_lengths", "response_lengths"], par,
                                args.data_pad_size_multiplier, args.qkv_format)
            logits = packed_forward(trainer, b["tokens"], b["cu_seqlens"])
            rows += ns["get_log_probs_and_entropy"](
                logits, args=args, parallel_state=par, unconcat_tokens=b["unconcat_tokens"],
                total_lengths=b["total_lengths"], response_lengths=b["response_lengths"])["log_probs"]
    return [r.tolist() for r in rows]


def main():
    model = TinyMoE(seed=61, hidden=64, layers=6)
    engine = as_engine(model)
    prompts = make_prompts(61, [12, 7, 9, 15, 8, 11], model.vocab)
    keys = [f"{i}" for i in range(6)]
    out = [generate(engine, p, n, seed=610 + i, want_routes=True)
           for i, (p, n) in enumerate(zip(prompts, [48, 70, 55, 62, 41, 66]))]
    responses, a, routes = [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]
    args = Namespace(qkv_format="thd", data_pad_size_multiplier=64, sequence_parallel=False, rollout_temperature=1.0,
                     log_probs_chunk_size=-1, true_on_policy_mode=False, micro_batch_size=2)
    cb, ca = (trainer_scores(s, model, prompts, responses, routes, args) for s in (BEFORE, FIX))
    ref = [replayed(model, p, r, x) for p, r, x in zip(prompts, responses, routes)]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, prefill=prefill(engine, prompts, responses, keys),
                routes=[x.tolist() for x in routes],
                notes="Miles, Megatron backend, mixture-of-experts policy with --use-rollout-routing-replay. routes are "
                      "the rollout_routed_experts saved with each sample, [prompt + response - 1, layers, top-k]. "
                      "log_probs were computed by the actor before the first optimizer step of this rollout.")
    noise = gap(a, ca)
    finish("f06", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="miles-645", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
