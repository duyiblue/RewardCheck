"""slime #1052, https://github.com/THUDM/slime/pull/1052 (fix a93386e, before 2dffecc).

Upstream, run as is: MegatronTrainRayActor.fill_routing_replay, slice_with_cp, DataIterator, get_batch, routing_replay.py
(RoutingReplay, the replay-aware top-k, register_routing_replay), get_responses, get_log_probs_and_entropy,
calculate_log_probs_and_entropy. A sample has one row of expert ids fewer than it has tokens. Before the fix the rows of
the packed samples were joined without filling that gap, so sample k read its ids k rows too early.
Harness: a tiny MoE in plain torch whose routers call the upstream top-k; its bfloat16 copy is the engine.
"""
from argparse import Namespace

from _common import *

FIX, BEFORE = "a93386e5130c7bfbbcff3f5d4f255bd0f99b5570", "2dffecc08d26033e906147bcc8fe1350bac14654"


def trainer_scores(sha, model, prompts, responses, routes, args):
    mpu = megatron()
    from megatron.core.packed_seq_params import PackedSeqParams

    drop_modules("slime")
    os.environ.update(ENABLE_ROUTING_REPLAY="1", ROUTING_REPLAY_STAGE="fallthrough")
    stub("slime.utils")
    rr = module_from("slime", sha, "slime/utils/routing_replay.py", "slime.utils.routing_replay")
    ppo = module_from("slime", sha, "slime/utils/ppo_utils.py", "slime.utils.ppo_utils")
    cp = module_from("slime", sha, "slime/backends/megatron_utils/cp_utils.py", "slime_cp_utils")
    ns = {"torch": torch, "F": F, "mpu": mpu, "PackedSeqParams": PackedSeqParams, "slice_with_cp": cp.slice_with_cp,
          "calculate_log_probs_and_entropy": ppo.calculate_log_probs_and_entropy}
    mu = "slime/backends/megatron_utils/"
    cut("slime", sha, mu + "data.py", ["DataIterator", "get_batch"], ns)
    cut("slime", sha, mu + "loss.py", ["get_responses", "get_log_probs_and_entropy"], ns)
    cut("slime", sha, mu + "actor.py", ["MegatronTrainRayActor.fill_routing_replay"], ns)

    trainer = replay_model(model, rr.register_routing_replay,
                           rr.get_routing_replay_compute_topk(lambda s, k, **_: torch.topk(s, k, dim=1)))
    data = {"tokens": [torch.tensor(p + r) for p, r in zip(prompts, responses)],
            "total_lengths": [len(p) + len(r) for p, r in zip(prompts, responses)],
            "response_lengths": [len(r) for r in responses], "rollout_routed_experts": list(routes),
            "loss_masks": [torch.ones(len(r), dtype=torch.int) for r in responses]}
    it, steps = ns["DataIterator"](data, micro_batch_size=args.micro_batch_size), len(prompts) // args.micro_batch_size
    actor = Namespace(args=args, model=[Namespace(module=Namespace(config=moe_config(model)))])
    ns["fill_routing_replay"](actor, [it], [steps], data)
    os.environ["ROUTING_REPLAY_STAGE"] = "replay_forward"
    rows = []
    with torch.no_grad():
        for _ in range(steps):
            b = ns["get_batch"](it, ["tokens", "loss_masks", "total_lengths", "response_lengths"],
                                args.data_pad_size_multiplier)
            logits = packed_forward(trainer, b["tokens"], b["packed_seq_params"].cu_seqlens_q)
            rows += ns["get_log_probs_and_entropy"](
                logits, args=args, unconcat_tokens=b["unconcat_tokens"], total_lengths=b["total_lengths"],
                response_lengths=b["response_lengths"])["log_probs"]
    return [r.tolist() for r in rows]


def main():
    model = TinyMoE(seed=81)
    engine = as_engine(model)
    prompts = make_prompts(81, [9, 12, 7, 11, 8, 10, 6, 13], model.vocab)
    keys = [f"{i}" for i in range(8)]
    out = [generate(engine, p, n, seed=810 + i, want_routes=True)
           for i, (p, n) in enumerate(zip(prompts, [40, 52, 35, 44, 50, 38, 47, 42]))]
    responses, a, routes = [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]
    args = Namespace(num_experts=model.n_experts, data_pad_size_multiplier=128, sequence_parallel=False,
                     rollout_temperature=1.0, log_probs_chunk_size=-1, micro_batch_size=4)
    cb, ca = (trainer_scores(s, model, prompts, responses, routes, args) for s in (BEFORE, FIX))
    ref = [replayed(model, p, r, x) for p, r, x in zip(prompts, responses, routes)]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, prefill=prefill(engine, prompts, responses, keys),
                routes=[x.tolist() for x in routes],
                notes="slime, Megatron backend, mixture-of-experts policy with --use-rollout-routing-replay, four "
                      "samples packed per micro-batch in the order listed. routes are the rollout_routed_experts saved "
                      "with each sample, [prompt + response - 1, layers, top-k]. log_probs were computed by the actor "
                      "before the first optimizer step of this rollout.")
    noise = gap(a, ca)
    finish("f08", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="slime-1052", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
