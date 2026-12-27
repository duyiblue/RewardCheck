"""verl #5037, https://github.com/verl-project/verl/pull/5037 (fix 6b4a867, before aa50b90).

Upstream, run as is: apply_router_replay_patch on Megatron-Core's real TopKRouter, RouterReplay, set_router_replay_data,
preprocess_packed_seqs, postprocess_packed_seqs. The engine reports expert ids for all layers, dense ones included.
Before the fix the i-th router took row i of that tensor, so in a model whose first layer is dense every router
replayed the ids of the layer below it.
Harness: a tiny MoE in plain torch that sends its router scores through those TopKRouter objects; padding of the ids into
[batch, sequence, layers, k] as in verl's agent loop; logprobs read with log_softmax; the bfloat16 copy is the engine.
"""
from _common import *

FIX, BEFORE = "6b4a867ffad699e7f411adef563b9a691b21948b", "aa50b90b8c214500da92b6f00a9d82c49dec9eba"


def trainer_scores(sha, model, prompts, responses, routes):
    import_verl(sha)
    b = verl_batch(prompts, responses)
    ids, att, P = b["input_ids"], b["attention_mask"], b["prompts"].shape[1]
    experts = torch.zeros(*ids.shape, model.n_layers, model.k, dtype=torch.long)
    for i, (p, r) in enumerate(zip(prompts, routes)):
        experts[i, P - len(p):P - len(p) + len(r)] = r
    return verl_replay_scores(model, ids, att, experts, P, responses)


def main():
    model = TinyMoE(seed=91, layers=5, dense=(0,))
    engine = as_engine(model)
    prompts = make_prompts(91, [11, 8, 14, 9], model.vocab)
    keys = [f"uid-{i}" for i in range(4)]
    out = [generate(engine, p, n, seed=910 + i, want_routes=True)
           for i, (p, n) in enumerate(zip(prompts, [36, 45, 30, 41]))]
    responses, a, routes = [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]
    cb, ca = (isolated(trainer_scores, s, model, prompts, responses, routes) for s in (BEFORE, FIX))
    ref = [replayed(model, p, r, x) for p, r, x in zip(prompts, responses, routes)]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, prefill=prefill(engine, prompts, responses, keys),
                routes=[x.tolist() for x in routes],
                notes="verl, Megatron backend, router_replay.mode=R3, vLLM rollout. The policy has five layers, layer 0 "
                      "has no router (first_k_dense_replace=1). routes are the routed_experts returned by the server, "
                      "[prompt + response - 1, layers, top-k], zeros for layer 0. old_log_probs come from the actor's "
                      "compute_log_prob before the update of this step.")
    noise = gap(a, ca)
    finish("f09", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="verl-5037", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
