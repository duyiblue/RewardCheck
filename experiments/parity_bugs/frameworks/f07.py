"""Miles #3146, https://github.com/radixark/miles/pull/3146 (fix 074a78b, before c23dbfd).

Upstream, run as is: fill_replay_data, slice_with_cp, register_replay_list_moe, replay_base.py. Before the fix the
BSHD path flattened the saved expert ids sample by sample while Megatron's router consumes them position by position.
Harness: a tiny MoE in plain torch that flattens [S, B] like Megatron and calls the upstream top-k; right-padded
micro-batches of two; logprobs read with log_softmax; the bfloat16 copy is the engine.
"""
import inspect
from argparse import Namespace

from _common import *

FIX, BEFORE = "074a78b32e686bf9b6d3b72c906c4d6f5138e720", "c23dbfdfe20f4f9274d3a00b043e34240c069e7c"


def trainer_scores(sha, model, prompts, responses, routes, micro=2, multiple=16):
    megatron()
    drop_modules("miles")
    one = Namespace(rank=0, size=1)
    state = Namespace(cp=one, tp=one)
    stub("miles.backends.training_utils.parallel", get_parallel_state=lambda: state)
    stub("miles.utils")
    rb = module_from("miles", sha, "miles/utils/replay_base.py", "miles.utils.replay_base")
    ns = cut("miles", sha, "miles/backends/training_utils/data/context_parallel.py", ["slice_with_cp"],
             {"torch": torch, "F": F, "Callable": __import__("collections.abc").abc.Callable,
              "get_parallel_state": lambda: state})
    stub("miles.backends.training_utils.data.context_parallel", slice_with_cp=ns["slice_with_cp"])
    fill = module_from("miles", sha, "miles/backends/training_utils/replay/data.py", "miles_replay_data")
    moe = module_from("miles", sha, "miles/backends/megatron_utils/replay_utils.py", "miles_replay_utils")

    mgr = rb.routing_replay_manager
    mgr.enabled = True
    trainer = replay_model(model, lambda m: mgr.register_to_module(m, "routing_replay"),
                           mgr.get_topk_fn(lambda s, k: torch.topk(s, k, dim=1), return_probs=True))
    tokens = [torch.tensor(p + r) for p, r in zip(prompts, responses)]
    S = -(-max(map(len, tokens)) // multiple) * multiple
    data = {"tokens": tokens, "rollout_routed_experts": list(routes), "max_seq_lens": [S] * len(tokens)}

    class Batches:
        at = 0

        def reset(self):
            self.at = 0

        def get_next(self, keys):
            self.at += micro
            return {k: data[k][self.at - micro:self.at] for k in keys}

    kw = {"sequence_first": True} if "sequence_first" in inspect.signature(fill.fill_replay_data).parameters else {}
    fill.fill_replay_data(
        args=Namespace(qkv_format="bshd", allgather_cp=False, sequence_parallel=False),
        models=[Namespace(module=Namespace(config=moe_config(model)))], data_iterator=[Batches()],
        num_microbatches=[len(tokens) // micro], rollout_data=data, data_key=mgr.data_key, replay_list=mgr.replays,
        register_replay_list_func=moe.register_replay_list_moe, if_sp_region=mgr.if_sp_region,
        indices_are_token_positions=mgr.replay_indices_are_token_positions, **kw)
    mgr.stage = "replay_forward"
    rows = []
    for i in range(0, len(tokens), micro):
        batch = torch.stack([F.pad(t, (0, S - len(t))) for t in tokens[i:i + micro]])
        lp = torch.log_softmax(trainer(batch), -1)
        for row, p, r in zip(lp, prompts[i:i + micro], responses[i:i + micro]):
            rows.append([float(row[len(p) - 1 + j, t]) for j, t in enumerate(r)])
    return rows


def main():
    model = TinyMoE(seed=71)
    engine = as_engine(model)
    prompts = make_prompts(71, [10, 6, 13, 8], model.vocab)
    keys = [f"{i}" for i in range(4)]
    out = [generate(engine, p, n, seed=710 + i, want_routes=True)
           for i, (p, n) in enumerate(zip(prompts, [34, 52, 41, 47]))]
    responses, a, routes = [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]
    cb, ca = (trainer_scores(s, model, prompts, responses, routes) for s in (BEFORE, FIX))
    ref = [replayed(model, p, r, x) for p, r, x in zip(prompts, responses, routes)]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, prefill=prefill(engine, prompts, responses, keys),
                routes=[x.tolist() for x in routes],
                notes="Miles, Megatron backend, mixture-of-experts policy, --qkv-format bshd, micro-batches of two, "
                      "--use-rollout-routing-replay. routes are the rollout_routed_experts saved with each sample, "
                      "[prompt + response - 1, layers, top-k]. log_probs were computed by the actor before the first "
                      "optimizer step of this rollout.")
    noise = gap(a, ca)
    finish("f07", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="miles-3146", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    with torch.no_grad():
        main()
