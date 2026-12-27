"""verl #6046, https://github.com/verl-project/verl/pull/6046 (fix bcb6386, before f512e11).

Upstream, run as is: the same path as f10. The fix of #6029 kept only the last server call's expert ids. In fully
async training the weights may change between the calls, so the first part of the response got ids that did not produce
its logprobs. This fix keeps the first call's rows and appends the rows of the new tokens.
Harness: as f10, but every request is stopped once and the server moves from step 5 to step 6 in between. The step 6
weights are the step 5 weights plus a small random change. The trainer scores with step 6.
Both variants join two weight versions in one response, so a difference between A and C proves nothing here.
"""
from _common import *
from f10 import run

FIX, BEFORE = "bcb638649a50e58494a8ddd92085ad1174f674b8", "f512e11c0a66be04739e463725eb58a3363fe3aa"


def main():
    old = TinyMoE(seed=111)
    new, g = copy.deepcopy(old), torch.Generator().manual_seed(112)
    for p in new.parameters():
        p.add_(torch.randn(p.shape, generator=g) * p.std() * 0.02)
    e5, e6 = as_engine(old), as_engine(new)
    prompts = make_prompts(111, [10, 7, 12, 9, 6], new.vocab)
    keys = [f"uid-{i}" for i in range(5)]
    plan = [[24, 18], [12, 27], [30, 9], [17, 23], [21, 26]]
    before, after = (isolated(run, s, new, lambda left: (e5, 5) if left else (e6, 6), prompts, plan)
                     for s in (BEFORE, FIX))
    assert before["steps"] == after["steps"] == [[5] * 5, [6] * 5]
    base = dict(keys=keys, prompts=prompts, prefill=prefill(e6, prompts, after["responses"], keys),
                rollout_revision="5..6", actor_revision="6",
                notes="verl, fully async trainer with partial_rollout=True and router_replay.mode=R3, Megatron actor, "
                      "mixture-of-experts policy. Requests were stopped and resumed; min_global_steps is 5 and "
                      "max_global_steps is 6 for every sample. routes are the batch's routed_experts at the prompt "
                      "and response positions, [prompt + response - 1, layers, top-k]. old_log_probs come from the "
                      "actor's compute_log_prob at step 6 before its update. The server re-scored the saved token "
                      "ids at step 6.")
    recs = [record(**{k: v for k, v in x.items() if k != "steps"}, **base) for x in (before, after)]
    a = after["rollout_log_probs"]
    finish("f11", *recs, dict(catalogue_id="verl-6046", side="none", noise=None,
                              diff_before=gap(a, before["old_log_probs"]), diff_after=gap(a, after["old_log_probs"]),
                              positions=[], plan=plan,
                              routes_differ=[sum(x != y for x, y in zip(p, q))
                                             for p, q in zip(before["routes"], after["routes"])]))


if __name__ == "__main__":
    with torch.no_grad():
        main()
