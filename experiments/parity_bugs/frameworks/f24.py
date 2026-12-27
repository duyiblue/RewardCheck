"""slime #2593, https://github.com/THUDM/slime/pull/2593 (fix 238f6a2, before e3b669f).

Upstream, run as is: SampleManager and run_megatron_dp_models_loop_worker of slime's Megatron scoring server. The old
manager handed results out in first-in-first-out order. When Ray restarted a loop that had already taken a request,
that request stayed at the head of the queue and every later answer went to the request before it.
Harness: a tiny Qwen2 answers compute_logp; the first loop attempt dies while its first request is in flight, as in the
upstream test; Ray's object store is a pass-through. slime itself uses this server for teacher logprobs. Here it holds
the policy's own frozen weights and its answers are reported as old_log_probs; that role is mine. Requests that never
got an answer (the first or the last one, depending on the variant) are left out of both files.
"""
from argparse import Namespace
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "238f6a2fc8d6cdf7b2636f47b8d5e0eed9e816cb", "e3b669fd1919b12e9c30749cbb11becfd6a271ce"


class LoopDied(Exception):
    pass


class Done(Exception):
    pass


def answers(sha, model, prompts, responses, keys):
    drop_modules("slime")
    checkout("slime", sha, "slime")
    from slime.backends.megatron_utils.server import megatron_server as ms

    manager = ms.SampleManager.__ray_metadata__.modified_class(Namespace(), None)
    manager.set_train_parallel_config({})
    for k, p, r in zip(keys, prompts, responses):
        manager.submit(p + r, request_id=k, response_length=len(r))

    def compute_logp(refs):
        data = refs[0].inner
        ids, n = data["tokens"][0], data["response_lengths"][0]
        return {"dp_rank": 0, "log_prob": score(model, ids[:-n], ids[-n:])}

    def run_attempt(dies):
        calls = {"idle": 0}

        def get_input_data(*a):
            got = manager.get_input_data(*a)
            calls["idle"] = 0 if got is not None else calls["idle"] + 1
            if calls["idle"] > 5:  # nothing queued and nothing left to collect
                raise Done
            return got

        def wait(refs, num_returns, timeout):
            if dies:
                raise LoopDied
            return refs, []

        same = lambda x: x  # noqa: E731
        ms.ray = SimpleNamespace(put=same, get=same, wait=wait)
        ms.time = SimpleNamespace(sleep=lambda s: None)
        handle = Remote(**{n: getattr(manager, n) for n in ("save_log_probs", "start_worker") if hasattr(manager, n)},
                        get_input_data=get_input_data)
        try:
            ms.run_megatron_dp_models_loop_worker._function(0, 1, handle, [Remote(compute_logp=compute_logp)])
        except (LoopDied, Done):
            pass

    run_attempt(dies=True)
    run_attempt(dies=False)
    got = {}
    for k in keys:
        try:
            result = manager.get_result(k)
        except RuntimeError:  # the fixed version reports the lost request
            result = None
        if result is not None:
            got[k] = result["log_probs"]
    return got


def main():
    model = tiny_hf(seed=241)
    engine = as_engine(model)
    prompts, keys = make_prompts(241, [9, 12, 7, 10, 8, 11, 6, 13], 320), [f"req-{i}" for i in range(8)]
    out = [generate(engine, p, 24, seed=2400 + i) for i, p in enumerate(prompts)]  # all cut at max_new_tokens 24
    responses, a = [o[0] for o in out], [o[1] for o in out]
    before, after = (answers(s, model, prompts, responses, keys) for s in (BEFORE, FIX))
    both = [i for i, k in enumerate(keys) if k in before and k in after]
    pick = lambda rows: [rows[i] for i in both]  # noqa: E731
    keys_, prompts_, responses_, a_ = pick(keys), pick(prompts), pick(responses), pick(a)
    cb, ca = [before[k] for k in keys_], [after[k] for k in keys_]
    ref = [score(model, p, r) for p, r in zip(prompts_, responses_)]
    base = dict(keys=keys_, prompts=prompts_, responses=responses_, response_mask=[[1] * len(r) for r in responses_],
                rollout_log_probs=a_, prefill=prefill(engine, prompts_, responses_, keys_),
                notes="slime. max_new_tokens 24. old_log_probs come from a standalone Megatron scoring server that "
                      "holds the same frozen checkpoint as the rollout server; rows are matched by request id. The "
                      "rollout server re-scored the saved token ids afterwards.")
    noise = gap(a_, ca)
    finish("f24", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="slime-2593", side="C", noise=noise, diff_before=gap(a_, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), unanswered=[[k for k in keys if k not in d] for d in (before, after)],
                positions=wrong(keys_, cb, ref, noise)))


if __name__ == "__main__":
    main()
