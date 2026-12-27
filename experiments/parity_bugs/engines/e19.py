"""vLLM #42117: a token disappears when a drained engine resumes under async scheduling.

Upstream code executed (before b14be81c, after f34623bf): the whole scheduler side listed
in _sched.py. Harness: the model runner, and the RL style sequence pause (keep requests),
let in-flight steps finish, reset the prefix cache with reset_running_requests=True,
resume. Weights are not changed during the pause.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _lib as L
import _sched

ID = "e19"
SHAS = {"before": "b14be81c1f63b70668d26d65a377b6383fbca936", "after": "f34623bf3cac5b33451a761e802c9531e83d1c68"}


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=19)
    keys, lengths = [f"s{i}" for i in range(4)], (24, 6, 20, 28)
    prompts = L.random_prompts(np.random.default_rng(19), 4, 512)
    for variant, sha in SHAS.items():
        L.seed_everything(0)
        with torch.no_grad(), _sched.upstream(sha) as up:
            eng = _sched.Engine(up, lambda lora: engine, asynchronous=True, seed=19)
            for k, p, n in zip(keys, prompts, lengths):
                eng.add(k, p, n)
            for _ in range(11):
                eng.step()
            eng.sched.set_pause_state(eng.iface.PauseState.PAUSED_ALL)
            eng.drain()
            done = {k: len(eng.out[k]) for k in keys}
            assert eng.sched.reset_prefix_cache(reset_running_requests=True)
            eng.sched.set_pause_state(eng.iface.PauseState.UNPAUSED)
            eng.run()
            responses, A = map(list, zip(*(eng.result(k) for k in keys)))
            fed = {k: eng.runner.state[k].tokens[len(p):] for k, p in zip(keys, prompts)}
            loaded = list(up.loaded)
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        # a returned token is conditioned on the wrong context when the model consumed other tokens before it
        wrong = []
        for k, r in zip(keys, responses):
            hole = next((t for t in range(len(r)) if fed[k][t] != r[t]), len(r))
            wrong += [[k, t] for t in range(hole, len(r))]
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            notes="Engine: vLLM, logprobs=1, finish_reason=length for every sample. B from prompt_logprobs on the returned token ids.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "at_pause": done, "lens": [[len(a), len(r)] for a, r in zip(A, responses)]},
        )
        print(variant, "upstream files:", loaded)


if __name__ == "__main__":
    main(L.outdir_from_argv())
