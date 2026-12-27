"""slime #557, https://github.com/THUDM/slime/pull/557 (fix 4a1adb6, before 79fd101).

Upstream, run as is: FSDPTrainRayActor.compute_log_prob, gather_log_probs_packed, pack_sequences, unpack_sequences.
Before the fix the call passed the temperature positionally, into the unused `cu_seqlens` argument.
Harness: a tiny Qwen2 as `self.model`, a bfloat16 copy of it as the engine, sampling at temperature 0.7.
"""
from argparse import Namespace
from contextlib import contextmanager

from _common import *

FIX, BEFORE = "4a1adb6845d37a94eebed130088d0c17543b8aff", "79fd101bdeab28fffc4041a8e477e810685b386b"
T = 0.7


def trainer_scores(sha, model, prompts, responses, a):
    cpu_as_cuda()

    @contextmanager
    def timer(name):
        yield

    ns = {"torch": torch, "timer": timer}
    cut("slime", sha, "slime/backends/fsdp_utils/actor.py",
        ["gather_log_probs_packed", "FSDPTrainRayActor.compute_log_prob"], ns)
    stub("slime.utils")
    module_from("slime", sha, "slime/utils/seqlen_balancing.py", "slime.utils.seqlen_balancing")
    dp = module_from("slime", sha, "slime/backends/fsdp_utils/data_packing.py", "slime_data_packing")

    tokens = [p + r for p, r in zip(prompts, responses)]
    n = [len(r) for r in responses]
    packs = dp.pack_sequences(tokens, [[1] * m for m in n], [0.0] * len(n), [0.0] * len(n), n,
                              [[0.0] * m for m in n], [[0.0] * m for m in n], rollout_log_probs=a, num_packs=2)
    me = Namespace(model=model, weights={}, args=Namespace(rollout_temperature=T))
    ns["compute_log_prob"](me, "actor", packs)
    got = {}
    for pack in packs:
        for one in dp.unpack_sequences(pack):
            got[tuple(one["tokens"].tolist())] = one["log_probs"].tolist()
    return [got[tuple(t)] for t in tokens]


def main():
    model = tiny_hf(seed=11)
    engine = as_engine(model)
    prompts = make_prompts(11, [7, 12, 5, 9, 6], model.config.vocab_size)
    keys = [f"{i}" for i in range(5)]
    out = [generate(engine, p, n, T, seed=50 + i) for i, (p, n) in enumerate(zip(prompts, [18, 23, 11, 20, 15]))]
    responses, a = [o[0] for o in out], [o[1] for o in out]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, temperature=T, top_p=1.0, top_k=-1,
                notes="slime, FSDP backend. rollout_temperature 0.7, top_p 1.0, top_k -1. log_probs were computed by "
                      "the actor from the packed batch before the first optimizer step of this rollout. SGLang was "
                      "not asked to re-score the saved tokens.")
    cb, ca = (trainer_scores(s, model, prompts, responses, a) for s in (BEFORE, FIX))
    ref = [score(model, p, r, T) for p, r in zip(prompts, responses)]
    noise = gap(a, ca)
    finish("f01", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="slime-557", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
