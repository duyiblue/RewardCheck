"""slime #245, https://github.com/THUDM/slime/pull/245 (fix 9a291fc, before 5e41716).

Upstream, run as is: process_rollout_data and slice_log_prob_with_cp. The first turns the logprobs returned by the
server into the tensors the trainer uses. Before the fix it stored them as bfloat16 (8 significant bits).
Harness: a tiny Qwen2. Engine and trainer run the same fp32 weights here, so that what is left between them is the
storage format and not the engine's own precision. The Ray object store and the process group are stand-ins.
"""
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "9a291fca719e6c3fae1be93088b4fa79b774491a", "5e417162403bc8aa981b393272af4fdee8d52591"


def stored(sha, prompts, responses, a):
    """The rows of rollout_log_probs as the trainer holds them, and their dtype."""
    cpu_as_cuda()
    drop_modules("slime")
    cp = {"mpu": SimpleNamespace(get_context_parallel_world_size=lambda: 1)}
    cut("slime", sha, "slime/backends/megatron_utils/cp_utils.py", ["slice_log_prob_with_cp"], cp)
    stub("slime.backends.megatron_utils.cp_utils", slice_log_prob_with_cp=cp["slice_log_prob_with_cp"])
    ns = {"torch": torch, "ray": SimpleNamespace(get=lambda x: x), "Timer": lambda: SimpleNamespace(),
          "dist": SimpleNamespace(get_rank=lambda: 0, broadcast_object_list=lambda *_, **__: None)}
    cut("slime", sha, "slime/backends/utils/data.py", ["process_rollout_data"], ns)
    n = len(prompts)
    data = {"tokens": [p + r for p, r in zip(prompts, responses)], "response_lengths": [len(r) for r in responses],
            "rewards": [0.0] * n, "raw_reward": [0.0] * n, "truncated": [0] * n, "sample_indices": list(range(n)),
            "loss_masks": [[1] * len(r) for r in responses], "rollout_log_probs": a}
    out = ns["process_rollout_data"](SimpleNamespace(balance_data=False), SimpleNamespace(inner=data), 0, 1)
    rows = out["rollout_log_probs"]
    return [r.float().tolist() for r in rows], str(rows[0].dtype)


def main():
    model = tiny_hf(seed=21)
    prompts = make_prompts(21, [9, 7, 12, 6, 10], 320)
    keys = [f"{i}" for i in range(5)]
    out = [generate(model, p, n, seed=210 + i) for i, (p, n) in enumerate(zip(prompts, [26, 33, 19, 40, 28]))]
    responses, a = [o[0] for o in out], [o[1] for o in out]
    (ab, db), (aa, da) = (stored(s, prompts, responses, a) for s in (BEFORE, FIX))
    c = [score(model, p, r) for p, r in zip(prompts, responses)]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                old_log_probs=c, prefill=prefill(model, prompts, responses, keys),
                notes="slime, Megatron backend. rollout_log_probs are read from the tensors the trainer holds. Engine "
                      "and trainer both compute in fp32. log_probs were computed by the actor before the first "
                      "optimizer step of this rollout. The server re-scored the saved token ids afterwards.")
    noise = gap(aa, c)
    finish("f02", record(rollout_log_probs=ab, **base), record(rollout_log_probs=aa, **base),
           dict(catalogue_id="slime-245", side="A", noise=noise, diff_before=gap(ab, c), diff_after=noise,
                dtypes=[db, da], positions=wrong(keys, ab, a, noise)))


if __name__ == "__main__":
    main()
