"""Synthetic captures in the layouts of verl and slime. Numbers only, no trainer."""

import math
import random

from rewardcheck import parity

EVIDENCE = parity.Evidence(
    rollout_revision="17",
    actor_revision="17",
    source="frozen_recompute",
    inputs_matched=True,
    raw_t1_unfiltered=True,
)
GATE = parity.Gate(max_p99=0.15, max_tail_rate=0.05, ratio=2, min_tokens=64, min_prompts=1)


def scores(responses=16, tokens=80, seed=0, noise=0.01):
    """Engine and trainer scores of a healthy pair: mostly sure tokens, a few uncertain ones."""
    rng = random.Random(seed)
    a, c, ids, prompts = [], [], [], []
    for _ in range(responses):
        size = rng.randint(tokens // 2, tokens)
        row = [-rng.expovariate(20 if rng.random() < 0.7 else 0.7) for _ in range(size)]
        a.append(row)
        c.append([min(0.0, x + rng.gauss(0, noise * (0.3 + abs(x)))) for x in row])
        ids.append([rng.randrange(1000) for _ in range(size)])
        prompts.append([rng.randrange(1000) for _ in range(rng.randint(5, 60))])
    return a, c, ids, prompts


def mismatch(a, c, size=1.0, phase=0, every=3):
    """Score every few tokens with other weights: three move up, seven down, ratios average one."""
    up = 1.15 * size
    down = math.log((1 - 0.3 * math.exp(up)) / 0.7)
    a, c, n = [list(row) for row in a], [list(row) for row in c], phase
    for ours, theirs in zip(a, c, strict=True):
        for t in range(1, len(ours), every):
            noise = theirs[t] - ours[t]
            ours[t] = -2.0 - t % 89 / 100
            theirs[t] = ours[t] + noise + (up if n % 10 in (0, 3, 7) else down)
            n += 1
    return a, c


def trace(a, c, ids=None, prompts=None, **kwargs):
    kwargs.setdefault("evidence", EVIDENCE)
    return parity.from_arrays(rollout=a, actor=c, responses=ids, prompts=prompts, **kwargs)


def verl(a, c, ids, prompts, mask=None):
    """A padded DataProto payload: prompts on the left, responses on the right."""
    wide, long = max(map(len, prompts)), max(map(len, ids))
    mask = mask or [[1] * len(row) for row in ids]

    def right(rows, fill):
        return [[*row, *[fill] * (long - len(row))] for row in rows]

    left = [[0] * (wide - len(row)) + row for row in prompts]
    seen = [[0] * (wide - len(row)) + [1] * len(row) for row in prompts]
    present = right([[1] * len(row) for row in ids], 0)
    return {
        "prompts": left,
        "responses": right(ids, 0),
        "attention_mask": [x + y for x, y in zip(seen, present, strict=True)],
        "response_mask": right(mask, 0),
        "rollout_log_probs": right(a, 0.0),
        "old_log_probs": right(c, 0.0),
    }


def slime(a, c, ids, prompts, mask=None, order=None, steps=1):
    """The two dumps of --dump-details, train samples in the order the ranks gathered them."""
    mask = mask or [[1] * len(row) for row in ids]
    rollout = [
        {
            "index": 100 + i,
            "tokens": [*prompts[i], *ids[i]],
            "response_length": len(ids[i]),
            "rollout_log_probs": a[i],
            "loss_mask": mask[i],
            "weight_versions": ["17"],
        }
        for i in range(len(a))
    ]
    order = list(range(len(a))) if order is None else order
    train = [
        {
            "tokens": rollout[i]["tokens"],
            "response_lengths": len(ids[i]),
            "loss_masks": mask[i],
            "log_probs": c[i],
            "rollout_log_probs": a[i],
            "sample_index": 100 + i,
            "rollout_position": i,
        }
        for i in order
    ]
    shards = [{"num_microbatches": [2] * steps}]
    return (
        {"rollout_id": 0, "samples": rollout},
        {"format_version": 2, "rollout_id": 0, "samples": train, "dp_shards": shards},
    )
