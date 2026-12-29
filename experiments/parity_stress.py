"""Verdicts of the parity check on simulated scores, to count false alarms and misses.

    .venv-trl/bin/python -m experiments.parity_stress OUT.json    # about a minute, needs NumPy

Tokens are drawn from the engine's own distribution over 24 candidates. Both sides add small
noise to the logits, with rare bursts such as a routing flip causes. Every row counts verdicts
over seeded batches whose size varies from one long response to 128 short ones. The limits allow
64 tokens, a quarter of the default, to show what small batches do to healthy runs. Faults in very
few tokens are judged twice, with these limits and with limits from four healthy batches.
"""

import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rewardcheck import parity

# Batches of one and four responses are judged on purpose, so one prompt is enough here.
GATE = parity.Gate(max_p99=0.25, max_tail_rate=0.02, min_tokens=64, min_prompts=1)
SHAPES = [(1, 300), (4, 100), (8, 600), (32, 200), (64, 120), (128, 40)]  # responses, tokens
USUAL = SHAPES[3]
WIDTH = 24


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


@dataclass
class Batch:
    rng: np.random.Generator
    sizes: np.ndarray
    engine: np.ndarray  # logits before noise, one row per token
    trainer: np.ndarray
    drawn: float = 1.0  # temperature the tokens are drawn at
    stored: float = 1.0  # temperature the stored scores belong to
    top_p: float = 1.0
    edit: Callable[[list, list], None] = field(default=lambda a, c: None)

    @property
    def starts(self) -> np.ndarray:
        return np.r_[0, np.cumsum(self.sizes)[:-1]]

    def noise(self) -> np.ndarray:
        scale = np.where(self.rng.random(len(self.engine)) < 0.004, 0.6, 0.02)
        return self.rng.normal(size=self.engine.shape) * scale[:, None]

    def trace(self, revision: str | None, run_id: str | None = None) -> parity.Trace:
        z = self.engine + self.noise()
        draw, store = log_softmax(z / self.drawn), log_softmax(z / self.stored)
        if self.top_p < 1:
            order = np.argsort(-draw, -1)
            ranked = np.exp(np.take_along_axis(draw, order, -1))
            out = np.zeros(draw.shape, bool)
            np.put_along_axis(out, order, ranked.cumsum(-1) - ranked > self.top_p, -1)
            draw = store = log_softmax(np.where(out, -1e9, draw))
        ids = (draw + self.rng.gumbel(size=draw.shape)).argmax(-1)
        at = np.arange(len(ids)), ids
        a, c = store[at], log_softmax(self.trainer + self.noise())[at]
        rows = [[x.tolist() for x in np.split(v, self.starts[1:])] for v in (a, c, ids)]
        self.edit(rows[0], rows[1])
        prompts = [self.rng.integers(0, 99, self.rng.integers(5, 400)).tolist() for _ in self.sizes]
        evidence = parity.Evidence(
            revision,
            revision,
            "frozen_recompute",
            True,
            True,
            environment="simulated",
            run_id=run_id,
        )
        return parity.from_arrays(
            rollout=rows[0], actor=rows[1], responses=rows[2], prompts=prompts, evidence=evidence
        )


def batch(rng: np.random.Generator, shape: tuple[int, int]) -> Batch:
    responses, tokens = shape
    sizes = rng.integers(tokens // 2, tokens + 1, responses)
    count = int(sizes.sum())
    z = -np.sort(rng.exponential(1.2, (count, WIDTH)), -1)
    confident = rng.random(count) < 0.7
    z[:, 0] += np.where(confident, rng.uniform(4, 12, count), rng.exponential(1.0, count))
    return Batch(rng, sizes, z, z.copy())


def elsewhere(b: Batch, where: np.ndarray) -> None:
    """The trainer scores these tokens in another context."""
    b.trainer[where] = b.rng.permuted(b.engine[where], axis=-1)


def inside(b: Batch, tokens: int | None) -> None:
    i = b.rng.integers(len(b.sizes))
    start, end = b.starts[i] + b.sizes[i] // 2, b.starts[i] + b.sizes[i]
    elsewhere(b, np.arange(start, end if tokens is None else start + tokens))


def scattered(b: Batch, share: float) -> None:
    count = max(1, round(share * len(b.engine)))
    elsewhere(b, b.rng.choice(len(b.engine), count, replace=False))


def weights(b: Batch, size: float) -> None:
    b.trainer += b.rng.normal(0, size, b.trainer.shape)


def swap(a: list, c: list) -> None:
    def fit(row: list, size: int) -> list:
        return (row + [-0.7] * size)[:size]

    c[0], c[1] = fit(c[1], len(a[0])), fit(c[0], len(a[1]))


def shift(a: list, c: list) -> None:
    c[:] = [row[1:] + [-0.7] for row in c]


def first_record(b: Batch) -> None:
    def edit(a: list, c: list) -> None:
        for row in a:
            row[0] = math.log(b.rng.random() * 0.5)

    b.edit = edit


def put(**values: Any) -> Callable[[Batch], None]:
    return lambda b: [setattr(b, name, value) for name, value in values.items()] and None


FAULTS: dict[str, Callable[[Batch], None]] = {
    "first token of every response": lambda b: elsewhere(b, b.starts),
    "first token of every fourth response": lambda b: elsewhere(b, b.starts[::4]),
    "last token of every response": lambda b: elsewhere(b, b.starts + b.sizes - 1),
    "half of one response": lambda b: inside(b, None),
    "10 tokens of one response": lambda b: inside(b, 10),
    "engine stores a wrong first score": first_record,
    "two rows swapped": put(edit=swap),
    "scores one token late": put(edit=shift),
    "other weights, logits off by 0.4": lambda b: weights(b, 0.4),
    "other weights, logits off by 0.12": lambda b: weights(b, 0.12),
    "top-p 0.95": put(top_p=0.95),
    "top-p 0.8": put(top_p=0.8),
    "temperature 0.8": put(drawn=0.8, stored=0.8),
}
# Few tokens, wrong by a lot. The limits set by hand allow most of these on purpose.
SMALL: dict[str, Callable[[Batch], None]] = {
    "healthy": put(),
    "1 token in 1,000": lambda b: scattered(b, 0.001),
    "1 token in 200": lambda b: scattered(b, 0.005),
    "second token of every response": lambda b: elsewhere(b, b.starts + 1),
    "first token of every tenth response": lambda b: elsewhere(b, b.starts[::10]),
    "4 tokens of one response": lambda b: inside(b, 4),
}
# Without a recorded weight version these can all be legitimate, so none of them may fail.
EXCUSED: dict[str, Callable[[Batch], None]] = {
    "healthy": put(),
    **{f"other weights, logits off by {x}": lambda b, x=x: weights(b, x) for x in (0.12, 1.0, 4.0)},
    "another model": lambda b: elsewhere(b, np.arange(len(b.engine))),
    "temperature 0.7": put(drawn=0.7, stored=0.7),
    "top-p 0.8": put(top_p=0.8),
}
NEVER: dict[str, Callable[[Batch], None]] = {
    "two rows swapped": put(edit=swap),
    "scores one token late": put(edit=shift),
    "drawn raw, stored at temperature 0.7": put(stored=0.7),
}


GROUPS = {
    "faults": FAULTS, "small, limits by hand": SMALL, "small, calibrated": SMALL,
    "excused": EXCUSED, "never": NEVER,
}  # fmt: skip


def count(group: str, name: str, runs: int, seed: int) -> dict[tuple[str, str], Counter[str]]:
    change = GROUPS.get(group, {}).get(name, put())
    recorded, small = group not in ("excused", "never"), group.startswith("small")
    gate = GATE
    if group == "small, calibrated":
        sound = [
            batch(np.random.default_rng([99, k]), USUAL).trace("7", f"baseline-{k}")
            for k in range(4)
        ]
        gate = parity.calibrate(sound)
    seen: dict[tuple[str, str], Counter[str]] = {}
    for k in range(runs):
        rng = np.random.default_rng([seed, k])
        shape = SHAPES[rng.integers(0 if group == "healthy" else 1, len(SHAPES))]
        b = batch(rng, USUAL if small else shape)
        change(b)
        report = parity.check(b.trace("7" if recorded else None, f"{seed}-{k}"), gate=gate)
        if group == "healthy":
            tokens = report.metrics["all tokens"].tokens
            name = "under 256 tokens" if tokens < 256 else "256 to 1,023 tokens"
            name = "1,024 tokens or more" if tokens >= 1024 else name
        seen.setdefault((group, name), Counter())[report.status] += 1
    return seen


def main(out: Path) -> None:
    began = time.time()
    jobs = [("healthy", "", 250, 100 + part) for part in range(4)]
    for group, table in GROUPS.items():
        jobs += [(group, name, 100, 200 + i) for i, name in enumerate(table)]
    total: dict[tuple[str, str], Counter[str]] = {}
    with ProcessPoolExecutor(2) as pool:
        for part in pool.map(count, *zip(*jobs, strict=True)):
            for key, seen in part.items():
                total.setdefault(key, Counter()).update(seen)
    record: dict[str, Any] = {"numpy": np.__version__, "gate": GATE.__dict__}
    for (group, name), seen in total.items():
        record.setdefault(group, {})[name] = dict(seen)
        print(f"{group:22s} {name:38s} {dict(seen)}")
    record["seconds"] = round(time.time() - began)
    out.write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
