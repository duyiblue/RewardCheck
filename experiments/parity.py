"""What the parity check sees when real forward passes disagree, on CPU and offline.

    .venv-trl/bin/python -m experiments.parity train OUT    # once, about 10 minutes
    .venv-trl/bin/python -m experiments.parity measure OUT --jobs 4  # 2 minutes, writes OUT/*.json
    .venv-trl/bin/python -m experiments.parity share OUT    # rewrites examples/parity

A 5M-parameter Qwen3-MoE learns the source of the standard library. It samples left-padded
batches with a key-value cache in bfloat16, and scores them again in full forward passes, the way
an engine and a trainer do. Every fault changes one thing in that computation. No score is edited.
"""

import argparse
import contextlib
import functools
import json
import math
import sysconfig
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    DynamicCache,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)
from transformers.utils import logging

from rewardcheck import parity

logging.set_verbosity_error()
logging.disable_progress_bar()
PAD = 256  # the other 256 tokens are bytes
PROMPTS, LENGTH, BATCH = 24, 96, 8
HEALTHY, FRESH, SEEDS = (1, 2, 3, 4), tuple(range(101, 121)), (11, 12)
WHERE = "cpu, transformers, engine bf16 with a cache, trainer bf16 without"


@functools.cache
def corpus() -> tuple[torch.Tensor, torch.Tensor]:
    """Training and held-out bytes from this interpreter's own modules, tests left out."""
    root = Path(sysconfig.get_paths()["stdlib"])
    skip = {"test", "tests", "idle_test", "site-packages", "__pycache__", "lib2to3"}
    files = [p for p in sorted(root.rglob("*.py")) if not skip & set(p.relative_to(root).parts)]
    text = b"\n\n".join(p.read_bytes() for p in files)
    data = torch.frombuffer(bytearray(text), dtype=torch.uint8).long()
    return data[:-400_000], data[-400_000:]


def train(out: Path, steps: int = 1200, seconds: int = 900) -> None:
    torch.manual_seed(0)
    data, held = corpus()
    model = Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            vocab_size=257, hidden_size=192, intermediate_size=512, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=48,
            max_position_embeddings=4096, moe_intermediate_size=256, num_experts=8,
            num_experts_per_tok=2, router_aux_loss_coef=0.01, output_router_logits=True,
            tie_word_embeddings=False, bos_token_id=PAD, eos_token_id=PAD, pad_token_id=PAD,
        )
    )  # fmt: skip
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95))
    began, length = time.time(), 256
    for step in range(steps):
        rate = min(1, step / 100) * (0.05 + 0.475 * (1 + math.cos(math.pi * step / steps)))
        optimizer.param_groups[0]["lr"] = 2e-3 * rate
        at = torch.randint(0, len(data) - length, (12,))
        x = torch.stack([data[i : i + length] for i in at])
        loss = model(input_ids=x, labels=x).loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.3f} {time.time() - began:.0f} s", flush=True)
        if time.time() - began > seconds:
            break
    model.config.output_router_logits = False
    model.save_pretrained(out)
    with torch.no_grad():
        x = held[: 16 * length].view(16, length)
        print(f"{len(data) / 1e6:.1f} MB, held-out loss {model(input_ids=x, labels=x).loss:.3f}")


# --- the two sides -------------------------------------------------------------------------------


def load(out: Path, attention: str = "eager", **config: Any) -> Any:
    settings = AutoConfig.from_pretrained(out)
    for name, value in config.items():
        setattr(settings, name, value)
    settings.use_cache = True
    model = AutoModelForCausalLM.from_pretrained(
        out, config=settings, dtype=torch.bfloat16, attn_implementation=attention
    )
    return model.eval().requires_grad_(False)


def prompts(seed: int, low: int = 16, high: int = 220) -> list[list[int]]:
    held = corpus()[1]
    gen = torch.Generator().manual_seed(seed)
    texts = []
    for _ in range(PROMPTS):
        size = int(torch.randint(low, high, (1,), generator=gen))
        at = int(torch.randint(0, len(held) - size, (1,), generator=gen))
        texts.append(held[at : at + size].tolist())
    return texts


@contextlib.contextmanager
def experts(model: Any, forced: list[torch.Tensor] | None = None) -> Any:
    """Record the experts every router picks, or make every router use the ones in forced."""
    log: list[list[torch.Tensor]] = [[] for _ in model.model.layers]
    routers = [layer.mlp.gate for layer in model.model.layers]

    def wrap(router: Any, layer: int) -> Callable[..., Any]:
        inner = type(router).forward

        def forward(hidden: torch.Tensor) -> Any:
            logits, scores, chosen = inner(router, hidden)
            if forced is not None:
                chosen = forced[layer]
                scores = F.softmax(logits, dim=-1, dtype=torch.float).gather(-1, chosen)
                if router.norm_topk_prob:
                    scores = scores / scores.sum(dim=-1, keepdim=True)
                scores = scores.to(logits.dtype)
            log[layer].append(chosen)
            return logits, scores, chosen

        return forward

    for layer, router in enumerate(routers):
        router.forward = wrap(router, layer)
    try:
        yield log
    finally:
        for router in routers:
            del router.forward


Rule = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def raw(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """What the engine draws from, and what it stores as the score."""
    scores = F.log_softmax(z.float(), -1)
    return scores, scores


def heated(draw: float, store: float) -> Rule:
    return lambda z: (F.log_softmax(z.float() / draw, -1), F.log_softmax(z.float() / store, -1))


def kept(rule: Callable[[torch.Tensor], torch.Tensor]) -> Rule:
    """Sample from, and score with, the tokens a filter leaves."""

    def filtered(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = z.float()
        scores = F.log_softmax(z.masked_fill(~rule(F.softmax(z, -1)), -math.inf), -1)
        return scores, scores

    return filtered


def top_p(p: float) -> Rule:
    def keep(probs: torch.Tensor) -> torch.Tensor:
        ranked, order = probs.sort(-1, descending=True)
        inside = ranked.cumsum(-1) - ranked <= p
        return torch.zeros_like(inside).scatter(-1, order, inside)

    return kept(keep)


@torch.no_grad()
def sample(model: Any, texts: list, seed: int, rule: Rule = raw, cached: Any = None) -> tuple:
    """Decode token by token. cached computes the prompts' keys and values, as a prefix cache."""
    gen = torch.Generator().manual_seed(seed)
    ids: list[list[int]] = []
    scores: list[list[float]] = []
    odds: list[list[float]] = []
    routes: list[torch.Tensor] = []
    for start in range(0, len(texts), BATCH):
        part = texts[start : start + BATCH]
        wide = max(map(len, part))
        x = torch.tensor([[PAD] * (wide - len(p)) + p for p in part])
        seen = (x != PAD).long()
        at = (seen.cumsum(-1) - 1).clamp(min=0)
        # Half of the batches hit the cache, a fault there must not spread to the others.
        first = cached if cached is not None and (start // BATCH) % 2 else model
        with experts(first) as before, experts(model) if first is not model else _same() as after:
            memory = DynamicCache(config=model.config)
            first(
                input_ids=x[:, :-1], attention_mask=seen[:, :-1], position_ids=at[:, :-1],
                cache=memory,
            )  # fmt: skip
            token, at, drawn, stored, used = x[:, -1:], at[:, -1:], [], [], []
            for _ in range(LENGTH):
                out = model(input_ids=token, attention_mask=seen, position_ids=at, cache=memory)
                draw, store = rule(out.logits[:, -1])
                token = torch.multinomial(draw.exp(), 1, generator=gen)
                drawn.append(token)
                stored.append(store.gather(-1, token))
                used.append(draw.gather(-1, token))
                seen = torch.cat([seen, torch.ones_like(token)], -1)
                at = at + 1
        ids += torch.cat(drawn, -1).tolist()
        scores += torch.cat(stored, -1).tolist()
        odds += torch.cat(used, -1).tolist()
        log = before if after is None else [a + b for a, b in zip(before, after, strict=True)]
        for i, p in enumerate(part):
            layers = []
            for layer in log:
                prompt = layer[0].view(len(part), wide - 1, -1)[i, wide - len(p) :]
                layers.append(
                    torch.cat([prompt, *(s.view(len(part), 1, -1)[i] for s in layer[1:])])
                )
            routes.append(torch.stack(layers, 1))  # [positions, layers, experts per token]
    return ids, scores, odds, routes


@contextlib.contextmanager
def _same() -> Any:
    yield None


def scored(z: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(z.float(), -1)


@torch.no_grad()
def rescore(
    model: Any, texts: list, ids: list, routes: list | None = None, *,
    score: Callable[[torch.Tensor], torch.Tensor] = scored, off: int = 1, padded: bool = False,
) -> list[list[float]]:  # fmt: skip
    """One full forward pass per response. Only a padded one reads its positions off the batch."""
    wide, found = max(map(len, texts)), []
    for i, (p, r) in enumerate(zip(texts, ids, strict=True)):
        pad = wide - len(p) if padded else 0
        x = torch.tensor([[PAD] * pad + p + r])
        forced = None
        if routes is not None:
            # No score depends on the experts of the padding or of the last token.
            forced = [
                torch.cat([layer[:1].expand(pad, -1), layer, layer[-1:]])
                for layer in routes[i].unbind(1)
            ]
        with experts(model, forced) if forced else contextlib.nullcontext():
            z = model(input_ids=x, use_cache=False).logits[0]
        at = torch.arange(pad + len(p) - off, pad + len(p) + len(r) - off)
        found.append(score(z)[at, torch.tensor(r)].float().tolist())
    return found


# --- one change per case -------------------------------------------------------------------------


def moved(out: Path, texts: list, ids: list, lr: float) -> Any:
    """The weights one optimizer step later, from a policy gradient on these responses."""
    model = load(out).float().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for i, (p, r) in enumerate(list(zip(texts, ids, strict=True))[:8]):
        z = model(input_ids=torch.tensor([p + r]), use_cache=False).logits[0]
        at = torch.arange(len(p) - 1, len(p) + len(r) - 1)
        (F.log_softmax(z.float(), -1)[at, torch.tensor(r)].mean() * (-1) ** i).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    for w in model.parameters():  # model.bfloat16() rounds the rotary frequencies as well
        w.data = w.data.bfloat16()
    return model.requires_grad_(False)


def rounded(w: torch.Tensor, bits: int) -> None:
    step = w.abs().amax(-1, keepdim=True) / (2 ** (bits - 1) - 1)
    w.copy_((w / step).round() * step)


def quantise(model: Any) -> None:
    for name, w in model.named_parameters():
        if w.dim() > 1 and "embed" not in name:
            rounded(w, 4)


def coarse_router(bits: int) -> Callable[[Any], None]:
    """Close calls between two experts then fall the other way, which is what replay repairs."""

    def change(model: Any) -> None:
        for layer in model.model.layers:
            rounded(layer.mlp.gate.weight, bits)

    return change


def clear_router(model: Any) -> None:
    model.model.layers[2].mlp.gate.weight.zero_()


def swap_experts(model: Any) -> None:
    for w in model.model.layers[1].mlp.experts.parameters():
        if w.dim() == 3:
            w[[0, 1]] = w[[1, 0]].clone()


@dataclass(frozen=True)
class Case:
    side: str  # where the change is made: engine, trainer, none, or unseen by both columns
    rule: Rule = raw
    engine: Callable[[Any], None] | None = None  # changes the engine's weights
    trainer: Callable[[Any], None] | None = None
    config: dict[str, Any] = field(default_factory=dict)  # the trainer's
    how: dict[str, Any] = field(default_factory=dict)  # how the trainer turns logits into scores
    step: float = 0.0  # learning rate of an update that reached the trainer alone
    cache: bool = False  # the prompts' cached states are from before that update
    rows: bool = False  # two responses change places on the way back


CASES = {
    "healthy": Case("none"),
    "trainer in float32": Case("none", trainer=lambda m: m.float()),
    "log-softmax in bf16": Case(
        "none", how={"score": lambda z: F.log_softmax(z.bfloat16(), -1).float()}
    ),
    "recorded raw, drawn at temperature 0.7": Case("unseen", rule=heated(0.7, 1.0)),
    "temperature 0.7": Case("engine", rule=heated(0.7, 0.7)),
    "temperature 1.3": Case("engine", rule=heated(1.3, 1.3)),
    "recorded at temperature 0.7, drawn raw": Case("engine", rule=heated(1.0, 0.7)),
    "top-p 0.95": Case("engine", rule=top_p(0.95)),
    "top-p 0.99": Case("engine", rule=top_p(0.99)),
    "top-k 20": Case("engine", rule=kept(lambda p: p >= p.topk(20, -1).values[:, -1:])),
    "min-p 0.05": Case("engine", rule=kept(lambda p: p >= 0.05 * p.amax(-1, keepdim=True))),
    "stale prefix cache": Case("engine", step=1e-3, cache=True),
    "engine weights rounded to 4 bits": Case("trainer", engine=quantise),
    "engine one update behind, lr 1e-3": Case("trainer", step=1e-3),
    "engine one update behind, lr 1e-4": Case("trainer", step=1e-4),
    "router rounded to 5 bits": Case("trainer", trainer=coarse_router(5)),
    "router rounded to 4 bits": Case("trainer", trainer=coarse_router(4)),
    "router weights loaded as zeros": Case("trainer", trainer=clear_router),
    "two experts loaded in each other's place": Case("trainer", trainer=swap_experts),
    "rotary base 1.5 times larger": Case(
        "trainer", config={"rope_parameters": {"rope_type": "default", "rope_theta": 15_000.0}}
    ),
    "rotary frequencies cast to bf16": Case("trainer", trainer=lambda m: m.bfloat16()),
    "norm epsilon 1e-3": Case("trainer", config={"rms_norm_eps": 1e-3}),
    "padding counted as positions": Case("trainer", how={"padded": True}),
    "logits read one position late": Case("trainer", how={"off": 0}),
    "two rows swapped": Case("trainer", rows=True),
}


COLUMNS = ("prompts", "responses", "a", "b", "c")
SHARED = {
    "healthy": ("healthy", 101),
    "stale-prefix-cache": ("stale prefix cache", 11),
    "swapped-experts": ("two experts loaded in each other's place", 11),
    "top-p": ("top-p 0.95", 11),
}


def run(out: Path, name: str, seed: int) -> dict[str, Any]:
    """Sample with one configuration, score with the other, and score again with the engine."""
    case, texts = CASES[name], prompts(seed)
    engine, cached = load(out, "sdpa"), None
    if case.step:
        behind = engine
        newer = moved(out, texts, sample(behind, texts, seed)[0], case.step)
        engine, cached = (newer, behind) if case.cache else (behind, None)
        trainer = newer
    else:
        trainer = load(out, **case.config)
    for model, change in ((engine, case.engine), (trainer, case.trainer)):
        if change is not None:
            change(model)
    ids, a, odds, routes = sample(engine, texts, seed, case.rule, cached)
    c = rescore(trainer, texts, ids, **case.how)
    if case.rows:
        c[3], c[7] = c[7], c[3]
    found = {"prompts": texts, "responses": ids, "a": a, "b": rescore(engine, texts, ids), "c": c}
    found["odds"] = odds
    if name == "healthy" or case.side == "trainer" and not case.rows:
        found["replayed"] = rescore(trainer, texts, ids, routes, **case.how)
        found["again"] = rescore(trainer, texts, ids, **case.how)
        found["routes"] = parity.route_id([r.numpy() for r in routes], map(len, routes))
    return {"case": name, "seed": seed, "side": case.side, "where": WHERE, **found}


# --- judging -------------------------------------------------------------------------------------


def trace(got: dict[str, Any], side: str = "c", recipe: str = "plain", **more) -> parity.Trace:
    name = f"seed {got['seed']}"
    evidence = parity.Evidence(
        "7", "7", "frozen_recompute", raw_t1_unfiltered=True, environment=got["where"],
        inputs_matched=True, fixed_case=name, recipe_id=recipe, routes=got.get("routes"),
        run_id=f"{name}, {side}",
    )  # fmt: skip
    return parity.from_arrays(
        rollout=got["a"], actor=got[side], responses=got["responses"], prompts=got["prompts"],
        evidence=evidence, **more,
    )  # fmt: skip


def judge(got: dict[str, Any], gate: parity.Gate) -> dict[str, Any]:
    paired = zip(got["b"], got["responses"], strict=True)
    prefill = {str(i): list(zip(b, r, strict=True)) for i, (b, r) in enumerate(paired)}
    plain = parity.check(trace(got), gate=gate)
    result = parity.check(trace(got), gate=gate, prefill=prefill)
    both = parity.check(trace(got, processed=got.get("odds")), gate=gate, prefill=prefill)
    whole = result.metrics["all tokens"]
    return {
        "case": got["case"], "seed": got["seed"], "side": got["side"],
        "status": result.status, "next": result.next_probe,
        "without_prefill": plain.status, "next_without_prefill": plain.next_probe,
        **({"with_processed": both.status} if "odds" in got else {}),
        "p99": whole.p99, "largest": whole.largest, "tail": whole.tail_rate,
        "responses": len(result.first), "checks": sorted({f.check for f in result.findings}),
        "note": result.note,
    }  # fmt: skip


def measure(out: Path, jobs: int) -> None:
    began = time.time()
    wanted = [("healthy", seed) for seed in (*HEALTHY, *FRESH)]
    wanted += [(name, seed) for name in CASES if name != "healthy" for seed in SEEDS]
    with ProcessPoolExecutor(jobs, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        runs = list(pool.map(run, [out] * len(wanted), *zip(*wanted, strict=True)))
    healthy = [got for got in runs if got["case"] == "healthy"]
    gate = parity.calibrate(trace(got) for got in healthy[: len(HEALTHY)])
    close = parity.calibrate(trace(got, "replayed") for got in healthy[: len(HEALTHY)])
    rows = [judge(got, gate) for got in runs]
    for row in rows:
        print(
            f"{row['case']:42s} {row['seed']:2d} {row['side']:7s} {row['status']:5s} "
            f"p99 {row['p99']:.3f} largest {row['largest']:.2f} {row['next']}"
        )
    # The limits come from replayed runs. Limits from plain runs already allow for routing flips.
    effects = []
    for got in (got for got in runs if "replayed" in got and got["seed"] not in HEALTHY):
        trio = (trace(got), trace(got, "replayed", "replay"), trace(got, "again"))
        report = parity.evaluate_r3(*trio, gate=close)
        found = [f"{f.check}: {f.reason}" for f in report.findings if f.status == report.status]
        effects.append({"case": got["case"], "seed": got["seed"], "status": report.status})
        effects[-1]["reason"] = found[0]
        print("replay the experts:", *effects[-1].values())
    record = {
        "torch": torch.__version__, "gate": gate.__dict__, "replay_gate": close.__dict__,
        "cases": rows, "r3": effects, "seconds": round(time.time() - began),
    }  # fmt: skip
    (out / "measured.json").write_text(json.dumps(record, indent=1) + "\n")
    (out / "runs.json").write_text(json.dumps(runs) + "\n")
    print(f"{len(rows)} cases in {record['seconds']} s")


def share(out: Path, home: Path = Path("examples/parity"), rows: int = 8) -> None:
    """Four of the runs as small cases, their text is Python source and what the model made of it."""
    runs = json.loads((out / "runs.json").read_text())
    parity.Gate(**json.loads((out / "measured.json").read_text())["gate"]).save(
        home / "limits.json"
    )
    for name, (case, seed) in SHARED.items():
        got = next(got for got in runs if (got["case"], got["seed"]) == (case, seed))
        part = {key: value[8 - rows // 2 :][:rows] for key, value in got.items() if key in COLUMNS}
        part |= {key: [[round(x, 6) for x in row] for row in part[key]] for key in "abc"}
        parity.save(trace({**got, **part}), home / name, framework="transformers", moe=True)
        pairs = zip(part["b"], part["responses"], strict=True)
        prefill = {f"s{i}": list(zip(b, r, strict=True)) for i, (b, r) in enumerate(pairs)}
        (home / name / "prefill.json").write_text(json.dumps(prefill) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "measure", "share"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.jobs)
    if args.action == "train":
        train(args.out)
    elif args.action == "measure":
        measure(args.out, args.jobs)
    else:
        share(args.out)
