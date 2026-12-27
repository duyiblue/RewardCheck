"""Which measurement to pay for next, and which option it would change."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from .capture import Trace
from .compare import Gate, Result, check
from .storage import load, rescored
from .triage import CROSS, NO_PREFILL

FORMAT = "rewardcheck.plan/1"
KINDS = ("prefill", "layer_diff", "r3")
ROUTES = "actor_rollout_ref.rollout.enable_rollout_routing_replay=True"
MODE = "actor_rollout_ref.actor.{}.router_replay.mode={}"
YES = {"1": "true", "yes": "true", "on": "true"}


def _named(option: str) -> tuple[str, str]:
    """Name and value of a Hydra override or a command line flag."""
    name, _, value = re.sub(r"\s+", "=", option.strip(), count=1).partition("=")
    value = value.strip("\"'").lower()
    return name.lstrip("+"), YES.get(value, value)


def missing(options: Sequence[str], changes: Sequence[str]) -> tuple[str, ...]:
    """The changes that are not in effect yet. The last of several equal names counts."""
    active = dict(map(_named, options))
    return tuple(o for o in changes if active.get(_named(o)[0]) != _named(o)[1])


def apply(options: Sequence[str], changes: Sequence[str]) -> tuple[str, ...]:
    """The options after a change: replaced where they took effect, appended where unset."""
    new = {_named(change)[0]: change for change in changes}
    names = [_named(option)[0] for option in options]
    last = {name: i for i, name in enumerate(names)}
    after = [
        new.get(name, option)
        for i, (name, option) in enumerate(zip(names, options, strict=True))
        if name not in new or last[name] == i
    ]
    return (*after, *(change for name, change in new.items() if name not in last))


def _switch(framework: str, options: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The options that let the trainer reuse the engine's experts, and those that only record."""
    if framework == "slime":  # its rollout dump holds the experts, train from it without the flag
        return ("--use-rollout-routing-replay",), ()
    text = " ".join(options)
    engines = [
        name
        for name in ("megatron", "veomni")
        if re.search(rf"(model_engine|actor\.strategy|config-name)\W+\w*{name}", text)
        or f"actor_rollout_ref.actor.{name}." in text
    ]
    if framework != "verl" or len(engines) != 1:
        return (), ()
    return (ROUTES, MODE.format(engines[0], "R3")), (ROUTES, MODE.format(engines[0], "disabled"))


def check_limits(buckets: Sequence[str], throughput: float, peak_gib: float | None) -> None:
    if isinstance(buckets, str) or not buckets:
        raise ValueError("a certificate needs at least one bucket of new prompts")
    if not 0 < throughput <= 1:
        raise ValueError("min_throughput is the share to keep, above 0 and at most 1")
    if peak_gib is not None and not 0 < peak_gib < math.inf:
        raise ValueError("max_peak_gib must be a positive number")


@dataclass(frozen=True)
class Step:
    name: str
    task: str  # what to measure, in words
    samples: tuple[str, ...] = ()
    options: tuple[str, ...] = ()  # everything this run is started with


class Runner(Protocol):
    """Whoever owns the machines. GPU minutes are cards times wall-clock minutes."""

    def estimate(self, step: Step) -> float | None:
        """Expected GPU minutes, or None when the step cannot be run."""

    def run(self, step: Step) -> Mapping[str, Any]:
        """Measure and return what the step asks for. See verify for the names."""


@dataclass(frozen=True)
class Plan:
    """A worklist for people to review. It holds no commands and changes nothing."""

    case: Trace
    result: Result
    gate: Gate
    steps: tuple[Step, ...] = ()
    notes: tuple[str, ...] = ()  # why other steps were left out
    recipe: tuple[str, ...] = ()  # the options under test
    allow: tuple[str, ...] = KINDS
    buckets: tuple[str, ...] = ("short", "long")
    min_throughput: float = 0.95
    max_peak_gib: float | None = None

    @property
    def options(self) -> tuple[str, ...]:
        """What the case was started with, empty when it holds no list of options."""
        listed = self.case.context.get("options")
        return tuple(map(str, listed)) if isinstance(listed, (list, tuple)) else ()

    def __str__(self) -> str:
        lines = [f"{len(self.steps)} step{'s' * (len(self.steps) != 1)} for {self.result.boundary}"]
        for i, step in enumerate(self.steps, 1):
            who = f" [{', '.join(step.samples)}]" if step.samples else ""
            lines.append(f"  {i}. {step.name}{who}: {step.task}")
            lines += [f"       {option}" for option in missing(self.options, step.options)]
        return "\n".join([*lines, *(f"  note: {note}" for note in self.notes)])

    def _worklist(self) -> dict[str, Any]:
        names = {row.key: f"s{i}" for i, row in enumerate(self.case.rows)}  # as save names them
        steps = [
            asdict(step) | {"samples": [names[k] for k in step.samples]} for step in self.steps
        ]
        data = {name: getattr(self, name) for name in (*_ASKED, "notes", "recipe")}
        listed: dict[str, Any] = json.loads(json.dumps(data | {"steps": steps}))
        return listed

    def save(self, path: str | Path, case: str | Path) -> None:
        """Write the worklist. case is the directory the measured case was saved to."""
        data = {"format": FORMAT, "case": str(case), "gate": asdict(self.gate), **self._worklist()}
        Path(path).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Plan:
        """Plan again from the case and the limits. The stored steps are there for people."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError(f"{Path(path).name} is not a {FORMAT} file")
        home, gate = Path(data["case"]), Gate(**data["gate"])
        case = load(home)
        result = check(case, gate=gate, **rescored(home if home.is_dir() else home.parent))
        todo = plan(case, result, **{name: data[name] for name in _ASKED})
        if any(data.get(name) != value for name, value in todo._worklist().items()):
            raise ValueError("the case or this file changed since the plan was made, plan again")
        return todo


_ASKED = ("allow", "buckets", "min_throughput", "max_peak_gib")  # what a plan was asked to hold


def _objections(case: Trace, result: Result, todo: Plan, replay: Sequence[str]) -> list[str]:
    """Why replaying the experts is not worth a trial on this case."""
    if case.context.get("moe") is False:
        return ["the model has no experts"]
    found = []
    if not todo.options:
        found.append("the case holds no list of the options it ran with, so it may be on already")
    elif not replay:
        found.append("the options name no trainer whose replay option is known here")
    elif not missing(todo.options, replay):
        reason = "it is on already, so check that the trainer consumes the recorded experts"
        found.append(reason)
    if case.evidence.routes is None:
        found.append("the capture holds no complete record of the experts")
    if result.next_probe not in (CROSS, NO_PREFILL):
        found.append(f"the scores ask for {result.next_probe} first")
    return found


def plan(
    case: Trace,
    result: Result,
    *,
    allow: Iterable[str] = KINDS,
    buckets: Sequence[str] = ("short", "long"),
    min_throughput: float = 0.95,
    max_peak_gib: float | None = None,
) -> Plan:
    """List the measurements that would tell most, cheapest first. Nothing is run here."""
    allowed = tuple(allow)
    if unknown := set(allowed) - set(KINDS):
        raise ValueError(f"unknown steps: {', '.join(sorted(unknown))}")
    if result.gate is None:
        raise ValueError("a plan needs the limits the case was judged with")
    check_limits(buckets, min_throughput, max_peak_gib)
    todo = Plan(
        case, result, result.gate, allow=allowed,
        buckets=tuple(buckets), min_throughput=min_throughput, max_peak_gib=max_peak_gib,
    )  # fmt: skip
    if result.ok:
        return replace(todo, notes=("the case is within its limits, keep the configuration",))
    if not result.first:
        note = f"no experiment pays off before this is done: {result.next_probe}"
        return replace(todo, notes=(note,))
    size = {row.key: sum(row.mask) for row in case.rows}
    failing = tuple(sorted(result.first, key=lambda key: (size[key], key))[:4])
    options, framework = todo.options, str(case.context.get("framework", case.origin))
    replay, record = _switch(framework, options)
    steps, notes, recipe = list[Step](), list[str](), tuple[str, ...]()
    if "prefill" in allowed and result.next_probe == NO_PREFILL:
        task = "score these responses again in one prefill, twice, on a separate replica with the "
        task += "same weights, and repeat the trainer's frozen pass"
        steps.append(Step("prefill", task, failing, options))
    if "layer_diff" in allowed and result.next_probe in (CROSS, NO_PREFILL):
        task = "dump a few layers of this response on both sides, compare them with "
        task += "--preset sglang_megatron --output-format json --allow-skipped-pattern '^$'"
        steps.append(Step("layer_diff", task, failing[:1], options))
    if "r3" in allowed:
        notes = [f"r3 left out: {reason}" for reason in _objections(case, result, todo, replay)]
    if "r3" in allowed and not notes:
        recipe = missing(options, replay)
        off, on = apply(options, record), apply(options, recipe)
        same, keys = "with the same tokens, experts, weights and micro-batches", tuple(size)
        steps += [
            Step("r3_control", f"score without replaying the experts, {same}", keys, off),
            Step("r3_replay", f"score while replaying the experts, {same}", keys, on),
            Step("r3_rollback", f"score without replaying them again, {same}", keys, off),
        ]
        for bucket in buckets:
            task = f"answer the same new {bucket} prompts with the weights of the case, at the "
            task += "production batch size"
            steps.append(Step(f"holdout_{bucket}_original", task, (), options))
            steps.append(Step(f"holdout_{bucket}_recipe", task, (), on))
        task = "in an isolated copy take one optimizer step, transfer the weights, capture again"
        steps.append(Step("after_update", task, (), on))
        task = "measure throughput and peak memory at equal work, concurrency and warm-up"
        steps.append(Step("performance", task, (), on))
    return replace(todo, steps=tuple(steps), notes=tuple(notes), recipe=recipe)
