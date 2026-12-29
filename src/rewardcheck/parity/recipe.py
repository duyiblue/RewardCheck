"""Which measurement to pay for next, and which option it would change."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol

from .capture import Trace, alike, by_name, effective, layers_of, setting
from .compare import Gate, Result, _left_out, check, too_few
from .storage import LATER, _digest, _measurements, _trace_id, load, rescored
from .triage import CROSS, NO_PREFILL, copied

FORMAT = "rewardcheck.plan/2"
KINDS = ("prefill", "layer_diff", "r3")
ROUTES = "actor_rollout_ref.rollout.enable_rollout_routing_replay=True"
MODE = "actor_rollout_ref.actor.{}.router_replay.mode={}"
# Files that can set an option the list does not show. verl's own trainer files leave replay off.
FILES = re.compile(
    r"--config-(name|path|dir)|--custom-config-path|--megatron-config-path"
    r"|(?!-|hydra/|model_engine$)([^.]+|.*[/@].*)"  # a Hydra group, which is the name of a file
)
OWN = re.compile(r"(\./)?config|ppo_(megatron_|veomni_|torchtitan_)?trainer(\.yaml)?")


def missing(options: Sequence[str], changes: Sequence[str]) -> tuple[str, ...]:
    """The changes that are not in effect yet. The last of several equal names counts."""
    active = dict(map(setting, options))
    return tuple(o for o in changes if not alike(active.get(setting(o)[0]), setting(o)[1]))


def apply(options: Sequence[str], changes: Sequence[str]) -> tuple[str, ...]:
    """The options after a change: replaced where they took effect, appended where unset."""
    new = {setting(change)[0]: change for change in changes}
    names = [setting(option)[0] for option in options]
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


def _unlisted(options: Sequence[str], changes: Sequence[str]) -> str:
    """Why the list may not show whether a change is in effect already."""
    if packed := next((o for o in options if re.search(r"\s(--[A-Za-z]|\+*\w+\.[\w.]+=)", o)), ""):
        return f"{packed.split()[0]} and others share one entry, list every option on its own"
    named = by_name(options)
    if files := [
        name
        for name in named
        if FILES.fullmatch(name) and not OWN.fullmatch(named[name]) and not name.endswith(".py")
    ]:  # sys.argv begins with the script
        return f"{files[0]} picks a file that can switch it on, list the resolved options"
    parents = [name for name in named for o in changes if setting(o)[0].startswith(f"{name}.")]
    return f"{parents[0]} is set as a whole, list its parts" if parents else ""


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
    options: tuple[str, ...] = ()  # all that can change a score in this run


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
        return effective(self.case.context.get("options"))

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

    def save(self, path: str | Path, case: str | Path, *, before: str | Path | None = None) -> None:
        """Write the worklist and bind the saved case and optional pre-update capture to it."""

        def saved(source: str | Path) -> tuple[str, str]:
            home = Path(source)
            return _measurements(load(home), rescored(home if home.is_dir() else home.parent))

        if saved(case) != self.result._inputs:
            raise ValueError("the saved case differs from the measurements used by check")
        if before is None and self.result._before is not None:
            raise ValueError("pass before= with the pre-update capture used by check")
        if before is not None and saved(before) != self.result._before:
            raise ValueError("the pre-update measurements differ from those used by check")
        data: dict[str, Any] = {
            "format": FORMAT,
            "case": os.path.relpath(case, Path(path).parent),
            "gate": asdict(self.gate),
            **self._worklist(),
        }
        data["inputs"] = bind_inputs(Path(case), before, data["gate"])
        data["seal"] = _seal(data)
        Path(path).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Plan:
        """Plan again from the case and the limits. The stored steps are there for people."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError(f"{Path(path).name} is not a {FORMAT} file")
        if data.get("seal") != _seal(data):
            raise ValueError("this file was edited, limits are fixed before the trials: plan again")
        home, gate = Path(path).parent / data["case"], Gate(**data["gate"])
        case = load(home)
        before = bound_before(home, data, "plan")
        result = check_saved(case, home, gate, before)
        todo = plan(case, result, **{name: data[name] for name in _ASKED})
        if any(data.get(name) != value for name, value in todo._worklist().items()):
            raise ValueError("the case or this file changed since the plan was made, plan again")
        return todo


_ASKED = ("allow", "buckets", "min_throughput", "max_peak_gib")  # what a plan was asked to hold


def check_saved(case: Trace, path: Path, gate: Gate | None, before: Path | None) -> Result:
    """Check and plan use the same measurements on both sides of an update."""
    later = rescored(path if path.is_dir() else path.parent)
    if before is None:
        return check(case, gate=gate, **later)
    prior = rescored(before if before.is_dir() else before.parent)
    return check(case, gate=gate, before=load(before), before_later=prior, **later)


def _files(case: Path) -> dict[str, str]:
    """Bind only input files. Rewriting a report or adding trials does not change a case."""
    manifest = case / "manifest.json" if case.is_dir() else case
    paths = {"manifest": manifest}
    paths.update({name: manifest.parent / f"{name}.json" for name in ("tokens", *LATER)})
    return {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items() if p.exists()}


def bind_inputs(case: Path, before: str | Path | None, gate: Any) -> dict[str, Any]:
    """Record the pre-update location relative to this case and pin all measured inputs."""
    home = case if case.is_dir() else case.parent
    earlier = os.path.relpath(before, home) if before is not None else None
    inputs = [_files(case), _files(Path(before)) if before is not None else None, gate]
    return {"before": earlier, "sha256": _digest(inputs)}


def bound_before(case: Path, data: Mapping[str, Any], source: str) -> Path | None:
    """Reject stale reports and plans even when the same worklist would be generated."""
    saved = data.get("inputs") or {}
    home = case if case.is_dir() else case.parent
    before = home / saved["before"] if saved.get("before") is not None else None
    if saved != bind_inputs(case, before, data["gate"]):
        raise ValueError(
            f"inputs are unbound or changed since the {source} was made, run check and plan again"
        )
    return before


def _seal(data: Mapping[str, Any]) -> str:
    """Tells an edited plan from the one that was written. The case may move to another place."""
    kept = {name: value for name, value in data.items() if name not in ("seal", "case")}
    return _digest(kept)


# A control can fail the numerical limits. A broken measurement cannot be a baseline.
_NUMERICAL = {
    "parity_gap",
    "parity_p99",
    "parity_tail",
    "parity_slice",
    "parity_stretch",
    "parity_token",
}


def control_problem(run: Trace, result: Result, gate: Gate) -> str:
    """Why an apparent improvement over the control could be a measurement error."""
    if not result.metrics or result.status not in ("PASS", "FAIL"):
        return result.findings[0].reason or result.findings[0].check
    if result.ok:
        return ""
    if result.next_probe not in (NO_PREFILL, CROSS):
        return f"see to {result.next_probe} first"
    for finding in result.findings:
        if finding.status != "FAIL" or finding.check not in _NUMERICAL:
            return finding.reason or finding.check
    # Triage looks at failing A/C tokens. A control must also be stable on the other tokens.
    for pair in ("A/B", "B/B", "C/C"):
        if (scores := result.metrics.get(pair)) and (
            scores.p99 > gate.max_p99
            or scores.tail_rate > gate.max_tail_rate
            or (gate.max_gap is not None and scores.largest > gate.max_gap)
        ):
            return f"{pair} exceeds the limits on repeat scores"
    # A numerical failure alone needs fewer checks than a comparison of two runs.
    if missing := too_few(run.rows, gate):
        return missing
    if not run.evidence.bitwise and (why := copied(run.rows)):
        return why
    return _left_out(run.rows)[1]


def _objections(case: Trace, result: Result, todo: Plan, replay: Sequence[str]) -> list[str]:
    """Why replaying the experts is not worth a trial on this case."""
    if case.context.get("moe") is False:
        return ["the model has no experts"]
    found = []
    if not todo.options:
        found.append("the case holds no list of the options it ran with, so it may be on already")
    elif not replay:
        found.append("the options name no trainer whose replay option is known here")
    elif hidden := _unlisted(todo.options, replay):
        found.append(f"it may be on already: {hidden}")
    elif not missing(todo.options, replay):
        reason = "it is on already, so check that the trainer consumes the recorded experts"
        found.append(reason)
    filled, layers = layers_of(case.evidence.routes) or (0, 0)
    if case.evidence.routes is None:
        found.append("the capture holds no complete record of the experts")
    elif (empty := layers - filled) and str(case.context.get("dense_layers")) != str(empty):
        reason = f"the record holds experts in {filled} of {layers} layers. If the other {empty} "
        found.append(f"{reason}have none, save the case with dense_layers={empty}")
    # What the runs need for a pass and can only get from the case.
    if case.evidence.environment is None:
        found.append("the capture does not say in which environment it ran")
    if any(row.context is None for row in case.rows):
        found.append("the capture does not hold its prompts, so no others can be shown to be new")
    if any(row.tokens is None for row in case.rows):
        found.append(
            "the capture does not hold its response token IDs, so replay cannot be checked"
        )
    if result.next_probe not in (CROSS, NO_PREFILL):
        found.append(f"the scores ask for {result.next_probe} first")
    elif problem := control_problem(case, result, todo.gate):
        found.append(problem)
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
    if _trace_id(case) != result._inputs[0]:
        raise ValueError("the case differs from the one used by check")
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
        task = "dump the input, attention output, router logits, chosen experts and MLP output of "
        task += "a few layers of this response on both sides, compare them with --preset "
        task += "sglang_megatron --output-format json --allow-skipped-pattern '^$'"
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
        task = "time the original and the recipe at equal work, concurrency and warm-up, and take "
        task += "the recipe's peak memory"
        steps.append(Step("performance", task, (), on))
        if max_peak_gib is None:
            notes.append("no memory limit is given, and without one nothing can be certified")
    return replace(todo, steps=tuple(steps), notes=tuple(notes), recipe=recipe)
