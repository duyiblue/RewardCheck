"""Judge the runs a plan asked for, and certify an option only when every check holds."""

from __future__ import annotations

import difflib
import json
import math
import shlex
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import median
from typing import Any, TypeGuard

from .._arrays import _is_num
from ..report import Finding, Report, debugging
from .capture import OWN, START, Row, Trace, by_name, effective, layers_of, place, setting
from .compare import Gate, Result, check, untested
from .layers import read_layers
from .recipe import Plan, Runner, Step, apply, check_limits, control_problem
from .storage import LATER, load, rescored
from .triage import CHANCE, CROSS, NO_PREFILL

CERTIFIED, UNCHANGED = "COMPATIBLE_ON_PROBES", "KEEP_ORIGINAL"
PRODUCTS = ("report.json", "trials.jsonl", "recipe.patch", "replay.json")
TRIO = ("control", "replay", "rollback")
STORED = ("--load-debug-rollout-data", "--debug-train-only")  # slime starts no engine then
# Only actual numerical checks can establish a pass. Error-only checks can still disprove it.
LOSS = ("advantage", "group_baseline", "gae_local", "correction")
LOSS_ERRORS = (
    "correction_input",
    "correction_precision",
    "correction_mask",
    "correction_weight",
    "token_broadcast",
    "finite",
)


def _unlike(ours: Trace, theirs: Trace, *free: str) -> list[str]:
    """What differs between two runs that score the same responses, apart from free evidence."""
    if [row.key for row in ours.rows] != [row.key for row in theirs.rows]:
        return ["the runs hold different samples"]
    found = []
    for one, two in zip(ours.rows, theirs.rows, strict=True):
        if None in (one.tokens, two.tokens, one.context, two.context):
            found.append(f"{place(one.key)} is missing the prompt or response token IDs")
            continue
        if (one.mask, one.tokens, one.context) != (two.mask, two.tokens, two.context):
            found.append(f"{place(one.key)} has other tokens or another mask")
            continue
        if (one.prompt, one.bucket) != (two.prompt, two.bucket):
            found.append(f"{place(one.key)} has another prompt length or bucket")
        scores = zip(one.rollout, two.rollout, one.mask, strict=True)
        if any(kept and x != y for x, y, kept in scores):
            found.append(f"{place(one.key)} has other engine scores")
    mine, other = asdict(ours.evidence), asdict(theirs.evidence)
    names = [name for name in mine if name not in ("run_id", "recipe_id", *free)]
    return found + [f"{name} is not the same" for name in names if mine[name] != other[name]]


def evaluate_r3(control: Trace, replay: Trace, rollback: Trace, *, gate: Gate) -> Report:
    """Does replaying the experts, and nothing else, remove the failure, and does it come back?

    The three runs score the same responses with the same weights and the same recorded experts.
    A pass makes the option a candidate on this batch, not a certified change.
    """
    return _effect(control, replay, rollback, gate, lambda run: check(run, gate=gate))


def _effect(
    control: Trace, replay: Trace, rollback: Trace, gate: Gate, assess: Callable[[Trace], Result]
) -> Report:
    runs = dict(zip(TRIO, (control, replay, rollback), strict=True))
    scope = f"R3 on {len(control.rows)} fixed responses: control, replay, rollback"
    findings: list[Finding] = []

    def unknown(reason: str) -> None:
        findings.append(Finding("UNKNOWN", "r3_runs", reason=reason))

    evidence = [run.evidence for run in runs.values()]
    for name in ("run_id", "recipe_id", "routes", "fixed_case", "environment"):
        if lacking := [run for run, e in zip(runs, evidence, strict=True) if not getattr(e, name)]:
            unknown(f"{name} is not recorded for {', '.join(lacking)}")
    if len({e.run_id for e in evidence}) != 3:
        unknown("control, replay and rollback must be three separate runs")
    before, during, after = (e.recipe_id for e in evidence)
    if before != after or before == during:
        unknown("control and rollback must share the one configuration that replay changes")
    for name in TRIO[1:]:
        for why in _unlike(control, runs[name]):
            unknown(f"control and {name}: {why}")
    if findings:
        return Report(tuple(findings), scope)
    results = {name: assess(run) for name, run in runs.items()}
    for name, result in results.items():
        if result.status == "UNKNOWN" or not result.metrics:
            unknown(f"the {name} could not be judged: {result.findings[0].reason}")
        elif name != "replay" and (why := control_problem(runs[name], result, gate)):
            unknown(f"the {name} fails for a reason of its own, {why}")
    if not findings and results["control"].ok:
        unknown("the control is within the limits, so there is no failure for replaying to remove")
    if findings:
        return Report(tuple(findings), scope)
    was, new, again = ({row.key: row.actor for row in run.rows} for run in runs.values())
    beyond = results["control"].beyond
    # The option explains a token when it moves the score far more than doing nothing does.
    moved = sum(
        abs(again[key][t] - was[key][t]) < abs(new[key][t] - was[key][t]) / 2 for key, t in beyond
    )
    shown = [
        f"p99 {whole.p99:.3g} and {whole.tail_rate:.2%} beyond x{gate.ratio:g}"
        for whole in (result.metrics["all tokens"] for result in results.values())
    ]
    story = f"{shown[0]}, {shown[1]} while replaying, then {shown[2]}. At {moved} of {len(beyond)} "
    story += "tokens past the limit replaying moves the score more than twice as far as repeating"
    if not results["replay"].ok:
        verdict = "FAIL", f"replaying does not bring the case within the limits: {story}"
    elif results["rollback"].ok:
        verdict = "FAIL", f"the failure did not return without replaying: {story}"
    elif 2 * moved <= len(beyond):
        verdict = "UNKNOWN", f"the change is no larger than the noise: {story}"
    else:
        verdict = "PASS", story
    return Report((Finding(verdict[0], "r3_effect", reason=verdict[1]),), scope)


@dataclass(frozen=True)
class Validation:
    """What has to hold beyond the responses the option was chosen on."""

    # Per bucket the original configuration and the recipe, each judged on what it generated.
    holdout: Mapping[str, tuple[Trace, Trace]] = field(default_factory=dict)
    production_batch: bool | None = None  # the holdout ran at the production batch size
    after_update: Trace | None = None  # captured after an optimizer step and weight transfer
    update_finite: bool | None = None
    weights_changed: bool | None = None  # sending the same weights again proves nothing
    loss_inputs: Report | None = None  # grpo.check_arrays or check_correction on that step
    tokens_per_s: Mapping[str, float] | None = None  # "original" and "recipe"
    equal_work: bool | None = None  # both were timed at the same work, concurrency and warm-up
    peak_gib: float | None = None


@dataclass(frozen=True)
class Decision(Report):
    """What the measurements allow. Only COMPATIBLE_ON_PROBES comes with a recipe."""

    label: str = UNCHANGED
    recipe: tuple[str, ...] = ()
    trials: tuple[Mapping[str, Any], ...] = ()
    plan: Plan | None = None
    candidate: tuple[str, ...] = ()  # removes the failure of the case, the rest was not shown

    def __str__(self) -> str:
        lines = [f"{self.label} {super().__str__()}"]
        return "\n".join(lines + [f"  candidate: {option}" for option in self.candidate])

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "status": self.status,
            "scope": self.boundary,
            "note": self.note,
            "recipe": self.recipe,
            "candidate": self.candidate,
            "findings": [asdict(finding) for finding in self.findings],
            "case": self.plan.result.as_dict() if self.plan else None,
            "left_out": self.plan.notes if self.plan else (),
        }

    def export(self, directory: str | Path) -> Path:
        """Write report.json and trials.jsonl, plus recipe.patch and replay.json once certified.

        What an earlier decision left there is removed first, so a directory never pairs an old
        recipe with a newer report.
        """
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        clear(root)

        def dump(name: str, data: Any) -> None:
            text = json.dumps(data, indent=1, allow_nan=False)
            (root / name).write_text(text + "\n", encoding="utf-8")

        dump("report.json", self.as_dict())
        lines = [json.dumps(trial, allow_nan=False) + "\n" for trial in self.trials]
        (root / "trials.jsonl").write_text("".join(lines), encoding="utf-8")
        if self.label != CERTIFIED or self.plan is None:
            return root
        case, after = self.plan.case, apply(self.plan.options, self.recipe)
        full = tuple(map(str, case.context["options"]))  # with those that change no score
        # One option per line. A line break inside one could pose as a patch of another file.
        old, new = (
            [option if option.isprintable() else json.dumps(option) for option in listed]
            for listed in (full, apply(full, self.recipe))
        )
        patch = difflib.unified_diff(old, new, "a/options", "b/options", lineterm="")
        (root / "recipe.patch").write_text("\n".join(patch) + "\n", encoding="utf-8")
        locked = {k: v for k, v in case.context.items() if k != "options"}
        names = ("environment", "rollout_revision", "fixed_case", "routes")
        locked |= {name: getattr(case.evidence, name) for name in names}
        runs = [trial["run_id"] for trial in self.trials if trial.get("run_id")]
        # Start the job with these options, save a batch as NEW_RUN and judge it by the same limits.
        limits = shlex.quote(str(root / "replay.json"))
        again = f"rewardcheck parity check NEW_RUN --baseline {limits}"
        replay = {"label": self.label, "scope": self.boundary, "options": after, "locked": locked}
        dump(
            "replay.json", {**replay, "gate": asdict(self.plan.gate), "runs": runs, "again": again}
        )
        return root


def clear(directory: str | Path) -> None:
    """Remove what an earlier decision wrote, so that no error can leave its certificate behind."""
    for name in PRODUCTS:
        (Path(directory) / name).unlink(missing_ok=True)


def _amount(x: Any) -> TypeGuard[float]:
    return _is_num(x) and 0 <= x < math.inf


def _gaps(run: Trace) -> list[list[float]]:
    """The size of every gap, response by response."""
    scored = (zip(row.rollout, row.actor, row.mask, strict=True) for row in run.rows)
    return [[abs(c - a) for a, c, kept in row if kept] for row in scored]


def _beyond(run: Sequence[Sequence[float]], level: float) -> tuple[float, float]:
    """The share of the gaps beyond this level, and its variance from one response to the next."""
    hits = [(sum(gap > level for gap in own), len(own)) for own in run if own]
    size = sum(count for _, count in hits)
    rate = sum(hit for hit, _ in hits) / size
    spread = sum(((hit - rate * count) / size) ** 2 for hit, count in hits)
    return rate, spread * len(hits) / (len(hits) - 1) if len(hits) > 1 else math.inf


def _worse(was: Sequence[Sequence[float]], now: Sequence[Sequence[float]], *levels: float) -> str:
    """FAIL if more of the gaps lie beyond the first level now, UNKNOWN if that may be chance.

    The tokens of a response share its noise, so a few loud responses can look like a wider run.
    The other levels help to tell the two apart.
    """
    (one, _), (two, _) = _beyond(was, levels[0]), _beyond(now, levels[0])
    m, n = (sum(map(len, run)) for run in (was, now))
    shared = (one * m + two * n) / (m + n)
    if two - one <= 3 * math.sqrt(shared * (1 - shared) * (1 / m + 1 / n)):
        return ""
    for level in levels:
        (one, noise), (two, more) = _beyond(was, level), _beyond(now, level)
        if two - one > 3 * math.sqrt(noise + more):
            return "FAIL"
    return "UNKNOWN"


def _answers(run: Trace) -> list[tuple[float, ...]]:
    """The engine's scores of each response, without what the mask leaves out."""
    return [
        tuple(a for a, kept in zip(row.rollout, row.mask, strict=True) if kept) for row in run.rows
    ]


def _reused(run: Trace, known: set[tuple[float, ...]]) -> int:
    """How many responses come from an earlier run, if that is more than drawing again explains.

    An engine draws an answer again with the odds its own scores give it. New weights change the
    scores as well.
    """
    again = [own for own in _answers(run) if own in known]
    ways = math.log(math.comb(len(run.rows), len(again)))
    return len(again) if -sum(map(sum, again)) - ways > -math.log(CHANCE) else 0


def _size(rows: Sequence[Row]) -> float:
    """Median length of the prompts, which a holdout has to record in full."""
    return median(len(row.context or ()) for row in rows)


def verify_r3(
    control: Trace,
    replay: Trace,
    rollback: Trace,
    *,
    gate: Gate,
    validation: Validation,
    min_throughput: float = 0.95,
    max_peak_gib: float | None = None,
    buckets: Sequence[str] = ("short", "long"),
) -> Decision:
    """Certify the option only when it also holds on new prompts, after an update and in cost."""
    return _certify(
        control, replay, rollback, gate=gate, validation=validation, buckets=buckets,
        min_throughput=min_throughput, max_peak_gib=max_peak_gib,
        assess=lambda run: check(run, gate=gate),
    )  # fmt: skip


def _certify(
    control: Trace, replay: Trace, rollback: Trace, *, gate: Gate, validation: Validation,
    min_throughput: float, max_peak_gib: float | None, buckets: Sequence[str],
    assess: Callable[[Trace], Result],
) -> Decision:  # fmt: skip
    check_limits(buckets, min_throughput, max_peak_gib)
    findings = list(_effect(control, replay, rollback, gate, assess).findings)
    home, recipe = control.evidence, replay.evidence.recipe_id
    ran = {run.evidence.run_id for run in (control, replay, rollback)}
    asked = {row.context for row in control.rows}
    known, routes = set(_answers(control)), {home.routes}

    def say(status: str, name: str, reason: str) -> None:
        findings.append(Finding(status, name, reason=reason))

    def judge(name: str, run: Trace, *, changed: bool, updated: bool = False) -> Result:
        """Judge a fresh capture, and make sure it is one and ran as it should."""
        evidence = run.evidence
        if any(row.tokens is None or row.context is None for row in run.rows):
            say("UNKNOWN", name, "missing prompt or response token IDs")
        if evidence.recipe_id is None or (evidence.recipe_id == recipe) != changed:
            say("UNKNOWN", name, f"recipe_id {evidence.recipe_id!r} is not the one to test here")
        if evidence.run_id is None or evidence.run_id in ran:
            say("UNKNOWN", name, f"run_id {evidence.run_id!r} is not a run of its own")
        if changed and evidence.routes is None:
            say("UNKNOWN", name, "holds no complete record of the experts to replay")
        elif changed and layers_of(evidence.routes) != layers_of(replay.evidence.routes):
            say("UNKNOWN", name, "holds experts of other layers than the case")
        if evidence.environment != home.environment:
            say("UNKNOWN", name, f"ran in another environment: {evidence.environment}")
        if (
            updated
            and evidence.updates is not None
            and not (type(evidence.updates) is int and evidence.updates > 0)
        ):
            say("UNKNOWN", name, "the capture records no optimizer step before it")
        if (evidence.rollout_revision != home.rollout_revision) != updated:
            when = "from before the update" if updated else f"{evidence.rollout_revision}"
            say("UNKNOWN", name, f"captured with the weights {when}")
        for promise in ("raw_t1_unfiltered", "transform", "bitwise", "selected"):
            if (now := getattr(evidence, promise)) != (then := getattr(home, promise)):
                say("UNKNOWN", name, f"declares {promise}={now}, the case {promise}={then}")
        if count := _reused(run, known):
            reason = f"holds the engine scores of an earlier run in {count} of {len(run.rows)} "
            reason += "responses. Let the engine answer the prompts itself, with another seed if "
            say("UNKNOWN", name, reason + "it is deterministic")
        elif evidence.routes is not None and evidence.routes in routes:
            say("UNKNOWN", name, "names the experts of an earlier run")
        ran.add(evidence.run_id)
        known.update(_answers(run))
        routes.add(evidence.routes)
        return assess(run)

    tested = [b for b in buckets if validation.holdout.get(b) and validation.holdout[b][0].rows]
    for bucket in buckets:
        name, pair = f"holdout_{bucket}", validation.holdout.get(bucket)
        if pair is None:
            say("UNKNOWN", name, "not measured")
            continue
        was, now = judge(name, pair[0], changed=False), judge(name, pair[1], changed=True)
        ours, theirs = (Counter(row.context for row in run.rows) for run in pair)
        if None in asked | ours.keys() | theirs.keys():
            say("UNKNOWN", name, "the prompts are not recorded, so they may not be new")
        elif asked & (ours.keys() | theirs.keys()):
            say("UNKNOWN", name, "some prompts were used before, so this is no new test")
        elif ours != theirs:
            say("UNKNOWN", name, "the two configurations did not answer the same prompts as often")
        asked |= ours.keys() | theirs.keys()
        if problem := control_problem(pair[0], was, gate):
            say("UNKNOWN", name, f"the original could not be judged: {problem}")
        elif not now.ok:
            say(now.status, name, f"outside the limits with the recipe: {now.findings[0]}")
        else:
            first, second = map(_gaps, pair)
            old, new = (result.metrics["all tokens"].p99 for result in (was, now))
            middle, reason = median(gap for own in first for gap in own), now.findings[-1].reason
            if status := _worse(first, second, gate.tail):
                reason = "the recipe leaves more large gaps than the original"
            elif status := _worse(first, second, 1.5 * old, middle):
                reason = f"the recipe widens the gaps, p99 from {old:.3g} to {new:.3g}"
            if status == "UNKNOWN":
                reason += ", though a few responses may explain it: test new prompts"
            say(status or "PASS", name, reason)
    sizes = [_size(validation.holdout[b][0].rows) for b in ("short", "long") if b in tested]
    if len(sizes) == 2 and not sizes[0] < sizes[1]:
        reason = f"half of the short prompts have {sizes[0]:g} tokens or more, of the long ones "
        say("UNKNOWN", "holdout_long", f"{reason}{sizes[1]:g}")
    if validation.production_batch is not True:
        say("UNKNOWN", "holdout_batch", "not shown: the holdout ran at the production batch size")

    if validation.after_update is None:
        say("UNKNOWN", "after_update", "not measured")
    else:
        late = judge("after_update", validation.after_update, changed=True, updated=True)
        say(late.status, "after_update", late.findings[0].reason)
    loss = validation.loss_inputs
    if loss and not any(
        f.check in LOSS or (f.status != "PASS" and f.check in LOSS_ERRORS) for f in loss.findings
    ):
        loss = None  # it checked something else
    for shown, claim in (
        (validation.update_finite, "the update is finite"),
        (validation.weights_changed, "the update changed the weights"),
        (
            {"PASS": True, "UNKNOWN": None}.get(loss.status, False) if loss else None,
            "the loss inputs follow their rule",
        ),
    ):
        status = "PASS" if shown is True else "FAIL" if shown is False else "UNKNOWN"
        say(status, "training_step", claim if status == "PASS" else f"not shown: {claim}")

    speed, peak = validation.tokens_per_s, validation.peak_gib
    speed = speed if isinstance(speed, Mapping) else {}
    before, now_at = speed.get("original"), speed.get("recipe")
    if not (_amount(before) and _amount(now_at) and before):
        say("UNKNOWN", "throughput", "tokens_per_s of original and recipe not measured")
    else:
        kept, reason = now_at / before, "share of the original throughput"
        status = "PASS" if kept >= min_throughput else "FAIL"
        findings.append(Finding(status, "throughput", "", min_throughput, kept, reason))
        if validation.equal_work is not True:
            say("UNKNOWN", "throughput", "not shown: both were timed at equal work")
    if max_peak_gib is None or not (_amount(peak) and peak):
        say("UNKNOWN", "peak_memory", "no limit given" if max_peak_gib is None else "not measured")
    else:
        status = "PASS" if peak <= max_peak_gib else "FAIL"
        findings.append(Finding(status, "peak_memory", "", max_peak_gib, peak, "GiB"))
    scope = f"R3 recipe {recipe}, weights {home.rollout_revision}, environment "
    scope += f"{home.environment}, holdout {' and '.join(buckets)}"
    sound = Report(tuple(findings)).ok
    note = (
        "holds for these versions, machines, inputs and limits, and nothing else" if sound else ""
    )
    return Decision(tuple(findings), scope, note, CERTIFIED if sound else UNCHANGED)


class LocalRunner:
    """Reads runs your own system already carried out. It never starts a process.

    Each step is a directory below root with receipt.json, which holds gpu_minutes and the plain
    values a step asks for. A capture is stored next to it with parity.save, other results are
    prefill.json, prefill_again.json, actor_again.json and layers.jsonl.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _receipt(self, step: Step) -> dict[str, Any] | None:
        path = self.root / step.name / "receipt.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        return data if isinstance(data, dict) else None

    def estimate(self, step: Step) -> float | None:
        receipt = self._receipt(step)
        return None if receipt is None else receipt.get("gpu_minutes")

    def run(self, step: Step) -> Mapping[str, Any]:
        home = self.root / step.name
        found = {**(self._receipt(step) or {}), **rescored(home)}
        if (home / "layers.jsonl").exists():
            found["layers"] = home / "layers.jsonl"
        if (home / "manifest.json").exists():
            found["trace"] = load(home)
        return found


def _shown(result: Result) -> dict[str, Any]:
    """What a run measured, what it lacked and what comes next. The limits are the same for all."""
    return {name: value for name, value in result.as_dict().items() if name != "gate"}


def _receipt(got: Mapping[str, Any]) -> dict[str, Any]:
    """The plain values a run came back with, as text where JSON has no name for one."""

    def plain(value: Any) -> Any:
        try:
            return json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError):
            return str(value)

    left_out = ("trace", "layers", "options", *LATER)
    return {name: plain(value) for name, value in got.items() if name not in left_out}


class _Stop(Exception):
    """Why a plan ends at a step, and what that leaves open."""

    def __init__(self, reason: str, status: str = "UNKNOWN", findings: Sequence[Finding] = ()):
        super().__init__(reason)
        self.status, self.findings = status, findings


def _launch(step: Step, runner: Runner | None, left: float) -> dict[str, Any]:
    """Run one step within what is left of the budget."""
    cost = None if runner is None else runner.estimate(step)
    if runner is None or not _amount(cost):
        raise _Stop("no runner or no cost estimate")
    if not cost <= left:
        raise _Stop(f"needs {cost:g} GPU minutes, {left:g} are left")
    got = {"gpu_minutes": cost, **runner.run(step)}
    if not _amount(got["gpu_minutes"]):
        raise TypeError("gpu_minutes must be a number of minutes")
    return got


def _ran(step: Step, listed: Any, source: str) -> tuple[str, ...]:
    """The options a run lists, if they are those of its step.

    Its prompts, seeds, length and start are its own business. The capture shows whether it
    answers new prompts, scores the case again and holds the weights of the case.
    """
    if not isinstance(listed, (list, tuple)):
        raise _Stop(f"the {source} does not list the options it ran with")
    ran, asked = (effective(options, OWN) for options in (effective(listed), step.options))
    if ran != asked:
        odd = sorted(set(ran) ^ set(asked)) or ["their order"]
        raise _Stop(f"the {source} ran with other options, see {odd[0]}")
    return effective(listed)


def _repeated(case: Trace, control: Trace, beyond: Sequence[tuple[str, int]]) -> int:
    """How many of these tokens are off again by at least half as much as in the case."""
    was, now = (
        {r.key: [c - a for a, c in zip(r.rollout, r.actor, strict=True)] for r in run.rows}
        for run in (case, control)
    )
    return sum(now[k][t] * math.copysign(1, was[k][t]) > abs(was[k][t]) / 2 for k, t in beyond)


def _examine(
    todo: Plan, step: Step, got: dict[str, Any], entry: dict[str, Any], checked: dict[int, Result]
) -> str:
    """Note what came back, and stop the plan where that is no evidence for its step.

    Returns what the step leaves open although the plan can go on.
    """
    later = {name: got[name] for name in LATER if name in got}
    if any(not isinstance(scores, Mapping) for scores in later.values()):
        raise _Stop("later scores must be listed by sample")
    if step.name == "prefill":
        given = got.get("prefill") or {}
        if left := [key for key in step.samples if not given.get(key)]:
            raise _Stop(f"no prefill scores for {', '.join(left)}")
        result = got["result"] = check(todo.case, gate=todo.gate, **later)
        entry |= _shown(result)
        if result.next_probe != CROSS:
            raise _Stop(f"the scores ask for {result.next_probe} first", "FAIL")
        if problem := control_problem(todo.case, result, todo.gate):
            raise _Stop(f"the prefill does not establish a comparison: {problem}")
        once = [name for name in LATER[1:] if not later.get(name)]
        return f"noise was not measured, {' and '.join(once)} did not come back" if once else ""
    if step.name == "layer_diff":
        wanted = got.get("expected") or {}
        if "layers" not in got:
            return "no layers were compared"
        layers = read_layers(got["layers"], **wanted)
        entry["layers"] = str(layers)
        gap = "" if wanted else "which layers and tensors were expected is not recorded"
        return "; ".join(filter(None, (gap, layers.note)))
    if step.name == "performance":
        entry["options_after"] = _ran(step, got.get("options"), "receipt")
        if (where := got.get("environment")) != todo.case.evidence.environment:
            raise _Stop(f"timed in another environment than the case: {where}")
        return ""
    trace = got.get("trace")
    if not isinstance(trace, Trace):
        raise _Stop("no capture came back")
    result = check(trace, gate=todo.gate, **later)
    entry |= {"run_id": trace.evidence.run_id, **_shown(result)}
    saved, fixed = trace.context.get("options"), step.name.startswith("r3_")
    for listed in (saved, got.get("options", saved)):  # the receipt may list them as well
        entry["options_after"] = _ran(step, listed, "capture")
        if not fixed and any(setting(str(o))[0] in STORED for o in listed or ()):
            raise _Stop("the capture replays stored responses, here the engine has to answer")
    evidence, home = trace.evidence, todo.case.evidence
    if evidence.run_id is not None and evidence.run_id == home.run_id:
        raise _Stop("the capture carries the run_id of the case, so it is no run of its own")
    if fixed:
        unlike = _unlike(todo.case, trace, "fixed_case")
        if len({evidence.fixed_case, home.fixed_case} - {None}) > 1:
            unlike.append("fixed_case is not the same")
        if unlike:
            raise _Stop(f"the capture is no run of this case: {unlike[0]}")
    if step.name == "r3_control":
        beyond = todo.result.beyond
        again = _repeated(todo.case, trace, beyond)
        if 2 * again <= len(beyond):
            reason = f"{again} of the {len(beyond)} failing tokens of the case fail again, so "
            raise _Stop(f"{reason}recording changes the failure or it comes and goes")
    # A numerical failure can be an eligible control. Bad repeat evidence cannot.
    if later:
        if trace.evidence.transform and ("prefill" in later or "prefill_again" in later):
            raise _Stop("prefill cannot be compared with transformed scores")
        if problem := control_problem(trace, result, todo.gate):
            if result.next_probe not in (NO_PREFILL, CROSS):
                raise _Stop(f"the scores measured later ask for {result.next_probe} first")
            raise _Stop(f"the scores measured later cannot be compared: {problem}")
    # Compared above, so these names need not be recorded. Those that are have to fit as well.
    names = {todo.options: "original", apply(todo.options, todo.recipe): "r3"}
    recipe = evidence.recipe_id or names.get(step.options, "record")
    evidence = replace(evidence, recipe_id=recipe, fixed_case=evidence.fixed_case or "the case")
    got["trace"] = replace(trace, evidence=evidence)
    checked[id(got["trace"])] = result
    return ""


def verify(
    todo: Plan, *, runner: Runner | None = None, budget_gpu_minutes: float = 0.0
) -> Decision:
    """Run the plan step by step within the budget, and stop when the evidence stops it.

    A step comes back as a mapping: trace for every capture, prefill, prefill_again and
    actor_again for the prefill step, layers for a comparator report and expected for the names
    and layers it should hold, weights_changed, update_finite and loss_inputs for after_update,
    production_batch for a holdout, tokens_per_s, equal_work, peak_gib, options and environment
    for performance. gpu_minutes is what it really cost. A capture lists the options it ran with
    in its context, and they have to be those of the step.
    """
    scope = f"plan for {todo.result.boundary}"
    if not todo.steps:
        reason = todo.notes[0] if todo.notes else "the plan holds no steps"
        return Decision((Finding(todo.result.status, "plan", reason=reason),), scope, plan=todo)
    findings, trials, remarks = list[Finding](), list[dict[str, Any]](), list[str]()
    done, left, stop = dict[str, dict[str, Any]](), budget_gpu_minutes, ""
    # Keep the exact checks (including repeats) for the traces held in done. The run IDs
    # come from the runner and are not known to be unique until certification finishes.
    checked: dict[int, Result] = {}

    def observed(run: Trace) -> Result:
        return checked[id(run)]

    shown = tuple[Finding, ...]()  # that replaying removes the failure of the case
    starts = list[list[tuple[str, str]]]()  # what the runs were started from
    if not budget_gpu_minutes > 0:
        stop = "no GPU minutes are granted"
        findings.append(Finding("UNKNOWN", "plan", reason=stop))
    for step in todo.steps:
        entry: dict[str, Any] = {"step": step.name, "samples": step.samples, "state": "not run"}
        entry |= {"options_before": todo.options, "options_after": step.options}
        trials.append(entry)
        if stop:
            entry["reason"] = stop
            continue
        try:
            got = done[step.name] = _launch(step, runner, left)
            entry |= {"state": "done", "gpu_minutes": got["gpu_minutes"]}
            entry["receipt"] = _receipt(got)
            left -= got["gpu_minutes"]
            if remark := _examine(todo, step, got, entry, checked):
                entry["open"] = remark
                remarks.append(f"{step.name}: {remark}")
            if step.name not in ("prefill", "layer_diff"):
                begun = by_name(entry["options_after"]).items()
                starts.append(sorted(pair for pair in begun if START.fullmatch(pair[0])))
                if starts[-1] != starts[0]:
                    raise _Stop("started from another checkpoint than the runs before it")
            if step.name == "r3_rollback":
                effect = _effect(*_trio(done), todo.gate, observed)
                entry["r3"] = str(effect)
                if not effect.ok:
                    reason = "replaying the experts is not supported by this batch"
                    raise _Stop(reason, findings=effect.findings)
                shown = effect.findings
            if left < -1e-9:
                raise _Stop(f"took {-left:g} GPU minutes more than the budget")
        except _Stop as why:
            stop = entry["reason"] = f"{step.name}: {why}"
            findings += why.findings or [Finding(why.status, step.name, reason=str(why))]
        except Exception as error:
            if debugging():
                raise
            stop = entry["reason"] = f"{step.name} failed with {type(error).__name__}"
            entry["state"] = "failed"
            findings.append(Finding("ERROR", step.name, reason=stop))
    todo = replace(todo, result=done.get("prefill", {}).get("result", todo.result))
    if stop or "r3_rollback" not in done:
        findings = findings or [Finding("UNKNOWN", "plan", reason="no option was tried")]
        return Decision(
            (*shown, *findings), scope, "; ".join(remarks), trials=tuple(trials), plan=todo,
            candidate=todo.recipe if shown else (),
        )  # fmt: skip
    pairs = {
        b: [done[f"holdout_{b}_{side}"] for side in ("original", "recipe")] for b in todo.buckets
    }
    late, cost = done["after_update"], done["performance"]
    validation = Validation(
        holdout={b: (one["trace"], two["trace"]) for b, (one, two) in pairs.items()},
        production_batch=all(
            run.get("production_batch") is True for p in pairs.values() for run in p
        ),
        after_update=late["trace"],
        update_finite=late.get("update_finite"),
        weights_changed=late.get("weights_changed"),
        loss_inputs=_loss_inputs(late.get("loss_inputs")),
        tokens_per_s=cost.get("tokens_per_s"),
        equal_work=cost.get("equal_work"),
        peak_gib=cost.get("peak_gib"),
    )
    decision = _certify(
        *_trio(done), gate=todo.gate, validation=validation, buckets=todo.buckets, assess=observed,
        min_throughput=todo.min_throughput, max_peak_gib=todo.max_peak_gib,
    )  # fmt: skip
    note = "; ".join(filter(None, (decision.note, *remarks, untested(todo.result.job_differs))))
    decision = replace(decision, note=note, trials=tuple(trials), plan=todo)
    if decision.label == CERTIFIED:
        return replace(decision, recipe=todo.recipe)
    return replace(decision, candidate=todo.recipe)


def _trio(done: Mapping[str, Mapping[str, Any]]) -> tuple[Trace, Trace, Trace]:
    control, replay, rollback = (done[f"r3_{name}"]["trace"] for name in TRIO)
    return control, replay, rollback


def _loss_inputs(value: Any) -> Report | None:
    """A report from this package, or the one a receipt stored as plain JSON."""
    if isinstance(value, Report):
        return value
    try:
        return Report(tuple(Finding(**finding) for finding in value["findings"]))
    except (KeyError, TypeError):
        return None  # a bare "true" names no rule
