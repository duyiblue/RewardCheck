"""Judge the runs a plan asked for, and certify an option only when every check holds."""

from __future__ import annotations

import difflib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, TypeGuard

from ..gae import _is_num
from ..report import Finding, Report, debugging
from .capture import Trace, place
from .compare import Gate, Result, check
from .layers import read_layers
from .recipe import Plan, Runner, Step, apply, check_limits
from .storage import LATER, load, rescored
from .triage import CROSS, NO_PREFILL

CERTIFIED, UNCHANGED = "COMPATIBLE_ON_PROBES", "KEEP_ORIGINAL"
PRODUCTS = ("report.json", "trials.jsonl", "recipe.patch", "replay.json")
TRIO = ("control", "replay", "rollback")


def _unlike(ours: Trace, theirs: Trace, *free: str) -> list[str]:
    """What differs between two runs that score the same responses, apart from free evidence."""
    if [row.key for row in ours.rows] != [row.key for row in theirs.rows]:
        return ["the runs hold different samples"]
    found = []
    for one, two in zip(ours.rows, theirs.rows, strict=True):
        text = ((one.tokens, two.tokens), (one.context, two.context), (one.prompt, two.prompt))
        if one.mask != two.mask or any(x != y for x, y in text if None not in (x, y)):
            found.append(f"{place(one.key)} has other tokens or another mask")
            continue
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
    results = {name: check(run, gate=gate) for name, run in runs.items()}
    for name, result in results.items():
        if result.status == "UNKNOWN" or not result.metrics:
            unknown(f"the {name} could not be judged: {result.findings[0].reason}")
        elif result.status == "FAIL" and name != "replay" and result.next_probe != NO_PREFILL:
            unknown(f"the {name} fails for a reason of its own, see to {result.next_probe} first")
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
    tokens_per_s: Mapping[str, float] | None = None  # "original" and "recipe" at equal work
    peak_gib: float | None = None


@dataclass(frozen=True)
class Decision(Report):
    """What the measurements allow. Only COMPATIBLE_ON_PROBES comes with a recipe."""

    label: str = UNCHANGED
    recipe: tuple[str, ...] = ()
    trials: tuple[Mapping[str, Any], ...] = ()
    plan: Plan | None = None

    def __str__(self) -> str:
        return f"{self.label} {super().__str__()}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "status": self.status,
            "scope": self.boundary,
            "note": self.note,
            "recipe": self.recipe,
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
        case, before = self.plan.case, self.plan.options
        after = apply(before, self.recipe)
        # One option per line. A line break inside one could pose as a patch of another file.
        old, new = ([o if o.isprintable() else json.dumps(o) for o in x] for x in (before, after))
        patch = difflib.unified_diff(old, new, "a/options", "b/options", lineterm="")
        (root / "recipe.patch").write_text("\n".join(patch) + "\n", encoding="utf-8")
        locked = {k: v for k, v in case.context.items() if k != "options"}
        names = ("environment", "rollout_revision", "fixed_case", "routes")
        locked |= {name: getattr(case.evidence, name) for name in names}
        runs = [trial["run_id"] for trial in self.trials if trial.get("run_id")]
        again = "rewardcheck parity check RUN --baseline healthy.json"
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


def _worse(original: Result, recipe: Result) -> bool:
    """Whether the recipe leaves a larger share of large gaps than sampling noise explains."""
    was, now = original.metrics["all tokens"], recipe.metrics["all tokens"]
    count = was.tokens + now.tokens
    shared = (was.tail_rate * was.tokens + now.tail_rate * now.tokens) / count
    spread = math.sqrt(shared * (1 - shared) * (1 / was.tokens + 1 / now.tokens))
    return now.tail_rate - was.tail_rate > 3 * spread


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
    check_limits(buckets, min_throughput, max_peak_gib)
    findings = list(evaluate_r3(control, replay, rollback, gate=gate).findings)
    home, recipe = control.evidence, replay.evidence.recipe_id
    ran = {run.evidence.run_id for run in (control, replay, rollback)}
    asked = {row.context for row in control.rows}
    known = {row.rollout for row in control.rows}  # an update cannot leave every score as it was

    def say(status: str, name: str, reason: str) -> None:
        findings.append(Finding(status, name, reason=reason))

    def judge(name: str, run: Trace, *, changed: bool, updated: bool = False) -> Result:
        """Judge a fresh capture, and make sure it is one and ran as it should."""
        evidence = run.evidence
        if evidence.recipe_id is None or (evidence.recipe_id == recipe) != changed:
            say("UNKNOWN", name, f"recipe_id {evidence.recipe_id!r} is not the one to test here")
        if evidence.run_id is None or evidence.run_id in ran:
            say("UNKNOWN", name, f"run_id {evidence.run_id!r} is not a run of its own")
        if evidence.environment != home.environment:
            say("UNKNOWN", name, f"ran in another environment: {evidence.environment}")
        if (evidence.rollout_revision != home.rollout_revision) != updated:
            when = "from before the update" if updated else f"{evidence.rollout_revision}"
            say("UNKNOWN", name, f"captured with the weights {when}")
        if updated and all(row.rollout in known for row in run.rows):
            say("UNKNOWN", name, "holds the engine scores of an earlier run")
        ran.add(evidence.run_id)
        known.update(row.rollout for row in run.rows)
        return check(run, gate=gate)

    for bucket in buckets:
        name, pair = f"holdout_{bucket}", validation.holdout.get(bucket)
        if pair is None:
            say("UNKNOWN", name, "not measured")
            continue
        was, now = judge(name, pair[0], changed=False), judge(name, pair[1], changed=True)
        ours, theirs = ({row.context for row in run.rows} for run in pair)
        if None in asked | ours | theirs:
            say("UNKNOWN", name, "the prompts are not recorded, so they may not be new")
        elif asked & (ours | theirs):
            say("UNKNOWN", name, "some prompts were used before, so this is no new test")
        elif ours != theirs:
            say("UNKNOWN", name, "the two configurations answered different prompts")
        asked |= ours | theirs
        if was.status == "UNKNOWN" or not was.metrics:
            say("UNKNOWN", name, f"the original could not be judged: {was.findings[0].reason}")
        elif not now.ok:
            say(now.status, name, f"outside the limits with the recipe: {now.findings[0]}")
        elif _worse(was, now):
            say("FAIL", name, "the recipe leaves more large gaps than the original")
        else:
            say("PASS", name, now.findings[-1].reason)
    if validation.production_batch is not True:
        say("UNKNOWN", "holdout_batch", "not shown: the holdout ran at the production batch size")

    if validation.after_update is None:
        say("UNKNOWN", "after_update", "not measured")
    else:
        late = judge("after_update", validation.after_update, changed=True, updated=True)
        say(late.status, "after_update", late.findings[0].reason)
    loss = validation.loss_inputs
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


def _examine(todo: Plan, step: Step, got: dict[str, Any], entry: dict[str, Any]) -> None:
    """Note what came back, and stop the plan where that is no evidence for its step."""
    later = {name: got.get(name) for name in LATER}
    if step.name == "prefill":
        given = got.get("prefill") or {}
        if left := [key for key in step.samples if not given.get(key)]:
            raise _Stop(f"no prefill scores for {', '.join(left)}")
        result = got["result"] = check(todo.case, gate=todo.gate, **later)
        entry |= {"next_probe": result.next_probe, "note": result.note}
        if result.next_probe != CROSS:
            raise _Stop(f"the scores ask for {result.next_probe} first", "FAIL")
    if step.name == "layer_diff" and "layers" in got:
        entry["layers"] = str(read_layers(got["layers"]))
    if step.name in ("prefill", "layer_diff", "performance"):
        return
    trace = got.get("trace")
    if not isinstance(trace, Trace):
        raise _Stop("no capture came back")
    alone = check(trace, gate=todo.gate)
    entry |= {"run_id": trace.evidence.run_id, "status": alone.status}
    saved = trace.context.get("options")
    for ran in (saved, got.get("options", saved)):  # the receipt may list them as well
        if not isinstance(ran, (list, tuple)):
            raise _Stop("the capture does not list the options it ran with")
        if tuple(ran) != step.options:
            odd = sorted(set(map(str, ran)) ^ set(step.options)) or ["their order"]
            raise _Stop(f"the capture ran with other options, see {odd[0]}")
    if step.name.startswith("r3_") and (unlike := _unlike(todo.case, trace, "fixed_case")):
        raise _Stop(f"the capture is no run of this case: {unlike[0]}")
    if any(value is not None for value in later.values()):
        second = check(trace, gate=todo.gate, **later)
        if alone.ok and not second.ok:
            raise _Stop("the scores measured later contradict this capture")
        if not alone.ok and second.next_probe not in (alone.next_probe, CROSS):
            raise _Stop(f"the scores measured later ask for {second.next_probe} first")
    # Compared above, so these names need not be recorded by hand.
    names = {todo.options: "original", apply(todo.options, todo.recipe): "r3"}
    recipe = names.get(step.options, "record")
    evidence = replace(trace.evidence, recipe_id=recipe, fixed_case="the case")
    got["trace"] = replace(trace, evidence=evidence)


def verify(
    todo: Plan, *, runner: Runner | None = None, budget_gpu_minutes: float = 0.0
) -> Decision:
    """Run the plan step by step within the budget, and stop when the evidence stops it.

    A step comes back as a mapping: trace for every capture, prefill, prefill_again and
    actor_again for the prefill step, layers for a comparator report, weights_changed,
    update_finite and loss_inputs for after_update, tokens_per_s and peak_gib for performance,
    production_batch for a holdout. gpu_minutes is what it really cost. A capture lists the
    options it ran with in its context, and they have to be those of the step.
    """
    scope = f"plan for {todo.result.boundary}"
    if not todo.steps:
        reason = todo.notes[0] if todo.notes else "the plan holds no steps"
        return Decision((Finding(todo.result.status, "plan", reason=reason),), scope, plan=todo)
    findings, trials = list[Finding](), list[dict[str, Any]]()
    done, left, stop = dict[str, dict[str, Any]](), budget_gpu_minutes, ""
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
            left -= got["gpu_minutes"]
            _examine(todo, step, got, entry)
            if step.name == "r3_rollback":
                effect = evaluate_r3(*_trio(done), gate=todo.gate)
                entry["r3"] = str(effect)
                if not effect.ok:
                    reason = "replaying the experts is not supported by this batch"
                    raise _Stop(reason, findings=effect.findings)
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
        return Decision(tuple(findings), scope, trials=tuple(trials), plan=todo)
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
        peak_gib=cost.get("peak_gib"),
    )
    decision = verify_r3(
        *_trio(done), gate=todo.gate, validation=validation, buckets=todo.buckets,
        min_throughput=todo.min_throughput, max_peak_gib=todo.max_peak_gib,
    )  # fmt: skip
    chosen = todo.recipe if decision.label == CERTIFIED else ()
    return replace(decision, recipe=chosen, trials=tuple(trials), plan=todo)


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
