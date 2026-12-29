"""rewardcheck parity: judge saved cases from a shell or a CI job. No trainer is imported."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

from . import parity
from .parity.compare import PROMPTS, _capture
from .parity.demo import demo
from .parity.recipe import KINDS, bind_inputs, bound_before, check_saved
from .parity.storage import rescored
from .parity.trials import clear
from .report import debugging

EXIT = {"PASS": 0, "FAIL": 1, "UNKNOWN": 2, "ERROR": 3}


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)  # argparse would exit with 2, which means missing evidence
        self.exit(EXIT["ERROR"], f"{self.prog}: {message}\n")


def _parser() -> argparse.ArgumentParser:
    top = _Parser(prog="rewardcheck", description=__doc__)
    commands = top.add_subparsers(required=True, metavar="parity")
    group = commands.add_parser("parity", help="compare engine and trainer log probabilities")
    codes = "exit codes: 0 pass, 1 contradiction, 2 missing evidence, 3 error"
    group.epilog = codes
    actions = group.add_subparsers(required=True, metavar="ACTION")

    def add(name: str, text: str) -> argparse.ArgumentParser:
        action = actions.add_parser(name, help=text, description=text, epilog=codes)
        action.set_defaults(action=name)
        return action

    replay = add("demo", "replay one sampling mismatch offline, no trainer or files needed")
    replay.epilog = "0 reproduces both expected results, 3 indicates a replay error"
    one = add("check", "judge a case and write report.json next to it")
    one.add_argument("run", type=Path, help="directory written by parity.save")
    one.add_argument("--baseline", type=Path, help="limits written by the baseline action")
    one.add_argument("--max-p99", type=float, help="or set the limits by hand")
    one.add_argument("--max-tail-rate", type=float, help="share of tokens beyond a factor of 2")
    one.add_argument("--max-gap", type=float, help="absolute log probability gap on any token")
    prompts = f"different prompts a pass needs, default: {PROMPTS}"
    one.add_argument("--min-prompts", type=int, help=prompts)
    one.add_argument("--before", type=Path, help="the same job captured before its first update")

    healthy = add("baseline", "derive limits from healthy cases of one environment")
    healthy.add_argument("runs", type=Path, nargs="+")
    healthy.add_argument(
        "--holdout",
        type=Path,
        action="append",
        default=[],
        help="require a fresh healthy case to pass the fixed limits, repeatable",
    )
    healthy.add_argument("--margin", type=float, default=1.5)
    healthy.add_argument("--min-prompts", type=int, default=PROMPTS, help=prompts)
    healthy.add_argument("--output", type=Path, default=Path("healthy.json"))

    todo = add("plan", "list the measurements worth paying for, 0 means the worklist was written")
    todo.add_argument("run", type=Path)
    todo.add_argument("--baseline", type=Path, help="default: the limits in report.json")
    todo.add_argument("--before", type=Path, help="default: pre-update capture used by check")
    todo.add_argument("--allow", default=",".join(KINDS), help="comma separated, default: all")
    todo.add_argument("--min-throughput", type=float, default=0.95, help="share to keep")
    todo.add_argument("--max-peak-gib", type=float, help="memory limit, required to certify")
    todo.add_argument("--output", type=Path, default=Path("plan.json"))

    judge = add("verify", "judge the runs a plan asked for and export the decision")
    judge.add_argument("plan", type=Path)
    judge.add_argument("--runner", choices=["local"], help="local reads runs you carried out")
    judge.add_argument("--gpu-minutes", type=float, default=0.0, help="budget, default: 0")
    judge.add_argument("--trials", type=Path, help="default: trials next to the case")
    judge.add_argument("--output", type=Path, default=Path("artifacts"))

    copy = add("share", "copy a case without the token IDs that spell its text and the options")
    copy.add_argument("run", type=Path)
    copy.add_argument("--output", type=Path, required=True, help="a new directory")
    return top


def _home(run: Path) -> Path:
    return run if run.is_dir() else run.parent


def _limits(args: argparse.Namespace) -> parity.Gate | None:
    limits = args.max_p99, args.max_tail_rate
    manual = any(x is not None for x in (*limits, args.min_prompts, args.max_gap))
    if args.baseline and manual:
        raise ValueError("give either --baseline or limits, not both")
    if None in limits and manual:
        raise ValueError("--max-p99 and --max-tail-rate belong together")
    if args.baseline:
        return parity.Gate.load(args.baseline)
    few = PROMPTS if args.min_prompts is None else args.min_prompts
    return None if None in limits else parity.Gate(*limits, min_prompts=few, max_gap=args.max_gap)


def _check(args: argparse.Namespace) -> int:
    report = _home(args.run) / "report.json"
    try:
        gate = _limits(args)
    finally:
        report.unlink(missing_ok=True)  # an error must not leave an earlier verdict behind
    result = check_saved(parity.load(args.run), args.run, gate, args.before)
    data = result.as_dict()
    data["inputs"] = bind_inputs(args.run, args.before, data["gate"])
    text = json.dumps(data, indent=1, allow_nan=False)
    report.write_text(text + "\n", encoding="utf-8")
    print(result)
    return EXIT[result.status]


def _baseline(args: argparse.Namespace) -> int:
    runs = [parity.load(run) for run in args.runs]
    gate = parity.calibrate(runs, margin=args.margin, min_prompts=args.min_prompts)
    # Check the repeats against the derived limits before publishing a healthy baseline.
    face = replace(gate, runs=(), captures=())
    for path, case in zip(args.runs, runs, strict=True):
        if later := rescored(_home(path)):
            report = parity.check(case, gate=face, **later)
            if not report.ok:
                raise ValueError(f"cannot calibrate on this run with repeat scores:\n{report}")
    tested: set[str | None] = set()
    captures: set[str] = set()
    for path in args.holdout:
        case = parity.load(path)
        report = check_saved(case, path, gate, None)
        if not report.ok:
            print(f"held-out case did not pass, baseline unchanged\n{report}")
            return EXIT[report.status]
        if case.evidence.run_id in tested or (stamp := _capture(case)) in captures:
            raise ValueError("holdouts need distinct run IDs and score captures")
        tested.add(case.evidence.run_id)
        captures.add(stamp)
    if tested:
        print(f"{len(tested)} held-out cases passed")
    gate.save(args.output)
    print(f"{args.output}: p99 {gate.max_p99:.3g}, {gate.max_tail_rate:.2%} beyond x{gate.ratio:g}")
    return EXIT["PASS"]


def _plan(args: argparse.Namespace) -> int:
    report = _home(args.run) / "report.json"
    data = {}
    if report.exists() and not (args.baseline and args.before):
        data = json.loads(report.read_text(encoding="utf-8"))
    if args.baseline:
        gate = parity.Gate.load(args.baseline)
    elif data.get("gate"):
        gate = parity.Gate(**data["gate"])
    else:
        raise ValueError("no limits, run check with --baseline first or pass --baseline here")
    before = args.before
    if data:
        recorded = bound_before(args.run, data, "report")
        before = before or recorded
    case = parity.load(args.run)
    result = check_saved(case, args.run, gate, before)
    todo = parity.plan(
        case, result, allow=args.allow.split(","),
        min_throughput=args.min_throughput, max_peak_gib=args.max_peak_gib,
    )  # fmt: skip
    todo.save(args.output, args.run, before=before)
    print(todo)
    return EXIT["PASS" if todo.steps or result.ok else "UNKNOWN"]


def _verify(args: argparse.Namespace) -> int:
    clear(args.output)
    todo = parity.Plan.load(args.plan)
    case = args.plan.parent / json.loads(args.plan.read_text(encoding="utf-8"))["case"]
    trials = args.trials or _home(case) / "trials"
    runner = parity.LocalRunner(trials) if args.runner else None
    decision = parity.verify(todo, runner=runner, budget_gpu_minutes=args.gpu_minutes)
    decision.export(args.output)
    print(decision)
    return EXIT[decision.status]


def _share(args: argparse.Namespace) -> int:
    print(parity.share(args.run, args.output).parent)
    return EXIT["PASS"]


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    actions = {"check": _check, "baseline": _baseline, "plan": _plan, "verify": _verify}
    actions["share"] = _share
    try:
        return demo() if args.action == "demo" else actions[args.action](args)
    except Exception as error:  # noqa: BLE001 - raising ends in 1, which means a contradiction
        if debugging():
            traceback.print_exc()
        print(f"rewardcheck: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT["ERROR"]


if __name__ == "__main__":
    sys.exit(main())
