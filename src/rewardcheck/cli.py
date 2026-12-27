"""rewardcheck parity: judge saved cases from a shell or a CI job. No trainer is imported."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from . import parity
from .parity.storage import rescored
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

    one = add("check", "judge a case and write report.json next to it")
    one.add_argument("run", type=Path, help="directory written by parity.save")
    one.add_argument("--baseline", type=Path, help="limits written by the baseline action")
    one.add_argument("--max-p99", type=float, help="or set the limits by hand")
    one.add_argument("--max-tail-rate", type=float, help="share of tokens beyond a factor of 2")

    healthy = add("baseline", "derive limits from healthy cases of one environment")
    healthy.add_argument("runs", type=Path, nargs="+")
    healthy.add_argument("--margin", type=float, default=1.5)
    healthy.add_argument("--output", type=Path, default=Path("healthy.json"))
    return top


def _home(run: Path) -> Path:
    return run if run.is_dir() else run.parent


def _check(args: argparse.Namespace) -> int:
    limits = args.max_p99, args.max_tail_rate
    if args.baseline and limits != (None, None):
        raise ValueError("give either --baseline or limits, not both")
    if (args.max_p99 is None) != (args.max_tail_rate is None):
        raise ValueError("--max-p99 and --max-tail-rate belong together")
    gate = parity.Gate.load(args.baseline) if args.baseline else None
    if args.max_p99 is not None:
        gate = parity.Gate(*limits)
    report = _home(args.run) / "report.json"
    report.unlink(missing_ok=True)  # an error must not leave an earlier verdict behind
    result = parity.check(parity.load(args.run), gate=gate, **rescored(_home(args.run)))
    text = json.dumps(result.as_dict(), indent=1, allow_nan=False)
    report.write_text(text + "\n", encoding="utf-8")
    print(result)
    return EXIT[result.status]


def _baseline(args: argparse.Namespace) -> int:
    gate = parity.calibrate([parity.load(run) for run in args.runs], margin=args.margin)
    gate.save(args.output)
    print(f"{args.output}: p99 {gate.max_p99:.3g}, {gate.max_tail_rate:.2%} beyond x{gate.ratio:g}")
    return EXIT["PASS"]


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    actions = {"check": _check, "baseline": _baseline}
    try:
        return actions[args.action](args)
    except Exception as error:
        if debugging():
            raise
        print(f"rewardcheck: {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT["ERROR"]


if __name__ == "__main__":
    sys.exit(main())
