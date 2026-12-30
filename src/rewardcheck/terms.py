"""Inspect and reconcile additive contributions recorded at one reward boundary."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ._arrays import Grid, _cell_problem, _coarse, _dims, _grid, _Half, _plain, _shared, _snapshot
from .report import Finding, Report

Spot = tuple[int, int]  # time, environment
Values = tuple[tuple[float | None, ...], ...]


@dataclass(frozen=True)
class Payment:
    """Expect a payment in the given direction exactly on the independent event steps."""

    eligible: Any
    direction: str = "positive"


@dataclass(frozen=True)
class Stats:
    """Population statistics over valid transitions. None means the denominator was absent."""

    mean: float
    mean_abs: float
    std: float
    abs_share: float | None
    peak: float
    peak_at: Spot
    epsilon: float
    active: int
    valid: int
    active_mean_abs: float | None
    active_peak: float | None
    dominant: int
    episodes_hit: int | None
    episodes: int | None
    paid: int | None
    eligible: int | None


@dataclass(frozen=True)
class Table(Mapping[str, Stats]):
    """Descriptive statistics, without an assertion about the trainer."""

    rows: Mapping[str, Stats]
    findings: tuple[Finding, ...] = ()

    def __getitem__(self, key: str) -> Stats:
        return self.rows[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __str__(self) -> str:
        def ratio(x: int | None, n: int | None) -> str:
            return "-" if n is None else f"{x}/{n}"

        magnitude = ["term", "mean", "mean abs", "std", "abs share"]
        activity = ["active", "eps", "active abs", "peak @ (t,env)"]
        counts = ["dominant", "episodes", "paid"]
        lines = [magnitude + activity + counts]
        for name, s in self.items():
            share = "-" if s.abs_share is None else f"{s.abs_share:.3%}"
            lines.append(
                [
                    name,
                    f"{s.mean:.5g}",
                    f"{s.mean_abs:.5g}",
                    f"{s.std:.5g}",
                    share,
                    ratio(s.active, s.valid),
                    f"{s.epsilon:g}",
                    "-" if s.active_mean_abs is None else f"{s.active_mean_abs:.5g}",
                    f"{s.peak:.5g} @ {s.peak_at}",
                    ratio(s.dominant, s.valid),
                    ratio(s.episodes_hit, s.episodes),
                    ratio(s.paid, s.eligible),
                ]
            )
        widths = [max(map(len, col)) for col in zip(*lines, strict=True)]
        text = [
            "  ".join(x.ljust(n) for x, n in zip(row, widths, strict=True)).rstrip()
            for row in lines
        ]
        return "\n".join([*text, *map(str, self.findings[:5])])


@dataclass(frozen=True)
class Result(Report):
    """Totals and absolute summation error bounds are time-major, with None at skipped cells."""

    metrics: Table = Table(MappingProxyType({}))
    totals: Values = ()
    tolerance: Values = ()

    @property
    def next_probe(self) -> str:
        """Suggest a capture point without changing the verdict."""
        status = self.status
        if self.ok:
            return ""
        if any(f.status == status and f.check == "reward_payment" for f in self.findings):
            return "Compare eligible events with payments at the same step, including resets."
        if status == "FAIL":
            return (
                "Read the signed contributions and total on the same side of scaling or clipping."
            )
        return "Check grid shapes, active steps, precision and the configured term names."

    @property
    def coverage(self) -> dict[str, str]:
        return {
            "sum": self._check_status("reward_sum"),
            "payments": self._check_status("reward_payment"),
        }


def _where(spot: Spot) -> str:
    return f"env={spot[1]} t={spot[0]}"


def _dominant(cell: tuple[float, ...]) -> int | None:
    """Compare exact magnitudes within one step. All denominators are powers of two."""
    ratios = [abs(x).as_integer_ratio() for x in cell]
    common = max(d for _, d in ratios)
    amounts = [n * (common // d) for n, d in ratios]
    largest = max(amounts)
    return amounts.index(largest) if 2 * largest > sum(amounts) else None


def _unknown(reason: str, check: str = "reward_input") -> Finding:
    return Finding("UNKNOWN", check, reason=reason)


class _Batch:
    """Convert each grid once. Missing cells must never become zero contributions."""

    def __init__(
        self,
        parts: Mapping[str, Any],
        mask: Any,
        time_major: bool,
        precision: str | None = None,
        rewards: Any = None,
    ):
        self.problems: list[Finding] = []
        self.time_major = time_major
        self.spots: list[Spot] = []
        self.parts: dict[str, Grid] = {}
        self.steps = self.envs = 0
        self.single = isinstance(precision, str) and precision == "float32"
        self.coarse: set[str] = set()
        self.mask_incomplete = False
        self.sources, self.rewards, self.precision = parts, rewards, precision
        self.snapshots: dict[int, Any] = {}
        self.actual = _snapshot(self.snapshots, rewards, logged=True)
        if (
            not isinstance(parts, Mapping)
            or not parts
            or not all(isinstance(k, str) and k.strip() for k in parts)
        ):
            self.problems.append(_unknown("supply at least one named contribution"))
            return
        raw = {name: _snapshot(self.snapshots, x, logged=True) for name, x in parts.items()}
        if not isinstance(time_major, bool):
            self.problems.append(_unknown("time_major must be boolean"))
            return
        shapes = Counter(d for x in raw.values() if (d := _dims(x, time_major)))
        if not shapes:
            self.problems.append(_unknown("use nonempty scalar grids and a boolean time_major"))
            return
        marks = _plain(mask)
        # A short or malformed first term must not choose the layout for the rest.
        dims = max(shapes, key=lambda d: (shapes[d], d))
        if len(shapes) > 1:
            for candidate in (self.actual, marks):
                if (shape := _dims(candidate, time_major)) and shape in shapes:
                    dims = shape
                    break
        self.steps, self.envs = dims
        self.spots = [(t, e) for t in range(self.steps) for e in range(self.envs)]
        if mask is not None:
            keep = self.read("mask", marks, flag=True)
            self.mask_incomplete = bool(self.problems)
            self.spots = [(t, e) for t, e in self.spots if keep and keep[t][e]]
        if not self.spots:
            self.problems.append(_unknown("no valid step to check"))
            return
        for name, x in raw.items():
            if grid := self.read(name, x, check="reward_sum"):
                self.parts[name] = grid

    def read(
        self, name: str, x: Any, *, flag: bool = False, check: str = "reward_input"
    ) -> Grid | None:
        grid = _grid(x, self.steps, self.envs, self.time_major)
        if grid is None:
            self.problems.append(
                _unknown(f"{name} needs steps={self.steps} envs={self.envs}", check)
            )
            return None
        for t, e in self.spots:
            value = grid[t][e]
            if not flag and isinstance(value, _Half) and name not in self.coarse:
                self.coarse.add(name)
                self.problems.append(_unknown(_coarse(name, value), check))
            status, why = _cell_problem(value, flag)
            if not status and self.single and not flag and 0 < abs(value) <= 2.0**-150:
                status, why = "UNKNOWN", "rounds to zero in float32"
            if status:
                self.problems.append(Finding(status, check, _where((t, e)), reason=f"{name} {why}"))
                grid[t][e] = None
        return grid

    def episodes(self, starts: Any, dones: Any) -> list[list[Spot]] | None:
        if starts is None and dones is None:
            return None
        before = len(self.problems)
        end = self.read("dones", _plain(dones), flag=True)
        begin = None if starts is None else self.read("episode_starts", _plain(starts), flag=True)
        if not end or len(self.problems) > before:
            return None
        complete: list[list[Spot]] = []
        current: dict[int, list[Spot]] = {}
        last: dict[int, int] = {}
        for t, e in self.spots:
            # A boundary hidden inside padding cannot establish a complete episode.
            adjacent = last.get(e) == t - 1
            if not adjacent:
                current.pop(e, None)
            first = bool(begin[t][e]) if begin else adjacent and bool(end[t - 1][e])
            if begin and adjacent and first != bool(end[t - 1][e]):
                self.problems.append(_unknown(f"episode boundaries disagree at {_where((t, e))}"))
                return None
            if first:
                current[e] = []
            if e in current:
                current[e].append((t, e))
                if end[t][e]:
                    complete.append(current.pop(e))
            last[e] = t
        return complete

    def payment(self, name: str, rule: Payment, eps: float) -> tuple[int | None, int | None]:
        check = "reward_payment"
        if (
            not isinstance(rule, Payment)
            or not isinstance(rule.direction, str)
            or rule.direction not in ("positive", "negative")
        ):
            self.problems.append(_unknown(f"{name} needs a positive or negative Payment", check))
            return None, None
        shared = _shared(rule.eligible, (self.sources[name], self.rewards))
        if shared:
            self.problems.append(_unknown(f"{name} needs an independent event capture", check))
        before = len(self.problems)
        flags = _snapshot(self.snapshots, rule.eligible)
        event = self.read(f"{name} eligibility", flags, flag=True, check=check)
        if event is None:
            return None, None
        paid = eligible = 0
        incomplete = self.mask_incomplete
        sign = 1 if rule.direction == "positive" else -1
        for t, e in self.spots:
            amount = self.parts[name][t][e]
            if event[t][e] is None or amount is None or isinstance(amount, _Half):
                incomplete = True
                continue
            due = bool(event[t][e])
            eligible += due
            if due and sign * amount > eps:
                paid += 1
            elif due or abs(amount) > eps:
                why = f"expected a {rule.direction} payment" if due else "unexpected payment"
                self.problems.append(
                    Finding("FAIL", check, _where((t, e)), observed=amount, reason=f"{name}: {why}")
                )
        if incomplete:
            self.problems.append(_unknown(f"incomplete payment evidence for {name}", check))
            return None, None
        if shared:
            return None, None
        if not eligible:
            self.problems.append(_unknown(f"{name} had no payment opportunities", check))
        elif len(self.problems) == before:
            self.problems.append(
                Finding("PASS", check, reason=f"{name} paid on {paid}/{eligible} eligible steps")
            )
        return paid, eligible

    def table(
        self, epsilon: Any, starts: Any, dones: Any, payments: Mapping[str, Payment] | None
    ) -> Table:
        rules = {} if payments is None else payments
        rows: dict[str, Stats] = {}
        episodes = self.episodes(starts, dones) if self.spots else None
        if not isinstance(rules, Mapping):
            self.problems.append(_unknown("payments must map terms to rules", "reward_payment"))
            rules = {}
        if isinstance(epsilon, Mapping) and epsilon.keys() - self.parts.keys():
            self.problems.append(_unknown("epsilon names an unrecorded term"))
        thresholds, payments_seen = {}, {}
        columns = {k: [g[t][e] for t, e in self.spots] for k, g in self.parts.items()}
        for name in columns:
            eps = _plain(epsilon.get(name, 0.0) if isinstance(epsilon, Mapping) else epsilon)
            if _cell_problem(eps, False)[0] or eps < 0:
                self.problems.append(_unknown(f"{name} needs a finite, nonnegative epsilon"))
                continue
            thresholds[name] = eps
            if name in rules:
                payments_seen[name] = self.payment(name, rules[name], eps)
        # A missing cell blocks one majority. An unreadable column blocks every majority.
        complete = bool(columns) and len(columns) == len(self.sources)
        cells = zip(*columns.values(), strict=True) if complete else ()
        dominant = Counter(_dominant(cell) for cell in cells if None not in cell)
        values = {k: v for k, v in columns.items() if k in thresholds and None not in v}
        # Scale before squaring and summing so large, finite inputs still have usable statistics.
        scale = max((abs(x) for v in values.values() for x in v), default=0) or 1.0
        mass = {name: math.fsum(abs(x) / scale for x in v) for name, v in values.items()}
        total = math.fsum(mass.values())
        for i, (name, v) in enumerate(columns.items()):
            if name not in values:
                continue
            eps = thresholds[name]
            active = [abs(x) for x in v if abs(x) > eps]
            peak = max(range(len(v)), key=lambda i: abs(v[i]))
            local = abs(v[peak]) or 1.0
            unit = [x / local for x in v]
            mean = math.fsum(unit) / len(v)
            std = math.sqrt(math.fsum((x - mean) ** 2 for x in unit) / len(v))
            hits = sum(
                any(abs(self.parts[name][t][e]) > eps for t, e in episode)
                for episode in episodes or ()
            )
            paid, eligible = payments_seen.get(name, (None, None))
            rows[name] = Stats(
                mean=mean * local,
                mean_abs=math.fsum(map(abs, unit)) / len(v) * local,
                std=min(std, 1.0) * local,
                abs_share=mass[name] / total if total else None,
                peak=abs(v[peak]),
                peak_at=self.spots[peak],
                epsilon=eps,
                active=len(active),
                valid=len(v),
                active_mean_abs=math.fsum(x / local for x in active) / len(active) * local
                if active
                else None,
                active_peak=max(active, default=None),
                dominant=dominant[i],
                episodes_hit=hits if episodes is not None else None,
                episodes=len(episodes) if episodes is not None else None,
                paid=paid,
                eligible=eligible,
            )
        for name in rules.keys() - payments_seen.keys():
            self.problems.append(_unknown(f"no usable term for {name}", "reward_payment"))
        return Table(MappingProxyType(rows), tuple(f for f in self.problems if f.status != "PASS"))

    def reconcile(
        self, resolution: float, unavailable: str
    ) -> tuple[list[Finding], Values, Values]:
        check = "reward_sum"
        rewards, precision = self.rewards, self.precision
        # Always validate the observed column, even when we cannot predict its value.
        actual = None
        if self.spots and rewards is not None:
            actual = self.read("rewards", self.actual, check=check)
        if unavailable:
            return [_unknown(unavailable, check)], (), ()
        resolution = _plain(resolution)
        if (
            not isinstance(precision, str)
            or precision not in ("float32", "float64")
            or _cell_problem(resolution, False)[0]
            or resolution <= 0
        ):
            return [_unknown("choose float32 or float64 and a positive resolution", check)], (), ()
        if rewards is None:
            return [_unknown("record the independent reward total", check)], (), ()
        if not actual:
            return [_unknown("total rewards have the wrong shape", check)], (), ()
        unit = 2.0 ** (-24 if precision == "float32" else -53)
        # n-1 additions and a rounding allowance for recorded inputs and the output.
        nu = (len(self.parts) + 1) * unit
        bound = nu / (1 - nu) if nu < 1 else math.inf
        subnormal = (len(self.parts) + 1) * 2.0**-150 if precision == "float32" else 0.0
        sums: Grid = [[None] * self.envs for _ in range(self.steps)]
        errors: Grid = [[None] * self.envs for _ in range(self.steps)]
        found: list[Finding] = []
        for t, e in self.spots:
            amounts = [g[t][e] for g in self.parts.values()]
            seen = actual[t][e]
            if self.coarse and any(isinstance(v, _Half) for v in (*amounts, seen)):
                continue  # already reported at capture, other cells may still contradict
            where = _where((t, e))
            if seen is None or None in amounts:
                found.append(Finding("UNKNOWN", check, where, reason="incomplete cell"))
                continue
            try:
                expected = math.fsum(amounts)
                magnitude = math.fsum(map(abs, amounts))
                tol = bound * magnitude + (subnormal if magnitude else 0.0)
            except OverflowError:
                found.append(Finding("UNKNOWN", check, where, reason="sum exceeds numerical range"))
                continue
            sums[t][e], errors[t][e] = expected, tol
            if (
                precision == "float32"
                and max(abs(expected), abs(seen), *map(abs, amounts)) > 3.40282347e38
            ):
                found.append(Finding("UNKNOWN", check, where, reason="outside float32 range"))
            elif abs(expected - seen) > tol:
                why = f"sum differs from recorded reward beyond {tol:.3g}, check units and missing terms"
                found.append(Finding("FAIL", check, where, expected, seen, why))
            elif tol > resolution:
                why = f"roundoff up to {tol:.3g} exceeds resolution {resolution:g}"
                found.append(Finding("UNKNOWN", check, where, expected, seen, why))
        if self.mask_incomplete:
            found.append(_unknown("some steps have no valid mask", check))
        if _shared(rewards, tuple(self.sources.values())):
            found.append(_unknown("record total rewards independently of the contributions", check))
        if not found and not self.coarse:
            found.append(Finding("PASS", check, reason=f"{len(self.spots)} additive rewards match"))
        return found, tuple(map(tuple, sums)), tuple(map(tuple, errors))

    def check(
        self,
        *,
        complete: bool,
        expected_terms: Collection[str] | None,
        resolution: float,
        source: str,
        additive: bool = True,
        table: Table = Table(MappingProxyType({})),
    ) -> Result:
        """Reconcile the snapshot once for both standalone and sensitivity checks."""
        boundary = f"{source}, additive rewards, {len(self.spots)} valid steps, {self.precision}"
        why = ""
        if complete is not True or not self.parts or len(self.parts) != len(self.sources):
            why = "need the complete set of additive contributions"
        elif additive is not True:
            why = "capture a subtotal before clipping or normalization"
        elif expected_terms is not None and (
            not isinstance(expected_terms, Collection)
            or isinstance(expected_terms, str)
            or not all(isinstance(k, str) for k in expected_terms)
            or len(expected_terms) != len(self.parts)
            or set(expected_terms) != self.parts.keys()
        ):
            why = "recorded terms differ from expected_terms"
        findings, totals, tolerance = self.reconcile(resolution, why)
        return Result(
            (*self.problems, *findings), boundary, metrics=table, totals=totals, tolerance=tolerance
        )


def describe(
    *,
    terms: Mapping[str, Any],
    mask: Any = None,
    time_major: bool = True,
    epsilon: float | Mapping[str, float] = 0.0,
    episode_starts: Any = None,
    dones: Any = None,
    payments: Mapping[str, Payment] | None = None,
) -> Table:
    """Describe the recorded subset. Supply starts and dones to count complete episodes."""
    batch = _Batch(terms, mask, time_major)
    return batch.table(epsilon, episode_starts, dones, payments)


def check_arrays(
    *,
    terms: Mapping[str, Any],
    rewards: Any = None,
    mask: Any = None,
    time_major: bool = True,
    epsilon: float | Mapping[str, float] = 0.0,
    episode_starts: Any = None,
    dones: Any = None,
    payments: Mapping[str, Payment] | None = None,
    complete: bool = True,
    additive: bool = True,
    expected_terms: Collection[str] | None = None,
    precision: str = "float32",
    resolution: float = 1e-3,
    source: str = "arrays",
) -> Result:
    """Compare a complete set of signed, weighted contributions with an independent total.

    Pass complete=False for a subset, or expected_terms to check the configured roster.
    Set additive=False when the stage applies an unaccounted nonlinear transform.
    Resolution caps tolerated summation error in reward units. Optional payment flags say
    exactly which valid steps owe a nonzero reward of the requested sign.
    """
    batch = _Batch(terms, mask, time_major, precision, rewards)
    table = batch.table(epsilon, episode_starts, dones, payments)
    return batch.check(
        complete=complete,
        expected_terms=expected_terms,
        resolution=resolution,
        source=source,
        additive=additive,
        table=table,
    )
