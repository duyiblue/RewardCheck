"""Limits, the comparison itself and the report it gives."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple

from ..report import Finding, Report
from .capture import FROZEN, Evidence, Row, Trace, job_differs, place
from .storage import _measurements
from .triage import (
    ALIGN,
    CHANCE,
    CLUSTER,
    CROSS,
    INVALID,
    LEVELS,
    NO_PREFILL,
    PREFILL,
    RAW,
    RECORD,
    Scores,
    Spot,
    again,
    balance,
    chance,
    copied,
    impossible,
    is_score,
    misplaced,
    rounded,
    signature,
    triage,
)

PROMPTS = 8  # the tokens of one response are not independent samples
UNSCORED = 99.0  # how far off a token counts that only the engine scored


@dataclass(frozen=True)
class Gate:
    """Limits fixed before the run. Take them from healthy runs with calibrate."""

    max_p99: float  # 99% of the tokens keep |C - A| at or below this
    max_tail_rate: float  # share of tokens whose probability may change by more than ratio
    ratio: float = 2.0
    min_tokens: int = 256
    min_prompts: int = PROMPTS  # different ones a pass needs, a contradiction needs none
    max_gap: float | None = None  # no single token may differ by more
    environment: str | None = None  # the limits only speak for this environment
    source: str = "engineering limits"
    runs: tuple[str, ...] = ()  # the healthy runs they come from, which they cannot judge
    longest: int | None = None  # tokens of the longest prompt with its response in those runs
    captures: tuple[str, ...] = ()  # score fingerprints independent of run names and row order

    def __post_init__(self) -> None:
        if not (0 < self.max_p99 < math.inf and 0 <= self.max_tail_rate < 1):
            raise ValueError("a gate needs max_p99 > 0 and max_tail_rate in [0, 1)")
        if not (1 < self.ratio < math.inf and self.min_tokens >= 1 and self.min_prompts >= 1):
            raise ValueError("a gate needs ratio > 1, min_tokens >= 1 and min_prompts >= 1")
        if self.max_gap is not None and not self.tail <= self.max_gap < math.inf:
            raise ValueError("max_gap must be finite and at least log(ratio)")
        object.__setattr__(self, "runs", tuple(self.runs))
        object.__setattr__(self, "captures", tuple(self.captures))
        if self.captures and (
            len(set(self.captures)) != len(self.captures)
            or len(self.runs) != len(self.captures)
            or len(set(self.runs)) != len(self.runs)
        ):
            raise ValueError("calibration needs distinct run IDs and distinct score captures")

    @property
    def tail(self) -> float:
        return math.log(self.ratio)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Gate:
        """Read limits written by save, or those inside a replay.json."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data.get("gate", data))


@dataclass(frozen=True)
class Stats:
    """Absolute gaps over a set of tokens. p99 is a nearest rank, so a gap that was measured."""

    tokens: int
    p99: float
    largest: float
    tail_rate: float


def _stats(gaps: Iterable[float], tail: float) -> Stats:
    ranked = sorted(abs(x) for x in gaps)
    count = len(ranked)
    over = sum(x > tail for x in ranked)
    return Stats(count, ranked[math.ceil(0.99 * count) - 1], ranked[-1], over / count)


@dataclass(frozen=True)
class Result(Report):
    """A report whose PASS covers the A/C limits on this batch and nothing else."""

    worst: str = ""  # position of the largest gap
    next_probe: str = ""  # the most useful next measurement, empty after a pass
    first: Mapping[str, int] = field(default_factory=dict)  # first token beyond the limit
    metrics: Mapping[str, Stats] = field(default_factory=dict)
    gate: Gate | None = None
    beyond: tuple[tuple[str, int], ...] = ()  # sample and token, all past the limit that broke
    evidence: Evidence | None = None  # as the capture recorded it
    job_differs: tuple[str, ...] = ()  # options of the job that this run did not have
    responses: Mapping[str, Mapping[str, float | None]] = field(default_factory=dict)
    sampling: str = "UNKNOWN"  # agreement with recorded post-sampling scores on active tokens

    # Private check-time identities, excluded from public reports and verdict comparisons.
    _inputs: tuple[str, str] = field(default=("", ""), compare=False, repr=False)
    _before: tuple[str, str] | None = field(default=None, compare=False, repr=False)

    @property
    def coverage(self) -> dict[str, str]:
        """Keep a score verdict separate from sampling evidence and loss correction."""
        scores = Report(tuple(f for f in self.findings if f.check != "parity_sampling"))
        return {"scores": scores.status, "sampling": self.sampling, "correction": "NOT_CHECKED"}

    def as_report(self) -> Report:
        return Report(self.findings, self.boundary, self.note)

    def as_dict(self) -> dict[str, Any]:
        recorded = asdict(self.evidence) if self.evidence else {}
        return {
            "status": self.status,
            "coverage": self.coverage,
            "scope": self.boundary,
            "evidence": {name: value for name, value in recorded.items() if value is not None},
            "job_differs": self.job_differs,
            "worst": self.worst,
            "next_probe": self.next_probe,
            "note": self.note,
            "first": dict(self.first),
            "metrics": {name: asdict(stats) for name, stats in self.metrics.items()},
            "responses": self.responses,
            "gate": None if self.gate is None else asdict(self.gate),
            "findings": [asdict(finding) for finding in self.findings],
        }

    def __str__(self) -> str:
        details = " ".join(f"{name}={status}" for name, status in self.coverage.items())
        text = f"{super().__str__()}\n  coverage: {details}"
        return f"{text}\n  next: {self.next_probe}" if self.next_probe else text


def _slices(rows: Sequence[Row], spots: Sequence[Spot]) -> dict[str, list[int]]:
    """Groups of tokens where a defect can hide from the average of the whole batch."""
    heads: set[Spot] = set()
    ends: set[Spot] = set()
    for i, row in enumerate(rows):  # an observation splits a response into generated spans
        kept = [False, *row.mask, False]
        heads |= {(i, t) for t in range(len(row.mask)) if kept[t + 1] and not kept[t]}
        ends |= {(i, t) for t in range(len(row.mask)) if kept[t + 1] and not kept[t + 2]}
    groups = {
        "first tokens": [n for n, spot in enumerate(spots) if spot in heads],
        "last tokens": [n for n, spot in enumerate(spots) if spot in ends],
        "later tokens": [n for n, spot in enumerate(spots) if spot not in heads],
    }
    if all(row.prompt is not None for row in rows):
        before = [(rows[i].prompt or 0) + t for i, t in spots]
        middle = sorted(before)[len(before) // 2]
        groups[f"prefix < {middle}"] = [n for n, size in enumerate(before) if size < middle]
        groups[f"prefix >= {middle}"] = [n for n, size in enumerate(before) if size >= middle]
    buckets: dict[str, list[int]] = {f"bucket {row.bucket}": [] for row in rows if row.bucket}
    for n, (i, _) in enumerate(spots):
        if rows[i].bucket:
            buckets[f"bucket {rows[i].bucket}"].append(n)
    return {name: group for name, group in (groups | buckets).items() if group}


def _measure(
    rows: Sequence[Row], spots: Sequence[Spot], gaps: Sequence[float], tail: float
) -> tuple[dict[str, list[int]], dict[str, Stats]]:
    groups = _slices(rows, spots)
    metrics = {"all tokens": _stats(gaps, tail)}
    metrics |= {name: _stats([gaps[n] for n in group], tail) for name, group in groups.items()}
    return groups, metrics


def _densest(flags: Sequence[bool], weight: int) -> tuple[int, int, int]:
    """Start, end and hits of the stretch where weight * hits exceeds the misses the most."""
    best, score, top, start = (0, 0), 0, 0, 0
    for t, hit in enumerate(flags):
        if score <= 0:
            score, start = 0, t
        score += weight if hit else -1
        if score > top:
            top, best = score, (start, t + 1)
    return best[0], best[1], sum(flags[best[0] : best[1]])


def _doubts(evidence: Evidence) -> list[tuple[Finding, str]]:
    """What forbids a comparison before any number is judged, and the probe that settles it."""
    found: list[tuple[Finding, str]] = []

    def need(reason: str, probe: str, status: str = "UNKNOWN") -> None:
        found.append((Finding(status, "parity_evidence", reason=reason), probe))

    if evidence.inputs_matched is False:
        need("the two sides scored different inputs", "fix_first_input_divergence", "FAIL")
    elif evidence.inputs_matched is None:
        need("not recorded: did both sides read the same prompt and tokens", "compare_input_ids")
    if evidence.source not in FROZEN:
        why = {
            "bypass_copy": "the trainer reused the engine's scores, equal values prove nothing",
            "live_forward": "the trainer scored with weights that an update had already moved",
        }.get(evidence.source, "not recorded: which pass and weights the trainer's scores are from")
        need(why, "collect_frozen_recompute")
    ours, theirs = evidence.rollout_revision, evidence.actor_revision
    if ours is None or theirs is None:
        sides = [side for side, x in (("engine", ours), ("trainer", theirs)) if x is None]
        reason = f"not recorded: the weight revision of the {' and the '.join(sides)}"
        need(reason, "record_weight_revisions")
    elif str(ours) != str(theirs):
        reason = f"the engine sampled with weights {ours}, the trainer scored with {theirs}"
        if evidence.synchronous:
            reason += ", though the job promises equal weights"
        status = "FAIL" if evidence.synchronous else "UNKNOWN"
        need(reason, "resync_same_revision_and_rescore", status)
    if not evidence.raw_t1_unfiltered and not evidence.transform:
        why = "not recorded: were scores taken at temperature 1 without filters or penalties"
        if evidence.raw_t1_unfiltered is False:
            why = (
                "temperature, filters or penalties shaped the scores: record raw ones, or declare "
            )
            why += "the transform if both sides applied the same"
        need(why, RAW)
    return found


def _independent(evidence: Evidence) -> bool:
    """Whether the trainer's weights cannot have learned from these very tokens already.

    Only then do its scores average out against those the tokens were drawn from.
    """
    moved = None not in (evidence.rollout_revision, evidence.actor_revision)
    moved = moved and evidence.rollout_revision != evidence.actor_revision
    drawn = evidence.raw_t1_unfiltered or evidence.transform
    return bool(drawn and evidence.source in FROZEN and not moved)


def _placeholders(columns: Mapping[str, Sequence[float]]) -> list[tuple[Finding, str]]:
    """A side that gives every token the same score did not compute any."""
    found = []
    for side, probe in (
        ("engine", "complete_the_capture"),
        ("trainer", "collect_frozen_recompute"),
    ):
        scores = columns[side]
        if len(scores) >= 2 * CLUSTER and len(set(scores)) == 1:
            reason = f"every score of the {side} is {scores[0]:g}, a placeholder and no measurement"
            found.append((Finding("UNKNOWN", "parity_evidence", reason=reason), probe))
    return found


def _left_out(rows: Sequence[Row]) -> tuple[list[Finding], str, tuple[Row, ...]]:
    """Tokens the engine sampled that the mask leaves out: a defect at the end, else a remark.

    Padding and observations hold no score or one value over and over. Rollout correction leaves
    out what disagrees most, so the rows come back with these tokens in the comparison, far off
    where the trainer holds no score of its own.
    """
    hidden = [
        (i, t, x, row.actor[t])
        for i, row in enumerate(rows)
        for t, (x, kept) in enumerate(zip(row.rollout, row.mask, strict=True))
        if not kept and -50 < x < 0 and x != -1
    ]
    times, fills = (Counter(spot[n] for spot in hidden) for n in (2, 3))
    filler = {a for a, n in times.items() if n > 1 and 2 * n >= len(hidden)}
    for (i, t, a, _), (*_, b, _), (j, u, c, _) in zip(hidden, hidden[1:], hidden[2:], strict=False):
        filler |= {a} if a == b == c and (i, t + 2) == (j, u) else set()
    # Rejected tokens can share an engine score even when the trainer rounds differently.
    pairs = Counter((t, a) for _, t, a, c in hidden if is_score(c) and c != 0)
    spots: dict[int, dict[int, float]] = {}
    for i, t, a, c in hidden:
        if a not in filler or (pairs[t, a] > 1 and abs(c - a) > LEVELS[0]):
            real = is_score(c) and (abs(c - a) < 0.01 or (c != 0 and fills[c] == 1))
            spots.setdefault(i, {})[t] = c if real else a - UNSCORED
    if not spots:
        return [], "", ()
    status, ends = _untrained_ends(rows, spots)
    if status:
        reason = "the engine sampled one more token than the mask keeps, "
        reason += {
            "FAIL": "so the model is never trained to end here",
            "UNKNOWN": "and the trainer holds no score of it",
        }[status]
        return [
            Finding(status, "parity_mask", place(rows[i].key, t), 1, 0, reason) for i, t in ends
        ], "", ()  # fmt: skip
    i, first = next((i, min(own)) for i, own in spots.items())
    note = f"the mask leaves out {sum(map(len, spots.values()))} tokens the engine scored, the "
    note += f"first at {place(rows[i].key, first)}"
    # This recheck asks about hidden A/C gaps only. A sampling record can omit hidden tokens.
    whole = [replace(row, processed=None) for row in rows]
    for i, own in spots.items():
        mask = tuple(kept or t in own for t, kept in enumerate(rows[i].mask))
        actor = tuple(own.get(t, c) for t, c in enumerate(rows[i].actor))
        whole[i] = replace(whole[i], mask=mask, actor=actor)
    return [], note, tuple(whole)


def _untrained_ends(
    rows: Sequence[Row], spots: Mapping[int, Mapping[int, float]]
) -> tuple[str, list[Spot]]:
    """The tokens left out, if the mask stops one short of the end wherever it leaves any out.

    A rule that rejects tokens can hit an end by accident, but not every time, and never where
    both sides agree. Responses it removed as a whole say nothing.
    """
    whole = {
        i: [kept or t in spots.get(i, ()) for t, kept in enumerate(row.mask)]
        for i, row in enumerate(rows)
        if any(row.mask)
    }
    ends = {
        (i, t)
        for i, own in whole.items()
        for t, sampled in enumerate(own)
        if sampled and not any(own[t + 1 : t + 2])
    }
    out = [(i, t) for i in spots if i in whole for t in spots[i]]
    if not out or not all((i, t) in ends and t and rows[i].mask[t - 1] for i, t in out):
        return "", []
    gaps = [abs(spots[i][t] - rows[i].rollout[t]) for i, t in out]
    odds = chance(len(out), len(out), len(ends) / sum(map(sum, whole.values())))
    if odds < CHANCE or max(gaps) < LEVELS[0]:
        return "FAIL", out
    return ("UNKNOWN", out) if max(gaps) > UNSCORED - 1 else ("", [])


def _drawn(rows: Sequence[Row]) -> list[Finding]:
    """Whether the tokens were drawn with the odds A records, where the engine reports both.

    The two come from one forward pass, so there is no noise to allow for.
    """
    odd = [
        (row.key, t, a, x)
        for row in rows
        for t, (a, x, kept) in enumerate(
            zip(row.rollout, row.processed or (), row.mask, strict=False)
        )
        if kept and is_score(a) and (not is_score(x) or abs(x - a) > 0.005 * max(1, -a))
    ]
    if not odd:
        present = {row.processed is not None for row in rows if any(row.mask)}
        if len(present) > 1:
            reason = "processed scores are missing for some active responses"
            return [Finding("UNKNOWN", "parity_sampling", reason=reason)]
        return []
    key, t, a, x = odd[0]
    reason = f"first of {len(odd)} tokens drawn with other odds than the engine recorded, so a "
    reason += "temperature, a filter or a penalty acted on them"
    if not is_score(x):
        reason = f"first of {len(odd)} discrepancies, invalid processed score for a drawn token"
    drawn = x if math.isfinite(x) else None
    return [Finding("FAIL", "parity_sampling", place(key, t), a, drawn, reason)]


def _sampling(trace: Trace, result: Result) -> str:
    if issues := tuple(f for f in result.findings if f.check == "parity_sampling"):
        return Report(issues).status
    if not result.metrics or trace.problems:
        return "UNKNOWN"
    for row in trace.rows:
        if any(row.mask) and (row.processed is None or len(row.processed) != len(row.mask)):
            return "UNKNOWN"
        if any(kept and not is_score(a) for a, kept in zip(row.rollout, row.mask, strict=True)):
            return "UNKNOWN"
    return "PASS"


def _capture(trace: Trace) -> str:
    """Identify a reused measurement even after saving, sharing, renaming or repadding it."""
    parts = []
    for row in trace.rows:
        digest = hashlib.sha256()
        for a, c, kept in zip(row.rollout, row.actor, row.mask, strict=True):
            if kept:
                digest.update(struct.pack("!dd", a or 0.0, c or 0.0))
        if any(row.mask):
            parts.append(digest.digest())
    return hashlib.sha256(b"".join(sorted(parts))).hexdigest()


def _shortfall(
    trace: Trace, gate: Gate | None, tokens: int, buckets: Mapping[str, int]
) -> list[tuple[Finding, str]]:
    """Why the limits cannot be applied to this batch."""
    if gate is None:
        reason = "no limits given, calibrate them on healthy runs of the same environment"
        return [(Finding("UNKNOWN", "parity_gate", reason=reason), "calibrate_on_healthy_runs")]
    found = []
    here = trace.evidence.environment
    if gate.environment is not None and gate.environment != here:
        reason = f"the limits come from {gate.environment!r}, this case from {here!r}"
        found.append((reason, "calibrate_on_healthy_runs"))
    if gate.captures and trace.evidence.run_id is None:
        found.append(("a calibrated check needs its own run_id", "complete_the_capture"))
    if trace.evidence.run_id in gate.runs or (gate.captures and _capture(trace) in gate.captures):
        reason = "the limits were taken from this very run"
        found.append((reason, "calibrate_on_healthy_runs"))
    if tokens < gate.min_tokens:
        reason = f"{tokens} tokens, the limits need at least {gate.min_tokens}"
        found.append((reason, "collect_more_responses"))
    elif small := [name for name, size in buckets.items() if size < gate.min_tokens]:
        reason = f"bucket {small[0]} has {buckets[small[0]]} tokens, the limits need at least "
        found.append((f"{reason}{gate.min_tokens}", "collect_more_responses"))
    return [(Finding("UNKNOWN", "parity_gate", reason=reason), probe) for reason, probe in found]


def too_few(rows: Sequence[Row], gate: Gate) -> str:
    """Why a pass would rest on too few prompts. To show a contradiction one is enough."""
    named = {row.prefix for row in rows if any(row.mask)}
    count = len(named - {""})
    if gate.min_prompts == 1 or count >= gate.min_prompts:
        return ""
    text = f"{count} independent prompt{'s' * (count != 1)}"
    text += " on record" if "" in named else ""
    return f"{text}, a pass needs at least {gate.min_prompts}"


class _Verdict(NamedTuple):
    findings: list[Finding]
    first: dict[str, int]
    hits: list[int]  # tokens beyond the limit that was broken
    limit: float


def _judge(
    rows: Sequence[Row],
    spots: Sequence[Spot],
    gaps: Sequence[float],
    groups: Mapping[str, list[int]],
    metrics: Mapping[str, Stats],
    gate: Gate,
) -> _Verdict:
    """Apply the limits to the batch and to declared buckets, then look where averages hide.

    A slice or a stretch inside one response is compared with the rest of the batch, so noise
    that raises both alike is not blamed on either.
    """
    findings: list[Finding] = []
    large: set[int] = set()  # tokens to search for large gaps and for small ones
    small: set[int] = set()
    # _shortfall checks minimum sizes on the original run. Even partial repeats can veto it.
    scopes = {"all tokens": range(len(gaps))} | {
        name: group for name, group in groups.items() if name.startswith("bucket ")
    }
    for name, scope in scopes.items():
        stats, spot = metrics[name], "" if name == "all tokens" else name
        if stats.p99 > gate.max_p99:
            small.update(scope)
            reason = "99% of the tokens should stay within this gap"
            findings.append(Finding("FAIL", "parity_p99", spot, gate.max_p99, stats.p99, reason))
        if stats.tail_rate > gate.max_tail_rate:
            large.update(scope)
            pair = gate.max_tail_rate, stats.tail_rate
            reason = f"share of tokens whose probability changed by more than x{gate.ratio:g}"
            findings.append(Finding("FAIL", "parity_tail", spot, *pair, reason))
    blank = [
        n
        for n, (i, t) in enumerate(spots)
        if abs(gaps[n]) > gate.tail and 0.0 in (rows[i].rollout[t], rows[i].actor[t])
    ]
    if blank:
        large.update(blank)
        where = place(rows[spots[blank[0]][0]].key, spots[blank[0]][1])
        reason = f"exactly 0 on one side only, first of {len(blank)}: a placeholder, or the only "
        reason += "token a filter left. No rounding makes such a token certain"
        findings.append(Finding("FAIL", "parity_value", where, reason=reason))
    widest = metrics["all tokens"].largest
    if gate.max_gap is not None and widest > gate.max_gap:
        large.update(n for n, gap in enumerate(gaps) if abs(gap) > gate.max_gap)
        reason = "no single token may differ by more"
        findings.append(Finding("FAIL", "parity_gap", "", gate.max_gap, widest, reason))

    members: dict[int, list[int]] = {}
    for n, (i, _) in enumerate(spots):
        members.setdefault(i, []).append(n)
    count, tests = len(gaps), len(groups) + len(rows)
    limit, hits = gate.tail, list[int]()
    for limit, share, weight, least, pool in (
        (gate.tail, max(0.1, gate.max_tail_rate), 3, CLUSTER, large),
        (gate.max_p99, 0.5, 1, 4 * CLUSTER, small),
    ):
        over = [abs(gap) > limit for gap in gaps]
        total = sum(over)
        for name, group in groups.items():
            found, size = sum(over[n] for n in group), len(group)
            rest = (total - found + 1) / (count - size + 1)
            if found > share * size and chance(found, size, rest) < CHANCE / tests:
                pool.update(group)
                reason = f"{found} of {size} are off by more than {limit:.3g}, against "
                reason += f"{total - found} of the other {count - size}"
                findings.append(Finding("FAIL", "parity_slice", name, reason=reason))
        for i, group in members.items():
            start, end, found = _densest([over[n] for n in group], weight)
            rest = (total - found + 1) / (count - (end - start) + 1)
            if found >= least and chance(found, end - start, rest) * count**2 < CHANCE:
                pool.update(group[start:end])
                ends = spots[group[start]][1], spots[group[end - 1]][1]
                reason = f"{found} of {end - start} tokens in this stretch are off by more than "
                reason += f"{limit:.3g}, against {total - found} of the other {count - end + start}"
                where = f"{place(rows[i].key, ends[0])}..{ends[1]}"
                findings.append(Finding("FAIL", "parity_stretch", where, reason=reason))
        if hits := sorted(n for n in pool if over[n]):
            break  # small shifts only matter where no large gap explains the failure

    first: dict[str, int] = {}
    details, chosen = [], set(hits)
    for i, group in members.items():
        own = [n for n in group if n in chosen]
        if not own:
            continue
        top, row, t = max(own, key=lambda n: abs(gaps[n])), rows[i], spots[own[0]][1]
        first[row.key] = t
        reason = f"first of {len(own)} tokens" if len(own) > 1 else "the only token"
        reason += f" off by more than {limit:.3g}"
        if top != own[0]:
            reason += f", the largest is {gaps[top]:+.3g} at response_token={spots[top][1]}"
        pair = row.rollout[t], row.actor[t]
        finding = Finding("FAIL", "parity_token", place(row.key, t), *pair, reason)
        details.append((-abs(gaps[top]), finding))
    details.sort(key=lambda item: item[0])
    return _Verdict([*findings, *(finding for _, finding in details)], first, hits, limit)


def _repeat_rows(trace: Trace, x: Scores, y: Scores) -> tuple[Row, ...]:
    """Project two measurements onto the tokens they both cover, in response order."""
    rows = []
    for i, row in enumerate(trace.rows):
        mask = tuple((i, t) in x and (i, t) in y for t in range(len(row.mask)))
        a, c = (tuple(z[i, t] if m else 0.0 for t, m in enumerate(mask)) for z in (x, y))
        bucket = row.bucket if any(mask) else ""  # later scores may leave samples out
        rows.append(replace(row, rollout=a, actor=c, mask=mask, bucket=bucket, processed=None))
    return tuple(rows)


def _second_opinion(
    trace: Trace, pairs: Mapping[str, tuple[Scores, Scores]], gate: Gate | None
) -> list[tuple[Finding, str]]:
    """Where A and C agree, scores measured later have to agree too. Never drop them unread."""
    found: list[tuple[Finding, str]] = []
    # Broken promises about C are reported already and say nothing about B.
    matched = trace.evidence.inputs_matched or None
    evidence = replace(trace.evidence, synchronous=None, inputs_matched=matched)
    unstable = False  # Test B/B first so neither prefill settles a dispute when they disagree.
    for name, text, probe in (
        ("B/B", "the engine does not repeat its own prefill", "stabilize_engine_then_repeat"),
        ("A/B", "the engine's prefill B contradicts its own record A", PREFILL),
        ("A/B1", "the first prefill contradicts A", PREFILL),
        ("A/B2", "the second prefill contradicts A", PREFILL),
        ("C/C", "the trainer does not repeat its own pass", "stabilize_trainer_then_repeat"),
    ):
        x, y = pairs.get(name, ({}, {}))
        if not x.keys() & y.keys():
            continue
        rows = _repeat_rows(trace, x, y)
        # A few later scores cannot fail a run, but they can keep it from passing.
        face = gate and replace(gate, min_tokens=1, min_prompts=1)
        result = _compare(replace(trace, rows=rows, evidence=evidence), face)
        if result.status != "FAIL" and not any(f.check == "parity_mean" for f in result.findings):
            continue
        whole = result.metrics["all tokens"]
        reason = f"{text}: p99 {whole.p99:.3g}, largest {whole.largest:.3g} at {result.worst}"
        broken = next(f.reason for f in result.findings if f.status == result.status)
        prefill = name.startswith("A/")
        if prefill and (lead := result.note if result.first else broken):
            reason += f"; {lead}".replace("trainer", "prefill")
        few = gate is not None and whole.tokens < gate.min_tokens
        reason += f", on {whole.tokens} tokens only" if few else ""
        where = next((place(key, t) for key, t in result.first.items()), result.worst)
        unstable |= name == "B/B"
        status = result.status if prefill and not (unstable or few) else "UNKNOWN"
        check_name = "parity_prefill" if prefill else "parity_repeat"
        found.append((Finding(status, check_name, where, reason=reason), probe))
    return found


def untested(differs: Sequence[str]) -> str:
    """What a run with other options than the job cannot speak for."""
    if not differs:
        return ""
    more = f" and {len(differs) - 3} more" if len(differs) > 3 else ""
    text = "nothing here speaks for the options of the job: this run had "
    return f"{text}{'; '.join(differs[:3])}{more}"


def check(
    trace: Trace,
    *,
    gate: Gate | None = None,
    prefill: Mapping[str, Any] | None = None,
    prefill_again: Mapping[str, Any] | None = None,
    actor_again: Mapping[str, Any] | None = None,
    before: Trace | None = None,
    before_later: Mapping[str, Any] | None = None,
) -> Result:
    """Judge the trainer's scores against the engine's, then name the next useful measurement.

    prefill is B, one (score, token ID) pair per response token. It says which side moved, and it
    has to agree as well where the two sides do. prefill_again is a second prefill and actor_again
    a second frozen pass of the trainer, one score per token. All three may leave samples out.
    before is the same job captured before its first update. Pass its prefill, prefill_again
    and actor_again under those names in before_later. A run without top-p says nothing about
    a job with it, so options are compared with job_options where the context holds both.
    """
    if before_later is not None and (
        before is None or set(before_later) - {"prefill", "prefill_again", "actor_again"}
    ):
        raise ValueError("before_later takes repeat measurements of the before capture")
    # That run may well be one of those the limits come from.
    earlier = None
    if before is not None:
        face = gate and replace(gate, runs=(), captures=())
        earlier = _compare(before, face, **(before_later or {}))
    later = {"prefill": prefill, "prefill_again": prefill_again, "actor_again": actor_again}
    result = _compare(trace, gate, prefill, prefill_again, actor_again, earlier)
    differs, metrics = job_differs(trace), dict(result.metrics)
    if earlier and metrics and earlier.metrics:
        metrics["before the update"] = earlier.metrics["all tokens"]
    selected = (
        "selected responses only; mean-ratio diagnostic skipped" if trace.evidence.selected else ""
    )
    prior = ""
    if before_later and earlier and not earlier.ok:
        prior = f"pre-update comparison {earlier.status}, see {earlier.next_probe}"
    return replace(
        result, note=_joined(result.note, prior, _longer(trace, gate), untested(differs), selected),
        metrics=metrics, evidence=trace.evidence, job_differs=differs,
        responses=_responses(trace, gate) if metrics else {},
        sampling=_sampling(trace, result), _inputs=_measurements(trace, later),
        _before=_measurements(before, before_later or {}) if before is not None else None,
    )  # fmt: skip


def _joined(*remarks: str) -> str:
    return "; ".join(filter(None, remarks))


def _longer(trace: Trace, gate: Gate | None) -> str:
    """Rounding can grow with the prefix, so limits speak for the lengths they were taken at."""
    if gate is None or gate.longest is None or trace.longest <= 2 * gate.longest:
        return ""
    reason = f"the limits come from up to {gate.longest} tokens in a row, the longest here has "
    return f"{reason}{trace.longest}"


def _responses(trace: Trace, gate: Gate | None) -> dict[str, dict[str, float | None]]:
    """For every response the first token beyond the ratio and where its largest gap is."""
    found, tail = {}, math.log(2) if gate is None else gate.tail
    for row in trace.rows:
        gaps = {
            t: c - a
            for t, (a, c, kept) in enumerate(zip(row.rollout, row.actor, row.mask, strict=True))
            if kept and is_score(a) and is_score(c)
        }
        if gaps:
            top = max(gaps, key=lambda t: abs(gaps[t]))
            first = next((t for t, gap in gaps.items() if abs(gap) > tail), None)
            found[row.key] = {"first_beyond": first, "largest_at": top, "largest": gaps[top]}
    return found


def _compare(
    trace: Trace,
    gate: Gate | None,
    prefill: Mapping[str, Any] | None = None,
    prefill_again: Mapping[str, Any] | None = None,
    actor_again: Mapping[str, Any] | None = None,
    earlier: Result | None = None,
) -> Result:
    # Sampling problems affect the joint verdict but never invalidate an A/C comparison,
    # including the derived comparisons against a second prefill or a repeated trainer pass.
    sampling = [f for f in trace.problems if f.check == "parity_sampling"]
    if sampling:
        trace = replace(
            trace, problems=tuple(f for f in trace.problems if f.check != "parity_sampling")
        )
    rows, findings = trace.rows, list(trace.problems)
    scope = f"{trace.origin}, A engine vs C trainer, responses={len(rows)}"
    split = next((f for f in findings if f.status == "FAIL"), None)
    if split is not None:  # different inputs, any probability gap would be meaningless
        probe = "fix_first_input_divergence"
        return Result(tuple(findings + sampling), scope, "", split.position, probe, gate=gate)
    probes = ["complete_the_capture"] if findings else []

    spots: list[Spot] = []
    gaps: list[float] = []
    early: dict[str, int] = {}  # the first impossible score of a response
    for i, row in enumerate(rows):
        bad = []
        for t, (a, c, kept) in enumerate(zip(row.rollout, row.actor, row.mask, strict=True)):
            if kept and is_score(a) and is_score(c):
                spots.append((i, t))
                gaps.append(c - a)
            elif kept:
                bad.append((t, a, c))
        if bad:
            early[row.key], a, _ = bad[0]
            side = "trainer" if is_score(a) else "engine"
            values = [(t, a if side == "engine" else c) for t, a, c in bad]
            findings.append(impossible(row.key, side, values))
    probes[:0] = [INVALID] if early else []
    doubts = _doubts(trace.evidence)
    cut, hidden, whole_rows = _left_out(rows)
    aside = f"{hidden}, and they were not compared" if hidden else ""
    odd = _drawn(rows)
    probes += ["fix_response_mask"] if cut else []
    if odd and odd[0].status == "FAIL":
        sampling.extend(odd)
        probes.append(RAW)
    elif sampling or odd:
        sampling = sampling or odd
        probes.append("complete_the_capture")
    findings += cut + sampling
    if not spots:
        reason = "no response token is left to compare"
        doubts.append((Finding("UNKNOWN", "parity", reason=reason), "collect_more_responses"))
        findings += [finding for finding, _ in doubts]
        probe = (probes + [doubts[0][1]])[0]
        return Result(tuple(findings), scope, "", "", probe, early, gate=gate)

    tail = math.log(2) if gate is None else gate.tail
    groups, metrics = _measure(rows, spots, gaps, tail)
    whole = metrics["all tokens"]
    top = max(range(len(gaps)), key=lambda n: abs(gaps[n]))
    worst = place(rows[spots[top][0]].key, spots[top][1])
    masked = sum(not any(row.mask) for row in rows)
    scope += f" ({masked} fully masked)" if masked else ""
    scope += f", tokens={whole.tokens}, weights={trace.evidence.rollout_revision or 'unrecorded'}"
    scope += f", both after {trace.evidence.transform}" if trace.evidence.transform else ""
    measured = f"p99 {whole.p99:.3g}, {whole.tail_rate:.2%} of tokens beyond x{math.exp(tail):g}"
    measured += f", largest {gaps[top]:+.3g} at {worst}"
    buckets = Counter({row.bucket: 0 for row in rows if row.bucket})
    buckets.update(rows[i].bucket for i, _ in spots if rows[i].bucket)
    doubts += _shortfall(trace, gate, whole.tokens, buckets)
    blank = _placeholders(
        {
            "engine": [rows[i].rollout[t] for i, t in spots],
            "trainer": [rows[i].actor[t] for i, t in spots],
        }
    )
    doubts += blank
    findings += [finding for finding, _ in doubts]
    probes += [probe for _, probe in doubts]
    raw, unread = not trace.evidence.transform, ""
    if (prefill or prefill_again) and not raw:
        unread = "B was not compared, engines score a prompt without the sampling transform"
    later = (prefill, prefill_again) if raw else (None, None)
    pairs, unusable = again(trace, spots, *later, actor_again)
    findings += [finding for finding, _ in unusable]
    astray, i = misplaced(rows, spots, gaps, not doubts)
    wrong = Finding("FAIL", "parity_alignment", place(rows[i].key), reason=astray)
    if gate is None or doubts:
        # A finite batch can have a high mean even when every token was sampled correctly.
        if not blank and _independent(trace.evidence) and not trace.evidence.selected:
            mean, reason, _ = balance(gaps, ())
            if mean > 1 and reason:
                findings.append(Finding("UNKNOWN", "parity_mean", "", 1.0, mean, reason))
        third = [x for x in _second_opinion(trace, pairs, gate) if x[0].status == "FAIL"]
        findings += [finding for finding, _ in third]
        probes[0:0] = [probe for f, probe in (*third, *unusable) if f.status == "FAIL"]
        if astray:
            findings.append(wrong)
            probes.insert(0, ALIGN)
        note = _joined(f"measured but not judged: {measured}", unread, aside)
        return Result(tuple(findings), scope, note, worst, probes[0], early, metrics, gate)
    scope += f", limits p99 {gate.max_p99:g} and {gate.max_tail_rate:.2%} beyond x{gate.ratio:g}"
    scope += f" ({gate.source})"

    verdict = _judge(rows, spots, gaps, groups, metrics, gate)
    local = any(f.check in ("parity_slice", "parity_stretch") for f in verdict.findings)
    reason = cause = ""
    if not trace.evidence.selected:
        mean, reason, cause = balance(gaps, verdict.hits if local else ())
        if reason:
            findings.append(Finding("UNKNOWN", "parity_mean", "", 1.0, mean, reason))
    # A shift alone warrants investigation. Only independent violations can make it fail.
    if not verdict.findings and astray:
        findings.append(wrong)
        probe, note = (*probes, ALIGN)[0], _joined(unread, aside)
        return Result(tuple(findings), scope, note, worst, probe, early, metrics, gate)
    if not verdict.findings:
        if reason:
            probes.append(cause)
        loss = rounded(rows, spots)
        lacking = [("parity_gate", too_few(rows, gate), "collect_more_responses")]
        if hidden and _compare(replace(trace, rows=whole_rows), gate).ok:
            aside = f"{hidden}, and the verdict holds with them"
        elif hidden:
            reason = f"{hidden}. With them this case does not pass. If rollout correction already "
            reason += "ran, pass the mask from before it"
            lacking.append(("parity_mask", reason, "complete_the_capture"))
        if not trace.evidence.bitwise:
            lacking.append(("parity_evidence", copied(rows), "collect_frozen_recompute"))
        doubted = [(name, reason, probe) for name, reason, probe in lacking if reason]
        findings += [Finding("UNKNOWN", name, reason=reason) for name, reason, _ in doubted]
        probes += [probe for *_, probe in doubted]
        if not doubted:
            findings.append(Finding("PASS", "parity", reason=measured))
        third = _second_opinion(trace, pairs, gate)
        findings += [finding for finding, _ in third]
        third += unusable
        probes[0:0] = [probe for finding, probe in third if finding.status == "FAIL"]
        probes += [probe for _, probe in third]
        probe, note = (*probes, "")[0], _joined(loss, unread, aside)
        return Result(tuple(findings), scope, note, worst, probe, early, metrics, gate)
    hits, limit = verdict.hits, verdict.limit
    wide, level = hits, limit
    if whole.p99 > gate.max_p99 and len(hits) < 4 * CLUSTER:
        # A few large gaps can be chance flips. The smaller ones of the same failure outnumber them.
        level = gate.max_p99
        wide = [n for n, gap in enumerate(gaps) if abs(gap) > level]
    past = [spots[n] for n in wide]
    probe, sided, extra = triage(rows, past, level, pairs)
    findings += [*verdict.findings, *extra]
    # Triage only looks at failing A/C tokens. An R3 control must repeat everywhere.
    for name, (one, two) in pairs.items():
        if not (shared := sorted(one.keys() & two.keys())):
            continue
        delta = [two[spot] - one[spot] for spot in shared]
        if name == "B/C" or extra:  # expected disagreement, or instability already established
            metrics[name] = _stats(delta, tail)
            continue
        repeat = _repeat_rows(trace, one, two)
        slices, stats = _measure(repeat, shared, delta, tail)
        metrics[name] = stats["all tokens"]
        if faults := _judge(repeat, shared, delta, slices, stats, gate).findings:
            fault = faults[0]
            why = f"{name} exceeds the limits on repeat scores, {fault.check} at "
            why += f"{fault.position or 'all tokens'}: {fault.reason}"
            kind = "parity_prefill" if name.startswith("A/") else "parity_repeat"
            findings.append(Finding("UNKNOWN", kind, fault.position, reason=why))
    lead, direct = (astray, ALIGN) if astray else signature(rows, spots, hits)
    if cause == RAW and direct in (RAW, INVALID):
        # A filter bends the scores much like a temperature, and scores 0 where one token is left.
        lead, direct = "", RAW
    # B locates the disagreement. A temperature fit is cheaper to check than model layers.
    shaped = (probe == RECORD and RAW in (direct, cause)) or (probe == CROSS and direct == RAW)
    if shaped or direct == ALIGN or probe == NO_PREFILL:  # no further pass of the engine is needed
        probe = direct or cause or (RAW if trace.evidence.transform else probe)
    notes = [sided, lead]
    if earlier is not None and earlier.ok:
        probe = "resync_same_revision_and_rescore"
        notes.append("the job passed before its update, so check that the new weights arrived")
    probe = probes[0] if probes else probe
    note = _joined(*notes, unread, aside)
    first = {**verdict.first, **{k: min(t, verdict.first.get(k, t)) for k, t in early.items()}}
    beyond = tuple((rows[i].key, t) for i, t in past)
    return Result(tuple(findings), scope, note, worst, probe, first, metrics, gate, beyond)


def calibrate(
    traces: Iterable[Trace],
    *,
    margin: float = 1.5,
    ratio: float = 2.0,
    min_tokens: int = 256,
    min_prompts: int = PROMPTS,
) -> Gate:
    """Limits from runs known to be healthy: the worst of each measure, widened by margin.

    Every run needs complete evidence, enough prompts and the same recorded environment. The
    limits are only applied to that environment, and never to the runs they come from.
    """
    runs = list(traces)
    environments = {run.evidence.environment for run in runs}
    if len(environments) != 1 or None in environments:
        raise ValueError("healthy runs need one recorded environment, the same for all")
    if not math.isfinite(margin) or margin < 1:
        raise ValueError("the calibration margin must be finite and at least one")
    wide = Gate(1e300, 0.999, ratio, min_tokens, min_prompts)
    results = [check(run, gate=wide) for run in runs]
    for result in results:
        if not result.ok:
            raise ValueError(f"cannot calibrate on this run:\n{result}")
    ids = [run.evidence.run_id for run in runs if run.evidence.run_id]
    if len(ids) != len(runs):
        raise ValueError("every calibration run needs its own run_id")
    wholes = [result.metrics["all tokens"] for result in results]
    declared = ("bucket ", "prefix ")
    parts = [x for r in results for name, x in r.metrics.items() if name.startswith(declared)]
    p99 = max(stats.p99 for stats in [*wholes, *parts])
    tokens, least = sum(stats.tokens for stats in wholes), min(stats.tokens for stats in wholes)
    # A run of n tokens can hold three rare gaps where the runs before it held none.
    rate = min(margin * max(stats.tail_rate for stats in [*wholes, *parts]) + 3 / least, 0.5)
    return Gate(
        max_p99=margin * max(p99, 1e-6),
        max_tail_rate=rate,
        ratio=ratio,
        min_tokens=min_tokens,
        min_prompts=min_prompts,
        max_gap=max(2 * margin * max(stats.largest for stats in wholes), 2 * math.log(ratio)),
        environment=environments.pop(),
        source=f"{len(runs)} healthy runs, {tokens} tokens",
        runs=tuple(sorted(ids)),
        captures=tuple(sorted(map(_capture, runs))),
        longest=max(run.longest for run in runs),
    )
