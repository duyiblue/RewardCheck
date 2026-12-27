"""Limits, the comparison itself and the report it gives."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, NamedTuple

from ..report import Finding, Report
from .capture import FROZEN, Evidence, Row, Trace, place
from .triage import (
    ALIGN,
    CHANCE,
    CLUSTER,
    INVALID,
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


@dataclass(frozen=True)
class Gate:
    """Limits fixed before the run. Take them from healthy runs with calibrate."""

    max_p99: float  # 99% of the tokens keep |C - A| at or below this
    max_tail_rate: float  # share of tokens whose probability may change by more than ratio
    ratio: float = 2.0
    min_tokens: int = 256
    min_prompts: int = 1  # the tokens of one response are not independent samples
    max_gap: float | None = None  # no single token may differ by more
    environment: str | None = None  # the limits only speak for this environment
    source: str = "engineering limits"

    def __post_init__(self) -> None:
        if not (0 < self.max_p99 < math.inf and 0 <= self.max_tail_rate < 1):
            raise ValueError("a gate needs max_p99 > 0 and max_tail_rate in [0, 1)")
        if not (1 < self.ratio < math.inf and self.min_tokens >= 1 and self.min_prompts >= 1):
            raise ValueError("a gate needs ratio > 1, min_tokens >= 1 and min_prompts >= 1")
        if self.max_gap is not None and not self.max_gap >= self.tail:
            raise ValueError("max_gap cannot be tighter than log(ratio)")

    @property
    def tail(self) -> float:
        return math.log(self.ratio)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Gate:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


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

    def as_report(self) -> Report:
        return Report(self.findings, self.boundary, self.note)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "scope": self.boundary,
            "worst": self.worst,
            "next_probe": self.next_probe,
            "note": self.note,
            "first": dict(self.first),
            "metrics": {name: asdict(stats) for name, stats in self.metrics.items()},
            "gate": None if self.gate is None else asdict(self.gate),
            "findings": [asdict(finding) for finding in self.findings],
        }

    def __str__(self) -> str:
        text = super().__str__()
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


def _left_out(rows: Sequence[Row]) -> tuple[list[Finding], str]:
    """Tokens the engine sampled that the mask leaves out: a defect at the end, else a note.

    Padding and observations hold no score or one value many times over.
    """
    hidden = [
        (i, t, x)
        for i, row in enumerate(rows)
        for t, (x, kept) in enumerate(zip(row.rollout, row.mask, strict=True))
        if any(row.mask) and not kept and -50 < x < 0 and x != -1
    ]
    times, spots = Counter(x for *_, x in hidden), dict[int, list[int]]()
    for i, t, x in hidden:
        if times[x] == 1:
            spots.setdefault(i, []).append(t)
    if not spots:
        return [], ""
    ends = {i: max(t for t, kept in enumerate(rows[i].mask) if kept) + 1 for i in spots}
    if all(own == [ends[i]] for i, own in spots.items()):
        reason = "the engine sampled one more token than the mask keeps, so the model is never "
        reason += "trained to end here"
        return [
            Finding("FAIL", "parity_mask", place(rows[i].key, t), 1, 0, reason)
            for i, t in ends.items()
        ], ""
    i, own = next(iter(spots.items()))
    note = (
        f"the mask leaves out {sum(map(len, spots.values()))} tokens the engine scored, the first "
    )
    note += f"at {place(rows[i].key, own[0])}, and they were not compared. If rollout correction "
    return [], note + "already ran, pass the mask from before it"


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
    if tokens < gate.min_tokens:
        reason = f"{tokens} tokens, the limits need at least {gate.min_tokens}"
        found.append((reason, "collect_more_responses"))
    elif small := [name for name, size in buckets.items() if size < gate.min_tokens]:
        reason = f"bucket {small[0]} has {buckets[small[0]]} tokens, the limits need at least "
        found.append((f"{reason}{gate.min_tokens}", "collect_more_responses"))
    prompts = {row.prefix for row in trace.rows if any(row.mask)}
    if gate.min_prompts > 1 and ("" in prompts or len(prompts) < gate.min_prompts):
        count = "an unrecorded number of" if "" in prompts else len(prompts)
        reason = f"{count} independent prompts, the limits need at least {gate.min_prompts}"
        found.append((reason, "collect_more_responses"))
    return [(Finding("UNKNOWN", "parity_gate", reason=reason), probe) for reason, probe in found]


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
    scopes = {"all tokens": range(len(gaps))} | {
        name: group
        for name, group in groups.items()
        if name.startswith("bucket ") and len(group) >= gate.min_tokens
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


def _second_opinion(
    trace: Trace, pairs: Mapping[str, tuple[Scores, Scores]], gate: Gate | None
) -> list[tuple[Finding, str]]:
    """Where A and C agree, scores measured later have to agree too. Never drop them unread."""
    found: list[tuple[Finding, str]] = []
    # Broken promises about C are reported already and say nothing about B.
    matched = trace.evidence.inputs_matched or None
    evidence = replace(trace.evidence, synchronous=None, inputs_matched=matched)
    for name, text, probe in (
        ("A/B", "the engine's prefill B contradicts its own record A", PREFILL),
        ("B/B", "the engine does not repeat its own prefill", "stabilize_engine_then_repeat"),
        ("C/C", "the trainer does not repeat its own pass", "stabilize_trainer_then_repeat"),
    ):
        rows, (x, y) = [], pairs[name]
        if not x.keys() & y.keys():
            continue
        for i, row in enumerate(trace.rows):
            at = [(i, t) for t in range(len(row.mask))]
            ours, theirs = (tuple(side.get(spot, 0.0) for spot in at) for side in (x, y))
            mask = tuple(spot in x and spot in y for spot in at)
            bucket = row.bucket if any(mask) else ""  # later scores may leave samples out
            rows.append(replace(row, rollout=ours, actor=theirs, mask=mask, bucket=bucket))
        # A few later scores cannot fail a run, but they can keep it from passing.
        face = gate and replace(gate, min_tokens=1, min_prompts=1)
        result = check(replace(trace, rows=tuple(rows), evidence=evidence), gate=face)
        if result.status != "FAIL":
            continue
        whole = result.metrics["all tokens"]
        reason = f"{text}: p99 {whole.p99:.3g}, largest {whole.largest:.3g} at {result.worst}"
        broken = next(f.reason for f in result.findings if f.status == "FAIL")
        if lead := result.note if result.first else broken:
            reason += f"; {lead}".replace("trainer", "prefill") if name == "A/B" else ""
        few = gate is not None and whole.tokens < gate.min_tokens
        reason += f", on {whole.tokens} tokens only" if few else ""
        where = next((place(key, t) for key, t in result.first.items()), result.worst)
        status = "FAIL" if name == "A/B" and not few else "UNKNOWN"
        check_name = "parity_prefill" if name == "A/B" else "parity_repeat"
        found.append((Finding(status, check_name, where, reason=reason), probe))
    return found


def check(
    trace: Trace,
    *,
    gate: Gate | None = None,
    prefill: Mapping[str, Any] | None = None,
    prefill_again: Mapping[str, Any] | None = None,
    actor_again: Mapping[str, Any] | None = None,
    before: Trace | None = None,
) -> Result:
    """Judge the trainer's scores against the engine's, then name the next useful measurement.

    prefill is B, one (score, token ID) pair per response token. It says which side moved, and it
    has to agree as well where the two sides do. prefill_again is a second prefill and actor_again
    a second frozen pass of the trainer, one score per token. All three may leave samples out.
    before is the same job captured before its first update.
    """
    rows, findings = trace.rows, list(trace.problems)
    scope = f"{trace.origin}, A engine vs C trainer, responses={len(rows)}"
    split = next((f for f in findings if f.status == "FAIL"), None)
    if split is not None:  # different inputs, any probability gap would be meaningless
        probe = "fix_first_input_divergence"
        return Result(tuple(findings), scope, "", split.position, probe, gate=gate)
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
    cut, aside = _left_out(rows)
    findings += cut
    probes += ["fix_response_mask"] if cut else []
    if not spots:
        reason = "no response token is left to compare"
        doubts.append((Finding("UNKNOWN", "parity", reason=reason), "collect_more_responses"))
        findings += [finding for finding, _ in doubts]
        probe = (probes + [doubts[0][1]])[0]
        return Result(tuple(findings), scope, "", "", probe, early, gate=gate)

    tail = math.log(2) if gate is None else gate.tail
    groups = _slices(rows, spots)
    metrics = {"all tokens": _stats(gaps, tail)}
    metrics |= {name: _stats([gaps[n] for n in group], tail) for name, group in groups.items()}
    whole = metrics["all tokens"]
    top = max(range(len(gaps)), key=lambda n: abs(gaps[n]))
    worst = place(rows[spots[top][0]].key, spots[top][1])
    hidden = sum(not any(row.mask) for row in rows)
    scope += f" ({hidden} fully masked)" if hidden else ""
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
    raw = not trace.evidence.transform
    if prefill and not raw:
        aside = "B was not compared, engines score a prompt without the sampling transform"
    later = (prefill, prefill_again) if raw else (None, None)
    pairs, unusable = again(trace, spots, *later, actor_again)
    findings += [finding for finding, _ in unusable]
    astray, i = misplaced(rows, spots, gaps, not doubts)
    wrong = Finding("FAIL", "parity_alignment", place(rows[i].key), reason=astray)
    if gate is None or doubts:
        # Missing evidence never excuses what no weights could produce.
        mean, reason, cause = balance(gaps, ())
        if mean > 1 and reason and not blank and _independent(trace.evidence):
            findings.append(Finding("FAIL", "parity_mean", "", 1.0, mean, reason))
            probes.insert(0, cause)
        third = [x for x in _second_opinion(trace, pairs, gate) if x[0].status == "FAIL"]
        findings += [finding for finding, _ in third]
        probes[0:0] = [probe for f, probe in (*third, *unusable) if f.status == "FAIL"]
        if astray:
            findings.append(wrong)
            probes.insert(0, ALIGN)
        note = "; ".join(filter(None, (f"measured but not judged: {measured}", aside)))
        return Result(tuple(findings), scope, note, worst, probes[0], early, metrics, gate)
    scope += f", limits p99 {gate.max_p99:g} and {gate.max_tail_rate:.2%} beyond x{gate.ratio:g}"
    scope += f" ({gate.source})"

    verdict = _judge(rows, spots, gaps, groups, metrics, gate)
    local = any(f.check in ("parity_slice", "parity_stretch") for f in verdict.findings)
    mean, reason, cause = balance(gaps, verdict.hits if local else ())
    if reason:
        reason = f"mean ratio of the sampled tokens: {reason}"
        findings.append(Finding("FAIL", "parity_mean", "", 1.0, mean, reason))
    # Too small to break a limit, too regular to be noise.
    if not verdict.findings and (astray or reason):
        findings += [wrong] if astray else []
        probe = (*probes, ALIGN if astray else cause)[0]
        return Result(tuple(findings), scope, aside, worst, probe, early, metrics, gate)
    if not verdict.findings:
        loss = rounded(rows, spots)
        if not trace.evidence.bitwise and (doubt := copied(rows)):
            findings.append(Finding("UNKNOWN", "parity_evidence", reason=doubt))
            probes.append("collect_frozen_recompute")
        else:
            findings.append(Finding("PASS", "parity", reason=measured))
        third = _second_opinion(trace, pairs, gate)
        findings += [finding for finding, _ in third]
        third += unusable
        probes[0:0] = [probe for finding, probe in third if finding.status == "FAIL"]
        probes += [probe for _, probe in third]
        note = "; ".join(filter(None, (loss, aside)))
        probe = (*probes, "")[0]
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
    for name, (one, two) in pairs.items():
        if shared := one.keys() & two.keys():
            metrics[name] = _stats((two[spot] - one[spot] for spot in shared), tail)
    lead, direct = (astray, ALIGN) if astray else signature(rows, spots, hits)
    if cause == RAW and direct in (RAW, INVALID):
        # A filter bends the scores much like a temperature, and scores 0 where one token is left.
        lead, direct = "", RAW
    shaped = probe == RECORD and RAW in (direct, cause)  # B is raw and A is not
    if shaped or direct == ALIGN or probe == NO_PREFILL:  # no further pass of the engine is needed
        probe = direct or cause or (RAW if trace.evidence.transform else probe)
    notes = [sided, lead]
    if before is not None and check(before, gate=gate).status == "PASS":
        probe = "resync_same_revision_and_rescore"
        notes.append("the job passed before its update, so check that the new weights arrived")
    probe = probes[0] if probes else probe
    note = "; ".join(filter(None, [*notes, aside]))
    first = {**verdict.first, **{k: min(t, verdict.first.get(k, t)) for k, t in early.items()}}
    beyond = tuple((rows[i].key, t) for i, t in past)
    return Result(tuple(findings), scope, note, worst, probe, first, metrics, gate, beyond)


def calibrate(
    traces: Iterable[Trace],
    *,
    margin: float = 1.5,
    ratio: float = 2.0,
    min_tokens: int = 256,
    min_prompts: int = 1,
) -> Gate:
    """Limits from runs known to be healthy: the worst of each measure, widened by margin.

    Every run needs complete evidence and the same recorded environment. The limits are only
    applied to that environment.
    """
    runs = list(traces)
    environments = {run.evidence.environment for run in runs}
    if len(environments) != 1 or None in environments:
        raise ValueError("healthy runs need one recorded environment, the same for all")
    wide = Gate(1e300, 0.999, ratio, min_tokens, min_prompts)
    results = [check(run, gate=wide) for run in runs]
    for result in results:
        if not result.ok:
            raise ValueError(f"cannot calibrate on this run:\n{result}")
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
    )
