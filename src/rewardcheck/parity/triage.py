"""After a parity failure: which side moved, and which known convention fits the numbers."""

from __future__ import annotations

import math
import struct
from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from itertools import product
from typing import Any, NamedTuple

from ..gae import _is_num, _plain
from ..report import Finding
from .capture import Row, Trace, place

Spot = tuple[int, int]  # row index and response token
Scores = dict[Spot, float]
Pairs = Sequence[tuple[float, float]]
CLUSTER = 8  # tokens inside one response are correlated, fewer than this is no pattern
CHANCE = 1e-4  # blame something only when chance would produce it less often than this
LEVELS = (0.05, 0.2, 0.7)  # gaps from the noise of a healthy stack up to a doubled probability
RAW = "recapture_raw_scores_at_temperature_1"
NO_PREFILL = "collect_prefill_B_and_repeats"
CROSS = "check_weights_then_compare_layers_and_routing"
RECORD = "compare_score_definition_first_token_and_cache"
ALIGN = "fix_token_or_row_alignment"
INVALID = "fix_invalid_scores"
PREFILL = "fix_prefill_scoring"
OTHER = -1  # in a shared copy, the ID of any token but the one that was sampled
# Formats that keep fewer digits, by their significant bits or their decimal places.
GRIDS = (("bfloat16", 8, 0), ("float16", 11, 0), *((f"{n} decimals", 0, n) for n in range(2, 7)))
CUTS: tuple[Callable[[float], int], ...] = (round, math.floor, math.ceil)


def chance(hits: int, total: int, rate: float) -> float:
    """Upper bound on the odds of at least hits when each token is one with probability rate."""
    if rate >= 1 or hits <= rate * total:
        return 1.0
    if rate == 0:  # a full-row match probability can underflow for long responses
        return 0.0
    ways = math.lgamma(total + 1) - math.lgamma(hits + 1) - math.lgamma(total - hits + 1)
    exact = math.exp(ways + hits * math.log(rate) + (total - hits) * math.log1p(-rate))
    # Every later term is smaller by at least this factor, so a geometric series bounds the tail.
    shrink = (total - hits) / (hits + 1) * rate / (1 - rate)
    return min(1.0, exact / (1 - shrink))


def copied(rows: Sequence[Row]) -> str:
    """Two engines do not agree to the last bit by accident, a copy always does.

    A token that is almost certain says nothing, rounding makes it the same number on both sides.
    """
    telling = [
        [
            (a, c)
            for a, c, keep in zip(row.rollout, row.actor, row.mask, strict=True)
            if keep and is_score(a) and is_score(c) and min(a, c) < -1e-3
        ]
        for row in rows
    ]
    kept = [own for own in telling if own]
    pairs = [pair for own in kept for pair in own]
    whole = [own for own in kept if all(map(_identical, own))]
    values, equal = {a for own in whole for a, _ in own}, sum(map(_identical, pairs))
    if len(values) >= 2 and (len(whole) == len(kept) or _stand_out(kept, whole)):
        text = f"the scores of {len(whole)} of {len(rows)} responses are bit-identical"
    elif len(pairs) >= 4 * CLUSTER and equal >= 0.97 * len(pairs):
        text = f"{equal} of {len(pairs)} scores are bit-identical"
    else:
        return _shortened(pairs)
    return (
        f"{text}, which is what a copy looks like: declare bitwise=True if this stack promises it"
    )


def _identical(pair: tuple[float, float]) -> bool:
    a, c = pair
    return a == c or struct.pack("f", a) == struct.pack("f", c)


def _stand_out(kept: Sequence[Pairs], whole: Sequence[Pairs]) -> bool:
    """Whether more responses agree in full than the agreement of all the others explains.

    Some stacks agree on most tokens, and then this says nothing.
    """
    others = [own for own in kept if not all(map(_identical, own))]
    equal, total = sum(sum(map(_identical, own)) for own in others), sum(map(len, others))
    if sum(map(len, whole)) < 2 * CLUSTER or 2 * equal > total:
        return False
    rate = (equal + 1) / (total - len(others) + 1)  # each of them holds one that differs
    odds = [rate ** len(own) for own in kept]
    return chance(len(whole), len(odds), sum(odds) / len(odds)) < CHANCE


def _shortened(pairs: Pairs) -> str:
    """Whether one side is the other with fewer digits, rounded or cut off alike everywhere."""
    spare = 0.03 * len(pairs)
    for side, other in (("trainer", "engine"), ("engine", "trainer")):
        both = pairs if side == "trainer" else [(c, a) for a, c in pairs]
        if len({rough for _, rough in both}) < 2 * CLUSTER:
            continue
        for (name, bits, places), cut in product(GRIDS, CUTS):
            misses = 0
            for fine, rough in both:
                step = 2.0 ** (math.frexp(fine)[1] - bits) if bits else 10.0**-places
                # Decimals may have been stored in float32 again, the binary formats are exact.
                off = abs(rough / step - cut(fine / step))
                misses += off > (0 if bits else 1e-7 * abs(fine / step))
                if misses > spare:
                    break
            else:
                text = f"{len(pairs) - misses} of {len(pairs)} scores of the {side} are the "
                text += f"{other}'s in {name}. A copy looks like this, or a measurement that was "
                return text + "rounded before it was saved: record both in full precision"
    return ""


def _mean(gaps: Sequence[float]) -> tuple[float, bool]:
    """Mean of exp(gap), and whether it is off one by more than chance and rounding explain."""
    excess = [math.exp(min(gap, 20.0)) - 1 for gap in gaps]
    off, spread = sum(excess), math.sqrt(sum(x * x for x in excess))
    return 1 + off / len(gaps), abs(off) > 6 * spread and abs(off) > 0.005 * len(gaps)


def _lucky(gaps: Sequence[float]) -> int:
    """How many tokens the trainer finds likelier than the engine by more than luck allows.

    Whatever weights the trainer holds, a token drawn from the engine's scores gains g nats with
    odds of at most exp(-g), after any prefix.
    """
    ranked = sorted((gap for gap in gaps if gap > 1), reverse=True)[:64]
    for count, gap in enumerate(ranked, 1):
        if chance(count, len(gaps), math.exp(-min(gap, 700))) * 64 < CHANCE:
            return count
    return 0


def balance(gaps: Sequence[float], local: Sequence[int]) -> tuple[float, str, str]:
    """Mean of the ratios exp(C - A). If it cannot be one, also the reason and the next probe.

    A token drawn from the engine's scores has an expected ratio of one whatever weights the
    trainer holds: the sum of A * C / A over the vocabulary is the sum of C. That is true after
    any prefix, so the tokens of one response add up like independent ones.
    """
    mean, odd = _mean(gaps)
    if (odd and mean > 1) or _lucky(gaps):
        reason = "the tokens were not drawn from the scores the engine recorded, or the trainer "
        return mean, reason + "scored them at other positions", RECORD
    # A defect in one place moves the mean too. A filter lowers it wherever a token had rivals.
    known = set(local)
    rest = [gap for n, gap in enumerate(gaps) if n not in known and gap > -3]
    wild = sum(abs(gap) >= 3 for gap in gaps)
    if not odd or not rest or wild > 0.01 * len(gaps) or not _mean(rest)[1]:
        return mean, "", ""
    reason = f"the trainer gives {1 - mean:.1%} to tokens the engine could not pick, as with "
    return mean, reason + "top-p, top-k, min-p or a banned token", RAW


def _temperature(rows: Sequence[Row], spots: Sequence[Spot]) -> float:
    """How much sharper the engine's scores are than the trainer's, as a temperature ratio.

    With one serious rival the odds of a token are exp(margin / temperature), so the log odds of
    both sides lie on a line whose slope is the ratio of their temperatures.
    """
    low, high = math.log(0.5), math.log(0.999)
    pairs = [(rows[i].actor[t], rows[i].rollout[t]) for i, t in spots]
    odds = [
        [math.log(-math.expm1(x)) - x for x in pair]
        for pair in pairs
        if low < min(pair) and max(pair) < high
    ]
    if len(odds) < 4 * CLUSTER:
        return 1.0
    x, y = (sum(side) / len(odds) for side in zip(*odds, strict=True))
    xx, yy = sum((p - x) ** 2 for p, _ in odds), sum((q - y) ** 2 for _, q in odds)
    xy = sum((p - x) * (q - y) for p, q in odds)
    if xy <= 0.93 * math.sqrt(xx * yy):  # not a line, the sides differ in more than scale
        return 1.0
    return 2 * xy / (yy - xx + math.sqrt((yy - xx) ** 2 + 4 * xy * xy))


def _is_bf16(x: float) -> bool:
    raw = struct.pack(">f", x)
    return raw[2:] == b"\0\0" and struct.unpack(">f", raw)[0] == x


class _Fit(NamedTuple):
    """How well the trainer's scores of a response go with engine scores of something else."""

    near: float = 0.0  # log of the odds that wrong scores land there by accident
    odds: float = 0.0  # and that sound ones do
    telling: int = 0  # tokens where the two engine scores are too far apart to be near both
    misses: int = 0

    def __add__(self, other: tuple[Any, ...]) -> _Fit:
        return _Fit(*(x + y for x, y in zip(self, other, strict=True)))

    def holds(self) -> bool:
        return 10 * self.misses <= self.telling

    def beats(self, tries: int, rows: int = 1) -> bool:
        """Is this no accident, after so many alternatives were tried for so many responses?"""
        ways = math.lgamma(self.telling + 1) - math.lgamma(self.misses + 1)
        ways += math.log(tries) - math.lgamma(self.telling - self.misses + 1)
        sure = self.odds + ways + math.log(rows) < math.log(CHANCE)
        return self.holds() and sure and self.near + ways < math.log(0.01)


def _fit(
    order: Sequence[tuple[float, int]],
    row: Row,
    level: float,
    rate: float,
    other: Callable[[int], float | None],
) -> _Fit:
    near, odds, telling, misses = 0.0, 0.0, 0, 0
    for luck, t in order:  # the least likely coincidences first, so that most others fail at once
        theirs = other(t)
        if theirs is None or abs(theirs - row.rollout[t]) <= 2 * level:
            continue
        telling += 1
        if abs(theirs - row.actor[t]) <= level:
            near, odds = near + math.log(luck), odds + math.log(min(luck, rate))
        else:
            misses += 1
            if misses > 2 and 2 * misses > telling:
                break
    return _Fit(near, odds, telling, misses)


def _luck(pool: Sequence[float], a: float, c: float, level: float) -> float:
    """Share of the scores far from a that lie near c."""

    def count(low: float, high: float) -> int:
        return max(bisect_right(pool, high) - bisect_left(pool, low), 0)

    far = len(pool) - count(a - 2 * level, a + 2 * level)
    near = count(c - level, c + level)
    near -= count(max(c - level, a - 2 * level), min(c + level, a + 2 * level))
    return (near + 1) / (far + 1)


def misplaced(
    rows: Sequence[Row], spots: Sequence[Spot], gaps: Sequence[float], settled: bool
) -> tuple[str, int]:
    """Scores that go with another token or another response, and the first such response.

    No weights do that, so it holds without evidence. The odds of an accident come from the
    scores of the whole batch, and once the evidence is settled also from how rarely the other
    responses are off.
    """
    pool = sorted(rows[i].rollout[t] for i, t in spots[:: len(spots) // 10_000 + 1])
    sizes, count = Counter(i for i, _ in spots), len(rows)
    for level in LEVELS:
        off = Counter(i for (i, _), gap in zip(spots, gaps, strict=True) if abs(gap) > level)
        broken = [i for i in off if off[i] > 0.15 * sizes[i]]
        most = 2 * len(broken) > count
        broken = sorted(broken, key=lambda i: -off[i] / sizes[i])[:64]
        fit: dict[int, Callable[[Callable[[int], float | None]], _Fit]] = {}
        for i in broken:
            rate = (off.total() - off[i] + 1) / (len(gaps) - sizes[i] + 1) if settled else 1.0
            a, c, kept = rows[i].rollout, rows[i].actor, rows[i].mask
            early = [t for t, keep in enumerate(kept) if keep][:256]
            order = sorted((_luck(pool, a[t], c[t], level), t) for t in early)
            fit[i] = partial(_fit, order, rows[i], level, rate)
        for step, side in ((1, "next"), (-1, "previous")):
            fits = {i: fit[i](partial(_beside, rows[i], step)) for i in broken}
            tries = 2 * len(LEVELS)
            late = sorted(i for i, own in fits.items() if own.beats(tries, count))
            if sum(fits.values(), _Fit()).beats(tries):
                late = late or sorted(broken)
                if most:
                    text = f"consistent when every trainer score belongs to the {side} token"
                    return text, late[0]
            if late:
                text = f"the trainer's scores of {_responses(late, rows)} belong to the {side} "
                return text + "token", late[0]
        best: dict[int, tuple[_Fit, int]] = {}
        for i in broken:
            others = ((fit[i](partial(_theirs, rows[i], rows[j], level)), j) for j in range(count))
            best[i] = min(
                (pair for pair in others if pair[1] != i and pair[0].holds()),
                default=(_Fit(), i),
                key=lambda pair: pair[0].odds,
            )
        tries, swaps = len(LEVELS) * count, {}
        for i, (own, j) in best.items():
            back, mine = best.get(j, (_Fit(), j))  # two that changed places vouch for each other
            if own.beats(tries, count) or (mine == i != j and (own + back).beats(tries * count)):
                swaps[i] = j
        if swaps:
            first = min(swaps)
            text = f"the trainer's scores of {_responses(sorted(swaps), rows)} fit another response"
            text += (
                f", {rows[first].key} has those of {rows[swaps[first]].key}: check the order in "
            )
            return text + "which rows are gathered", first
    return "", 0


def _beside(row: Row, step: int, t: int) -> float | None:
    there = t + step
    return row.rollout[there] if 0 <= there < len(row.mask) and row.mask[there] else None


def _responses(found: Sequence[int], rows: Sequence[Row]) -> str:
    return f"{len(found)} responses" if len(found) > 1 else f"response {rows[found[0]].key}"


def _theirs(mine: Row, other: Row, level: float, t: int) -> float | None:
    """The engine's score of another response here, unless both may hold the same text."""
    if t >= len(other.mask) or not other.mask[t]:
        return None
    if mine.tokens is not None and other.tokens is not None:
        return None if mine.tokens[t] == other.tokens[t] else other.rollout[t]
    if mine.token_groups is not None and other.token_groups is not None:
        return None if mine.token_groups[t] == other.token_groups[t] else other.rollout[t]
    return None if abs(mine.actor[t] - other.actor[t]) <= 2 * level else other.rollout[t]


def rounded(rows: Sequence[Row], spots: Sequence[Spot]) -> str:
    for side in ("engine", "trainer"):
        scores = {(rows[i].rollout if side == "engine" else rows[i].actor)[t] for i, t in spots}
        if len(scores) >= 2 * CLUSTER and all(map(_is_bf16, scores)):
            return f"every score of the {side} is a bfloat16 number, rounded before it was saved"
    return ""


def signature(rows: Sequence[Row], spots: Sequence[Spot], hits: Sequence[int]) -> tuple[str, str]:
    """Name a convention that fits these numbers, and the probe it makes the obvious next one.

    It is a lead to follow, not a verdict.
    """
    columns = {
        "engine": [rows[i].rollout[t] for i, t in spots],
        "trainer": [rows[i].actor[t] for i, t in spots],
    }
    for side, other in (("engine", "trainer"), ("trainer", "engine")):
        value, times = Counter(columns[side][n] for n in hits).most_common(1)[0]
        varied = len({columns[other][n] for n in hits}) > 1
        if times > 1 and times >= 0.9 * len(hits) and varied:
            text = f"the {side} reports exactly {value:g} at {times} of {len(hits)}: a placeholder"
            return text, INVALID
    if abs((scale := _temperature(rows, spots)) - 1) >= 0.1:
        return f"the engine's scores fit the trainer's at a temperature near {scale:.2f}", RAW
    if text := rounded(rows, spots):
        return text, ""
    if all(rows[i].prompt is not None for i, _ in spots):
        before = [(rows[i].prompt or 0) + t for i, t in spots]
        onset = min(before[n] for n in hits)
        late = sum(size >= onset for size in before)
        if min(late, len(before) - late) >= 2 * CLUSTER and len(hits) > 0.5 * late:
            return f"no token is off until {onset} tokens come before it", ""
    return "", ""


def is_score(x: float) -> bool:
    return -1000 < x <= 1e-5  # engines write -9999 or the lowest float for a banned token


def impossible(key: str, side: str, bad: Sequence[tuple[int, float]]) -> Finding:
    """One line for all the values of a response that are no log probabilities."""
    t, x = bad[0]
    reason = f"{x:g} from the {side} is not a log probability"
    reason += f", first of {len(bad)} in this response" if len(bad) > 1 else ""
    return Finding("FAIL", "parity_value", place(key, t), reason=reason)


def _read(trace: Trace, given: Mapping[str, Any] | None, side: str) -> tuple[Scores, list[Finding]]:
    """Scores measured afterwards, by position. One that is absent or fits no token is reported."""
    scores: Scores = {}
    findings = []
    if given is not None and not given:
        findings.append(Finding("UNKNOWN", f"parity_{side}", reason=f"the {side} holds no sample"))
    index = {row.key: i for i, row in enumerate(trace.rows)}
    for key, listed in (given or {}).items():
        i, spot, reason, listed = index.get(str(key)), place(str(key)), "", _plain(listed)
        if i is None:
            findings.append(Finding("UNKNOWN", f"parity_{side}", spot, reason="unknown sample"))
            continue
        row, own = trace.rows[i], dict[Spot, float]()
        if not isinstance(listed, (list, tuple)) or len(listed) != len(row.mask):
            size = len(listed) if isinstance(listed, (list, tuple)) else "no"
            reason = f"the {side} has {size} scores for {len(row.mask)} response tokens"
        elif side == "prefill" and not all(
            isinstance(x, (list, tuple)) and len(x) == 2 for x in listed
        ):
            reason = "the prefill needs a (score, token ID) pair for every response token"
        elif (
            side == "prefill" and not row.tokens and any(x[1] not in (None, OTHER) for x in listed)
        ):
            reason = "token IDs were not kept, so prefill scores cannot be matched"
        else:
            bad = []
            for t in (t for t, kept in enumerate(row.mask) if kept):
                x, token = listed[t] if side == "prefill" else (listed[t], None)
                if _is_num(x) and not is_score(x):
                    bad.append((t, x))
                elif token != (row.tokens[t] if side == "prefill" and row.tokens else None):
                    reason, spot = (
                        "the prefill does not name the token sampled here",
                        place(row.key, t),
                    )
                    break
                elif not _is_num(x):
                    reason, spot = f"no score from the {side} here", place(row.key, t)
                    break
                else:
                    own[i, t] = float(x)
            if bad:
                findings.append(impossible(row.key, side, bad))
        if reason:  # the whole response is set aside
            findings.append(Finding("UNKNOWN", f"parity_{side}", spot, reason=reason))
        else:
            scores |= own
    if len(scores) >= 2 * CLUSTER and len(values := set(scores.values())) == 1:
        reason = f"every score of the {side} is {values.pop():g}, a placeholder and no measurement"
        findings.append(Finding("UNKNOWN", f"parity_{side}", reason=reason))
        scores = {}
    return scores, findings


def again(
    trace: Trace,
    spots: Sequence[Spot],
    prefill: Mapping[str, Any] | None,
    prefill_again: Mapping[str, Any] | None,
    actor_again: Mapping[str, Any] | None,
) -> tuple[dict[str, tuple[Scores, Scores]], list[tuple[Finding, str]]]:
    """The other pairs of columns to compare, then what is wrong with scores measured later."""
    a = {(i, t): trace.rows[i].rollout[t] for i, t in spots}
    c = {(i, t): trace.rows[i].actor[t] for i, t in spots}
    b, one = _read(trace, prefill, "prefill")
    b2, two = _read(trace, prefill_again, "prefill")
    c2, three = _read(trace, actor_again, "trainer")
    wrong = [(finding, PREFILL) for finding in (*one, *two)]
    wrong += [(finding, "collect_frozen_recompute") for finding in three]
    any_b = b2 | b  # the second prefill may cover other responses than the first
    return {"A/B": (a, any_b), "B/C": (any_b, c), "B/B": (b, b2), "C/C": (c, c2)}, wrong


def triage(
    rows: Sequence[Row],
    beyond: Sequence[Spot],
    limit: float,
    pairs: Mapping[str, tuple[Scores, Scores]],
) -> tuple[str, str, list[Finding]]:
    """Which side moved at the tokens beyond the limit. Repeats come first, then B decides."""
    (a, b), (_, c) = pairs["A/B"], pairs["B/C"]
    for name, side in (("B/B", "engine"), ("C/C", "trainer")):
        x, y = pairs[name]
        shared = [spot for spot in beyond if spot in x and spot in y]
        noisy = [spot for spot in shared if abs(y[spot] - x[spot]) > abs(c[spot] - a[spot]) / 2]
        if shared and len(noisy) >= 0.2 * len(shared):
            top = max(noisy, key=lambda spot: abs(y[spot] - x[spot]))
            reason = f"scoring twice moves the {side} by half the gap or more at {len(noisy)} of "
            reason += f"{len(shared)} tokens beyond the limit"
            where = place(rows[top[0]].key, top[1])
            found = Finding("UNKNOWN", "parity_repeat", where, x[top], y[top], reason)
            return f"stabilize_{side}_then_repeat", "", [found]
    covered = [spot for spot in beyond if spot in b]
    if not covered:
        return NO_PREFILL, "", []
    # The gap is wider than the limit, so B cannot be near both ends of it.
    count = len(covered)
    near_a = sum(abs(b[spot] - a[spot]) <= limit / 2 for spot in covered)
    near_c = sum(abs(b[spot] - c[spot]) <= limit / 2 for spot in covered)
    if near_a >= 0.8 * count:
        note = f"prefill agrees with the engine's record at {near_a} of {count} tokens beyond the "
        note += "limit, so the gap opens between engine and trainer"
        return CROSS, note, []
    if near_c >= 0.8 * count:
        note = f"prefill agrees with the trainer at {near_c} of {count} tokens beyond the limit, "
        note += "so look at the generation path, its cache and what it records as the score"
        return RECORD, note, []
    note = f"of {count} tokens beyond the limit prefill is near the engine's record at {near_a} "
    note += f"and near the trainer at {near_c}"
    return "shrink_to_one_sample_and_recapture", note, []
