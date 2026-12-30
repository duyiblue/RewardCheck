"""Importance weights and rejection masks recomputed from the scores they were derived from."""

from __future__ import annotations

import math
import struct
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal

from .._arrays import _cell_problem, _coarse, _finite, _is_num, _plain
from ..report import Finding, Report
from .capture import Trace, place
from .triage import is_score

CLAMP = 20.0  # verl bounds the log ratio here before it takes the exponential


def _positive(value: Any) -> bool:
    return _is_num(value) and _finite(value) and bool(value > 0)


def _is_pair(value: Any) -> bool:
    pair = isinstance(value, (tuple, list)) and len(value) == 2 and all(map(_positive, value))
    return pair and bool(value[0] <= value[1])


def _named(keys: list[str]) -> str:
    more = f" and {len(keys) - 5} more" if len(keys) > 5 else ""
    return f" ({', '.join(keys[:5])}{more})" if keys else ""


def in_order(value: Any, keys: Iterable[str]) -> Any:
    """Rows named by sample ID in the order of the case. One too few or too many fits nothing."""
    if not isinstance(value, Mapping):
        return value
    named = {str(key): row for key, row in value.items()}
    if len(named) != len(value):  # for example, 7 and "7" name the same sample
        return []
    return [named.pop(key, None) for key in keys] + list(named.values())


def fits(grid: Any, sizes: list[int]) -> bool:
    """One value for every response token."""
    return (
        isinstance(grid, (list, tuple))
        and [len(x) if isinstance(x, (list, tuple)) else None for x in grid] == sizes
    )


def _f32(x: float) -> float:
    try:
        return float(struct.unpack("f", struct.pack("f", x))[0])
    except OverflowError:  # Python 3.14 raises where earlier native packing returned infinity.
        return math.copysign(math.inf, x)


def _rule(
    a: float,
    c: float,
    cap: float | tuple[float, float] | None,
    keep: tuple[float, float] | None,
    log_keep: tuple[float, float] | None,
    cast: Callable[[float], float],
) -> tuple[bool, float, float]:
    """verl compares token_k1 in log space and IcePop on the exponentiated tensor."""
    gap = max(-CLAMP, min(CLAMP, cast(cast(c) - cast(a))))
    ratio = cast(math.exp(gap))
    allowed = keep is None or cast(keep[0]) <= ratio <= cast(keep[1])
    if log_keep is not None:
        allowed = cast(log_keep[0]) <= gap <= cast(log_keep[1])
    if cap is None:
        expected = 1.0
    elif isinstance(cap, (tuple, list)):
        expected = ratio if cast(cap[0]) <= ratio <= cast(cap[1]) else 0.0
    else:
        expected = min(ratio, cast(cap))
    return allowed, expected, ratio


def _matches(x: float | None, expected: float) -> bool:
    if x is None or x < 0 or (x == 0) != (expected == 0):
        return False
    return abs(x - expected) <= 1e-4 * expected


def check_correction(
    trace: Trace,
    *,
    weights: Any = None,
    cap: float | tuple[float, float] | None = None,
    mask: Any = None,
    keep: tuple[float, float] | None = None,
    inverse_keep: tuple[float, float] | None = None,
    normalized: bool = False,
    precision: Literal["float32", "float64"] | None = None,
) -> Report:
    """Check the importance weights and the mask that reach the loss against the declared rule.

    weights are the ones the loss multiplies in. cap truncates the ratio exp(C - A), a pair
    (low, high) zeroes every ratio outside it instead. keep rejects tokens whose ratio leaves
    its range, mask is the response mask after that. Leave weights and cap out for a job that
    only rejects. Pass weights and mask as rows in the order of the case, or by sample ID where
    the loss reads another order. The rule is recomputed here from the scores. Correct weights
    soften a mismatch, they do not make the two sides agree.

    keep compares the rounded ratio. For verl token_k1, pass its original (low, high)
    as inverse_keep to compare the log ratio directly in the trainer's precision.
    precision is the dtype used for the entire correction. Without it, exactly one matching
    dtype gives UNKNOWN. If neither explains the batch, the check fails. All bounds are
    inclusive and strictly positive.
    """
    keys = [row.key for row in trace.rows]
    weights, mask = in_order(weights, keys), in_order(mask, keys)
    rule = f"keep={keep}" if inverse_keep is None else f"inverse_keep={inverse_keep}"
    scope = f"{trace.origin}, token-level rollout correction, cap={cap}, {rule}"
    if precision not in (None, "float32", "float64"):
        raise ValueError("precision must be float32, float64 or None")
    if precision:
        scope += f", precision={precision}"
    if keep is not None and inverse_keep is not None:
        raise ValueError("give either keep or inverse_keep, never both")
    limits = inverse_keep if inverse_keep is not None else keep
    if (limits is not None and not _is_pair(limits)) or not (
        cap is None or _positive(cap) or _is_pair(cap)
    ):
        raise ValueError("bounds must be finite positive numbers, ordered (low, high) for pairs")
    log_keep = None
    if inverse_keep is not None:
        log_keep = -math.log(inverse_keep[1]), -math.log(inverse_keep[0])
    # A boundary may fit just one precision. Every such observation must require the same one.
    required: dict[str, list[Finding]] = {}

    def needs(check: str, spot: str, double: bool) -> None:
        dtype = "float64" if double else "float32"
        reason = f"only {dtype} fits here. Specify the correction precision"
        required.setdefault(dtype, []).append(Finding("UNKNOWN", check, spot, reason=reason))

    if precision != "float64" and cap is not None:
        bounds = cap if isinstance(cap, (tuple, list)) else (cap,)
        if not all(_positive(_f32(x)) for x in bounds):
            if precision == "float32":
                raise ValueError("cap must stay positive and finite in float32")
            needs("correction_input", "cap", True)

    def unknown(reason: str) -> Report:
        return Report((Finding("UNKNOWN", "correction_input", reason=reason),), scope)

    if normalized:
        return unknown("batch-normalized weights are not covered, pass them before that step")
    if any(finding.status != "PASS" for finding in trace.problems):
        return unknown("the scores could not be paired, run parity.check first")
    if (weights is None) != (cap is None) or (cap is None and limits is None):
        return unknown("the rule needs weights with their cap, a mask with its keep range, or both")
    if limits is not None and mask is None:
        return unknown("a rejection rule needs the mask it produced")
    if coarse := _coarse("the weights", weights):
        return unknown(coarse)
    rows, sizes = trace.rows, [len(row.mask) for row in trace.rows]
    after = [row.mask for row in rows] if mask is None else _plain(mask)
    given = [[1.0] * size for size in sizes] if weights is None else _plain(weights)
    if not rows or not (fits(given, sizes) and fits(after, sizes)):
        return unknown("weights and mask need one value for every response token of the case")
    for row, marks in zip(rows, after, strict=True):
        for t, mark in enumerate(marks):
            status, problem = _cell_problem(mark, True)
            if problem:
                error = Finding(
                    status, "correction_mask", place(row.key, t), reason=f"mask {problem}"
                )
                return Report((error,), scope)
        for a, c, kept in zip(row.rollout, row.actor, row.mask, strict=True):
            if kept and not (is_score(a) and is_score(c)):
                return unknown("a score is no log probability, so no ratio follows from it")
    findings: list[Finding] = []
    changed, dropped, left, total = list[str](), list[str](), 0, 0
    cast = _f32 if precision == "float32" else float
    for row, own, marks in zip(rows, given, after, strict=True):
        touched, remaining = False, 0
        for t, kept in enumerate(row.mask):
            spot, stays = place(row.key, t), bool(marks[t])
            total += kept
            remaining += stays
            if not kept:
                if stays:
                    reason = "masked out before rejection, yet it reaches the loss"
                    findings.append(Finding("FAIL", "correction_mask", spot, 0, 1, reason))
                continue
            a, c = row.rollout[t], row.actor[t]
            allowed, expected, ratio = _rule(a, c, cap, keep, log_keep, cast)
            other, alternate = allowed, expected
            if precision is None:
                other, alternate, _ = _rule(a, c, cap, keep, log_keep, _f32)
            if allowed != other:
                needs("correction_mask", spot, stays == allowed)
            elif stays != allowed:
                reason = f"ratio {ratio:.4g} {'inside' if allowed else 'outside'} the kept range"
                pair = float(allowed), float(stays)
                findings.append(Finding("FAIL", "correction_mask", spot, *pair, reason))
            if not stays:
                continue
            touched = touched or abs(expected - 1) > 1e-3
            x = own[t]
            seen = float(x) if _is_num(x) and _finite(x) else None
            matches = _matches(seen, expected)
            if matches != _matches(seen, alternate):
                needs("correction_weight", spot, matches)
            elif not matches:
                reason = f"weight of a token with ratio {ratio:.4g}"
                findings.append(Finding("FAIL", "correction_weight", spot, expected, seen, reason))
        changed += [row.key] if touched else []
        dropped += [row.key] if any(row.mask) and not remaining else []
        left += remaining
    if len(required) == 2:
        reason = "no single precision explains the batch. " + " and ".join(
            f"{items[0].check} at {items[0].position} needs {dtype}"
            for dtype, items in required.items()
        )
        findings.insert(0, Finding("FAIL", "correction_precision", reason=reason))
    elif required:
        findings.extend(next(iter(required.values())))
    if not left:
        findings.append(Finding("FAIL", "correction_mask", reason="no token reaches the loss"))
    count = f"{len(changed)} of {len(rows)} responses reweighted{_named(changed)}, "
    count += f"{len(dropped)} dropped entirely{_named(dropped)}, {left} of {total} tokens reach "
    count += "the loss"
    if trace.origin == "slime" and any(
        f.check == "correction_weight" and f.status == "FAIL" for f in findings
    ):
        count += ". slime's REINFORCE loss weighs with the scores of the policy it trains, which "
        count += "are not in this case"
    if findings:
        return Report(tuple(findings), scope, count)
    return Report((Finding("PASS", "correction", reason=count),), scope)
