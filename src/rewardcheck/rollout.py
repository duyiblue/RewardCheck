"""Check captured observations, right padding and the samples a loss actually uses.

Give each action an integer ID or a Python tuple (worker, env, episode, step) of integers.
Use a flat list of such tuples for composite IDs. A matrix with four integer columns could
instead be four parallel environments. Read arrays in bulk after collecting a small sample.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from ._arrays import _cell_problem, _grid, _plain, _shape, _shared
from .report import Finding, Report

_ID = int | tuple[int, int, int, int]
_Records = list[_ID | None]
_PROBES = {
    "observations": "Copy the actor input before stepping and read back the same action after storage.",
    "padding": "Compare each trajectory with its length before padding, including the last action.",
    "padded_ids": "Send action IDs through the same split and padding as the observations.",
    "restored_ids": "Read action IDs after the inverse transform in the original rollout order.",
    "loss": "Record IDs after this loss applies its own selection, just before reduction.",
    "loss_weights": "Capture the weight applied to each selected row alongside its action ID.",
    "denominator": "Record the divisor used by the reduction after masking and weighting.",
}


@dataclass(frozen=True)
class Result(Report):
    """Sample counts refer to actions, valid mask cells or loss uses, including repeats."""

    expected: int | None = None
    observed: int | None = None

    @property
    def coverage(self) -> dict[str, str]:
        result = {}
        for name in _PROBES:
            checks = tuple(f for f in self.findings if f.check == name)
            result[name] = Report(checks).status if checks else "NOT_CHECKED"
        return result

    @property
    def next_probe(self) -> str:
        status = self.status
        if status == "PASS":
            return ""
        return next((_PROBES[f.check] for f in self.findings if f.status == status), "")

    def __str__(self) -> str:
        details = " ".join(f"{name}={status}" for name, status in self.coverage.items())
        text = f"{super().__str__()}\n  coverage: {details}"
        return f"{text}\n  next: {self.next_probe}" if self.next_probe else text


def _integer(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _ids(records: Any) -> _Records | None:
    rows = records if isinstance(records, (list, tuple)) else _plain(records)
    if not isinstance(rows, (list, tuple, range)):
        return None
    keys: _Records = []
    for row in rows:
        value = _plain(row)
        if _integer(value):
            keys.append(value)
        elif isinstance(row, tuple) and len(value) == 4 and all(map(_integer, value)):
            keys.append((value[0], value[1], value[2], value[3]))
        else:
            keys.append(None)
    return None if keys and all(k is None for k in keys) else keys


def _where(key: _ID) -> str:
    if isinstance(key, int):
        return f"id={key}"
    worker, env, episode, step = key
    return f"worker={worker} env={env} episode={episode} t={step}"


def _unknown(check: str, reason: str) -> Finding:
    return Finding("UNKNOWN", check, reason=reason)


def _index(records: _Records, side: str, issues: list[Finding]) -> dict[_ID, int]:
    """Keep all unambiguous pairs, even if another capture is incomplete."""
    counts = Counter(records)
    for key, count in counts.items():
        if key is None:
            issues.append(_unknown("observations", f"{side} has missing or invalid IDs"))
        elif count > 1:
            issues.append(_unknown("observations", f"ambiguous {side} ID at {_where(key)}"))
    return {key: i for i, key in enumerate(records) if key is not None and counts[key] == 1}


def _close(a: float, b: float, atol: float, rtol: float) -> bool:
    if atol == rtol == 0:
        return a == b  # avoid rounding integer features through float
    return math.isclose(a, b, abs_tol=atol, rel_tol=rtol)


def _difference(a: Any, b: Any, atol: float, rtol: float) -> Finding | None:
    """Keep the feature axes for the first difference in one pair of observations."""
    if isinstance(a, (list, tuple)):
        missing = None
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            issue = _difference(x, y, atol, rtol)
            if issue:
                issue = replace(issue, position=f"[{i}]{issue.position}")
                if issue.status == "FAIL":
                    return issue
                missing = missing or issue
        return missing
    if isinstance(a, bool) and isinstance(b, bool):
        return None if a == b else Finding("FAIL", "observations", expected=a, observed=b)
    for side, value in (("actor", a), ("stored", b)):
        status, reason = _cell_problem(value, flag=False)
        if status:
            return Finding(status, "observations", reason=f"{side} observation {reason}")
    if _close(a, b, atol, rtol):
        return None
    return Finding("FAIL", "observations", expected=a, observed=b)


def check_observations(
    actor: Any,
    stored: Any,
    *,
    actor_ids: Any,
    stored_ids: Any,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> Result:
    """Pair independently copied actor and buffer observations in the same representation.

    Pass [sample, ...] arrays or a dict of such arrays, one per field. ID order may differ.
    Capture each side at the same preprocessing stage. Numeric features must agree
    exactly by default. Explicit tolerances follow math.isclose. A matching frame cannot
    establish its age or prove that the actor saw the intended environment output.
    """
    keys, read = _ids(actor_ids), _ids(stored_ids)
    issues: list[Finding] = []

    def result(*first: Finding) -> Result:
        return Result(
            (*first, *issues),
            "actor input and stored observation",
            "Only captured contents are checked. Equal frames can hide timing errors.",
            None if keys is None else len(keys),
            None if read is None else len(read),
        )

    if not keys or not read:
        return result(_unknown("observations", "need nonempty action IDs on both sides"))
    if any(_cell_problem(x, False)[0] or x < 0 for x in (atol, rtol)):
        return result(_unknown("observations", "atol and rtol must be finite and nonnegative"))
    left, right = _index(keys, "actor", issues), _index(read, "stored", issues)
    if left.keys() != right.keys():
        issues.append(_unknown("observations", "the captures must cover the same action IDs"))
    if isinstance(actor, Mapping) != isinstance(stored, Mapping):
        return result(_unknown("observations", "capture the same fields on both sides"))
    if not isinstance(actor, Mapping):
        actor, stored = {"obs": actor}, {"obs": stored}
    names = list(actor.keys())
    if not names or set(names) != set(stored.keys()):
        issues.append(_unknown("observations", "need identical nonempty observation fields"))
    fields = {}
    for name in names:
        if name not in stored:
            continue
        left_field, right_field = actor[name], stored[name]
        if _shared(left_field, right_field):
            reason = f"field={name} shares a reference. Copy or clone the actor input before step"
            issues.append(_unknown("observations", reason))
        a = _plain(left_field)
        b = a if left_field is right_field else _plain(right_field)
        if any(
            not isinstance(x, (list, tuple)) or len(x) != n
            for x, n in ((a, len(keys)), (b, len(read)))
        ):
            issues.append(_unknown("observations", f"field={name} needs one row per action ID"))
            continue
        fields[name] = a, b
    shapes: dict[str, tuple[int, ...]] = {}
    for key, i in left.items():
        if key not in right:
            continue
        j = right[key]
        for name, (a, b) in fields.items():
            position = f"{_where(key)} field={name}"
            # Most simulator frames are matching flat float vectors. Check those in one pass.
            x, y = a[i], b[j]
            if (
                isinstance(x, list)
                and isinstance(y, list)
                and x
                and len(x) == len(y)
                and all(
                    type(u) is float and type(v) is float and u == v and math.isfinite(u)
                    for u, v in zip(x, y, strict=True)
                )
                and shapes.setdefault(name, (len(x),)) == (len(x),)
            ):
                continue
            shape = _shape(a[i])
            if shape is None or 0 in shape or shape != _shape(b[j]):
                issues.append(_unknown("observations", f"{position} needs matching feature shapes"))
                continue
            if shape != shapes.setdefault(name, shape):
                issues.append(_unknown("observations", f"{position} has a different feature shape"))
            issue = _difference(a[i], b[j], atol, rtol)
            if not issue:
                continue
            issue = replace(issue, position=position + issue.position)
            if issue.status == "UNKNOWN":
                issues.append(issue)
                continue
            if not issue.reason:
                # Only name a candidate source for an exact, unique match of the whole field.
                matches = [k for k, index in left.items() if a[index] == b[j]]
                if len(matches) == 1:
                    hint = f"stored field matches the actor at {_where(matches[0])}"
                    issue = replace(issue, reason=hint)
            return result(issue)
    if issues:
        return result()
    return result(Finding("PASS", "observations", reason=f"{len(keys)} paired observations match"))


def _order(check: str, expected: _Records | None, recorded: Any, count: int) -> Finding:
    """Compare IDs in trajectory order, independently of the mask under test."""
    if not expected or len(expected) != count:
        return _unknown(check, "need one expected ID per original action")
    counts = Counter(expected)
    seen = _ids(recorded)
    if seen is None:
        return _unknown(check, "missing or invalid action IDs")
    for i, (left, right) in enumerate(zip(expected, seen, strict=False)):
        if left is not None and counts[left] == 1 and right is not None and left != right:
            return Finding(
                "FAIL", check, f"index={i}", reason=f"expected {_where(left)}, got {_where(right)}"
            )
    if len(seen) != count:
        return Finding("FAIL", check, "action count", count, len(seen))
    if None in counts or None in seen or len(counts) != count:
        return _unknown(check, "need unique expected IDs and complete observed action IDs")
    return Finding("PASS", check, reason=f"{count} action IDs in original order")


def check_padding(
    mask: Any,
    *,
    lengths: Any,
    padded_ids: Any = None,
    expected_ids: Any = None,
    restored_ids: Any = None,
) -> Result:
    """Check a [time, trajectory] mask against independent pre-padding lengths.

    For an identity check, supply flat expected_ids in original trajectory order (all of
    column 0, then column 1, ...), and padded_ids of shape [time, trajectory], restored_ids
    in original flat order, or both. Padding may carry arbitrary IDs. To check a loss,
    capture the samples that reach its reduction separately with check_loss.
    """
    marks, sizes = _plain(mask), _plain(lengths)
    steps = len(marks) if isinstance(marks, (list, tuple)) else 0
    width = len(sizes) if isinstance(sizes, (list, tuple)) else 0
    grid = _grid(marks, steps, width, True) if steps and width else None
    findings: list[Finding] = []
    # An unreadable mask need not hide a reordered action after the inverse transform.
    valid = width > 0 and all(_integer(n) and n >= 0 for n in sizes)
    expected = sum(sizes) if valid else None
    observed = None
    if not valid or grid is None or max(sizes) > steps:
        findings.append(_unknown("padding", "need a [T, N] mask and N integer lengths in [0, T]"))
    else:
        observed = 0
        for t, row in enumerate(grid):
            for col, value in enumerate(row):
                pos = f"trajectory={col} t={t}"
                active = int(t < sizes[col])
                status, why = _cell_problem(value, flag=True)
                if status:
                    findings.append(Finding(status, "padding", pos, reason=f"mask {why}"))
                    observed = None
                else:
                    if observed is not None:
                        observed += int(value)
                    if value != active:
                        why = "real action dropped" if active else "padding included"
                        findings.append(Finding("FAIL", "padding", pos, active, value, why))
        if not findings:
            if expected:
                counts = f"{expected} valid actions in {steps * width} cells"
                findings.append(Finding("PASS", "padding", reason=counts))
            else:
                findings.append(_unknown("padding", "no valid actions to check"))
    original = _ids(expected_ids)
    if padded_ids is not None or (expected_ids is not None and restored_ids is None):
        padded = padded_ids if isinstance(padded_ids, (list, tuple)) else _plain(padded_ids)
        rows = None
        if (
            valid
            and isinstance(padded, (list, tuple))
            and len(padded) == steps
            and max(sizes) <= steps
            and all(isinstance(row, (list, tuple)) and len(row) == width for row in padded)
        ):
            rows = [padded[t][j] for j, n in enumerate(sizes) for t in range(n)]
        findings.append(_order("padded_ids", original, rows, expected or 0))
    if restored_ids is not None:
        findings.append(_order("restored_ids", original, restored_ids, expected or 0))
    return Result(
        tuple(findings), "right-padded trajectories", expected=expected, observed=observed
    )


def _weights(
    wanted: _Records | None,
    seen: _Records | None,
    expected: Any,
    actual: Any,
    atol: float,
    rtol: float,
) -> Finding:
    """Repeated uses are interchangeable only within the same action ID."""
    check = "loss_weights"
    if expected is None or actual is None:
        return _unknown(check, "need both expected and consumed weights")
    groups: list[dict[_ID, list[float]]] = []
    incomplete: set[_ID] = set()
    for ids, values in ((wanted, _plain(expected)), (seen, _plain(actual))):
        if not ids or _shape(values) != (len(ids),):
            return _unknown(check, "need one weight per ID in both flat arrays")
        group: dict[_ID, list[float]] = {}
        for key, weight in zip(ids, values, strict=True):
            if key is None:
                continue
            status, reason = _cell_problem(weight, flag=False)
            if status == "FAIL":
                return Finding(status, check, _where(key), reason=f"weight {reason}")
            if status:
                incomplete.add(key)
            else:
                group.setdefault(key, []).append(weight)
        groups.append(group)
    left, right = groups
    # Unknown IDs on both sides could supply matching uses in a different order.
    if wanted and seen and None in wanted and None in seen:
        return _unknown(check, "both weight lists have missing IDs")
    for key, weights in left.items():
        used = right.get(key, [])
        if key in incomplete or len(weights) != len(used):
            incomplete.add(key)
            continue
        for a, b in zip(sorted(weights), sorted(used), strict=True):
            if not _close(a, b, atol, rtol):
                return Finding("FAIL", check, _where(key), a, b, "different weight for this action")
    if incomplete or left.keys() != right.keys() or None in (wanted or ()) or None in (seen or ()):
        return _unknown(check, "cannot pair every weight by action ID")
    return Finding("PASS", check, reason="weights match for each action")


def _denominator(a: Any, b: Any, atol: float, rtol: float) -> Finding:
    a, b = _plain(a), _plain(b)
    check = "denominator"
    if _cell_problem(a, False)[0] or a <= 0 or b is None:
        return _unknown(check, "need a positive expected divisor and the actual divisor")
    status, reason = _cell_problem(b, False)
    if status:
        return Finding(status, check, reason=f"actual divisor {reason}")
    if b <= 0 or not _close(a, b, atol, rtol):
        return Finding("FAIL", check, expected=a, observed=b, reason="check the reduction divisor")
    return Finding("PASS", check, reason="reduction divisor matches")


def check_loss(
    name: str,
    *,
    expected_ids: Any,
    consumed_ids: Any = None,
    expected_weights: Any = None,
    consumed_weights: Any = None,
    expected_denominator: Any = None,
    denominator: Any = None,
    atol: float = 0.0,
    rtol: float = 0.0,
) -> Result:
    """Compare the multiset of expected action IDs with actual uses by one named loss.

    Repeat an expected ID once per intended use. Exclude any burn-in or inactive agents
    according to this loss's contract. Pass flat IDs captured after selection, not the
    candidate rows at the function entrance. Order does not affect this check.

    Optional flat weight arrays follow their respective ID lists. Each action's repeated
    weights are paired in sorted order. Supply a positive expected denominator and the
    divisor actually used for a separate reduction check. Neither is inferred. Numbers
    must agree exactly by default. Explicit tolerances follow math.isclose.
    """
    wanted, seen = _ids(expected_ids), _ids(consumed_ids)
    findings = []
    if not isinstance(name, str) or not name.strip():
        findings.append(_unknown("loss", "name the loss being checked"))
    elif wanted is None or seen is None:
        findings.append(_unknown("loss", "need expected IDs and IDs actually consumed by the loss"))
    elif not wanted and not seen:
        findings.append(_unknown("loss", "no uses to check"))
    else:
        target, actual = Counter(wanted), Counter(seen)
        if None in target or None in actual:
            findings.append(_unknown("loss", "missing or invalid action IDs"))
            if len(wanted) != len(seen):
                findings.append(Finding("FAIL", "loss", "total uses", len(wanted), len(seen)))
        for key in target | actual:
            if key is None:
                continue
            # A missing label might account for a shortfall, never for too many uses.
            if target[key] > actual[key] + actual[None] or actual[key] > target[key] + target[None]:
                reason = "missing uses" if target[key] > actual[key] else "extra uses"
                findings.append(
                    Finding("FAIL", "loss", _where(key), target[key], actual[key], reason)
                )
        if not findings:
            findings.append(Finding("PASS", "loss", reason=f"{len(seen)} uses match"))
    invalid = any(_cell_problem(x, False)[0] or x < 0 for x in (atol, rtol))
    reason = "atol and rtol must be finite and nonnegative"
    if expected_weights is not None or consumed_weights is not None:
        findings.append(
            _unknown("loss_weights", reason)
            if invalid
            else _weights(wanted, seen, expected_weights, consumed_weights, atol, rtol)
        )
    if expected_denominator is not None or denominator is not None:
        findings.append(
            _unknown("denominator", reason)
            if invalid
            else _denominator(expected_denominator, denominator, atol, rtol)
        )
    return Result(
        tuple(findings),
        f"{name} loss",
        "Only the supplied sample IDs, weights and reduction denominator are checked.",
        None if wanted is None else len(wanted),
        None if seen is None else len(seen),
    )
