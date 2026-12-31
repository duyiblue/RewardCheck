"""Check scalar n-step Bellman targets, independently of replay frame provenance."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

from ._arrays import _cell_problem, _finite, _plain, _shared
from .report import Finding, _CoverageReport
from .rollout import _TOLERANCE, _integer, _tolerance

_Values = tuple[float | None, ...]


@dataclass(frozen=True)
class Result(_CoverageReport):
    """Expected discounts, effective bootstrap coefficients and observed minus expected targets."""

    discounts: _Values = ()
    coefficients: _Values = ()
    deltas: _Values = ()
    probes: ClassVar[dict[str, str]] = {
        "discount": "Record gamma raised to the actual window length before masking.",
        "bootstrap_coefficient": "Compare the final multiplier with the raw termination rule.",
        "target": "Capture the active rewards, frozen next value and target at loss entry.",
    }


def _column(values: Any, n: int) -> list[Any]:
    # Preserve the alignment of other draws when just one reading is malformed.
    rows = _plain(values)
    if not isinstance(rows, (list, tuple)) or len(rows) != n:
        return [None] * n
    return [r[0] if isinstance(r, (list, tuple)) and len(r) == 1 else r for r in rows]


def _target(
    i: int,
    rewards: Any,
    size: int,
    rate: float | None,
    bootstrap: Any,
    coefficient: float | None,
    issues: list[Finding],
) -> float | None:
    pos = f"draw={i}"
    row = rewards if isinstance(rewards, (list, tuple)) else [rewards]
    active = row[:size]
    before = len(issues)
    for j, reward in enumerate(active):
        status, why = _cell_problem(reward, False)
        if status:
            issues.append(Finding(status, "target", f"{pos} offset={j}", reason=f"reward {why}"))
    value = bootstrap if coefficient else 0.0
    status, why = _cell_problem(value, False)
    if status:
        issues.append(Finding(status, "target", pos, reason=f"bootstrap {why}"))
    if coefficient is None or rate is None:
        issues.append(Finding("UNKNOWN", "target", pos, reason="need gamma, length and mask"))
        return None
    if len(row) < size:
        issues.append(Finding("UNKNOWN", "target", pos, reason="incomplete reward window"))
    if len(issues) != before:
        return None
    try:
        terms = [rate**j * reward for j, reward in enumerate(active)]
        return math.fsum([*terms, coefficient * value])
    except OverflowError:
        issues.append(Finding("UNKNOWN", "target", pos, reason="target outside numeric range"))
        return None


def check_arrays(
    *,
    rewards: Any,
    lengths: Any,
    bootstrap: Any,
    allowed: Any,
    gamma: float,
    targets: Any,
    discounts: Any = None,
    coefficients: Any = None,
    atol: float = 1e-5,
    rtol: float = 0.0,
) -> Result:
    """Check one scalar target per draw, using only the first lengths[i] rewards.

    Pass [draw, step] rows (ragged or right padded) or flat one-step rewards.
    Other columns are [draw] or [draw, 1]. Supply optional measured discounts
    before masking and coefficients after masking for independent comparisons.
    """
    sizes, rate = _plain(lengths), _plain(gamma)
    n = len(sizes) if isinstance(sizes, (list, tuple)) else 0
    limits = _tolerance(atol, rtol)
    requested = {"target": targets}
    if discounts is not None:
        requested["discount"] = discounts
    if coefficients is not None:
        requested["bootstrap_coefficient"] = coefficients
    boundary = "scalar Bellman targets"
    rate = float(rate) if not _cell_problem(rate, False)[0] and 0 <= rate <= 1 else None
    if not n:
        reason = "need nonempty lengths"
        return Result(tuple(Finding("UNKNOWN", k, reason=reason) for k in requested), boundary)
    rows = _plain(rewards)
    if not isinstance(rows, (list, tuple)) or len(rows) != n:
        rows = [None] * n
    sizes = _column(sizes, n)
    values, flags = _column(bootstrap, n), _column(allowed, n)
    observed = {k: _column(v, n) for k, v in requested.items()}
    issues = []
    for name, column in requested.items():
        if _shared((rewards, lengths, bootstrap, allowed), column):
            issues.append(Finding("UNKNOWN", name, reason="inputs and readings share storage"))
    expected_discounts: list[float | None] = []
    expected_coefficients: list[float | None] = []
    deltas: list[float | None] = []

    def compare(name: str, i: int, expected: float | None) -> float | None:
        pos = f"draw={i}"
        actual = observed[name][i]
        status, why = _cell_problem(actual, False)
        if status:
            issues.append(Finding(status, name, pos, reason=f"observed {name} {why}"))
        elif limits is None:
            issues.append(Finding("UNKNOWN", name, pos, reason=_TOLERANCE))
        elif expected is None:
            if name != "target":
                issues.append(Finding("UNKNOWN", name, pos, reason="need gamma and valid inputs"))
        else:
            if not math.isclose(actual, expected, abs_tol=limits[0], rel_tol=limits[1]):
                issues.append(Finding("FAIL", name, pos, expected, actual))
            return float(actual) - expected
        return None

    for i, size in enumerate(sizes):
        size = size if _integer(size) and _finite(size) and size > 0 else 0
        discount = rate**size if rate is not None and size else None
        valid = not _cell_problem(flags[i], True)[0]
        coefficient = discount * flags[i] if discount is not None and valid else None
        expected_discounts.append(discount)
        expected_coefficients.append(coefficient)
        if discounts is not None:
            compare("discount", i, discount)
        if coefficients is not None:
            compare("bootstrap_coefficient", i, coefficient)
        target = _target(i, rows[i], size, rate, values[i], coefficient, issues)
        deltas.append(compare("target", i, target))
    for name in requested:
        if not any(f.check == name for f in issues):
            issues.append(Finding("PASS", name, reason=f"{n} draws match"))
    return Result(
        tuple(issues),
        boundary,
        "Checks scalar composition only. Verify replay frames and the value estimator separately.",
        tuple(expected_discounts),
        tuple(expected_coefficients),
        tuple(deltas),
    )
