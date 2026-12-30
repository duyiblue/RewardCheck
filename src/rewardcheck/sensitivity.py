"""Effect of removing a reward contribution on the raw GAE of one fixed rollout."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from . import gae
from ._arrays import Grid, _coarse, _grid, _plain, _shared
from .report import Finding, Report
from .terms import check_arrays as check_terms


@dataclass(frozen=True)
class Effect:
    """Raw advantage minus the advantage without this term. Masked cells are None."""

    delta: tuple[tuple[float | None, ...], ...]  # always [t][env]
    rms: float
    resolved: int
    flips: int
    valid: int


@dataclass(frozen=True)
class Result(Report):
    metrics: Mapping[str, Effect] = field(default_factory=lambda: MappingProxyType({}))

    def __str__(self) -> str:
        lines = [super().__str__()]
        for name, m in self.metrics.items():
            line = f"  {name}  RMS ΔA {m.rms:.6g}  resolved {m.resolved}/{m.valid}  flips {m.flips}"
            lines.append(line)
        return "\n".join(lines)


def check_arrays(
    *,
    terms: Mapping[str, Any],
    rewards: Any,
    values: Any,
    gamma: Any,
    gae_lambda: Any,
    advantages: Any = None,
    returns: Any = None,
    mask: Any = None,
    time_major: bool = True,
    complete: bool = True,
    expected_terms: Collection[str] | None = None,
    precision: str = "float32",
    resolution: float = 1e-3,
    additive: bool = True,
    raw: bool = True,
    **layout: Any,
) -> Result:
    """Remove each additive term in turn, holding transitions, boundaries and critic fixed.

    Pass the same ending flags, bootstrap values and truncation rule as gae.check_arrays.
    Use raw advantages or unnormalized returns. Declare raw=False for normalized targets
    or additive=False for nonlinear aggregation, which need a replay of the actual transform.
    Complete, expected_terms, precision and resolution control term reconciliation only.
    Check payment rules separately with terms.check_arrays. The numerical threshold sums
    the term tolerance and GAE's float32 tolerance along the same discounted path as the
    term. A flip requires opposite signs with both magnitudes above that threshold.

    RMS values overlap and cannot be added as shares. This does not predict policy changes.
    """
    boundary = "additive reward removal, fixed rollout and critic"

    def unknown(reason: str) -> Result:
        return Result((Finding("UNKNOWN", "sensitivity", reason=reason),), boundary)

    if additive is not True or raw is not True:
        return unknown("removal requires additive rewards and raw advantages or returns")
    # Freeze the arrays once so that the two checks and the calculation see the same data.
    if not isinstance(terms, Mapping):
        return unknown("supply named reward contributions")
    if any(_shared(rewards, x) for x in terms.values()):
        return unknown("record total rewards independently of the contributions")
    measured = (("advantages", advantages), ("returns", returns), ("rewards", rewards))
    for name, x in (*measured, *terms.items()):
        if why := _coarse(name, x):
            return unknown(why)
    terms = {name: _plain(x) for name, x in terms.items()}
    inputs = dict(
        layout, rewards=rewards, values=values, advantages=advantages, returns=returns,
        gamma=gamma, gae_lambda=gae_lambda, mask=mask,
    )  # fmt: skip
    data = {k: _plain(v) for k, v in inputs.items()}
    for name, original in inputs.items():
        if original is not None and data[name] is None:
            return unknown(f"{name} was supplied but contains no data")
    observed = gae.check_arrays(time_major=time_major, **data)
    parts = check_terms(
        terms=terms, rewards=data["rewards"], mask=data["mask"], time_major=time_major,
        complete=complete, expected_terms=expected_terms, precision=precision,
        resolution=resolution, source=data.get("source", "arrays"),
    )  # fmt: skip
    findings = observed.findings + parts.findings
    boundary += f", {observed.boundary}, {parts.boundary}"
    if not observed.ok or not parts.ok:
        return Result(findings, boundary, observed.note or parts.note)

    steps, envs = len(parts.tolerance), len(parts.tolerance[0])

    def grid(x: Any) -> Grid:
        result = _grid(x, steps, envs, time_major)
        assert result is not None  # both checks established this layout
        return result

    reward, value = grid(data["rewards"]), grid(data["values"])
    target = grid(data["returns"] if returns is not None else data["advantages"])
    cut = grid(data["truncated"]) if data.get("truncated") is not None else [[False] * envs] * steps
    if data.get("episode_starts") is not None:
        ended = [*grid(data["episode_starts"])[1:], [True] * envs]
    else:
        ended = grid(data["dones"] if data.get("dones") is not None else data["terminated"])
    discount = data["gamma"] * data["gae_lambda"]
    metrics: dict[str, Effect] = {}
    for name, raw_term in terms.items():
        term = grid(raw_term)
        delta: list[list[float | None]] = [[None] * envs for _ in range(steps)]
        resolved = flips = 0
        for env in range(envs):
            following = change = threshold = 0.0
            for t in reversed(range(steps)):
                tol = parts.tolerance[t][env]
                if tol is None:
                    continue
                v = float(value[t][env])
                a = float(target[t][env]) - (v if returns is not None else 0.0)
                if cut[t][env] and data.get("truncation") == "zero":
                    # Removal cannot move this target. Its stored residual can still
                    # affect the preceding step, since GAE permits abs(A) <= ATOL here.
                    delta[t][env] = change = 0.0
                    following, threshold = a, gae.ATOL
                    continue
                carry = 0.0 if ended[t][env] or cut[t][env] else discount
                r, c = float(reward[t][env]), float(term[t][env])
                # The checked equation gives the discounted bootstrap including at timeouts.
                boot = a - r + v - carry * following
                spread = max(abs(carry * following), abs(carry * (following - change)))
                change = c + carry * change
                left = a - change
                scale = max(abs(a), abs(left), abs(v), abs(r), abs(r - c), abs(boot), spread)
                local = max(gae.ATOL, gae.ROUNDOFF * scale)
                threshold = local + tol + carry * threshold
                if not all(map(math.isfinite, (change, left, threshold))):
                    return unknown(f"removal of {name} exceeds numeric range at env={env} t={t}")
                delta[t][env], following = change, a
                resolved += abs(change) > threshold
                flips += min(a, left) < -threshold and max(a, left) > threshold
        changes = [abs(x) for row in delta for x in row if x is not None]
        peak = max(changes)
        squares = math.fsum((x / peak) ** 2 for x in changes) if peak else 0.0
        rms = peak * math.sqrt(squares / len(changes))
        metrics[name] = Effect(tuple(map(tuple, delta)), rms, resolved, flips, len(changes))
    return Result(findings, boundary, metrics=MappingProxyType(metrics))
