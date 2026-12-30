"""Effect of removing a reward contribution on the raw GAE of one fixed rollout."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from . import gae
from ._arrays import Grid, _grid, _logged, _plain
from .report import Finding, Report
from .terms import _Batch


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
    Check payment rules separately with terms.check_arrays. FP16 and BF16 rewards may
    have been rounded on export, so only gaps beyond rounding and GAE tolerance fail.
    The numerical threshold sums the term tolerance and GAE's float32 tolerance
    along the same discounted path as the term. A flip requires opposite signs
    with both magnitudes above that threshold.

    RMS values overlap and cannot be added as shares. This does not predict policy changes.
    """
    boundary = "additive reward removal, fixed rollout and critic"

    def unknown(reason: str) -> Result:
        return Result((Finding("UNKNOWN", "sensitivity", reason=reason),), boundary)

    # Freeze once. Each check can still prove a failure when the other lacks evidence.
    inputs = dict(
        layout, values=values, advantages=advantages, returns=returns,
        gamma=gamma, gae_lambda=gae_lambda, mask=mask,
    )  # fmt: skip
    why = ""
    data = {
        k: _logged(v) if k in ("advantages", "returns") else _plain(v) for k, v in inputs.items()
    }
    for name, original in inputs.items():
        if original is not None and data[name] is None:
            why = f"{name} was supplied but contains no data"
            data[name] = []  # a missing mask is not permission to include every step
    batch = _Batch(terms, data["mask"], time_major, precision, rewards)
    data["rewards"] = batch.actual
    if raw is not True:
        why = "removal requires raw advantages or returns"
    observed = gae._unknown(why) if why else gae.check_arrays(time_major=time_major, **data)
    parts = batch.check(
        complete=complete, expected_terms=expected_terms, additive=additive,
        resolution=resolution, source=data.get("source", "arrays"),
    )  # fmt: skip
    findings = observed.findings + parts.findings
    boundary += f", {observed.boundary}, {parts.boundary}"
    if not observed.ok or not parts.ok:
        return Result(findings, boundary, observed.note or parts.note)

    steps, envs = batch.steps, batch.envs
    grids: dict[str, Grid] = {}
    fields = ("rewards", "values", "advantages", "returns")
    for key in (*fields, "truncated", "episode_starts", "dones", "terminated"):
        if data.get(key) is not None:
            grid = _grid(data[key], steps, envs, time_major)
            if grid is None:
                return unknown(f"{key} does not match steps={steps} envs={envs}")
            grids[key] = grid
    reward, value = grids["rewards"], grids["values"]
    target = grids.get("returns") or grids["advantages"]
    cut = grids.get("truncated") or [[False] * envs] * steps
    if "episode_starts" in grids:
        ended = [*grids["episode_starts"][1:], [True] * envs]
    else:
        ended = grids.get("dones") or grids["terminated"]
    discount = data["gamma"] * data["gae_lambda"]
    metrics: dict[str, Effect] = {}
    for name, term in batch.parts.items():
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
