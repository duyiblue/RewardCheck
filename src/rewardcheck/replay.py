"""Compare sampled replay windows with independent transitions recorded before auto-reset."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar

from ._arrays import _cell_problem, _plain
from .report import Finding, _CoverageReport
from .rollout import _ID, _ids, _integer, _where, check_loss, check_observations

_WINDOW_CHECKS = ("continuity", "boundary", "successor")


@dataclass(frozen=True)
class Event:
    """One collection-side transition and its next frame, before any reset."""

    id: _ID
    env: int
    episode: int
    step: int
    terminated: bool
    truncated: bool
    successor: Any = None


@dataclass(frozen=True)
class Draw:
    """Action IDs in the order used for a single return, and the sampled next frame."""

    ids: Any
    successor: Any = None


@dataclass(frozen=True)
class Result(_CoverageReport):
    counts: tuple[tuple[_ID, int], ...] = ()
    probes: ClassVar[dict[str, str]] = {
        "continuity": "Trace action IDs through the replay gather and final reward mask.",
        "boundary": "Check worker, environment, episode and raw ending flags before reset.",
        "successor": "Copy the final frame before reset and the sampled bootstrap input separately.",
        "counts": "Compare the sampler's planned starts with the batch after selection.",
    }


def _frame(frame: Any) -> Any:
    return {k: [v] for k, v in frame.items()} if isinstance(frame, Mapping) else [frame]


def _position(i: int, j: int, key: _ID | None) -> str:
    return f"draw={i} offset={j}" + (f" {_where(key)}" if key is not None else "")


def check_windows(
    events: Iterable[Event] | None,
    draws: Iterable[Draw] | None,
    *,
    n_steps: int,
    expected_starts: Any = None,
) -> Result:
    """Check actual windows up to n_steps, ending early only at termination or truncation.

    Give each transition a stable rollout ID. Draws may be reordered or repeated.
    Supply expected_starts to also compare per-ID multiplicities with a sampling plan.
    """
    findings: list[Finding] = []
    index: dict[_ID, Event | None] = {}
    for source in () if events is None else events:
        ids = _ids([source.id]) if isinstance(source, Event) else None
        if not ids or (key := ids[0]) is None:
            findings.append(Finding("UNKNOWN", "continuity", reason="invalid collection ID"))
            continue
        index[key] = None if key in index else source

    starts: list[_ID | None] = []
    horizon = _plain(n_steps)
    if not _integer(horizon) or horizon <= 0:
        for check in ("continuity", "boundary"):
            findings.append(Finding("UNKNOWN", check, reason="need positive integer n_steps"))
        horizon = None

    for i, draw in enumerate(() if draws is None else draws):
        keys = _ids(draw.ids) if isinstance(draw, Draw) else None
        starts.append(keys[0] if keys else None)
        if not keys:
            for check in _WINDOW_CHECKS:
                findings.append(Finding("UNKNOWN", check, f"draw={i}", reason="need sampled IDs"))
            continue
        origin: dict[str, int] = {}
        composite = any(isinstance(k, tuple) for k in keys)
        for j, key in enumerate(keys):
            pos = _position(i, j, key)
            event = index.get(key) if key is not None else None
            last = j == len(keys) - 1
            if horizon and j == horizon:
                findings.append(Finding("FAIL", "continuity", pos, horizon, len(keys), "too long"))
            # Check each coordinate independently, even when only the ID is available.
            worker = key[0] if isinstance(key, tuple) else None
            for k, field in enumerate(("worker", "env", "episode", "step")):
                if field == "worker" and not composite:
                    continue
                check = "continuity" if field == "step" else "boundary"
                value = _plain(worker if field == "worker" else getattr(event, field, None))
                valid = _integer(value)
                if not valid and event is not None:
                    findings.append(Finding("UNKNOWN", check, pos, reason=f"need integer {field}"))
                if isinstance(key, tuple):
                    if valid and key[k] != value:
                        findings.append(Finding("FAIL", check, pos, key[k], value, f"ID {field}"))
                    value = key[k]
                elif not valid:
                    continue
                offset = j if field == "step" else 0
                expected = origin.setdefault(field, value - offset) + offset
                if value != expected:
                    findings.append(
                        Finding("FAIL", check, pos, expected, value, f"changed {field}")
                    )
            if event is None:
                for check in _WINDOW_CHECKS if last else _WINDOW_CHECKS[:2]:
                    findings.append(Finding("UNKNOWN", check, pos, reason="need a unique event"))
                continue
            flags = _plain((event.terminated, event.truncated))
            known = [flag for flag in flags if not _cell_problem(flag, True)[0]]
            if len(known) < 2:
                findings.append(Finding("UNKNOWN", "boundary", pos, reason="need raw ending flags"))
            if any(known) and not last:
                reason = f"continued past episode end at offset={j}"
                next_pos = _position(i, j + 1, keys[j + 1])
                findings.append(Finding("FAIL", "boundary", next_pos, reason=reason))
            elif len(known) == 2 and not any(known) and last and horizon and len(keys) < horizon:
                findings.append(Finding("FAIL", "boundary", pos, horizon, len(keys), "ended early"))
            if last and (event.successor is None or draw.successor is None):
                reason = "need both the collection frame and the sampled successor"
                findings.append(Finding("UNKNOWN", "successor", pos, reason=reason))
            elif last:
                frame = event.successor
                if frame is draw.successor and isinstance(frame, MutableMapping):
                    reason = "the captures share a mutable frame mapping"
                    findings.append(Finding("UNKNOWN", "successor", pos, reason=reason))
                result = check_observations(
                    _frame(frame), _frame(draw.successor), actor_ids=[0], stored_ids=[0]
                )
                for f in result.findings:
                    if f.status != "PASS":
                        detail = f.position.removeprefix("id=0")
                        findings.append(replace(f, check="successor", position=pos + detail))

    if expected_starts is not None:
        plan = check_loss(
            "sample starts",
            expected_ids=expected_starts,
            consumed_ids=None if draws is None else starts,
        )
        findings.extend(replace(f, check="counts") for f in plan.findings)
    for name in _WINDOW_CHECKS:
        if not any(f.check == name for f in findings):
            findings.append(
                Finding("PASS" if starts else "UNKNOWN", name, reason=f"{len(starts)} draws")
            )
    counts = Counter(k for k in starts if k is not None)
    return Result(
        tuple(findings),
        "sampled replay windows",
        "Equal frames cannot prove their origin.",
        tuple(counts.items()),
    )
