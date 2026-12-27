"""A case on disk: a manifest that can be shared and a side file that spells the text."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

from ..report import Finding
from .capture import Evidence, Trace, _row, _unknown, place

FORMAT = "rewardcheck.parity/1"
LATER = ("prefill", "prefill_again", "actor_again")  # scores of the same tokens, measured later


def _number(x: float) -> float | str:
    return x if math.isfinite(x) else str(x)  # JSON has no NaN


def save(trace: Trace, directory: str | Path, **context: Any) -> Path:
    """Write manifest.json, which is safe to share, and tokens.json, which spells the text.

    Samples are renamed to s0, s1 and so on, tokens.json keeps the IDs they had. context is
    stored as given, plain JSON about the run: framework, commits, devices, parallel layout and
    options, a list with every option the run was started with.
    """
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    samples = [
        {
            "key": f"s{i}",
            "prefix": row.prefix,
            "prompt": row.prompt,
            "bucket": row.bucket,
            "mask": [int(m) for m in row.mask],
            "rollout": [_number(x) for x in row.rollout],
            "actor": [_number(x) for x in row.actor],
        }
        for i, row in enumerate(trace.rows)
    ]
    names = {place(row.key): f"sample=s{i}" for i, row in enumerate(trace.rows)}
    problems = []
    for finding in trace.problems:  # positions name samples too
        head, _, tail = finding.position.partition(" ")
        head = names.get(head, "sample=?" if head else "")
        problems.append(asdict(replace(finding, position=f"{head} {tail}".strip())))
    manifest = {
        "format": FORMAT,
        "origin": trace.origin,
        "evidence": asdict(trace.evidence),
        "context": {**trace.context, **context},
        "problems": problems,
        "samples": samples,
    }
    local = [{"key": r.key, "context": r.context, "tokens": r.tokens} for r in trace.rows]
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, allow_nan=False) + "\n", encoding="utf-8")
    (root / "tokens.json").write_text(json.dumps(local) + "\n", encoding="utf-8")
    return path


def read_manifest(path: str | Path) -> dict[str, Any]:
    file = Path(path)
    file = file / "manifest.json" if file.is_dir() else file
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{file.name} is not a {FORMAT} manifest")
    return data


def load(path: str | Path) -> Trace:
    """Read a case written by save. Token IDs come back only where tokens.json is present."""
    file = Path(path)
    data = read_manifest(file)
    if unknown := set(data["evidence"]) - {field.name for field in fields(Evidence)}:
        raise ValueError(f"unknown evidence: {', '.join(sorted(unknown))}")
    side = (file if file.is_dir() else file.parent) / "tokens.json"
    local = json.loads(side.read_text(encoding="utf-8")) if side.exists() else None
    if local is not None and len(local) != len(data["samples"]):
        raise ValueError("tokens.json does not belong to this manifest")
    rows, problems = [], [Finding(**finding) for finding in data["problems"]]
    for i, sample in enumerate(data["samples"]):
        text = local[i] if local else {"context": None, "tokens": None}
        scores = {name: [float(x) for x in sample[name]] for name in ("rollout", "actor")}
        row, found = _row(
            str(sample["key"]), scores, sample["mask"], text["tokens"], text["context"],
            sample["prompt"], sample["bucket"],
        )  # fmt: skip
        problems += found
        rows += [replace(row, prefix=sample["prefix"])] if row else []
    if len({row.key for row in rows}) != len(rows):
        problems.append(_unknown("sample IDs repeat, use one per response"))
    evidence = Evidence(**data["evidence"])
    return Trace(tuple(rows), evidence, tuple(problems), str(data["origin"]), data["context"])


def rescored(directory: str | Path) -> dict[str, Any]:
    """Scores measured afterwards and stored next to a case, by the names check takes them."""
    files = {name: Path(directory) / f"{name}.json" for name in LATER}
    return {
        name: json.loads(file.read_text(encoding="utf-8"))
        for name, file in files.items()
        if file.exists()
    }
