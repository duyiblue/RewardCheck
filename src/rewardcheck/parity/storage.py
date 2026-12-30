"""A case on disk: a manifest with the scores and a side file that spells the text."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any

from .._arrays import _is_num, _plain
from ..report import Finding
from .capture import Evidence, Row, Trace, _row, _trace, _unknown, job_differs, place
from .correction import fits, in_order
from .triage import OTHER

FORMAT = "rewardcheck.parity/1"
LATER = ("prefill", "prefill_again", "actor_again")  # scores of the same tokens, measured later
COLUMNS = ("rollout", "actor", "processed")  # the scores themselves
PER_TOKEN = ("corrected_mask", "weights", "advantages")  # what the loss read, next to the scores
# What a shared copy may say about the run. Options stay behind, they can hold keys and paths.
PUBLIC = (
    "framework", "framework_commit", "engine", "engine_commit", "device", "precision", "parallel",
    "moe", "dense_layers", "weight_receipt", "split", "baseline",
)  # fmt: skip


def _number(x: float, sampled: Any = True) -> float | str:
    x = x if sampled or x < 1 else math.nan  # some trainers fill the padding with a token ID
    return x if math.isfinite(x) else str(x)  # JSON has no NaN


def _parsed(x: Any) -> Any:
    return float(x) if isinstance(x, str) else x


def _flat(node: Any, name: str = "") -> list[str]:
    """A nested config as Hydra overrides, one for every value."""
    if not isinstance(node, Mapping):
        return [f"{name[1:]}={node}"]
    return [option for key in node for option in _flat(node[key], f"{name}.{key}")]


def save(
    trace: Trace,
    directory: str | Path,
    *,
    per_token: Mapping[str, Any] | None = None,
    **context: Any,
) -> Path:
    """Write manifest.json, which holds the scores, and tokens.json, which spells the text.

    Samples are renamed to s0, s1 and so on, tokens.json keeps the IDs they had. context is
    stored as given, plain JSON about the run: the fields of PUBLIC, options, a list with every
    option the run was started with or its whole config as nested mappings, and job_options, the
    same for the job this run speaks for where the two differ. per_token holds any of PER_TOKEN,
    one number per response token in the order of the case or by sample ID. Both files are for
    you alone, see share.
    """
    root = Path(directory)
    for name in ("options", "job_options"):
        if isinstance(context.get(name), Mapping):
            context[name] = _flat(context[name])
    manifest = _manifest(trace, {**trace.context, **context}, per_token or {})
    root.mkdir(parents=True, exist_ok=True)
    local = [{"key": r.key, "context": r.context, "tokens": r.tokens} for r in trace.rows]
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, allow_nan=False) + "\n", encoding="utf-8")
    (root / "tokens.json").write_text(json.dumps(local) + "\n", encoding="utf-8")
    return path


def _manifest(
    trace: Trace, context: Mapping[str, Any], per_token: Mapping[str, Any]
) -> dict[str, Any]:
    """The scores of a case under anonymous sample names, and what is known about the run."""
    columns = dict[str, list[list[Any]]]()
    keys, sizes = [row.key for row in trace.rows], [len(row.mask) for row in trace.rows]
    for name, value in per_token.items():
        columns[name] = _plain(in_order(value, keys))
        if name not in PER_TOKEN or not fits(columns[name], sizes):
            raise ValueError(f"{name}: per_token takes {', '.join(PER_TOKEN)}, one per token")
    samples = [
        {
            "key": f"s{i}",
            "prefix": row.prefix,
            "prompt": row.prompt,
            "bucket": row.bucket,
            "mask": [int(m) for m in row.mask],
            "rollout": [*map(_number, row.rollout, row.mask)],
            "actor": [*map(_number, row.actor, row.mask)],
            **({"processed": [*map(_number, row.processed, row.mask)]} if row.processed else {}),
            **({"token_groups": row.token_groups} if row.token_groups is not None else {}),
            **{n: [_number(x) if _is_num(x) else None for x in v[i]] for n, v in columns.items()},
        }
        for i, row in enumerate(trace.rows)
    ]
    names = {place(row.key): f"sample=s{i}" for i, row in enumerate(trace.rows)}
    problems = []
    for finding in trace.problems:
        # Sample names may contain whitespace, newlines and strings resembling coordinates.
        position = finding.position
        if position and position not in names:
            head, _, tail = position.rpartition(" ")
            where = names.get(head, "sample=?")
            position = (
                f"{where} {tail}"
                if re.fullmatch(r"(prompt|response)_token=[0-9]+", tail)
                else where
            )
        else:
            position = names.get(position, "")
        problems.append(asdict(replace(finding, position=position)))
    return {
        "format": FORMAT,
        "origin": trace.origin,
        "evidence": asdict(trace.evidence),
        "context": dict(context),
        "problems": problems,
        "samples": samples,
    }


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _trace_id(case: Trace) -> str:
    # Saving renames the samples. Compare the normalized manifest and the token sequences.
    return _digest([_manifest(case, case.context, {}), [(r.context, r.tokens) for r in case.rows]])


def _measurements(case: Trace, later: Mapping[str, Any]) -> tuple[str, str]:
    """Normalize repeat samples by row number so save's anonymous IDs remain comparable."""
    index = {row.key: i for i, row in enumerate(case.rows)}
    repeats = {
        name: sorted(
            [
                (index.get(str(k), -1), "" if str(k) in index else str(k), _plain(v))
                for k, v in values.items()
            ],
            key=lambda item: item[:2],
        )
        for name, values in later.items()
        if values is not None
    }
    return _trace_id(case), _digest(repeats)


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
        scores: dict[str, Any] = {}
        for name in ("rollout", "actor"):
            if name not in sample or not isinstance(sample[name], list):
                raise ValueError(f"sample {i} needs a list of {name} scores")
            scores[name] = [_parsed(x) for x in sample[name]]
        if "processed" in sample:
            values = sample["processed"]
            try:
                scores["processed"] = (
                    [_parsed(x) for x in values] if isinstance(values, list) else None
                )
            except ValueError:
                scores["processed"] = None  # invalid optional data still leaves A and C usable
        row, found = _row(
            str(sample["key"]), scores, sample["mask"], text["tokens"], text["context"],
            sample["prompt"], sample["bucket"],
        )  # fmt: skip
        problems += found
        groups = sample.get("token_groups")
        if groups is not None:
            if (
                not isinstance(groups, list)
                or len(groups) != len(sample["mask"])
                or any(type(x) is not int or not 0 <= x < len(data["samples"]) for x in groups)
            ):
                raise ValueError(f"sample {i} has invalid anonymous token groups")
            groups = tuple(groups)
        if row:
            rows.append(replace(row, prefix=sample["prefix"], token_groups=groups))
    if len({row.key for row in rows}) != len(rows):
        problems.append(_unknown("sample IDs repeat, use one per response"))
    # Where the prompts are at hand their names follow from them, not from the file.
    trace = _trace(rows, Evidence(**data["evidence"]), problems, str(data["origin"]))
    return replace(trace, context=data["context"])


def _without_ids(name: str, row: Row, listed: Any) -> list[Any]:
    """Scores of one response measured later. Whether their token IDs fit is all that is kept."""
    if name == "actor_again":
        return [x if _is_num(x) else None for x in listed]
    if row.tokens is None or not all(isinstance(x, list) and len(x) == 2 for x in listed):
        raise ValueError(f"{name}.json: {place(row.key)} cannot be compared with the case")
    known = zip(listed, row.tokens, row.mask, strict=False)  # may have another length
    same = [own == token or not kept for (_, own), token, kept in known]
    same += [False] * (len(listed) - len(same))
    scored = zip(listed, same, strict=True)
    return [(x if _is_num(x) else None, None if own else OTHER) for (x, _), own in scored]


def share(run: str | Path, directory: str | Path) -> Path:
    """Copy a saved case for others to read: scores, positions, anonymous IDs and evidence.

    The copy holds no token ID, so it does not spell the text. Of the context it keeps PUBLIC and
    how many options differ from those of the job. Scores measured later come along. The token
    IDs of a prefill are compared here, nobody can do that with the copy, so None stands for the
    token that was sampled and OTHER for any other.
    """
    source, root = Path(run), Path(directory)
    case, samples = load(source), read_manifest(source)["samples"]
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"{root.name} is not empty, so it may hold token IDs already")
    prompts, buckets = dict[str, str](), dict[str, str]()
    # Swap detection skips equal tokens. Assign anonymous labels independently at each
    # offset so equal tokens at different offsets cannot be linked through a vocabulary.
    groups: dict[int, dict[int, int]] = {}

    def anonymous(row: Row) -> tuple[int, ...] | None:
        values = row.tokens if row.tokens is not None else row.token_groups
        if values is None:
            return None
        labels = []
        for t, token in enumerate(values):
            column = groups.setdefault(t, {})
            labels.append(column.setdefault(token, len(column)))
        return tuple(labels)

    rows = tuple(
        replace(
            row,
            token_groups=anonymous(row),
            prefix=row.prefix and prompts.setdefault(row.prefix, f"p{len(prompts)}"),
            bucket=row.bucket and buckets.setdefault(row.bucket, f"b{len(buckets)}"),
        )
        for row in case.rows
    )
    context = {name: value for name, value in case.context.items() if name in PUBLIC}
    recorded = case.context.get("job_differs")
    differs = recorded if type(recorded) is int and recorded > 0 else len(job_differs(case))
    if differs:
        context["job_differs"] = differs
    held = {str(sample["key"]): sample for sample in samples}
    extra = {
        name: [[_parsed(x) for x in held[row.key].get(name) or ()] for row in rows]
        for name in PER_TOKEN
        if any(name in sample for sample in samples)
    }
    # Problem text can contain arbitrary IDs (including older, partially redacted positions).
    safe = tuple(
        Finding(
            f.status if f.status in ("UNKNOWN", "FAIL", "ERROR") else "UNKNOWN",
            "parity_sampling" if f.check == "parity_sampling" else "parity_input",
            f.position,
            reason="see the private capture",
        )
        for f in case.problems
    )
    files = {"manifest": _manifest(replace(case, rows=rows, problems=safe), context, extra)}
    columns = [own[side] for own in files["manifest"]["samples"] for side in COLUMNS if side in own]
    at = {row.key: i for i, row in enumerate(rows)}
    for name, given in rescored(source if source.is_dir() else source.parent).items():
        files[name] = {}
        for key, listed in given.items():
            if key not in at or not isinstance(listed, list) or not listed:
                raise ValueError(f"{name}.json: {place(key)} cannot be compared with the case")
            own = files[name][f"s{at[key]}"] = _without_ids(name, rows[at[key]], listed)
            columns.append([x[0] if isinstance(x, tuple) else x for x in own])
    if any(_is_num(x) and x > 0 and float(x).is_integer() for own in columns for x in own):
        raise ValueError("a score is a whole number above 0, which may be a token ID")
    root.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (root / f"{name}.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
    return root / "manifest.json"


def rescored(directory: str | Path) -> dict[str, Any]:
    """Scores measured afterwards and stored next to a case, by the names check takes them."""
    files = {name: Path(directory) / f"{name}.json" for name in LATER}
    result = {
        name: json.loads(file.read_text(encoding="utf-8"))
        for name, file in files.items()
        if file.exists()
    }
    for name, values in result.items():
        if not isinstance(values, dict):
            raise TypeError(f"{name}.json must list repeat measurements by sample")
    return result
