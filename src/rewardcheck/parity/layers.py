"""Read the tensor comparison SGLang's comparator wrote for one response."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..report import Finding, Report

ROUTER = re.compile("router|topk_ids|gate")
EXPERTS = re.compile("topk_ids|topk_indices")


def _place(record: Mapping[str, Any]) -> tuple[int | None, int | None]:
    """Layer and dump index, which are only written in the names of the dumped files."""
    sides = record.get("raw_bundle_info") or {"x": record.get("available_bundle_info")}
    files = [f.get("filename") or "" for side in sides.values() if side for f in side["files"]]

    def read(key: str) -> set[int]:
        return {int(x) for file in files for x in re.findall(rf"(?:^|_){key}=(\d+)", file)}

    layers = read("layer_id")
    return layers.pop() if len(layers) == 1 else None, min(read("dump_index"), default=None)


def _passed(record: Mapping[str, Any]) -> bool:
    """The comparator prints a verdict but leaves it out of the JSON, so derive it again."""
    if record.get("errors") or not all(c["passed"] for c in record.get("replicated_checks", ())):
        return False
    if record["type"] == "comparison_tensor":
        return bool(record.get("diff") and record["diff"]["passed"])
    return record["type"] == "comparison_non_tensor" and bool(record["values_equal"])


def _size(record: Mapping[str, Any]) -> str:
    if record.get("shape_mismatch"):
        return ", the shapes differ"
    diff = record.get("diff") or {}
    if "max_abs_diff" not in diff:
        return ""
    size = diff["max_abs_diff"]  # JSON has no NaN or infinity, the comparator writes null
    return ", max |difference| " + ("not finite" if size is None else f"{size:.3g}")


def read_layers(
    report: str | Path | Iterable[Mapping[str, Any]],
    *,
    names: str | Iterable[str] = (),
    layers: Iterable[int] = (),
) -> Report:
    """Name the earliest compared tensor that differs, and what was never compared.

    report is the JSON-lines file of sglang.srt.debug_utils.comparator. names and layers are the
    tensors that were meant to be dumped on both sides, every name on every layer. The comparator
    only walks the target's tensors, so one that is missing there leaves no trace otherwise. With
    only one of the two given, the other is what the report holds.
    """
    findings: list[Finding] = []
    from_file = isinstance(report, (str, Path))
    if isinstance(report, (str, Path)):
        lines = Path(report).read_text(encoding="utf-8").splitlines()
        report = [json.loads(line) for line in lines if line.strip()]
    records = list(report)
    compared = [r for r in records if str(r.get("type", "")).startswith("comparison_")]
    totals = [r.get("total") for r in records if r.get("type") == "summary"]
    if totals != [len(compared)] and (totals or from_file):
        reason = f"{len(compared)} comparisons, but the closing summary is missing or counts others"
        findings.append(Finding("UNKNOWN", "layer_report", reason=reason))
    seen: set[tuple[str, int | None]] = set()
    differing, flipped = [], []
    count, depth, last = 0, -1, 0
    for record in compared:
        name, (layer, index) = str(record["name"]), _place(record)
        where = name if layer is None else f"layer={layer} {name}"
        if index is not None:  # it starts over with the tensors of the next rank
            depth, last = -1 if index < last else depth, index
        depth = depth if layer is None else layer
        if record["type"] in ("comparison_skip", "comparison_error"):
            reason = str(record.get("reason") or record.get("exception_type"))
        elif 0 in (record.get("unified_shape") or ()):
            reason = "the tensors are empty"
        else:
            count += 1
            spot = (depth, layer is None, count)  # what has no layer follows the one before it
            seen.add((name, layer))
            if EXPERTS.search(name) and (record.get("diff") or {}).get("max_abs_diff"):
                flipped.append((spot, where))
            if not _passed(record):
                differing.append((spot, where, record))
            continue
        findings.append(Finding("UNKNOWN", "layer_skipped", where, reason=reason))
    wanted = {names} if isinstance(names, str) and names else set(names)
    depths: set[int | None] = set(layers)
    if wanted or depths:
        wanted = wanted or {name for name, layer in seen if layer is not None}
        depths = depths or {layer for _, layer in seen if layer is not None} or {None}
    missing = {(name, layer) for name in wanted for layer in depths} - seen
    for name, layer in sorted(missing, key=lambda pair: (pair[1] or 0, pair[0])):
        where = name if layer is None else f"layer={layer} {name}"
        reason = "expected on both sides and never compared"
        findings.append(Finding("UNKNOWN", "layer_missing", where, reason=reason))
    note = ""
    if differing:
        differing.sort(key=lambda entry: entry[0])
        _, where, record = differing[0]
        reason = f"earliest of {len(differing)} differing tensors among {count} compared"
        findings.insert(0, Finding("FAIL", "layer_first", where, reason=reason + _size(record)))
        note = "the error may start earlier, between compared tensors, and need not grow with depth"
        routed = [there for _, there, other in differing if ROUTER.search(str(other["name"]))]
        if routed and not ROUTER.search(str(record["name"])):
            note += f". It is there before the experts differ at {routed[0]}, so routing can "
            note += "amplify it but is not where it starts"
    elif not count:
        findings.append(Finding("UNKNOWN", "layer_first", reason="no tensor was compared"))
    elif not findings:
        findings.append(Finding("PASS", "layer_first", reason=f"{count} tensors agree"))
    if flipped:  # a small relative error between expert 3 and expert 4 means nothing
        choice = f"some positions use other experts from {min(flipped)[1]} on, the comparator "
        choice += "reads expert IDs as numbers and can pass that"
        note = f"{note}. {choice[0].upper()}{choice[1:]}" if note else choice
    return Report(tuple(findings), "tensors of one response, engine vs trainer", note)
