"""B: the engine scores a finished response again, in one prefill instead of token by token."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from typing import Any

from .capture import Trace, place

Prefill = dict[str, list[tuple[float | None, int]]]


def sglang_requests(trace: Trace, keys: Iterable[str] | None = None) -> dict[str, dict[str, Any]]:
    """One /generate payload per response that makes SGLang score it again in a single prefill."""
    payloads = {}
    for row in trace.rows if keys is None else filter(None, map(trace.row, keys)):
        if not row.tokens or not row.context:
            raise ValueError(f"{place(row.key)}: rescoring needs the prompt and response token IDs")
        payloads[row.key] = {
            "input_ids": [*row.context, *row.tokens],
            "sampling_params": {"max_new_tokens": 0, "temperature": 1.0},
            "return_logprob": True,
            "logprob_start_len": len(row.context) - 1,
        }
    return payloads


def read_sglang(trace: Trace, outputs: Mapping[str, Any]) -> Prefill:
    """B from SGLang's replies: the tail of input_token_logprobs, one pair per response token.

    Warns where a reply names no weights. B from other weights points at the wrong side.
    """
    scores: Prefill = {}
    silent = 0
    for key, reply in outputs.items():
        row, meta = trace.row(key), reply.get("meta_info") or {}
        listed = meta.get("input_token_logprobs")
        if row is None or not listed or len(listed) < len(row.mask):
            raise ValueError(f"{place(key)}: no input_token_logprobs for every response token")
        sampled, serving = trace.evidence.rollout_revision, meta.get("weight_version")
        if sampled is not None and serving not in (None, "default", sampled):
            raise ValueError(f"the engine now serves weights {serving}, not {sampled}")
        silent += serving in (None, "default")
        tail = listed[len(listed) - len(row.mask) :]
        scores[key] = [(None if x[0] is None else float(x[0]), int(x[1])) for x in tail]
    if silent:
        text = f"{silent} of the replies name no weight version, make sure the engine serves "
        warnings.warn(f"{text}{trace.evidence.rollout_revision or 'the old weights'}", stacklevel=2)
    return scores
