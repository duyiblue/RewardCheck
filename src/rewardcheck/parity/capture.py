"""Scores an engine and a trainer gave the same tokens, and where each score came from.

A is the log probability the engine recorded while sampling, C the trainer's for the same token
under the same frozen weights. The adapters pair the two and stop at the first input that
differs. Pure stdlib, tensors are read through tolist() and stay in the caller's process.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import takewhile
from numbers import Integral
from typing import Any

from .._arrays import _cells, _coarse, _finite, _is_num, _plain
from ..report import Finding

# Old-policy scores: a separate pass over frozen weights, or a training forward that ran before
# the first optimizer step. A later forward or a copy of A cannot stand in for them.
FROZEN = ("frozen_recompute", "pre_update_forward")
SOURCES = (*FROZEN, "live_forward", "bypass_copy", "unknown")
# What a job writes when it does not know, str(None) for one. SGLang calls all weights "default"
# until somebody numbers them.
BLANK = {"", "none", "null", "nan", "unknown", "default"}
FILLED = 16  # so many equal scores at one end of a response are a filler, not a measurement
YES = {"1": "true", "yes": "true", "on": "true"}
OPTION = re.compile(r"--?[A-Za-z]|\+*\w[\w./@-]*=")  # or it is a value of the flag before it
# What a run is called, what it records and how it is evaluated changes no score of a batch.
RECORDS = re.compile(
    r"--(dump-details|(load|save)-debug-\w+-data|debug-train-only|use-wandb|use-tensorboard)"
    r"|--(disable-)?(wandb|tb)-[\w-]+|--save(-interval|-hf)?|--(skip-)?eval-[\w-]+"
    r"|trainer\.(project_name|experiment_name|logger|(rollout|validation)_data_dir|save_freq)"
    r"|trainer\.(default_(local|hdfs)_dir|max_(actor|critic)_ckpt_to_keep|val_before_train)"
    r"|trainer\.(test_freq|log_val_generations)|actor_rollout_ref\.rollout\.trace\.\w+"
)
# Where a run starts from. To score a case again it has to load the weights the job had by then.
START = re.compile(r"trainer\.resume_(mode|from_path)|--(load|ckpt-step|start-rollout-id)")
# What is a run's own business besides: its prompts, its seeds and its length.
OWN = re.compile(
    r"data\.((train|val)_(files|max_samples)|seed|shuffle)|trainer\.total_(epochs|training_steps)"
    r"|(actor_rollout_ref\.actor|critic)\.optim\.total_training_steps"
    r"|actor_rollout_ref\.rollout\.seed"
    r"|--(prompt-data|(rollout-)?seed|rollout-shuffle|num-(rollout|epoch))|" + START.pattern
)


@dataclass(frozen=True)
class Evidence:
    """What the capture recorded about its scores. Leave out what it did not record."""

    rollout_revision: str | None = None  # weights the engine sampled with
    actor_revision: str | None = None  # weights the trainer scored with
    source: str = "unknown"  # where C came from, one of SOURCES
    inputs_matched: bool | None = None  # token IDs of both sides were compared, prompt included
    raw_t1_unfiltered: bool | None = None  # temperature 1, no top-p, top-k, penalty or dropout
    synchronous: bool | None = None  # the job promises equal revisions
    bitwise: bool | None = None  # the stack promises bit-identical scores
    updates: int | None = None  # optimizer steps before this capture
    environment: str | None = None  # device, precision, engine commits and parallel layout
    fixed_case: str | None = None  # everything an experiment holds constant
    recipe_id: str | None = None  # the complete effective configuration
    routes: str | None = None  # identity of the recorded expert choices, see route_id
    run_id: str | None = None  # one execution
    transform: str | None = None  # not raw, but both sides applied this, "temperature=0.8" say
    selected: bool | None = None  # retained by reward, rejection or another outcome filter

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {', '.join(SOURCES)}")
        for name in ("inputs_matched", "raw_t1_unfiltered", "synchronous", "bitwise", "selected"):
            if not isinstance(getattr(self, name), (bool, type(None))):
                raise TypeError(f"{name} must be True, False or None")
        if self.updates is not None:
            if isinstance(self.updates, bool) or not isinstance(self.updates, Integral):
                raise TypeError("updates must be a whole number or None")
            object.__setattr__(self, "updates", int(self.updates))
        for name in _NAMES.split():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (str, Integral, type(None))):
                raise TypeError(f"{name} must be a name, a whole number or None")
            object.__setattr__(self, name, _name(value))
        if self.raw_t1_unfiltered and self.transform:
            raise ValueError("raw scores have no transform, declare one or the other")


_NAMES = "rollout_revision actor_revision environment fixed_case recipe_id routes run_id transform"


def _name(value: Any) -> str | None:
    """The name somebody recorded, or None for a filler."""
    text = str(value).strip()
    return None if text.lower() in BLANK else text


@dataclass(frozen=True)
class Row:
    """One response. Scores and mask cover its tokens, observation tokens are masked out."""

    key: str
    mask: tuple[bool, ...]
    rollout: tuple[float, ...]
    actor: tuple[float, ...]
    tokens: tuple[int, ...] | None = None  # None once the case was shared without its text
    context: tuple[int, ...] | None = None  # the prompt, needed to replay the response
    prompt: int | None = None  # length of the prompt
    prefix: str = ""  # anonymous name of the prompt, shared by all turns that go on from it
    bucket: str = ""
    processed: tuple[float, ...] | None = None  # A after temperature and filters, as it was drawn
    token_groups: tuple[int, ...] | None = None  # same-position equality in shared cases only


@dataclass(frozen=True)
class Trace:
    rows: tuple[Row, ...]
    evidence: Evidence = Evidence()
    problems: tuple[Finding, ...] = ()  # found while pairing, before any score was compared
    origin: str = "arrays"
    context: Mapping[str, Any] = field(default_factory=dict)  # framework, options, devices

    def row(self, key: str) -> Row | None:
        return next((row for row in self.rows if row.key == key), None)

    @property
    def longest(self) -> int:
        """Tokens of the longest prompt with its response, without the padding behind it."""
        return max(((row.prompt or 0) + _end(row.mask) for row in self.rows), default=0)


def effective(listed: Any, without: re.Pattern[str] = RECORDS) -> tuple[str, ...]:
    """The options that can change a score, none when there is no list of them."""
    kept, dropping = list[str](), False
    for option in map(str, listed if isinstance(listed, (list, tuple)) else ()):
        name, value = setting(option)
        if without.fullmatch(name):
            dropping = not value  # its value is the next item then, as in sys.argv
        elif OPTION.match(option) or not dropping:
            kept, dropping = [*kept, option], False
    return tuple(kept)


def setting(option: str) -> tuple[str, str]:
    """Name and value of a Hydra override or a command line flag."""
    name, *value = re.split(r"\s*=\s*|\s+", option.strip(" \t\n\"'"), maxsplit=1)
    return name.lstrip("+"), "".join(value).strip("\"'")


def by_name(options: Iterable[str]) -> dict[str, str]:
    """Every option with its value, also where a flag and its values are items of their own."""
    found, flag = dict[str, str](), ""
    for option in options:
        if flag and not OPTION.match(option):
            found[flag] = f"{found[flag]} {option}".strip()
            continue
        name, value = setting(option)
        found[name], flag = value, name if name.startswith("-") and not value else ""
    return found


def alike(x: str | None, y: str | None) -> bool:
    """Whether two values of an option mean the same. None is an option that is not there."""
    x, y = (value and YES.get(value.lower(), value.lower()) for value in (x, y))
    return x == y


def job_differs(trace: Trace) -> tuple[str, ...]:
    """The options this run had where the job it stands for has others, the job's own first."""
    if isinstance(count := trace.context.get("job_differs"), int) and count > 0:
        return (f"{count} other option{'s' * (count > 1)}, which this shared copy does not name",)
    own, job = (
        by_name(effective(effective(trace.context.get(name)), START))
        for name in ("options", "job_options")
    )
    names = sorted(own | job, key=lambda name: (name not in job, name not in own, name))
    return tuple(
        f"{name}={own.get(name, 'unset') or 'set'} instead of {job.get(name, 'unset') or 'set'}"
        for name in names
        if job and not alike(own.get(name), job.get(name))
    )


def _end(mask: Sequence[Any]) -> int:
    """Where the last generated token ends. What follows is padding or an observation."""
    return max((t + 1 for t, kept in enumerate(mask) if kept), default=0)


def place(key: str, token: int | None = None) -> str:
    return f"sample={key}" + ("" if token is None else f" response_token={token}")


def _unknown(reason: str, position: str = "") -> Finding:
    return Finding("UNKNOWN", "parity_input", position, reason=reason)


def _fail(reason: str, position: str) -> Finding:
    return Finding("FAIL", "parity_input", position, reason=reason)


def _divergence(
    key: str, ours: Sequence[int], theirs: Sequence[int], start: int, sides: str
) -> Finding | None:
    """The first token two sequences disagree on. The response begins at start."""
    if list(ours) == list(theirs):
        return None
    pairs = enumerate(zip(ours, theirs, strict=False))
    cut = next((i for i, (x, y) in pairs if x != y), min(len(ours), len(theirs)))
    where = place(key, cut - start) if cut >= start else f"{place(key)} prompt_token={cut}"
    if cut < min(len(ours), len(theirs)):
        return _fail(f"{sides} hold different tokens from here on", where)
    return _fail(f"{sides} hold {len(ours)} and {len(theirs)} tokens", where)


def _split(rows: Any) -> Any:
    """One item per response, which a nested tensor only gives through unbind."""
    return list(rows.unbind()) if getattr(rows, "is_nested", False) else rows


def _same_run(pairs: Sequence[tuple[float, float]]) -> int:
    """How many tokens at either end hold one and the same pair of scores."""
    runs = []
    for side in (pairs, pairs[::-1]):
        same = (repr(pair) == repr(side[0]) for pair in side)  # NaN fills are equal here
        runs.append(sum(takewhile(bool, same)))
    return max(runs)


def _row(
    key: str,
    scores: Mapping[str, Any],
    mask: Any,
    tokens: Any,
    context: Any,
    prompt: int | None,
    bucket: str,
    masked: bool = True,
) -> tuple[Row | None, list[Finding]]:
    """Validate one response. A wrong length is a defect, a missing value is missing evidence."""
    size, spot = len(mask), place(key)
    if any(m not in (0, 1) for m in mask):
        return None, [_unknown("the response mask must hold exact 0/1 values", spot)]
    if tokens is not None and len(tokens) != size:
        return None, [_unknown(f"the mask covers {size} of {len(tokens)} response tokens", spot)]

    def column(name: str, values: Any) -> tuple[float, ...] | Finding:
        if coarse := _coarse(name, values):
            return _unknown(coarse, spot)
        values = _plain(values)
        if not isinstance(values, (list, tuple)):
            return _unknown(f"{name} is missing", spot)
        if len(values) != size:
            return _fail(f"{len(values)} {name} for {size} response tokens", spot)
        # Observation tokens carry no score, so None is fine there and nowhere else.
        for t, (x, m) in enumerate(zip(values, mask, strict=True)):
            if m and not _is_num(x):
                return _unknown(f"{name} has no number here", place(key, t))
        return tuple(float(x) if _is_num(x) else math.nan for x in values)

    columns, problems = list[tuple[float, ...]](), list[Finding]()
    for name, values in scores.items():
        parsed = column(name, values)
        if isinstance(parsed, Finding):
            if name != "processed":
                return None, [parsed]
            problems.append(replace(parsed, check="parity_sampling"))
        else:
            columns.append(parsed)
    known = None if context is None else tuple(int(t) for t in context)
    rollout, actor, *processed = columns
    pairs = [(a, c) for a, c, m in zip(rollout, actor, mask, strict=True) if m]
    if (run := _same_run(pairs)) >= FILLED and (run == len(pairs) or not masked):
        reason = f"{run} tokens in a row hold the same two scores, "
        reason += "a placeholder" if masked else "is that padding? Pass the mask"
        return None, [_unknown(reason, spot)]
    row = Row(
        key,
        tuple(bool(m) for m in mask),
        rollout,
        actor,
        tokens=None if tokens is None else tuple(int(t) for t in tokens),
        context=known,
        prompt=prompt if known is None else len(known),
        bucket=bucket,
        processed=processed[0] if processed else None,
    )
    return row, problems


def _trace(
    rows: Iterable[Row], evidence: Evidence, problems: Iterable[Finding], origin: str
) -> Trace:
    """Name the prompts, so independent ones can be counted later.

    Equal prompts share a name. So do the turns of a conversation, whose prompts go on from one
    another.
    """
    rows = tuple(rows)
    start, first = tuple[int, ...](), dict[tuple[int, ...], tuple[int, ...]]()
    for prompt in sorted({row.context for row in rows if row.context}):
        # In this order whatever goes on from a prompt comes right after it.
        start = start if start and prompt[: len(start)] == start else prompt
        first[prompt] = start
    names: dict[tuple[int, ...], str] = {}
    named = [
        row
        if row.context is None
        else replace(row, prefix=names.setdefault(first.get(row.context, ()), f"p{len(names)}"))
        for row in rows
    ]
    return Trace(tuple(named), evidence, tuple(problems), origin)


def _by_name(buckets: Mapping[Any, str] | None, names: Iterable[str]) -> tuple[dict[str, str], str]:
    """The buckets by sample name, and why they cannot be used."""
    named = {str(key): bucket for key, bucket in (buckets or {}).items()}
    lost = len(named.keys() - set(names))  # the names may be private, so only count them
    return named, f"{lost} of the buckets name a sample that is not here" if lost else ""


def from_arrays(
    *,
    rollout: Any,
    actor: Any,
    mask: Any = None,
    responses: Any = None,
    prompts: Any = None,
    engine_ids: Any = None,
    keys: Any = None,
    buckets: Mapping[str, str] | None = None,
    evidence: Evidence | None = None,
    origin: str = "arrays",
    lengths: Sequence[int] | None = None,
    processed: Any = None,
) -> Trace:
    """Pair the scores of any trainer, one row per response, padded or not.

    rollout holds A, actor holds C, mask is 1 on the tokens the engine generated. responses and
    prompts are the token IDs the trainer scored, prompts without padding. engine_ids are the
    prompt and response IDs the engine itself reported. With all three the inputs are compared
    here and inputs_matched no longer has to be declared. processed is for engines that report
    two scores of a token, the raw one as A and here the one after temperature and filters.
    """
    evidence = evidence or Evidence()
    given = {"responses": responses, "prompts": prompts, "engine_ids": engine_ids, "mask": mask}
    given["lengths"] = lengths
    plain = {name: _plain(value) for name, value in given.items() if value is not None}
    columns = {"rollout_log_probs": _split(rollout), "old_log_probs": _split(actor)}
    count = len(columns["old_log_probs"])
    names = [str(k) for k in (range(count) if keys is None else _plain(keys))]
    named, reason = _by_name(buckets, names)
    if any(len(value) != count for value in (*columns.values(), *plain.values())):
        reason = "the columns hold different sample counts"
    elif any(_is_num(_plain(row)) for column in columns.values() for row in column):
        reason = "the scores need one row per response"
    elif len(names) != count:
        reason = f"{len(names)} sample IDs for {count} responses"
    elif len(set(names)) != count:
        reason = "sample IDs repeat, use one per response rather than one per prompt"
    if reason:
        return Trace((), evidence, (_unknown(reason),), origin)
    rows: list[Row] = []
    problems: list[Finding] = []
    if processed is not None:
        drawn = _split(processed)
        if hasattr(drawn, "__len__") and len(drawn) == count:
            columns["processed"] = drawn
        else:
            reason = "processed scores and responses have different sample counts"
            problems.append(Finding("UNKNOWN", "parity_sampling", reason=reason))
    compared = True
    for i, key in enumerate(names):
        tokens, context, engine, length = (
            plain[name][i] if name in plain else None
            for name in ("responses", "prompts", "engine_ids", "lengths")
        )
        scores = {name: column[i] for name, column in columns.items()}
        if "mask" in plain:
            marks = plain["mask"][i]
        else:
            marks = next((x for x in (tokens, *scores.values()) if x is not None), ())
            marks = [1] * len(marks)
        length = int(length) if isinstance(length, Integral) else length
        bucket = named.get(key, "")
        row, found = _row(key, scores, marks, tokens, context, length, bucket, "mask" in plain)
        rows += [row] if row else []
        problems += found
        # Padding after the last generated token is not something the engine produced.
        end = _end(row.mask) if row else 0
        if engine is not None and tokens is not None and end:
            # Without the prompt the response can still be compared, at the end of what it read.
            before = context or ()
            theirs = engine if context is not None else engine[-end:]
            ours = [*before, *tokens[:end]]
            split = _divergence(key, theirs, ours, len(before), "the engine and the trainer")
            problems += [split] if split else []
        compared &= not end or None not in (tokens, context, engine)
    if "mask" not in plain and len({len(row.mask) for row in rows}) == 1:
        # Padded rows have one length and end in zeros. A sure end token is one zero, not several.
        both = [zip(row.rollout[::-1], row.actor[::-1], strict=True) for row in rows]
        blank = [sum(takewhile(bool, (pair == (0, 0) for pair in own))) for own in both]
        if sum(max(0, count - 1) for count in blank) >= FILLED // 2:
            reason = f"the rows end in {sum(blank)} zeros on both sides, is that padding? "
            problems.append(_unknown(f"{reason}Pass the mask"))
    if (
        compared
        and rows
        and evidence.inputs_matched is None
        and all(f.check == "parity_sampling" for f in problems)
    ):
        evidence = replace(evidence, inputs_matched=True)
    return _trace(rows, evidence, problems, origin)


def from_verl(
    batch: Any,
    *,
    keys: Any = None,
    evidence: Evidence | None = None,
    mask: Any = None,
    engine_ids: Any = None,
    buckets: Mapping[str, str] | None = None,
    after_correction: bool = False,
) -> Trace:
    """Pair rollout_log_probs with old_log_probs from a DataProto, a TensorDict or a mapping.

    Capture after the old policy was scored and before rollout correction, which overwrites
    response_mask. If correction already ran, set after_correction and pass the earlier mask as
    mask. Rejection alone leaves no rollout_is_weights to detect automatically. Compare the
    trainer's input_ids with prompts and responses where available. Only independent engine_ids
    or an explicit declaration can establish that the engine read the same tokens. Read weight
    revisions from min_global_steps and max_global_steps where the batch still carries them.
    """
    evidence, origin = evidence or Evidence(), "verl"
    columns, plain = getattr(batch, "batch", batch), getattr(batch, "non_tensor_batch", {})

    def get(name: str) -> Any:
        try:
            return columns[name]
        except KeyError:
            return plain.get(name)

    marks = get("response_mask") if mask is None else mask
    responses, a, c = get("responses"), get("rollout_log_probs"), get("old_log_probs")
    needed = {"responses": responses, "response_mask": marks, "old_log_probs": c}
    absent = [name for name, value in needed.items() if value is None]
    if a is None:
        absent.append("rollout_log_probs (set actor_rollout_ref.rollout.calculate_log_probs=True)")
    reason = f"missing {', '.join(absent)}" if absent else ""
    if not reason and mask is None and (after_correction or get("rollout_is_weights") is not None):
        reason = "rollout correction already rewrote response_mask, pass the mask from before it"
    if reason:
        found = [_unknown(reason)]
        names = _plain(keys) or range(len(_plain(marks) or ()))
        for column, side in (("rollout_log_probs", a), ("old_log_probs", c)):
            # A row of the wrong length is a defect whether or not the other side exists.
            for key, own, kept in zip(names, _plain(side) or (), _plain(marks) or (), strict=False):
                if own is not None and len(own) != len(kept):
                    text = f"{len(own)} {column} for {len(kept)} response tokens"
                    found.append(_fail(text, place(str(key))))
        return Trace((), evidence, tuple(found), origin)
    prompts, lengths = get("prompts"), None
    attention, tokens = _plain(get("attention_mask")), _plain(responses)
    inputs, engine, masks = _plain(get("input_ids")), _plain(engine_ids), _plain(marks)
    for column in (attention, inputs, engine, masks, prompts):
        if column is not None and len(column) != len(tokens):
            return Trace(
                (), evidence, (_unknown("the columns hold different sample counts"),), origin
            )
    # A partially absent ID row cannot establish that this response was compared.
    tokens = [row if row is None or None not in row else None for row in tokens]
    if attention is not None:
        # A padded batch has left-padded prompts and right-padded responses. The attention
        # mask includes tool output, even when response_mask does not train on it.
        seen = []
        for row, own in zip(attention, masks, strict=True):
            width = len(row) - len(own)
            if width < 0 or any(m not in (0, 1) for m in row):
                return Trace((), evidence, (_unknown("invalid attention_mask"),), origin)
            if sum(row[width:]) != _end(row[width:]):
                return Trace((), evidence, (_unknown("responses need right padding"),), origin)
            seen.append(row[:width])
        from_input = prompts is None
        padded = inputs if from_input else _plain(prompts)
        lengths = [sum(map(bool, row)) for row in seen] if any(seen) else None
        prompts = None
        if padded is not None and lengths is not None:
            for i, (ids, row) in enumerate(zip(padded, seen, strict=True)):
                width = len(attention[i]) if from_input else len(row)
                if ids is not None and len(ids) != width:
                    return Trace(
                        (), evidence, (_unknown("token IDs do not cover attention_mask"),), origin
                    )
            prompts = [
                [t for t, kept in zip(ids, row, strict=False) if kept] if ids is not None else None
                for ids, row in zip(padded, seen, strict=True)
            ]
    else:
        if hasattr(prompts, "shape") and not getattr(prompts, "is_nested", False):
            prompts = None  # a dense prompt tensor alone does not tell us its padding
        prompts = list(_plain(prompts)) if prompts is not None else [None] * len(tokens)
        if inputs is not None:
            # With no trailing padding, preserve prefixes for replay and prompt counting.
            for i, (fed, own) in enumerate(zip(inputs, masks, strict=True)):
                if prompts[i] is None and fed and own and own[-1] and len(fed) > len(own):
                    prompts[i] = fed[: -len(own)]
    # Rows with invalid scores are omitted. Keep indexing the original columns by ID.
    names = list(range(len(tokens)) if keys is None else _plain(keys))
    trace = from_arrays(
        rollout=a, actor=c, mask=masks, responses=tokens, prompts=prompts,
        keys=names, buckets=buckets, evidence=evidence, origin=origin, lengths=lengths,
    )  # fmt: skip
    trace = _verl_inputs(trace, inputs, engine, attention, {str(k): i for i, k in enumerate(names)})
    bounds = [_plain(get(name)) for name in ("min_global_steps", "max_global_steps")]
    evidence, clash = _verl_weights(trace.evidence, bounds, masks)
    # The verl agent loop stores one empty dict per text-only response.
    media = _plain(get("multi_modal_inputs"))
    if (
        evidence.inputs_matched
        and media is not None
        and any(item is not None and (not isinstance(item, dict) or bool(item)) for item in media)
    ):
        evidence = replace(evidence, inputs_matched=None)
    experts = _split(get("routed_experts"))
    if (
        experts is not None
        and len(experts) == len(tokens)
        and (attention or (prompts and None not in prompts))
        and evidence.routes is None
        and not trace.problems
    ):
        # What the engine read before it sampled the last token of each response. A padded batch
        # starts after the padding, a nested one holds prompt and response and nothing else.
        spans = []
        for i, own in enumerate(masks):
            row = attention[i] if attention else [1] * (len(prompts[i]) + len(own))
            if any(own) and any(row):
                spans.append((i, row.index(1), len(row) - own[::-1].index(1) - 1))
        used = [experts[i][start:end] for i, start, end in spans]
        routes = route_id(used, [end - start for _, start, end in spans])
        evidence = replace(evidence, routes=routes)
    return replace(trace, evidence=evidence, problems=(*trace.problems, *clash))


def _verl_inputs(
    trace: Trace, inputs: Any, engine: Any, attention: Any, at: Mapping[str, int]
) -> Trace:
    """Compare both copies of the trainer inputs and, independently, what the engine saw."""
    found = list(trace.problems)
    compared = engine is not None and any(any(r.mask) for r in trace.rows)
    incomplete = False
    for row in trace.rows:
        end = _end(row.mask)
        if not end:
            continue
        if row.tokens is None:
            incomplete = True
            continue
        i, width = at[row.key], len(row.mask)
        kept = attention[i] if attention is not None else None
        size = sum(map(bool, kept[-width:])) if kept is not None else end
        if end > size:
            t = next(t for t in range(size, width) if row.mask[t])
            found.append(_fail("attention_mask drops a generated token", place(row.key, t)))
            continue
        before = row.context or ()
        tail = kept is None and size < width
        if tail and row.context is None and (inputs is not None or engine is not None):
            found.append(
                _unknown("need attention_mask to separate prompt and padding", place(row.key))
            )
            continue
        if inputs is not None:
            fed = inputs[i]
            if fed is None or (kept is not None and len(fed) != len(kept)):
                found.append(_unknown("input_ids do not cover the attention mask", place(row.key)))
                continue
            if kept is not None:
                fed = [x for x, use in zip(fed, kept, strict=True) if use]
                if row.context is None:
                    before = tuple(fed[:-size])
            elif tail and len(fed) <= len(before) + width:
                fed = fed[: len(before) + size]
            split = _divergence(
                row.key,
                fed,
                [*before, *row.tokens[:size]],
                len(before),
                "input_ids and the recorded prompts and responses",
            )
            if split:
                found.append(split)
                continue
        recorded = engine[i] if engine is not None else None
        compared &= row.context is not None or bool(before)
        incomplete |= engine is not None and recorded is None
        if recorded is not None:
            # A full forward with a zero-length prefix can still contradict the engine.
            full = inputs is not None or row.context is not None
            theirs = recorded if full else recorded[-size:]
            if tail and len(before) + size < len(theirs) <= len(before) + width:
                incomplete = True  # the engine reports extra tokens where the mask ends
                theirs = theirs[: len(before) + size]
            split = _divergence(
                row.key,
                theirs,
                [*before, *row.tokens[:size]],
                len(before),
                "the engine and the trainer",
            )
            if split:
                found.append(split)
    evidence = trace.evidence
    if any(problem.status == "FAIL" for problem in found):
        evidence = replace(evidence, inputs_matched=False)
    elif incomplete and evidence.inputs_matched is not False:
        evidence = replace(evidence, inputs_matched=None)
    elif compared and not found and evidence.inputs_matched is None:
        evidence = replace(evidence, inputs_matched=True)
    return replace(trace, evidence=evidence, problems=tuple(found))


def _verl_weights(
    evidence: Evidence, bounds: list[Any], masks: Any
) -> tuple[Evidence, list[Finding]]:
    """Require both bounds for each sampled response, with no truncation of fractional steps."""
    if all(side is None for side in bounds):
        return evidence, []
    complete = True
    revisions = set[str]()
    for side in bounds:
        if not isinstance(side, (list, tuple)) or len(side) != len(masks):
            complete = False
            continue
        for step, mask in zip(side, masks, strict=True):
            if not any(mask):
                continue
            if _is_num(step) and _finite(step) and step == int(step) and step >= 0:
                revisions.add(str(int(step)))
            else:
                complete = False
    clash = _contradictions(evidence, revisions, set())
    if not complete:
        evidence = replace(evidence, rollout_revision=None)
    elif len(revisions) == 1 and evidence.rollout_revision is None:
        evidence = replace(evidence, rollout_revision=next(iter(revisions)))
    return evidence, clash


def route_id(routes: Iterable[Any], positions: Iterable[int]) -> str | None:
    """One name for the experts every sample used, or None when any position is not recorded.

    routes holds one array per sample with a row of expert IDs per input position. Engines
    report what they did not record as zeros. In a (positions, layers, experts) array a layer
    has to be filled at every position or at none, and the name says how many layers are filled.
    """
    seal, blank = hashlib.sha256(), hashlib.sha256().digest()
    layers: set[tuple[bool | None, ...]] = set()
    for value, count in zip(routes, positions, strict=True):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        if not hasattr(value, "tobytes") and not isinstance(value, (list, tuple)):
            return None
        if len(value) != count or count < 1:
            return None
        if hasattr(value, "tobytes"):
            raw = value.tobytes()
            width = len(raw) // count
            cut = [raw[i * width : (i + 1) * width] for i in range(count)]
        else:
            cut = [bytes(repr(_cells(row)), "ascii") if any(_cells(row)) else b"" for row in value]
        layers.add(_filled(value))
        if not all(piece.strip(b"\0") for piece in cut) or len(layers) > 1:
            return None
        for piece in cut:
            seal.update(piece)
    kept = next(iter(layers), ())
    if seal.digest() == blank or None in kept:
        return None
    held = f" layers={kept.count(True)}/{len(kept)}" if kept else ""
    return f"sha256:{seal.hexdigest()[:16]}{held}"


def layers_of(routes: str | None) -> tuple[int, int] | None:
    """In how many of how many layers route_id found experts, None where the name does not say."""
    found = re.search(r" layers=(\d+)/(\d+)$", routes or "")
    return (int(found[1]), int(found[2])) if found else None


def _filled(value: Any) -> tuple[bool | None, ...]:
    """Per layer whether its experts are recorded, None where that changes with the position.

    Nothing for a layout without layers, or with one expert each: 0 may be that expert.
    """
    if isinstance(value, (list, tuple)):
        rows = [[_cells(layer) for layer in row] for row in value if isinstance(row, (list, tuple))]
        if len(rows) != len(value) or {len(cells) for row in rows for cells in row} <= {0, 1}:
            return ()
        if len({len(row) for row in rows}) > 1:
            return (None,)
        used = [[any(cells) for cells in row] for row in rows]
    elif getattr(value, "ndim", 0) == 3 and value.shape[2] > 1:
        used = (value != 0).any(axis=2).tolist()
    else:
        return ()
    columns = zip(*used, strict=True)
    return tuple(any(own) if any(own) == all(own) else None for own in map(tuple, columns))


def _pairing(produced: list[Any], trained: list[Any]) -> tuple[list[int], str]:
    """Index of the rollout sample behind each train sample. Never relies on gather order."""
    spots = [sample.get("rollout_position") for sample in trained]
    if None not in spots:
        if len(set(spots)) != len(spots) or not all(0 <= s < len(produced) for s in spots):
            return [], "rollout_position repeats or points outside the rollout dump"
        return spots, ""
    ids = [sample.get("sample_index") for sample in trained]
    index: dict[Any, list[int]] = {}
    for i, sample in enumerate(produced):
        index.setdefault(sample.get("index"), []).append(i)
    if None in ids or len(set(ids)) != len(ids) or any(len(index.get(i, ())) != 1 for i in ids):
        return [], "no rollout_position, and sample_index does not name one rollout sample each"
    return [index[i][0] for i in ids], ""


def from_slime(
    rollout: Mapping[str, Any],
    train: Mapping[str, Any],
    *,
    evidence: Evidence | None = None,
    buckets: Mapping[str, str] | None = None,
) -> Trace:
    """Pair the two dumps written by slime's --dump-details, already decoded with torch.load.

    Samples are matched by rollout_position, or by a unique sample_index. Tokens, lengths and
    masks of both dumps are compared here, so a match is evidence that the inputs agree. Samples
    are named by their position in the rollout dump.
    """
    evidence, origin = evidence or Evidence(), "slime"
    produced, trained = list(rollout.get("samples") or ()), list(train.get("samples") or ())
    pairs, reason = _pairing(produced, trained)
    chosen, lost = _by_name(buckets, map(str, pairs))
    if train.get("format_version") != 2:
        reason = "the train dump is not format version 2"
    if (reason := reason or lost) or not trained:
        found = _unknown(reason or "the train dump holds no samples")
        return Trace((), evidence, (found,), origin)
    rows: list[Row] = []
    problems: list[Finding] = []
    revisions: set[str] = set()
    named: list[int] = []  # samples whose experts are part of the record
    silent = False  # any sampled segment whose version is unknown
    stamped = False  # whether the job attempted to record versions at all
    recorded = any(sample.get("rollout_routed_experts") is not None for sample in produced)
    for sample, spot in zip(trained, pairs, strict=True):
        made, key = produced[spot], str(spot)
        needed = made.get("tokens"), made.get("response_length")
        if any(x is None for x in (*needed, sample.get("tokens"), sample.get("response_lengths"))):
            problems.append(_unknown("a dump holds no tokens or no response length", place(key)))
            continue
        ours, theirs = _plain(made["tokens"]), _plain(sample["tokens"])
        size, seen = int(made["response_length"]), int(sample["response_lengths"])
        start = len(ours) - size
        if split := _divergence(key, ours, theirs, start, "the rollout and train dumps"):
            problems.append(split)
            continue
        if size != seen:
            reason = f"the response has {size} tokens in the rollout dump and {seen} in training"
            problems.append(_fail(reason, place(key)))
            continue
        marks = _plain(made.get("loss_mask"))
        marks = [1] * size if marks is None else marks
        kept = _plain(sample.get("loss_masks"))
        # slime zeroes the mask of a removed sample after the rollout dump was written.
        used = [0] * size if made.get("remove_sample") else marks
        if kept is None:
            problems.append(_unknown("the train dump holds no loss_masks", place(key)))
            continue
        if list(kept) != list(used):
            off = next((t for t, (x, y) in enumerate(zip(kept, used, strict=False)) if x != y), 0)
            problems.append(_fail("the loss mask changed on the way to training", place(key, off)))
            continue
        scores = {"rollout_log_probs": made.get("rollout_log_probs")}
        scores["log_probs"] = sample.get("log_probs")
        if recorded and not any(used) and made.get("rollout_routed_experts") is None:
            # slime replays expert 0 everywhere for such a sample, so C says nothing about A.
            marks, scores["rollout_log_probs"] = used, [math.nan] * size
        else:
            named.append(spot)
        bucket = chosen.get(key, "")
        row, issues = _row(key, scores, marks, ours[start:], ours[:start], start, bucket)
        problems += issues
        sent = _plain(sample.get("rollout_log_probs"))
        if row is not None and sent is not None and len(sent) != size:
            reason = f"the trainer received {len(sent)} rollout scores for {size} response tokens"
            problems.append(_fail(reason, place(key)))
        elif row is not None and sent is not None:
            gaps = enumerate(zip(row.rollout, sent, row.mask, strict=True))
            moved = [t for t, (x, y, m) in gaps if m and not _near(x, y)]
            if moved:
                reason = "the trainer received another rollout score than the engine recorded"
                problems.append(_fail(reason, place(key, moved[0])))
        recorded_steps = _plain(made.get("weight_versions"))
        parts = () if recorded_steps is None else recorded_steps
        if not isinstance(parts, (list, tuple)):
            parts = (None,)  # a malformed stamp cannot vouch for a whole response
        stamps = [
            _name(x) if isinstance(x, (str, Integral)) and not isinstance(x, bool) else None
            for x in parts
        ]
        versions = set(filter(None, stamps))
        if any(marks):
            stamped |= bool(parts)
            silent |= not stamps or None in stamps
            if len(versions) > 1:
                spans = ", ".join(sorted(versions))
                problems.append(_unknown(f"one response spans weight versions {spans}", place(key)))
            revisions |= versions
        rows += [row] if row else []
    steps = _steps(train)
    problems += _contradictions(evidence, revisions, steps)
    if not problems:
        derived = "pre_update_forward" if steps == {1} else "unknown"
        experts = [produced[spot] for spot in sorted(named)]
        revision = evidence.rollout_revision or next(iter(revisions), None)
        evidence = replace(
            evidence,
            inputs_matched=evidence.inputs_matched is not False,
            rollout_revision=None if silent and stamped else revision,
            source=derived if evidence.source == "unknown" else evidence.source,
            routes=evidence.routes
            or route_id(
                (sample.get("rollout_routed_experts") for sample in experts),
                (len(sample["tokens"]) - 1 for sample in experts),
            ),
        )
    return _trace(rows, evidence, problems, origin)


def _near(x: float, y: Any) -> bool:
    return _is_num(y) and abs(x - y) <= 1e-5 + 1e-6 * abs(x)


def _steps(train: Mapping[str, Any]) -> set[int]:
    """Optimizer steps per rollout. slime schedules one num_microbatches entry for each."""
    counts = [_plain(shard.get("num_microbatches")) for shard in train.get("dp_shards") or ()]
    return {len(count) if isinstance(count, (list, tuple)) else 0 for count in counts}


def _contradictions(evidence: Evidence, revisions: set[str], steps: set[int]) -> list[Finding]:
    """Where the declared evidence and the dumps disagree."""
    found = []
    recorded, declared = ", ".join(sorted(revisions)), evidence.rollout_revision
    if len(revisions) > 1:
        found.append(_unknown(f"the samples come from weight versions {recorded}"))
    elif declared is not None and revisions and revisions != {declared}:
        reason = f"declared rollout weights {declared}, the capture recorded {recorded}"
        found.append(_unknown(reason))
    if evidence.source == "pre_update_forward" and steps - {1}:
        reason = "several optimizer steps ran per rollout, a training forward can follow an update"
        found.append(_unknown(reason))
    return found
