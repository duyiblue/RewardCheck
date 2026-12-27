"""Real log probability bugs: what upstream code scored before and after each fix.

One line of a cohort file is one capture of upstream code at one commit, on a tiny random model.
parity_bugs/catalogue.json links the fixes and names the wrong tokens. The scripts that ran the
upstream code are in experiments/parity_bugs.
"""

import gzip
import json
from collections import Counter
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest

from rewardcheck import parity

HOME = Path(__file__).parent / "parity_bugs"
BUGS = {b["case"]: b for b in json.loads((HOME / "catalogue.json").read_text()) if b["case"]}
GATE = parity.Gate(max_p99=0.15, max_tail_rate=0.05, min_tokens=4, min_prompts=1)
DIFFERENT = {  # verdicts before the fix that are not the one the label asks for
    "f02": "UNKNOWN",  # the engine's scores are the trainer's in bfloat16, so nobody measured both
    "e06": "FAIL",  # one score for 15 tokens: missing evidence or a contradiction, both fit
}


@cache
def captures():
    files = [gzip.decompress(f.read_bytes()).splitlines() for f in sorted(HOME.glob("*.jsonl.gz"))]
    rows = [json.loads(line) for lines in files for line in lines]
    return {(row["id"], row["variant"]): row for row in rows}


def read(row, declared=False):
    """declared: the user vouches for equal weights where the job did not record a version."""
    ours, theirs = row["rollout_revision"], row["actor_revision"]
    if declared:
        ours, theirs = ours or theirs or "declared", theirs or ours or "declared"
    settings = row["temperature"], row["top_p"], row["top_k"]
    raw = settings[:2] == (1, 1) and not (settings[2] or 0) > 0
    evidence = parity.Evidence(
        rollout_revision=ours,
        actor_revision=theirs,
        source=row["source"],
        inputs_matched=True,
        raw_t1_unfiltered=raw,
        transform=None if raw else "temperature={}, top_p={}, top_k={}".format(*settings),
    )
    names = ("prompts", "responses", "response_mask", "rollout_log_probs", "old_log_probs")
    return parity.from_verl({k: row[k] for k in names}, keys=row["keys"], evidence=evidence)


def judge(row, declared=False):
    return parity.check(read(row, declared), gate=GATE, prefill=row["prefill"])


def test_every_case_has_both_sides_of_its_fix():
    assert set(captures()) == {(case, side) for case in BUGS for side in ("before", "after")}


@pytest.mark.parametrize("case", sorted(BUGS))
def test_the_fix_changes_the_verdict(case):
    for side, wanted in zip(("before", "after"), BUGS[case]["expect"], strict=True):
        row = captures()[case, side]
        wanted = DIFFERENT.get(case, wanted) if side == "before" else wanted
        report = judge(row, declared=True)
        assert report.status == wanted, report
        assert judge(row).status in (wanted, "UNKNOWN"), "less evidence must not turn a verdict"


@pytest.mark.parametrize("case", sorted(BUGS))
def test_no_capture_passes_once_its_evidence_is_gone(case):
    for side in ("before", "after"):
        row = captures()[case, side]
        trace = read(row, declared=True)

        def status(rows=trace.rows, trace=trace, prefill=row["prefill"], **lost):
            bare = replace(trace, rows=rows, evidence=replace(trace.evidence, **lost))
            return parity.check(bare, gate=GATE, prefill=prefill).status

        for lost in (
            {"rollout_revision": None},
            {"actor_revision": "default"},
            {"source": "unknown"},
            {"source": "bypass_copy"},
            {"source": "live_forward"},
            {"inputs_matched": None},
            {"raw_t1_unfiltered": None, "transform": None},
        ):
            assert status(**lost) != "PASS", (side, lost)
        assert status(tuple(replace(r, actor=r.rollout) for r in trace.rows)) != "PASS", side
        assert status(trace.rows[::-1]) == status(), side


def test_the_first_token_reported_is_a_wrong_one():
    places = Counter()
    for case, bug in BUGS.items():
        first = judge(captures()[case, "before"], declared=True).first
        if bug["expect"][0] != "FAIL" or not first:
            continue
        wrong = {key: spread(text) for key, text in bug["tokens"].items()}
        exact = all(token == min(wrong.get(key, [-1])) for key, token in first.items())
        inside = all(token in wrong.get(key, ()) for key, token in first.items())
        places["exact" if exact else "inside" if inside else "off"] += 1
    print(places)
    assert places["off"] <= 3


def spread(text):
    """0-3,7 names tokens 0, 1, 2, 3 and 7."""
    parts = [list(map(int, part.split("-"))) for part in text.split(",")]
    return [token for part in parts for token in range(part[0], part[-1] + 1)]
