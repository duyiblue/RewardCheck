"""Untrusted case files cannot substitute score columns or publish private sample names."""

import json
from dataclasses import replace

import pytest
from parity_data import GATE, scores, trace

from rewardcheck import parity
from rewardcheck.report import Finding


@pytest.mark.parametrize("column", ["actor", "rollout"])
@pytest.mark.parametrize("all_rows", [True, False])
def test_engine_processed_cannot_replace_a_required_column(tmp_path, column, all_rows):
    a, c, ids, prompts = scores()
    processed = [[x - 0.02 for x in row] for row in a]
    path = parity.save(trace(a, c, ids, prompts, processed=processed), tmp_path)
    assert parity.check(parity.load(path), gate=GATE).status == "FAIL"
    data = json.loads(path.read_text())
    for sample in data["samples"] if all_rows else data["samples"][:1]:
        del sample[column]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=column):
        parity.load(path)


def test_share_removes_problem_text_and_only_keeps_known_coordinates(tmp_path):
    a, c, ids, prompts = scores()
    private = "ticket person@example.test\n response_token=7"
    keys = [private, *range(1, len(ids))]
    engine = [p + y for p, y in zip(prompts, ids, strict=True)]
    engine[0][1] += 1
    case = trace(a, c, ids, prompts, engine_ids=engine, keys=keys)
    old = Finding("UNKNOWN", "parity_input", "sample=? person@example.test", reason=private)
    case = replace(case, problems=(*case.problems, old))
    run = parity.save(case, tmp_path / "private")
    shared = parity.share(run, tmp_path / "shared")
    assert "person@example" not in shared.read_text()
    result = parity.check(parity.load(shared), gate=GATE)
    assert result.status == "FAIL"
    assert result.worst == "sample=s0 prompt_token=1"


@pytest.mark.parametrize("same_text", [True, False])
def test_sharing_preserves_swap_evidence_without_ids(tmp_path, same_text):
    a, c, ids, prompts = scores(tokens=160)
    n = min(len(ids[0]), len(ids[1]))
    for col in (a, c, ids):
        col[0], col[1] = col[0][:n], col[1][:n]
    if same_text:
        ids[1] = ids[0]
    c[0], c[1] = c[1], c[0]
    case = trace(a, c, ids, prompts)
    case = replace(case, evidence=replace(case.evidence, rollout_revision=None))
    private = parity.save(case, tmp_path / "private")
    public = parity.share(private, tmp_path / "public")
    again = parity.share(public, tmp_path / "second")
    original = parity.check(parity.load(private), gate=GATE)
    assert original.status == ("UNKNOWN" if same_text else "FAIL")
    for path in public, again:
        shared = parity.load(path)
        assert all(r.tokens is None and r.context is None for r in shared.rows)
        assert shared.rows[0].token_groups == (0,) * n
        assert parity.check(shared, gate=GATE) == original


def test_a_shared_job_difference_is_only_a_count(tmp_path):
    private = "EXAMPLE_DO_NOT_SHARE"
    case = replace(
        trace(*scores()), context={"options": ["a=1"], "job_options": [f"key={private}"]}
    )
    details = parity.check(case, gate=GATE).job_differs
    assert private in str(details)
    run = parity.save(case, tmp_path / "private", job_differs=details)
    copy = parity.share(run, tmp_path / "copy")
    assert private not in copy.read_text()
    assert parity.load(copy).context["job_differs"] == 2


@pytest.mark.parametrize(
    "fault, status",
    [("short", "FAIL"), ("long", "FAIL"), ("missing", "UNKNOWN"), ("count", "UNKNOWN")],
)
def test_malformed_sampling_records_do_not_discard_score_evidence(tmp_path, fault, status):
    a, c, ids, prompts = scores()
    engine = [p + y for p, y in zip(prompts, ids, strict=True)]
    evidence = replace(trace(a, c).evidence, inputs_matched=None)
    drawn = [row.copy() for row in a]
    if fault == "short":
        drawn[2].pop()
    elif fault == "long":
        drawn[2].append(-1)
    elif fault == "missing":
        drawn[2][3] = None
    else:
        drawn.pop()
    case = trace(a, c, ids, prompts, engine_ids=engine, evidence=evidence, processed=drawn)
    plain = parity.check(trace(a, c, ids, prompts), gate=GATE)
    stored = parity.save(case, tmp_path / "private")
    shared = parity.share(stored, tmp_path / "shared")
    for copy in (case, parity.load(stored), parity.load(shared)):
        assert copy.evidence.inputs_matched and len(copy.rows) == len(a)
        repeat = {r.key: r.actor for r in copy.rows}
        report = parity.check(copy, gate=GATE, actor_again=repeat)
        assert report.status == report.coverage["sampling"] == status
        assert report.coverage["scores"] == "PASS" and report.metrics == plain.metrics
        assert report.next_probe == "complete_the_capture"
        assert {f.check for f in report.findings if f.status != "PASS"} == {"parity_sampling"}


def test_malformed_processed_column_does_not_hide_a_score_failure_on_that_row(tmp_path):
    a, c, ids, prompts = scores()
    c[0] = [x - 2 for x in a[0]]
    path = parity.save(trace(a, c, ids, prompts, processed=a), tmp_path)
    data = json.loads(path.read_text())
    data["samples"][0]["processed"].pop()
    path.write_text(json.dumps(data))
    result = parity.check(parity.load(path), gate=GATE)
    assert result.coverage["scores"] == result.sampling == "FAIL"
    assert result.first["s0"] == 0 and result.metrics["all tokens"].tokens == sum(map(len, ids))


@pytest.mark.parametrize("broken", [None, {}, "not a row", ["not a score"]])
def test_unreadable_processed_data_cannot_erase_valid_scores(tmp_path, broken):
    a, c, ids, prompts = scores()
    path = parity.save(trace(a, c, ids, prompts, processed=a), tmp_path)
    data = json.loads(path.read_text())
    data["samples"][1]["processed"] = broken
    path.write_text(json.dumps(data))
    report = parity.check(parity.load(path), gate=GATE)
    assert report.coverage["scores"] == "PASS"
    assert report.sampling == report.status == "UNKNOWN"
    assert report.metrics["all tokens"].tokens == sum(map(len, ids))
