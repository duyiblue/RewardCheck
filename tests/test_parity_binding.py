"""A Python worklist must use the captures and later measurements that check saw."""

import json

import pytest
from test_parity_recipe import GATE, moe, run

from rewardcheck import parity


def test_pre_update_capture_is_fixed_before_the_plan_is_written(tmp_path):
    case, first = moe(), run("early", "base")
    parity.save(case, tmp_path / "now")
    other = run("other", "base", seed=9)
    parity.save(other, tmp_path / "different")
    result = parity.check(case, gate=GATE, before=first)
    assert result.next_probe == parity.check(case, gate=GATE, before=other).next_probe
    todo = parity.plan(case, result)
    with pytest.raises(ValueError, match="pre-update"):
        todo.save(tmp_path / "plan", tmp_path / "now", before=tmp_path / "different")
    assert not (tmp_path / "plan").exists()


def test_a_pre_update_capture_without_metrics_cannot_be_dropped_or_added(tmp_path):
    case = moe()
    parity.save(case, tmp_path / "now")
    empty = parity.Trace(())
    parity.save(empty, tmp_path / "empty")
    for before, path in ((empty, None), (None, tmp_path / "empty")):
        result = parity.check(case, gate=GATE, before=before)
        assert "before the update" not in result.metrics
        with pytest.raises(ValueError, match="before=|pre-update"):
            parity.plan(case, result).save(tmp_path / "plan", tmp_path / "now", before=path)


@pytest.mark.parametrize("earlier", [True, False])
@pytest.mark.parametrize("column", ["actor_again", "prefill", "prefill_again"])
def test_plan_checks_in_memory_measurements_against_saved_rows(tmp_path, earlier, column):
    now, prior = moe(), run("early", "base")
    case = tmp_path / "case"
    before = tmp_path / "before"
    parity.save(now, case)
    parity.save(prior, before)
    source, path = (prior, before) if earlier else (now, case)
    row = source.rows[0]
    scores = (
        list(row.actor)
        if column == "actor_again"
        else [[x, t] for x, t in zip(row.rollout, row.tokens, strict=True)]
    )
    later = {column: {row.key: scores}}
    kwargs = {"before_later": later} if earlier else later
    todo = parity.plan(now, parity.check(now, gate=GATE, before=prior, **kwargs))
    file = tmp_path / "plan"
    with pytest.raises(ValueError, match="measurements"):
        todo.save(file, case, before=before)
    # Saving relabels the original sample as s0 and tuples become JSON arrays.
    side = path / f"{column}.json"
    side.write_text(json.dumps({"s0": scores}))
    todo.save(file, case, before=before)
    assert parity.Plan.load(file).result.status == todo.result.status
    # Changing both copies after check must still invalidate the proposed worklist.
    if column == "actor_again":
        scores[0] -= 1e-6
    else:
        scores[0][0] -= 1e-6
    side.write_text(json.dumps({"s0": scores}))
    with pytest.raises(ValueError, match="measurements"):
        todo.save(file, case, before=before)


def test_a_result_cannot_plan_another_capture():
    case = moe()
    result = parity.check(case, gate=GATE)
    with pytest.raises(ValueError, match="used by check"):
        parity.plan(moe(seed=5), result)


@pytest.mark.parametrize("invalid", ["null", "[]", "false"])
def test_invalid_saved_repeat_files_cannot_masquerade_as_absent(tmp_path, invalid):
    case = moe()
    todo = parity.plan(case, parity.check(case, gate=GATE))
    parity.save(case, tmp_path)
    (tmp_path / "actor_again.json").write_text(invalid)
    with pytest.raises(TypeError, match="actor_again.json"):
        todo.save(tmp_path / "plan", tmp_path)
