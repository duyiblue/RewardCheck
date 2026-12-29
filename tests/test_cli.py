import json
import subprocess
import sys
from dataclasses import replace

import pytest
from parity_data import EVIDENCE, mismatch, scores, trace

from rewardcheck import parity
from rewardcheck.cli import main

HERE = replace(EVIDENCE, environment="8xH100 bf16", routes="sha256:ab")
OPTIONS = ["trainer.n_gpus_per_node=8", "model_engine=megatron"]


def save(home, seed=0, size=0.0, evidence=HERE, responses=16, **context):
    a, c, ids, prompts = scores(responses=responses, tokens=80, seed=seed)
    a, c = mismatch(a, c, size)
    keys = [f"user-{i}" for i in range(responses)]
    evidence = replace(evidence, run_id=evidence.run_id or home.name)
    case = trace(a, c, ids, prompts, keys=keys, evidence=evidence)
    parity.save(case, home, framework="verl", options=OPTIONS, **context)
    return str(home)


@pytest.fixture
def healthy(tmp_path):
    runs = [save(tmp_path / f"good{i}", seed=10 + i) for i in range(2)]
    file = str(tmp_path / "healthy.json")
    assert main(["parity", "baseline", *runs, "--output", file]) == 0
    assert parity.Gate.load(file) == parity.calibrate(map(parity.load, runs))
    return file


def test_exit_codes_tell_a_pass_a_contradiction_and_missing_evidence(tmp_path, healthy, capsys):
    good, bad = save(tmp_path / "good"), save(tmp_path / "bad", size=1.0)
    assert main(["parity", "check", good, "--baseline", healthy]) == 0
    assert main(["parity", "check", bad, "--baseline", healthy]) == 1
    assert "collect_prefill_B_and_repeats" in capsys.readouterr().out
    report = json.loads((tmp_path / "bad/report.json").read_text())
    assert report["status"] == "FAIL" and report["first"]["s0"] == 1
    assert "user-" not in json.dumps(report)
    # Without limits, or from another environment, there is no verdict.
    assert main(["parity", "check", good]) == 2
    other = save(tmp_path / "other", evidence=replace(HERE, environment="cpu"))
    assert main(["parity", "check", other, "--baseline", healthy]) == 2
    limits = ["--max-p99", "0.15", "--max-tail-rate", "0.05"]
    assert main(["parity", "check", bad, *limits]) == 1
    assert main(["parity", "check", good, *limits]) == 0
    assert main(["parity", "check", good, *limits, "--min-prompts", "16"]) == 0
    assert main(["parity", "check", good, *limits, "--min-prompts", "17"]) == 2
    capsys.readouterr()
    few = save(tmp_path / "few", responses=7)
    assert main(["parity", "check", few, *limits]) == 2
    assert "7 independent prompts, a pass needs at least 8" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        ["check", "missing"],
        ["check", "good", "--baseline", "missing.json"],
        ["check", "good", "--max-p99", "0.1"],
        ["check", "good", "--min-prompts", "4"],
        ["check", "good", "--max-gap", "1"],
        ["check", "good", "--max-p99", ".1", "--max-tail-rate", ".1", "--max-gap", "inf"],
        ["check", "good", "--baseline", "healthy.json", "--min-prompts", "4"],
        ["check", "good", "--max-p99", "0.1", "--max-tail-rate", "0.1", "--min-prompts", "0"],
        ["plan", "good"],
        ["plan", "good", "--baseline", "healthy.json", "--allow", "retrain"],
        ["baseline", "bad", "good"],
        ["verify", "good/manifest.json"],
        ["verify", "plan.json", "--runner", "./run.sh"],
        ["frobnicate"],
        [],
    ],
)
def test_execution_errors_are_no_missing_evidence(tmp_path, healthy, monkeypatch, capsys, args):
    save(tmp_path / "good")
    save(tmp_path / "bad", evidence=replace(HERE, source="unknown"))
    monkeypatch.chdir(tmp_path)
    try:
        code = main(["parity", *args])
    except SystemExit as stop:  # argparse exits on its own
        code = stop.code
    assert code == 3 and capsys.readouterr().err
    if args[:1] == ["check"]:  # an exception would end in 1, the code of a contradiction
        monkeypatch.setenv("REWARDCHECK_DEBUG", "1")
        assert main(["parity", *args]) == 3 and "Traceback" in capsys.readouterr().err


def test_plan_and_verify_run_from_the_shell(tmp_path, healthy, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run = save(tmp_path / "step17", size=1.0)
    assert main(["parity", "check", run, "--baseline", healthy]) == 1
    assert main(["parity", "plan", run, "--allow", "prefill,layer_diff,r3"]) == 0
    assert "router_replay.mode=R3" in capsys.readouterr().out
    todo = json.loads((tmp_path / "plan.json").read_text())
    assert todo["steps"][0]["name"] == "prefill" and "user-" not in json.dumps(todo)
    assert (todo["min_throughput"], todo["max_peak_gib"]) == (0.95, None)

    verify = ["parity", "verify", "plan.json", "--runner", "local", "--gpu-minutes", "60"]
    assert main(["parity", "verify", "plan.json"]) == 2  # nothing runs unless it is asked for
    assert main(verify) == 2
    prefill = tmp_path / "step17/trials/prefill"
    prefill.mkdir(parents=True)
    (prefill / "receipt.json").write_text('{"gpu_minutes": 3}')
    case = parity.load(run)
    near_c = {r.key: list(zip(r.actor, r.tokens, strict=True)) for r in case.rows}
    (prefill / "prefill.json").write_text(json.dumps(near_c))
    assert main(verify) == 1
    assert "KEEP_ORIGINAL" in capsys.readouterr().out
    report = json.loads((tmp_path / "artifacts/report.json").read_text())
    assert report["case"]["next_probe"] == "compare_score_definition_first_token_and_cache"
    trials = (tmp_path / "artifacts/trials.jsonl").read_text()
    assert '"gpu_minutes": 3' in trials and "user-" not in trials + json.dumps(report)
    # The same scores next to the case answer the question without a plan.
    (tmp_path / "step17/prefill.json").write_text(json.dumps(near_c))
    assert main(["parity", "check", run, "--baseline", healthy]) == 1
    assert "compare_score_definition" in capsys.readouterr().out
    assert main(["parity", "plan", run]) == 2  # no paid step is left, look at the code first


def test_an_error_leaves_no_earlier_verdict_behind(tmp_path, healthy, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    run = save(tmp_path / "good")
    assert main(["parity", "check", run, "--baseline", healthy]) == 0
    assert main(["parity", "plan", run]) == 0
    products = ["report.json", "trials.jsonl", "recipe.patch", "replay.json"]
    (tmp_path / "artifacts").mkdir()
    for name in [*products, "notes.txt"]:
        (tmp_path / "artifacts" / name).write_text("COMPATIBLE_ON_PROBES")
    (tmp_path / "good/manifest.json").write_text("{")
    assert main(["parity", "verify", "plan.json"]) == 3
    assert [path.name for path in (tmp_path / "artifacts").iterdir()] == ["notes.txt"]
    assert main(["parity", "check", run, "--baseline", healthy]) == 3
    assert not (tmp_path / "good/report.json").exists()
    assert "JSONDecodeError" in capsys.readouterr().err
    # Nor do limits or an earlier run that cannot be read.
    run = save(tmp_path / "next")
    for wrong in (["--baseline", "gone.json"], ["--baseline", healthy, "--before", "gone"]):
        assert main(["parity", "check", run, "--baseline", healthy]) == 0
        assert main(["parity", "check", run, *wrong]) == 3
        assert not (tmp_path / "next/report.json").exists(), wrong


def test_a_healthy_run_may_be_the_one_before_the_update(tmp_path, capsys):
    """The limits do not judge the runs they come from, but that says nothing about the job."""
    runs = [
        save(tmp_path / str(i), seed=i, evidence=replace(HERE, run_id=str(i))) for i in range(2)
    ]
    file, late = str(tmp_path / "healthy.json"), save(tmp_path / "late", seed=1, size=1.0)
    assert main(["parity", "baseline", *runs, "--output", file]) == 0
    assert main(["parity", "check", runs[0], "--baseline", file]) == 2
    assert main(["parity", "check", late, "--baseline", file, "--before", runs[0]]) == 1
    assert "next: resync_same_revision_and_rescore" in capsys.readouterr().out


def test_a_job_that_was_fine_before_its_update_is_told_to_look_at_the_sync(
    tmp_path, healthy, capsys
):
    early, late = save(tmp_path / "early"), save(tmp_path / "late", seed=1, size=1.0)
    check = ["parity", "check", late, "--baseline", healthy]
    assert main([*check, "--before", early]) == 1
    text = capsys.readouterr().out
    assert "next: resync_same_revision_and_rescore" in text and "before its update" in text
    assert main([*check, "--before", late]) == 1
    assert "resync" not in capsys.readouterr().out


def test_a_baseline_can_ask_for_different_prompts(tmp_path, capsys):
    run, file = save(tmp_path / "good"), str(tmp_path / "limits.json")
    make = ["parity", "baseline", run, "--output", file, "--min-prompts"]
    assert main([*make, "16"]) == 0 and parity.Gate.load(file).min_prompts == 16
    assert main(["parity", "check", run, "--baseline", file]) == 2
    fresh = save(tmp_path / "fresh", seed=20)
    assert main(["parity", "check", fresh, "--baseline", file]) == 0
    assert main([*make, "17"]) == 3
    assert "16 independent prompts, a pass needs at least 17" in capsys.readouterr().err
    few = save(tmp_path / "few", responses=7)
    assert main(["parity", "baseline", few, "--output", file]) == 3  # 8 unless told otherwise
    assert main(["parity", "baseline", few, "--output", file, "--min-prompts", "7"]) == 0


def test_a_case_is_shared_without_its_text(tmp_path, healthy, capsys):
    run = save(tmp_path / "bad", size=1.0)
    case = parity.load(run)
    near_a = {r.key: list(zip(r.rollout, r.tokens, strict=True)) for r in case.rows}
    (tmp_path / "bad/prefill.json").write_text(json.dumps(near_a))
    copy = tmp_path / "copy"
    assert main(["parity", "share", run, "--output", str(copy)]) == 0
    assert capsys.readouterr().out.strip() == str(copy)
    assert {path.name for path in copy.iterdir()} == {"manifest.json", "prefill.json"}
    reports = []
    for place in (run, str(copy)):
        assert main(["parity", "check", place, "--baseline", healthy]) == 1
        reports.append(capsys.readouterr().out)
    assert reports[0] == reports[1] and "check_weights_then" in reports[0]
    assert main(["parity", "share", run, "--output", str(copy)]) == 3
    assert "not empty" in capsys.readouterr().err


def test_a_healthy_case_needs_no_plan(tmp_path, healthy, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = save(tmp_path / "good")
    assert main(["parity", "plan", run, "--baseline", healthy]) == 0
    assert main(["parity", "verify", "plan.json"]) == 0
    assert not (tmp_path / "artifacts/recipe.patch").exists()


def test_the_module_runs_without_an_installed_script(tmp_path):
    run = save(tmp_path / "good")
    command = [sys.executable, "-m", "rewardcheck.cli", "parity", "check", run]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.returncode == 2 and "calibrate_on_healthy_runs" in done.stdout


def test_plan_inherits_the_pre_update_run_and_keeps_it_when_moved(tmp_path, capsys):
    home = tmp_path / "runs"
    early, late = save(home / "before"), save(home / "after", seed=1, size=1.0)
    gate = home / "limits.json"
    parity.Gate(0.15, 0.05).save(gate)
    plan = home / "plan.json"
    check = ["parity", "check", late, "--baseline", str(gate), "--before", early]
    assert main(check) == 1
    args = ["parity", "plan", late, "--output", str(plan)]
    for options in ([], ["--baseline", str(gate)]):
        assert main([*args, *options]) == 2
        todo = parity.Plan.load(plan)
        assert todo.result.next_probe == "resync_same_revision_and_rescore"
        assert not todo.recipe and not todo.steps
        assert str(home) not in plan.read_text()
        assert str(home) not in (home / "after/report.json").read_text()
    (home / "after/report.json").unlink()
    assert main([*args, "--before", early, "--baseline", str(gate)]) == 2
    assert parity.Plan.load(plan).result.next_probe == "resync_same_revision_and_rescore"
    # The saved paths remain valid after moving the whole experiment.
    moved = home.rename(tmp_path / "moved")
    assert (
        parity.Plan.load(moved / "plan.json").result.next_probe
        == "resync_same_revision_and_rescore"
    )
    save(moved / "before", seed=22)
    assert main(["parity", "verify", str(moved / "plan.json"), "--output", str(moved / "out")]) == 3
    assert "run check and plan again" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["gate", "earlier", "later", "old_report"])
def test_a_stale_report_cannot_authorize_a_new_worklist(tmp_path, capsys, change):
    early, late = save(tmp_path / "early"), save(tmp_path / "late", seed=1, size=1.0)
    check = ["parity", "check", late, "--max-p99", "0.15", "--max-tail-rate", "0.05"]
    assert main([*check, "--before", early]) == 1
    report = tmp_path / "late/report.json"
    data = json.loads(report.read_text())
    if change == "gate":
        data["gate"]["max_p99"] = 3
    elif change == "earlier":
        save(tmp_path / "early", seed=2)
    elif change == "later":
        case = parity.load(late)
        prefill = {r.key: list(zip(r.rollout, r.tokens, strict=True)) for r in case.rows}
        (tmp_path / "late/prefill.json").write_text(json.dumps(prefill))
    else:
        del data["inputs"]
    report.write_text(json.dumps(data))
    output = tmp_path / "plan.json"
    plan = ["parity", "plan", late, "--output", str(output)]
    assert main(plan) == 3 and not output.exists()
    assert "run check and plan again" in capsys.readouterr().err
    assert main([*check, "--before", early]) == 1
    assert main(plan) == 2 and output.exists()


@pytest.mark.parametrize("name", ["prefill", "prefill_again", "actor_again"])
def test_pre_update_and_baseline_judgments_read_all_repeat_scores(tmp_path, capsys, name):
    early = save(tmp_path / "early")
    late = save(tmp_path / "late", seed=3, size=1.0)
    case = parity.load(early)
    path = tmp_path / "early" / f"{name}.json"

    def record(gap):
        if name == "actor_again":
            data = {row.key: [x - gap for x in row.actor] for row in case.rows}
        else:
            data = {
                r.key: [(x - gap, t) for x, t in zip(r.rollout, r.tokens, strict=True)]
                for r in case.rows
            }
        path.write_text(json.dumps(data))

    record(0)
    limits = str(tmp_path / "limits.json")
    baseline = ["parity", "baseline", early, "--output"]
    assert main([*baseline, limits]) == 0
    check = ["parity", "check", late, "--baseline", limits, "--before", early]
    assert main(check) == 1
    assert "resync_same_revision_and_rescore" in capsys.readouterr().out

    # A and C still match on the pre-update case. The saved measurement contradicts them.
    record(5)
    refused = tmp_path / "refused.json"
    assert main([*baseline, str(refused)]) == 3 and not refused.exists()
    assert "cannot calibrate on this run with repeat scores" in capsys.readouterr().err
    assert main(check) == 1
    text = capsys.readouterr().out
    assert "pre-update comparison" in text and "resync_same_revision_and_rescore" not in text
    plan = tmp_path / "plan.json"
    assert main(["parity", "plan", late, "--output", str(plan)]) == 0
    reopened = parity.Plan.load(plan)
    assert reopened.result.next_probe == "collect_prefill_B_and_repeats"
    assert "pre-update comparison" in reopened.result.note


def test_early_repeats_must_name_a_capture_and_a_known_measurement(tmp_path):
    case = parity.load(save(tmp_path / "case"))
    with pytest.raises(ValueError, match="before_later"):
        parity.check(case, before_later={"prefill": {}})
    with pytest.raises(ValueError, match="before_later"):
        parity.check(case, before=case, before_later={"other": {}})


def test_a_single_rare_change_can_have_its_own_limit(tmp_path):
    a, c, ids, prompts = scores()
    c[0][31] = a[0][31] - 1.1
    parity.save(trace(a, c, ids, prompts), tmp_path)
    command = ["parity", "check", str(tmp_path), "--max-p99", ".15", "--max-tail-rate", ".05"]
    assert main(command) == 0
    assert main([*command, "--max-gap", "1"]) == 1
    result = json.loads((tmp_path / "report.json").read_text())
    assert result["gate"]["max_gap"] == 1 and result["first"] == {"s0": 31}
    assert result["coverage"]["scores"] == "FAIL"


def test_offline_demo_replays_a_real_sampling_mismatch(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["parity", "demo"]) == 0
    text = capsys.readouterr().out
    assert "96 tokens" in text and "response_token=4" in text
    assert "scores=PASS sampling=UNKNOWN correction=NOT_CHECKED" in text
    assert "scores=PASS sampling=FAIL correction=NOT_CHECKED" in text
    assert all(prob in text for prob in ("0.04142%", "0.04140%", "0.00440%"))
    assert "recapture_raw_scores_at_temperature_1" in text
    assert not list(tmp_path.iterdir())


def test_holdouts_validate_fixed_limits_and_cannot_help_fit_them(tmp_path, healthy):
    target = tmp_path / "limits.json"
    fit = [str(tmp_path / f"good{i}") for i in range(2)]
    cmd = ["parity", "baseline", *fit, "--output", str(target), "--holdout"]
    held = save(tmp_path / "held", seed=87)
    assert main([*cmd, held]) == 0
    assert parity.Gate.load(target) == parity.Gate.load(healthy)
    original = target.read_bytes()
    assert main([*cmd, fit[0]]) == 2
    assert main([*cmd, save(tmp_path / "stale", seed=12, size=1.0)]) == 1
    assert main([*cmd, held, "--holdout", save(tmp_path / "copy", seed=87)]) == 3
    assert main([*cmd, held, "--holdout", held]) == 3
    assert target.read_bytes() == original
