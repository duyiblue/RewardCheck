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


def save(home, seed=0, size=0.0, evidence=HERE, **context):
    a, c, ids, prompts = scores(responses=16, tokens=80, seed=seed)
    a, c = mismatch(a, c, size)
    case = trace(a, c, ids, prompts, keys=[f"user-{i}" for i in range(16)], evidence=evidence)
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
    assert main(["parity", "check", bad, "--max-p99", "0.15", "--max-tail-rate", "0.05"]) == 1


@pytest.mark.parametrize(
    "args",
    [
        ["check", "missing"],
        ["check", "good", "--baseline", "missing.json"],
        ["check", "good", "--max-p99", "0.1"],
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
    if args[:1] == ["check"]:
        monkeypatch.setenv("REWARDCHECK_DEBUG", "1")
        with pytest.raises((OSError, ValueError)):
            main(["parity", *args])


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
