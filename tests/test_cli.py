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
        ["baseline", "bad", "good"],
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


def test_the_module_runs_without_an_installed_script(tmp_path):
    run = save(tmp_path / "good")
    command = [sys.executable, "-m", "rewardcheck.cli", "parity", "check", run]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.returncode == 2 and "calibrate_on_healthy_runs" in done.stdout
