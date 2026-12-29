"""The shared cases carry a known fault each. The command has to find it from the files alone."""

import json
import shutil
from pathlib import Path

import pytest

from rewardcheck.cli import EXIT, main

HOME = Path(__file__).parents[1] / "examples" / "parity"
LABELS = json.loads((HOME / "labels.json").read_text())
NEXT = {
    "healthy": "",
    "stale-prefix-cache": "compare_score_definition_first_token_and_cache",
    "swapped-experts": "check_weights_then_compare_layers_and_routing",
    "top-p": "recapture_raw_scores_at_temperature_1",
}


def judge(tmp_path, name, leave_out=()):
    shutil.copytree(HOME / name, tmp_path / name)
    for file in leave_out:
        (tmp_path / name / file).unlink()
    code = main(["parity", "check", str(tmp_path / name), "--baseline", str(HOME / "limits.json")])
    return code, json.loads((tmp_path / name / "report.json").read_text())


def test_every_case_has_a_label():
    assert {path.name for path in HOME.iterdir() if path.is_dir()} == LABELS.keys() == NEXT.keys()


@pytest.mark.parametrize("name", LABELS)
def test_the_command_agrees_with_the_label(name, tmp_path, capsys):
    code, report = judge(tmp_path, name)
    assert report["status"] == LABELS[name]["status"] and code == EXIT[report["status"]]
    assert report["next_probe"] == NEXT[name]
    if name in ("stale-prefix-cache", "swapped-experts"):
        side = {"engine": "agrees with the trainer", "trainer": "agrees with the engine's record"}
        assert side[LABELS[name]["side"]] in report["note"]
    assert capsys.readouterr().out.startswith(report["status"])


@pytest.mark.parametrize("name", LABELS)
def test_the_manifest_alone_gives_the_same_verdict(name, tmp_path):
    """What can be shared outside is enough to judge, only the side needs the text."""
    _, report = judge(tmp_path, name, leave_out=("tokens.json", "prefill.json"))
    assert report["status"] == LABELS[name]["status"]
