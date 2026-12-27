import subprocess
import sys


def test_base_import_needs_no_trainer(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            (
                "import sys, rewardcheck, rewardcheck.cli, rewardcheck.parity, rewardcheck.sb3; "
                "import rewardcheck.trl; "
                "assert not {'torch','trl','transformers','stable_baselines3'} & sys.modules.keys()"
            ),
        ],
        cwd=tmp_path,
        check=True,
    )
