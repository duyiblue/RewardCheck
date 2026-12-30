"""Check a local wheel and sdist from a clean build. Requires uv and Python 3.11."""

import subprocess
import tarfile
import tempfile
import zipfile
from email import message_from_string
from pathlib import Path

SMOKE = """
import importlib.metadata as md
import importlib.util as util
import sys
from pathlib import Path
import rewardcheck, rewardcheck.cli, rewardcheck.parity, rewardcheck.sb3, rewardcheck.trl
from rewardcheck import rollout, sensitivity, terms
unavailable = rewardcheck.sb3.check_rollout(lambda: None)
assert isinstance(unavailable, rewardcheck.RolloutReport)
assert unavailable.status == "ERROR" and unavailable.coverage["policy_inputs"] == "NOT_CHECKED"
report = terms.check_arrays(terms={"a": [1], "b": [-1]}, rewards=[0])
report.assert_ok(require=("sum",))
try:
    report.assert_ok(require=("payments",))
except AssertionError as error:
    assert "payments=NOT_CHECKED" in str(error)
else:
    raise RuntimeError("required payment evidence was missing")
assert rollout.check_padding([1, 0], lengths=[1]).ok
assert sensitivity.check_arrays(terms={"a": [1]}, rewards=[1], values=[0], advantages=[1],
                                dones=[1], gamma=1, gae_lambda=1).ok
assert Path(rewardcheck.__file__).is_relative_to(sys.prefix)
assert all('extra ==' in req for req in md.requires('rewardcheck') or ())
for name in ('torch', 'stable_baselines3', 'trl', 'transformers', 'rsl_rl'):
    assert util.find_spec(name) is None, name
"""


def check(file):
    readme = Path("README.md").read_bytes()
    fixture = "rewardcheck/parity/qwen.json"
    if file.suffix == ".whl":
        with zipfile.ZipFile(file) as wheel:
            paths = wheel.namelist()
            demo = wheel.read(fixture)
            (meta,) = (p for p in paths if p.endswith(".dist-info/METADATA"))
            info = meta.removesuffix("METADATA")
            metadata = wheel.read(meta)
            license_text = wheel.read(info + "licenses/LICENSE")
    else:
        with tarfile.open(file) as sdist:
            root = file.name.removesuffix(".tar.gz")
            paths = [path.split("/", 1)[-1] for path in sdist.getnames()]
            demo = sdist.extractfile(f"{root}/src/{fixture}").read()
            metadata = sdist.extractfile(f"{root}/PKG-INFO").read()
            license_text = sdist.extractfile(f"{root}/LICENSE").read()
            assert sdist.extractfile(f"{root}/README.md").read() == readme
    assert demo == Path("src", fixture).read_bytes()
    assert license_text == Path("LICENSE").read_bytes()
    headers = message_from_string(metadata.decode("utf-8"))
    assert headers["License-Expression"] == "Apache-2.0"
    assert headers.get_all("License-File") == ["LICENSE"]
    assert headers["Description-Content-Type"] == "text/markdown"
    assert headers.get_payload().strip() == readme.decode("utf-8").strip()
    expected = {p.relative_to("src").as_posix() for p in Path("src/rewardcheck").rglob("*.py")}
    assert {p.removeprefix("src/") for p in paths if p.endswith(".py")} == expected
    for path in paths:
        if path.startswith(("rewardcheck/", "src/rewardcheck/")):
            assert path.endswith(".py") or path.removeprefix("src/") == fixture
        elif file.suffix == ".whl":
            assert path.startswith(info)
        else:
            assert path in {".gitignore", "pyproject.toml", "PKG-INFO", "LICENSE", "README.md"}
    with tempfile.TemporaryDirectory() as root:
        python = Path(root, "env/bin/python")
        subprocess.run(["uv", "venv", "--python", "3.11", "env"], check=True, cwd=root)
        subprocess.run(
            ["uv", "pip", "install", "--python", python, file.resolve()], check=True, cwd=root
        )
        subprocess.run([python, "-I", "-c", SMOKE], check=True, cwd=root)
        command = [Path(root, "env/bin/rewardcheck"), "parity", "check", "--help"]
        subprocess.run(command, check=True, cwd=root, stdout=subprocess.DEVNULL)
    print("Verified", file)


if __name__ == "__main__":
    for pattern in ("*.whl", "*.tar.gz"):
        (artifact,) = Path("dist").glob(pattern)
        check(artifact)
