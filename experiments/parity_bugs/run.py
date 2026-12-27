"""Run upstream code from before and after its fix, and compare the scores with the stored ones.

    python experiments/parity_bugs/run.py            # every case, two at a time
    python experiments/parity_bugs/run.py t05 f07    # some of them

Missing upstream repositories are cloned into work/ first. See README.md for the environment.
"""

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
STORED = HERE.parents[1] / "tests" / "parity_bugs"
WORK = Path(os.environ.get("PARITY_BUGS_WORK", HERE / "work"))
SOURCES = {
    "trainers": {
        "openrlhf": "OpenRLHF/OpenRLHF",
        "trl": "huggingface/trl",
        "nemorl": "NVIDIA-NeMo/RL",
        "gym": "NVIDIA-NeMo/Gym",
        "areal": "inclusionAI/AReaL",
        "megatron": "NVIDIA/Megatron-LM",
    },
    "frameworks": {
        "verl": "verl-project/verl",
        "slime": "THUDM/slime",
        "miles": "radixark/miles",
        "vllm": "vllm-project/vllm",
    },
    "engines": {"sglang": "sgl-project/sglang", "vllm": "vllm-project/vllm"},
}


def clone(cohort):
    """Bare clones. Old files are fetched when a case first reads them."""
    for name, repo in SOURCES[cohort].items():
        target = WORK / "clones" / name
        if not target.exists():
            print(f"cloning {repo}", flush=True)
            command = ["git", "clone", "-q", "--bare", "--filter=blob:none"]
            subprocess.run([*command, f"https://github.com/{repo}", str(target)], check=True)


def stored(cohort):
    lines = gzip.decompress((STORED / f"{cohort}.jsonl.gz").read_bytes()).splitlines()
    return {(row["id"], row["variant"]): row for row in map(json.loads, lines)}


def compare(row, wanted):
    """Equal to the last bit, or how far off."""
    if json.dumps(row) == json.dumps(wanted):
        return "same"
    if any(row[name] != wanted[name] for name in ("keys", "prompts", "responses")):
        return "other tokens"
    gaps = [
        abs(x - y)
        for name in ("rollout_log_probs", "old_log_probs")
        for ours, theirs in zip(row[name] or [], wanted[name] or [], strict=True)
        for x, y in zip(ours, theirs, strict=False)
    ]
    return f"scores differ by up to {max(gaps, default=0):.2g}"


def run(script, known):
    case, env = script.stem, {**os.environ, "OMP_NUM_THREADS": "1", "PARITY_BUGS_WORK": str(WORK)}
    with tempfile.TemporaryDirectory() as out:
        command = [sys.executable, "-W", "ignore", script.name, out]
        for _ in range(2):  # once more after a signal, torch can abort while Python shuts down
            done = subprocess.run(
                command, check=False, cwd=script.parent, env=env, capture_output=True, text=True
            )
            if done.returncode >= 0:
                break
        if done.returncode:
            return case, "failed: " + (done.stderr.strip().splitlines() or ["no output"])[-1]
        seen = []
        for side in ("before", "after"):
            row = json.loads((Path(out) / f"{case}.{side}.json").read_text())
            seen.append(f"{side} {compare(row, known[case, side])}")
    return case, ", ".join(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", help="for example t05 f07, default: all")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    scripts = [s for c in SOURCES for s in sorted((HERE / c).glob("[a-z][0-9][0-9].py"))]
    if unknown := set(args.cases) - {s.stem for s in scripts}:
        parser.error(f"unknown cases: {', '.join(sorted(unknown))}")
    chosen = [s for s in scripts if not args.cases or s.stem in args.cases]
    known = {}
    for cohort in dict.fromkeys(s.parent.name for s in chosen):
        clone(cohort)
        known |= stored(cohort)
    exact = 0
    with ThreadPoolExecutor(args.jobs) as pool:
        for case, text in pool.map(lambda script: run(script, known), chosen):
            exact += text == "before same, after same"
            print(f"{case}  {text}", flush=True)
    print(f"{exact} of {len(chosen)} cases reproduced to the last bit")
    return exact != len(chosen)


if __name__ == "__main__":
    sys.exit(main())
