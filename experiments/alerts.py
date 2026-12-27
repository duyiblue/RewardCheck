"""Give verl's own logprob metrics the same calibration as the parity check and compare.

    .compat/venv-verl/bin/python -m experiments.alerts OUT

OUT/runs.json comes from experiments.parity measure. verl logs these numbers without a limit. On
the injected faults each one gets the rule of the check: 1.5 times the worst of the same four
healthy runs. On the stored captures of real bugs it gets a kinder one: 1.5 times the worst of all
captures that are sound, so none of those can raise a false alarm.
"""

import json
import sys
from pathlib import Path

import torch
from verl import DataProto
from verl.trainer.ppo.rollout_corr_helper import compute_offpolicy_metrics
from verl.utils.debug.metrics import calculate_debug_metrics

sys.path.append(str(Path(__file__).parents[1] / "tests"))
from test_parity_bugs import BUGS, captures, judge

# metric: the value of a perfect match
CLEAN = {
    "training/rollout_probs_diff_max": 0.0,
    "training/rollout_probs_diff_mean": 0.0,
    "training/rollout_probs_diff_std": 0.0,
    "training/rollout_actor_probs_pearson_corr": 1.0,
    "training/rollout_logprobs_diff_max": 0.0,
    "training/rollout_logprobs_diff_mean": 0.0,
    "kl": 0.0,
    "k3_kl": 0.0,
    "ppl_ratio": 1.0,
    "chi2_token": 0.0,
}


def padded(rows):
    """verl fills missing scores and the rest of a row with zeros."""
    wide = max(map(len, rows))
    return torch.tensor([[x or 0 for x in row] + [0] * (wide - len(row)) for row in rows])


def metrics(a, c, responses, mask):
    a, c, mask = padded(a).float(), padded(c).float(), padded(mask).long()
    tensors = {"rollout_log_probs": a, "old_log_probs": c, "response_mask": mask}
    batch = DataProto.from_dict(tensors={**tensors, "responses": padded(responses).long()})
    found = {**calculate_debug_metrics(batch), **compute_offpolicy_metrics(c, a, mask)}
    return {name: abs(found[name] - best) for name, best in CLEAN.items()}


def compare(faulty, sound, trusted, verdicts):
    """How many of each kind every metric calls. None stands for a batch verl cannot read."""
    limit = {name: 1.5 * max(m[name] for m in trusted if m) for name in CLEAN}
    calls = {
        name: [
            [m is None or not m[name] <= limit[name] for m in group] for group in (faulty, sound)
        ]
        for name in CLEAN
    }
    calls["any verl metric"] = [
        [any(row) for row in zip(*(both[i] for both in calls.values()), strict=True)]
        for i in (0, 1)
    ]
    calls["parity.check"] = [[v == "FAIL" for v in group] for group in verdicts]
    for name, (caught, alarms) in calls.items():
        print(f"{name:45s} {sum(caught)}/{len(faulty)} faults, {sum(alarms)}/{len(sound)} false")
    found = {name: {"caught": sum(both[0]), "false": sum(both[1])} for name, both in calls.items()}
    return {"faults": len(faulty), "healthy": len(sound), "metrics": found}, calls


def injected(out):
    runs = json.loads((out / "runs.json").read_text())
    rows = json.loads((out / "measured.json").read_text())["cases"]
    seen = [
        metrics(g["a"], g["c"], g["responses"], [[1] * len(r) for r in g["responses"]])
        for g in runs
    ]
    faulty = [i for i, row in enumerate(rows) if row["side"] in ("engine", "trainer")]
    sound = [i for i, row in enumerate(rows) if row["side"] == "none" and i >= 4]
    groups = [[seen[i] for i in group] for group in (faulty, sound)]
    return compare(*groups, seen[:4], [[rows[i]["status"] for i in g] for g in (faulty, sound)])[0]


def real():
    def read(row):
        columns = [row[k] for k in ("rollout_log_probs", "old_log_probs", "responses")]
        mask = row["response_mask"]
        if None in columns or any([*map(len, x)] != [*map(len, mask)] for x in columns):
            return None  # rows of other lengths, which a trainer may or may not notice
        return metrics(*columns, mask)

    sides = ("before", "after")
    labels = {(b, side): BUGS[b]["expect"][i] for b in BUGS for i, side in enumerate(sides)}
    names = [[q for q, label in labels.items() if label == kind] for kind in ("FAIL", "PASS")]
    groups = [[read(captures()[q]) for q in group] for group in names]
    verdicts = [[judge(captures()[q], declared=True).status for q in group] for group in names]
    found, calls = compare(*groups, groups[1], verdicts)
    for name in ("any verl metric", "parity.check"):
        missed = [q[0] for q, hit in zip(names[0], calls[name][0], strict=True) if not hit]
        found["metrics"][name]["missed"] = missed
        print(name, "misses", *missed)
    return found


def main(out):
    record = {"injected": injected(out), "real": real()}
    (out / "alerts.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
