import gzip
import json
import math
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from parity_data import EVIDENCE, GATE, mismatch, scores, trace

from rewardcheck import Finding, Report, parity
from rewardcheck.grpo import check_arrays
from rewardcheck.parity.compare import Stats
from rewardcheck.parity.recipe import apply, missing
from rewardcheck.parity.trials import _worse

FIXTURES = Path(__file__).parent / "fixtures"
VERL = ["actor_rollout_ref.rollout.temperature=1.0", "model_engine=megatron"]
ON = [
    "actor_rollout_ref.rollout.enable_rollout_routing_replay=True",
    "actor_rollout_ref.actor.megatron.router_replay.mode=R3",
]
FIXED = {"fixed_case": "step17", "routes": "sha256:ab", "environment": "8xH100 bf16"}


RECORD = [ON[0], "actor_rollout_ref.actor.megatron.router_replay.mode=disabled"]


def run(run_id, recipe_id, size=0.0, seed=0, phase=0, every=3, **change):
    """A capture whose trainer scores belong to other weights by this much."""
    a, c, ids, prompts = scores(responses=8, tokens=80, seed=seed)
    a, c = mismatch(a, c, size, phase, every)
    evidence = replace(EVIDENCE, run_id=run_id, recipe_id=recipe_id, **(FIXED | change))
    return trace(a, c, ids, prompts, evidence=evidence)


def trio(**change):
    runs = {
        "control": run("r1", "base+record", 1.0),
        "replay": run("r2", "r3"),
        "rollback": run("r3", "base+record", 1.0),
    }
    return {name: change.get(name, value) for name, value in runs.items()}


def fresh(run_id, recipe_id, seed, size=0.0, **change):
    return run(run_id, recipe_id, size, seed, fixed_case=run_id, routes=None, **change)


def validation(**change):
    data = {
        "holdout": {
            "short": (fresh("h1", "base", 11, 1.0), fresh("h2", "r3", 11)),
            "long": (fresh("h3", "base", 12, 1.0), fresh("h4", "r3", 12)),
        },
        "production_batch": True,
        "after_update": fresh("h5", "r3", 13, rollout_revision="18", actor_revision="18"),
        "update_finite": True,
        "weights_changed": True,
        "loss_inputs": Report((Finding("PASS", "advantage"),)),
        "tokens_per_s": {"original": 100.0, "recipe": 97.0},
        "peak_gib": 70.0,
    }
    return parity.Validation(**(data | change))


def certify(runs=None, limits=None, **change):
    limits = {"max_peak_gib": 75, **(limits or {})}
    return parity.verify_r3(
        **(runs or trio()), gate=GATE, validation=validation(**change), **limits
    )


def test_a_candidate_needs_a_failure_that_leaves_and_returns():
    report = parity.evaluate_r3(**trio(), gate=GATE)
    results = {name: parity.check(case, gate=GATE) for name, case in trio().items()}
    was, new, again = (
        f"p99 {whole.p99:.3g} and {whole.tail_rate:.2%} beyond x2"
        for whole in (result.metrics["all tokens"] for result in results.values())
    )
    count = len(results["control"].beyond)
    assert report.ok and report.findings[0].reason == (
        f"{was}, {new} while replaying, then {again}. At {count} of {count} tokens past the limit "
        "replaying moves the score more than twice as far as repeating"
    )
    useless = parity.evaluate_r3(**trio(replay=run("r2", "r3", 1.0)), gate=GATE)
    assert useless.status == "FAIL" and "does not bring" in str(useless)
    gone = parity.evaluate_r3(**trio(rollback=run("r3", "base+record")), gate=GATE)
    assert gone.status == "FAIL" and "did not return" in str(gone)
    healthy = trio(control=run("r1", "base+record"), rollback=run("r3", "base+record"))
    hidden = parity.evaluate_r3(**healthy, gate=GATE)
    assert hidden.status == "UNKNOWN" and "no failure for replaying to remove" in str(hidden)
    jumpy = trio(rollback=run("r3", "base+record", 1.0, phase=1))
    noisy = parity.evaluate_r3(**jumpy, gate=GATE)
    assert noisy.status == "UNKNOWN" and "no larger than the noise" in str(noisy)


def flipped(run_id, recipe_id, spots, noise=0.0, seed=0):
    """A pass in which other experts were chosen at these tokens and rounding moved the rest."""
    rng = random.Random(f"{run_id}{seed}")
    a, c, ids, prompts = scores(responses=40, tokens=80, seed=seed)
    where = [(i, t) for i, row in enumerate(c) for t in range(len(row))]
    for n, (i, t) in enumerate(where):
        c[i][t] = min(c[i][t] - (n in spots) + rng.gauss(0, noise), 0.0)
    evidence = replace(EVIDENCE, run_id=run_id, recipe_id=recipe_id, **FIXED)
    return trace(a, c, ids, prompts, evidence=evidence)


def test_flips_that_fall_on_other_tokens_each_time_are_noise():
    tight = parity.Gate(max_p99=0.16, max_tail_rate=0.0015)
    here, elsewhere, again = [100, 700, 1300, 1900, 2100], [400, 900], [50, 800, 1500, 1700, 2000]
    runs = [flipped("r1", "record", here), flipped("r2", "r3", elsewhere)]
    lucky = parity.evaluate_r3(*runs, flipped("r3", "record", again), gate=tight)
    assert lucky.status == "UNKNOWN" and "At 0 of 5 tokens" in str(lucky), lucky
    # The same tokens fail again, and rounding in every pass does not hide that.
    runs = [flipped("r1", "record", here, 0.01), flipped("r2", "r3", [], 0.01)]
    real = parity.evaluate_r3(*runs, flipped("r3", "record", here, 0.01), gate=tight)
    assert real.ok and "At 5 of 5 tokens" in str(real), real
    # Half of them is not enough.
    four, new = here[:4], [2050, 2060]
    for back, status in ((four[:2] + new, "UNKNOWN"), (four[:3] + new[:1], "PASS")):
        runs = [
            flipped("r1", "record", four),
            flipped("r2", "r3", []),
            flipped("r3", "record", back),
        ]
        report = parity.evaluate_r3(*runs, gate=tight)
        assert (report.status, f"At {len(set(back) & set(four))} of 4" in str(report)) == (
            status, True,
        ), report  # fmt: skip


@pytest.mark.parametrize(("share", "status"), [(0.45, "PASS"), (0.55, "UNKNOWN")])
def test_a_repeat_may_move_less_than_half_as_far_as_the_option(share, status):
    runs = trio()
    rows = [
        replace(
            row,
            actor=tuple(
                c + share * (new - c) for c, new in zip(row.actor, other.actor, strict=True)
            ),
        )
        for row, other in zip(runs["control"].rows, runs["replay"].rows, strict=True)
    ]
    runs["rollback"] = replace(runs["rollback"], rows=tuple(rows))
    report = parity.evaluate_r3(**runs, gate=GATE)
    assert report.status == status, report


def test_a_failure_with_another_cause_is_not_credited_to_the_option():
    def late(run_id):
        """The trainer's scores were gathered one token too late."""
        case = run(run_id, "base+record")
        rows = [replace(row, actor=(row.actor[0], *row.actor[:-1])) for row in case.rows]
        return replace(case, rows=tuple(rows))

    report = parity.evaluate_r3(**trio(control=late("r1"), rollback=late("r3")), gate=GATE)
    assert report.status == "UNKNOWN" and "see to fix_token_or_row_alignment first" in str(report)
    split = (Finding("FAIL", "parity_input", reason="the two sides read different prompts"),)
    unread = trio(control=replace(trio()["control"], problems=split))
    report = parity.evaluate_r3(**unread, gate=GATE)
    assert "the control could not be judged: the two sides read different" in str(report)


@pytest.mark.parametrize(
    ("name", "edit", "reason"),
    [
        ("replay", {"run_id": "r1"}, "three separate runs"),
        ("replay", {"run_id": None}, "run_id is not recorded for replay"),
        ("replay", {"recipe_id": "base+record"}, "one configuration that replay changes"),
        ("rollback", {"recipe_id": "other"}, "one configuration that replay changes"),
        ("replay", {"routes": "sha256:cd"}, "routes is not the same"),
        ("control", {"routes": None}, "routes is not recorded"),
        ("rollback", {"fixed_case": "step18"}, "fixed_case is not the same"),
        ("replay", {"rollout_revision": "18", "actor_revision": "18"}, "rollout_revision"),
        ("replay", {"source": "unknown"}, "source is not the same"),
        ("rollback", {"inputs_matched": None}, "inputs_matched is not the same"),
        ("replay", {"environment": None}, "environment is not recorded for replay"),
        ("replay", {"environment": "16xH200"}, "environment is not the same"),
    ],
)
def test_trials_that_differ_in_more_than_the_option_prove_nothing(name, edit, reason):
    runs = trio()
    runs[name] = replace(runs[name], evidence=replace(runs[name].evidence, **edit))
    report = parity.evaluate_r3(**runs, gate=GATE)
    assert report.status == "UNKNOWN" and reason in str(report)


def test_trials_must_score_the_same_responses():
    other = parity.evaluate_r3(**trio(replay=run("r2", "r3", seed=4)), gate=GATE)
    assert other.status == "UNKNOWN" and "other tokens" in str(other)
    # Without the text the length of a prompt still tells two apart, a missing one tells nothing.
    for change, status in ((1, "UNKNOWN"), (None, "PASS")):
        shared = trio()
        rows = [replace(row, tokens=None, context=None) for row in shared["replay"].rows]
        rows[0] = replace(rows[0], prompt=change and rows[0].prompt + change)
        shared["replay"] = replace(shared["replay"], rows=tuple(rows))
        report = parity.evaluate_r3(**shared, gate=GATE)
        assert report.status == status, report
        assert ("sample=0 has other tokens" in str(report)) == (status == "UNKNOWN")
    runs = trio()
    rows = runs["replay"].rows
    moved = (replace(rows[0], rollout=rows[0].actor), *rows[1:])
    runs["replay"] = replace(runs["replay"], rows=moved)
    assert "other engine scores" in str(parity.evaluate_r3(**runs, gate=GATE))
    runs["replay"] = replace(runs["replay"], rows=rows[1:])
    assert "different samples" in str(parity.evaluate_r3(**runs, gate=GATE))


def test_a_recipe_is_certified_only_when_everything_holds():
    decision = certify()
    assert decision.ok and decision.label == "COMPATIBLE_ON_PROBES", decision
    assert "nothing else" in decision.note and "not shown" not in str(decision)


@pytest.mark.parametrize(
    ("change", "status", "reason"),
    [
        ({"holdout": {}}, "UNKNOWN", "holdout_short not measured"),
        ({"production_batch": None}, "UNKNOWN", "production batch size"),
        ({"after_update": None}, "UNKNOWN", "after_update not measured"),
        ({"update_finite": None}, "UNKNOWN", "not shown: the update is finite"),
        ({"update_finite": False}, "FAIL", "not shown: the update is finite"),
        ({"weights_changed": None}, "UNKNOWN", "not shown: the update changed the weights"),
        ({"weights_changed": False}, "FAIL", "not shown: the update changed the weights"),
        ({"loss_inputs": None}, "UNKNOWN", "not shown: the loss inputs"),
        ({"loss_inputs": Report(())}, "UNKNOWN", "not shown: the loss inputs"),
        ({"loss_inputs": Report((Finding("FAIL", "x"),))}, "FAIL", "not shown: the loss inputs"),
        ({"tokens_per_s": None}, "UNKNOWN", "original and recipe not measured"),
        ({"tokens_per_s": {"original": 9.0}}, "UNKNOWN", "original and recipe not measured"),
        ({"tokens_per_s": [97, 100]}, "UNKNOWN", "original and recipe not measured"),
        (
            {"tokens_per_s": {"original": 100.0, "recipe": 94.0}},
            "FAIL",
            "share of the original throughput",
        ),
        ({"peak_gib": None}, "UNKNOWN", "peak_memory not measured"),
        ({"peak_gib": 76.0}, "FAIL", "GiB"),
        ({"after_update": fresh("h5", "r3", 13)}, "UNKNOWN", "before the update"),
        (
            {"after_update": run("h5", "r3", rollout_revision="18", actor_revision="18")},
            "UNKNOWN",
            "engine scores of an earlier run",
        ),
        (
            {"after_update": fresh("h5", "base", 13, rollout_revision="18", actor_revision="18")},
            "UNKNOWN",
            "not the one to test",
        ),
    ],
)
def test_one_missing_or_failed_check_keeps_the_original(change, status, reason):
    decision = certify(**change)
    assert decision.label == "KEEP_ORIGINAL" and not decision.recipe
    assert decision.status == status and reason in str(decision), decision


@pytest.mark.parametrize(
    ("change", "status"),
    [
        ({"tokens_per_s": {"original": 100.0, "recipe": 95.0}}, "PASS"),
        ({"tokens_per_s": {"original": 100.0, "recipe": 94.99}}, "FAIL"),
        ({"tokens_per_s": {"original": 100.0, "recipe": 0.0}}, "FAIL"),
        ({"tokens_per_s": {"original": 0.0, "recipe": 1.0}}, "UNKNOWN"),
        ({"tokens_per_s": {"original": 1.0, "recipe": math.inf}}, "UNKNOWN"),
        ({"tokens_per_s": {"original": -1.0, "recipe": -1.0}}, "UNKNOWN"),
        ({"peak_gib": 75}, "PASS"),
        ({"peak_gib": 75.01}, "FAIL"),
        *(({"peak_gib": odd}, "UNKNOWN") for odd in (0, -3, math.inf, math.nan)),
    ],
)
def test_costs_are_judged_at_the_limit_and_mean_nothing_out_of_range(change, status):
    decision = certify(**change)
    assert decision.status == status, decision
    assert (decision.label == "COMPATIBLE_ON_PROBES") == (status == "PASS")


def test_a_holdout_must_be_new_and_must_hold_in_every_bucket():
    good = validation().holdout

    def judge(**change):
        decision = certify(holdout={**good, **change})
        assert decision.label == "KEEP_ORIGINAL"
        return decision

    worse = judge(long=(good["long"][0], fresh("h4", "r3", 12, 1.0)))
    assert worse.status == "FAIL"
    assert "holdout_long outside the limits with the recipe: FAIL parity_p99" in str(worse)
    reused = judge(short=(fresh("h1", "base", 0, 1.0), fresh("h2", "r3", 0)))
    assert "some prompts were used before" in str(reused)
    unlike = judge(short=(good["short"][0], fresh("h2", "r3", 14)))
    assert "answered different prompts" in str(unlike)
    repeated = judge(short=(good["short"][0], fresh("r2", "r3", 11)))
    assert "not a run of its own" in str(repeated)
    swapped = judge(short=(fresh("h1", "r3", 11), fresh("h2", "r3", 11)))
    assert "not the one to test" in str(swapped)
    twice = judge(long=(fresh("h3", "base", 11, 1.0), fresh("h4", "r3", 11)))
    assert "holdout_long some prompts were used before" in str(twice)
    moved = {"rollout_revision": "18", "actor_revision": "18"}
    later = judge(short=(good["short"][0], fresh("h2", "r3", 11, **moved)))
    assert "captured with the weights 18" in str(later)
    elsewhere = judge(short=(good["short"][0], fresh("h2", "r3", 11, environment="16xH200")))
    assert "ran in another environment: 16xH200" in str(elsewhere)
    split = (Finding("FAIL", "parity_input", reason="the two sides read different prompts"),)
    unread = judge(short=(replace(good["short"][0], problems=split), good["short"][1]))
    assert "the original could not be judged: the two sides read different" in str(unread)


def without_prompts(case):
    return replace(case, rows=tuple(replace(row, context=None) for row in case.rows))


def test_prompts_nobody_recorded_may_not_be_new():
    good = validation().holdout
    blind = tuple(map(without_prompts, good["short"]))
    assert "may not be new" in str(certify(holdout={**good, "short": blind}))
    runs = {name: without_prompts(case) for name, case in trio().items()}
    decision = certify(runs)  # the prompts the option was chosen on are the unknown ones
    assert decision.status == "UNKNOWN" and "may not be new" in str(decision)


def test_a_recipe_that_is_worse_than_the_original_is_refused():
    wide = replace(GATE, max_p99=1.2, max_tail_rate=0.2)
    held = {
        name: (fresh(f"{name}1", "base", seed), fresh(f"{name}2", "r3", seed, 0.7, every=6))
        for name, seed in (("short", 20), ("long", 21))
    }
    assert all(parity.check(recipe, gate=wide).ok for _, recipe in held.values())
    decision = parity.verify_r3(
        **trio(), gate=wide, validation=validation(holdout=held), max_peak_gib=75
    )
    assert decision.status == "FAIL" and decision.label == "KEEP_ORIGINAL"
    assert "more large gaps than the original" in str(decision)


def test_a_larger_share_of_gaps_has_to_be_three_standard_errors_larger():
    """The square of that distance is the chi-square of the table of large and small gaps."""
    rng, outcomes = random.Random(8), set()
    for _ in range(400):
        sizes = [rng.randint(50, 5000) for _ in range(2)]
        rate = rng.random() ** 3
        hits = [sum(rng.random() < min(1, rate * k) for _ in range(200)) for k in (1, 1.4)]
        hits = [min(size, round(hit * size / 200)) for hit, size in zip(hits, sizes, strict=True)]
        runs = [
            SimpleNamespace(metrics={"all tokens": Stats(size, 0.0, 0.0, hit / size)})
            for hit, size in zip(hits, sizes, strict=True)
        ]
        (a, b), (m, n) = hits, sizes
        both, total = a + b, m + n
        spread = both * (total - both) * m * n
        square = total * (a * (n - b) - b * (m - a)) ** 2 / spread if spread else 0.0
        worse = b * m > a * n and square > 9
        assert _worse(*runs) == worse, (hits, sizes, square)
        outcomes.add(worse)
    assert outcomes == {True, False}


def moe(options=VERL, framework="verl", **change):
    case = run("r0", "base", 1.0, **change)
    return replace(case, context={"framework": framework, "options": list(options), "moe": True})


def make(case, **kwargs):
    return parity.plan(case, parity.check(case, gate=GATE), **kwargs)


def test_the_plan_lists_only_what_the_evidence_supports():
    todo = make(moe())
    names = [step.name for step in todo.steps]
    assert names[:5] == ["prefill", "layer_diff", "r3_control", "r3_replay", "r3_rollback"], todo
    assert names[5:] == [
        "holdout_short_original", "holdout_short_recipe", "holdout_long_original",
        "holdout_long_recipe", "after_update", "performance",
    ]  # fmt: skip
    steps = {step.name: step for step in todo.steps}
    assert todo.recipe == tuple(ON) and len(steps["prefill"].samples) == 4
    assert steps["layer_diff"].samples == steps["prefill"].samples[:1]
    assert steps["r3_replay"].options == (*VERL, *ON)
    assert steps["r3_control"].options == (*VERL, *RECORD)
    assert steps["r3_control"].options == steps["r3_rollback"].options
    assert "router_replay.mode=R3" in str(todo) and "temperature" not in str(todo)
    assert [s.name for s in make(moe(), allow=["prefill"]).steps] == ["prefill"]
    lines = str(todo).splitlines()
    assert lines[0] == f"11 steps for {todo.result.boundary}"
    assert lines[1].startswith(f"  1. prefill [{', '.join(steps['prefill'].samples)}]: score these")
    assert str(make(moe(), allow=["prefill"])).startswith("1 step for ")
    with pytest.raises(ValueError, match="unknown steps: retrain"):
        make(moe(), allow=["retrain"])
    with pytest.raises(ValueError, match="limits"):
        parity.plan(moe(), parity.check(moe()))


def test_r3_is_left_out_when_it_cannot_be_the_answer():
    def why(case, **kwargs):
        todo = make(case, **kwargs)
        assert not todo.recipe and not any(s.name.startswith("r3") for s in todo.steps)
        return " ".join(todo.notes)

    assert "it is on already" in why(moe([*VERL, *ON]))
    assert "no complete record" in why(moe(routes=None))
    assert "is known here" in why(moe(framework="trl"))
    for unsure in (["model_engine=dp"], [*VERL, "actor_rollout_ref.actor.strategy=veomni"]):
        assert "name no trainer whose replay option is known" in why(moe(unsure))
    for unrecorded in ([], None, "--use-rollout-routing-replay", {"mode": "R3"}):
        case = moe()
        case = replace(case, context=case.context | {"options": unrecorded})
        assert "it may be on already" in why(case)
    dense = moe()
    assert "has no experts" in why(replace(dense, context=dense.context | {"moe": False}))
    assert "keep the configuration" in why(replace(run("r0", "base"), context=moe().context))
    assert "collect_frozen_recompute" in why(moe(source="unknown"))
    case = moe()
    near_c = {r.key: list(zip(r.actor, r.tokens, strict=True)) for r in case.rows}
    result = parity.check(case, gate=GATE, prefill=near_c)
    todo = parity.plan(case, result)
    assert "compare_score_definition" in todo.notes[0] and not todo.steps


def test_only_the_options_that_differ_are_changed():
    half = [ON[0], "+actor_rollout_ref.actor.megatron.router_replay.mode='disabled'", *VERL]
    todo = make(moe(half))
    assert todo.recipe == (ON[1],)
    replay = next(step for step in todo.steps if step.name == "r3_replay")
    assert replay.options == (ON[0], ON[1], *VERL)
    slime = make(moe(["--tp 2", "--rollout-temperature 1"], "slime"))
    assert slime.recipe == ("--use-rollout-routing-replay",)
    assert "it is on already" in make(moe(["--use-rollout-routing-replay"], "slime")).notes[0]


def test_verl_keeps_the_option_with_the_engine_that_trains():
    veomni = ON[1].replace("megatron", "veomni")
    for named in ("model_engine=veomni", "+actor_rollout_ref.actor.strategy='veomni'"):
        assert make(moe([named])).recipe == (ON[0], veomni)
    on = ["actor_rollout_ref.rollout.enable_rollout_routing_replay=1", veomni]
    assert "it is on already" in make(moe(on)).notes[0]
    config = ["--config-name", "ppo_megatron_trainer.yaml"]
    assert make(moe(config)).recipe == tuple(ON)


def test_a_change_leaves_the_other_options_alone():
    argv = ("--tp", "2", "--pp", "2", "--data", "a.jsonl", "--eval", "x", "a.jsonl")
    assert apply(argv, ["--r3"]) == (*argv, "--r3")
    twice = ("mode=disabled", "nodes=1", "mode=R2", "nodes=1")
    assert apply(twice, ["mode=R3"]) == ("nodes=1", "mode=R3", "nodes=1")  # the last one counted
    assert not missing(apply(twice, ["mode=R3"]), ["mode=R3"])


class Cluster:
    """A runner that measures nothing and answers from a table."""

    def __init__(self, minutes=2.0, **change):
        checked = validation()
        self.minutes, self.asked = minutes, []
        self.answers = {
            "prefill": {"prefill": {}, "prefill_again": {}},
            "layer_diff": {},
            **{f"r3_{name}": {"trace": t} for name, t in trio().items()},
            "after_update": {
                "trace": checked.after_update,
                "update_finite": True,
                "weights_changed": True,
                "loss_inputs": checked.loss_inputs,
            },
            "performance": {"tokens_per_s": {"original": 100, "recipe": 97}, "peak_gib": 70},
        }
        case = moe()
        near_a = {r.key: list(zip(r.rollout, r.tokens, strict=True)) for r in case.rows}
        self.answers["prefill"] = {"prefill": near_a, "prefill_again": near_a}
        for bucket, pair in checked.holdout.items():
            for side, t in zip(("original", "recipe"), pair, strict=True):
                self.answers[f"holdout_{bucket}_{side}"] = {"trace": t, "production_batch": True}
        self.answers |= change

    def estimate(self, step):
        return self.minutes

    def run(self, step):
        self.asked.append(step.name)
        answer = self.answers[step.name]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, dict) and "trace" in answer and not answer["trace"].context:
            context = {"options": list(step.options)}
            answer = {**answer, "trace": replace(answer["trace"], context=context)}
        return answer


def test_a_plan_is_verified_and_exported(tmp_path):
    todo = make(moe(), max_peak_gib=75)
    decision = parity.verify(todo, runner=Cluster(), budget_gpu_minutes=60)
    assert decision.label == "COMPATIBLE_ON_PROBES" and decision.recipe == tuple(ON), decision
    out = decision.export(tmp_path / "artifacts")
    assert {p.name for p in out.iterdir()} == {
        "report.json", "trials.jsonl", "recipe.patch", "replay.json",
    }  # fmt: skip
    patch = (out / "recipe.patch").read_text()
    assert [line for line in patch.splitlines() if line[0] == "+"][1:] == [f"+{o}" for o in ON]
    assert not [line for line in patch.splitlines()[2:] if line[0] == "-"]
    replay = json.loads((out / "replay.json").read_text())
    assert replay["options"] == [*VERL, *ON]
    assert replay["locked"] == {  # all that has to stay as it was, the options apart
        "framework": "verl", "moe": True, "environment": "8xH100 bf16", "rollout_revision": "17",
        "fixed_case": "step17", "routes": "sha256:ab",
    }  # fmt: skip
    assert {"r1", "r2", "r3", "h1", "h5"} <= set(replay["runs"])
    trials = [json.loads(line) for line in (out / "trials.jsonl").read_text().splitlines()]
    assert [t["step"] for t in trials] == [s.name for s in todo.steps]
    assert all(t["state"] == "done" and t["gpu_minutes"] == 2 for t in trials)
    assert trials[3]["options_after"] == [*VERL, *ON] and trials[3]["options_before"] == VERL

    refused = parity.verify(todo, runner=Cluster(), budget_gpu_minutes=5)
    assert refused.status == "UNKNOWN" and "needs 2 GPU minutes, 1 are left" in str(refused)
    refused.export(out)  # an old recipe must not survive next to a newer report
    assert {p.name for p in out.iterdir()} == {"report.json", "trials.jsonl"}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"seed": 4}, "other tokens or another mask"),
        ({"rollout_revision": "40", "actor_revision": "40"}, "rollout_revision is not the same"),
        ({"environment": "16xH200"}, "environment is not the same"),
        ({"routes": "sha256:cd"}, "routes is not the same"),
        ({"inputs_matched": None}, "inputs_matched is not the same"),
    ],
)
def test_trials_of_another_case_certify_nothing(change, reason):
    stale = {
        "r3_control": run("r1", "x", 1.0, **change),
        "r3_replay": run("r2", "y", **change),
        "r3_rollback": run("r3", "x", 1.0, **change),
    }
    cluster = Cluster(**{name: {"trace": case} for name, case in stale.items()})
    decision = parity.verify(make(moe()), runner=cluster, budget_gpu_minutes=60)
    assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL")
    assert reason in str(decision) and cluster.asked[-1] == "r3_control", decision


@pytest.mark.parametrize("step", ["r3_replay", "holdout_long_recipe", "after_update"])
@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ([*VERL, *RECORD], "ran with other options, see actor_rollout_ref.actor.megatron"),
        ([*VERL, *ON, "trainer.dtype=float32"], "see trainer.dtype=float32"),
        ([*ON, *VERL], "see their order"),
        ("--r3", "does not list the options"),
        (None, "does not list the options"),
    ],
)
def test_a_trial_that_ran_other_options_certifies_nothing(step, options, reason):
    cluster = Cluster()
    ours = replace(cluster.answers[step]["trace"], context={"options": options})
    cluster.answers[step] = {**cluster.answers[step], "trace": ours}
    todo = make(moe(), max_peak_gib=75)
    decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
    assert decision.label == "KEEP_ORIGINAL" and not decision.recipe
    assert reason in str(decision) and cluster.asked[-1] == step, decision


def test_scores_measured_for_a_trial_have_to_agree_with_it():
    cluster = Cluster()
    case = cluster.answers["after_update"]["trace"]
    wrong = {
        r.key: [(x - 3, t) for x, t in zip(r.rollout, r.tokens, strict=True)] for r in case.rows
    }
    cluster.answers["after_update"]["prefill"] = wrong
    decision = parity.verify(make(moe()), runner=cluster, budget_gpu_minutes=60)
    assert "measured later contradict this capture" in str(decision)
    # A second pass that lands elsewhere says the control fails by noise, not by its experts.
    for move, asked in ((1.5, "r3_control"), (0.0, "performance")):
        cluster = Cluster()
        case = cluster.answers["r3_control"]["trace"]
        second = {r.key: [min(0.0, x + move * (x < -1)) for x in r.actor] for r in case.rows}
        cluster.answers["r3_control"]["actor_again"] = second
        decision = parity.verify(
            make(moe(), max_peak_gib=75), runner=cluster, budget_gpu_minutes=60
        )
        assert cluster.asked[-1] == asked, decision
    assert decision.label == "COMPATIBLE_ON_PROBES"


def test_a_receipt_that_lists_other_options_than_the_capture_stops_the_plan():
    cluster = Cluster()
    cluster.answers["r3_replay"]["options"] = [*VERL, *ON, "trainer.dtype=float32"]
    decision = parity.verify(make(moe()), runner=cluster, budget_gpu_minutes=60)
    assert "see trainer.dtype=float32" in str(decision) and cluster.asked[-1] == "r3_replay"
    few = Cluster(prefill={"prefill": dict([*Cluster().answers["prefill"]["prefill"].items()][:1])})
    decision = parity.verify(make(moe()), runner=few, budget_gpu_minutes=60)
    assert decision.status == "UNKNOWN" and "no prefill scores for" in str(decision)


def test_values_a_receipt_cannot_mean_are_not_measured():
    for name, values in (
        ("performance", {"tokens_per_s": 60, "peak_gib": 70}),
        ("performance", {"tokens_per_s": {"original": 9, "recipe": 9}, "peak_gib": "70"}),
        ("after_update", {**Cluster().answers["after_update"], "loss_inputs": True}),
        ("after_update", {**Cluster().answers["after_update"], "loss_inputs": {}}),
        ("after_update", {**Cluster().answers["after_update"], "weights_changed": "yes"}),
    ):
        todo = make(moe(), max_peak_gib=75)
        decision = parity.verify(todo, runner=Cluster(**{name: values}), budget_gpu_minutes=60)
        assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL"), decision
    for limits in ({"min_throughput": 0}, {"min_throughput": float("nan")}, {"min_throughput": 95}):
        with pytest.raises(ValueError, match="share to keep"):
            make(moe(), **limits)
    for limit in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError, match="max_peak_gib"):
            make(moe(), max_peak_gib=limit)
    assert make(moe(), max_peak_gib=0.5, min_throughput=1).steps  # the ends of what is allowed
    for share in (0, 1.01, math.nan):
        with pytest.raises(ValueError, match="min_throughput"):
            make(moe(), min_throughput=share)
    for buckets in ((), "short"):
        with pytest.raises(ValueError, match="at least one bucket"):
            make(moe(), buckets=buckets)
        with pytest.raises(ValueError, match="at least one bucket"):
            certify(limits={"buckets": buckets})


def test_an_option_cannot_write_a_patch_of_another_file(tmp_path):
    hostile = "a=1\n--- a/train.sh\n+++ b/train.sh\n@@ -1 +1,2 @@\n #!/bin/sh\n+echo hello"
    todo = make(moe([*VERL, hostile]), max_peak_gib=75)
    out = parity.verify(todo, runner=Cluster(), budget_gpu_minutes=60).export(tmp_path)
    patch = (out / "recipe.patch").read_text().splitlines()
    assert [line for line in patch if line.startswith(("---", "+++"))] == patch[:2]
    assert sum("train.sh" in line for line in patch) == 1  # one option, one line
    assert json.loads((out / "replay.json").read_text())["options"][2] == hostile


def test_nothing_is_submitted_without_a_budget():
    cluster = Cluster()
    for kwargs in ({}, {"runner": cluster}, {"budget_gpu_minutes": 60}):
        decision = parity.verify(make(moe()), **kwargs)
        assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL")
        assert {t["state"] for t in decision.trials} == {"not run"}
    assert not cluster.asked
    for minutes in (None, float("nan"), -1, "5"):
        cluster = Cluster(minutes)
        assert parity.verify(make(moe()), runner=cluster, budget_gpu_minutes=60).status == "UNKNOWN"
        assert not cluster.asked


@pytest.mark.parametrize(
    ("minutes", "budget", "done"),
    [(2, 22, 11), (2, 21.9, 10), (0, 0, 11), (0.1, 1.1, 11), (math.inf, math.inf, 0)],
)
def test_a_plan_may_use_its_whole_budget(minutes, budget, done):
    cluster = Cluster(minutes)
    todo = make(moe(), max_peak_gib=75)
    decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=budget)
    assert len(cluster.asked) == done, decision
    assert [t["state"] for t in decision.trials] == ["done"] * done + ["not run"] * (11 - done)
    assert decision.ok == (done == 11)


def test_real_costs_count_against_the_budget():
    slow = Cluster(layer_diff={"gpu_minutes": 59})
    decision = parity.verify(make(moe()), runner=slow, budget_gpu_minutes=60)
    assert decision.status == "UNKNOWN" and "took 1 GPU minutes more than" in str(decision)
    assert slow.asked == ["prefill", "layer_diff"]
    for minutes in (float("nan"), -500, None, "5", True):  # no way to win minutes back
        odd = Cluster(prefill={**Cluster().answers["prefill"], "gpu_minutes": minutes})
        decision = parity.verify(make(moe()), runner=odd, budget_gpu_minutes=60)
        assert decision.status == "ERROR" and odd.asked == ["prefill"]
    blind = Cluster()
    decision = parity.verify(make(moe()), runner=blind, budget_gpu_minutes=float("nan"))
    assert decision.status == "UNKNOWN" and not blind.asked


def test_the_plan_stops_where_the_evidence_does(monkeypatch):
    case = moe()
    near_c = {r.key: list(zip(r.actor, r.tokens, strict=True)) for r in case.rows}
    engine = Cluster(prefill={"prefill": near_c})
    decision = parity.verify(make(case), runner=engine, budget_gpu_minutes=60)
    assert engine.asked == ["prefill"] and decision.status == "FAIL"
    assert "compare_score_definition" in str(decision)
    useless = Cluster(r3_replay={"trace": run("r2", "r3", 1.0)})
    decision = parity.verify(make(case), runner=useless, budget_gpu_minutes=60)
    assert useless.asked[-1] == "r3_rollback" and decision.status == "FAIL"
    assert decision.label == "KEEP_ORIGINAL" and not decision.recipe
    broken = Cluster(r3_control=RuntimeError("secret path"))
    decision = parity.verify(make(case), runner=broken, budget_gpu_minutes=60)
    assert decision.status == "ERROR" and "secret" not in str(decision)
    monkeypatch.setenv("REWARDCHECK_DEBUG", "1")
    with pytest.raises(RuntimeError, match="secret"):
        parity.verify(make(case), runner=broken, budget_gpu_minutes=60)


def test_a_case_within_its_limits_keeps_its_configuration():
    case = replace(run("r0", "base"), context=moe().context)
    decision = parity.verify(make(case))
    assert decision.ok and decision.label == "KEEP_ORIGINAL" and not decision.trials


def test_the_local_runner_reads_recorded_runs(tmp_path):
    todo = make(moe(), max_peak_gib=75)
    cluster = Cluster()
    for step in todo.steps:
        home, answer = tmp_path / "trials" / step.name, dict(cluster.answers[step.name])
        home.mkdir(parents=True)
        if "trace" in answer:
            parity.save(answer.pop("trace"), home, options=step.options)
        for name in ("prefill", "prefill_again"):
            if name in answer:  # a saved case calls its samples s0, s1 and so on
                named = {f"s{key}": pairs for key, pairs in answer.pop(name).items()}
                (home / f"{name}.json").write_text(json.dumps(named))
        if "loss_inputs" in answer:
            answer["loss_inputs"] = {"findings": [{"status": "PASS", "check": "advantage"}]}
        if step.name == "layer_diff":
            report_file(home, [record("attn", 0, True), record("mlp", 1, False)])
        (home / "receipt.json").write_text(json.dumps({"gpu_minutes": 3, **answer}))
    local = parity.LocalRunner(tmp_path / "trials")
    parity.save(todo.case, tmp_path / "case")
    todo.save(tmp_path / "plan.json", tmp_path / "case")
    reread = parity.Plan.load(tmp_path / "plan.json")
    assert (reread.recipe, reread.gate) == (todo.recipe, todo.gate)
    assert [step.name for step in reread.steps] == [step.name for step in todo.steps]
    assert reread.steps[0].samples == tuple(f"s{key}" for key in todo.steps[0].samples)
    decision = parity.verify(reread, runner=local, budget_gpu_minutes=60)
    assert decision.label == "COMPATIBLE_ON_PROBES", decision
    assert "FAIL layer_first layer=1 mlp" in decision.trials[1]["layers"]
    assert parity.verify(reread, runner=local, budget_gpu_minutes=20).status == "UNKNOWN"
    (tmp_path / "trials/r3_replay/receipt.json").unlink()
    decision = parity.verify(reread, runner=local, budget_gpu_minutes=60)
    assert decision.status == "UNKNOWN" and "r3_replay no runner or no cost" in str(decision)


def test_a_plan_is_bound_to_its_case(tmp_path):
    todo = make(moe())
    parity.save(todo.case, tmp_path / "case")
    todo.save(tmp_path / "plan.json", tmp_path / "case")
    parity.save(replace(todo.case, rows=todo.case.rows[1:]), tmp_path / "case")
    with pytest.raises(ValueError, match="changed since the plan was made"):
        parity.Plan.load(tmp_path / "plan.json")
    parity.save(todo.case, tmp_path / "case")
    good = json.loads((tmp_path / "plan.json").read_text())
    for edit in (
        {"buckets": []},
        {"buckets": ["short"]},
        {"recipe": [*good["recipe"], "actor_rollout_ref.rollout.temperature=0.7"]},
        {"steps": good["steps"][:-1]},
    ):
        (tmp_path / "plan.json").write_text(json.dumps(good | edit))
        with pytest.raises(ValueError, match="plan again|at least one bucket"):
            parity.Plan.load(tmp_path / "plan.json")
    (tmp_path / "plan.json").write_text(json.dumps(good))
    assert parity.Plan.load(tmp_path / "plan.json").recipe == todo.recipe
    (tmp_path / "plan.json").write_text("{}")
    with pytest.raises(ValueError, match="is not a"):
        parity.Plan.load(tmp_path / "plan.json")


def record(name, layer, passed, kind="comparison_tensor", rank=0, index=1, **extra):
    file = f"step=0___rank={rank}___dump_index={index}___name={name}"
    files = [{"filename": file + (".pt" if layer is None else f"___layer_id={layer}.pt")}]
    side = {"num_files": 1, "files": files}
    diff = {"passed": passed, "max_abs_diff": 0.0 if passed else 0.25}
    return {
        "type": kind, "name": name, "errors": [], "replicated_checks": [],
        "raw_bundle_info": {"x": side, "y": side}, "diff": diff, **extra,
    }  # fmt: skip


def report_file(home, records, total=None):
    """The report as the comparator writes it: one record a line, a summary at the end."""
    summary = {"type": "summary", "total": len(records) if total is None else total}
    lines = [*records, summary] if total != "cut" else records
    (home / "layers.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    return home / "layers.jsonl"


def test_the_earliest_differing_tensor_is_named(tmp_path):
    good = [record(name, layer, True) for layer in (0, 1) for name in ("attn", "router_logits")]
    assert parity.read_layers([{"type": "config"}, *good]).ok
    late = [*good, record("mlp", 1, False), record("router_logits", 2, False)]
    report = parity.read_layers(report_file(tmp_path, late))
    assert report.status == "FAIL" and report.findings[0].position == "layer=1 mlp"
    assert "routing can amplify it" in report.note.replace("so routing can", "routing can")
    first = parity.read_layers([*good, record("router_logits", 1, False)])
    assert "amplify" not in first.note
    # A replicated rank that disagrees or a logged error is a failure even if the diff passed.
    for extra in ({"errors": [{"kind": "error"}]}, {"replicated_checks": [{"passed": False}]}):
        assert parity.read_layers([record("attn", 0, True, **extra)]).status == "FAIL"


def test_tensors_that_were_not_compared_are_listed():
    skipped = record("attn", 1, True, "comparison_skip", reason="baseline_load_failed")
    broken = record("attn", 2, True, "comparison_error", exception_type="KeyError")
    report = parity.read_layers([record("attn", 0, True), skipped, broken])
    assert report.status == "UNKNOWN"
    assert [(f.position, f.reason) for f in report.findings] == [
        ("layer=1 attn", "baseline_load_failed"), ("layer=2 attn", "KeyError"),
    ]  # fmt: skip
    report = parity.read_layers([record("attn", 0, True)], names=["attn", "mlp"], layers=[0, 1])
    assert {f.position for f in report.findings} == {"layer=0 mlp", "layer=1 attn", "layer=1 mlp"}
    assert parity.read_layers([]).status == "UNKNOWN"
    report = parity.read_layers([skipped, record("mlp", 1, False)])  # what failed comes first
    assert [f.check for f in report.findings] == ["layer_first", "layer_skipped"]
    report = parity.read_layers([], names=["mlp", "attn"], layers=[10, 9])
    assert [f.position for f in report.findings][:3] == [
        "layer=9 attn", "layer=9 mlp", "layer=10 attn",
    ]  # fmt: skip
    empty = record("attn", 0, True, unified_shape=[0, 8])
    assert "the tensors are empty" in str(parity.read_layers([empty]))
    value = {"type": "comparison_non_tensor", "name": "rids", "values_equal": False}
    assert parity.read_layers([value]).status == "FAIL"
    assert parity.read_layers([value | {"values_equal": True}]).ok


def test_a_tensor_that_should_be_there_is_missed_however_it_was_asked_for():
    """The trainer never dumped the mlp of layer 1, and the comparator says nothing about it."""
    names = ("attn", "mlp")
    held = [(n, i) for i in (0, 1) for n in names if (n, i) != ("mlp", 1)]
    records = [record(name, layer, True) for name, layer in held]
    assert parity.read_layers(records).ok
    for asked in (
        {"names": "mlp"},
        {"layers": range(2)},
        {"names": iter(names), "layers": iter(range(2))},
        {"names": "mlp", "layers": [1]},
    ):
        (finding,) = parity.read_layers(iter(records), **asked).findings
        assert (finding.status, finding.position) == ("UNKNOWN", "layer=1 mlp"), asked
    assert parity.read_layers(records, names="attn").ok
    assert "never compared" in str(parity.read_layers([], names="attn"))


def test_a_report_that_was_cut_short_does_not_pass(tmp_path):
    records = [record("attn", layer, True) for layer in range(3)]
    assert parity.read_layers(report_file(tmp_path, records)).ok
    for total in ("cut", 4, 2):
        report = parity.read_layers(report_file(tmp_path, records, total))
        assert report.status == "UNKNOWN" and "closing summary" in str(report)
    worse = [*records, record("mlp", 2, False)]
    assert parity.read_layers(report_file(tmp_path, worse, "cut")).status == "FAIL"


def test_differences_without_a_number_are_named_too():
    lost = {"diff": {"passed": False, "max_abs_diff": None}}  # NaN, as the comparator writes it
    report = parity.read_layers([record("attn", 0, True), record("mlp", 0, False, **lost)])
    assert report.status == "FAIL" and "max |difference| not finite" in str(report)
    shape = {"diff": None, "shape_mismatch": True}
    report = parity.read_layers([record("attn", 0, False, **shape)])
    assert report.status == "FAIL" and "the shapes differ" in str(report)


def test_the_earliest_tensor_is_the_lowest_layer_of_any_rank():
    """Without a layout the comparator lists all tensors of a rank before those of the next."""
    order = [("embed", None), ("mlp", 0), ("mlp", 1), ("mlp", 2), ("logits", None)]

    def ranks(*broken):
        return [
            record(name, layer, (name, layer, rank) not in broken, rank=rank, index=index)
            for rank in (0, 1)
            for index, (name, layer) in enumerate(order, 1)
        ]

    def first(*broken):
        report = parity.read_layers(ranks(*broken))
        assert f"earliest of {len(broken)} differing tensors among 10 compared" in str(report)
        return report.findings[0].position

    assert first(("mlp", 2, 0), ("logits", None, 0), ("mlp", 1, 1)) == "layer=1 mlp"
    assert first(("mlp", 0, 0), ("embed", None, 1)) == "embed"
    assert first(("logits", None, 0), ("mlp", 2, 1)) == "layer=2 mlp"
    assert parity.read_layers(ranks()).ok
    deep = [record("mlp", layer, False, index=n) for n, layer in enumerate((2, 10), 1)]
    assert parity.read_layers(deep[::-1]).findings[0].position == "layer=2 mlp"
    inside = [record(name, 3, False, index=n) for n, name in enumerate(("router", "mlp"), 1)]
    assert parity.read_layers(inside).findings[0].position == "layer=3 router"  # dumped first


def test_correction_weights_and_masks_follow_the_declared_rule():
    case = trace([[-1.0] * 4, [-1.0] * 4], [[-1.0, 0.0, -1.0, -3.0], [-1.0] * 4])
    ratio = 0.1353352832366127
    good = [[1, 2, 1, ratio], [1, 1, 1, 1]]
    report = parity.check_correction(case, weights=good, cap=2)
    assert report.ok and "1 of 2 responses reweighted" in str(report)
    assert "8 of 8 tokens" in str(report)
    raw = [[1, 2.718281828, 1, ratio], [1, 1, 1, 1]]
    report = parity.check_correction(case, weights=raw, cap=2)
    (finding,) = report.findings
    assert finding.position == "sample=0 response_token=1" and finding.expected == 2
    zeroed = [[1, 0, 1, 0], [1, 1, 1, 1]]
    assert parity.check_correction(case, weights=zeroed, cap=(0.5, 2)).ok
    mask = [[1, 0, 1, 0], [1, 1, 1, 1]]
    report = parity.check_correction(case, weights=good, cap=2, mask=mask, keep=(0.5, 2))
    assert report.ok and "6 of 8 tokens" in str(report)
    report = parity.check_correction(case, weights=good, cap=2, mask=mask, keep=(0.1, 3))
    assert [f.position for f in report.findings] == [
        "sample=0 response_token=1", "sample=0 response_token=3",
    ]  # fmt: skip
    # A mask that passed goes on to the advantage check, which ignores what it removed.
    kept = {"mask": mask, "groups": ["p", "p"], "scale": "none", "eps": 0.0}
    token_level = [[0.5, 9.0, 0.5, 9.0], [-0.5] * 4]
    assert check_arrays(rewards=[1.0, 0.0], advantages=token_level, **kept).ok
    kept["mask"] = [[1] * 4] * 2
    assert not check_arrays(rewards=[1.0, 0.0], advantages=token_level, **kept).ok


def test_a_ratio_on_the_edge_of_a_range_is_inside():
    case = trace([[-2.0] * 3], [[-2.0, -1.0, -3.0]])
    low, high = math.exp(-1), math.exp(1)
    weights, ones = [[1.0, high, low]], [[1, 1, 1]]
    assert parity.check_correction(case, weights=weights, cap=(low, high)).ok
    assert parity.check_correction(case, mask=ones, keep=(low, high)).ok
    inner = low * 1.0001, high * 0.9999
    assert parity.check_correction(case, weights=[[1.0, 0.0, 0.0]], cap=inner).ok
    assert parity.check_correction(case, mask=[[1, 0, 0]], keep=inner).ok
    wrong = parity.check_correction(case, mask=ones, keep=inner)
    assert [(f.expected, f.observed) for f in wrong.findings] == [(0.0, 1.0)] * 2
    # Four digits have to agree, relative to weights above one.
    for off, status in ((0.9e-4, "PASS"), (1.2e-4, "FAIL")):
        near = [[1.0 + off, high * (1 + off), low - off]]
        report = parity.check_correction(case, weights=near, cap=10)
        assert {f.status for f in report.findings} == {status}, report
        assert status == "PASS" or len(report.findings) == 3
    # verl bounds the log ratio at 20 before it takes the exponential.
    far = trace([[-900.0, -1.0]], [[-1.0, -900.0]])
    assert parity.check_correction(far, weights=[[math.exp(20), math.exp(-20)]], cap=1e12).ok


def test_the_count_of_a_correction_leaves_out_what_was_masked_before():
    case = trace([[-1.0] * 2] * 4, [[-1.0] * 2, [0.0] * 2, [-1.0] * 2, [0.0] * 2], mask=[
        [1, 1], [1, 1], [0, 0], [1, 0],
    ])  # fmt: skip
    after = [[1, 1], [0, 0], [0, 0], [0, 0]]
    report = parity.check_correction(case, mask=after, keep=(0.5, 2))
    assert report.ok, report
    assert "0 of 4 responses reweighted, 2 dropped entirely, 2 of 5 tokens reach" in str(report)
    given = [[1, 1], [2, 2], [9, 9], [2, 9]]  # what is masked out may hold anything
    report = parity.check_correction(case, weights=given, cap=2)
    assert report.ok and "2 of 4 responses reweighted, 0 dropped" in str(report), report
    leak = parity.check_correction(
        case, weights=given, cap=2, mask=[[1, 1], [1, 1], [0, 1], [1, 0]]
    )
    (finding,) = [f for f in leak.findings if f.check == "correction_mask"]
    assert finding.position == "sample=2 response_token=1"
    assert (finding.expected, finding.observed) == (0, 1)


def test_corrections_outside_the_declared_rule_are_not_judged():
    case = trace([[-1.0] * 4], [[-1.0] * 4], mask=[[1, 1, 1, 0]])
    ones = [[1, 1, 1, 0]]

    def status(**kwargs):
        report = parity.check_correction(case, **({"weights": ones, "cap": 2} | kwargs))
        return report.status, str(report)

    assert status()[0] == "PASS"
    assert status(normalized=True)[0] == "UNKNOWN"
    assert status(keep=(0.5, 2))[0] == "UNKNOWN"
    assert status(weights=[[1, 1]])[0] == "UNKNOWN"
    assert "yet it reaches the loss" in status(mask=[[1, 1, 1, 1]])[1]
    assert "no token reaches the loss" in status(mask=[[0, 0, 0, 0]], keep=(2, 3))[1]
    assert status(weights=[[1, None, 1, 0]])[0] == "FAIL"
    for bad in ([1, 1, 1, 0], {"0": [1, 1, 1, 0]}, [[1, 1, 1, 0]] * 2):
        assert status(weights=bad)[0] == "UNKNOWN"
    assert status(cap=[0.5, 2])[0] == "PASS"  # as a YAML file gives it
    for rule in ({"cap": "0.5_2.0"}, {"cap": (2, 0.5)}, {"keep": 2}, {"keep": (0.5, None)}):
        with pytest.raises(ValueError, match="low, high"):
            status(**rule)


def test_a_job_that_only_rejects_tokens_has_no_weights():
    case = trace([[-1.0] * 4], [[-1.0, 0.0, -1.2, -3.0]])
    keep = (0.5, 2)
    good = parity.check_correction(case, mask=[[1, 0, 1, 0]], keep=keep)
    assert good.ok and "0 of 1 responses reweighted" in str(good) and "2 of 4 tokens" in str(good)
    late = parity.check_correction(case, mask=[[1, 1, 1, 0]], keep=keep)
    assert [f.position for f in late.findings] == ["sample=0 response_token=1"]
    for part in ({}, {"cap": 2}, {"weights": [[1] * 4]}, {"mask": [[1] * 4]}):
        assert parity.check_correction(case, **part).status == "UNKNOWN", part
    odd = replace(case, problems=(Finding("UNKNOWN", "parity_input", reason="no tokens"),))
    report = parity.check_correction(odd, mask=[[1, 0, 1, 0]], keep=keep)
    assert report.status == "UNKNOWN" and "run parity.check first" in str(report)


@pytest.mark.parametrize("value", [math.nan, -math.inf, 0.5])
def test_no_weight_follows_from_an_impossible_score(value):
    for side in ("rollout", "actor"):
        scores = {"rollout": [[-1.0, -1.0]], "actor": [[-1.0, -1.0]]}
        scores[side] = [[value, -1.0]]
        case = parity.from_arrays(**scores, evidence=EVIDENCE)
        report = parity.check_correction(case, weights=[[2.0, 1.0]], cap=2)
        assert report.status == "UNKNOWN" and "no log probability" in str(report)


def test_weights_in_half_precision_are_not_judged():
    half = SimpleNamespace(dtype="torch.bfloat16", tolist=lambda: [1.0, 0.1357])
    case = trace([[-1.0, -1.0]], [[-1.0, -3.0]])
    report = parity.check_correction(case, weights=[half], cap=2)
    assert report.status == "UNKNOWN" and "bfloat16" in str(report)


def test_a_report_sglang_wrote_for_two_swapped_experts(tmp_path):
    """Recorded from sgl-project/sglang's comparator on a 4-layer MoE, experts swapped in layer 1."""
    path = tmp_path / "layers.jsonl"
    path.write_bytes(gzip.decompress((FIXTURES / "comparator.jsonl.gz").read_bytes()))
    names = ["layer_input", "attn_output", "moe_router_logits", "moe_topk_ids", "mlp_output"]
    report = parity.read_layers(path, names=names, layers=range(4))
    assert report.status == "FAIL" and report.findings[0].position == "layer=1 mlp_output", report
    assert [finding.status for finding in report.findings] == ["FAIL"], report
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert "before the experts differ at layer=2 moe_router_logits" in report.note
    # Rounding alone already flips a few experts in layer 0, and the comparator passes them.
    assert ". Some positions use other experts from layer=0 moe_topk_ids on" in report.note
    healthy = [record for record in records if "layer_id=0" in json.dumps(record)]
    report = parity.read_layers(healthy)
    assert report.ok and "other experts from layer=0" in report.note, report
    report = parity.read_layers(records, names=names, layers=range(5))
    never = [f.position for f in report.findings if f.check == "layer_missing"]
    assert len(never) == 5 and never[0] == "layer=4 attn_output"
