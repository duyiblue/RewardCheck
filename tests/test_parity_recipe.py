import gzip
import json
import math
import random
import shlex
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import pytest
from parity_data import EVIDENCE, GATE, mismatch, scores, trace

from rewardcheck import Finding, Report, parity
from rewardcheck.grpo import check_arrays
from rewardcheck.parity.capture import effective
from rewardcheck.parity.correction import _named
from rewardcheck.parity.recipe import apply, missing
from rewardcheck.parity.trials import _answers, _beyond, _repeated, _reused, _worse

FIXTURES = Path(__file__).parent / "fixtures"
VERL = ["actor_rollout_ref.rollout.temperature=1.0", "model_engine=megatron"]
ON = [
    "actor_rollout_ref.rollout.enable_rollout_routing_replay=True",
    "actor_rollout_ref.actor.megatron.router_replay.mode=R3",
]
FIXED = {"fixed_case": "step17", "routes": "sha256:ab", "environment": "8xH100 bf16"}
BAD_WEIGHT = Report((Finding("FAIL", "correction_weight"),))


RECORD = [ON[0], "actor_rollout_ref.actor.megatron.router_replay.mode=disabled"]


def run(run_id, recipe_id, size=0.0, seed=0, phase=0, every=3, wide=0, own=0, **change):
    """A capture whose trainer scores belong to other weights by this much.

    wide makes the prompts longer, own answers the same prompts with other responses.
    """
    a, c, ids, prompts = scores(responses=8, tokens=80, seed=seed)
    prompts = [[7] * wide + row for row in prompts]
    if own:
        a, c, ids, _ = scores(responses=8, tokens=80, seed=1000 * own + seed)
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
    """A run on new prompts. With the recipe it answers them again and holds the experts."""
    replayed = recipe_id == "r3"
    change = {"routes": f"sha256:{run_id}" if replayed else None, "own": int(replayed), **change}
    return run(run_id, recipe_id, size, seed, fixed_case=run_id, **change)


def validation(**change):
    data = {
        "holdout": {
            "short": (fresh("h1", "base", 11, 1.0), fresh("h2", "r3", 11)),
            "long": (fresh("h3", "base", 12, 1.0, wide=90), fresh("h4", "r3", 12, wide=90)),
        },
        "production_batch": True,
        "after_update": fresh("h5", "r3", 13, rollout_revision="18", actor_revision="18"),
        "update_finite": True,
        "weights_changed": True,
        "loss_inputs": Report((Finding("PASS", "advantage"),)),
        "tokens_per_s": {"original": 100.0, "recipe": 97.0},
        "equal_work": True,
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
    # Even equal lengths and scores cannot stand in for the tokens that were scored.
    for change in ({"tokens": None}, {"context": None}, {"tokens": None, "context": None}):
        shared = trio()
        rows = tuple(replace(row, **change) for row in shared["replay"].rows)
        shared["replay"] = replace(shared["replay"], rows=rows)
        report = parity.evaluate_r3(**shared, gate=GATE)
        assert report.status == "UNKNOWN" and "missing the prompt or response" in str(report)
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
        ({"loss_inputs": BAD_WEIGHT}, "FAIL", "not shown: the loss inputs"),
        # A pass of something else says nothing about the loss.
        ({"loss_inputs": Report((Finding("PASS", "lunch"),))}, "UNKNOWN", "not shown: the loss"),
        ({"loss_inputs": Report((Finding("PASS", "parity"),))}, "UNKNOWN", "not shown: the loss"),
        ({"equal_work": None}, "UNKNOWN", "not shown: both were timed at equal work"),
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
    assert "did not answer the same prompts" in str(unlike)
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


def test_a_holdout_holds_its_own_answers_to_the_same_questions():
    good = validation().holdout

    def judge(**change):
        decision = certify(holdout={**good, **change})
        assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL"), decision
        return str(decision)

    was, now = good["short"]
    # Every prompt is there, but the recipe answered one of them twice and another never.
    twice = [replace(row, context=now.rows[0].context) if i == 1 else row
             for i, row in enumerate(now.rows)]  # fmt: skip
    assert "same prompts as often" in judge(short=(was, replace(now, rows=tuple(twice))))
    more = replace(now, rows=(*now.rows, replace(now.rows[0], key="8")))
    assert "same prompts as often" in judge(short=(was, more))
    # The recipe's run scores what the original generated, so nothing ran at all.
    copy = fresh("h2", "r3", 11, own=0)
    assert "holdout_short holds the engine scores of an earlier run" in judge(short=(was, copy))
    blank = fresh("h2", "r3", 11, routes=None)
    assert "holds no complete record of the experts to replay" in judge(short=(was, blank))
    part = fresh("h2", "r3", 11, routes="sha256:cd layers=2/4")
    assert "holds experts of other layers than the case" in judge(short=(was, part))
    # The same lengths twice are no test of long prompts.
    same = fresh("h3", "base", 12, 1.0), fresh("h4", "r3", 12)
    short, long = (median(len(row.context) for row in run.rows) for run in (was, same[0]))
    said = f"holdout_long half of the short prompts have {short:g} tokens or more, of the long "
    assert f"{said}ones {long:g}" in judge(long=same) and short > long
    # Nor does it help to leave out how long the short ones are.
    unsaid = replace(was, rows=tuple(replace(row, prompt=None) for row in was.rows))
    assert said in judge(short=(unsaid, now), long=same)
    level = [
        replace(run, rows=tuple(replace(row, context=(*row.context, 7)[-9:]) for row in run.rows))
        for run in (was, now, *same)
    ]  # fmt: skip
    text = "half of the short prompts have 9 tokens or more, of the long ones 9"
    assert text in judge(short=level[:2], long=level[2:])
    empty = replace(was, rows=())
    assert "holdout_short the original could not be judged" in judge(short=(empty, now))
    alone = certify(limits={"buckets": ("long",)})
    assert alone.label == "COMPATIBLE_ON_PROBES", alone


def test_answers_of_an_earlier_run_are_recognized():
    def judge(late):
        decision = certify(after_update=late)
        assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL"), decision
        return str(decision)

    moved = {"rollout_revision": "18", "actor_revision": "18"}
    good, stale = fresh("h5", "r3", 13, **moved), run("h5", "r3", **moved)
    assert certify(after_update=good).ok
    # Padding or an observation behind the answer changes none of its scores.
    for behind in (0.0, math.nan):
        wider = [
            replace(r, mask=(*r.mask, False), rollout=(*r.rollout, behind), tokens=(*r.tokens, 0),
                    actor=(*r.actor, behind))
            for r in stale.rows
        ]  # fmt: skip
        assert "earlier run in 8 of 8 responses" in judge(replace(stale, rows=tuple(wider)))
    mixed = (*good.rows[:5], stale.rows[5], *good.rows[6:])
    assert "earlier run in 1 of 8 responses" in judge(replace(good, rows=mixed))


def test_a_likely_answer_may_come_twice():
    def capture(*nats):  # an engine draws an answer of so many nats again with odds of exp(-nats)
        rows = [[-x / 4] * 4 for x in nats]
        return trace(rows, rows)

    known = set(_answers(capture(0.1, 2.0, 12.0)))
    assert not _reused(capture(0.1, 2.0, 3.0, 4.0), known)
    assert _reused(capture(12.0, 3.0, 4.0, 5.0), known) == 1
    assert _reused(capture(0.1, 2.0, 12.0), known) == 3
    # Among very many responses even an unlikely one can repeat.
    assert not _reused(capture(12.0, *range(20, 520)), known)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"bitwise": True}, "declares bitwise=True, the case bitwise=None"),
        ({"raw_t1_unfiltered": None, "transform": "top_p=0.9"}, "declares transform=top_p=0.9"),
        ({"raw_t1_unfiltered": None, "transform": "x"}, "raw_t1_unfiltered=None, the case raw_t1"),
        ({"routes": "sha256:ab"}, "names the experts of an earlier run"),
        ({"routes": "sha256:h2"}, "names the experts of an earlier run"),
    ],
)
def test_a_later_run_may_not_promise_what_the_case_does_not(change, said):
    moved = {"rollout_revision": "18", "actor_revision": "18"}
    decision = certify(after_update=fresh("h5", "r3", 13, **moved, **change))
    assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL"), decision
    assert f"after_update {said}" in str(decision) or said in str(decision), decision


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


def test_a_recipe_that_widens_every_gap_is_refused():
    """No gap is large, yet the recipe doubles what was there."""
    wide = replace(GATE, max_p99=1.2, max_tail_rate=0.2)

    def held(scale):
        pairs = {}
        for n, (name, seed) in enumerate((("short", 20), ("long", 21))):
            was = fresh(f"{name}1", "base", seed, wide=90 * n)
            now = fresh(f"{name}2", "r3", seed, wide=90 * n)
            rows = [
                replace(row, actor=tuple(
                    min(0.0, a + scale * (c - a))
                    for a, c in zip(row.rollout, row.actor, strict=True)
                ))
                for row in now.rows
            ]  # fmt: skip
            pairs[name] = was, replace(now, rows=tuple(rows))
        return validation(holdout=pairs)

    for scale, label in ((1.0, "COMPATIBLE_ON_PROBES"), (2.5, "KEEP_ORIGINAL")):
        decision = parity.verify_r3(**trio(), gate=wide, validation=held(scale), max_peak_gib=75)
        assert decision.label == label, decision
    assert decision.status == "FAIL" and "widens the gaps, p99 from" in str(decision)


def test_a_larger_share_of_gaps_has_to_be_three_standard_errors_larger():
    """The square of that distance is the chi-square of the table of large and small gaps."""
    rng, outcomes = random.Random(8), set()
    for _ in range(400):
        sizes = [rng.randint(50, 5000) for _ in range(2)]
        rate = rng.random() ** 3
        hits = [sum(rng.random() < min(1, rate * k) for _ in range(200)) for k in (1, 1.4)]
        hits = [min(size, round(hit * size / 200)) for hit, size in zip(hits, sizes, strict=True)]
        runs = [[0.7] * hit + [0.5] * (size - hit) for hit, size in zip(hits, sizes, strict=True)]
        (a, b), (m, n) = hits, sizes
        both, total = a + b, m + n
        spread = both * (total - both) * m * n
        square = total * (a * (n - b) - b * (m - a)) ** 2 / spread if spread else 0.0
        worse = b * m > a * n and square > 9
        assert bool(_worse(*([run] for run in runs), 0.5)) == worse, (hits, sizes, square)
        outcomes.add(worse)
    assert outcomes == {True, False}


def test_the_spread_of_a_share_is_that_of_its_responses():
    """One of two gaps and two of two: 3 of 4 in all, and the mean of 1/2 and 1 varies by 1/16."""
    assert _beyond([[0.7, 0.1], [0.7, 0.7]], 0.5) == (0.75, 0.0625)
    assert _beyond([[0.7, 0.1], [], [0.7, 0.7]], 0.5) == (0.75, 0.0625)
    assert _beyond([[0.7, 0.1]], 0.5) == (0.5, math.inf)
    # Longer responses count more, as they do in the share itself.
    share, spread = _beyond([[0.7] * 6, [0.1, 0.7], [0.7]], 0.5)
    assert share == 8 / 9 and spread == pytest.approx(3 / 2 * (6**2 + 7**2 + 1) / 81**2)


def test_a_few_noisy_responses_do_not_make_a_recipe_worse():
    rng = random.Random(9)

    def batch(size, spread, responses=16):
        """Gaps whose noise varies from one response to the next, as it does with their text."""
        scales = [size * math.exp(rng.gauss(0, spread)) for _ in range(responses)]
        return [[abs(rng.gauss(0, scale)) for _ in range(200)] for scale in scales]

    def verdicts(widened, spread, runs=200):
        found = Counter()
        for _ in range(runs):
            was, now = batch(0.03, spread), batch(0.03 * widened, spread)
            gaps = sorted(gap for own in was for gap in own)
            found[_worse(was, now, 1.5 * gaps[3167], gaps[1600])] += 1
        return found

    # Equal runs. Tokens alone would call one in five worse where the noise varies that much.
    same = verdicts(1, 0.5)
    assert same["FAIL"] <= 2 and same["UNKNOWN"] >= 20, same
    # Twice the noise in all responses is no accident.
    assert verdicts(2, 0.0) == {"FAIL": 200} and verdicts(2, 0.3)["FAIL"] >= 190
    # A response alone cannot tell its own noise from the recipe.
    assert _worse([[0.1] * 90], [[0.9] * 90], 0.5) == "UNKNOWN"
    calm, loud = [[0.1] * 90] * 8, [[0.1] * 60 + [0.9] * 30] * 8
    assert _worse(calm, loud, 0.5) == "FAIL" and not _worse(calm, calm, 0.5)
    assert _worse(calm, [*calm[:6], *loud[:2]], 0.5) == "UNKNOWN"
    assert _worse(loud, calm, 0.5) == "" and _worse([*calm, []], loud, 0.5) == "FAIL"


def test_a_recipe_that_may_be_worse_is_tested_on_new_prompts():
    wide = replace(GATE, max_p99=1.2, max_tail_rate=0.2)

    def held(size, lost=0.0):
        """The recipe, with gaps of this size in two of its eight responses."""
        was, now = fresh("short1", "base", 20), fresh("short2", "r3", 20)
        rows = list(now.rows)
        for i, row in enumerate(rows[:2]):
            scores = enumerate(zip(row.rollout, row.actor, strict=True))
            scores = [min(0.0, a + size * (c - a)) - lost * (t % 7 == 0) for t, (a, c) in scores]
            rows[i] = replace(row, actor=tuple(scores))
        holdout = {**validation().holdout, "short": (was, replace(now, rows=tuple(rows)))}
        return parity.verify_r3(
            **trio(), gate=wide, validation=validation(holdout=holdout), max_peak_gib=75
        )

    assert held(1).label == held(3).label == "COMPATIBLE_ON_PROBES"
    for change, said in (
        ((12,), "UNKNOWN holdout_short the recipe widens the gaps, p99 from 0.0593 to 0.322"),
        ((1, 0.9), "UNKNOWN holdout_short the recipe leaves more large gaps than the original"),
    ):
        decision = held(*change)
        assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL"), decision
        assert f"{said}, though a few responses may explain it: test new prompts" in str(decision)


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
    for listed, text in (
        ([*VERL, "--config-name=my_run"], "--config-name picks a file"),
        ([*VERL, "--config-name", "my_run"], "--config-name picks a file"),
        ([*VERL, "--config-dir=/jobs"], "--config-dir picks a file"),
        ([*VERL, "--config-path=/jobs/config"], "--config-path picks a file"),
        ([*VERL, "+experiment=replayed"], "experiment picks a file"),
        ([*VERL, "actor@actor_rollout_ref.actor=ours"], "ref.actor picks a file"),
        ([" ".join([*VERL, *ON])], f"{VERL[0]} and others share one entry"),
        ([VERL[0], f"{VERL[1]} trainer.nnodes=2"], f"{VERL[1]} and others share one entry"),
        ([*VERL, "actor_rollout_ref.actor.megatron.router_replay={mode:R3}"], "set as a whole"),
        ([*VERL, "actor_rollout_ref.rollout={temperature:1}"], "set as a whole"),
    ):
        told = why(moe(listed))
        assert "it may be on already" in told and text in told, told
    for listed, text in (
        (["--tp 2 --use-rollout-routing-replay"], "--tp and others share one entry"),
        (["--custom-config-path", "/jobs/run.yaml"], "--custom-config-path picks a file"),
        (["--megatron-config-path=/jobs/run.yaml"], "--megatron-config-path picks a file"),
    ):
        assert text in why(moe(listed, "slime")), listed
    for script in ("train.py", "/root/slime/train.py"):  # sys.argv as it is
        assert make(moe([script, "--tp", "2"], "slime")).recipe == ("--use-rollout-routing-replay",)
    own = ["--config-path=config", "--config-name='ppo_megatron_trainer.yaml'", "hydra/x=y"]
    assert make(moe([*own, "hydra.run.dir=/x", VERL[0]])).recipe == tuple(ON)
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


COST = {
    "tokens_per_s": {"original": 100, "recipe": 97}, "equal_work": True, "peak_gib": 70,
    "environment": FIXED["environment"],
}  # fmt: skip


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
            "performance": dict(COST),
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
        elif step.name == "performance":
            answer = {"options": list(step.options), **answer}
        return answer


@pytest.mark.parametrize("fault", ["input", "nan", "alignment", "masked", "copy", "source"])
def test_a_broken_original_cannot_make_a_recipe_look_better(tmp_path, fault):
    cluster = Cluster()
    for bucket in ("short", "long"):
        answer = cluster.answers[f"holdout_{bucket}_original"]
        case = answer["trace"]
        if fault == "input":
            case = replace(case, evidence=replace(case.evidence, inputs_matched=False))
        elif fault == "source":
            case = replace(case, evidence=replace(case.evidence, source="bypass_copy"))
        elif fault == "nan":
            case = replace(
                case,
                rows=tuple(replace(row, actor=(math.nan, *row.actor[1:])) for row in case.rows),
            )
        elif fault == "alignment":
            case = replace(
                case,
                rows=tuple(
                    replace(row, actor=(row.rollout[0], *row.rollout[:-1])) for row in case.rows
                ),
            )
        elif fault == "masked":
            case = replace(
                case, rows=tuple(replace(row, mask=(False, *row.mask[1:])) for row in case.rows)
            )
        else:
            first, *rest = case.rows
            case = replace(case, rows=(replace(first, actor=first.rollout), *rest))
        result = parity.check(case, gate=GATE)
        assert result.metrics and not result.ok
        answer["trace"] = case
    decision = parity.verify(make(moe(), max_peak_gib=75), runner=cluster, budget_gpu_minutes=60)
    assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL"), decision
    assert "the original could not be judged" in str(decision)
    assert not (decision.export(tmp_path) / "recipe.patch").exists()


@pytest.mark.parametrize(
    "step",
    [
        "r3_control",
        "r3_replay",
        "r3_rollback",
        "holdout_long_recipe",
        "holdout_short_original",
        "after_update",
    ],
)
@pytest.mark.parametrize("missing", ["tokens", "context"])
def test_every_trial_capture_needs_both_parts_of_the_text(step, missing):
    cluster = Cluster()
    case = cluster.answers[step]["trace"]
    first, *rest = case.rows
    cluster.answers[step]["trace"] = replace(case, rows=(replace(first, **{missing: None}), *rest))
    decision = parity.verify(make(moe(), max_peak_gib=75), runner=cluster, budget_gpu_minutes=60)
    assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL"), decision
    assert "prompt or response token IDs" in str(decision)


def test_an_explicit_zero_update_cannot_prove_a_training_step():
    late = fresh("h5", "r3", 13, rollout_revision="18", actor_revision="18", updates=0)
    decision = certify(after_update=late)
    assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL")
    assert "no optimizer step" in str(decision)


def test_a_broken_prefill_is_not_saved_by_other_rows():
    cluster = Cluster()
    first = cluster.answers["prefill"]["prefill"]["0"]
    first[0] = (math.nan, first[0][1])
    decision = parity.verify(make(moe(), max_peak_gib=75), runner=cluster, budget_gpu_minutes=60)
    assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL")
    assert cluster.asked == ["prefill"]


def test_unusable_prefill_already_on_disk_also_rules_out_r3():
    case = moe()
    near_a = Cluster().answers["prefill"]["prefill"]
    near_a["0"][0] = (math.nan, near_a["0"][0][1])
    result = parity.check(case, gate=GATE, prefill=near_a)
    assert not parity.plan(case, result, max_peak_gib=75).recipe


@pytest.mark.parametrize("limits", [{"max_gap": 0.8}, {"max_tail_rate": 0.0}])
def test_one_repeat_gap_can_rule_out_r3_before_the_trials(limits):
    case = moe()
    again = {r.key: list(r.actor) for r in case.rows}
    again["0"][0] -= 1
    result = parity.check(case, gate=replace(GATE, **limits), actor_again=again)
    assert result.metrics["C/C"].p99 == 0
    assert not parity.plan(case, result, max_peak_gib=75).recipe


@pytest.mark.parametrize("defect", ["parity_p99", "parity_stretch"])
def test_local_repeat_failures_already_on_file_rule_out_r3(defect):
    case = moe()
    if defect == "parity_p99":
        # One outlier in a declared 64-token bucket, well under 1% of the whole batch.
        rows = tuple(replace(r, bucket="one" if i == 0 else "two") for i, r in enumerate(case.rows))
        case, shifted = replace(case, rows=rows), range(1)
    else:
        a, c, ids, prompts = scores(responses=16, tokens=160)
        rows = trace(*mismatch(a, c, every=20), ids, prompts).rows
        case, shifted = replace(case, rows=rows), range(4, 12)
    again = {r.key: list(r.actor) for r in rows}
    for t in shifted:
        again["0"][t] -= 0.8
    direct = replace(
        case, rows=tuple(replace(r, rollout=r.actor, actor=tuple(again[r.key])) for r in rows)
    )
    assert parity.check(direct, gate=GATE).findings[0].check == defect
    assert make(case).recipe
    result = parity.check(case, gate=GATE, actor_again=again)
    assert result.metrics["C/C"].p99 == 0
    assert not parity.plan(case, result).recipe
    assert any(defect in f.reason for f in result.findings if f.check == "parity_repeat")


def test_a_partial_repeat_in_a_small_bucket_can_veto_the_control():
    case = moe()
    rows = tuple(
        replace(r, bucket="one" if i in (1, 2) else "two") for i, r in enumerate(case.rows)
    )
    case = replace(case, rows=rows)
    again = {r.key: list(r.actor) for r in rows if r.key != "2"}
    assert len(again["1"]) < GATE.min_tokens
    assert parity.plan(case, parity.check(case, gate=GATE, actor_again=again)).recipe
    again["1"][0] -= 0.8
    result = parity.check(case, gate=GATE, actor_again=again)
    assert result.metrics["C/C"].p99 == 0
    assert not parity.plan(case, result).recipe


def test_a_fixed_trial_cannot_drop_the_cases_buckets():
    case = moe()
    rows = tuple(replace(r, bucket="one" if i == 0 else "two") for i, r in enumerate(case.rows))
    todo = make(replace(case, rows=rows), max_peak_gib=75)
    cluster = Cluster()
    decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
    assert cluster.asked[-1] == "r3_control"
    assert decision.label == "KEEP_ORIGINAL" and "bucket" in str(decision)


@pytest.mark.parametrize("swap", [False, True])
def test_both_prefills_must_agree_with_the_record_even_on_overlapping_samples(swap):
    case = moe()

    def shifted(delta):
        return {
            row.key: [
                (a - delta if i < 4 and t == 0 else a, token)
                for t, (a, token) in enumerate(zip(row.rollout, row.tokens, strict=True))
            ]
            for i, row in enumerate(case.rows)
        }

    first, second = shifted(0.4), shifted(0.8)
    if swap:
        first, second = second, first
    result = parity.check(case, gate=GATE, prefill=first, prefill_again=second)
    assert result.metrics["B/B"].largest == pytest.approx(0.4)
    assert not parity.plan(case, result).recipe
    healthy = replace(case, rows=tuple(replace(row, actor=row.rollout) for row in case.rows))
    result = parity.check(healthy, gate=GATE, prefill=first, prefill_again=second)
    assert (result.status, result.next_probe) == ("FAIL", "fix_prefill_scoring")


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
    # Every run keeps what it measured, what was missing, what comes next and its receipt.
    ran = {t["step"]: t for t in trials}
    assert ran["prefill"]["next_probe"] == "check_weights_then_compare_layers_and_routing"
    assert ran["prefill"]["metrics"]["A/B"]["p99"] == 0
    assert "prefill agrees with the engine" in ran["prefill"]["note"]
    assert (ran["r3_control"]["run_id"], ran["r3_control"]["status"]) == ("r1", "FAIL")
    assert ran["r3_control"]["metrics"]["all tokens"]["p99"] > 1 and ran["r3_control"]["findings"]
    assert ran["r3_replay"]["status"] == "PASS" and ran["r3_replay"]["next_probe"] == ""
    assert ran["after_update"]["evidence"]["rollout_revision"] == "18"
    assert ran["after_update"]["receipt"] == {
        "gpu_minutes": 2, "update_finite": True, "weights_changed": True,
        "loss_inputs": "PASS [unspecified boundary]\n  PASS advantage",
    }  # fmt: skip
    assert ran["holdout_long_recipe"]["receipt"] == {"gpu_minutes": 2, "production_batch": True}
    assert ran["performance"]["receipt"] == {**COST, "gpu_minutes": 2}
    assert "metrics" not in ran["performance"]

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


def test_a_token_fails_again_when_half_of_its_gap_is_back():
    def gaps(*sizes):  # the engine gave every token -4
        return trace([[-4.0] * len(sizes)], [[-4.0 + size for size in sizes]])

    case, spots = gaps(1.0, -1.0, 2.0, -3.0), [("0", t) for t in range(4)]
    assert _repeated(case, case, spots) == 4
    assert _repeated(case, gaps(0.5, -0.5, 1.0, -1.5), spots) == 0
    assert _repeated(case, gaps(0.51, -0.51, 1.01, -1.51), spots) == 4
    assert _repeated(case, gaps(-1.0, 1.0, 2.0, -3.0), spots) == 2  # the other way
    assert _repeated(case, gaps(1.0, -1.0, 2.0, -3.0), spots[:1]) == 1


@pytest.mark.parametrize(("back", "goes_on"), [(4, False), (5, True)])
def test_more_than_half_of_the_failing_tokens_have_to_fail_again(back, goes_on):
    case = moe()
    beyond = parity.check(case, gate=GATE).beyond
    beyond = beyond[: len(beyond) // 8 * 8]
    healthy = {row.key: row.actor for row in run("r9", "record").rows}
    kept = set(beyond[: len(beyond) * back // 8])

    def half(name, recipe):
        """A run in which only some of the failing tokens fail."""
        full = run(name, recipe, 1.0)
        rows = [
            replace(row, actor=tuple(
                c if (row.key, t) in kept else healthy[row.key][t] for t, c in enumerate(row.actor)
            ))
            for row in full.rows
        ]  # fmt: skip
        return {"trace": replace(full, rows=tuple(rows))}

    todo = make(case)
    todo = replace(todo, result=replace(todo.result, beyond=tuple(beyond)))
    cluster = Cluster(r3_control=half("r1", "record"), r3_rollback=half("r3", "record"))
    decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
    assert ("r3_replay" in cluster.asked) == goes_on, decision
    said = f"{len(beyond) // 2} of the {len(beyond)} failing tokens of the case fail again"
    assert (said in str(decision)) != goes_on, decision


def test_the_control_has_to_fail_where_the_case_did():
    """The case failed on every third token. Recorded again, the job fails, but elsewhere."""
    noisy = {
        "r3_control": {"trace": run("r1", "record", 1.0, phase=1)},
        "r3_replay": {"trace": run("r2", "r3")},
        "r3_rollback": {"trace": run("r3", "record", 1.0, phase=1)},
    }
    parts = [answer["trace"] for answer in noisy.values()]
    assert parity.evaluate_r3(*parts, gate=GATE).ok  # taken by themselves the three convince
    cluster = Cluster(**noisy)
    decision = parity.verify(make(moe()), runner=cluster, budget_gpu_minutes=60)
    assert (decision.status, cluster.asked[-1]) == ("UNKNOWN", "r3_control"), decision
    assert "failing tokens of the case fail again" in str(decision) and not decision.candidate
    # The sign counts as well: off by as much on the other side is another failure.
    case, control = moe(), Cluster().answers["r3_control"]["trace"]
    rows = [
        replace(row, actor=tuple(
            min(0.0, a - (c - a) * (abs(c - a) > 0.5) + (c - a) * (abs(c - a) <= 0.5))
            for a, c in zip(row.rollout, row.actor, strict=True)
        ))
        for row in control.rows
    ]  # fmt: skip
    cluster = Cluster(r3_control={"trace": replace(control, rows=tuple(rows))})
    assert not parity.verify(make(case), runner=cluster, budget_gpu_minutes=60).candidate
    assert cluster.asked[-1] == "r3_control"


@pytest.mark.parametrize(
    ("step", "change", "stops", "reason"),
    [
        ("r3_control", {"run_id": "r0"}, "r3_control", "carries the run_id of the case"),
        ("holdout_short_original", {"run_id": "r0"}, "holdout_short_original", "of the case"),
        ("r3_replay", {"fixed_case": "step18"}, "r3_replay", "fixed_case is not the same"),
        # What a capture recorded about its own configuration is kept and compared.
        ("r3_replay", {"recipe_id": "base+record"}, "r3_rollback", "the one configuration"),
        ("after_update", {"recipe_id": "base"}, "performance", "not the one to test"),
    ],
)
def test_what_a_trial_recorded_about_itself_is_not_overwritten(step, change, stops, reason):
    cluster = Cluster()
    ours = cluster.answers[step]["trace"]
    ours = replace(ours, evidence=replace(ours.evidence, **change))
    cluster.answers[step] = {**cluster.answers[step], "trace": ours}
    todo = make(moe(), max_peak_gib=75)
    decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
    assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL"), decision
    assert cluster.asked[-1] == stops and reason in str(decision), decision


def test_names_nobody_recorded_are_filled_in():
    """The options and the responses were compared, so neither name has to be given by hand."""
    cluster = Cluster()
    for answer in cluster.answers.values():
        if "trace" in answer:
            unnamed = replace(answer["trace"].evidence, recipe_id=None, fixed_case=None)
            answer["trace"] = replace(answer["trace"], evidence=unnamed)
    todo = make(moe(fixed_case=None), max_peak_gib=75)
    decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
    assert decision.label == "COMPATIBLE_ON_PROBES", decision


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"options": None}, "the receipt does not list the options it ran with"),
        ({"options": [*VERL]}, "the receipt ran with other options, see actor_rollout_ref"),
        ({"environment": None}, "timed in another environment than the case: None"),
        ({"environment": "16xH200"}, "timed in another environment than the case: 16xH200"),
        ({"equal_work": None}, "not shown: both were timed at equal work"),
    ],
)
def test_a_receipt_for_the_cost_names_what_was_timed(change, reason):
    cluster = Cluster(performance={**COST, **change})
    todo = make(moe(), max_peak_gib=75)
    decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
    assert (decision.status, decision.label) == ("UNKNOWN", "KEEP_ORIGINAL"), decision
    assert reason in str(decision) and decision.candidate == tuple(ON)


def test_what_removed_the_failure_is_kept_when_the_rest_is_missing(tmp_path):
    todo = make(moe(), max_peak_gib=75)
    for budget, change in ((10, {}), (60, {"after_update": RuntimeError("no room")})):
        decision = parity.verify(todo, runner=Cluster(**change), budget_gpu_minutes=budget)
        assert decision.label == "KEEP_ORIGINAL" and not decision.recipe, decision
        assert decision.candidate == tuple(ON) and f"candidate: {ON[1]}" in str(decision)
        report = json.loads((decision.export(tmp_path) / "report.json").read_text())
        assert report["candidate"] == ON and report["recipe"] == []
        assert report["findings"][0]["check"] == "r3_effect"
        assert not (tmp_path / "recipe.patch").exists()
    worse = {**COST, "tokens_per_s": {"original": 100, "recipe": 80}}
    decision = parity.verify(todo, runner=Cluster(performance=worse), budget_gpu_minutes=60)
    assert decision.status == "FAIL" and decision.candidate == tuple(ON)
    assert not parity.verify(todo, runner=Cluster(), budget_gpu_minutes=8).candidate


def test_a_certificate_is_asked_for_again_with_its_own_limits(tmp_path):
    todo = make(moe(), max_peak_gib=75)
    out = parity.verify(todo, runner=Cluster(), budget_gpu_minutes=60).export(tmp_path)
    replay = json.loads((out / "replay.json").read_text())
    assert replay["again"] == f"rewardcheck parity check NEW_RUN --baseline {out / 'replay.json'}"
    assert parity.Gate.load(out / "replay.json") == todo.gate
    away = parity.verify(todo, runner=Cluster(), budget_gpu_minutes=60).export(tmp_path / "a b")
    argv = shlex.split(json.loads((away / "replay.json").read_text())["again"])
    assert argv[-1] == str(away / "replay.json")


def test_what_cannot_be_certified_is_said_before_anything_is_paid_for():
    assert "without one nothing can be certified" in " ".join(make(moe()).notes)
    # Layers without experts are only complete if the model has none there.
    case = moe(routes="sha256:ab layers=46/48")
    todo = make(case, max_peak_gib=75)
    (note,) = todo.notes
    assert "r3 left out: the record holds experts in 46 of 48 layers" in note and not todo.recipe
    for dense, notes in ((2, 0), (1, 1), (3, 1)):
        known = replace(case, context={**case.context, "dense_layers": dense})
        assert len(make(known, max_peak_gib=75).notes) == notes, dense
    # An engine may leave such layers out of its record, and with one expert each none looks empty.
    for routes in ("sha256:ab layers=48/48", "sha256:ab"):
        for dense in ({}, {"dense_layers": 3}):
            case = moe(routes=routes)
            case = replace(case, context=case.context | dense)
            assert not make(case, max_peak_gib=75).notes, (routes, dense)


def test_a_case_that_can_never_be_certified_is_not_put_to_trial():
    def why(case, **limits):
        gate = replace(GATE, **limits)
        todo = parity.plan(case, parity.check(case, gate=gate), max_peak_gib=75)
        assert [step.name for step in todo.steps] == ["prefill", "layer_diff"] and not todo.recipe
        return todo.notes

    # Eight prompts are enough for eight, and one more for none.
    assert make(moe(), max_peak_gib=75).recipe and not make(moe(), max_peak_gib=75).notes
    (note,) = why(moe(), min_prompts=9)
    assert note == "r3 left out: 8 independent prompts, a pass needs at least 9"
    (note,) = why(moe(environment=None))
    assert "does not say in which environment it ran" in note
    (note,) = why(without_prompts(moe()))
    assert "does not hold its prompts" in note
    case = moe()
    (note,) = why(replace(case, rows=tuple(replace(r, tokens=None) for r in case.rows)))
    assert "does not hold its response token IDs" in note


def test_new_prompts_may_need_other_data():
    """A run reads its prompts from the files it was given, so a new test names other ones."""
    data = "data.train_files=/a.parquet"
    todo = make(moe([*VERL, data, "trainer.total_training_steps=100"]), max_peak_gib=75)
    own = (
        "data.train_files=/b.parquet", "data.seed=7", "trainer.save_freq=-1",
        "trainer.total_training_steps=18", "trainer.val_before_train=False",
        # verl copies these two from the name of the run and from its length.
        "actor_rollout_ref.rollout.trace.experiment_name=probe",
        "actor_rollout_ref.actor.optim.total_training_steps=18",
    )  # fmt: skip

    class Other(Cluster):
        extra = ()

        def run(self, step):
            answer = dict(super().run(step))
            kept = [o for o in step.options if not o.startswith(("data.", "trainer."))]
            options = [*own, *kept, *self.extra]
            if "trace" in answer:
                answer["trace"] = replace(answer["trace"], context={"options": options})
            elif step.name == "performance":
                answer["options"] = options
            return answer

    cluster = Other()
    decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
    assert decision.label == "COMPATIBLE_ON_PROBES", decision
    ran = {trial["step"]: trial for trial in decision.trials}
    assert ran["holdout_short_recipe"]["options_after"][:2] == own[:2]
    for cluster.extra in (("data.max_prompt_length=4",), ("trainer.balance_batch=False",)):
        decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
        assert f"r3_control the capture ran with other options, see {cluster.extra[0]}" in str(
            decision
        )


def test_flags_that_only_evaluate_or_record_are_told_from_those_that_score():
    kept = ["--log-probs-chunk-size", "1024", "--load-debug-rollout-data-subsample", "0.5"]
    free = [
        "--eval-interval", "5", "--skip-eval-before-train", "--eval-prompt-data", "a", "/a.jsonl",
        "--save-hf", "/x", "--save", "/y", "--wandb-group", "g",
    ]  # fmt: skip
    assert effective([*free, *kept]) == tuple(kept)


@pytest.mark.parametrize(
    "seed, start",
    [
        ("actor_rollout_ref.rollout.seed=43", "trainer.resume_from_path=/run/global_step_17"),
        ("--rollout-seed=43", "--load=/run"),
    ],
)
def test_the_trials_may_load_the_weights_the_job_had_by_then(seed, start):
    """The case comes from step 17 of a job, so its trials cannot start where the job did."""
    todo = make(moe(), max_peak_gib=75)

    class Later(Cluster):
        astray = ""

        def run(self, step):
            answer = dict(super().run(step))
            begun = f"{start}/other" if step.name == self.astray else start
            extra = [begun] if step.name.startswith("r3_") else [begun, seed]
            if "trace" in answer:
                context = {"options": [*step.options, *extra]}
                answer["trace"] = replace(answer["trace"], context=context)
            elif step.name == "performance":
                answer["options"] = [*step.options, *extra]
            return answer

    cluster = Later()
    decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
    assert decision.label == "COMPATIBLE_ON_PROBES", decision
    # All of them have to start from the same one.
    for cluster.astray in ("r3_replay", "holdout_long_recipe", "performance"):
        decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
        assert decision.label == "KEEP_ORIGINAL" and not decision.recipe
        assert f"{cluster.astray} started from another checkpoint" in str(decision), decision


def test_steps_that_measured_too_little_are_named(tmp_path):
    todo = make(moe(), max_peak_gib=75)
    near_a = Cluster().answers["prefill"]["prefill"]
    layers = [record("attn", 0, True), record("router_logits", 0, True), record("mlp", 1, False)]
    asked = {"names": ["attn"], "layers": [0]}
    for change, said, silent in (
        ({"prefill": {"prefill": near_a}}, "prefill: noise was not measured, prefill_again", ""),
        ({"layer_diff": {}}, "layer_diff: no layers were compared", ""),
        ({"layer_diff": {"layers": layers}}, "expected is not recorded", ""),
        ({"layer_diff": {"layers": layers, "expected": asked}}, "", "expected is not recorded"),
    ):
        decision = parity.verify(todo, runner=Cluster(**change), budget_gpu_minutes=60)
        assert decision.label == "COMPATIBLE_ON_PROBES", decision
        assert said in decision.note and (not silent or silent not in decision.note)
    late = [*layers, record("router_logits", 2, False)]
    cluster = Cluster(layer_diff={"layers": late, "expected": {"names": "attn"}})
    decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
    assert (
        "layer_diff: " in decision.note and "to fail the comparator is layer=2" in decision.note
    ), decision.note
    missed = {"layers": layers, "expected": {"names": ["attn"], "layers": [0, 1]}}
    decision = parity.verify(todo, runner=Cluster(layer_diff=missed), budget_gpu_minutes=60)
    assert "layer=1 attn" in decision.trials[1]["layers"]


@pytest.mark.parametrize(
    "step", ["r3_control", "r3_rollback", "holdout_short_original", "holdout_long_original"]
)
@pytest.mark.parametrize("defect", ["parity_value", "parity_slice"])
def test_a_broken_repeat_cannot_certify_an_original_even_with_the_same_probe(
    step, defect, tmp_path
):
    cluster = Cluster()
    answer = cluster.answers[step]
    case = answer["trace"]
    if defect == "parity_value":
        answer["actor_again"] = {r.key: [2.0] * len(r.mask) for r in case.rows}
    else:
        # Only four of ~480 scores move much, all at the start of a response.
        answer["actor_again"] = {
            row.key: [c - (0.8 if i < 4 and t == 0 else 0.0001) for t, c in enumerate(row.actor)]
            for i, row in enumerate(case.rows)
        }
        whole = parity.check(case, gate=GATE, actor_again=answer["actor_again"]).metrics["C/C"]
        assert whole.p99 < GATE.max_p99 and whole.tail_rate < GATE.max_tail_rate
    decision = parity.verify(make(moe(), max_peak_gib=75), runner=cluster, budget_gpu_minutes=60)
    assert (decision.status, decision.label, decision.recipe) == ("UNKNOWN", "KEEP_ORIGINAL", ())
    assert cluster.asked[-1] == step
    trial = next(t for t in decision.trials if t["step"] == step)
    assert trial["next_probe"] == parity.check(case, gate=GATE).next_probe
    assert any(f["check"] == defect or defect in f["reason"] for f in trial["findings"])
    for name in ("recipe.patch", "replay.json"):
        (tmp_path / name).write_text("old")
    assert {f.name for f in decision.export(tmp_path).iterdir()} == {"report.json", "trials.jsonl"}


def test_repeats_need_matching_samples_tokens_and_scores():
    cluster = Cluster()
    answer = cluster.answers["r3_control"]
    row = answer["trace"].rows[0]
    wrong = list(zip(row.rollout, row.tokens, strict=True))
    wrong[0] = (row.rollout[0], row.tokens[0] + 1)
    todo = make(moe(), max_peak_gib=75)
    for column, malformed in (
        ("prefill", {row.key: wrong}),
        ("prefill_again", {row.key: wrong}),
        ("actor_again", {row.key: (math.nan, *row.actor[1:])}),
        ("actor_again", {row.key: row.actor[:-1]}),
        ("actor_again", {"unknown": row.actor}),
        ("actor_again", {}),
        ("actor_again", None),
    ):
        cluster.answers["r3_control"] = {**answer, column: malformed}
        decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
        assert cluster.asked[-1] == "r3_control" and decision.label == "KEEP_ORIGINAL", decision


def test_a_stable_repeat_preserves_a_real_failure_with_replay():
    replay = run("r2", "r3", 1.0)
    cluster = Cluster(
        r3_replay={"trace": replay, "actor_again": {r.key: r.actor for r in replay.rows}}
    )
    decision = parity.verify(make(moe(), max_peak_gib=75), runner=cluster, budget_gpu_minutes=60)
    assert decision.status == "FAIL" and "replaying does not bring" in str(decision)


@pytest.mark.parametrize("column", ["prefill", "prefill_again"])
def test_a_prefill_cannot_be_ignored_on_a_transformed_trial(column):
    cluster = Cluster()
    answer = cluster.answers["holdout_short_recipe"]
    case = answer["trace"]
    changed = replace(case.evidence, raw_t1_unfiltered=False, transform="temperature=0.8")
    answer["trace"] = replace(case, evidence=changed)
    answer[column] = {r.key: list(zip(r.rollout, r.tokens, strict=True)) for r in case.rows}
    decision = parity.verify(make(moe(), max_peak_gib=75), runner=cluster, budget_gpu_minutes=60)
    assert "prefill cannot be compared" in str(decision) and decision.label == "KEEP_ORIGINAL"


@pytest.mark.parametrize("column", ["prefill", "prefill_again", "actor_again"])
def test_controls_must_also_repeat_where_the_primary_scores_agreed(column):
    cluster = Cluster()
    answer = cluster.answers["r3_rollback"]
    rows = answer["trace"].rows
    if column == "prefill_again":
        answer["prefill"] = {r.key: list(zip(r.rollout, r.tokens, strict=True)) for r in rows}
    for noise, label in ((0.0001, "COMPATIBLE_ON_PROBES"), (1.0, "KEEP_ORIGINAL")):
        answer[column] = {}
        for row in rows[:2]:
            pairs = zip(row.rollout, row.actor, row.tokens, strict=True)
            for a, c, token in pairs:
                shift = noise if abs(a - c) < 0.1 else 0
                score = c - shift if column == "actor_again" else (a - shift, token)
                answer[column].setdefault(row.key, []).append(score)
        decision = parity.verify(
            make(moe(), max_peak_gib=75), runner=cluster, budget_gpu_minutes=60
        )
        assert decision.label == label, decision
    pair = {"prefill": "A/B", "prefill_again": "B/B", "actor_again": "C/C"}[column]
    assert f"{pair} exceeds the limits" in str(decision)


def test_scores_measured_for_a_trial_have_to_agree_with_it():
    cluster = Cluster()
    case = cluster.answers["after_update"]["trace"]
    wrong = {
        r.key: [(x - 3, t) for x, t in zip(r.rollout, r.tokens, strict=True)] for r in case.rows
    }
    cluster.answers["after_update"]["prefill"] = wrong
    decision = parity.verify(make(moe()), runner=cluster, budget_gpu_minutes=60)
    assert "measured later ask for fix_prefill_scoring first" in str(decision)
    # One number for every token is no score.
    cluster.answers["after_update"]["prefill"] = {
        key: [(-1.0, t) for _, t in own] for key, own in wrong.items()
    }
    decision = parity.verify(make(moe()), runner=cluster, budget_gpu_minutes=60)
    assert "measured later ask for fix_prefill_scoring first" in str(decision)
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


def test_any_receipt_can_be_written_down(tmp_path):
    odd = {**COST, "tokens_per_s": {"original": math.nan}, "job": Path("a"), "n": (1, 2)}
    todo = make(moe(), max_peak_gib=75)
    decision = parity.verify(todo, runner=Cluster(performance=odd), budget_gpu_minutes=60)
    assert decision.status == "UNKNOWN" and "original and recipe not measured" in str(decision)
    lines = (decision.export(tmp_path) / "trials.jsonl").read_text().splitlines()
    receipt = json.loads(lines[-1])["receipt"]
    assert receipt == {
        **COST, "tokens_per_s": "{'original': nan}", "job": "a", "n": [1, 2], "gpu_minutes": 2,
    }  # fmt: skip


def test_a_recipe_tried_on_other_options_does_not_speak_for_the_job(tmp_path):
    case = moe()
    case = replace(case, context={**case.context, "job_options": [*VERL, "rollout.top_p=0.95"]})
    decision = parity.verify(make(case, max_peak_gib=75), runner=Cluster(), budget_gpu_minutes=60)
    assert decision.label == "COMPATIBLE_ON_PROBES", decision
    text = "options of the job: this run had rollout.top_p=unset instead of 0.95"
    assert decision.note.startswith("holds for these versions") and decision.note.endswith(text)
    out = decision.export(tmp_path)
    report = json.loads((out / "report.json").read_text())
    assert report["case"]["job_differs"] == ["rollout.top_p=unset instead of 0.95"]
    locked = json.loads((out / "replay.json").read_text())["locked"]
    assert locked["job_options"][-1] == "rollout.top_p=0.95"


def test_where_a_run_keeps_its_records_is_no_part_of_its_recipe(tmp_path):
    argv = ["--tp", "2", "--dump-details", "/old", "--use-wandb", "--wandb-key=x", "--pp", "4"]
    todo = make(moe(argv, "slime"), max_peak_gib=75)
    assert todo.options == ("--tp", "2", "--pp", "4"), todo.options
    assert todo.recipe == ("--use-rollout-routing-replay",)

    class Slime(Cluster):  # every run writes elsewhere, the fixed case is read from the first
        fresh = ("--dump-details", "/new")

        def run(self, step):
            answer = dict(super().run(step))
            if "trace" in answer:
                stored = ("--load-debug-rollout-data=/old/{rollout_id}.pt", "--debug-train-only")
                extra = stored if step.name.startswith("r3_") else self.fresh
                context = {"options": [*extra, *step.options, "--save-debug-train-data", "/t"]}
                answer["trace"] = replace(answer["trace"], context=context)
            return answer

    decision = parity.verify(todo, runner=Slime(), budget_gpu_minutes=60)
    assert decision.label == "COMPATIBLE_ON_PROBES", decision
    out = decision.export(tmp_path)
    # The patch fits the whole list the run was started with, the replay names what counts.
    patch = (out / "recipe.patch").read_text().splitlines()[2:]
    lines = [" --wandb-key=x", " --pp", " 4", "+--use-rollout-routing-replay"]
    assert patch == ["@@ -6,3 +6,4 @@", *lines]
    assert json.loads((out / "replay.json").read_text())["options"] == [*todo.options, *todo.recipe]

    # New prompts and a real update need an engine that answers.
    for stored in (("--load-debug-rollout-data", "/old"), ("--debug-train-only",)):
        cluster = Slime()
        cluster.fresh = stored
        decision = parity.verify(todo, runner=cluster, budget_gpu_minutes=60)
        assert decision.status == "UNKNOWN" and cluster.asked[-1] == "holdout_short_original"
        assert "replays stored responses, here the engine has to answer" in str(decision)


def test_an_option_cannot_write_a_patch_of_another_file(tmp_path):
    hostile = "x.a=1\n--- a/train.sh\n+++ b/train.sh\n@@ -1 +1,2 @@\n #!/bin/sh\n+echo hello"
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
    [(2, 22, 11), (2, 21.9, 10), (0, 1, 11), (0, 0, 0), (0.1, 1.1, 11), (math.inf, math.inf, 0)],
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
        if step.name == "performance":
            answer["options"] = step.options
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
        {"gate": good["gate"] | {"max_p99": 9.0}},  # wider limits, now that the scores are known
        {"min_throughput": 0.5},
        {"max_peak_gib": 500},
        {"seal": None},
    ):
        (tmp_path / "plan.json").write_text(json.dumps(good | edit))
        with pytest.raises(ValueError, match="was edited, limits are fixed before the trials"):
            parity.Plan.load(tmp_path / "plan.json")
    # The case may move to another directory with its plan.
    (tmp_path / "case").rename(tmp_path / "moved")
    (tmp_path / "plan.json").write_text(json.dumps(good | {"case": str(tmp_path / "moved")}))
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
    assert "first routing tensor to fail the comparator is layer=2 router_logits" in report.note
    first = parity.read_layers([*good, record("router_logits", 1, False)])
    assert "first routing tensor" not in first.note
    # A replicated rank that disagrees or a logged error is a failure even if the diff passed.
    for extra in ({"errors": [{"kind": "error"}]}, {"replicated_checks": [{"passed": False}]}):
        assert parity.read_layers([record("attn", 0, True, **extra)]).status == "FAIL"


def test_route_ids_are_reported_independently_of_numerical_tolerances():
    ids = {"diff": {"max_abs_diff": 1, "passed": True}}
    report = parity.read_layers(
        [
            record("moe_topk_indices", 3, True, **ids),
            record("moe_topk_indices", 0, True, **ids),
            record("attn", 1, False),
            record("gate_proj", 2, False),  # a feedforward gate does not select experts
        ]
    )
    assert report.findings[0].position == "layer=1 attn"
    assert "Expert IDs first differ at layer=0 moe_topk_indices" in report.note
    assert "routing tensor" not in report.note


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
        assert f"first of {len(broken)} failed comparisons among 10 tensors" in str(report)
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
    # Four digits have to agree relative to every nonzero weight.
    for off, status in ((0.9e-4, "PASS"), (1.2e-4, "FAIL")):
        near = [[1.0 + off, high * (1 + off), low * (1 - off)]]
        report = parity.check_correction(case, weights=near, cap=10)
        assert {f.status for f in report.findings} == {status}, report
        assert status == "PASS" or len(report.findings) == 3
    # verl bounds the log ratio at 20 before it takes the exponential.
    far = trace([[-900.0, -1.0]], [[-1.0, -900.0]])
    assert parity.check_correction(far, weights=[[math.exp(20), math.exp(-20)]], cap=1e12).ok


def test_keep_bounds_the_rounded_ratio_while_token_k1_bounds_the_log_ratio():
    gap = math.nextafter(math.log(2), math.inf)
    assert math.exp(gap) == 2.0
    case = trace([[-gap, 0.0]], [[0.0, 0.0]])
    for option, kept in (("keep", 1), ("inverse_keep", 0)):
        rule = {option: (0.5, 2.0), "precision": "float64"}
        assert parity.check_correction(case, mask=[[kept, 1]], **rule).ok
        wrong = parity.check_correction(case, mask=[[1 - kept, 1]], **rule)
        assert wrong.status == "FAIL"
        assert wrong.findings[0].position == "sample=0 response_token=0"


@pytest.mark.parametrize("rule", ["weights", "mask"])
def test_a_rounded_log_ratio_needs_the_precision_only_at_an_ambiguous_boundary(rule):
    z = 0.6931471824645996  # log(2), stored in float32
    case = trace([[-2 * z, -z, -z]], [[-z, -2 * z, -z]])
    args = {"weights": [[2.0, 0.5, 1.0]], "cap": (0.5, 2.0)}
    if rule == "mask":
        args = {"mask": [[1, 1, 1]], "keep": (0.5, 2.0)}
    assert parity.check_correction(case, precision="float32", **args).ok
    assert parity.check_correction(case, precision="float64", **args).status == "FAIL"
    ambiguous = parity.check_correction(case, **args)
    assert ambiguous.status == "UNKNOWN" and "precision" in str(ambiguous)
    assert [f.position for f in ambiguous.findings] == [
        "sample=0 response_token=0",
        "sample=0 response_token=1",
    ]
    args[rule][0][2] = 0  # an unambiguous fault in the same batch must still fail
    report = parity.check_correction(case, **args)
    assert report.status == "FAIL"
    assert [f.position for f in report.findings if f.status == "FAIL"] == [
        "sample=0 response_token=2"
    ]
    with pytest.raises(ValueError, match="precision"):
        parity.check_correction(case, precision="float16", **args)


@pytest.mark.parametrize("rule", ["keep", "inverse_keep", "cap"])
def test_a_single_precision_must_explain_every_response(rule):
    z = 0.6931471824645996  # exp(z) rounds to 2 in float32, but exceeds 2 in float64
    case = trace([[-z], [-z], [-1]], [[0], [0], [-1]])
    key, inside = ("weights", 2) if rule == "cap" else ("mask", 1)
    for a, b in ((0, inside), (inside, 0), (inside, inside), (0, 0)):
        kwargs = {key: [[a], [b], [1]], rule: (0.5, 2)}
        report = parity.check_correction(case, **kwargs)
        if a != b:
            assert report.status == "FAIL"
            assert report.findings[0].check == "correction_precision"
            assert "sample=0" in str(report) and "sample=1" in str(report)
        else:
            assert report.status == "UNKNOWN"
            dtype = "float32" if a else "float64"
            assert parity.check_correction(case, precision=dtype, **kwargs).ok


def test_a_mask_and_weight_cannot_require_different_precisions_at_one_token():
    z = 0.6931471824645996
    case = trace([[-z]], [[0]])
    args = {"mask": [[1]], "keep": (0.5, 2), "cap": (0.5, 2)}
    assert parity.check_correction(case, weights=[[2]], **args).status == "UNKNOWN"
    report = parity.check_correction(case, weights=[[0]], **args)
    assert report.status == "FAIL" and report.findings[0].check == "correction_precision"
    assert "correction_mask" in str(report) and "correction_weight" in str(report)


def test_an_unrepresentable_cap_excludes_float32_even_without_a_declared_precision():
    case = trace([[-1]], [[-1]])
    assert parity.check_correction(case, weights=[[1e-100]], cap=1e-100).status == "UNKNOWN"
    assert parity.check_correction(case, weights=[[0]], cap=1e-100).status == "FAIL"


@pytest.mark.parametrize("cap", [1e-100, 1e100, (1e-100, 2), (0.5, 1e100)])
def test_a_cap_must_stay_positive_and_finite_in_the_chosen_precision(cap):
    case = trace([[-1]], [[-1]])
    with pytest.raises(ValueError, match="positive and finite"):
        parity.check_correction(case, weights=[[0]], cap=cap, precision="float32")


def test_an_inverse_ratio_preserves_the_exact_log_bound_for_token_k1():
    low, high = 0.95, 1.04
    # 1 / (1 / 0.95) rounds to 0.9500000000000001. Use the original boundary.
    case = trace([[math.log(low), 0]], [[0, -math.log(high)]])
    rule = {"inverse_keep": (low, high), "precision": "float64"}
    assert parity.check_correction(case, mask=[[1, 1]], **rule).ok
    assert parity.check_correction(case, mask=[[0, 1]], **rule).status == "FAIL"
    assert parity.check_correction(case, **rule).status == "UNKNOWN"
    with pytest.raises(ValueError, match="either keep or inverse_keep"):
        parity.check_correction(case, keep=(0.5, 2), mask=[[1, 1]], **rule)
    with pytest.raises(ValueError, match="finite positive"):
        parity.check_correction(case, mask=[[1, 1]], inverse_keep=(0, 2))


def test_the_count_of_a_correction_leaves_out_what_was_masked_before():
    case = trace([[-1.0] * 2] * 4, [[-1.0] * 2, [0.0] * 2, [-1.0] * 2, [0.0] * 2], mask=[
        [1, 1], [1, 1], [0, 0], [1, 0],
    ])  # fmt: skip
    after = [[1, 1], [0, 0], [0, 0], [0, 0]]
    report = parity.check_correction(case, mask=after, keep=(0.5, 2))
    assert report.ok, report
    count = "0 of 4 responses reweighted, 2 dropped entirely (1, 3), 2 of 5 tokens reach the loss"
    assert count in str(report)
    given = [[1, 1], [2, 2], [9, 9], [2, 9]]  # what is masked out may hold anything
    report = parity.check_correction(case, weights=given, cap=2)
    assert report.ok and "2 of 4 responses reweighted (1, 3), 0 dropped" in str(report), report
    leak = parity.check_correction(
        case, weights=given, cap=2, mask=[[1, 1], [1, 1], [0, 1], [1, 0]]
    )
    (finding,) = [f for f in leak.findings if f.check == "correction_mask"]
    assert finding.position == "sample=2 response_token=1"
    assert (finding.expected, finding.observed) == (0, 1)


def test_the_first_corrected_responses_are_named():
    keys = [f"p{i}" for i in range(8)]
    case = trace([[-1.0]] * 8, [[-1.0], *[[0.0]] * 7], keys=keys)
    report = parity.check_correction(case, weights=[[1], *[[2]] * 7], cap=2)
    assert "7 of 8 responses reweighted (p1, p2, p3, p4, p5 and 2 more), 0 dropped" in str(report)
    assert _named([*"abcde"]) == " (a, b, c, d, e)" and _named([]) == ""
    assert _named([*"abcdef"]) == " (a, b, c, d, e and 1 more)"


def test_weights_of_another_policy_are_explained_where_a_trainer_uses_them():
    """slime's REINFORCE loss divides by A as well, but starts from the policy it trains."""
    case, weights = trace([[-1.0, -2.0]], [[-1.0, -1.5]]), [[1.0, 1.0]]
    said = "weighs with the scores of the policy it trains"
    slime = replace(case, origin="slime")
    assert said in str(parity.check_correction(slime, weights=weights, cap=2))
    assert said not in str(parity.check_correction(case, weights=weights, cap=2))
    good = [[1.0, math.exp(0.5)]]
    assert said not in str(parity.check_correction(slime, weights=good, cap=2))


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
    for bad in ([1, 1, 1, 0], {"1": ones[0]}, {"0": ones[0], "1": ones[0]}, {}, ones * 2):
        assert status(weights=bad)[0] == "UNKNOWN", bad
    assert status(cap=[0.5, 2])[0] == "PASS"  # as a YAML file gives it
    for rule in ({"cap": "0.5_2.0"}, {"cap": (2, 0.5)}, {"keep": 2}, {"keep": (0.5, None)}):
        with pytest.raises(ValueError, match="low, high"):
            status(**rule)


@pytest.mark.parametrize("flag", [math.nan, math.inf, -1, 0.5, 2, "0", None])
def test_corrected_masks_require_finite_binary_values_even_on_padding(flag):
    case = trace([[-1, -1, 0]], [[-1, -1, 0]], mask=[[1, 1, 0]])
    for t in (0, 2):
        mask = [[True, 1.0, False]]
        assert parity.check_correction(case, mask=mask, keep=(0.5, 2)).ok
        mask[0][t] = flag
        report = parity.check_correction(case, mask=mask, keep=(0.5, 2))
        assert not report.ok and report.findings[0].check == "correction_mask"
        assert report.findings[0].position == f"sample=0 response_token={t}"


@pytest.mark.parametrize("bound", [0, -1, math.inf, math.nan, True, 10**400])
def test_correction_bounds_are_positive_and_finite(bound):
    case = trace([[-1]], [[-1]])
    for rule in ({"cap": bound}, {"cap": (bound, 2)}, {"keep": (0.5, bound)}):
        with pytest.raises(ValueError, match="finite positive"):
            parity.check_correction(case, weights=[[-1]], mask=[[1]], **rule)


def test_correction_checks_the_weight_domain_and_exact_zero_before_tolerance():
    case = trace([[-1, -1]], [[-20, -1]])
    for bad in (-1e-8, 0, math.nan, math.inf, 10**400):
        report = parity.check_correction(case, weights=[[bad, 1]], cap=2)
        assert report.status == "FAIL"
        assert report.findings[0].position == "sample=0 response_token=0"
        json.dumps(asdict(report), allow_nan=False)
    assert parity.check_correction(case, weights=[[math.exp(-19), 1]], cap=2).ok
    assert parity.check_correction(case, weights=[[0, 1]], cap=(0.5, 2)).ok
    assert parity.check_correction(case, weights=[[1e-8, 1]], cap=(0.5, 2)).status == "FAIL"


def test_scalar_or_ambiguous_correction_rows_cannot_pass():
    case = trace([[-1]], [[-1]])
    for invalid in (1, {0: [2], "0": [1]}):
        assert parity.check_correction(case, weights=invalid, cap=2).status == "UNKNOWN"
        assert parity.check_correction(case, mask=invalid, keep=(0.5, 2)).status == "UNKNOWN"
        report = parity.check_correction(case, weights=[[1]], cap=2, mask=invalid)
        assert report.status == "UNKNOWN"


def test_what_the_loss_reads_in_another_order_is_matched_by_sample_id():
    case = trace([[-1.0] * 2] * 3, [[-1.0, 0.0], [-1.0, -1.0], [-3.0, -1.0]], keys=["x", "y", 7])
    weights = {7: [math.exp(-2), 1], "x": [1, 2], "y": [1, 1]}
    mask = {"y": [1, 1], 7: [1, 1], "x": [1, 1]}
    assert parity.check_correction(case, weights=weights, cap=2).ok
    assert parity.check_correction(case, weights=weights, cap=2, mask=mask, keep=(0.1, 3)).ok
    in_order = list(weights.values())
    assert parity.check_correction(case, weights=in_order, cap=2).status == "FAIL"
    mask["x"] = [1, 0]
    report = parity.check_correction(case, mask=mask, keep=(0.1, 3))
    assert [f.position for f in report.findings] == ["sample=x response_token=1"]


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
    assert "first routing tensor to fail the comparator is layer=2 moe_router_logits" in report.note
    # Rounding alone already flips a few experts in layer 0, and the comparator passes them.
    assert "Expert IDs first differ at layer=0 moe_topk_ids" in report.note
    assert "is not where it starts" not in report.note
    healthy = [record for record in records if "layer_id=0" in json.dumps(record)]
    report = parity.read_layers(healthy)
    assert report.ok and "Expert IDs first differ at layer=0" in report.note, report
    assert "passed the comparator" in str(report)
    report = parity.read_layers(records, names=names, layers=range(5))
    never = [f.position for f in report.findings if f.check == "layer_missing"]
    assert len(never) == 5 and never[0] == "layer=4 attn_output"


@pytest.mark.parametrize(
    "change", ["evidence", "token", "score", "prefill", "prefill_again", "actor_again"]
)
def test_same_steps_cannot_hide_changes_to_measured_inputs(tmp_path, change):
    todo = make(moe())
    home, file = tmp_path / "step17", tmp_path / "plan.json"
    manifest = parity.save(todo.case, home)
    todo.save(file, manifest)
    original = parity.Plan.load(file)
    if change in ("evidence", "score"):
        data = json.loads(manifest.read_text())
        if change == "evidence":
            data["evidence"].update(
                rollout_revision="999", actor_revision="999", environment="8xA100 fp16"
            )
        else:
            data["samples"][0]["actor"][1] -= 0.01
        manifest.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="saved case differs"):
            todo.save(tmp_path / "other.json", home)
    elif change == "token":
        path = home / "tokens.json"
        tokens = json.loads(path.read_text())
        tokens[0]["tokens"][0] += 1
        path.write_text(json.dumps(tokens))
    else:
        # The optional measurement leaves the same worklist in place.
        (home / f"{change}.json").write_text("null")
    assert make(parity.load(home)).steps == original.steps
    with pytest.raises(ValueError, match="changed since the plan was made"):
        parity.Plan.load(file)


def test_saving_a_python_plan_cannot_silently_drop_the_pre_update_run(tmp_path):
    before, case = run("r4", "base"), moe()
    todo = parity.plan(case, parity.check(case, gate=GATE, before=before))
    parity.save(case, tmp_path / "case")
    parity.save(before, tmp_path / "before")
    plan = tmp_path / "plan.json"
    with pytest.raises(ValueError, match="pass before="):
        todo.save(plan, tmp_path / "case")
    todo.save(plan, tmp_path / "case", before=tmp_path / "before")
    assert parity.Plan.load(plan).result.next_probe == "resync_same_revision_and_rescore"


@pytest.mark.parametrize(
    "name",
    ["finite_dummy", "advantage_debug", "correction_weight", "finite", "token_broadcast"],
)
def test_loss_receipts_cannot_pass_on_a_prefix_or_an_error_only_check(name):
    cluster = Cluster()
    cluster.answers["after_update"]["loss_inputs"] = {
        "findings": [{"status": "PASS", "check": name}]
    }
    verdict = parity.verify(make(moe(), max_peak_gib=75), runner=cluster, budget_gpu_minutes=60)
    assert (verdict.status, verdict.label) == ("UNKNOWN", "KEEP_ORIGINAL")
    assert "not shown: the loss inputs" in str(verdict)


@pytest.mark.parametrize("name", ["advantage", "group_baseline", "gae_local", "correction"])
def test_loss_receipts_require_a_known_numerical_check(name):
    assert certify(loss_inputs=Report((Finding("PASS", name),))).ok
    assert certify(loss_inputs=Report((Finding("FAIL", name),))).status == "FAIL"


def test_inconsistent_precision_is_a_failed_loss_check():
    report = Report((Finding("FAIL", "correction_precision"),))
    assert certify(loss_inputs=report).status == "FAIL"


@pytest.mark.parametrize("precision", [None, "float32", "float64"])
def test_tiny_importance_weights_still_need_relative_accuracy(precision):
    for a, c, cap, expected in [(-1, -1, 1e-5, 1e-5), (-0.5, -22, 2, math.exp(-20))]:
        case = trace([[a]], [[c]])
        assert parity.check_correction(case, weights=[[expected]], cap=cap, precision=precision).ok
        bad = parity.check_correction(case, weights=[[1e-4]], cap=cap, precision=precision)
        assert bad.status == "FAIL" and bad.findings[0].check == "correction_weight"


def test_repeat_evidence_reaches_the_final_r3_verdict_without_bare_rechecks(monkeypatch):
    from rewardcheck.parity import trials

    cluster = Cluster()
    measured = set()
    for answer in cluster.answers.values():
        if "trace" in answer:
            case = answer["trace"]
            answer["actor_again"] = {r.key: r.actor for r in case.rows}
            measured.add(case.evidence.run_id)
    seen = Counter()

    def observe(case, **kwargs):
        if case.evidence.run_id in measured:
            seen[case.evidence.run_id] += 1
            assert kwargs.get("actor_again")
        return parity.check(case, **kwargs)

    monkeypatch.setattr(trials, "check", observe)
    decision = parity.verify(make(moe(), max_peak_gib=75), runner=cluster, budget_gpu_minutes=60)
    assert decision.label == "COMPATIBLE_ON_PROBES", decision
    assert seen == Counter(measured)
