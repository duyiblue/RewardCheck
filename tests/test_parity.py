import json
import math
import random
import struct
from dataclasses import replace

import pytest
from parity_data import EVIDENCE, GATE, mismatch, scores, trace

from rewardcheck import parity


def check(a, c, ids=None, prompts=None, gate=GATE, mask=None, **kwargs):
    return parity.check(trace(a, c, ids, prompts, mask=mask), gate=gate, **kwargs)


def names(report):
    return {finding.check for finding in report.findings if finding.status != "PASS"}


def test_the_token_that_moved_is_named_and_prefill_picks_the_side():
    batch = {
        "responses": [[31, 32, 33, 34]],
        "response_mask": [[1, 1, 1, 1]],
        "rollout_log_probs": [[-1.0, -1.0, -1.0, -1.0]],
        "old_log_probs": [[-1.0, -1.0, -2.0, -1.0]],
    }
    case = parity.from_verl(batch, keys=["case"], evidence=EVIDENCE)
    gate = parity.Gate(max_p99=0.15, max_tail_rate=0.05, ratio=2, min_tokens=4)
    result = parity.check(case, gate=gate)
    assert (result.status, result.worst) == ("FAIL", "sample=case response_token=2")
    assert result.next_probe == "collect_prefill_B_and_repeats"
    assert result.first == {"case": 2} and not result.ok
    token = next(f for f in result.as_report().findings if f.check == "parity_token")
    assert (token.expected, token.observed) == (-1.0, -2.0)
    b = {"case": [(-1.01, t) for t in batch["responses"][0]]}
    result = parity.check(case, gate=gate, prefill=b)
    assert result.next_probe == "check_weights_then_compare_layers_and_routing"
    b = {"case": [(x, t) for x, t in zip([-1, -1, -1.99, -1], batch["responses"][0], strict=True)]}
    result = parity.check(case, gate=gate, prefill=b)
    assert result.next_probe == "compare_score_definition_first_token_and_cache"


def test_healthy_noise_passes_and_the_report_says_what_was_measured():
    for seed in range(20):
        result = check(*scores(seed=seed))
        assert result.ok, result
    assert result.next_probe == "" and "p99" in str(result) and "weights=17" in result.boundary
    assert {"all tokens", "first tokens", "later tokens", "last tokens"} <= set(result.metrics)
    assert sum(name.startswith("prefix") for name in result.metrics) == 2


@pytest.mark.parametrize(
    ("change", "probe", "text"),
    [
        ({"source": "unknown"}, "collect_frozen_recompute", "not recorded: which pass"),
        ({"source": "bypass_copy"}, "collect_frozen_recompute", "reused the engine's scores"),
        ({"source": "live_forward"}, "collect_frozen_recompute", "an update had already moved"),
        ({"inputs_matched": None}, "compare_input_ids", "read the same prompt and tokens"),
        ({"rollout_revision": None}, "record_weight_revisions", "weight revision of the engine"),
        ({"actor_revision": None}, "record_weight_revisions", "weight revision of the trainer"),
        ({"actor_revision": "18"}, "resync_same_revision_and_rescore", "17, the trainer scored"),
        (
            {"raw_t1_unfiltered": None},
            "recapture_raw_scores_at_temperature_1",
            "not recorded: were scores taken at temperature 1",
        ),
        (
            {"raw_t1_unfiltered": False},
            "recapture_raw_scores_at_temperature_1",
            "penalties shaped the scores",
        ),
    ],
)
def test_missing_evidence_never_passes(change, probe, text):
    a, c, ids, prompts = scores()
    evidence = replace(EVIDENCE, **change)
    for trainer in (a, c, [[x - 3 for x in row] for row in c]):  # equal, close and far off
        result = parity.check(trace(a, trainer, ids, prompts, evidence=evidence), gate=GATE)
        assert result.status == "UNKNOWN" and result.next_probe == probe
        assert text in str(result)
        assert "measured but not judged" in result.note and result.worst


@pytest.mark.parametrize("filler", ["", " ", "None", "null", "nan", "unknown", "default"])
def test_a_filler_is_not_evidence(filler):
    a, c, ids, prompts = scores()
    evidence = replace(EVIDENCE, rollout_revision=filler, actor_revision=filler)
    result = parity.check(trace(a, c, ids, prompts, evidence=evidence), gate=GATE)
    assert (result.status, result.next_probe) == ("UNKNOWN", "record_weight_revisions")
    evidence = replace(EVIDENCE, raw_t1_unfiltered=None, transform=filler)
    assert parity.check(trace(a, c, ids, prompts, evidence=evidence), gate=GATE).status == "UNKNOWN"


def test_revisions_are_compared_by_name():
    a, c, ids, prompts = scores()
    evidence = replace(EVIDENCE, rollout_revision=17, actor_revision=" 17 ")
    assert parity.check(trace(a, c, ids, prompts, evidence=evidence), gate=GATE).ok
    for wrong in (True, 17.0, ["17"]):
        with pytest.raises(TypeError, match="rollout_revision must be a name"):
            replace(EVIDENCE, rollout_revision=wrong)


def test_a_broken_promise_is_a_failure():
    a, c, ids, prompts = scores()
    late = replace(EVIDENCE, actor_revision="18", synchronous=True)
    result = parity.check(trace(a, c, ids, prompts, evidence=late), gate=GATE)
    assert result.status == "FAIL" and "promises equal weights" in str(result)
    split = replace(EVIDENCE, inputs_matched=False)
    result = parity.check(trace(a, c, ids, prompts, evidence=split), gate=GATE)
    assert (result.status, result.next_probe) == ("FAIL", "fix_first_input_divergence")


def test_bit_identical_scores_need_a_promise():
    a, _, ids, prompts = scores()
    result = check(a, a, ids, prompts)
    assert result.status == "UNKNOWN" and "bit-identical" in str(result)
    exact = replace(EVIDENCE, bitwise=True)
    assert parity.check(trace(a, a, ids, prompts, evidence=exact), gate=GATE).ok
    few = trace([[-0.11, -0.69, -0.02, -1.20]], [[-0.11, -0.69, -0.02, -1.20]])
    assert parity.check(few, gate=replace(GATE, min_tokens=4)).status == "UNKNOWN"
    # One response that was copied while the others were scored again.
    _, c, *_ = scores()
    result = check(a, [a[0], *c[1:]], ids, prompts)
    assert result.status == "UNKNOWN" and "1 of 16 responses are bit-identical" in str(result)


@pytest.mark.parametrize("revision", ["17", None])
def test_two_rows_out_of_place_do_not_hide_in_a_large_batch(revision):
    """They are 1.6% of the tokens, which the limits forgive."""
    a, c, ids, prompts = scores(responses=128, tokens=60, seed=2)
    evidence = replace(EVIDENCE, rollout_revision=revision)

    def judge(actor):
        width = [(list(row) + [-0.7] * 60)[: len(own)] for row, own in zip(actor, a, strict=True)]
        return parity.check(trace(a, width, ids, prompts, evidence=evidence), gate=GATE)

    turned = list(c)
    turned[3], turned[9] = c[9], c[3]
    result = judge(turned)
    assert result.status == "FAIL" and result.next_probe == "fix_token_or_row_alignment"
    assert "2 responses fit another response, 3 has those of 9" in str(result)
    assert result.worst.startswith("sample=3")
    late = [[-0.5, *row[:-1]] if i == 5 else row for i, row in enumerate(c)]
    result = judge(late)
    assert "the trainer's scores of response 5 belong to the previous token" in str(result)
    assert result.worst.startswith("sample=5")
    assert judge(c).status == ("PASS" if revision else "UNKNOWN")


def test_known_weights_let_a_short_swap_be_named():
    """Eight tokens, most of them certain. Weights nobody recorded might explain that as well."""
    named = {"17": 0, None: 0}
    for seed in range(20):
        rng = random.Random(seed)
        a = [
            [-rng.expovariate(20 if rng.random() < 0.7 else 0.7) for _ in range(8)]
            for _ in range(30)
        ]
        c = [[min(0.0, x + rng.gauss(0, 0.01)) for x in row] for row in a]
        c[3], c[5] = c[5], c[3]
        for revision in named:
            evidence = replace(EVIDENCE, rollout_revision=revision)
            result = parity.check(trace(a, c, evidence=evidence), gate=GATE)
            named[revision] += "fit another response, 3 has those of 5" in str(result)
    assert named["17"] >= 10 and named["17"] > named[None] + 3, named


def test_newer_weights_are_not_taken_for_a_misplaced_row():
    """Short answers often look alike, so a fit between two of them proves nothing."""
    late = replace(EVIDENCE, actor_revision="18")
    a = [[-0.01] * 6 + [-1.0, -1.2], [-0.01] * 8]
    result = parity.check(trace(a, [[-0.01] * 8, [-0.02] * 8], evidence=late), gate=GATE)
    assert result.status == "UNKNOWN" and result.next_probe.startswith("resync"), result
    # Weights that have learned from these answers like all of them better, whatever was drawn.
    a, _, ids, prompts = scores(responses=64, tokens=30)
    learned = [[0.8 * x for x in row] for row in a]
    result = parity.check(trace(a, learned, ids, prompts, evidence=late), gate=GATE)
    assert result.status == "UNKNOWN", result
    same = replace(EVIDENCE, actor_revision=None)  # a frozen pass cannot have learned from them
    result = parity.check(trace(a, learned, ids, prompts, evidence=same), gate=GATE)
    assert result.status == "UNKNOWN" and "unusually high ratios" in str(result), result


def test_limits_are_needed_and_only_apply_where_they_were_taken():
    a, c, ids, prompts = scores()
    result = check(a, c, ids, prompts, gate=None)
    assert result.status == "UNKNOWN" and result.next_probe == "calibrate_on_healthy_runs"
    assert "measured but not judged" in result.note and "tokens beyond x2," in result.note
    plain = parity.Gate(0.1, 0.01)
    assert (plain.ratio, plain.min_tokens, plain.min_prompts) == (2, 256, 8)
    here = replace(GATE, environment="8xA100 bf16")
    assert check(a, c, ids, prompts, gate=here).status == "UNKNOWN"
    same = replace(EVIDENCE, environment="8xA100 bf16")
    assert parity.check(trace(a, c, ids, prompts, evidence=same), gate=here).ok
    few = check(a[:1], c[:1], ids[:1], prompts[:1], gate=replace(GATE, min_tokens=100))
    assert few.status == "UNKNOWN" and few.next_probe == "collect_more_responses"
    assert check(a, c, ids, prompts, gate=replace(GATE, min_prompts=16)).ok
    shared = [prompts[0]] * len(prompts)
    two = replace(GATE, min_prompts=2)
    for given, text in (((ids, shared), "1 independent"), ((), "0 independent prompts on record")):
        result = check(a, c, *given, gate=two)
        assert (result.status, result.next_probe) == ("UNKNOWN", "collect_more_responses")
        assert text in str(result) and "a pass needs at least 2" in str(result)
        # A contradiction needs no second prompt to be one.
        off = [[x - 1 for x in row] for row in a]
        assert check(a, off, *given, gate=two).status == "FAIL"
    nan = math.nan
    for bad in (
        *({"max_p99": 0}, {"ratio": 1}, {"max_tail_rate": 1}, {"max_gap": 0.1}),
        *({"max_p99": nan}, {"ratio": nan}, {"max_tail_rate": nan}, {"max_gap": nan}),
        *({"min_tokens": nan}, {"min_tokens": 0}, {"min_prompts": nan}),
    ):
        with pytest.raises(ValueError):
            replace(GATE, **bad)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 0.5])
@pytest.mark.parametrize("side", ["rollout", "actor"])
def test_a_value_that_is_no_log_probability_fails_whatever_the_evidence(value, side):
    a, c, ids, prompts = scores()
    (a if side == "rollout" else c)[3][7] = value
    for evidence in (EVIDENCE, parity.Evidence()):
        result = parity.check(trace(a, c, ids, prompts, evidence=evidence), gate=GATE)
        assert result.status == "FAIL" and result.next_probe == "fix_invalid_scores"
        bad = [f.position for f in result.findings if f.check == "parity_value"]
        assert bad == ["sample=3 response_token=7"] and result.first == {"3": 7}


def test_masked_tokens_are_not_compared():
    a, c, ids, prompts = scores()
    mask = [[1] * len(row) for row in a]
    for t in range(5, 15):
        a[2][t], c[2][t], mask[2][t] = None, 40.0, 0
    assert parity.check(trace(a, c, ids, prompts, mask=mask), gate=GATE).ok
    mask[4], scored = [0] * len(mask[4]), a[4]
    a[4], c[4] = [None] * len(a[4]), [-9.0] * len(c[4])
    result = parity.check(trace(a, c, ids, prompts, mask=mask), gate=GATE)
    assert result.ok and "1 fully masked" in result.boundary
    # The engine did sample this response, and the trainer has no score of its own for it.
    a[4] = scored
    result = parity.check(trace(a, c, ids, prompts, mask=mask), gate=GATE)
    assert (result.status, result.next_probe) == ("UNKNOWN", "complete_the_capture"), result
    assert "the first at sample=4 response_token=0. With them this case does not" in str(result)
    a[4] = [None] * len(a[4])
    empty = [[0] * len(row) for row in a]
    assert parity.check(trace(a, c, ids, prompts, mask=empty), gate=GATE).status == "UNKNOWN"
    a[1][3] = None
    result = parity.check(trace(a, c, ids, prompts, mask=mask), gate=GATE)
    assert result.status == "UNKNOWN" and result.next_probe == "complete_the_capture"


def test_a_defect_in_few_tokens_does_not_drown_in_the_batch():
    def broken(edit):
        a, c, ids, prompts = scores(responses=32, tokens=300, seed=5)
        edit(a, c)
        result = check(a, c, ids, prompts)
        assert result.status == "FAIL", result
        assert not {"parity_p99", "parity_tail"} & names(result)  # the average looks fine
        return result

    def first(a, c):
        for x, y in zip(a, c, strict=True):
            y[0] = x[0] - 1.5

    def last(a, c):
        for x, y in zip(a[::4], c[::4], strict=True):
            y[-1] = x[-1] - 2

    def stretch(a, c):
        c[9][60:80] = [x - 1 - 2 * (t == 71) for t, x in enumerate(a[9][60:80], 60)]

    def told(result, name, text, size):
        (found,) = [f for f in result.findings if f.check == name]
        rest = result.metrics["all tokens"].tokens - size
        assert found.reason == f"{text} are off by more than 0.693, against 0 of the other {rest}"
        return found.position

    result = broken(first)
    assert set(result.first.values()) == {0} and len(result.first) == 32
    assert told(result, "parity_slice", "32 of 32", 32) == "first tokens"
    tokens = [f.reason for f in result.findings if f.check == "parity_token"]
    assert tokens == ["the only token off by more than 0.693"] * 32
    result = broken(last)
    assert told(result, "parity_slice", "8 of 32", 32) == "last tokens"
    result = broken(stretch)
    where = told(result, "parity_stretch", "20 of 20 tokens in this stretch", 20)
    assert where == "sample=9 response_token=60..79" and result.first == {"9": 60}
    token = next(f for f in result.findings if f.check == "parity_token")
    assert token.reason == (
        "first of 20 tokens off by more than 0.693, the largest is -3 at response_token=71"
    )


def test_an_observation_starts_a_new_span():
    a, c, ids, prompts = scores(responses=32, tokens=200, seed=2)
    mask = [[1] * len(row) for row in a]
    for i, row in enumerate(mask):
        row[40:50] = [0] * 10
        c[i][50] = a[i][50] - 2  # the first token after the tool reply
    result = parity.check(trace(a, c, ids, prompts, mask=mask), gate=GATE)
    assert result.status == "FAIL" and set(result.first.values()) == {50}


def test_declared_buckets_are_held_to_the_same_limits():
    a, c, ids, prompts = scores(responses=40, tokens=200, seed=1)
    keys = [str(i) for i in range(40)]
    buckets = {key: "long" if int(key) < 4 else "short" for key in keys}
    for i in range(4):
        c[i][::12] = [x - 1 for x in a[i][::12]]
    case = trace(a, c, ids, prompts, keys=keys, buckets=buckets)
    result = parity.check(case, gate=GATE)
    assert {f.position for f in result.findings if f.check == "parity_tail"} == {"bucket long"}
    assert set(result.first) == {"0", "1", "2", "3"}
    # Too few tokens to be judged is not a pass, not even when everything else is fine.
    a, c, ids, prompts = scores(responses=40, tokens=200, seed=1)
    case = trace(a, c, ids, prompts, buckets={7: "long"})
    size = len(a[7])
    assert parity.check(case, gate=replace(GATE, min_tokens=size)).ok
    result = parity.check(case, gate=replace(GATE, min_tokens=size + 1))
    assert result.status == "UNKNOWN" and f"bucket long has {size} tokens" in str(result)
    assert result.next_probe == "collect_more_responses"
    masked = [[int(i != 7)] * len(row) for i, row in enumerate(a)]
    case = trace(a, c, ids, prompts, mask=masked, buckets={7: "long"})
    assert "bucket long has 0 tokens" in str(parity.check(case, gate=GATE))


def test_a_single_wild_token_is_reported_and_can_be_forbidden():
    a, c, ids, prompts = scores(responses=16, tokens=400)
    c[5][33] = a[5][33] - 12
    result = check(a, c, ids, prompts)
    assert result.ok and result.worst == "sample=5 response_token=33" and "-12" in str(result)
    result = check(a, c, ids, prompts, gate=replace(GATE, max_gap=5))
    assert result.status == "FAIL" and result.first == {"5": 33}
    assert "the only token off by more than 0.693" in str(result)
    c[5][40] = a[5][40] - 6
    assert "first of 2 tokens off" in str(check(a, c, ids, prompts, gate=replace(GATE, max_gap=5)))


def test_smaller_gaps_count_only_where_they_broke_a_limit():
    a, c, ids, _ = scores(responses=1, tokens=2000, seed=2)
    for n in range(8):  # four doubled scores, and four gaps between the two limits
        a[0][10 * n], c[0][10 * n] = -2.0, -2.0 + (-1) ** n * (1.0 if n < 4 else 0.3)
    result = check(a, c, ids, gate=replace(GATE, max_tail_rate=0.001))
    assert names(result) == {"parity_tail", "parity_token"}, result
    assert result.beyond == tuple(("0", 10 * n) for n in range(4))


def test_known_conventions_are_named():
    a, c, ids, prompts = scores(responses=12, tokens=120, seed=3)
    later = check(a, [[*row[1:], -0.5] for row in c], ids, prompts)
    assert "belongs to the next token" in later.note
    earlier = check(a, [[-0.5, *row[:-1]] for row in c], ids, prompts)
    assert "belongs to the previous token" in earlier.note
    size = min(map(len, a))
    a2, c2 = [row[:size] for row in a], [row[:size] for row in c]
    c2[2], c2[7] = c2[7], c2[2]
    swapped = check(a2, c2)
    assert "2 responses fit another response, 2 has those of 7" in swapped.note
    for result in (later, earlier, swapped):  # no paid step is needed to act on these
        assert result.next_probe == "fix_token_or_row_alignment"
    real = [[x - 1 - t / 100 if t % 5 == 0 else x for t, x in enumerate(row)] for row in c]
    zero = [[0.0 if t % 5 == 0 else x for t, x in enumerate(row)] for row in a]
    blank = check(zero, real, ids, prompts)
    assert "the engine reports exactly 0" in blank.note
    assert blank.next_probe == "fix_invalid_scores"
    grown = [
        [x - (1.5 if len(p) + t >= 100 else 0) for t, x in enumerate(row)]
        for row, p in zip(a, prompts, strict=True)
    ]
    assert "until 100 tokens come before it" in check(a, grown, ids, prompts).note
    rare = [
        [x - (1.5 if len(p) + t >= 100 and t % 3 == 0 else 0) for t, x in enumerate(row)]
        for row, p in zip(a, prompts, strict=True)
    ]
    result = check(a, rare, ids, prompts)  # most of the tokens after it are fine
    assert result.status == "FAIL" and "come before it" not in result.note


def test_a_filter_too_mild_for_any_limit_shows_in_the_mean_ratio():
    a, c, ids, prompts = scores(responses=16, tokens=160, seed=6)
    rng = random.Random(0)
    kept = [[max(math.exp(x), rng.uniform(0.9, 1)) for x in row] for row in c]  # top-p 0.9
    cut = [
        [x - math.log(m) for x, m in zip(row, mass, strict=True)]
        for row, mass in zip(c, kept, strict=True)
    ]
    result = check(cut, c, ids, prompts)
    assert result.status == "UNKNOWN" and names(result) == {"parity_mean"} and not result.first
    assert result.next_probe == "recapture_raw_scores_at_temperature_1"
    ratios = [
        math.exp(y - x)
        for ours, theirs in zip(cut, c, strict=True)
        for x, y in zip(ours, theirs, strict=True)
    ]
    mean = sum(ratios) / len(ratios)
    (found,) = [f for f in result.findings if f.check == "parity_mean"]
    assert found.expected == 1.0 and found.observed == pytest.approx(mean)
    assert "top-p" in found.reason and "selection" in found.reason
    wild = [list(row) for row in c]
    wild[2][5] = cut[2][5] - 3  # one odd token does not hide what all the others show
    assert "a low ratio" in str(check(cut, wild, ids, prompts))
    # The other way round the engine sampled freely and recorded something else.
    result = check([[x - 0.1 for x in row] for row in a], c, ids, prompts)
    assert names(result) == {"parity_mean"} and "unusually high ratios" in str(result)
    assert result.next_probe == "compare_score_definition_first_token_and_cache"
    # Other weights move single tokens far and leave the mean where it was.
    result = check(*mismatch(a, c), ids, prompts)
    assert result.status == "FAIL" and "parity_mean" not in names(result)
    assert result.next_probe == "collect_prefill_B_and_repeats"
    # A defect in the first tokens is no filter, although it lowers the mean of the batch.
    a, c, ids, prompts = scores(responses=256, tokens=40, seed=7)
    late = [[ours[0] - 2.5, *theirs[1:]] for ours, theirs in zip(a, c, strict=True)]
    result = check(a, late, ids, prompts)
    assert result.status == "FAIL" and "parity_mean" not in names(result)


@pytest.mark.parametrize("keep", [0.9, 0.8, 0.6, 0.4])
def test_a_filter_is_named_however_strong_it_is(keep):
    """The engine draws from the likeliest tokens that hold this share, the trainer scores all."""
    rng = random.Random(1)
    a, c = [[] for _ in range(12)], [[] for _ in range(12)]
    for ours, theirs in zip(a, c, strict=True):
        for _ in range(100):
            sizes = sorted((math.exp(rng.gauss(0, 1.2)) for _ in range(8)), reverse=True)
            odds = [x / sum(sizes) for x in sizes]
            kept = next(n for n in range(1, 9) if sum(odds[:n]) >= keep or n == 8)
            (p,) = rng.choices(odds[:kept], odds[:kept])
            ours.append(math.log(p / sum(odds[:kept])))
            theirs.append(math.log(p) + rng.gauss(0, 0.005))
    result = check(a, c)
    assert result.status == ("UNKNOWN" if keep == 0.9 else "FAIL")
    assert result.next_probe == "recapture_raw_scores_at_temperature_1"
    assert "top-p" in str(result) and "selection" in str(result), result
    assert not result.note, result  # nor does a temperature explain it
    ids = [[7] * len(row) for row in a]  # the engine's prefill knows no filter
    raw = check(a, c, ids, prefill=b_of(c, ids))
    assert raw.next_probe == result.next_probe and "temperature near" not in raw.note
    # Where one token is left the engine scores it 0, which is no reason to look for a placeholder.
    assert ("or the only token a filter left" in str(result)) == (keep < 0.5), result


@pytest.mark.parametrize("temperature", [0.6, 0.8, 1.25])
def test_a_temperature_on_one_side_is_estimated(temperature):
    rng = random.Random(1)
    a, c = [], []
    for _ in range(12):
        margins = [rng.uniform(0.5, 6) for _ in range(100)]
        lost = [rng.random() > 1 / (1 + math.exp(-x / temperature)) for x in margins]
        signed = [-x if other else x for x, other in zip(margins, lost, strict=True)]
        a.append([-math.log1p(math.exp(-x / temperature)) for x in signed])
        c.append([-math.log1p(math.exp(-x)) for x in signed])
    result = check(a, c)
    assert result.status == "FAIL" and f"temperature near {temperature:.2f}" in result.note
    assert result.next_probe == "recapture_raw_scores_at_temperature_1"
    assert "parity_mean" not in names(result)
    ids = [[7] * len(row) for row in a]
    raw = check(a, c, ids, prefill=b_of(c, ids))
    assert raw.next_probe == result.next_probe and "agrees with the trainer" in raw.note
    # A and B can agree while only C used a temperature. Keep both clues.
    same = check(a, c, ids, prefill=b_of(a, ids))
    assert same.next_probe == result.next_probe
    assert "temperature near" in same.note and "agrees with the engine" in same.note


def test_scores_rounded_to_half_precision_are_named():
    def bf16(x):
        (bits,) = struct.unpack(">I", struct.pack(">f", x))
        return struct.unpack(">f", struct.pack(">I", bits & 0xFFFF0000))[0]

    a, c, ids, prompts = scores(responses=12, tokens=120, seed=4)
    coarse = [[bf16(x - 0.2 * (t % 3)) for t, x in enumerate(row)] for row in c]
    assert "trainer is a bfloat16 number" in check(a, coarse, ids, prompts).note


def test_repeats_come_before_the_choice_of_a_side():
    a, c, ids, prompts = scores(responses=8, tokens=100)
    c = [[x - 1 for x in row] for row in c]
    b = {str(i): list(zip(row, ids[i], strict=True)) for i, row in enumerate(a)}
    drift = {key: [(x - 0.8, t) for x, t in row] for key, row in b.items()}
    noisy = check(a, c, ids, prompts, prefill=b, prefill_again=drift)
    assert noisy.next_probe == "stabilize_engine_then_repeat" and "parity_repeat" in names(noisy)
    again = {str(i): [x + 0.9 for x in row] for i, row in enumerate(c)}
    noisy = check(a, c, ids, prompts, prefill=b, actor_again=again)
    assert noisy.next_probe == "stabilize_trainer_then_repeat"
    calm = {str(i): row for i, row in enumerate(c)}
    settled = check(a, c, ids, prompts, prefill=b, prefill_again=b, actor_again=calm)
    assert settled.next_probe == "check_weights_then_compare_layers_and_routing"
    assert settled.metrics["B/B"].largest == 0 and settled.metrics["B/C"].p99 > 0.9
    between = {key: [(x - 0.5, t) for x, t in row] for key, row in b.items()}
    split = check(a, c, ids, prompts, prefill=between)
    assert split.next_probe == "shrink_to_one_sample_and_recapture"


@pytest.mark.parametrize(
    ("close", "probe", "text"),
    [
        ("AAAAAAAAMM", "check_weights", "agrees with the engine's record at 8 of 10 tokens"),
        ("CCCCCCCCAA", "compare_score", "agrees with the trainer at 8 of 10 tokens"),
        ("AAAAAAACCC", "shrink_to_one", "near the engine's record at 7 and near the trainer at 3"),
        ("CCCCCCCAAM", "shrink_to_one", "near the engine's record at 2 and near the trainer at 7"),
        ("MMMMMMMMMM", "shrink_to_one", "near the engine's record at 0 and near the trainer at 0"),
        ("aaaaaaaaMM", "check_weights", "agrees with the engine's record at 8 of 10 tokens"),
        ("ccccccccMM", "compare_score", "agrees with the trainer at 8 of 10 tokens"),
    ],
)
def test_four_tokens_in_five_have_to_agree_on_the_side(close, probe, text):
    """Ten tokens beyond the limit, each with a prefill near A, near C or in the middle.

    A small letter is off by a little less than half of the limit.
    """
    a, c, ids, _ = scores(responses=1, tokens=400, seed=2)
    b, off = list(a[0]), 0.45 * GATE.max_p99
    for n, side in enumerate(close):
        t = 10 * n
        a[0][t], c[0][t] = -2.0, -3.0 if n % 2 else -1.0
        places = {"A": a[0][t], "C": c[0][t], "M": (a[0][t] + c[0][t]) / 2}
        b[t] = places[side.upper()] + off * side.islower()
    result = check(a, c, ids, prefill=b_of([b], ids), gate=replace(GATE, max_tail_rate=0.01))
    assert len(result.beyond) == 10 and result.next_probe.startswith(probe), result
    assert text in result.note, result


@pytest.mark.parametrize(("restless", "probe"), [(1, "check_weights"), (2, "stabilize_engine")])
def test_one_token_in_five_that_does_not_repeat_itself_is_enough(restless, probe):
    a, c, ids, _ = scores(responses=1, tokens=400, seed=2)
    for n in range(10):
        a[0][10 * n] = -2.0 if n else -2.9
        c[0][10 * n] = a[0][10 * n] + (-1.0 if n % 2 else 1.0)
    again = list(a[0])
    for n in range(10):  # less than half of the gap is no unrest
        again[10 * n] -= 0.6 + n / 10 if n < restless else 0.45
    again[5] -= 3  # not one of the tokens that failed
    later = {"prefill": b_of(a, ids), "prefill_again": b_of([again], ids)}
    result = check(a, c, ids, **later, gate=replace(GATE, max_tail_rate=0.01))
    assert result.next_probe.startswith(probe), result
    if restless == 2:
        (found,) = [f for f in result.findings if f.check == "parity_repeat"]
        assert "by half the gap or more at 2 of 10 tokens" in found.reason
        assert found.position == "sample=0 response_token=10"  # the one that moved the most
        assert found.observed - found.expected == pytest.approx(-0.7)


def test_prefill_that_scored_other_tokens_is_set_aside():
    a, c, ids, prompts = scores(responses=8, tokens=100)
    a, c = mismatch(a, c)
    wrong = {"0": [(-1.0, t + (n in (4, 9))) for n, t in enumerate(ids[0])], "ghost": [(-1.0, 3)]}
    wrong["1"] = [(-1.0, 5)]
    result = check(a, c, ids, prompts, prefill=wrong)
    found = {f.position: f.reason for f in result.findings if f.check == "parity_prefill"}
    assert "not name the token sampled here" in found["sample=0 response_token=4"]
    assert str(ids[0][4]) not in found["sample=0 response_token=4"]  # reports are passed on
    assert "unknown sample" in found["sample=ghost"] and "1 scores" in found["sample=1"]
    assert len(found) == 3
    assert result.next_probe == "collect_prefill_B_and_repeats"
    lost = [
        (None if n in (4, 9) else x, t) for n, (x, t) in enumerate(zip(a[0], ids[0], strict=True))
    ]
    assert "no score from the prefill here" in str(check(a, c, ids, prompts, prefill={"0": lost}))
    result = check(a, c, ids, prompts, prefill={"0": lost})
    (finding,) = [f for f in result.findings if f.check == "parity_prefill"]
    assert finding.position == "sample=0 response_token=4"


def b_of(rows, ids):
    return {str(i): list(zip(row, ids[i], strict=True)) for i, row in enumerate(rows)}


def test_a_prefill_that_contradicts_two_agreeing_sides_is_reported():
    a, c, ids, prompts = scores(responses=8, tokens=100)
    good = check(a, c, ids, prompts, prefill=b_of([[x - 0.003 for x in row] for row in a], ids))
    assert good.ok and not good.note
    cut = [[*a[3], *a[5]][: len(ids[5])] if i == 5 else row for i, row in enumerate(a)]
    result = check(a, c, ids, prompts, prefill=b_of(cut, ids))  # 5 got the scores of 3
    assert result.status == "FAIL" and result.next_probe == "fix_prefill_scoring"
    found = next(f for f in result.findings if f.check == "parity_prefill")
    assert found.position.startswith("sample=5") and "contradicts its own record A" in found.reason
    assert "prefill's scores of response 5 fit another response, 5 has those of 3" in found.reason
    assert "parity" in {f.check for f in result.findings if f.status == "PASS"}
    # Which response a score belongs to can be told without knowing the weights.
    blind = parity.Evidence()
    moved = [[x - 1 for x in row] for row in a]
    for b, status in ((cut, "FAIL"), (moved, "UNKNOWN"), (a, "UNKNOWN")):
        case = trace(a, c, ids, prompts, evidence=blind)
        assert parity.check(case, gate=GATE, prefill=b_of(b, ids)).status == status


def test_a_prefill_that_is_wrong_comes_before_a_doubt_about_the_trainer():
    a, _, ids, prompts = scores(responses=8, tokens=100)
    good, bad = (b_of([[x - gap for x in row] for row in a], ids) for gap in (0.003, 1.0))
    for b, status, probe in (
        (good, "UNKNOWN", "collect_frozen_recompute"),
        (bad, "FAIL", "fix_prefill_scoring"),
    ):
        result = check(a, a, ids, prompts, prefill=b)
        assert (result.status, result.next_probe) == (status, probe)
        assert "bit-identical" in str(result)


@pytest.mark.parametrize("name", ["prefill", "prefill_again", "actor_again"])
def test_later_scores_in_a_shape_nobody_can_read_do_not_pass(name):
    a, c, ids, prompts = scores()
    case = trace(a, c, ids, prompts)
    for given in ({}, {"0": None}, {"0": 3}, {"0": a[0][:-1]}, {"0": [None] * len(a[0])}):
        result = parity.check(case, gate=GATE, **{name: given})
        assert result.status == "UNKNOWN", (given, result)
    assert parity.check(case, gate=GATE, **{name: None}).ok


@pytest.mark.parametrize("name", ["prefill", "prefill_again", "actor_again"])
def test_later_scores_of_one_value_were_not_measured(name):
    a, c, ids, prompts = scores()
    probe = "collect_frozen_recompute" if name == "actor_again" else "fix_prefill_scoring"

    def judge(actor, value=-1.0, rows=16):
        given = {str(i): [value] * len(ids[i]) for i in range(rows)}
        if name != "actor_again":
            given = {k: list(zip(v, ids[int(k)], strict=True)) for k, v in given.items()}
        return check(a, actor, ids, prompts, **{name: given})

    result = judge(c)
    assert (result.status, result.next_probe) == ("UNKNOWN", probe), result
    assert "is -1, a placeholder and no measurement" in str(result)
    # They do not say which side moved either.
    worse = [[x - (t % 4 == 0) for t, x in enumerate(row)] for row in c]
    result = judge(worse)
    assert (result.status, result.next_probe) == ("FAIL", "collect_prefill_B_and_repeats"), result


def test_a_second_prefill_counts_where_the_first_is_missing():
    a, c, ids, prompts = scores()
    right, wrong = b_of(a, ids), b_of([[x - 3 for x in row] for row in a], ids)
    half = {key: right[key] for key in ids_of(ids)[:8]}
    rest = {key: wrong[key] for key in ids_of(ids)[8:]}
    for given in ({}, {"prefill": half}):
        result = check(a, c, ids, prompts, prefill_again=rest, **given)
        assert (result.status, result.next_probe) == ("FAIL", "fix_prefill_scoring"), given
        assert result.findings[-1].position.startswith("sample=8 ")
    # It picks the side as well.
    worse = [[x - (t % 4 == 0) for t, x in enumerate(row)] for row in c]
    result = check(a, worse, ids, prompts, prefill_again=right)
    assert result.next_probe == "check_weights_then_compare_layers_and_routing", result
    assert result.metrics["B/C"].tail_rate > 0.1 and "B/B" not in result.metrics
    heated = replace(EVIDENCE, raw_t1_unfiltered=False, transform="temperature=0.6")
    case = trace(a, c, ids, prompts, evidence=heated)
    result = parity.check(case, gate=GATE, prefill_again=wrong)
    assert result.ok and "B was not compared" in result.note


def test_a_prefill_that_cannot_be_used_is_never_dropped_in_silence():
    a, c, ids, prompts = scores(responses=8, tokens=100)
    b = b_of(a, ids)
    b["2"][6] = (math.nan, 2**31 - 1)  # a row the engine never filled in
    result = check(a, c, ids, prompts, prefill=b)
    assert result.status == "FAIL" and "nan from the prefill" in str(result)
    assert [f.position for f in result.findings if f.status == "FAIL"] == [
        "sample=2 response_token=6"
    ]
    assert result.next_probe == "fix_prefill_scoring"
    blind = trace(a, c, ids, prompts, evidence=parity.Evidence())  # whatever else is missing
    assert parity.check(blind, gate=GATE, prefill=b).next_probe == "fix_prefill_scoring"
    lost = {"2": [(math.nan, token) for token in ids[2]]}
    assert f"first of {len(ids[2])} in this response" in str(
        check(a, c, ids, prompts, prefill=lost)
    )
    b["2"][6] = (a[2][6], ids[2][6] + 1)
    assert check(a, c, ids, prompts, prefill=b).status == "UNKNOWN"
    assert check(a, c, ids, prompts, prefill={"ghost": b["1"]}).status == "UNKNOWN"
    b["2"][6] = (None, ids[2][6])
    gap = check(a, c, ids, prompts, prefill=b)
    assert gap.status == "UNKNOWN" and "no score from the prefill here" in str(gap)
    assert gap.next_probe == "fix_prefill_scoring"
    heated = replace(EVIDENCE, raw_t1_unfiltered=False, transform="temperature=0.6")
    case = trace(a, c, ids, prompts, evidence=heated)
    halved = b_of([[x / 2 for x in row] for row in a], ids)
    raw = parity.check(case, gate=GATE, prefill=halved)
    assert raw.ok and "B was not compared" in raw.note
    mask = [[int((i, t) != (3, 4)) for t in range(len(row))] for i, row in enumerate(ids)]
    case = trace(a, c, ids, prompts, evidence=heated, mask=mask)
    raw = parity.check(case, gate=GATE, prefill=halved)
    assert "B was not compared" in raw.note and "the mask leaves out 1 tokens" in raw.note


def test_a_few_later_scores_keep_a_run_from_passing_but_cannot_fail_it():
    a, c, ids, prompts = scores(responses=8, tokens=100)
    a[1], c[1], ids[1] = a[1][:20], c[1][:20], ids[1][:20]
    near = check(a, c, ids, prompts, prefill={"1": b_of(a, ids)["1"]})
    assert near.ok and near.next_probe == ""
    far = check(a, c, ids, prompts, prefill={"1": [(x - 1, t) for x, t in b_of(a, ids)["1"]]})
    assert (far.status, far.next_probe) == ("UNKNOWN", "fix_prefill_scoring")
    assert "on 20 tokens only" in str(far)
    # A bucket the later scores leave out does not hide what they show elsewhere.
    named = trace(a, c, ids, prompts, buckets={0: "long"})
    gate = replace(GATE, min_tokens=30)
    far = parity.check(named, gate=gate, prefill={"1": [(x - 1, t) for x, t in b_of(a, ids)["1"]]})
    assert (far.status, far.next_probe) == ("UNKNOWN", "fix_prefill_scoring")


def test_a_side_that_does_not_repeat_itself_cannot_pass():
    a, c, ids, prompts = scores(responses=8, tokens=100)
    b, calm = b_of(a, ids), {str(i): row for i, row in enumerate(c)}
    assert check(a, c, ids, prompts, prefill=b, prefill_again=b, actor_again=calm).ok
    drift = {key: [x - 0.8 for x in row] for key, row in calm.items()}
    result = check(a, c, ids, prompts, actor_again=drift)
    assert (result.status, result.next_probe) == ("UNKNOWN", "stabilize_trainer_then_repeat")
    moved = {key: [(x - 0.8, t) for x, t in row] for key, row in b.items()}
    for first, second in ((b, moved), (moved, b)):
        result = check(a, c, ids, prompts, prefill=first, prefill_again=second)
        assert (result.status, result.next_probe) == ("UNKNOWN", "stabilize_engine_then_repeat")
    for unfit in ({"ghost": calm["0"]}, {"0": calm["0"][:-1]}, {"0": [None, *calm["0"][1:]]}):
        result = check(a, c, ids, prompts, actor_again=unfit)
        assert (result.status, result.next_probe) == ("UNKNOWN", "collect_frozen_recompute")


def test_a_broken_promise_about_the_trainer_is_not_held_against_the_prefill():
    a, c, ids, prompts = scores()
    late = replace(EVIDENCE, actor_revision="18", synchronous=True)
    case = trace(a, c, ids, prompts, evidence=late)
    result = parity.check(
        case, gate=GATE, prefill=b_of([[x - 0.003 for x in row] for row in a], ids)
    )
    assert result.status == "FAIL" and "parity_prefill" not in names(result)


def test_a_transformed_run_is_not_sent_to_measure_a_prefill():
    a, c, ids, prompts = scores()
    heated = replace(EVIDENCE, raw_t1_unfiltered=False, transform="temperature=0.6")
    worse = [[x - 0.4 for x in row] for row in c]
    result = parity.check(trace(a, worse, ids, prompts, evidence=heated), gate=GATE)
    assert result.next_probe == "recapture_raw_scores_at_temperature_1"


def test_a_job_that_was_fine_before_its_update_points_at_the_sync():
    a, c, ids, prompts = scores()
    early = trace(a, c, ids, prompts)
    worse = [[x - 1 for x in row] for row in c]
    result = check(a, worse, ids, prompts, before=early)
    assert result.next_probe == "resync_same_revision_and_rescore"
    assert "new weights arrived" in result.note
    # It may be one of the healthy runs, which the limits do not judge.
    known = replace(early, evidence=replace(EVIDENCE, run_id="step0"))
    gate = replace(GATE, runs=("step0",))
    assert check(a, worse, ids, prompts, before=known, gate=gate).note == result.note


def test_a_run_with_other_options_than_the_job_does_not_speak_for_it():
    a, c, ids, prompts = scores()
    job = ["rollout.top_p=0.95", "rollout.n=8", "+seed='7'", "--fp16", "offload=yes", "z=1"]

    def judge(actor=c, prefill=None, **context):
        case = replace(trace(a, actor, ids, prompts), context=context)
        return parity.check(case, gate=GATE, prefill=prefill)

    same = ["offload=True", "seed=7", "--fp16", "rollout.n=8", "rollout.top_p=0.95", "z=1"]
    same += [
        "--dump-details",
        "/tmp/x",
        "trainer.logger=['console']",
        "--disable-wandb-random-suffix",
    ]
    for context in ({}, {"options": same}, {"options": same, "job_options": job}):
        result = judge(**context)
        assert result.ok and not result.job_differs and not result.note, result
    # The options the job names come first, whatever else the list of this run holds.
    ran = ["a=1", "offload=1", "rollout.top_p=1.0", "seed=7", "--fast", "z=1", "rollout.n=8"]
    result = judge(options=ran, job_options=job)
    assert result.job_differs == (
        "rollout.top_p=1.0 instead of 0.95", "--fp16=unset instead of set",
        "--fast=set instead of unset", "a=1 instead of unset",
    )  # fmt: skip
    text = "nothing here speaks for the options of the job: this run had rollout.top_p=1.0 instead "
    text += "of 0.95; --fp16=unset instead of set; --fast=set instead of unset and 1 more"
    assert result.ok and result.note == text and text in str(result)
    assert result.as_dict()["job_differs"] == result.job_differs
    # sys.argv keeps a flag and its values apart.
    argv = ["--top-k", "-1", "--fp16", "--data", "a", "b", "--use-wandb", "seed=1", "--top-p"]
    job_argv = ["train.py", *argv, "0.95"]
    argv = ["test.py", "--wandb-key", "x y", *argv, "1.0"]
    argv[argv.index("b")] = "c"
    result = judge(options=argv, job_options=job_argv)
    assert result.job_differs == (
        "--data=a c instead of a b", "--top-p=1.0 instead of 0.95",
        "train.py=unset instead of set", "test.py=set instead of unset",
    )  # fmt: skip
    result = judge(options=["--data a c", "--n=1", "x"], job_options=["--data=a b", "--n 1", "x"])
    assert result.job_differs == ("--data=a c instead of a b",)
    three = judge(options=ran[1:], job_options=job)
    assert len(three.job_differs) == 3 and three.note.endswith("--fast=set instead of unset")
    worse = [[x - 1 for x in row] for row in c]
    broken = judge(worse, b_of(a, ids), options=ran, job_options=job)
    assert broken.status == "FAIL" and broken.note.startswith("prefill agrees with the engine")
    assert broken.note.endswith(f"; {text}")


def test_where_a_run_started_is_no_other_option():
    """A probe loads the checkpoint of the job, which its weight revision says already."""
    a, c, ids, prompts = scores()
    began = ["trainer.resume_mode=resume_path", "trainer.resume_from_path=/ckpt/17"]
    context = {"options": [*began, "a=1"], "job_options": ["trainer.resume_mode=auto", "a=1"]}
    case = replace(trace(a, c, ids, prompts), context=context)
    assert parity.check(case, gate=GATE).job_differs == ()


def test_a_token_drawn_with_other_odds_than_recorded_is_a_defect(tmp_path):
    """Raw scores on both sides agree whatever the temperature was, a processed one shows it."""
    a, c, ids, prompts = scores()

    def judge(processed, evidence=EVIDENCE, **change):
        case = trace(a, c, ids, prompts, evidence=evidence, processed=processed, **change)
        parity.save(case, tmp_path / "case")
        result = parity.check(case, gate=GATE)
        stored = parity.check(parity.load(tmp_path / "case"), gate=GATE)
        seen, wanted = ([(f.status, f.check) for f in r.findings] for r in (stored, result))
        assert seen == wanted
        json.dumps(result.as_dict(), allow_nan=False)
        return result

    def change(i, t, value):
        return [
            [value if (i, t) == (j, u) else x for u, x in enumerate(r)] for j, r in enumerate(a)
        ]

    plain = parity.check(trace(a, c, ids, prompts), gate=GATE)
    assert plain.ok and judge(a) == replace(plain, sampling="PASS")
    assert plain.as_dict()["coverage"] == {
        "scores": "PASS",
        "sampling": "UNKNOWN",
        "correction": "NOT_CHECKED",
    }
    assert "scores=PASS sampling=UNKNOWN correction=NOT_CHECKED" in str(plain)
    assert judge([[float(f"{x:.4g}") for x in row] for row in a]).ok  # rounded when it was stored
    cooled = judge([[x / 0.7 for x in row] for row in a])
    assert cooled.coverage == dict(plain.coverage, sampling="FAIL")
    assert cooled.next_probe == "recapture_raw_scores_at_temperature_1", cooled
    (found,) = [f for f in cooled.findings if f.status == "FAIL"]
    first = next(t for t, x in enumerate(a[0]) if x / 0.7 - x < -0.005)
    assert (found.check, found.position) == ("parity_sampling", f"sample=0 response_token={first}")
    assert (found.expected, found.observed) == (a[0][first], a[0][first] / 0.7)
    assert "tokens drawn with other odds than the engine recorded" in found.reason
    # The two come from one pass, so all that is allowed for is rounding, relative to the score.
    for at in (min, max):
        i, t = at(
            ((i, t) for i in range(16) for t in range(40)), key=lambda spot: a[spot[0]][spot[1]]
        )
        room = 0.005 * max(1, -a[i][t])
        assert judge(change(i, t, a[i][t] - 0.98 * room)).ok
        assert not judge(change(i, t, a[i][t] - 1.02 * room)).ok
    # One banned token is enough, and it needs no weight revision to be wrong.
    unknown = replace(EVIDENCE, rollout_revision=None)
    for value in (a[2][5] + 0.02, a[2][5] - 0.02, -math.inf, math.nan):
        for evidence in (EVIDENCE, unknown):
            result = judge(change(2, 5, value), evidence)
            (found,) = [f for f in result.findings if f.status == "FAIL"]
            assert found.position == "sample=2 response_token=5" and "first of 1 " in found.reason
            assert result.status == "FAIL"
    assert judge(a, unknown).status == "UNKNOWN"
    # Tool output holds no such score, whether or not the engine kept one of its own there.
    mask = [[int(t % 9 != 4) for t in range(len(row))] for row in a]
    gone = [[x if t % 9 != 4 else None for t, x in enumerate(row)] for row in a]
    assert judge(gone, mask=mask).ok
    single = [[int(i != 0 or t != 4) for t in range(len(row))] for i, row in enumerate(a)]
    assert judge(a, mask=single).ok
    short = judge([a[0][:-1], *a[1:]])
    assert short.status == "FAIL" and "processed for" in str(short)
    assert "different sample counts" in str(judge(a[1:]))


def test_limits_come_from_healthy_runs_of_one_environment(tmp_path):
    here = replace(EVIDENCE, environment="cpu bf16")

    def sample(seed, noise=0.01):
        return trace(*scores(seed=seed, noise=noise), evidence=replace(here, run_id=str(seed)))

    healthy = [sample(s) for s in range(3)]

    def worst(runs, measure):  # short and long prefixes count as parts of a run
        scopes = [parity.check(run, gate=GATE).metrics.items() for run in runs]
        found = [x for scope in scopes for name, x in scope if name[:6] in ("all to", "prefix")]
        return max(getattr(x, measure) for x in found)

    gate = parity.calibrate(healthy)
    least = min(sum(len(row.mask) for row in run.rows) for run in healthy)
    assert gate.max_p99 == pytest.approx(1.5 * worst(healthy, "p99"))
    assert gate.max_tail_rate == pytest.approx(3 / least)  # no gap that large was seen
    assert gate.max_gap == pytest.approx(math.log(4)) and gate.environment == "cpu bf16"
    assert (gate.min_tokens, gate.min_prompts, gate.runs) == (256, 8, ("0", "1", "2"))
    assert gate.longest == max(row.prompt + len(row.mask) for run in healthy for row in run.rows)
    assert all(parity.check(sample(s), gate=gate).ok for s in range(3, 9))
    gate.save(tmp_path / "healthy.json")
    assert parity.Gate.load(tmp_path / "healthy.json") == gate

    rough = [sample(s, 0.1) for s in range(3)]
    gate = parity.calibrate(rough, margin=2, min_prompts=3)
    assert gate.max_p99 == pytest.approx(2 * worst(rough, "p99")) and gate.min_prompts == 3
    assert gate.max_tail_rate == pytest.approx(2 * worst(rough, "tail_rate") + 3 / least)
    assert gate.max_gap == pytest.approx(4 * worst(rough, "largest"))
    a, c, ids, prompts = scores()
    with pytest.raises(ValueError, match="environment"):
        parity.calibrate([trace(a, c, ids, prompts)])
    c[2][30:60] = [x - 2 for x in a[2][30:60]]
    with pytest.raises(ValueError, match="cannot calibrate"):
        parity.calibrate([trace(a, c, ids, prompts, evidence=here)])


def test_limits_do_not_judge_the_runs_they_come_from():
    def run(seed, **change):
        return trace(*scores(seed=seed), evidence=replace(EVIDENCE, environment="x", **change))

    for repeated in (
        [run(0)] * 3,
        [run(0, run_id="b"), run(1)],
        [run(0, run_id="a"), run(1, run_id="a")],
        [run(0, run_id="a"), run(0, run_id="b")],
    ):
        with pytest.raises(ValueError, match="run"):
            parity.calibrate(repeated)
    gate = parity.calibrate([run(0, run_id="b"), run(1, run_id="a")])
    assert gate.runs == ("a", "b")
    result = parity.check(run(0, run_id="b"), gate=gate)
    assert (result.status, result.next_probe) == ("UNKNOWN", "calibrate_on_healthy_runs")
    assert "taken from this very run" in str(result)
    renamed = run(0, run_id="c")
    assert parity.check(replace(renamed, rows=renamed.rows[::-1]), gate=gate).status == "UNKNOWN"
    assert parity.check(run(3), gate=gate).status == "UNKNOWN"
    assert parity.check(run(3, run_id="b"), gate=gate).status == "UNKNOWN"
    assert parity.check(run(3, run_id="c"), gate=gate).ok


def test_limits_taken_at_short_lengths_are_said_to_be():
    a, c, ids, prompts = scores()
    longest = max(len(x) + len(y) for x, y in zip(prompts, ids, strict=True))
    for size, said in ((longest / 2, False), (longest / 2 - 1, True)):
        gate = replace(GATE, longest=math.ceil(size))
        result = check(a, c, ids, prompts, gate=gate)
        note = f"the limits come from up to {gate.longest} tokens in a row, the longest here has "
        assert result.ok and ((note + str(longest)) in result.note) == said, result
    # Padding is no length, and twice as long is not yet longer.
    wide = [
        [[*row, *[fill] * 500] for row in rows] for rows, fill in ((a, 0.0), (c, 0.0), (ids, 0))
    ]
    mask = [[1] * len(row) + [0] * 500 for row in ids]
    assert trace(*wide, prompts, mask=mask).longest == longest
    four = parity.from_arrays(rollout=[[-1.0] * 4], actor=[[-1.1] * 4], prompts=[[5] * 6])
    for size, said in ((5, False), (4, True)):
        result = parity.check(four, gate=replace(GATE, longest=size))
        assert ("the limits come from" in result.note) == said


def test_every_response_names_its_first_and_its_largest_gap():
    a, c, ids, prompts = scores()
    c[3][5], c[3][9], c[3][2] = a[3][5] - 1, a[3][9] - 3, a[3][2] - 0.5
    result = check(a, c, ids, prompts)
    assert result.responses["3"] == {
        "first_beyond": 5, "largest_at": 9, "largest": pytest.approx(-3),
    }  # fmt: skip
    assert set(result.responses) == {str(i) for i in range(16)}
    assert result.responses["0"]["first_beyond"] is None
    assert result.as_dict()["responses"]["3"]["largest_at"] == 9
    # Without limits a doubled probability counts, and what is no score never does.
    c[4][6], c[5][0] = a[4][6] - 0.7, -math.inf
    c[4][3] = a[4][3] - 0.69
    bare = check(a, c, ids, prompts, gate=None).responses
    assert bare["4"]["first_beyond"] == 6 and abs(bare["5"]["largest"]) < 0.2
    c = scores()[1]
    early = parity.check(trace(a, c, ids, prompts), gate=GATE, before=trace(a, a, ids, prompts))
    assert early.metrics["before the update"].largest == 0
    assert "before the update" not in result.metrics


def test_a_bucket_may_have_any_name():
    """A bucket name does not change calibration or held-out measurements."""

    def run(seed, name):
        rng = random.Random(seed)
        a, c, ids, prompts = scores(responses=40, tokens=200, seed=seed)
        for i in range(3):  # long prompts are noisier here
            c[i] = [min(0.0, x + rng.gauss(0, 0.1)) for x in a[i]]
        buckets = dict.fromkeys(range(3), name)
        evidence = replace(EVIDENCE, environment="gpu", run_id=str(seed))
        return trace(a, c, ids, prompts, buckets=buckets, evidence=evidence)

    for name in ("over 4k", "over 4k tokens", "all tokens"):
        runs = [run(seed, name) for seed in range(3)]
        gate = parity.calibrate(runs)
        for seed in range(3, 6):
            result = parity.check(run(seed, name), gate=gate)
            assert result.ok and result.metrics[f"bucket {name}"].tokens > 300, result


def test_the_exported_result_is_plain_json():
    a, c, ids, prompts = scores()
    c[0] = [x - 1 for x in c[0]]
    result = check(a, c, ids, prompts)
    data = json.loads(json.dumps(result.as_dict()))
    assert data["status"] == "FAIL" and data["first"] == {"0": 0}
    assert data["gate"]["max_p99"] == GATE.max_p99 and data["metrics"]["all tokens"]["tokens"]
    assert data["evidence"] == {  # what was recorded and nothing else
        "rollout_revision": "17", "actor_revision": "17", "source": "frozen_recompute",
        "inputs_matched": True, "raw_t1_unfiltered": True,
    }  # fmt: skip
    evidence = parity.Evidence(environment="cpu", bitwise=False)
    result = parity.check(trace(a, c, ids, prompts, evidence=evidence), gate=GATE)
    recorded = {"source": "unknown", "environment": "cpu", "bitwise": False}
    assert result.as_dict()["evidence"] == recorded


def test_the_side_is_read_from_enough_tokens():
    """Two chance flips beyond x2 must not outvote the many smaller gaps of the same failure."""
    a, c, ids, prompts = scores(responses=8, tokens=100)
    b = [list(row) for row in a]
    for i, row in enumerate(c):
        for t in range(0, len(row), 4):
            c[i][t] = a[i][t] - 0.4
    for i in (0, 1):  # here the prefill happens to land on the trainer's score
        c[i][5] = b[i][5] = a[i][5] - 1.0
    prefill = {str(i): list(zip(b[i], ids[i], strict=True)) for i in range(8)}
    strict = replace(GATE, max_tail_rate=0.002)
    result = parity.check(trace(a, c, ids, prompts), gate=strict, prefill=prefill)
    assert {"parity_p99", "parity_tail"} <= {f.check for f in result.findings}
    assert result.next_probe == "check_weights_then_compare_layers_and_routing", result
    assert "at 174 of 176 tokens" in result.note, result


def test_a_transform_both_sides_applied_can_be_declared():
    a, c, ids, prompts = scores(responses=8, tokens=100)
    shaped = replace(EVIDENCE, raw_t1_unfiltered=False)
    assert parity.check(trace(a, c, ids, prompts, evidence=shaped), gate=GATE).status == "UNKNOWN"
    declared = replace(shaped, transform="temperature=0.8")
    result = parity.check(trace(a, c, ids, prompts, evidence=declared), gate=GATE)
    assert result.ok and "both after temperature=0.8" in result.boundary, result
    # An engine's prefill scores ignore sampling settings, so B says nothing about this gap.
    wrong = [[x * 1.6 for x in row] for row in c]
    prefill = {str(i): list(zip(a[i], ids[i], strict=True)) for i in range(8)}
    case = trace(a, wrong, ids, prompts, evidence=declared)
    result = parity.check(case, gate=GATE, prefill=prefill)
    assert result.status == "FAIL" and "without the sampling transform" in str(result), result
    with pytest.raises(ValueError, match="raw scores have no transform"):
        replace(declared, raw_t1_unfiltered=True)


@pytest.mark.parametrize("side", ["engine", "trainer"])
def test_a_column_of_one_value_was_not_measured(side):
    a, c, ids, prompts = scores(responses=8, tokens=100)
    zeros = [[0.0] * len(row) for row in a]
    pair = (zeros, c) if side == "engine" else (a, zeros)
    result = parity.check(trace(*pair, ids, prompts), gate=GATE)
    assert result.status == "UNKNOWN" and f"every score of the {side} is 0" in str(result), result
    probes = {"engine": "complete_the_capture", "trainer": "collect_frozen_recompute"}
    assert result.next_probe == probes[side] and not result.first


def test_a_sampled_end_token_outside_the_mask_is_a_defect():
    """NVIDIA/Megatron-LM#9697: lengths were measured by the last token that is not padding."""
    a, c, ids, prompts = scores(responses=8, tokens=100)
    mask = [[1] * len(row) for row in ids]
    whole = {"mask": [[*row, 0, 0] for row in mask]}
    padded = [[[*row, 0.0, 0.0] for row in side] for side in (a, c)]
    tokens = [[*row, 0, 0] for row in ids]
    assert parity.check(trace(*padded, tokens, prompts, **whole), gate=GATE).ok
    # The trainer never scored them. One or two may still be tokens that a rule rejected.
    for lost, status in (((2, 5), "UNKNOWN"), ((0, 2, 4, 5), "FAIL")):
        short, theirs = without_ends(ids, lost), [list(row) for row in c]
        for i in lost:
            theirs[i][-1] = 0.0
        result = parity.check(trace(a, theirs, ids, prompts, mask=short), gate=GATE)
        assert (result.status, result.next_probe) == (status, "fix_response_mask"), result
        found = [f for f in result.findings if f.check == "parity_mask"]
        assert [f.position for f in found] == [
            f"sample={i} response_token={len(ids[i]) - 1}" for i in lost
        ]
        assert {(f.expected, f.observed) for f in found} == {(1, 0)}
        said = "never trained to end here" if status == "FAIL" else "the trainer holds no score of"
        assert all(said in f.reason for f in found)
    # Tokens dropped in many places are what a rejection rule leaves behind.
    mask = without_ends(ids, (2, 5), (3, 4), (3, 9))
    result = parity.check(trace(a, c, ids, prompts, mask=mask), gate=GATE)
    assert result.ok and "leaves out 4 tokens the engine scored" in result.note, result
    assert "and the verdict holds with them" in result.note
    # What an engine writes where it scored nothing says nothing about the mask.
    a, c, ids, prompts = scores(responses=8, tokens=100)
    mask = [[1] * len(row) for row in ids]
    for i, blank in enumerate((-1.0, 0.0, -100.0, -50.0, 1.0, math.nan)):
        mask[i][-1], a[i][-1] = 0, blank
    a[6][-1] = a[7][-1] = -0.25  # the same number twice is a filler too
    mask[6][-1] = mask[7][-1] = 0
    result = parity.check(trace(a, c, ids, prompts, mask=mask), gate=GATE)
    assert result.ok and not result.note, result


def without_ends(ids, rows, *more):
    """A mask that leaves out the last token of these rows, and of row i the positions of more."""
    gone = {(i, len(ids[i]) - 1) for i in rows} | set(more)
    return [[int((i, t) not in gone) for t in range(len(row))] for i, row in enumerate(ids)]


def test_a_rule_that_rejects_an_end_token_is_told_from_a_short_mask():
    a, c, ids, prompts = scores()

    def judge(mask, actor=c):
        result = parity.check(trace(a, actor, ids, prompts, mask=mask), gate=GATE)
        return result, [f.position for f in result.findings if f.check == "parity_mask"]

    # No rule rejects a token that both sides score alike, not even a single one.
    result, places = judge(without_ends(ids, [4]))
    assert (result.status, result.next_probe) == ("FAIL", "fix_response_mask"), result
    assert places == [f"sample=4 response_token={len(ids[4]) - 1}"]
    # Far off, one alone can be a rejected token. Three of three are none.
    far = [[*row[:-1], x[-1] - 1.0] for row, x in zip(c, a, strict=True)]
    result, places = judge(without_ends(ids, [4]), far)
    assert not places and "leaves out 1 tokens the engine scored" in result.note, result
    result, places = judge(without_ends(ids, [4, 7, 9]), far)
    assert result.status == "FAIL" and len(places) == 3, result
    # Responses a rule removed as a whole say nothing about where the others end.
    whole = [
        [0] * len(row) if i == 5 else row for i, row in enumerate(without_ends(ids, range(16)))
    ]
    result, places = judge(whole)
    assert result.status == "FAIL" and len(places) == 15, result
    # Each turn of a conversation has an end of its own, an observation follows it.
    a = [[0.0 if 18 <= t < 24 else x for t, x in enumerate(row)] for row in a]
    seen = [(i, t) for i in range(16) for t in range(17, 24)]
    result, places = judge(without_ends(ids, range(16), *seen))
    assert result.status == "FAIL" and len(places) == 32, result
    assert places[:2] == [
        "sample=0 response_token=17",
        f"sample=0 response_token={len(ids[0]) - 1}",
    ]
    # One token of tool output is enough to end a turn. One token before the lost one is not a turn.
    a = [[0.0 if t == 18 else x for t, x in enumerate(row)] for row in scores()[0]]
    seen = [(i, t) for i in range(16) for t in (17, 18)]
    result, places = judge(without_ends(ids, [], *seen))
    assert result.status == "FAIL" and len(places) == 16, result
    a = scores()[0]
    a[4][17] = a[4][19] = 0.0
    result, places = judge(without_ends(ids, [], *((4, t) for t in (17, 18, 19))))
    assert result.ok and not places and "leaves out 1 tokens" in result.note, result
    # A token elsewhere, or two in a row, is no end that got lost.
    for more in ((3, 10), (4, len(ids[4]) - 2)):
        result, places = judge(without_ends(ids, [4], more))
        assert not places and "leaves out 2 tokens the engine scored" in result.note, result


@pytest.mark.parametrize(("off", "status"), [(0.04, "FAIL"), (-0.04, "FAIL"), (0.06, "PASS")])
def test_an_end_both_sides_score_alike_was_not_rejected(off, status):
    a, c, ids, prompts = scores(responses=8, tokens=100)
    for i in range(8):
        a[i][-1] = -0.8 - i / 100
        c[i][-1] = a[i][-1] + off
    for lost in ([3], [3, 5]):
        case = trace(a, c, ids, prompts, mask=without_ends(ids, lost))
        result = parity.check(case, gate=GATE)
        assert result.status == status, result
        assert [f.check for f in result.findings if f.status == "FAIL"] == [
            "parity_mask" for _ in lost if status == "FAIL"
        ]


def test_an_engine_may_fill_what_it_did_not_score_with_any_number():
    a, c, ids, prompts = scores()

    def left_out(*values, at=((2, 5),)):
        """How many tokens count as sampled when the mask leaves out these, from there on."""
        ours, gone = [list(x) for x in a], []
        for i, start in at:
            ours[i][start : start + len(values)] = values
            gone += [(i, start + k) for k in range(len(values))]
        case = trace(ours, c, ids, prompts, mask=without_ends(ids, [], *gone))
        note = parity.check(case, gate=GATE).note
        return int(note.split("leaves out ")[1].split()[0]) if note else 0

    assert left_out(-0.25, -0.35) == 2 and left_out(-0.25) == 1
    # One number at half of these tokens is a filler, unless it is there only once.
    assert left_out(-0.25, -0.25) == 0 and left_out(-0.1, -0.25, -0.2, -0.25) == 2
    assert left_out(-0.1, -0.25, -0.2, -0.25, -0.3) == 5
    # So is one that comes three times in a row, however many others there are.
    assert left_out(-0.1, -0.2, -0.3, -0.4, -0.25, -0.25, -0.25) == 4
    assert left_out(-0.25, -0.25, -0.1, -0.2, -0.25, -0.3, -0.4) == 7
    # Not across a token that the mask keeps, nor from one response to the next.
    ends = [(i, len(ids[i]) - 1) for i in range(3)]
    ours = [[*row[:-1], -0.25] if i < 3 else list(row) for i, row in enumerate(a)]
    for t in (3, 5, 7, 9, 11):
        ours[4][t] = -0.25 if t < 9 else -t / 10
    spots = [(4, t) for t in (3, 5, 7, 9, 11)] + [(5, 3 * t) for t in range(1, 9)]
    case = trace(ours, c, ids, prompts, mask=without_ends(ids, range(3), *spots))
    assert f"leaves out {len(ends) + len(spots)} tokens" in parity.check(case, gate=GATE).note


def test_a_score_the_trainer_repeats_where_the_mask_ends_is_a_filler():
    """What a loss writes where it does not train says nothing, so such tokens count as far off."""
    a, c, ids, prompts = scores()
    spots = [(i, 10 + 3 * i) for i in range(6)]
    strict = replace(GATE, max_gap=5.0)

    def judge(*values):
        theirs = [list(row) for row in c]
        for (i, t), value in zip(spots, values, strict=False):
            theirs[i][t] = a[i][t] + value if value else 0.0
        mask = without_ends(ids, [], *spots[: len(values)])
        return parity.check(trace(a, theirs, ids, prompts, mask=mask), gate=strict)

    near = judge(0.001, -0.002, 0.003)
    assert near.ok and "the verdict holds with them" in near.note, near
    assert judge(0.3, -0.4, 0.2).ok  # measured, and within the limits
    for zeroed in (judge(0.0, 0.0, 0.0), judge(0.0, 0.001, 0.002)):
        assert (zeroed.status, zeroed.next_probe) == ("UNKNOWN", "complete_the_capture"), zeroed
        assert "With them this case does not pass" in str(zeroed)


@pytest.mark.parametrize("level", ["token", "sequence"])
@pytest.mark.parametrize("filler", [None, 0.0])
def test_what_rejection_left_out_counts_against_a_pass(level, filler):
    """verl's rollout correction masks what disagrees most, and what is left always agrees."""
    a, c, ids, prompts = scores(responses=24, tokens=80)
    sound = parity.check(trace(a, c, ids, prompts), gate=GATE)
    ours, theirs = mismatch(a, c, 1.0, every=9)
    gone = [
        [level == "token" and abs(y - x) > 0.5 for x, y in zip(*rows, strict=True)]
        for rows in zip(ours, theirs, strict=True)
    ]
    if level == "sequence":  # two thirds of the responses are dropped as a whole
        ours, theirs = [[*x] for x in a], [[*x] for x in c]
        for i in range(16):
            theirs[i] = [x - 1 for x in ours[i]]
            gone[i] = [True] * len(ours[i])
    before = trace(ours, theirs, ids, prompts)
    assert sound.ok and parity.check(before, gate=GATE).status == "FAIL"
    mask = [[int(not x) for x in row] for row in gone]
    if filler is not None:  # a loss that multiplies by the mask leaves zeros behind
        theirs = [
            [filler if x else y for x, y in zip(*rows, strict=True)]
            for rows in zip(gone, theirs, strict=True)
        ]
    result = parity.check(trace(ours, theirs, ids, prompts, mask=mask), gate=GATE)
    assert (result.status, result.next_probe) == ("UNKNOWN", "complete_the_capture"), result
    assert "pass the mask from before it" in str(result)
    # Where both sides agree on what was left out, the verdict stands.
    calm = trace(a, c, ids, prompts, mask=mask)
    result = parity.check(calm, gate=GATE)
    assert result.ok and "the verdict holds with them" in result.note, result


def test_a_few_placeholders_do_not_pass_as_noise():
    """NVIDIA-NeMo/RL#4154: -inf was stored as 0 for a sampled token outside the trainer's top-k."""
    a, c, ids, prompts = scores(responses=16, tokens=100)
    at = [(i, next(t for t, x in enumerate(a[i]) if x < -2)) for i in (3, 9)]
    for i, t in at:
        c[i][t] = 0.0
    result = parity.check(trace(a, c, ids, prompts), gate=GATE)
    assert result.metrics["all tokens"].tail_rate < GATE.max_tail_rate
    assert result.status == "FAIL" and result.first == {str(i): t for i, t in at}, result
    assert "the trainer reports exactly 0 at 2 of 2" in result.note
    # A certain token is 0 on both sides, or nearly so.
    for i, t in at:
        a[i][t], c[i][t] = -0.3, 0.0
    assert parity.check(trace(a, c, ids, prompts), gate=GATE).ok
    a[at[0][0]][at[0][1]] = -9999.0
    result = parity.check(trace(a, c, ids, prompts), gate=GATE)
    assert "-9999 from the engine is not a log probability" in str(result), result


def test_what_no_weights_can_produce_fails_without_a_revision():
    """THUDM/slime#2593: every row of the trainer belonged to the next request."""
    a, c, ids, prompts = scores(responses=8, tokens=100, seed=3)
    blind = replace(EVIDENCE, rollout_revision=None, actor_revision=None)
    healthy = parity.check(trace(a, c, ids, prompts, evidence=blind), gate=GATE)
    assert healthy.status == "UNKNOWN" and healthy.next_probe == "record_weight_revisions"
    size = min(map(len, a))
    a, c, ids = [row[:size] for row in a], [row[:size] for row in c], [row[:size] for row in ids]
    turned = trace(a, c[1:] + c[:1], ids, prompts, evidence=blind)
    for gate in (GATE, None):
        result = parity.check(turned, gate=gate)
        assert result.status == "FAIL" and result.next_probe == "fix_token_or_row_alignment"
        assert "fit another response, 0 has those of 1" in str(result), result
    # Other weights alone move every token, and still no row fits another one.
    far = [[x + (0.9 if t % 4 else -2.0) * min(1, -x) for t, x in enumerate(row)] for row in c]
    result = parity.check(trace(a, far, ids, prompts, evidence=blind), gate=GATE)
    assert result.status == "UNKNOWN", result


def test_an_unusual_mean_cannot_override_missing_evidence():
    """Tokens drawn at random, scored by an engine that recorded something else."""
    rng = random.Random(5)
    c = [[-rng.expovariate(1.0) for _ in range(200)] for _ in range(8)]
    a = [[x - 0.4 for x in row] for row in c]
    for raw in (True, None):
        evidence = replace(EVIDENCE, rollout_revision=None, raw_t1_unfiltered=raw)
        result = parity.check(trace(a, c, evidence=evidence), gate=GATE)
        assert result.status == "UNKNOWN" and result.next_probe == "record_weight_revisions"
        assert ("parity_mean expected=1 " in str(result)) == bool(raw)


def test_an_extremely_rare_token_needs_confirmation():
    a, c, ids, prompts = scores(responses=128)
    assert check(a, c, ids, prompts).ok
    a[7][20] = -100.0  # one of 7,775 tokens, far inside every limit
    result = check(a, c, ids, prompts)
    assert result.status == "UNKNOWN" and names(result) == {"parity_mean"}, result
    assert result.worst == "sample=7 response_token=20"


def test_a_filler_at_the_end_of_a_response_is_no_measurement():
    a, c = [[-0.4 - t / 50 for t in range(10)]], [[-0.41 - t / 50 for t in range(10)]]
    a, c = ([[*row, *[0.0] * 502] for row in side] for side in (a, c))
    mask = [[1] * 10 + [0] * 502]
    result = check(a, c)
    assert result.status == "UNKNOWN" and "502 tokens in a row hold the same two" in str(result)
    assert "Pass the mask" in str(result)
    assert parity.check(trace(a, c, mask=mask), gate=replace(GATE, min_tokens=10)).ok
    lost = [[math.nan if x == 0 else x for x in row] for row in c]
    fills = [[math.nan if x == 0 else x for x in row] for row in a]
    assert "Pass the mask" in str(check(fills, lost)) and not check(a, lost).ok
    # A response that holds nothing else was not scored, whatever the mask says.
    a, c, ids, prompts = scores()
    a[3], c[3] = [0.0] * len(a[3]), [0.0] * len(a[3])
    result = check(a, c, ids, prompts, mask=[[1] * len(row) for row in a])
    assert result.status == "UNKNOWN" and "a placeholder" in str(result)
    assert "sample=3" in str(result) and "response 3" not in str(result)


@pytest.mark.parametrize(("size", "status"), [(15, "PASS"), (16, "UNKNOWN")])
def test_sixteen_equal_pairs_at_an_end_are_a_filler(size, status):
    a, c, ids, prompts = scores(responses=8, tokens=100)
    for rows, fill in ((a, -0.5), (c, -0.5), (ids, 0)):
        rows[2] = [*rows[2], *[fill] * size]
    assert check(a, c, ids, prompts).status == status
    assert check(a, c, ids, prompts, mask=[[1] * len(row) for row in a]).ok


def test_every_response_with_impossible_scores_is_listed_once():
    a, c, ids, prompts = scores()
    result = check(a, [[math.nan] * len(row) for row in c], ids, prompts)
    bad = [f for f in result.findings if f.check == "parity_value"]
    assert (
        len(bad) == 16 and result.status == "FAIL" and result.first == dict.fromkeys(ids_of(a), 0)
    )
    assert f"first of {len(a[0])} in this response" in bad[0].reason
    c = [[x - 1 for x in row] for row in c]
    for t, text in (
        (4, "is not a log probability"),
        (9, "probability, first of 2 in this response"),
    ):
        c[3][t] = 0.5
        result = check(a, c, ids, prompts)
        assert next(f.reason for f in result.findings if f.check == "parity_value").endswith(text)
        assert result.next_probe == "fix_invalid_scores" and "parity_p99" in names(result)


def ids_of(rows):
    return [str(i) for i in range(len(rows))]


def test_scores_rounded_before_they_were_saved_are_named_after_a_pass():
    """THUDM/slime#245: too small for any limit, and worth knowing."""
    a, c, ids, prompts = scores(responses=8, tokens=100)
    coarse = [
        [struct.unpack(">f", struct.pack(">f", x)[:2] + b"\0\0")[0] for x in row] for row in a
    ]
    result = parity.check(trace(coarse, c, ids, prompts), gate=GATE)
    assert result.ok and "every score of the engine is a bfloat16 number" in result.note, result
    assert not parity.check(trace(a, c, ids, prompts), gate=GATE).note


def test_one_copied_long_response_is_reported_without_probability_underflow():
    rng = random.Random(1)
    a = [[rng.uniform(-4, -1) for _ in range(128)] for _ in range(8)]
    c = [[x + rng.gauss(0, 0.001) for x in row] for row in a]
    assert check(a, c).ok
    c[0] = a[0]
    result = check(a, c)
    assert result.status == "UNKNOWN" and "bit-identical" in str(result)


def test_repeated_passes_do_not_inherit_sampling_scores():
    a, c, ids, prompts = scores()
    case = trace(a, c, ids, prompts, processed=a)
    b = b_of(c, ids)
    repeat = {r.key: r.actor for r in case.rows}
    assert parity.check(case, gate=GATE, prefill=b, prefill_again=b, actor_again=repeat).ok
    bad = replace(case.rows[0], processed=tuple(x - 0.1 for x in a[0]))
    result = parity.check(replace(case, rows=(bad, *case.rows[1:])), gate=GATE, actor_again=repeat)
    assert names(result) == {"parity_sampling"}


@pytest.mark.parametrize("roundoff", [0.0, 0.001])
def test_two_rejected_copies_of_one_token_are_not_padding(roundoff):
    a, c, ids, prompts = scores()
    prompts[1] = prompts[0]
    ids[1][0] = ids[0][0]
    a[0][0] = a[1][0] = -0.004
    c[0][0], c[1][0] = -3.1, -3.1 + roundoff
    kept = [[int(i >= 2 or t != 0) for t in range(len(row))] for i, row in enumerate(a)]
    limits = replace(GATE, max_gap=math.log(4))
    assert check(a, c, ids, prompts, gate=limits).status == "FAIL"
    hidden = check(a, c, ids, prompts, gate=limits, mask=kept)
    assert hidden.status == "UNKNOWN" and "pass the mask from before" in str(hidden)


def test_rare_unseen_tail_can_shift_the_mean_of_two_legitimate_policies():
    # A possible all-zero sample from two full-support Bernoulli policies. Its
    # probability under the engine is (.993 * .994) ** 128, about 19 percent.
    a = [[math.log(x) for x in (0.993, 0.994) * 16]] * 8
    c = [[math.log(x) for x in (0.999, 0.9995) * 16]] * 8
    case = trace(a, c, evidence=replace(EVIDENCE, rollout_revision=None, actor_revision=None))
    result = parity.check(case)
    assert "parity_mean" in names(result) and result.status == "UNKNOWN"
    assert result.next_probe == "record_weight_revisions"


def test_outcome_selected_responses_do_not_support_a_mean_ratio_test():
    a, _, ids, prompts = scores()
    c = [[x - 0.02 for x in row] for row in a]
    assert check(a, c, ids, prompts).status == "UNKNOWN"
    case = trace(a, c, ids, prompts, evidence=replace(EVIDENCE, selected=True))
    result = parity.check(case, gate=GATE)
    assert result.ok and "selected responses only" in result.note
    assert "parity_mean" not in names(result)
    # Selection does not waive any numerical bound or sampling mismatch.
    c[0] = [x - 2 for x in a[0]]
    selected = trace(a, c, ids, prompts, evidence=case.evidence)
    assert parity.check(selected, gate=GATE).status == "FAIL"


def test_a_partial_sampling_column_cannot_clear_a_whole_batch(tmp_path):
    a, c, ids, prompts = scores()
    full = trace(a, c, ids, prompts, processed=a)
    partial = replace(full, rows=(replace(full.rows[0], processed=None), *full.rows[1:]))
    parity.save(partial, tmp_path)
    result = parity.check(parity.load(tmp_path), gate=GATE)
    assert result.status == "UNKNOWN" and result.next_probe == "complete_the_capture"
    assert result.coverage["scores"] == "PASS" and result.coverage["sampling"] == "UNKNOWN"
    assert names(result) == {"parity_sampling"}
    a[0][0], c[0][0] = -0.001, -0.001
    broken = [[*row] for row in a]
    broken[0][0] = 0.001  # a positive log probability inside the rounding allowance
    result = parity.check(trace(a, c, ids, prompts, processed=broken), gate=GATE)
    assert result.sampling == result.status == "FAIL"
    assert "invalid processed score" in str(result)


def test_mean_drift_does_not_hide_a_direct_prefill_contradiction():
    a, _, ids, prompts = scores()
    c = [[x - 0.02 for x in row] for row in a]
    b = b_of([[x - 2 for x in row] for row in a], ids)
    result = check(a, c, ids, prompts, prefill=b)
    assert result.status == "FAIL" and names(result) == {"parity_mean", "parity_prefill"}
    assert result.next_probe == "fix_prefill_scoring"
