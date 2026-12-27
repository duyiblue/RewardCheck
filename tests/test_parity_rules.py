"""The arithmetic behind a parity verdict, compared with brute force."""

import math
import random
import struct
from dataclasses import replace

import pytest
from parity_data import trace

from rewardcheck import parity
from rewardcheck.parity.capture import Row
from rewardcheck.parity.compare import _densest, _slices, _stats
from rewardcheck.parity.triage import (
    CHANCE,
    _Fit,
    _is_bf16,
    _luck,
    _lucky,
    _mean,
    chance,
    copied,
    misplaced,
)


def row(key="a", scores=(-0.5, -1.0, -1.5, -2.0), actor=None, mask=None, prompt=None, bucket=""):
    mask = mask or [True] * len(scores)
    return Row(
        key, tuple(mask), tuple(scores), tuple(actor or scores), prompt=prompt, bucket=bucket
    )


@pytest.mark.parametrize(
    ("hits", "total", "rate"),
    [(1, 10, 0.05), (3, 40, 0.01), (8, 20, 0.1), (20, 20, 0.5), (30, 200, 0.05), (5, 1000, 1e-3)],
)
def test_the_chance_of_a_slice_is_bounded_from_above_and_closely(hits, total, rate):
    ways = (
        math.comb(total, k) * rate**k * (1 - rate) ** (total - k) for k in range(hits, total + 1)
    )
    exact = sum(ways)
    assert exact <= chance(hits, total, rate) * (1 + 1e-9) <= 1.2 * exact


def test_an_expected_count_is_no_surprise():
    assert chance(5, 100, 0.05) == chance(0, 100, 0.05) == chance(100, 100, 1.0) == 1.0


@pytest.mark.parametrize("weight", [1, 3])
def test_the_densest_stretch_is_the_best_of_all_stretches(weight):
    rng = random.Random(weight)
    for _ in range(200):
        flags = [rng.random() < 0.3 for _ in range(rng.randint(1, 30))]
        start, end, hits = _densest(flags, weight)
        assert hits == sum(flags[start:end])

        def gain(i, j, flags=flags):
            return sum(weight if hit else -1 for hit in flags[i:j])

        size = len(flags) + 1
        best = max(gain(i, j) for i in range(size) for j in range(i, size))
        assert gain(start, end) == best


def checks(hits):
    """What a batch of 64 responses with 24 tokens each is blamed for, with doubled scores there."""
    a = [[-2.0 - (i + t) / 100 for t in range(24)] for i in range(64)]
    c = [[x + (t % 7 + 1) / 1000 for t, x in enumerate(scores)] for scores in a]
    for n, (i, t) in enumerate(hits):
        c[i][t] = a[i][t] + (0.75 if n % 2 else -0.75)
    result = parity.check(trace(a, c), gate=parity.Gate(1.0, 0.1, min_tokens=64))
    return {finding.check for finding in result.findings}


def test_a_slice_is_blamed_beyond_chance_for_all_places_searched():
    seen = set()
    for spare in range(8, 64, 5):
        for found in range(5, 15):  # so many of the 64 first tokens, the others are elsewhere
            hits = [(i, 0) for i in range(found)] + [(i, 5 + i % 13) for i in range(spare)]
            odds = chance(found, 64, (spare + 1) / (64 * 24 - 64 + 1))
            blamed = found > 0.1 * 64 and odds < CHANCE / (3 + 64)  # three groups, 64 responses
            assert ("parity_slice" in checks(hits)) == blamed, (spare, found)
            seen.add((found, blamed))
    assert {(6, False), (9, False), (9, True), (14, True)} <= seen


def test_a_stretch_is_blamed_beyond_chance_for_every_start_and_end():
    seen = set()
    for spare in range(20, 116, 8):
        for found in (7, 8, 9):
            hits = [(0, 5 + t) for t in range(found)]
            hits += [(1 + i % 63, 3 + 12 * (i // 63)) for i in range(spare)]
            odds = chance(found, found, (spare + 1) / (64 * 24 - found + 1))
            blamed = found >= 8 and odds * (64 * 24) ** 2 < CHANCE
            assert ("parity_stretch" in checks(hits)) == blamed, (spare, found)
            seen.add((found, blamed))
    assert seen == {(7, False), (8, False), (8, True), (9, False), (9, True)}


def test_slices_split_a_response_where_an_observation_interrupts_it():
    rows = [
        row("a", mask=[True, True, False, True], prompt=10),
        row("b", prompt=2, bucket="long"),
    ]
    spots = [(i, t) for i, r in enumerate(rows) for t, kept in enumerate(r.mask) if kept]
    named = {name: [spots[n] for n in group] for name, group in _slices(rows, spots).items()}
    assert named["first tokens"] == [(0, 0), (0, 3), (1, 0)]
    assert named["last tokens"] == [(0, 1), (0, 3), (1, 3)]
    assert named["later tokens"] == [(0, 1), (1, 1), (1, 2), (1, 3)]
    assert named["prefix < 5"] == [(1, 0), (1, 1), (1, 2)]
    assert named["prefix >= 5"] == [(0, 0), (0, 1), (0, 3), (1, 3)]
    assert named["bucket long"] == [(1, 0), (1, 1), (1, 2), (1, 3)]


def test_p99_is_a_gap_that_was_measured():
    stats = _stats([(-1) ** n * n / 100 for n in range(1, 201)], tail=1.5)
    assert (stats.tokens, stats.p99, stats.largest) == (200, 1.98, 2.0)
    assert stats.tail_rate == 50 / 200


def test_the_mean_ratio_needs_size_and_regularity():
    assert _mean([0.0] * 100) == (1.0, False)
    mean, odd = _mean([math.log(1.1)] * 100)
    assert mean == pytest.approx(1.1) and odd
    assert not _mean([math.log(1.1)] * 35)[1] and _mean([math.log(1.1)] * 38)[1]  # six sigma
    assert not _mean([math.log(1.004)] * 10_000)[1]  # regular, but too small to matter
    mean, odd = _mean([math.log(4)] + [0.0] * 99)  # one lucky token
    assert mean == pytest.approx(1.03) and not odd


def test_no_weights_make_an_unlikely_token_likely_that_often():
    """A token the engine gave one chance in e^g gains g nats at most that often."""
    assert not _lucky([0.1] * 1000) and not _lucky([])
    assert not _lucky([9.0] + [0.0] * 999)  # one such token in 1000 happens
    assert _lucky([30.0] + [0.0] * 999) == 1
    assert not _lucky([9.0] * 3 + [0.0] * 999) and _lucky([9.0] * 5 + [0.0] * 999) == 5
    assert _lucky([900.0] + [0.0] * 999) == 1  # too large for exp
    assert not _lucky([-30.0] * 5 + [0.0] * 999)  # the other way round it is no luck
    rng = random.Random(4)
    for _ in range(300):  # tokens drawn with chance p that other weights give chance q
        gaps = []
        for _ in range(300):
            p, q = rng.random() ** 4, rng.random()
            hit = rng.random() < p
            gaps.append(math.log(q / p) if hit else math.log((1 - q) / (1 - p)))
        assert not _lucky(gaps)


def test_the_odds_of_a_coincidence_are_counted_in_the_batch():
    rng = random.Random(2)
    pool = sorted(-rng.expovariate(1) for _ in range(400))
    for _ in range(200):
        a, c, level = -rng.expovariate(1), -rng.expovariate(1), rng.choice([0.05, 0.2, 0.7])
        far = [x for x in pool if abs(x - a) > 2 * level]
        near = sum(abs(x - c) <= level for x in far)
        assert _luck(pool, a, c, level) == pytest.approx((near + 1) / (len(far) + 1))


@pytest.mark.parametrize(
    ("telling", "misses", "tries", "count"), [(10, 0, 6, 1), (24, 2, 90, 16), (40, 3, 6, 64)]
)
def test_a_fit_is_weighed_against_everything_that_was_tried(telling, misses, tries, count):
    ways = tries * math.comb(telling, misses)
    for slack in (0.9, 1.1):  # of the odds that are just good enough
        sound = _Fit(-999, math.log(slack * CHANCE / ways / count), telling, misses)
        wrong = _Fit(math.log(slack * 0.01 / ways), -999, telling, misses)
        assert sound.beats(tries, count) == wrong.beats(tries, count) == (slack < 1)
    assert _Fit(-999, -999, 10 * misses, misses).beats(tries)
    assert not _Fit(-999, -999, 10 * misses + 9, misses + 1).beats(tries)


def moved(rows, settled=True):
    spots = [(i, t) for i, r in enumerate(rows) for t, kept in enumerate(r.mask) if kept]
    gaps = [rows[i].actor[t] - rows[i].rollout[t] for i, t in spots]
    return misplaced(rows, spots, gaps, settled)


def noisy(rng, scores, size=0.01):
    return [min(0.0, x + rng.gauss(0, size)) for x in scores]


@pytest.mark.parametrize("settled", [True, False])
def test_a_shift_is_found_across_masked_tokens_and_not_in_noise(settled):
    rng = random.Random(3)
    scores = [-rng.expovariate(1) for _ in range(60)]
    late, early = noisy(rng, [-9.0, *scores[:-1]]), noisy(rng, [*scores[1:], -9.0])
    assert "belongs to the previous token" in moved([row(scores=scores, actor=late)], settled)[0]
    assert "belongs to the next token" in moved([row(scores=scores, actor=early)], settled)[0]
    mask = [t % 7 != 3 for t in range(60)]
    assert "previous token" in moved([row(scores=scores, actor=late, mask=mask)], settled)[0]
    other = [-rng.expovariate(1) for _ in range(60)]
    assert moved([row(scores=scores, actor=other)], settled) == ("", 0)
    assert moved([row(scores=scores, actor=noisy(rng, scores))], settled) == ("", 0)
    assert moved([row(scores=scores[:5], actor=late[:5])], settled) == ("", 0)  # too few tokens
    # Newer weights that are sure of the first token look shifted, but only in one direction.
    sure = [row(str(i), [-1.5, 0.0, 0.0, 0.0], [-0.01, 0.0, 0.0, 0.0]) for i in range(64)]
    assert moved(sure, settled) == ("", 0)


@pytest.mark.parametrize("settled", [True, False])
def test_a_swap_is_named_whether_or_not_the_weights_are_known(settled):
    rng = random.Random(5)
    texts = [[-rng.expovariate(1) for _ in range(40)] for _ in range(12)]
    rows = [row(f"r{i}", x, noisy(rng, x)) for i, x in enumerate(texts)]
    assert moved(rows, settled) == ("", 0)
    swapped = list(rows)
    swapped[4] = row("r4", texts[4], noisy(rng, texts[9]))
    swapped[9] = row("r9", texts[9], noisy(rng, texts[4]))
    text, first = moved(swapped, settled)
    assert first == 4 and "2 responses fit another response, r4 has those of r9" in text
    turned = [row(f"r{i}", x, noisy(rng, texts[(i + 1) % 12])) for i, x in enumerate(texts)]
    assert "12 responses fit another response, r0 has those of r1" in moved(turned, settled)[0]
    once = [*rows[:4], swapped[4], *rows[5:]]  # the scores of one response were written twice
    assert moved(once, settled) == ("", 0)  # or two responses hold the same text
    ids = [replace(r, tokens=tuple(rng.randrange(9**5) for _ in range(40))) for r in once]
    assert "response r4 fit another response, r4 has those of r9" in moved(ids, settled)[0]
    ids[4] = replace(ids[4], tokens=None)  # not known for this one, so the scores have to tell
    assert moved(ids, settled) == ("", 0)


def test_a_shift_that_no_short_response_shows_alone_shows_in_all_of_them():
    rng = random.Random(6)
    texts = [[-rng.expovariate(1) for _ in range(4)] for _ in range(40)]
    late = [row(str(i), x, noisy(rng, [-9.0, *x[:-1]])) for i, x in enumerate(texts)]
    assert "every trainer score belongs to the previous token" in moved(late)[0]
    assert moved(late[:1]) == ("", 0)


@pytest.mark.parametrize("size", [0.3, 1.0, 4.0])
def test_other_weights_are_never_taken_for_a_misplaced_response(size):
    """Weights that nobody recorded may explain any gap, so a false claim here is a false FAIL."""
    for seed in range(60):
        rng = random.Random(f"{size}{seed}")
        shape = rng.choice([(2, 60), (12, 20), (60, 6)])
        texts = [[-rng.expovariate(rng.choice([1, 20])) for _ in range(shape[1])]] * 2
        texts += [[-rng.expovariate(rng.choice([1, 20])) for _ in range(shape[1])]] * (shape[0] - 2)
        rows = [row(str(i), x, noisy(rng, x, size)) for i, x in enumerate(texts)]
        assert moved(rows, settled=False) == ("", 0), (size, seed)


def test_two_short_rows_that_changed_places_vouch_for_each_other():
    found = 0
    for seed in range(20):
        rng = random.Random(seed)
        texts = [
            [-rng.expovariate(20 if rng.random() < 0.7 else 0.7) for _ in range(12)]
            for _ in range(128)
        ]
        rows = [row(str(i), x, noisy(rng, x)) for i, x in enumerate(texts)]
        rows[3] = row("3", texts[3], noisy(rng, texts[9]))
        rows[9] = row("9", texts[9], noisy(rng, texts[3]))
        found += moved(rows)[1] == 3
    assert found >= 18


def test_known_weights_make_a_weaker_fit_enough():
    """In a short, mostly certain answer little is left to compare. That the others agree helps."""
    found = {True: 0, False: 0}
    for seed in range(40):
        rng = random.Random(seed)
        texts = [
            [-rng.expovariate(20 if rng.random() < 0.7 else 0.7) for _ in range(8)]
            for _ in range(30)
        ]
        rows = [row(str(i), x, noisy(rng, x)) for i, x in enumerate(texts)]
        rows[3] = row("3", texts[3], noisy(rng, texts[5]))
        rows[5] = row("5", texts[5], noisy(rng, texts[3]))
        for settled in found:
            found[settled] += moved(rows, settled)[1] == 3
    assert found[True] >= 24 and found[True] > found[False] + 5, found


def test_only_numbers_that_fit_sixteen_bits_count_as_rounded():
    assert _is_bf16(-1.0) and _is_bf16(-0.0986328125) and _is_bf16(0.0)
    assert not _is_bf16(-0.1) and not _is_bf16(-1 - 1e-9)


def test_a_copy_is_told_from_a_stack_that_agrees_on_most_tokens():
    rng = random.Random(1)
    texts = [[-rng.expovariate(1) for _ in range(30)] for _ in range(6)]
    copies = [row(str(i), x) for i, x in enumerate(texts)]
    assert "6 of 6 responses are bit-identical" in copied(copies)
    others = [row(str(i), x, noisy(rng, x)) for i, x in enumerate(texts)]
    assert not copied(others)
    assert "the scores of 1 of 6 responses" in copied([copies[0], *others[1:]])
    single = [struct.unpack("f", struct.pack("f", x))[0] for x in texts[0]]
    assert single != texts[0] and copied([row(scores=texts[0], actor=single)])
    # Most tokens of each response are equal: three whole ones among them are no surprise.
    mostly = [row(str(i), x, [*x[:20], *noisy(rng, x[20:])]) for i, x in enumerate(texts)]
    assert not copied([*copies[:3], *mostly[3:]])
    # Certain tokens agree on every stack, and a few equal ones in one short response can.
    assert not copied([row(scores=[0.0, -1e-7, -1e-4, 0.0])])
    assert not copied([row(scores=texts[0][:9]), *others[1:]])
    assert copied([row(scores=[-0.11, -0.69, -0.02, -1.2])])
