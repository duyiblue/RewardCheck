import json
import math
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from parity_data import EVIDENCE, GATE, scores, slime, trace, verl

from rewardcheck import parity
from rewardcheck.parity.storage import LATER, rescored


class Tensor:
    """What the adapters need from a tensor: tolist, a dtype and a shape."""

    def __init__(self, rows, dtype="torch.float32"):
        self.rows, self.dtype, self.shape = rows, dtype, (len(rows),)

    def tolist(self):
        return self.rows

    def __len__(self):
        return len(self.rows)

    def __bool__(self):
        raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")

    def __getitem__(self, i):
        return Tensor(self.rows[i], self.dtype) if isinstance(self.rows[i], list) else self.rows[i]


class Nested(Tensor):
    """Rows of different length, which torch refuses to turn into a list."""

    is_nested = True

    def tolist(self):
        raise RuntimeError(".tolist() is not supported for tensor subclasses, got NestedTensor")

    def unbind(self):
        return [Tensor(row, self.dtype) for row in self.rows]


def seen(result, names=None):
    """Status and measurements without the sample names."""
    first = {(names or {}).get(key, key): t for key, t in result.first.items()}
    return result.status, result.next_probe, first, result.metrics


def reasons(report):
    return " | ".join(f"{f.position} {f.reason}" for f in report.findings)


def test_both_formats_give_the_same_observation():
    a, c, ids, prompts = scores(responses=12, tokens=60, seed=8)
    mask = [[1] * len(row) for row in ids]
    mask[3][10:20] = [0] * 10
    c[5][7] -= 3
    c[9] = [x - 0.8 for x in c[9]]
    order = list(range(12))
    random.Random(0).shuffle(order)
    from_verl = parity.from_verl(verl(a, c, ids, prompts, mask), evidence=EVIDENCE)
    declared = replace(EVIDENCE, inputs_matched=None, source="unknown", rollout_revision=None)
    from_slime = parity.from_slime(*slime(a, c, ids, prompts, mask, order), evidence=declared)
    one, two = parity.check(from_verl, gate=GATE), parity.check(from_slime, gate=GATE)
    assert one.status == "FAIL" and seen(one) == seen(two)
    assert {row.key: row.prompt for row in from_verl.rows} == {
        row.key: row.prompt for row in from_slime.rows
    }


def test_verl_accepts_a_batch_object_of_tensors():
    a, c, ids, prompts = scores(responses=6, tokens=60)
    data = {name: Tensor(rows) for name, rows in verl(a, c, ids, prompts).items()}
    batch = SimpleNamespace(batch=data)
    result = parity.check(parity.from_verl(batch, evidence=EVIDENCE), gate=GATE)
    assert result.ok and any(name.startswith("prefix") for name in result.metrics)
    for name in ("old_log_probs", "responses", "response_mask"):
        part = SimpleNamespace(batch={k: v for k, v in data.items() if k != name})
        assert f"missing {name}" in reasons(parity.check(parity.from_verl(part), gate=GATE))
    del data["attention_mask"]  # padding can no longer be told from text
    assert parity.from_verl(batch, evidence=EVIDENCE).rows[0].context is None
    data["old_log_probs"] = Tensor(data["old_log_probs"].rows, "torch.bfloat16")
    result = parity.check(parity.from_verl(batch, evidence=EVIDENCE), gate=GATE)
    assert result.status == "UNKNOWN" and "bfloat16" in reasons(result)


def test_verl_accepts_nested_tensors_without_padding():
    a, c, ids, prompts = scores(responses=6, tokens=60)
    rows = {"prompts": prompts, "responses": ids, "rollout_log_probs": a, "old_log_probs": c}
    rows["response_mask"] = [[1] * len(row) for row in ids]
    bare = parity.from_verl({k: Nested(v) for k, v in rows.items()}, evidence=EVIDENCE)
    assert parity.check(bare, gate=GATE).ok
    assert [list(row.context) for row in bare.rows] == prompts
    rows["attention_mask"] = [[1] * len(p + r) for p, r in zip(prompts, ids, strict=True)]
    marked = parity.from_verl({k: Nested(v) for k, v in rows.items()}, evidence=EVIDENCE)
    assert marked.rows == bare.rows


def test_verl_prompts_are_read_from_the_input_where_the_batch_keeps_no_other_copy():
    a, c, ids, prompts = scores(responses=6, tokens=60)
    batch = verl(a, c, ids, prompts)
    whole = parity.from_verl(batch, evidence=EVIDENCE)
    batch["input_ids"] = [x + y for x, y in zip(batch["prompts"], batch["responses"], strict=True)]
    del batch["prompts"]
    case = parity.from_verl(batch, evidence=EVIDENCE)
    assert case.rows == whole.rows and [list(row.context) for row in case.rows] == prompts
    del batch["input_ids"]  # how long each prompt was is still known
    case = parity.from_verl(batch, evidence=EVIDENCE)
    assert [row.prompt for row in case.rows] == list(map(len, prompts))
    assert case.rows[0].context is None


def test_verl_batches_that_cannot_be_compared():
    payload = verl(*scores(responses=4, tokens=60))

    def unknown(batch, text, **kwargs):
        result = parity.check(parity.from_verl(batch, evidence=EVIDENCE, **kwargs), gate=GATE)
        assert result.status == "UNKNOWN" and text in reasons(result), result

    # The bypass branch moves the engine's scores into old_log_probs and drops the original.
    unknown({k: v for k, v in payload.items() if k != "rollout_log_probs"}, "calculate_log_probs")
    unknown({k: v for k, v in payload.items() if k != "old_log_probs"}, "old_log_probs")
    unknown(payload, "one per response", keys=["p", "p", "q", "q"])
    unknown(payload, "3 sample IDs for 4", keys=["p", "q", "r"])
    corrected = payload | {"rollout_is_weights": payload["rollout_log_probs"]}
    unknown(corrected, "pass the mask from before it")
    result = parity.from_verl(corrected, evidence=EVIDENCE, mask=payload["response_mask"])
    assert parity.check(result, gate=GATE).ok


def test_engine_ids_prove_that_both_sides_read_the_same_text():
    a, c, ids, prompts = scores(responses=5, tokens=60)
    open_question = replace(EVIDENCE, inputs_matched=None)
    engine = [[*p, *r] for p, r in zip(prompts, ids, strict=True)]
    payload = verl(a, c, ids, prompts)

    def judge(engine_ids):
        case = parity.from_verl(payload, evidence=open_question, engine_ids=engine_ids)
        return parity.check(case, gate=GATE)

    assert judge(None).status == "UNKNOWN" and judge(engine).ok
    engine[2][3] += 1
    result = judge(engine)
    assert result.status == "FAIL" and result.worst == "sample=2 prompt_token=3"
    assert result.next_probe == "fix_first_input_divergence" and not result.metrics
    engine[2][3] -= 1
    engine[4][len(prompts[4]) + 6] += 1
    assert judge(engine).worst == "sample=4 response_token=6"
    engine[4][len(prompts[4])] += 1
    assert judge(engine).worst == "sample=4 response_token=0"
    engine[4][len(prompts[4]) - 1] += 1
    assert judge(engine).worst == f"sample=4 prompt_token={len(prompts[4]) - 1}"
    engine[4] = [7, *prompts[4], *ids[4]]  # a second BOS token
    assert judge(engine).worst.startswith("sample=4 prompt_token=0")
    engine[4] = [*prompts[4], *ids[4][:-2]]  # one side stopped earlier
    size = len(prompts[4]) + len(ids[4])
    result = judge(engine)
    assert result.worst == f"sample=4 response_token={len(ids[4]) - 2}"
    assert f"hold {size - 2} and {size} tokens" in reasons(result), result


def test_engine_ids_only_vouch_for_what_they_were_compared_with():
    a, c, ids, prompts = scores(responses=5, tokens=60)
    engine = [[*p, *r] for p, r in zip(prompts, ids, strict=True)]
    given = {"rollout": a, "actor": c, "responses": ids, "engine_ids": engine}
    asked = replace(EVIDENCE, inputs_matched=None)

    def matched(**kwargs):
        return parity.from_arrays(**(given | {"evidence": asked} | kwargs))

    assert matched(prompts=prompts).evidence.inputs_matched is True
    for known in (None, [None] * 5, [*prompts[:4], None]):  # a prompt nobody kept
        assert matched(prompts=known).evidence.inputs_matched is None
        assert not matched(prompts=known).problems
    engine[2][len(prompts[2]) + 6] += 1  # the response differs, and that shows without the prompt
    for known in (None, [None] * 5, prompts):
        case = matched(prompts=known, evidence=EVIDENCE)
        result = parity.check(case, gate=GATE)
        assert (result.status, result.worst) == ("FAIL", "sample=2 response_token=6"), result


def test_slime_pairs_by_identity_and_never_by_order():
    a, c, ids, prompts = scores(responses=6, tokens=60)
    rollout, train = slime(a, c, ids, prompts, order=[4, 2, 0, 5, 1, 3])
    case = parity.from_slime(rollout, train, evidence=EVIDENCE)
    assert [row.key for row in case.rows] == ["4", "2", "0", "5", "1", "3"]
    for sample in train["samples"]:
        del sample["rollout_position"]
    assert parity.from_slime(rollout, train, evidence=EVIDENCE).rows == case.rows
    rollout["samples"][0]["index"] = 101
    result = parity.check(parity.from_slime(rollout, train, evidence=EVIDENCE), gate=GATE)
    assert result.status == "UNKNOWN" and "does not name one rollout sample" in reasons(result)
    train["samples"][0]["rollout_position"] = 4
    assert not parity.from_slime(rollout, train, evidence=EVIDENCE).rows


def test_slime_samples_that_name_no_partner_are_not_paired():
    data = scores(responses=4, tokens=60)

    def pairs(name, value):
        rollout, train = slime(*data)
        for sample in train["samples"]:
            sample.pop("rollout_position" if name == "sample_index" else "sample_index")
        train["samples"][2][name] = value
        case = parity.from_slime(rollout, train, evidence=EVIDENCE)
        assert bool(case.rows) != bool(case.problems)
        return [row.key for row in case.rows]

    assert pairs("rollout_position", 2) == pairs("sample_index", 102) == ["0", "1", "2", "3"]
    for wrong in (1, 4, -1):  # taken already, past the end, counted from the end
        assert not pairs("rollout_position", wrong)
    for wrong in (101, 104, None):
        assert not pairs("sample_index", wrong)


@pytest.mark.parametrize(
    ("edit", "position", "text"),
    [
        (lambda r, t: t["tokens"].__setitem__(-2, 7777), "response_token=", "different tokens"),
        (lambda r, t: t["tokens"].__setitem__(1, 7777), "prompt_token=1", "different tokens"),
        (lambda r, t: t["tokens"].append(1), "response_token=", "tokens"),
        (lambda r, t: t.__setitem__("response_lengths", 9), "sample=0", "9 in training"),
        (lambda r, t: t["loss_masks"].__setitem__(4, 0), "response_token=4", "loss mask"),
        (lambda r, t: t["log_probs"].pop(), "sample=0", "log_probs for"),
        (lambda r, t: t["rollout_log_probs"].__setitem__(6, -9.0), "response_token=6", "another"),
        (lambda r, t: t["rollout_log_probs"].__setitem__(6, None), "response_token=6", "another"),
        (lambda r, t: t["rollout_log_probs"].__setitem__(6, math.nan), "response_token=6", "other"),
        (lambda r, t: t["rollout_log_probs"].pop(), "sample=0", "rollout scores for"),
    ],
)
def test_the_first_difference_between_the_dumps_is_named(edit, position, text):
    a, c, ids, prompts = scores(responses=3, tokens=60)
    rollout, train = slime(a, c, ids, prompts)
    train = json.loads(json.dumps(train))  # the ranks hold their own copies
    edit(rollout["samples"][0], train["samples"][0])
    result = parity.check(parity.from_slime(rollout, train, evidence=EVIDENCE), gate=GATE)
    assert result.status == "FAIL" and not result.metrics
    assert position in result.worst and text in reasons(result)
    assert len(result.findings) == 1  # what follows from it is not listed as well


def test_a_sample_removed_from_training_is_still_compared():
    a, c, ids, prompts = scores(responses=4, tokens=60)
    rollout, train = slime(a, c, ids, prompts)
    train = json.loads(json.dumps(train))
    rollout["samples"][1]["remove_sample"] = True
    train["samples"][1]["loss_masks"] = [0] * len(ids[1])
    train["samples"][1]["log_probs"] = [x - 2 for x in a[1]]
    result = parity.check(parity.from_slime(rollout, train, evidence=EVIDENCE), gate=GATE)
    assert result.status == "FAIL" and set(result.first) == {"1"}

    # Without experts of its own such a sample is replayed with expert 0, its scores mean nothing.
    for i, sample in enumerate(rollout["samples"]):
        rows = len(sample["tokens"]) - 1
        sample["rollout_routed_experts"] = None if i == 1 else [[[3, 5]]] * rows
    case = parity.from_slime(rollout, train, evidence=EVIDENCE)
    result = parity.check(case, gate=GATE)
    assert result.ok and "(1 fully masked)" in str(result) and case.evidence.routes, result
    assert not result.note, result  # it is no token the mask hides


def test_a_dump_without_the_training_mask_is_incomplete():
    rollout, train = slime(*scores(responses=4, tokens=60))
    train["samples"][2]["loss_masks"] = None
    result = parity.check(parity.from_slime(rollout, train, evidence=EVIDENCE), gate=GATE)
    assert (result.status, result.next_probe) == ("UNKNOWN", "complete_the_capture"), result
    assert "the train dump holds no loss_masks" in reasons(result)
    assert result.findings[0].position == "sample=2"


@pytest.mark.parametrize(
    "schedule,single", [([2], True), ((2,), True), (2, False), ((), False), ((2, 2), False)]
)
def test_slime_requires_a_single_step_schedule_on_every_shard(schedule, single):
    rollout, train = slime(*scores(responses=4, tokens=60))
    train["dp_shards"].append({"num_microbatches": schedule})
    evidence = parity.Evidence(actor_revision="17", raw_t1_unfiltered=True)
    case = parity.from_slime(rollout, train, evidence=evidence)
    report = parity.check(case, gate=GATE)
    if single:
        assert case.evidence.source == "pre_update_forward" and report.ok
    else:
        assert case.evidence.source == "unknown"
        assert (report.status, report.next_probe) == ("UNKNOWN", "collect_frozen_recompute")


def test_slime_versions_and_schedule_are_evidence():
    data = scores(responses=4, tokens=60)
    bare = parity.Evidence(actor_revision="17", raw_t1_unfiltered=True)

    def case(steps=1, evidence=bare, edit=None):
        rollout, train = slime(*data, steps=steps)
        if edit:
            edit(rollout, train)
        return parity.from_slime(rollout, train, evidence=evidence)

    derived = case().evidence
    assert (derived.source, derived.rollout_revision) == ("pre_update_forward", "17")
    assert derived.inputs_matched is True and parity.check(case(), gate=GATE).ok
    # With several optimizer steps the dump cannot tell when a score was taken.
    assert parity.check(case(steps=2), gate=GATE).next_probe == "collect_frozen_recompute"
    odd = case(edit=lambda r, t: t["dp_shards"][0].update(num_microbatches=2))
    assert parity.check(odd, gate=GATE).next_probe == "collect_frozen_recompute"
    claimed = replace(bare, source="pre_update_forward")
    assert "can follow an update" in reasons(parity.check(case(2, claimed), gate=GATE))
    assert parity.check(case(2, replace(bare, source="frozen_recompute")), gate=GATE).ok
    stale = parity.check(case(evidence=replace(bare, rollout_revision="16")), gate=GATE)
    assert stale.status == "UNKNOWN" and "the capture recorded 17" in reasons(stale)

    def mixed(rollout, train):
        rollout["samples"][2]["weight_versions"] = ["17", "18"]

    result = parity.check(case(edit=mixed), gate=GATE)
    assert result.status == "UNKNOWN" and "spans weight versions 17, 18" in reasons(result)

    def silent(rollout, train):
        for sample in rollout["samples"][1:]:
            sample["weight_versions"] = []

    result = parity.check(case(edit=silent), gate=GATE)  # one sample cannot speak for the others
    assert result.status == "UNKNOWN" and result.next_probe == "record_weight_revisions"
    result = parity.check(case(edit=lambda r, t: r["samples"][0].pop("tokens")), gate=GATE)
    assert result.status == "UNKNOWN" and "holds no tokens" in reasons(result)
    result = parity.check(case(edit=lambda r, t: t.update(format_version=1)), gate=GATE)
    assert result.status == "UNKNOWN" and "format version 2" in reasons(result)
    result = parity.check(case(edit=lambda r, t: t.update(samples=[])), gate=GATE)
    assert result.status == "UNKNOWN" and "no samples" in reasons(result)


def test_expert_routes_have_a_name_only_when_complete():
    data = scores(responses=3, tokens=60)

    def case(hole=False):
        rollout, train = slime(*data)
        rng = random.Random(0)
        for sample in rollout["samples"]:
            sample["rollout_routed_experts"] = [
                [[rng.randrange(1, 8), rng.randrange(8)] for _ in range(2)]
                for _ in sample["tokens"][1:]
            ]
        if hole:
            rollout["samples"][1]["rollout_routed_experts"][5] = [[0, 0], [0, 0]]
        return parity.from_slime(rollout, train, evidence=EVIDENCE).evidence.routes

    assert case() == case() and case().startswith("sha256:")
    assert case(hole=True) is None
    assert parity.route_id([[[1]]], [2]) is None and parity.route_id([None], [1]) is None


class Cube:
    """The part of a NumPy array of (positions, layers, experts) that route_id reads."""

    ndim = 3

    def __init__(self, rows):
        self.rows, self.shape = rows, (len(rows), len(rows[0]), len(rows[0][0]))

    def __len__(self):
        return len(self.rows)

    def __ne__(self, other):
        return Cube([[[x != other for x in layer] for layer in row] for row in self.rows])

    __hash__ = None

    def any(self, axis):
        assert axis == 2
        return Cube([[[any(layer)] for layer in row] for row in self.rows])

    def tolist(self):
        return [[layer[0] for layer in row] for row in self.rows]

    def tobytes(self):
        return bytes(x for row in self.rows for layer in row for x in layer)


@pytest.mark.parametrize("kind", [list, Cube])
def test_a_layer_is_recorded_everywhere_or_nowhere(kind):
    """An engine that recorded a layer at some positions only would replay expert 0 at the rest."""

    def name(edit=None, others=()):
        rows = [[[1 + t % 5, layer] for layer in range(1, 5)] for t in range(6)]
        for t, layer in edit or ():
            rows[t][layer] = [0, 0]
        samples = [rows, *others]
        return parity.route_id(map(kind, samples), map(len, samples))

    whole = name()
    assert whole.startswith("sha256:") and whole.endswith(" layers=4/4")
    dense = [(t, layer) for t in range(6) for layer in (0, 3)]
    assert name(dense).endswith(" layers=2/4")  # the first and the last layer have no experts
    assert name([(4, 1)]) is None and name([*dense, (0, 2)]) is None
    assert name([(t, layer) for t in range(6) for layer in range(4)]) is None
    other = [[[0, 0], *[[2, 3]] * 3]] * 4
    assert name(others=[other]) is None  # the samples disagree on which layers there are
    assert name([(t, 0) for t in range(6)], [other]).endswith(" layers=3/4")


def test_one_expert_for_every_token_may_be_the_first():
    """With top-1 routing expert 0 cannot be told from a layer that was not recorded."""
    rows = [[[t % 2], [1]] for t in range(6)]
    for value in (rows, Cube(rows)):
        assert parity.route_id([value], [6]).startswith("sha256:")
        assert "layers" not in parity.route_id([value], [6])
    assert "layers" not in parity.route_id([[[[], [3]], [[], [4]]]], [2])
    uneven = [[[1, 2]] * 2, [[1, 2]] * 3]
    assert parity.route_id([uneven], [2]) is None


def test_every_position_of_an_array_of_experts_counts():
    """A NumPy array gives its bytes, here one byte per expert and four experts per token."""

    class Array:
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def tobytes(self):
            return bytes(x for row in self.rows for x in row)

    experts = [[0, 3, 1, 7], [0, 0, 0, 2], [5, 0, 0, 0]]
    whole = parity.route_id([Array(experts)], [3])
    assert whole and whole == parity.route_id([Array([list(row) for row in experts])], [3])
    for t in range(3):
        other = [list(row) for row in experts]
        other[t][1] += 1
        assert parity.route_id([Array(other)], [3]) not in (whole, None)
        other[t] = [0] * 4
        assert parity.route_id([Array(other)], [3]) is None
    assert parity.route_id([Array(experts), Array(experts)], [3, 2]) is None
    assert parity.route_id([], []) is None and parity.route_id([Array([])], [0]) is None


def test_a_saved_case_can_be_shared_without_its_text(tmp_path):
    a, c, ids, prompts = scores(responses=4, tokens=60)
    a[1][2] = math.nan
    keys = ["user-4711", "b", "c", "d"]
    case = trace(a, c, ids, prompts, keys=keys, buckets={"b": "long"})
    with pytest.raises(ValueError, match="JSON"):
        parity.save(case, tmp_path / "runs/step17", loss=math.nan)
    path = parity.save(case, tmp_path / "step17", engine="sglang 75665ba", options=["--tp 2"])
    same = parity.load(tmp_path / "step17")
    report = str(parity.check(same, gate=GATE))
    assert report.replace("sample=s1", "sample=b") == str(parity.check(case, gate=GATE))
    assert "sample=s1 response_token=2" in report
    assert [row.tokens for row in same.rows] == [row.tokens for row in case.rows]
    text = path.read_text()
    assert "user-4711" not in text and str(ids[0][:3])[1:-1] not in text.replace("\n", "")
    manifest = json.loads(text)
    assert manifest["context"] == {"engine": "sglang 75665ba", "options": ["--tp 2"]}
    assert [s["prefix"] for s in manifest["samples"]] == ["p0", "p1", "p2", "p3"]
    (tmp_path / "step17" / "tokens.json").unlink()
    shared = parity.load(path)
    assert shared.rows[0].key == "s0" and shared.rows[0].tokens is None
    assert shared.rows[1].bucket == "long" and shared.rows[2].prompt == len(prompts[2])
    assert parity.check(shared, gate=GATE).status == "FAIL"
    b = {"s1": [(-1.0, t) for t in ids[1]]}
    shared = replace(shared, rows=tuple(replace(r, rollout=r.actor) for r in shared.rows))
    broken = replace(
        shared, rows=(shared.rows[0], replace(shared.rows[1], actor=(-9.0,) * len(ids[1])))
    )
    assert "token IDs were not kept" in reasons(parity.check(broken, gate=GATE, prefill=b))
    path.write_text(text.replace("rewardcheck.parity/1", "rewardcheck.parity/9"))
    with pytest.raises(ValueError, match="is not a"):
        parity.load(path)


def test_what_the_loss_read_is_kept_next_to_the_scores(tmp_path):
    a, c, ids, prompts = scores(responses=3, tokens=60)
    case = trace(a, c, ids, prompts, keys=["x", "y", "z"])
    ones = [[1] * len(row) for row in ids]
    weights = {key: [0.5 + i] * len(ids[i]) for i, key in reversed([*enumerate("xyz")])}
    advantages = [[0.25] * len(row) for row in ids]
    advantages[2][1] = math.nan
    given = {"weights": weights, "corrected_mask": ones, "advantages": advantages}
    parity.save(case, tmp_path / "run", per_token=given, framework="verl")
    copy = parity.share(tmp_path / "run", tmp_path / "copy")
    for file in (tmp_path / "run/manifest.json", copy):
        samples = json.loads(file.read_text())["samples"]
        assert [s["weights"][0] for s in samples] == [0.5, 1.5, 2.5]
        assert samples[1]["corrected_mask"] == ones[1] and samples[2]["advantages"][1] == "nan"
    read = {s["key"]: s["weights"] for s in samples}  # a reader can judge the correction again
    report = parity.check_correction(parity.load(copy), weights=read, cap=2.0)
    assert report.status == "FAIL" and report.findings[0].check == "correction_weight"
    for wrong in ({"weights": ones[:2]}, {"weights": ids[0]}, {"responses": ids}):
        with pytest.raises(ValueError, match="one per token"):
            parity.save(case, tmp_path / "none", per_token=wrong)
    assert not (tmp_path / "none").exists()


def test_a_nested_config_is_saved_as_a_list_of_options(tmp_path):
    config = {
        "model_engine": "megatron",
        "trainer": {"logger": ["console"], "unset": {}},
        "actor": {"replay": {"mode": None, "on": True}},
    }
    flat = ["model_engine=megatron", "trainer.logger=['console']"]
    flat += ["actor.replay.mode=None", "actor.replay.on=True"]
    parity.save(trace(*scores()), tmp_path, options=config, job_options=["actor.replay.on=true"])
    context = parity.load(tmp_path).context
    assert context == {"options": flat, "job_options": ["actor.replay.on=true"]}


def test_problems_travel_with_a_saved_case(tmp_path):
    a, c, ids, prompts = scores(responses=3, tokens=60)
    engine = [[*p, *r] for p, r in zip(prompts, ids, strict=True)]
    engine[1][2] += 1
    case = trace(a, c, ids, prompts, keys=["x", "secret", "z"], engine_ids=engine)
    path = parity.save(case, tmp_path)
    assert "secret" not in path.read_text()
    result = parity.check(parity.load(tmp_path), gate=GATE)
    assert result.status == "FAIL" and result.worst == "sample=s1 prompt_token=2"


def test_sglang_requests_and_replies():
    a, c, ids, prompts = scores(responses=3, tokens=60)
    case = trace(a, c, ids, prompts)
    requests = parity.sglang_requests(case, ["1"])
    assert list(requests) == ["1"] and requests["1"]["input_ids"] == [*prompts[1], *ids[1]]
    assert requests["1"]["logprob_start_len"] == len(prompts[1]) - 1
    assert requests["1"]["sampling_params"] == {"max_new_tokens": 0, "temperature": 1.0}
    assert requests["1"]["return_logprob"] is True

    def reply(version="17", start=None):
        start = len(prompts[1]) - 1 if start is None else start
        listed = [[None, prompts[1][start], None]]
        listed += [[-0.1, t, None] for t in prompts[1][start + 1 :]]
        listed += [[x, t, None] for x, t in zip(a[1], ids[1], strict=True)]
        return {"1": {"meta_info": {"input_token_logprobs": listed, "weight_version": version}}}

    expected = {"1": list(zip(a[1], ids[1], strict=True))}
    assert parity.read_sglang(case, reply()) == expected
    for silent in ("default", None):  # SGLang numbers its weights only when it is told to
        with pytest.warns(UserWarning, match="1 of the replies name no weight version.* 17"):
            assert parity.read_sglang(case, reply(silent, start=0)) == expected
    bare = reply(start=0)  # nothing but the response, and one score left out
    listed = bare["1"]["meta_info"]["input_token_logprobs"]
    listed[:] = [[None, ids[1][0], None], *listed[len(prompts[1]) + 1 :]]
    assert parity.read_sglang(case, bare) == {"1": [(None, ids[1][0]), *expected["1"][1:]]}
    del listed[0]
    with pytest.raises(ValueError, match="for every response token"):
        parity.read_sglang(case, bare)
    with pytest.raises(ValueError, match="now serves weights 18"):
        parity.read_sglang(case, reply("18"))
    with pytest.raises(ValueError, match="no input_token_logprobs"):
        parity.read_sglang(case, {"1": {"meta_info": {}}})
    for known in ((), (ids,)):
        with pytest.raises(ValueError, match="needs the prompt"):
            parity.sglang_requests(trace(a, c, *known))


def test_prompt_lengths_and_updates_are_plain_integers_before_checking():
    class Count(int):
        pass

    lengths = Tensor([Count(0), Count(7)], dtype="int64")
    case = trace(
        [[-1], [-2]],
        [[-1.01], [-1.99]],
        lengths=lengths,
        evidence=replace(EVIDENCE, updates=Count(1)),
    )
    assert [r.prompt for r in case.rows] == [0, 7]
    assert all(type(r.prompt) is int for r in case.rows)
    assert type(case.evidence.updates) is int
    assert parity.check(case, gate=replace(GATE, min_tokens=2)).ok


@pytest.mark.trl
def test_numpy_integer_metadata_survives_check_and_save(tmp_path):
    import numpy as np

    a, c, *_ = scores(responses=2, tokens=80)
    expected = trace(a, c, lengths=[0, 7], evidence=replace(EVIDENCE, updates=3))
    plain = parity.check(expected, gate=GATE)
    assert plain.ok
    sizes = np.array([0, 7], dtype=np.int64)
    for lengths in (sizes, list(sizes), np.array(list(sizes), dtype=object)):
        case = trace(a, c, lengths=lengths, evidence=replace(EVIDENCE, updates=np.int64(3)))
        assert parity.check(case, gate=GATE)._inputs == plain._inputs
        assert type(case.evidence.updates) is int
        assert all(type(r.prompt) is int for r in case.rows)
        saved = parity.save(case, tmp_path)
        assert parity.check(parity.load(saved), gate=GATE)._inputs == plain._inputs


def test_wrong_kinds_of_evidence_are_refused():
    with pytest.raises(ValueError, match="source"):
        parity.Evidence(source="trust me")
    with pytest.raises(TypeError, match="inputs_matched"):
        parity.Evidence(inputs_matched="yes")
    with pytest.raises(TypeError, match="updates"):
        parity.Evidence(updates=True)


def test_shapes_that_do_not_fit():
    a, c, ids, _ = scores(responses=3, tokens=60)

    def text(**kwargs):
        given = {"rollout": a, "actor": c, "responses": ids, "evidence": EVIDENCE} | kwargs
        result = parity.check(parity.from_arrays(**given), gate=GATE)
        assert not result.ok
        return reasons(result)

    assert "different sample counts" in text(rollout=a[:2])
    assert "different sample counts" in text(lengths=[2, 3])
    assert "exact 0/1" in text(mask=[[0.5] * len(row) for row in ids])
    assert "covers" in text(mask=[[1] * 3 for _ in ids])
    assert "rollout_log_probs for" in text(rollout=[row[:-1] for row in a])
    assert "is missing" in text(rollout=[a[0], None, a[2]])
    assert "is missing" in text(actor=[c[0], None, c[2]], responses=None)
    assert "one row per response" in text(rollout=a[0][:3], actor=c[0][:3], responses=None)
    assert "one row per response" in text(actor=Tensor(c[0][:3]))
    lost = text(buckets={"0": "long", "user-4711": "long"})
    assert "1 of the buckets name a sample that is not here" in lost and "4711" not in lost
    assert "different sample counts" in text(rollout=[], actor=[])


def test_a_row_that_could_not_be_read_is_reported_once():
    a, c, ids, prompts = scores(responses=3, tokens=60)
    engine = [[*p, *r] for p, r in zip(prompts, ids, strict=True)]
    given = {"responses": ids, "prompts": prompts, "engine_ids": engine, "evidence": EVIDENCE}
    broken = parity.from_arrays(rollout=[a[0], a[1][:-1], a[2]], actor=c, **given)
    assert [row.key for row in broken.rows] == ["0", "2"] and len(broken.problems) == 1, broken
    # A response the mask leaves out reached no loss, so it does not matter what the engine read.
    engine[1] = [9, 9, 9]
    mask = [[int(i != 1)] * len(row) for i, row in enumerate(ids)]
    whole = parity.from_arrays(rollout=a, actor=c, mask=mask, **given)
    assert not whole.problems and whole.evidence.inputs_matched
    assert replace(whole, rows=whole.rows[1:2]).longest == len(prompts[1])
    unsaid = replace(whole.rows[0], prompt=None)
    assert (
        replace(whole, rows=(unsaid,)).longest == len(ids[0])
        and replace(whole, rows=()).longest == 0
    )


def test_padding_without_a_mask_is_asked_about():
    """Padded columns agree on every zero, which waters down whatever the tokens say."""
    a, c, ids, prompts = scores(responses=6, tokens=60)
    long = max(map(len, ids))
    wide = {
        name: [[*row, *[0] * (long - len(row))] for row in rows]
        for name, rows in (("rollout", a), ("actor", c), ("responses", ids))
    }
    case = parity.from_arrays(**wide, prompts=prompts, evidence=EVIDENCE)
    result = parity.check(case, gate=GATE)
    assert (result.status, result.next_probe) == ("UNKNOWN", "complete_the_capture"), result
    assert "is that padding? Pass the mask" in reasons(result)
    mask = [[int(t < len(row)) for t in range(long)] for row in ids]
    given = parity.from_arrays(**wide, mask=mask, prompts=prompts, evidence=EVIDENCE)
    assert parity.check(given, gate=GATE).ok
    # A few short rows stay below what one row alone would show.
    for zeros, status in ((1, "PASS"), (2, "PASS"), (3, "UNKNOWN")):
        rows = [[[*row[:30], *[0.0] * zeros] for row in side] for side in (a, c)]
        case = parity.from_arrays(rollout=rows[0], actor=rows[1], evidence=EVIDENCE)
        assert parity.check(case, gate=GATE).status == status, zeros
    # Eight zeros beyond the first of every row are too many, seven are not.
    for lost, status in (((3, 3, 3, 2), "PASS"), ((3, 3, 3, 3), "UNKNOWN")):
        rows = [
            [[*row[: 30 - n], *[0.0] * n] for row, n in zip(side, lost, strict=False)]
            for side in (a, c)
        ]
        case = parity.from_arrays(rollout=rows[0], actor=rows[1], evidence=EVIDENCE)
        assert parity.check(case, gate=GATE).status == status, lost
    # Rows of their own length were not padded, whatever they end in.
    ends = [[[*row, *[0.0] * 5] for row in side] for side in (a, c)]
    assert parity.check(parity.from_arrays(rollout=ends[0], actor=ends[1], evidence=EVIDENCE),
                        gate=GATE).ok  # fmt: skip


def test_buckets_are_found_by_the_name_or_the_number_of_a_sample():
    a, c, ids, _ = scores(responses=3, tokens=60)
    for named in ({1: "long"}, {"1": "long"}):
        case = parity.from_arrays(rollout=a, actor=c, responses=ids, buckets=named)
        assert [row.bucket for row in case.rows] == ["", "long", ""]


def test_verl_reports_the_weights_every_sample_was_drawn_with():
    a, c, ids, prompts = scores()
    batch = verl(a, c, ids, prompts)
    silent = replace(EVIDENCE, rollout_revision=None)
    for first, last, status, said in (
        ([17] * 16, [17] * 16, "PASS", ""),
        ([16] * 16, [16] * 16, "UNKNOWN", "the engine sampled with weights 16"),
        ([16] + [17] * 15, [17] * 16, "UNKNOWN", "the samples come from weight versions 16, 17"),
        ([None] * 16, [None] * 16, "UNKNOWN", "the weight revision of the engine"),
        ([17] + [None] * 15, [17] * 16, "UNKNOWN", "the weight revision of the engine"),
        ([17], [17], "UNKNOWN", "the weight revision of the engine"),
        ([17] * 16, None, "UNKNOWN", "the weight revision of the engine"),
        ([17.0] * 16, [math.nan] * 16, "UNKNOWN", "the weight revision of the engine"),
    ):
        stamped = {**batch, "min_global_steps": first, "max_global_steps": last}
        case = parity.from_verl(stamped, evidence=silent)
        result = parity.check(case, gate=GATE)
        assert result.status == status and said in str(result), result
    stamped = {**batch, "min_global_steps": [16] * 16, "max_global_steps": [16] * 16}
    case = parity.from_verl(stamped, evidence=EVIDENCE)
    assert "declared rollout weights 17, the capture recorded 16" in str(
        parity.check(case, gate=GATE)
    )


def test_verl_experts_are_named_without_padding_and_without_the_last_token():
    a, c, ids, prompts = scores(responses=4, tokens=8)
    batch = verl(a, c, ids, prompts)

    def experts(hole=None):
        return [
            [[[3, 5]] if kept and (i, t) != hole else [[0, 0]] for t, kept in enumerate(row)]
            for i, row in enumerate(batch["attention_mask"])
        ]

    full = parity.from_verl({**batch, "routed_experts": experts()}, evidence=EVIDENCE)
    sizes = [len(x) + len(y) - 1 for x, y in zip(prompts, ids, strict=True)]
    assert full.evidence.routes == parity.route_id([[[[3, 5]]] * n for n in sizes], sizes)
    last = max(t for t, kept in enumerate(batch["attention_mask"][2]) if kept)
    for hole, found in (((2, last), full.evidence.routes), ((2, last - 1), None)):
        case = parity.from_verl({**batch, "routed_experts": experts(hole)}, evidence=EVIDENCE)
        assert case.evidence.routes == found


def test_verl_experts_of_a_batch_without_padding_are_named_too():
    """The transfer queue holds one row for every token of prompt and response, zeros at the end."""
    a, c, ids, prompts = scores(responses=4, tokens=8)
    jagged = {"prompts": prompts, "responses": ids, "rollout_log_probs": a, "old_log_probs": c}

    def named(masks, short=0):
        """The engine reads up to the token before the last one it generates."""
        ends = [max(t for t, kept in enumerate(own) if kept) for own in masks]
        read = [len(prompt) + end for prompt, end in zip(prompts, ends, strict=True)]
        rows = [
            [[[3, 5]]] * (n - short) + [[[0, 0]]] * (len(p) + len(x) - n + short)
            for n, p, x in zip(read, prompts, ids, strict=True)
        ]
        batch = {**jagged, "response_mask": masks, "routed_experts": rows}
        return parity.from_verl(batch, evidence=EVIDENCE).evidence.routes, read

    whole = [[1] * len(row) for row in ids]
    routes, read = named(whole)
    assert read == [len(x) + len(y) - 1 for x, y in zip(prompts, ids, strict=True)]
    assert routes and routes == parity.route_id([[[[3, 5]]] * n for n in read], read)
    assert named(whole, short=1)[0] is None
    # Tool output after the last generated token has no experts and needs none.
    routes, read = named([[*row[:-2], 0, 0] for row in whole])
    assert routes == parity.route_id([[[[3, 5]]] * n for n in read], read)
    unasked = {**jagged, "response_mask": whole, "routed_experts": [[[[3, 5]]] * 9] * 4}
    unasked["prompts"] = None
    assert parity.from_verl(unasked, evidence=EVIDENCE).evidence.routes is None


def test_a_missing_column_does_not_hide_a_broken_one():
    """THUDM/slime#1861: a request ran twice and kept the scores of both runs, training crashed."""
    batch = verl(*scores(responses=4))
    batch["rollout_log_probs"][1] = batch["rollout_log_probs"][1] * 2
    del batch["old_log_probs"]
    result = parity.check(parity.from_verl(batch, keys="abcd", evidence=EVIDENCE), gate=GATE)
    size = len(batch["response_mask"][1])
    assert result.status == "FAIL" and result.worst == "sample=b", result
    assert f"{2 * size} rollout_log_probs for {size} response tokens" in str(result)
    assert "missing old_log_probs" in str(result)


def test_prompts_are_counted_by_where_they_start(tmp_path):
    a, c, ids, prompts = scores()
    gate = replace(GATE, min_prompts=8)

    def judge(asked, **more):
        return parity.check(trace(a, c, ids, asked, **more), gate=gate)

    # The turns of one conversation go on from one another, in whatever order they are listed.
    turns = [[1, 2, 3, *range(100, 100 + 40 * (i * 7 % 16))] for i in range(16)]
    result = judge(turns)
    assert (result.status, result.next_probe) == ("UNKNOWN", "collect_more_responses")
    assert "1 independent prompt, a pass needs at least 8" in str(result)
    assert judge([[i % 8, 5, *[7] * (i // 8)] for i in range(16)]).ok
    assert "7 independent prompts, a pass needs" in str(
        judge([[i % 7, 5, *[7] * (i // 7)] for i in range(16)])
    )
    # Prompts that only begin alike are different ones.
    assert judge([[1, 2, 3, 100 + i] for i in range(16)]).ok
    assert "2 independent prompts" in str(judge([[]] * 8 + [[4]] * 8))
    # A response that the mask leaves out as a whole brings no prompt.
    mask = [[int(i < 7)] * len(row) for i, row in enumerate(ids)]
    assert "7 independent prompts, a pass" in str(judge(prompts, mask=mask))

    # Where the prompts are at hand, they count and not the names in the file.
    parity.save(trace(a, c, ids, [[5, 6, 7]] * 16), tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    for i, sample in enumerate(manifest["samples"]):
        sample["prefix"] = f"p{i}"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert "1 independent prompt," in str(parity.check(parity.load(tmp_path), gate=gate))

    # Prompts nobody recorded are not counted, and do not undo the others.
    case = trace(a, c, ids, prompts)
    for recorded, count in ((8, None), (7, 7), (1, 1), (0, 0)):
        rows = [r if i < recorded else replace(r, context=None, prefix="")
                for i, r in enumerate(case.rows)]  # fmt: skip
        result = parity.check(replace(case, rows=tuple(rows)), gate=gate)
        said = f"{count} independent prompt{'s' * (count != 1)} on record, a pass needs at least 8"
        assert result.ok if count is None else said in str(result), result


def whole(file):
    """Every whole number of a JSON file."""

    def inside(x):
        inner = x.values() if isinstance(x, dict) else x if isinstance(x, list) else ()
        return [x] if type(x) is int else [n for item in inner for n in inside(item)]

    return inside(json.loads(file.read_text()))


def test_a_shared_case_gives_the_same_report_and_holds_no_token(tmp_path):
    a, c, ids, prompts = scores(responses=6, tokens=80, seed=4)
    ids = [[t + 70000 for t in row] for row in ids]
    prompts = [[t + 70000 for t in row] for row in prompts]
    c = [[x - 0.6 if t % 3 else x for t, x in enumerate(row)] for row in c]
    mask = [[int(t != 5) for t in range(len(row))] for row in ids]
    home = tmp_path / "run"
    secret = {"options": ["--wandb-key", "abc123"], "job_options": ["--wandb-key=abc123"]}
    kept = {
        "framework": "slime", "framework_commit": "7acc881", "engine": "sglang", "moe": True,
        "engine_commit": "75665ba", "device": "8xH100", "precision": "bf16", "split": "probe",
        "parallel": {"tp": 2, "ep": 4}, "weight_receipt": "17 on 2 replicas", "baseline": "b1",
    }  # fmt: skip
    parity.save(trace(a, c, ids, prompts, mask=mask), home, **secret, host="node-7", **kept)
    b = {f"s{i}": [[x - 0.001, t] for x, t in zip(a[i], ids[i], strict=True)] for i in range(6)}
    b["s0"][5] = [None, None]  # an observation nobody scored
    later = {"prefill": b, "prefill_again": {"s1": b["s1"]}, "actor_again": {"s1": c[1]}}
    for name, value in later.items():
        (home / f"{name}.json").write_text(json.dumps(value))
    (home / "report.json").write_text('"70001"')

    path = parity.share(home, tmp_path / "new/shared")
    copy = path.parent
    assert path.name == "manifest.json"
    assert {file.name for file in copy.iterdir()} == {
        "manifest.json",
        *(f"{x}.json" for x in later),
    }

    assert parity.load(copy).context == kept
    assert not [file for file in copy.iterdir() if "abc123" in file.read_text()]

    # The token IDs start at 70,000.
    assert max(whole(home / "prefill.json")) >= 70000
    assert max(n for file in copy.iterdir() for n in [0, *whole(file)]) < 99
    mine, theirs = (
        parity.check(parity.load(place), gate=GATE, **rescored(place)) for place in (home, copy)
    )
    assert mine == theirs and mine.status == "FAIL"
    assert mine.next_probe == "check_weights_then_compare_layers_and_routing", mine
    assert {"A/B", "B/B", "C/C"} <= theirs.metrics.keys()

    # What is there already may hold token IDs, and nothing can be compared without them.
    for source, place, text in (
        (home, home, "not empty"), (home / "manifest.json", copy, "not empty"),
        (copy, tmp_path / "again", "cannot be compared"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=text):
            parity.share(source, place)
    assert not (tmp_path / "again").exists()


def test_a_shared_copy_holds_only_what_it_lists(tmp_path):
    """Whatever else a file next to the scores spells, names of people and tokens stay behind."""
    a, c, ids, prompts = scores(responses=4, tokens=60)
    ids = [[t + 70000 for t in row] for row in ids]
    people = [f"{name}@corp" for name in ("ann", "bob", "cid", "dee")]
    buckets = {name: f"customer {i // 2}" for i, name in enumerate(people)}
    case = trace(a, c, ids, prompts, keys=people, buckets=buckets)
    weights = [[1.0 if x < -1 else math.nan for x in row] for row in a]
    home = tmp_path / "run"
    parity.save(case, home, per_token={"weights": weights}, framework="slime", owner="ann@corp")
    # Pairs with the token ID are what an engine returns, and one more field is easily added.
    again = {f"s{i}": [[x, t] for x, t in zip(c[i], ids[i], strict=True)] for i in range(4)}
    (home / "actor_again.json").write_text(json.dumps(again))
    manifest = json.loads((home / "manifest.json").read_text())
    manifest["samples"][0]["text"] = manifest["note"] = "asked by ann@corp"
    manifest["samples"][1]["prefix"] = "ann@corp"
    (home / "manifest.json").write_text(json.dumps(manifest))
    copy = parity.share(home, tmp_path / "copy").parent
    for file in copy.iterdir():
        assert "corp" not in file.read_text() and "customer" not in file.read_text()
        assert max([0, *whole(file)]) < 99
    shared = json.loads((copy / "manifest.json").read_text())
    assert shared.keys() == manifest.keys() - {"note"}
    assert [s["bucket"] for s in shared["samples"]] == ["b0", "b0", "b1", "b1"]
    assert [s["prefix"] for s in shared["samples"]] == ["p0", "p1", "p2", "p3"]
    kept = {"key", "prefix", "prompt", "bucket", "mask", "rollout", "actor", "weights"}
    assert all(sample.keys() == kept | {"token_groups"} for sample in shared["samples"])
    assert shared["samples"][2]["weights"] == manifest["samples"][2]["weights"]
    assert set(json.loads((copy / "actor_again.json").read_text())["s1"]) == {None}
    # Without the tokens a name written into the file is all there is, and it stays behind too.
    (home / "tokens.json").unlink()
    (home / "actor_again.json").unlink()
    assert [row.prefix for row in parity.load(home).rows][1] == "ann@corp"
    parity.share(home, tmp_path / "copy without tokens")
    text = (tmp_path / "copy without tokens/manifest.json").read_text()
    assert "corp" not in text and json.loads(text)["samples"][1]["prefix"] == "p1"


def test_padding_filled_with_a_token_id_is_not_kept(tmp_path):
    """Early versions of verl padded the scores of the engine like the responses."""
    a, c, ids, prompts = scores(responses=4, tokens=60)
    long, pad = max(map(len, ids)) + 3, 70001
    wide = [[[*row, *[pad] * (long - len(row))] for row in side] for side in (a, c, ids)]
    mask = [[int(t < len(row)) for t in range(long)] for row in ids]
    case = trace(*wide, prompts, mask=mask, processed=wide[0])
    home = parity.save(case, tmp_path / "run").parent
    copy = parity.share(home, tmp_path / "copy").parent
    assert pad not in whole(home / "manifest.json") and pad not in whole(copy / "manifest.json")
    results = [parity.check(one, gate=GATE) for one in (case, parity.load(home), parity.load(copy))]
    assert results[0].ok and not results[0].note, results[0]
    for result in results[1:]:
        assert (result.status, result.note) == ("PASS", "")
        assert result.metrics == results[0].metrics
    kept = [row.rollout[: len(x)] for row, x in zip(parity.load(copy).rows, a, strict=True)]
    assert kept == list(map(tuple, a))


@pytest.mark.parametrize("name", ["rollout", "actor", "processed", *LATER])
@pytest.mark.parametrize("token", [1, 4711])
def test_a_token_id_in_place_of_a_score_is_not_shared(tmp_path, name, token):
    a, c, ids, prompts = scores(responses=2, tokens=60)
    home = tmp_path / "run"
    parity.save(trace(a, c, ids, prompts, processed=a), home)
    if name in LATER:
        side = {f"s{i}": list(row) for i, row in enumerate(c)}
        side["s1"][7] = token
        if name != "actor_again":
            side = {k: [[x, t] for x, t in zip(v, ids[int(k[1])], strict=True)]
                    for k, v in side.items()}  # fmt: skip
        (home / f"{name}.json").write_text(json.dumps(side))
    else:
        manifest = json.loads((home / "manifest.json").read_text())
        manifest["samples"][1][name][7] = token
        (home / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="whole number above 0, which may be a token ID"):
        parity.share(home, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_a_shared_copy_says_that_the_run_differs_from_its_job(tmp_path):
    a, c, ids, prompts = scores(responses=4, tokens=60)
    run = {"options": ["rollout.top_p=1.0", "secret=1"], "job_options": ["rollout.top_p=0.95"]}
    parity.save(trace(a, c, ids, prompts), tmp_path / "run", **run)
    first = parity.share(tmp_path / "run", tmp_path / "copy").parent
    second = parity.share(first, tmp_path / "copy of the copy").parent
    notes = [
        parity.check(parity.load(home), gate=GATE).note
        for home in (tmp_path / "run", first, second)
    ]
    assert "this run had rollout.top_p=1.0 instead of" in notes[0]
    assert "this run had 2 other options, which this shared copy does not name" in notes[1]
    assert notes[1] == notes[2] and "top_p" not in (second / "manifest.json").read_text()
    one = replace(trace(a, c, ids, prompts), context={"job_differs": 1})
    said = "this run had 1 other option, which this shared copy does not name"
    assert said in parity.check(one, gate=GATE).note
    same = {"options": ["rollout.n=8"], "job_options": ["rollout.n=8"]}
    parity.save(trace(a, c, ids, prompts), tmp_path / "same", **same)
    alike = parity.share(tmp_path / "same", tmp_path / "same copy").parent
    assert not parity.load(alike).context
    assert not parity.check(parity.load(alike), gate=GATE).note


def test_a_prefill_with_invalid_scores_is_shared_as_it_is(tmp_path):
    a, c, ids, prompts = scores(responses=2, tokens=60)
    parity.save(trace(a, c, ids, prompts), tmp_path / "run")
    b = {f"s{i}": [list(p) for p in zip(a[i], ids[i], strict=True)] for i in range(2)}
    b["s1"][4][0] = math.nan
    (tmp_path / "run/prefill.json").write_text(json.dumps(b))
    (tmp_path / "shared").mkdir()  # an empty directory is fine
    parity.share(tmp_path / "run", tmp_path / "shared")
    said = [
        str(parity.check(parity.load(home), gate=GATE, **rescored(home)))
        for home in (tmp_path / "run", tmp_path / "shared")
    ]
    assert said[0] == said[1] and "sample=s1 response_token=4" in said[0], said


@pytest.mark.parametrize(
    ("edit", "said"),
    [
        (lambda b: b["s0"][3].__setitem__(1, 5), "s0 response_token=3 the prefill does not name"),
        (lambda b: b["s0"][0].__setitem__(1, None), "s0 response_token=0 the prefill does not na"),
        (lambda b: b["s1"].pop(), "sample=s1 the prefill has 57 scores for 58 response tokens"),
        (lambda b: b["s1"].append([-1, 7]), "sample=s1 the prefill has 59 scores for 58"),
        (lambda b: b.pop("s0"), "PASS"),
        (lambda b: b.update(s9=b.pop("s1")), None),
        (lambda b: b.update(s1=[]), None),
        (lambda b: b.update(s1=None), None),
        (lambda b: b["s1"][8].append("text"), None),
        (lambda b: b["s1"].__setitem__(8, -0.5), None),
        (lambda b: b.update({"ann@corp": b.pop("s1")}), None),
    ],
)
def test_a_wrong_prefill_is_shared_as_wrong_or_not_at_all(tmp_path, edit, said):
    a, c, ids, prompts = scores(responses=2, tokens=60)
    parity.save(trace(a, c, ids, prompts), tmp_path / "run")
    b = {f"s{i}": [list(p) for p in zip(a[i], ids[i], strict=True)] for i in range(2)}
    edit(b)
    (tmp_path / "run/prefill.json").write_text(json.dumps(b))
    if said is None:  # nobody can tell what this holds
        with pytest.raises(ValueError, match=r"prefill.json: sample=\S+ cannot be compared"):
            parity.share(tmp_path / "run", tmp_path / "shared")
        assert not (tmp_path / "shared").exists()
        return
    parity.share(tmp_path / "run", tmp_path / "shared")
    mine, theirs = (
        str(parity.check(parity.load(home), gate=GATE, **rescored(home)))
        for home in (tmp_path / "run", tmp_path / "shared")
    )
    assert mine == theirs and said in mine, mine
    copied = json.loads((tmp_path / "shared/prefill.json").read_text())
    assert {pair[1] for pairs in copied.values() for pair in pairs} <= {None, -1}


def test_the_file_format_in_the_guide_is_complete(tmp_path):
    guide = (Path(__file__).parents[1] / "docs/parity.md").read_text(encoding="utf-8")
    shown = json.loads(guide.split("```json\n")[1].split("```")[0])
    (tmp_path / "manifest.json").write_text(json.dumps(shown))
    case = parity.load(tmp_path)
    result = parity.check(case, gate=parity.Gate(0.15, 0.01, min_tokens=2, min_prompts=1))
    assert result.ok and result.metrics["all tokens"].tokens == 2, result
    parity.save(case, tmp_path / "again")
    written = json.loads((tmp_path / "again/manifest.json").read_text())
    assert written.keys() == shown.keys()
    assert written["samples"] == shown["samples"] and written["context"] == shown["context"]
    left_out = {name: None for name in written["evidence"].keys() - shown["evidence"].keys()}
    assert written["evidence"] == shown["evidence"] | left_out
    shown["samples"][0]["actor"] = [-0.11, "-inf"]
    (tmp_path / "manifest.json").write_text(json.dumps(shown))
    assert parity.check(parity.load(tmp_path)).next_probe == "fix_invalid_scores"


def test_a_prefill_without_token_ids_counts_only_where_the_case_has_none():
    a, c, ids, prompts = scores(responses=6, tokens=80)
    worse = [[x - 0.6 if t % 3 else x for t, x in enumerate(row)] for row in c]
    bare = {str(i): [(x, None) for x in row] for i, row in enumerate(a)}
    shared = trace(a, worse, prompts=None)
    result = parity.check(shared, gate=GATE, prefill=bare)
    assert result.next_probe == "check_weights_then_compare_layers_and_routing", result
    known = parity.check(trace(a, worse, ids, prompts), gate=GATE, prefill=bare)
    assert "does not name the token sampled here" in reasons(known) and "A/B" not in known.metrics
    named = {key: [*pairs[:-1], (pairs[-1][0], 7)] for key, pairs in bare.items()}
    result = parity.check(shared, gate=GATE, prefill=named)
    assert "token IDs were not kept" in reasons(result) and "A/B" not in result.metrics


def test_verl_checks_the_actual_forward_including_observations_and_excluding_padding():
    a, c, ids, prompts = scores(responses=6, tokens=64)
    # A trailing observation remains visible to attention, even after the final loss token.
    marks = [[1] * (len(row) - 1) + [0] for row in ids]
    for left, right in zip(a, c, strict=True):
        left[-1] = right[-1] = 0.0
    batch = verl(a, c, ids, prompts, marks)
    batch["input_ids"] = [p + r for p, r in zip(batch["prompts"], batch["responses"], strict=True)]
    engine = [p + r for p, r in zip(prompts, ids, strict=True)]
    open_question = replace(EVIDENCE, inputs_matched=None)
    # Padding is not part of the comparison. Two copies in the same batch do not prove
    # anything about which tokens the engine saw.
    for row, attention in zip(batch["input_ids"], batch["attention_mask"], strict=True):
        for i, kept in enumerate(attention):
            if not kept:
                row[i] = 12345
    assert parity.from_verl(batch, evidence=open_question).evidence.inputs_matched is None
    case = parity.from_verl(batch, engine_ids=engine, evidence=open_question)
    assert case.evidence.inputs_matched and parity.check(case, gate=GATE).ok
    width = len(batch["prompts"][0])
    for t, position in (
        (width - 1, f"prompt_token={len(prompts[0]) - 1}"),
        (width + 3, "response_token=3"),
        (width + len(ids[0]) - 1, f"response_token={len(ids[0]) - 1}"),
    ):
        batch["input_ids"][0][t] += 1
        for external in (None, engine):
            case = parity.from_verl(batch, engine_ids=external, evidence=EVIDENCE)
            report = parity.check(case, gate=GATE)
            assert case.evidence.inputs_matched is False
            assert (report.status, report.worst) == ("FAIL", f"sample=0 {position}")
            assert report.next_probe == "fix_first_input_divergence"
        batch["input_ids"][0][t] -= 1
    engine[0][-1] += 1
    case = parity.from_verl(batch, engine_ids=engine, evidence=open_question)
    assert case.evidence.inputs_matched is False
    batch["attention_mask"][0][width + len(ids[0]) - 2 :] = [0] * (
        len(batch["responses"][0]) - len(ids[0]) + 2
    )
    case = parity.from_verl(batch, evidence=EVIDENCE)
    assert "attention_mask drops a generated token" in reasons(parity.check(case, gate=GATE))


def test_verl_unpadded_input_ids_and_missing_or_malformed_columns():
    a, c, ids, prompts = scores(responses=4, tokens=60)
    inputs = [p + r for p, r in zip(prompts, ids, strict=True)]
    batch = {
        "input_ids": Nested(inputs),
        "prompts": Nested(prompts),
        "responses": Nested(ids),
        "response_mask": Nested([[1] * len(row) for row in ids]),
        "rollout_log_probs": Nested(a),
        "old_log_probs": Nested(c),
    }
    assert parity.check(parity.from_verl(batch, evidence=EVIDENCE), gate=GATE).ok
    inputs[1][0] += 1
    report = parity.check(parity.from_verl(batch, evidence=EVIDENCE), gate=GATE)
    assert (report.status, report.worst) == ("FAIL", "sample=1 prompt_token=0")
    for column in ("input_ids", "attention_mask", "prompts"):
        case = parity.from_verl({**batch, column: inputs[:-1]}, evidence=EVIDENCE)
        assert parity.check(case, gate=GATE).status == "UNKNOWN"


def test_verl_rejection_without_weights_needs_the_before_mask():
    batch = verl(*scores(responses=6, tokens=60))
    late = parity.from_verl(batch, after_correction=True, evidence=EVIDENCE)
    report = parity.check(late, gate=GATE)
    assert report.status == "UNKNOWN" and "mask from before" in reasons(report)
    case = parity.from_verl(
        batch, after_correction=True, mask=batch["response_mask"], evidence=EVIDENCE
    )
    assert parity.check(case, gate=GATE).ok


@pytest.mark.parametrize("missing", [None, "default", "", "unknown"])
def test_slime_cannot_infer_one_version_from_a_partially_stamped_response(missing):
    rollout, train = slime(*scores(responses=4, tokens=60))
    parts = rollout["samples"][1]["weight_versions"]
    parts.append(missing)
    for ev in (EVIDENCE, replace(EVIDENCE, rollout_revision=None)):
        case = parity.from_slime(rollout, train, evidence=ev)
        assert case.evidence.rollout_revision is None
        result = parity.check(case, gate=GATE)
        assert (result.status, result.next_probe) == ("UNKNOWN", "record_weight_revisions")
    parts[-1] = "17"
    assert parity.check(parity.from_slime(rollout, train, evidence=EVIDENCE), gate=GATE).ok


@pytest.mark.parametrize("wrong", [[17] * 5, None, [17.5] * 4, [-1] * 4, [True] * 4, 17])
def test_verl_stamps_must_cover_exactly_the_batch_with_whole_nonnegative_steps(wrong):
    batch = verl(*scores(responses=4, tokens=60))
    batch.update(min_global_steps=[17] * 4, max_global_steps=wrong)
    for ev in (EVIDENCE, replace(EVIDENCE, rollout_revision=None)):
        case = parity.from_verl(batch, evidence=ev)
        assert case.evidence.rollout_revision is None
        assert parity.check(case, gate=GATE).status == "UNKNOWN"


@pytest.mark.parametrize("wrap", [list, Nested])
def test_verl_full_input_ids_keep_the_prefix_without_separate_prompts(wrap):
    a, c, ids, prompts = scores(responses=6, tokens=60)
    engine = [p + r for p, r in zip(prompts, ids, strict=True)]
    inputs = [row[:] for row in engine]
    batch = {
        "input_ids": wrap(inputs),
        "responses": wrap(ids),
        "response_mask": wrap([[1] * len(row) for row in ids]),
        "rollout_log_probs": wrap(a),
        "old_log_probs": wrap(c),
    }
    asked = replace(EVIDENCE, inputs_matched=None)
    good = parity.from_verl(batch, engine_ids=engine, evidence=asked)
    assert good.evidence.inputs_matched and parity.check(good, gate=GATE).ok
    assert parity.from_verl(batch, evidence=asked).evidence.inputs_matched is None
    for t, label in ((0, "prompt_token=0"), (len(prompts[3]) + 2, "response_token=2")):
        inputs[3][t] += 1
        for evidence in (asked, EVIDENCE):
            bad = parity.from_verl(batch, engine_ids=engine, evidence=evidence)
            result = parity.check(bad, gate=GATE)
            assert bad.evidence.inputs_matched is False
            assert (result.status, result.worst) == ("FAIL", f"sample=3 {label}")
        inputs[3][t] -= 1
    engine[3].insert(0, 10001)
    assert (
        parity.check(
            parity.from_verl(batch, engine_ids=engine, evidence=EVIDENCE), gate=GATE
        ).status
        == "FAIL"
    )


@pytest.mark.parametrize("attention", [False, True])
def test_verl_full_forward_missing_a_whole_prompt_cannot_match_the_engine(attention):
    a, c, ids, prompts = scores()
    # When the attention mask spans only responses there is no separate prompt width.
    engine = ids.copy() if attention else [p + r for p, r in zip(prompts, ids, strict=True)]
    engine[3] = prompts[3] + ids[3]
    inputs = engine.copy()
    inputs[3] = ids[3]
    batch = {
        "input_ids": inputs,
        "responses": ids,
        "response_mask": [[1] * len(row) for row in ids],
        "rollout_log_probs": a,
        "old_log_probs": c,
    }
    if attention:
        batch["attention_mask"] = batch["response_mask"]
    asked = replace(EVIDENCE, inputs_matched=None)
    for evidence in (EVIDENCE, asked):
        case = parity.from_verl(batch, engine_ids=engine, evidence=evidence)
        report = parity.check(case, gate=GATE)
        assert case.evidence.inputs_matched is False
        assert report.status == "FAIL" and report.worst.startswith("sample=3 ")
    del batch["input_ids"]
    case = parity.from_verl(batch, engine_ids=engine, evidence=asked)
    assert case.evidence.inputs_matched is None
    assert parity.check(case, gate=GATE).status == "UNKNOWN"


def test_masked_slime_rows_cannot_establish_or_contradict_the_rollout_version():
    a, c, ids, prompts = scores()
    masks = [[int(i != 0)] * len(row) for i, row in enumerate(ids)]
    rollout, train = slime(a, c, ids, prompts, masks)
    evidence = replace(EVIDENCE, rollout_revision=None)
    for row in rollout["samples"][1:]:
        del row["weight_versions"]
    case = parity.from_slime(rollout, train, evidence=evidence)
    assert case.evidence.rollout_revision is None
    assert parity.check(case, gate=GATE).status == "UNKNOWN"
    rollout["samples"][0]["weight_versions"] = ["15", "16"]
    for row in rollout["samples"][1:]:
        row["weight_versions"] = ["17"]
    case = parity.from_slime(rollout, train, evidence=evidence)
    assert case.evidence.rollout_revision == "17" and not case.problems


@pytest.mark.parametrize("missing", ["responses", "token", "engine_ids", "both", "all"])
def test_missing_verl_ids_do_not_prove_a_match_or_hide_another_conflict(missing):
    a, c, ids, prompts = scores()
    batch = verl(a, c, ids, prompts)
    engine = [p + r for p, r in zip(prompts, ids, strict=True)]
    asked = replace(EVIDENCE, inputs_matched=None)
    for i in range(len(ids)) if missing == "all" else (2,):
        if missing == "token":
            batch["responses"][i][0] = None
        elif missing != "engine_ids":
            batch["responses"][i] = None
        if missing in ("both", "engine_ids", "all"):
            engine[i] = None
    case = parity.from_verl(batch, engine_ids=engine, evidence=asked)
    assert case.evidence.inputs_matched is None
    assert parity.check(case, gate=GATE).status == "UNKNOWN"
    if missing != "all":
        engine[3][0] += 1
        case = parity.from_verl(batch, engine_ids=engine, evidence=asked)
        result = parity.check(case, gate=GATE)
        assert (result.status, result.worst) == ("FAIL", "sample=3 prompt_token=0")


@pytest.mark.parametrize("use_keys", [False, True])
def test_verl_missing_scores_do_not_shift_or_suppress_input_checks(use_keys):
    a, c, ids, prompts = scores()
    batch = verl(a, c, ids, prompts)
    engine = [p + r for p, r in zip(prompts, ids, strict=True)]
    names = [f"r{i + 9}" for i in range(len(ids))] if use_keys else None
    batch["old_log_probs"][1] = None
    case = parity.from_verl(batch, engine_ids=engine, keys=names, evidence=EVIDENCE)
    assert parity.check(case, gate=GATE).status == "UNKNOWN"
    engine[3][0] += 1
    case = parity.from_verl(batch, engine_ids=engine, keys=names, evidence=EVIDENCE)
    result = parity.check(case, gate=GATE)
    assert result.status == "FAIL"
    assert result.worst == f"sample={names[3] if use_keys else '3'} prompt_token=0"


def test_unpadded_verl_forward_ids_supply_real_prompts_for_the_gate():
    a, c, ids, prompts = scores()
    engine = [p + r for p, r in zip(prompts, ids, strict=True)]
    batch = {
        "input_ids": engine,
        "responses": ids,
        "response_mask": [[1] * len(row) for row in ids],
        "rollout_log_probs": a,
        "old_log_probs": c,
    }
    asked = replace(EVIDENCE, inputs_matched=None)
    case = parity.from_verl(batch, engine_ids=engine, evidence=asked)
    assert [row.context for row in case.rows] == list(map(tuple, prompts))
    assert [row.prompt for row in case.rows] == list(map(len, prompts))
    assert len({row.prefix for row in case.rows}) == len(prompts)
    assert parity.check(case, gate=parity.Gate(0.15, 0.05)).ok


def test_verl_no_attention_does_not_count_right_padding_as_a_sampled_token():
    batch = {
        "responses": [[1, 2, 0]],
        "prompts": [[7, 8]],
        "input_ids": [[7, 8, 1, 2, 0]],
        "response_mask": [[1, 1, 0]],
        "rollout_log_probs": [[-0.4, -0.8, 0]],
        "old_log_probs": [[-0.405, -0.79, 0]],
    }
    gate = replace(GATE, min_tokens=2)
    asked = replace(EVIDENCE, inputs_matched=None)
    engine = [[7, 8, 1, 2]]
    case = parity.from_verl(batch, engine_ids=engine, evidence=asked)
    assert parity.check(case, gate=gate).ok
    engine[0][3] = 9
    case = parity.from_verl(batch, engine_ids=engine, evidence=asked)
    assert parity.check(case, gate=gate).worst == "sample=0 response_token=1"
    engine[0][3] = 2
    del batch["prompts"]
    case = parity.from_verl(batch, engine_ids=engine, evidence=asked)
    assert parity.check(case, gate=gate).status == "UNKNOWN"


def test_verl_multimodal_inputs_need_more_than_matching_text():
    a, c, ids, prompts = scores()
    batch = verl(a, c, ids, prompts)
    engine = [p + r for p, r in zip(prompts, ids, strict=True)]
    media = [{} for _ in ids]
    batch["multi_modal_inputs"] = Tensor(media)
    asked = replace(EVIDENCE, inputs_matched=None)
    case = parity.from_verl(batch, engine_ids=engine, evidence=asked)
    assert parity.check(case, gate=GATE).ok
    media[0] = {"pixel_values": Tensor([1, 2])}
    for evidence in (asked, EVIDENCE):
        case = parity.from_verl(batch, engine_ids=engine, evidence=evidence)
        assert case.evidence.inputs_matched is None
        assert parity.check(case, gate=GATE).status == "UNKNOWN"
    engine[0][0] += 1
    case = parity.from_verl(batch, engine_ids=engine, evidence=asked)
    assert parity.check(case, gate=GATE).status == "FAIL"
