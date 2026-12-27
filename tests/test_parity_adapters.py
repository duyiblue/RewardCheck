import json
import math
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest
from parity_data import EVIDENCE, GATE, scores, slime, trace, verl

from rewardcheck import parity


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
    assert parity.read_sglang(case, reply("default", start=0)) == expected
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


def test_wrong_kinds_of_evidence_are_refused():
    with pytest.raises(ValueError, match="source"):
        parity.Evidence(source="trust me")
    with pytest.raises(TypeError, match="inputs_matched"):
        parity.Evidence(inputs_matched="yes")


def test_shapes_that_do_not_fit():
    a, c, ids, _ = scores(responses=3, tokens=60)

    def text(**kwargs):
        given = {"rollout": a, "actor": c, "responses": ids, "evidence": EVIDENCE} | kwargs
        result = parity.check(parity.from_arrays(**given), gate=GATE)
        assert not result.ok
        return reasons(result)

    assert "different sample counts" in text(rollout=a[:2])
    assert "exact 0/1" in text(mask=[[0.5] * len(row) for row in ids])
    assert "covers" in text(mask=[[1] * 3 for _ in ids])
    assert "rollout_log_probs for" in text(rollout=[row[:-1] for row in a])
    assert "is missing" in text(rollout=[a[0], None, a[2]])
    assert "is missing" in text(actor=[c[0], None, c[2]], responses=None)
    assert "one row per response" in text(rollout=a[0][:3], actor=c[0][:3], responses=None)
    assert "one row per response" in text(actor=Tensor(c[0][:3]))
    assert "not here: x" in text(buckets={"0": "long", "x": "long"})
    assert "different sample counts" in text(rollout=[], actor=[])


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
