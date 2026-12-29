"""Apply patches/verl-capture.patch on pinned upstream code with real batches and unpadding."""

import ast
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from rewardcheck import parity
from rewardcheck.parity.capture import OWN, effective

pytestmark = pytest.mark.compat
PATCH = Path(__file__).parents[2] / "patches" / "verl-capture.patch"
SCRIPT = "scripts/rollout_logprob_diff.py"
GATE = parity.Gate(max_p99=0.15, max_tail_rate=0.01)


@pytest.fixture(scope="module")
def upstream(tmp_path_factory):
    """The functions the patch adds, with the imports they need and none of the cluster setup."""
    source, home = Path(os.environ["VERL_DIR"]), tmp_path_factory.mktemp("patched")
    (home / "scripts").mkdir()
    shutil.copy(source / SCRIPT, home / SCRIPT)
    subprocess.run(["git", "apply", str(PATCH)], cwd=home, check=True)
    tree = ast.parse((home / SCRIPT).read_text())
    names = ("flat_options", "plain", "save_capture")
    added = [n for n in tree.body if getattr(n, "name", "") in names]
    used = {n.id for part in added for n in ast.walk(part) if isinstance(n, ast.Name)}
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    wanted = [n for n in imports if used & {alias.asname or alias.name for alias in n.names}]
    (home / "capture.py").write_text(ast.unparse(ast.Module([*wanted, *added], [])))
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(source)
        from hydra import compose, initialize_config_dir

        spec = importlib.util.spec_from_file_location("capture", home / "capture.py")
        capture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(capture)
        config_dir = str(source / "verl" / "trainer" / "config")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            options = ["model_engine=megatron", "actor_rollout_ref.rollout.name=sglang"]
            options += ["actor_rollout_ref.rollout.n=2", "actor_rollout_ref.rollout.top_k=-1"]
            config = compose(config_name="ppo_trainer", overrides=options)
        yield capture.save_capture, config, capture.DataProto


def batch(DataProto, rows=16, width=40, wide=12, version=0):
    import numpy as np
    import torch

    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(rows, width, 50, generator=gen) * 2.5
    engine = logits.log_softmax(-1)
    trainer = (logits + 0.02 * torch.randn(logits.shape, generator=gen)).log_softmax(-1)
    ids = torch.multinomial(engine.exp().view(-1, 50), 1, generator=gen).view(rows, width, 1)
    lengths = torch.randint(width // 2, width + 1, (rows, 1), generator=gen)
    starts = torch.randint(0, wide // 2, (rows, 1), generator=gen)
    left = (torch.arange(wide)[None] >= starts).long()
    right = (torch.arange(width)[None] < lengths).long()
    prompts = torch.randint(1, 50, (rows, wide), generator=gen) * left
    seen = torch.cat([left, right], -1)
    responses = ids[..., 0] * right
    last = seen.cumsum(-1) == seen.sum(-1, keepdim=True)
    experts = torch.randint(1, 8, (rows, wide + width, 3, 2), generator=gen, dtype=torch.int16)
    tensors = {
        "prompts": prompts,
        "responses": responses,
        "input_ids": torch.cat([prompts, responses], -1),
        "attention_mask": seen,
        "position_ids": (seen.cumsum(-1) - 1).clamp(min=0),
        "response_mask": right,
        "rollout_log_probs": engine.gather(-1, ids)[..., 0] * right,
        "old_log_probs": trainer.gather(-1, ids)[..., 0] * right,
        "routed_experts": experts * (seen.bool() & ~last)[..., None, None],
    }
    stamp = np.empty(rows, dtype=object)
    stamp[:] = version
    steps = {"min_global_steps": stamp, "max_global_steps": stamp.copy()}
    return DataProto.from_dict(tensors=tensors, non_tensors=steps)


def test_the_capture_reads_back_as_the_batch_it_came_from(upstream, tmp_path):
    save, config, DataProto = upstream
    data = batch(DataProto)
    save(data, config, 0, str(tmp_path))
    case = parity.load(tmp_path)
    direct = parity.from_verl(data, keys=[f"s{i}" for i in range(16)], evidence=case.evidence)
    for ours, theirs in zip(case.rows, direct.rows, strict=True):
        size = len(ours.mask)
        assert (ours.tokens, ours.context) == (theirs.tokens[:size], theirs.context)
        assert ours.rollout == theirs.rollout[:size] and ours.actor == theirs.actor[:size]
        assert not any(theirs.mask[size:])
    evidence = case.evidence
    assert (evidence.rollout_revision, evidence.actor_revision) == ("0", "0")
    assert evidence.inputs_matched is True and evidence.raw_t1_unfiltered is True
    assert evidence.routes and evidence.routes == parity.from_verl(data).evidence.routes
    assert evidence.routes.endswith(" layers=3/3")
    result = parity.check(case, gate=GATE)
    assert result.ok, result
    save(data, config, 0, str(tmp_path / "again"))
    assert evidence.run_id and parity.load(tmp_path / "again").evidence.run_id != evidence.run_id
    shared = (tmp_path / "manifest.json").read_text()
    assert '"context": [' not in shared and '"tokens"' not in shared


def test_what_the_capture_cannot_vouch_for_stays_open(upstream, tmp_path):
    save, config, DataProto = upstream
    save(batch(DataProto, version=None), config, 0, str(tmp_path / "unstamped"))
    save(batch(DataProto, version=3), config, 4, str(tmp_path / "behind"))
    hole = batch(DataProto)
    hole.batch["routed_experts"][2, 14] = 0
    save(hole, config, 0, str(tmp_path / "hole"))
    open_ends = {
        name: parity.check(parity.load(tmp_path / name), gate=GATE)
        for name in ("unstamped", "behind", "hole")
    }
    assert open_ends["unstamped"].next_probe == "record_weight_revisions"
    assert "sampled with weights 3, the trainer scored with 4" in str(open_ends["behind"])
    assert open_ends["hole"].ok and parity.load(tmp_path / "hole").evidence.routes is None


@pytest.mark.parametrize("side", ["rollout_log_probs", "old_log_probs"])
def test_scores_that_are_no_numbers_are_saved_and_reported(upstream, tmp_path, side):
    save, config, DataProto = upstream
    data = batch(DataProto)
    data.batch[side][3, 7] = float("-inf")
    data.batch[side][5, 2] = float("nan")
    save(data, config, 0, str(tmp_path))
    result = parity.check(parity.load(tmp_path), gate=GATE)
    assert (result.status, result.next_probe) == ("FAIL", "fix_invalid_scores"), result
    assert result.first == {"s3": 7, "s5": 2}


def test_experts_are_named_as_the_package_names_them(upstream, tmp_path):
    save, config, DataProto = upstream
    data = batch(DataProto)
    whole = data.batch["routed_experts"]

    def named(experts):
        data.batch["routed_experts"] = experts
        save(data, config, 0, str(tmp_path / "run"))
        ours, theirs = parity.load(tmp_path / "run"), parity.from_verl(data)
        assert ours.evidence.routes == theirs.evidence.routes
        return ours.evidence.routes

    assert named(whole) and named(whole * 0) is None
    dense = whole.clone()
    dense[:, :, 2] = 0
    assert named(dense).endswith(" layers=2/3")
    hole = whole.clone()
    hole[2, 14, 1] = 0  # one layer is missing at one position
    assert named(hole) is None
    assert "layers" not in named(whole[..., :1])  # expert 0 looks like a hole there


def test_the_plan_reads_the_options_verl_resolved(upstream, tmp_path):
    from omegaconf import OmegaConf

    save, config, DataProto = upstream
    data = batch(DataProto)
    data.batch["old_log_probs"][:, 5:20:3] -= 1.5
    save(data, config, 0, str(tmp_path))
    case = parity.load(tmp_path)
    nested = OmegaConf.to_container(config, resolve=True)
    assert "algorithm.rollout_correction.bypass_mode=False" in case.context["options"]
    parity.save(case, tmp_path / "again", options=nested)
    assert parity.load(tmp_path / "again").context["options"] == case.context["options"]
    todo = parity.plan(case, parity.check(case, gate=GATE), allow=["r3"])
    assert todo.recipe == (
        "actor_rollout_ref.rollout.enable_rollout_routing_replay=True",
        "actor_rollout_ref.actor.megatron.router_replay.mode=R3",
    ), todo.notes


@pytest.mark.parametrize("engine", ["megatron", "dp", "veomni"])
def test_a_run_of_its_own_changes_no_option_that_scores(upstream, tmp_path, engine):
    """verl copies the name and the length of a run into other settings of the config."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    def options(*change):
        folder = str(Path(os.environ["VERL_DIR"]) / "verl" / "trainer" / "config")
        with initialize_config_dir(config_dir=folder, version_base=None):
            overrides = [f"model_engine={engine}", "actor_rollout_ref.rollout.name=sglang"]
            config = compose(config_name="ppo_trainer", overrides=[*overrides, *change])
        nested = OmegaConf.to_container(config, resolve=True)
        parity.save(parity.Trace(()), tmp_path, options=nested)
        return effective(effective(parity.load(tmp_path).context["options"]), OWN)

    own = (
        "trainer.project_name=x", "trainer.experiment_name=x", "trainer.default_local_dir=/x",
        "trainer.logger=[console]", "trainer.save_freq=7", "trainer.val_before_train=False",
        "data.train_files=/x", "data.seed=9", "actor_rollout_ref.rollout.seed=9",
        "trainer.total_epochs=9", "trainer.total_training_steps=9",
        "trainer.resume_mode=resume_path", "trainer.resume_from_path=/x",
    )  # fmt: skip
    assert options(*own) == options()
    assert options("actor_rollout_ref.rollout.temperature=0.7") != options()


def test_a_temperature_both_sides_divide_by_is_declared(upstream, tmp_path, monkeypatch):
    from omegaconf import open_dict

    monkeypatch.delenv("SGLANG_RETURN_ORIGINAL_LOGPROB", raising=False)
    save, config, DataProto = upstream
    rollout = config.actor_rollout_ref.rollout
    with open_dict(config):
        for name, temperature, top_p in (("warm", 0.7, 1.0), ("cut", 1.0, 0.9)):
            rollout.temperature, rollout.top_p = temperature, top_p
            save(batch(DataProto), config, 0, str(tmp_path / name))
        rollout.temperature, rollout.top_p = 1.0, 1.0
    warm = parity.check(parity.load(tmp_path / "warm"), gate=GATE)
    assert warm.ok and "both after temperature=0.7" in warm.boundary, warm
    # vLLM renormalizes what top-p leaves and the actor does not, so nothing is declared.
    cut = parity.check(parity.load(tmp_path / "cut"), gate=GATE)
    assert cut.status == "UNKNOWN" and cut.next_probe == "recapture_raw_scores_at_temperature_1"


def test_the_nested_batch_of_the_transfer_queue_needs_no_padding(upstream):
    """verl's trainers keep one jagged row per sample, padding only appears for their metrics."""
    import torch
    from tensordict import TensorDict

    *_, DataProto = upstream
    data = batch(DataProto)
    names = {"prompts": 0, "responses": 1, "response_mask": 1}
    names |= {"rollout_log_probs": 1, "old_log_probs": 1}
    kept = data.batch["attention_mask"].bool().split([12, 40], dim=-1)
    rows = {
        name: torch.nested.as_nested_tensor(
            [row[seen] for row, seen in zip(data.batch[name], kept[side], strict=True)],
            layout=torch.jagged,
        )
        for name, side in names.items()
    }
    rows["routed_experts"] = torch.nested.as_nested_tensor(
        [
            x[seen.bool()]
            for x, seen in zip(
                data.batch["routed_experts"], data.batch["attention_mask"], strict=True
            )
        ],
        layout=torch.jagged,
    )
    steps = {"rollout_revision": "0", "actor_revision": "0", "source": "frozen_recompute"}
    evidence = parity.Evidence(**steps, inputs_matched=True, raw_t1_unfiltered=True)
    jagged = parity.from_verl(TensorDict(rows, batch_size=[16]), evidence=evidence)
    padded = parity.from_verl(data, evidence=evidence)
    assert [row.context for row in jagged.rows] == [row.context for row in padded.rows]
    one, two = parity.check(jagged, gate=GATE), parity.check(padded, gate=GATE)
    assert one.ok and one.metrics == two.metrics
    assert jagged.evidence.routes and jagged.evidence.routes == padded.evidence.routes


def test_patch_and_adapter_check_the_ids_the_actor_actually_reads(upstream, tmp_path):
    save, config, DataProto = upstream
    data = batch(DataProto)
    tensors = data.batch
    ids = [
        tokens[kept.bool()].tolist()
        for tokens, kept in zip(tensors["input_ids"], tensors["attention_mask"], strict=True)
    ]
    tensors["input_ids"][0, 10] += 1  # last part of the prompt
    tensors["input_ids"][1, 15] += 1  # generated token
    save(data, config, 0, str(tmp_path))
    direct = parity.from_verl(data, engine_ids=ids)
    for case in (direct, parity.load(tmp_path)):
        assert case.evidence.inputs_matched is False
        result = parity.check(case, gate=GATE)
        assert (result.status, result.next_probe) == ("FAIL", "fix_first_input_divergence")
    assert len(direct.problems) == 2


def test_every_rollout_needs_both_weight_bounds(upstream, tmp_path):
    save, config, DataProto = upstream
    for name in ("min_global_steps", "max_global_steps"):
        data = batch(DataProto)
        del data.non_tensor_batch[name]
        save(data, config, 0, str(tmp_path / name))
        assert parity.load(tmp_path / name).evidence.rollout_revision is None
    data = batch(DataProto)
    for i, stamp in enumerate((None, 0.1, float("nan"), "default", -1, 1)):
        data.non_tensor_batch["min_global_steps"][0] = stamp
        save(data, config, 0, str(tmp_path / str(i)))
        case = parity.load(tmp_path / str(i))
        assert case.evidence.rollout_revision is None
        assert parity.check(case, gate=GATE).status == "UNKNOWN"


@pytest.mark.parametrize(
    "engine,mode,temperature,expected",
    [
        ("vllm", "processed_logprobs", 0.7, "temperature=0.7"),
        ("vllm", "raw_logprobs", 0.7, None),
        ("vllm", "raw_logprobs", 1.0, "raw"),
        ("vllm", "raw_logits", 1.0, None),
        ("vllm", "processed_logprobs", 0.0, None),
        ("sglang", "raw_logprobs", 0.7, None),
    ],
)
def test_the_mode_must_match_the_temperature_the_actor_applied(
    upstream, tmp_path, monkeypatch, engine, mode, temperature, expected
):
    from copy import deepcopy

    save, original, DataProto = upstream
    config = deepcopy(original)
    rollout = config.actor_rollout_ref.rollout
    rollout.name, rollout.temperature = engine, temperature
    if engine == "sglang":
        monkeypatch.setenv("SGLANG_RETURN_ORIGINAL_LOGPROB", "1")
    else:
        rollout.logprobs_mode = mode
    save(batch(DataProto), config, 0, str(tmp_path))
    case = parity.load(tmp_path)
    assert case.context["sampling"]["logprobs_mode"] == mode
    assert case.evidence.raw_t1_unfiltered == (expected == "raw")
    assert case.evidence.transform == (None if expected == "raw" else expected)
    report = parity.check(case, gate=GATE)
    if expected is None:
        assert (report.status, report.next_probe) == (
            "UNKNOWN",
            "recapture_raw_scores_at_temperature_1",
        )
    else:
        assert report.ok


def test_refits_share_a_run_and_numerical_settings_change_the_environment(upstream, tmp_path):
    from copy import deepcopy

    from omegaconf import open_dict

    save, original, DataProto = upstream

    def capture(name, config, version=0):
        save(batch(DataProto, version=version), config, version, str(tmp_path / name), run_id="job")
        return parity.load(tmp_path / name)

    first, second = capture("first", original), capture("second", original, 1)
    assert first.evidence.run_id == second.evidence.run_id == "job"
    assert first.evidence.environment == second.evidence.environment
    assert first.evidence.rollout_revision != second.evidence.rollout_revision
    environments = {first.evidence.environment}
    for name, field, change in (
        ("engine", "rollout", {"dtype": "float16"}),
        ("trainer", "actor.megatron", {"dtype": "float16"}),
        ("model", "model", {"path": "/private/another-model"}),
        ("parallel", "rollout", {"tensor_model_parallel_size": 4}),
    ):
        config = deepcopy(original)
        target = config.actor_rollout_ref
        for key in field.split("."):
            target = target[key]
        with open_dict(target):
            target.update(change)
        changed = capture(name, config)
        assert "/private/" not in changed.evidence.environment
        assert changed.evidence.environment not in environments
        environments.add(changed.evidence.environment)


@pytest.mark.parametrize("kind", ["empty", "mixed_empty", "image", "image_and_wrong_ids"])
def test_patch_and_adapter_distinguish_text_placeholders_from_media(upstream, tmp_path, kind):
    import numpy as np
    import torch

    save, config, DataProto = upstream
    data = batch(DataProto)
    # AgentLoopWorker._compute_multi_modal_inputs returns {} without a processor.
    media = np.array([{} for _ in range(len(data))], dtype=object)
    if kind == "mixed_empty":
        media[1] = None
    if kind.startswith("image"):
        media[2] = {"pixel_values": torch.ones(3, 2, 2)}
    data.non_tensor_batch["multi_modal_inputs"] = media
    engine = [
        tokens[kept.bool()].tolist()
        for tokens, kept in zip(data.batch["input_ids"], data.batch["attention_mask"], strict=True)
    ]
    if kind == "image_and_wrong_ids":
        data.batch["input_ids"][2, 10] += 1
    save(data, config, 0, str(tmp_path))
    ev = parity.Evidence(actor_revision="0", source="frozen_recompute", raw_t1_unfiltered=True)
    direct = parity.from_verl(data, engine_ids=engine, evidence=ev)
    for case in (parity.load(tmp_path), direct):
        report = parity.check(case, gate=GATE)
        if kind == "image_and_wrong_ids":
            assert case.evidence.inputs_matched is False
            assert (report.status, report.next_probe) == ("FAIL", "fix_first_input_divergence")
        elif kind == "image":
            assert case.evidence.inputs_matched is None
            assert (report.status, report.next_probe) == ("UNKNOWN", "compare_input_ids")
        else:
            assert case.evidence.inputs_matched and report.ok, report
