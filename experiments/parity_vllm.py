"""The parity check on a live engine: vLLM samples, scores again in a prefill and names its experts.

    .venv-vllm/bin/python -m experiments.parity_vllm OUT            # OUT is from parity.py train
    .venv-vllm/bin/python -m experiments.parity_vllm OUT --part updates

Needs the CPU build of vLLM 0.36.0 and no GPU. Its scheduler, prefix cache, sampler, weight reload
and LoRA manager run, and transformers takes the trainer's part. Three parts start an engine with
one function changed: two undo a fix that vLLM has made, one adds a fix that it does not have yet.
"""

import argparse
import itertools
import json
import os
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Self

os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "1")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
os.environ |= {"HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}
os.environ["VLLM_RELOAD_MODE"] = "layerwise"  # the other mode refuses the CPU's linear layers

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3ForCausalLM
from vllm import LLM, ModelRegistry, SamplingParams
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers import vocab_parallel_embedding as embedding
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm
from vllm.model_executor.models import qwen3, qwen3_moe
from vllm.v1.core import kv_cache_utils

from experiments import parity as offline
from experiments.parity import HEALTHY, LENGTH, SEEDS, judge, load, moved, prompts, rescore, trace
from rewardcheck import parity

FRESH = tuple(range(101, 109))
COUNTED = ("num_preemptions", "spec_decode_num_drafts", "spec_decode_num_accepted_tokens")
SAMPLING = {  # what the capture calls raw scores at temperature 1
    "temperature 0.7": {"temperature": 0.7},
    "top-p 0.95": {"top_p": 0.95},
    "top-k 20": {"top_k": 20},
    "min-p 0.05": {"min_p": 0.05},
    "repetition penalty 1.1": {"repetition_penalty": 1.1},
}
TRAINER = (  # the same faults as in parity.py
    "router weights loaded as zeros",
    "two experts loaded in each other's place",
    "rotary base 1.5 times larger",
    "rotary frequencies cast to bf16",
    "logits read one position late",
)


# --- the engine ----------------------------------------------------------------------------------


def widened(model: type) -> type:
    """The same model, with its bfloat16 logits handed over as float32.

    vLLM's sampling kernels start with that conversion. On a CPU, Triton needs hours to compile
    their bfloat16 version or runs out of memory.
    """
    return type(model.__name__, (model,), {
        "compute_logits": lambda self, hidden: model.compute_logits(self, hidden).float()
    })  # fmt: skip


def pack_experts_again() -> None:
    """vLLM packs experts for its CPU kernel at start and leaves reloaded ones unpacked.

    Found with this experiment. https://github.com/vllm-project/vllm/pull/70729 had already
    described it and was still open on December 27, 2026.
    """
    setup = UnquantizedFusedMoEMethod._setup_kernel

    def setup_kernel(self: Any, layer: Any, w13: torch.Tensor, w2: torch.Tensor) -> None:
        reload = self.moe_kernel is not None
        setup(self, layer, w13, w2)
        if reload:
            self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    UnquantizedFusedMoEMethod._setup_kernel = setup_kernel


def undo_67782() -> None:
    """Before https://github.com/vllm-project/vllm/pull/67782 a tied head kept its old weights."""

    def process(self: Any, layer: torch.nn.Module) -> None:
        dispatch_cpu_unquantized_gemm(layer, remove_weight=False)

    embedding.UnquantizedEmbeddingMethod.process_weights_after_loading = process
    embedding.VocabParallelEmbedding._finalize_cpu_embedding = lambda self: None


def undo_59335() -> None:
    """Before https://github.com/vllm-project/vllm/pull/59335 the cache knew adapters by name."""

    def keys(request: Any) -> list[tuple[str, str]]:
        return [("lora", request.lora_request.lora_name)] if request.lora_request else []

    kv_cache_utils._gen_lora_extra_hash_keys = keys


# Each process of the engine imports this module, so the changes reach all of them.
CHANGES = {"pack": pack_experts_again, "67782": undo_67782, "59335": undo_59335}
for architecture in (qwen3.Qwen3ForCausalLM, qwen3_moe.Qwen3MoeForCausalLM):
    ModelRegistry.register_model(architecture.__name__, widened(architecture))
if change := os.environ.get("PARITY_VLLM_CHANGE"):
    CHANGES[change]()


class Engine:
    def __init__(self, model: Path, change: str = "", **options: Any) -> None:
        os.environ["PARITY_VLLM_CHANGE"] = change
        self.change = change
        self.llm = LLM(
            model=str(model), skip_tokenizer_init=True, dtype="bfloat16", max_model_len=1024,
            block_size=32, enforce_eager=True, disable_log_stats=False,
            **{"max_num_seqs": 16, "logprobs_mode": "processed_logprobs", **options},
        )  # fmt: skip
        self.llm.llm_engine.set_weight_version("7")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.llm.llm_engine.engine_core.shutdown()

    def counted(self) -> Counter[str]:
        """The engine's own counters, to show that a feature was really in use."""
        names = {f"vllm:{name}": name for name in COUNTED}
        found = ((names.get(m.name), getattr(m, "value", 0)) for m in self.llm.get_metrics())
        return Counter({name: int(value) for name, value in found if name})

    def sample(self, texts: list, seed: int, lora: Any = None, **options: Any) -> dict[str, Any]:
        """A with the engine's own record of its weights and experts, then B from a second request."""
        wanted = [
            SamplingParams(
                max_tokens=LENGTH, logprobs=0, seed=1000 * seed + i, ignore_eos=True,
                detokenize=False, **options,
            )
            for i in range(len(texts))
        ]  # fmt: skip
        ask, before = [{"prompt_token_ids": p} for p in texts], self.counted()
        replies = self.llm.generate(ask, wanted, use_tqdm=False, lora_request=lora)
        counted = dict(self.counted() - before)
        texts = [p for p, reply in zip(texts, replies, strict=True) for _ in reply.outputs]
        done = [output for reply in replies for output in reply.outputs]
        ids = [list(o.token_ids) for o in done]
        a = [
            [step[t].logprob for step, t in zip(o.logprobs, r, strict=True)]
            for o, r in zip(done, ids, strict=True)
        ]
        again = SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False)
        ask = [{"prompt_token_ids": p + r} for p, r in zip(texts, ids, strict=True)]
        b, second = [], self.llm.generate(ask, again, use_tqdm=False, lora_request=lora)
        for r, reply in zip(ids, second, strict=True):
            listed = reply.prompt_logprobs[-len(r) :]
            b.append([step[t].logprob for step, t in zip(listed, r, strict=True)])
        found = {"prompts": texts, "responses": ids, "a": a, "b": b, "seed": seed}
        found["counted"] = counted
        found["versions"] = sorted({span.version for o in done for span in o.weight_versions or ()})
        found["cached"] = sum(reply.num_cached_tokens or 0 for reply in replies)
        if done[0].routed_experts is not None:
            found["experts"] = [torch.from_numpy(o.routed_experts.astype("int64")) for o in done]
        return found

    def update(self, weights: Path, version: str, reset: bool = True) -> None:
        self.llm.collective_rpc("reload_weights", kwargs={"weights_path": str(weights)})
        self.llm.llm_engine.set_weight_version(version)
        if reset:
            assert self.llm.reset_prefix_cache()


# --- the trainer ---------------------------------------------------------------------------------


def scored(got: dict[str, Any], model: Any, case: str, side: str, **how: Any) -> dict[str, Any]:
    c = rescore(model, got["prompts"], got["responses"], **how)
    where = "cpu, vLLM 0.36.0 bf16, trainer transformers bf16"
    return {**got, "case": case, "side": side, "c": c, "where": where}


def replayed(got: dict[str, Any], model: Any, **how: Any) -> dict[str, Any]:
    """Score again with the experts the engine named, then once more without."""
    pair = got["prompts"], got["responses"]
    sizes = [len(p) + len(r) - 1 for p, r in zip(*pair, strict=True)]
    got["routes"] = parity.route_id([r.numpy() for r in got["experts"]], sizes)
    got["replayed"] = rescore(model, *pair, got["experts"], **how)
    got["again"] = rescore(model, *pair, **how)
    return got


def dense(out: Path) -> Path:
    """A small Qwen3 whose head is its embedding, trained for a minute on the same text."""
    home = out / "tied"
    if not (home / "config.json").exists():
        torch.manual_seed(0)
        config = Qwen3Config(
            vocab_size=257, hidden_size=192, intermediate_size=512, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, head_dim=48, tie_word_embeddings=True,
            max_position_embeddings=4096, bos_token_id=256, eos_token_id=256, pad_token_id=256,
        )  # fmt: skip
        model, data = Qwen3ForCausalLM(config), offline.corpus()[0]
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.95))
        for _ in range(250):
            x = torch.stack([data[i : i + 192] for i in torch.randint(0, len(data) - 192, (8,))])
            optimizer.zero_grad()
            model(input_ids=x, labels=x).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.bfloat16().save_pretrained(home)
    return home


def adapter(model: Path, home: Path, seed: int, size: float) -> Path:
    """Random LoRA weights for the attention, in the format of PEFT."""
    gen, tensors = torch.Generator().manual_seed(seed), {}
    config = json.loads((model / "config.json").read_text())
    wide = {"q_proj": 192, "v_proj": 96}
    for layer in range(config["num_hidden_layers"]):
        for name, out in wide.items():
            at = f"base_model.model.model.layers.{layer}.self_attn.{name}"
            tensors[f"{at}.lora_A.weight"] = torch.randn(4, 192, generator=gen) * size
            tensors[f"{at}.lora_B.weight"] = torch.randn(out, 4, generator=gen) * size
    home.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.bfloat16().contiguous() for k, v in tensors.items()},
        home / "adapter_model.safetensors",
    )
    settings = {"peft_type": "LORA", "r": 4, "lora_alpha": 4, "target_modules": list(wide)}
    (home / "adapter_config.json").write_text(json.dumps({**settings, "bias": "none"}))
    return home


def merged(model: Path, home: Path) -> Any:
    """The trainer's policy: the same adapter, added to the weights."""
    trainer, found = load(model), load_file(home / "adapter_model.safetensors")
    for name in (n for n in found if n.endswith(".lora_A.weight")):
        at = name.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        w = trainer.get_submodule(at).weight
        delta = found[name.replace("lora_A", "lora_B")].float() @ found[name].float()
        w.data = (w.float() + delta).bfloat16()
    return trainer


# --- the parts, each starts with the healthy runs that set its limits ----------------------------


def sweep(out: Path) -> Iterator[dict[str, Any]]:
    """Mislabeled sampling, trainer faults and an engine that missed an update."""
    same = load(out)
    with Engine(out, enable_return_routed_experts=True) as engine:
        for seed in (*HEALTHY, *FRESH):
            got = scored(engine.sample(prompts(seed), seed), same, "healthy", "none")
            yield replayed(got, same)
        for seed in SEEDS:
            texts = prompts(seed)
            for name, options in SAMPLING.items():
                yield scored(engine.sample(texts, seed, **options), same, name, "engine")
            clean = engine.sample(texts, seed)
            for name in TRAINER:
                fault = offline.CASES[name]
                model = load(out, **fault.config)
                if fault.trainer is not None:
                    fault.trainer(model)
                yield replayed(
                    scored(clean, model, name, fault.side, **fault.how), model, **fault.how
                )
            got = scored(clean, same, "two rows swapped", "trainer")
            got["c"][3], got["c"][7] = got["c"][7], got["c"][3]
            yield got
            for lr in (1e-3, 1e-4):
                newer = moved(out, texts, clean["responses"], lr)
                yield scored(clean, newer, f"engine one update behind, lr {lr:g}", "trainer")


def odds(out: Path) -> Iterator[dict[str, Any]]:
    """Raw scores of tokens that a temperature or a filter drew, and those they were drawn with.

    An engine reports one of the two, so a second engine samples with the same seeds.
    """
    same, found = load(out), []
    wanted = [("healthy", {}, seed) for seed in (*HEALTHY, *SEEDS)]
    wanted += [(f"{name}, raw", how, seed) for name, how in SAMPLING.items() for seed in SEEDS]
    for mode in ("raw_logprobs", "processed_logprobs"):
        with Engine(out, logprobs_mode=mode) as engine:
            found.append([engine.sample(prompts(seed), seed, **how) for _, how, seed in wanted])
    for (name, *_), raw, drawn in zip(wanted, *found, strict=True):
        assert raw["responses"] == drawn["responses"], "the two engines drew other tokens"
        yield {**scored(raw, same, name, "none"), "odds": drawn["a"]}


def features(out: Path) -> Iterator[dict[str, Any]]:
    """Parts of the engine that should not change a score."""
    same = load(out)
    with Engine(out) as engine:
        for seed in HEALTHY:
            yield scored(engine.sample(prompts(seed), seed), same, "healthy", "none")
        for seed in SEEDS:
            got = engine.sample(prompts(seed), seed)
            assert engine.sample(prompts(seed), seed)["cached"] > got["cached"]
            got = engine.sample(prompts(seed), seed + 50)
            yield scored(got, same, "prompts from the prefix cache", "none")
            got = engine.sample(prompts(seed), seed, n=2)
            yield scored(got, same, "two responses per prompt", "none")
    for name, options in {
        "prefill in chunks of 32 tokens": {"max_num_batched_tokens": 32},
        "requests preempted and computed again": {"num_gpu_blocks_override": 60},
        "n-gram speculation": {
            "speculative_config": {
                "method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 3,
            }
        },
    }.items():  # fmt: skip
        with Engine(out, **options) as engine:
            for seed in SEEDS:
                yield scored(engine.sample(prompts(seed), seed), same, name, "none")


def updates(out: Path) -> Iterator[dict[str, Any]]:
    """A weight update sent to the live engine, with and without the fix for its experts."""
    same, newer = load(out), {}
    with Engine(out, "pack") as engine:
        for seed in HEALTHY:
            yield scored(engine.sample(prompts(seed), seed), same, "healthy", "none")
        for seed in SEEDS:
            texts, home = prompts(seed), out / f"update-{seed}"
            newer[seed] = moved(out, texts, engine.sample(texts, seed)["responses"], 1e-3)
            newer[seed].save_pretrained(home)
            engine.update(home, "8", reset=False)
            got = engine.sample(texts, seed + 50)
            yield scored(got, newer[seed], "update, prefix cache kept", "engine")
            assert engine.llm.reset_prefix_cache()
            got = engine.sample(texts, seed + 50)
            yield scored(got, newer[seed], "update", "none")
            engine.update(out, "7")
    for seed, model in newer.items():
        with Engine(out) as engine:
            engine.update(out / f"update-{seed}", "8")
            got = engine.sample(prompts(seed), seed + 50)
            yield scored(got, model, "update, vLLM 0.36.0 as released", "trainer")


def tied(out: Path) -> Iterator[dict[str, Any]]:
    """The same for a model whose head is its embedding, now and before pull request 67782."""
    home = dense(out)
    same = load(home)
    for change in ("", "67782"):
        with Engine(home, change) as engine:
            for seed in HEALTHY if not change else ():
                yield scored(engine.sample(prompts(seed), seed), same, "healthy, tied head", "none")
            for seed in SEEDS:
                texts, at = prompts(seed), out / f"tied-{seed}"
                if not change:
                    clean = engine.sample(texts, seed)["responses"]
                    moved(home, texts, clean, 1e-3).save_pretrained(at)
                engine.update(at, "8")
                name = "update, tied head" + ", before pull request 67782" * bool(change)
                got = engine.sample(texts, seed + 50)
                yield scored(got, load(at), name, "trainer" if change else "none")
                engine.update(home, "7")


def adapters(out: Path) -> Iterator[dict[str, Any]]:
    """A new LoRA adapter under the old name, now and before pull request 59335."""
    home, ids = dense(out), itertools.count(1)
    cases = [("healthy, LoRA", seed, 0.15) for seed in HEALTHY]
    cases += [("new adapter under the old name", seed, 0.15) for seed in SEEDS]
    cases += [("the same, adapters almost alike", seed, 0.05) for seed in SEEDS]
    for change in ("", "59335"):
        with Engine(home, change, enable_lora=True, max_lora_rank=8) as engine:
            for name, seed, size in cases if not change else cases[len(HEALTHY) :]:
                pair = [out / f"lora-{seed}-{size}-{n}" for n in (0, 1)]
                for n, at in enumerate(pair):
                    adapter(home, at, 10 * seed + n, size)
                texts, (old, new) = prompts(seed), pair
                assert engine.llm.reset_prefix_cache()
                if seed in SEEDS:
                    engine.sample(texts, seed, LoRARequest("policy", next(ids), str(old)))
                got = engine.sample(texts, seed + 50, LoRARequest("policy", next(ids), str(new)))
                got["seed"] = seed
                name += ", before pull request 59335" * bool(change)
                got = scored(got, merged(home, new), name, "engine" if change else "none")
                # How far the policy itself moved from the old adapter to the new one.
                before = rescore(merged(home, old), got["prompts"], got["responses"])
                apart = (torch.tensor(before) - torch.tensor(got["c"])).abs()
                yield {**got, "apart": apart.quantile(0.99).item()}


# --- judging -------------------------------------------------------------------------------------

PARTS = {p.__name__: p for p in (sweep, odds, features, updates, tied, adapters)}


def measure(part: str, out: Path) -> dict[str, Any]:
    began, runs = time.time(), []
    for got in PARTS[part](out):
        runs.append(got)
        print(f"{time.time() - began:4.0f} s  {got['case']} {got['seed']}", flush=True)
    healthy = [g for g in runs if g["case"].startswith("healthy") and g["seed"] in HEALTHY]
    gate, rows = parity.calibrate(map(trace, healthy)), []
    for got in runs:
        extra = ("versions", "cached", "counted", "apart")
        rows.append({**judge(got, gate), **{key: got[key] for key in extra if key in got}})
        print(
            "{case:58s} {seed:3d} {status:7s} {p99:7.3f} {largest:7.2f}  {next}".format(**rows[-1])
        )
    record = {"gate": gate.__dict__, "cases": rows}
    if "replayed" in runs[0]:
        # Limits from replayed runs. Those from plain runs already allow for routing flips.
        close = parity.calibrate(trace(got, "replayed") for got in healthy)
        record |= {"replay_gate": close.__dict__, "r3": []}
        for got in (g for g in runs if "replayed" in g and g["seed"] not in HEALTHY):
            trio = (trace(got), trace(got, "replayed", "replay"), trace(got, "again"))
            report = parity.evaluate_r3(*trio, gate=close)
            reason = next(f.reason for f in report.findings if f.status == report.status)
            found = {"case": got["case"], "seed": got["seed"], "status": report.status}
            record["r3"].append({**found, "reason": reason})
            print("replay the experts:", *record["r3"][-1].values())
    return {**record, "torch": torch.__version__, "seconds": round(time.time() - began)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--part", choices=PARTS, action="append")
    args = parser.parse_args()
    for part in args.part or PARTS:
        record = measure(part, args.out)
        (args.out / f"vllm-{part}.json").write_text(json.dumps(record, indent=1) + "\n")
