"""AReaL #2004: packed sequences attend to each other under sdpa/eager attention.

Upstream: the real `areal` package at 72bd2b62 (before) and 1e1d0619 (after). FSDPEngine.forward_batch does
          everything for C: padding removal, micro-batching, packing, position ids, attention inputs, the
          model call, gathering logprobs and unpacking.
Harness:  the engine (tiny random Qwen2 in bf16, one sequence at a time), a float32 copy of the same
          weights assigned to FSDPEngine.model, and a one-process gloo group instead of a cluster.
"""
import logging
from types import SimpleNamespace

import torch.distributed as dist
from transformers import AttentionInterface
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as ALL_ATTENTION

from _package import use_areal
from _common import *

BEFORE = "72bd2b62d1adf62ba042bbbebfb07c5650939ca2"
AFTER = "1e1d0619332d1df8cb1c53724f72fdef1c85bdfd"


def trainer_logprobs(sha, model, batch):
    load = use_areal(sha)
    module, cli = load("areal.engine.fsdp_engine"), load("areal.api.cli_args")
    module.AutoConfig.from_pretrained = lambda *a, **k: model.config
    engine = module.FSDPEngine(cli.TrainEngineConfig(
        experiment_name="e", trial_name="t", path="local", attn_impl="sdpa", dtype="float32", optimizer=None,
        mb_spec=cli.MicroBatchSpec(max_tokens_per_mb=256)))
    engine.device = torch.device("cpu")
    engine.parallel_helper = SimpleNamespace(sp_size=1, tp_size=1, dp_size=1)
    engine._initialized, engine._cpu_group, engine.model, engine.logger = True, None, model, logging.getLogger("t10")
    with torch.no_grad():
        return engine.forward_batch(batch)


def main():
    args = arguments()
    if not dist.is_initialized():
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    model = tiny_lm(seed=110, eos_bias=4.0, attn_implementation="sdpa")
    engine = as_engine(model)
    prompts = random_prompts(10, 256, seed=101)
    responses, A = generate(engine, prompts, 48, seed=10, eos=2)
    B = score_all(engine, prompts, responses)
    truth = score_all(model, prompts, responses)
    rows = [p + r for p, r in zip(prompts, responses)]
    ids, width = right_pad(rows, 0)
    batch = dict(input_ids=torch.tensor(ids), attention_mask=torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], dtype=torch.bool))
    registered = ALL_ATTENTION["sdpa"]
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        out = trainer_logprobs(sha, model, {k: v.clone() for k, v in batch.items()})
        # compute_logp returns the logprob of token t+1 at position t
        C = [out[i, len(p) - 1 : len(p) + len(r) - 1].tolist() for i, (p, r) in enumerate(zip(prompts, responses))]
        keys = [f"ep-{i}" for i in range(10)]
        bad = variant == "before"
        finish(args, "t10", "areal-2004", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
            rollout_log_probs=A, old_log_probs=C, prefill=prefill_field(keys, responses, B),
            rollout_revision="v3", actor_revision="v3", source="frozen_recompute", temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous run with sequence packing."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=truth, tol=0.25,
            explanation=(
                "The trainer packed sequences into one row but gave sdpa no per-sequence mask, so every sequence after the first in a micro-batch also attended to the sequences before it. "
                "The first sequence of each micro-batch is correct."
                if bad else "Each packed sequence attends only to itself. A, B and C agree up to bf16 noise."))
    AttentionInterface.register("sdpa", registered)  # undo the global override installed by the fix


if __name__ == "__main__":
    main()
