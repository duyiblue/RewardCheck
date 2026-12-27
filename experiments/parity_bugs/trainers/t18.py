"""NeMo RL #4810: weights sent to the engine omit the LoRA update when activation checkpointing is on.

Upstream: automodel_params_generator and the functions it calls (nemo_rl/models/policy/workers/
          automodel_policy_worker.py) at 30e7db21 (before) and 688880b8 (after), LinearLoRA and
          canonical_parameter_fqn from the nemo-automodel 0.7.0 wheel, and torch's checkpoint_wrapper.
Harness:  the policy (tiny random Qwen2 in float32 with LinearLoRA on q_proj and v_proj; the size of the
          trained adapter is chosen here), the engine (a bf16 Qwen2 that loads whatever the generator
          yields), sampling and scoring.
"""
from typing import Any, Generator, Optional
from unittest.mock import MagicMock

import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.tensor import DTensor

from _common import *

BEFORE = "30e7db21ee5e15ab43184f03231dfe475319ddf5"
AFTER = "688880b863f55bdf5aeadbd53b2ca07494294757"
PATH = "nemo_rl/models/policy/workers/automodel_policy_worker.py"


def main():
    args = arguments()
    sys.path.append(str(WORK / "extra"))
    sys.modules["nemo_automodel.components._peft.lora_kernel"] = MagicMock()  # Triton kernels, never called on CPU
    from nemo_automodel.components._peft.lora import LinearLoRA
    from nemo_automodel.shared.parameter_names import canonical_parameter_fqn

    base = tiny_lm(seed=118, eos_bias=4.0)
    policy = copy.deepcopy(base)
    torch.manual_seed(181)
    for i, layer in enumerate(policy.model.layers):
        for name in ("q_proj", "v_proj"):
            lora = LinearLoRA(getattr(layer.self_attn, name), dim=4, alpha=8)
            nn.init.normal_(lora.lora_B.weight, std=0.005)  # zero before training
            setattr(layer.self_attn, name, lora)
        policy.model.layers[i] = checkpoint_wrapper(layer)
    policy.eval()
    prompts = random_prompts(8, 256, seed=119)
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        ns = dict(torch=torch, nn=nn, DTensor=DTensor, LinearLoRA=LinearLoRA, canonical_parameter_fqn=canonical_parameter_fqn,
                  Generator=Generator, Optional=Optional, Any=Any)
        names = ["_refit_tensor_dtype", "_module_params_generator", "automodel_params_generator", "_maybe_merge_lora_weight", "_maybe_adapt_tensor_to_hf"]
        load_defs("nemorl", sha, PATH, names + (["_assert_lora_modules_reachable"] if variant == "after" else []), ns)
        engine = as_engine(base)
        with torch.no_grad():
            own = dict(engine.named_parameters())
            for name, tensor in ns["automodel_params_generator"](policy, torch.bfloat16):
                own[name].copy_(tensor)
        responses, A = generate(engine, prompts, 48, seed=18, eos=2)
        B, C = score_all(engine, prompts, responses), score_all(policy, prompts, responses)
        keys = [f"h{i}" for i in range(8)]
        bad = variant == "before"
        finish(args, "t18", "nemorl-4810", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses], rollout_log_probs=A, old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="step-17", actor_revision="step-17", source="frozen_recompute",
            temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous LoRA run. Both revisions are the trainer's step counter."),
            verdict="FAIL" if bad else "PASS", faulty_side="A" if bad else "none", true_logps=C, also_wrong=("B",) if bad else (),
            explanation=(
                "The refit looked up LoRA modules by names that contain _checkpoint_wrapped_module., found none, and streamed the bare base weights. A and B agree with each other because both come from the engine without the adapter; both differ from the trainer."
                if bad else "Names are canonicalised, so the adapters are merged before the weights are sent. A, B and C agree."))


if __name__ == "__main__":
    main()
