"""SGLang #35883: GLM-4 MoE keeps routing with the old gate after a weight update.

Upstream code executed (before 5ab97c4f, after 8a87079d): Glm4MoeGate from
models/glm4_moe.py and default_weight_loader from model_loader/weight_utils.py, which is
what an online weight update calls for this parameter. Harness: a tiny GLM-4 MoE from
transformers whose router logits come from the upstream gate (sigmoid, group top-k and
normalisation stay transformers' own code), and a few Adam steps on random tokens as the
"training" between the two weight versions.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copy
import types

import _lib as L

ID = "e04"
SHAS = {"before": "5ab97c4f441462f3d2adb1ffa954cc92518beece", "after": "8a87079dbbf0f5b1543ec25d914dfd988eba42de"}


class EngineGate:
    """Puts upstream's gate in front of transformers' expert selection for one MoE layer."""

    def __init__(self, up, router, config):
        import torch

        ns = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional}
        up.extract("python/sglang/srt/models/glm4_moe.py", ["Glm4MoeGate"], ns)
        up.extract("python/sglang/srt/model_loader/weight_utils.py", ["default_weight_loader"], ns)
        self.load_param = ns["default_weight_loader"]
        # SGLang builds the model with the checkpoint dtype as torch's default dtype
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            self.gate = ns["Glm4MoeGate"](config)
        finally:
            torch.set_default_dtype(previous)
        for p in self.gate.parameters():
            p.requires_grad_(False)
        # transformers' router computes linear(x, weight) and then selects; with an identity
        # weight it applies its selection code to the logits it is given
        self.router = router
        router.weight = torch.nn.Parameter(torch.eye(config.n_routed_experts), requires_grad=False)
        router.hidden_dim = config.n_routed_experts
        select = router.forward
        router.forward = lambda h: select(self.gate(h.reshape(-1, h.shape[-1])))

    def load(self, weight, bias):
        self.load_param(self.gate.weight, weight)
        self.load_param(self.gate.e_score_correction_bias, bias)
        self.router.e_score_correction_bias.copy_(bias)


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    v0 = L.tiny_model("glm4_moe", seed=4, dtype=torch.bfloat16)
    v1 = L.train(v0, steps=30, lr=2e-3, seed=4)
    trainer = copy.deepcopy(v1).float()
    keys = [f"s{i}" for i in range(4)]
    prompts, lengths = L.random_prompts(np.random.default_rng(4), 4, 512), (20, 16, 24, 18)
    gates = {n: (m.weight.clone(), m.e_score_correction_bias.clone()) for n, m in v0.named_modules() if n.endswith("mlp.gate")}
    new_gates = {n: (m.weight.clone(), m.e_score_correction_bias.clone()) for n, m in v1.named_modules() if n.endswith("mlp.gate")}

    for variant, sha in SHAS.items():
        with torch.no_grad(), L.Upstream("sglang", sha) as up:
            engine = copy.deepcopy(v0)
            engine.set_attn_implementation("eager")
            hooked = {n: EngineGate(up, m, engine.config) for n, m in engine.named_modules() if n.endswith("mlp.gate")}
            for n, g in hooked.items():
                g.load(*gates[n])
            L.full_logits(engine, prompts[0])  # the engine serves version 0 first
            # online update to version 1: every parameter is copied in place
            fresh = dict(v1.named_parameters())
            for n, p in engine.named_parameters():
                if not n.endswith("mlp.gate.weight"):
                    p.copy_(fresh[n])
            for n, g in hooked.items():
                g.load(*new_gates[n])
            responses, A, _ = L.rollout(engine, prompts, lengths, L.generator(40))
            B = {k: L.prefill_scores(engine, p, r) for k, p, r in zip(keys, prompts, responses)}
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
        wrong = [] if variant == "after" else [[k, t] for k, r in zip(keys, responses) for t in range(len(r))]
        big = sum(abs(a - c) > 0.1 for x, y in zip(A, C) for a, c in zip(x, y))
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            rollout_revision="1", actor_revision="1",
            notes="Engine: SGLang, return_logprob=true, MoE model. The engine reports weight_version 1 for every sample.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "over_0.1": big, "tokens": sum(lengths),
                   "ab": L.max_gap(A, [[lp for lp, _ in B[k]] for k in keys])},
        )
        print(variant, "upstream files: python/sglang/srt/models/glm4_moe.py, python/sglang/srt/model_loader/weight_utils.py")


if __name__ == "__main__":
    main(L.outdir_from_argv())
