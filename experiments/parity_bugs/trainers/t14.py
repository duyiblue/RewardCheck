"""TRL #5313: with sleep mode, generate() reloads the initial checkpoint over the weights just synced.

Upstream: the real VLLMGeneration class (trl/generation/vllm_generation.py) at ba44e049 (before) and c285dc17
          (after). sync_weights() and generate() run unchanged, called in the order GRPOTrainer uses.
Harness:  the object behind `self.llm`, which follows vLLM's documented behaviour: sleep(level=2) discards the
          weights, wake_up maps memory without content, load_weights overwrites a parameter, and
          reload_weights reads the checkpoint the engine was started from. It holds a tiny random Qwen2 in
          bf16. The trained policy is that model plus a random update whose size the harness chose.
          VLLMGeneration is created without __init__, which would start vLLM.
"""
from contextlib import nullcontext
from types import SimpleNamespace

from _common import *
from _package import use_trl

BEFORE = "ba44e0499a2e348fc0b0d4d38e664556610bd942"
AFTER = "c285dc17b17cc0847306a31ce5731373ef62d9b4"


class LLM:
    def __init__(self, checkpoint):
        self.checkpoint, self.weights = as_engine(checkpoint), as_engine(checkpoint)
        self.calls, self.last = 0, None
        runner = SimpleNamespace(model=SimpleNamespace(load_weights=self.load_weights))
        self.llm_engine = SimpleNamespace(model_executor=SimpleNamespace(driver_worker=SimpleNamespace(model_runner=runner)))

    @torch.no_grad()
    def load_weights(self, items):
        own = dict(self.weights.named_parameters())
        for name, value in items:
            own[name].copy_(value)

    @torch.no_grad()
    def sleep(self, level):
        assert level == 2
        for p in self.weights.parameters():
            p.zero_()

    def wake_up(self, tags):
        pass

    def reset_prefix_cache(self):
        pass

    def collective_rpc(self, method):
        assert method == "reload_weights"
        self.load_weights(list(self.checkpoint.named_parameters()))

    def generate(self, prompts, sampling_params, use_tqdm):
        ids = [p["prompt_token_ids"] for p in prompts]
        self.calls += 1
        if sampling_params.max_tokens == 1:  # a prefill request: score the prompt itself
            self.last = lambda cut: [score(self.weights_at_call, p[:n], p[n:]) for p, n in zip(ids, cut)]
            self.weights_at_call = copy.deepcopy(self.weights)
        toks, lps = generate(self.weights, ids, sampling_params.max_tokens, seed=1400 + self.calls, eos=2)
        return [SimpleNamespace(prompt_token_ids=p, outputs=[SimpleNamespace(
            token_ids=t, logprobs=[{k: SimpleNamespace(logprob=v, rank=1)} for k, v in zip(t, lp)])]) for p, t, lp in zip(ids, toks, lps)]


def main():
    args = arguments()
    initial = tiny_lm(seed=114, eos_bias=4.0)
    policy = perturb(initial, 0.12, seed=14)
    prompts = random_prompts(8, 256, seed=115)
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        module = use_trl(sha)("trl.generation.vllm_generation")
        module.SamplingParams = SimpleNamespace
        module.empty_cache = lambda: None
        gen = module.VLLMGeneration.__new__(module.VLLMGeneration)
        gen.__dict__.update(
            model=copy.deepcopy(policy), mode="colocate", enable_sleep_mode=True, tensor_parallel_size=1, llm=LLM(initial), temperature=1.0, top_p=1.0,
            top_k=0, min_p=None, repetition_penalty=1.0, max_completion_length=40, logprobs=0, structured_outputs_regex=None, generation_kwargs={},
            accelerator=SimpleNamespace(is_main_process=True, process_index=0), _dist=SimpleNamespace(is_fsdp=False, gather_params=lambda p: nullcontext()))
        gen.llm.sleep(level=2)  # what _init_vllm does last
        gen._llm_weights_sleeping = True
        gen.sync_weights()  # GRPOTrainer: "if self.state.global_step != self._last_loaded_step"
        out = gen.generate(prompts=prompts, images=None, num_generations=1)
        responses, A = out[1], [[lp[0] for lp in row] for row in out[2]]
        gen.max_completion_length = 1  # B: a second request through the same upstream path
        gen.generate(prompts=[p + r for p, r in zip(prompts, responses)], images=None, num_generations=1)
        B = gen.llm.last([len(p) for p in prompts])
        C = score_all(policy, prompts, responses)
        keys = [f"n{i}" for i in range(8)]
        bad = variant == "before"
        finish(args, "t14", "trl-5313", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses], rollout_log_probs=A, old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="global_step-120", actor_revision="global_step-120",
            source="frozen_recompute", temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous run. Both revisions are the trainer's step counter."),
            verdict="FAIL" if bad else "PASS", faulty_side="A" if bad else "none", true_logps=C, also_wrong=("B",) if bad else (),
            explanation=(
                "generate() called reload_weights after the sync, which restored the initial checkpoint. A and B agree with each other because both come from the initial weights; both differ from the trainer's current policy, although the revisions match."
                if bad else "generate() re-pushes the current weights instead of reloading the checkpoint. A, B and C agree."))


if __name__ == "__main__":
    main()
