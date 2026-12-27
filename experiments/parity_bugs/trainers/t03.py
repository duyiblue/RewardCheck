"""Megatron-LM !2430: the static engine slices generated logprobs one position too late.

Upstream: the whole TextGenerationController class at 24e012651 (before) and 5ff34d044 (after);
          generate_all_output_tokens_static_batch runs unmodified, including sampling.
Harness:  the wrapped model (tiny random Qwen2 in bf16 with a KV cache), a tokenizer stub, and
          Tensor.cuda() mapped to a no-op. C is a separate float32 forward. This commit's engine does
          not return prompt logprobs, so B is absent.
          The old slice also returns fewer logprobs than tokens. Each response is cut to the
          tokens that have one, because no value was recorded for the rest.
"""
import collections
from types import SimpleNamespace

import torch.nn.functional as F

from _common import *

BEFORE = "24e0126516f875048fa1630dcc5d5154e93f7670"
AFTER = "5ff34d0440869ee5faf4fed13bb2728c6ce4dc20"
PATH = "megatron/core/inference/text_generation_controllers/text_generation_controller.py"


class Wrapped:
    """What the controller expects from its inference wrapper."""

    def __init__(self, model):
        self.model = model

    def prep_model_for_inference(self, prompts_tokens):
        from transformers import DynamicCache

        self.tokens, self.cache = prompts_tokens, DynamicCache()

    def get_batch_for_context_window(self, start, end):
        return self.tokens[:, start:end]

    def run_one_forward_step(self, window):
        return self.model(input_ids=window, past_key_values=self.cache, use_cache=True).logits.float()


def main():
    args = arguments()
    torch.Tensor.cuda = lambda self, *a, **k: self
    model = tiny_lm(seed=103)
    engine = as_engine(model)
    prompts = random_prompts(8, 256, seed=31, lo=4, hi=12)
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        ns = dict(torch=torch, F=F, Status=SimpleNamespace(COMPLETED="completed"))
        Controller, = load_defs("megatron", sha, PATH, ["TextGenerationController"], ns)
        ctl = Controller.__new__(Controller)
        ctl.inference_wrapped_model = Wrapped(engine)
        ctl.model_is_pipeline_parallel = False
        ctl.tokenizer = SimpleNamespace(eod=2, vocab_size=256, detokenize=lambda toks: "")
        params = SimpleNamespace(top_p=0.0, top_k=0, temperature=1.0, num_tokens_to_generate=44, return_log_probs=True)
        requests = collections.OrderedDict(
            (i, SimpleNamespace(prompt_tokens=list(p), inference_parameters=params)) for i, p in enumerate(prompts))
        torch.manual_seed(5)
        out = ctl.generate_all_output_tokens_static_batch(requests)
        A = [out[i].generated_log_probs.tolist() for i in range(8)]
        responses = [out[i].generated_tokens.tolist()[: len(A[i])] for i in range(8)]
        A = [a[: len(r)] for a, r in zip(A, responses)]
        C = score_all(model, prompts, responses)
        keys = [f"request-{i}" for i in range(8)]
        bad = variant == "before"
        finish(args, "t03", "megatron-2430", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
            rollout_log_probs=A, old_log_probs=C, prefill=None,
            rollout_revision="checkpoint-0", actor_revision="checkpoint-0", source="frozen_recompute",
            temperature=1.0, top_p=None, top_k=None,
            notes="Offline scoring of engine output with the same checkpoint. The engine cannot return prompt logprobs, so there is no prefill score."),
            verdict="FAIL" if bad else "PASS", faulty_side="A" if bad else "none", true_logps=C, tol=0.25,
            explanation=(
                "output_log_probs[i] scores token i+1, but the slice started at prompt_length instead of prompt_length-1, so every engine logprob "
                "belongs to the next token (shift by one)."
                if bad else "The slice starts at prompt_length-1. A and C agree up to bf16 noise."))


if __name__ == "__main__":
    main()
