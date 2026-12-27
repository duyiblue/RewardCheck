"""NeMo RL #2176: assistant turns from the prompt history are trained on, with logprob 0.0.

Upstream: the inline mask block of grpo_train at f46ecf7f3 (before) and
          add_grpo_token_loss_masks_and_generation_logprobs at c3bb1d787 (after), then
          message_log_to_flat_messages / batched_message_log_to_flat_message at the same commit.
Harness:  the message logs (random token ids; the last assistant turn is sampled from a tiny
          random Qwen2 in bf16), a dict in place of BatchedDataDict, and C as a float32 forward.
          `prompts` is everything up to the first assistant turn; `responses` is the rest.
"""
from typing import Any, Optional, Union, cast

from _common import *

BEFORE = "f46ecf7f3e5c5e5f85329e765793e0124f2b9cd0"
AFTER = "c3bb1d787365ecf4f0af48a6463b34bf9eff59af"
GRPO = "nemo_rl/algorithms/grpo.py"
UTILS = "nemo_rl/data/llm_message_utils.py"


class Dict(dict):
    def __class_getitem__(cls, item):
        return cls


def main():
    args = arguments()
    model = tiny_lm(seed=105)
    engine = as_engine(model)
    turns = [random_prompts(6, 256, seed=50 + k, lo=6, hi=12) for k in range(3)]  # user, assistant, user
    history = [u + a + v for u, a, v in zip(*turns)]
    # Samples 1 and 4 are plain single-turn prompts.
    single = (1, 4)
    for i in single:
        history[i] = turns[0][i]
    generated, lps = generate(engine, history, 0, seed=3, stops=[24, 30, 20, 28, 33, 26])
    B_full = [score(engine, h[: len(turns[0][i])], h[len(turns[0][i]) :] + g) for i, (h, g) in enumerate(zip(history, generated))]
    C_full = [score(model, h[: len(turns[0][i])], h[len(turns[0][i]) :] + g) for i, (h, g) in enumerate(zip(history, generated))]
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        logs = []
        for i in range(6):
            t = lambda ids: torch.tensor(ids)
            log = [{"role": "user", "token_ids": t(turns[0][i])}]
            if i not in single:
                log += [{"role": "assistant", "token_ids": t(turns[1][i])}, {"role": "user", "token_ids": t(turns[2][i])}]
            log += [{"role": "assistant", "token_ids": t(generated[i]), "generation_logprobs": torch.tensor(lps[i])}]
            logs.append(log)
        ns = dict(torch=torch, cast=cast, Any=Any, Optional=Optional, Union=Union, Tensor=torch.Tensor,
                  PackedTensor=type("PackedTensor", (), {}), BatchedDataDict=Dict)
        flat, = load_defs("nemorl", sha, UTILS, ["message_log_to_flat_messages"], ns)
        load_defs("nemorl", sha, UTILS, ["_pad_tensor", "_validate_tensor_consistency"], ns)
        batched, = load_defs("nemorl", sha, UTILS, ["batched_message_log_to_flat_message"], ns)
        if variant == "before":
            start = line_of("nemorl", sha, GRPO, "# Add loss mask to each message in LLMMessageLogType")
            end = line_of("nemorl", sha, GRPO, "# Convert updated LLMMessageLogType to FlatMessagesType for training")
            add_masks = load_block("nemorl", sha, GRPO, start, end - 1, ["repeated_batch"], ns)
            add_masks({"message_log": logs})
        else:
            add_masks, = load_defs("nemorl", sha, GRPO, ["add_grpo_token_loss_masks_and_generation_logprobs"], ns)
            add_masks(logs)
        out, lengths = batched(logs, pad_value_dict={"token_ids": 0})
        prompts, responses, mask, A = [], [], [], []
        for i in range(6):
            p, n = len(turns[0][i]), int(lengths[i])
            prompts.append(out["token_ids"][i, :p].tolist())
            responses.append(out["token_ids"][i, p:n].tolist())
            mask.append(out["token_loss_mask"][i, p:n].tolist())
            A.append(out["generation_logprobs"][i, p:n].tolist())
        keys = [f"sample_{i}" for i in range(6)]
        bad = variant == "before"
        wrong = [[keys[i], t] for i in range(6) if i not in single for t in range(len(turns[1][i]))] if bad else []
        finish(args, "t05", "nemorl-2176", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=mask,
            rollout_log_probs=A, old_log_probs=C_full, prefill=prefill_field(keys, responses, B_full),
            rollout_revision="step-20", actor_revision="step-20", source="frozen_recompute",
            temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous multi-turn run. The prompt ends before the first assistant turn. Tokens the engine did not generate have rollout logprob 0.0."),
            verdict="FAIL" if bad else "PASS", faulty_side="mask" if bad else "none", true_logps=C_full, wrong=wrong,
            explanation=(
                "Assistant turns that came with the dataset prompt got mask 1 although the engine never sampled them. Their rollout logprob is a 0.0 filler, "
                "so A and C disagree on every such token. The generated turn is correct."
                if bad else "Only messages that carry engine logprobs are unmasked. A and C agree on every unmasked token."))


if __name__ == "__main__":
    main()
