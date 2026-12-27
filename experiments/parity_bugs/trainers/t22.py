"""TRL #3698: left-padding tokens are decoded into the prompt text that vLLM generates from.

Upstream: the real `trl` package at 0353d676 (before) and b674989f (after): GRPOTrainer._generate_and_score_completions,
          which tokenises and pads the prompts, truncates them to max_prompt_length, decodes them back to text for
          vLLM, and scores the result with _get_per_token_logps_and_entropies.
Harness:  a byte-level tokenizer without merges (so that text -> tokens -> text is exact), the engine behind
          self.llm.generate (tiny random Qwen2 in bf16), constant rewards, and a trainer object created without
          __init__. TRL did not store engine logprobs at these commits: A is what the engine computed while sampling.
"""
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from _common import *
from _package import use_trl

BEFORE = "0353d6766144981040ce47eb16925bb7f5e6ecf7"
AFTER = "b674989f1555239368bf7456f7bb531335434d3f"
SPECIAL = ["<|pad|>", "<|bos|>", "<|end|>"]
PROMPTS = [
    "Compute 17 + 25.", "What is the capital of Peru?", "Sort: 9 4 1 7", "Name a prime number between 20 and 30.",
    "Is 91 prime?", "Translate 'water' to Spanish.", "2x = 10, x = ?", "Give a synonym for the word quick.",
]


def main():
    args = arguments()
    use_trl(BEFORE)("accelerate").PartialState(cpu=True)
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(SPECIAL + alphabet)}, merges=[]))
    raw.pre_tokenizer, raw.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token=SPECIAL[0], bos_token=SPECIAL[1], eos_token=SPECIAL[2])
    model = tiny_lm(seed=122, vocab=len(tok), eos_bias=4.0)
    with torch.no_grad():
        model.get_output_embeddings().bias[[0, 1]] = -40.0  # never sample <|pad|> or <|bos|>
    engine = as_engine(model)
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        module = use_trl(sha, more=("vllm", "vllm_ascend", "liger_kernel", "deepspeed", "diffusers", "wandb", "joblib"))("trl.trainer.grpo_trainer")
        module.SamplingParams = SimpleNamespace  # vLLM is not installed
        recorded = {}

        def llm_generate(texts, sampling_params, use_tqdm):
            ids = [tok(t)["input_ids"] for t in texts]
            responses, logps = generate(engine, ids, sampling_params.max_tokens, seed=22, eos=2)
            recorded["A"] = logps
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=r)]) for r in responses]

        trainer = module.GRPOTrainer.__new__(module.GRPOTrainer)
        trainer.__dict__.update(
            model=copy.deepcopy(model).train(), processing_class=tok, max_prompt_length=48, use_vllm=True, vllm_mode="colocate", vllm_tensor_parallel_size=1,
            llm=SimpleNamespace(generate=llm_generate), guided_decoding_regex=None, repetition_penalty=1.0, temperature=1.0, top_p=1.0, top_k=None, min_p=None,
            max_completion_length=32, mask_truncated_completions=False, num_iterations=2, beta=0.0, ref_model=None, num_generations=2, scale_rewards=False,
            _last_loaded_step=0, state=SimpleNamespace(global_step=0, num_input_tokens_seen=0), reward_func_names=["r"], reward_weights=torch.ones(1),
            _calculate_rewards=lambda *a: torch.zeros(len(PROMPTS), 1), is_deepspeed_enabled=False, accelerator=SimpleNamespace(
                device=torch.device("cpu"), process_index=0, num_processes=1, is_main_process=True, gather=lambda x: x, autocast=nullcontext),
            args=SimpleNamespace(device=torch.device("cpu"), past_index=-1, per_device_train_batch_size=4, per_device_eval_batch_size=4, steps_per_generation=1,
                                 gradient_accumulation_steps=1, generation_kwargs=None, report_to=[]),
            _metrics={"train": defaultdict(list)}, _textual_logs={"prompt": [], "completion": [], "rewards": defaultdict(list), "advantages": []})
        batch = trainer._generate_and_score_completions([{"prompt": p} for p in PROMPTS])
        prompts, responses, mask, C = [], [], [], []
        for i in range(len(PROMPTS)):
            n = int(batch["completion_mask"][i].sum())
            prompts.append(batch["prompt_ids"][i][batch["prompt_mask"][i].bool()].tolist())
            responses.append(batch["completion_ids"][i, :n].tolist())
            mask.append(batch["completion_mask"][i, :n].tolist())
            C.append(batch["old_per_token_logps"][i, :n].tolist())
        assert [len(a) for a in recorded["A"]] == [len(r) for r in responses]
        B, truth = score_all(engine, prompts, responses), score_all(model, prompts, responses)
        keys = [f"p{i}" for i in range(len(PROMPTS))]
        longest = max(map(len, prompts))
        padded = [k for k, p in zip(keys, prompts) if len(p) < longest]
        bad = variant == "before"
        record = finish(args, "t22", "trl-3698", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=mask, rollout_log_probs=recorded["A"], old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="global_step-0", actor_revision="global_step-0", source="frozen_recompute",
            temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous run. prompts holds the trainer's prompt tokens without padding."),
            verdict="FAIL" if bad else "PASS", faulty_side="A" if bad else "none", true_logps=truth,
            explanation=(
                f"The batch was left-padded before it was decoded back to text, so vLLM received '<|pad|><|pad|>...' in front of every prompt shorter than the longest one ({len(padded)} of {len(keys)}). "
                "It attended to them as real tokens. A was computed for that other prompt; B and C score the prompt that was saved, and agree."
                if bad else "Leading pad tokens are removed from the decoded text, so engine and trainer see the same prompts. A, B and C agree."))
        assert {k for k, _ in record["positions"]} <= set(padded)


if __name__ == "__main__":
    main()
