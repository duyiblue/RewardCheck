"""TRL #4454 (GFPO): old_per_token_logps are not filtered with the samples they belong to.

Upstream: the real `trl` package at e9ddb560 (before) and 941fb332 (after). GFPOTrainer._generate_and_score_completions
          computes old_per_token_logps, filters each group and builds the batch; split_tensor_dict cuts it into
          mini-batches, as GRPOTrainer._prepare_inputs does.
Harness:  _generate (tiny random Qwen2 in bf16 instead of vLLM; the old caller expects 4 results, the new one 5),
          random rewards, the filter (keep the 2 highest rewards of 4, a choice GFPO leaves to its user), and a
          trainer object created without __init__. The batch does not carry the engine's logprobs at these
          commits, so A is the engine's own list for each kept sample.
"""
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace

from _common import *
from _package import use_trl

BEFORE = "e9ddb56001e914317ac5c6fda4f2671bc29db828"
AFTER = "941fb332ca8928967497276033f6c001d0f0ced6"
GROUPS, PER_GROUP, KEEP = 4, 4, 2


def main():
    args = arguments()
    use_trl(BEFORE)("accelerate").PartialState(cpu=True)
    model = tiny_lm(seed=116, eos_bias=4.0)
    engine = as_engine(model)
    questions = random_prompts(GROUPS, 256, seed=118)
    prompts = [q for q in questions for _ in range(PER_GROUP)]
    responses, lps = generate(engine, prompts, 32, seed=16, eos=2)
    rewards = torch.rand(len(prompts), 1, generator=torch.Generator().manual_seed(161))
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        load = use_trl(sha)
        module = load("trl.experimental.gfpo.gfpo_trainer")
        trainer = module.GFPOTrainer.__new__(module.GFPOTrainer)
        result = [list(map(list, prompts)), list(map(list, responses)), torch.tensor(sum(map(len, responses))), [list(l) for l in lps]]
        trainer.__dict__.update(
            _generate=lambda *a, result=result: tuple(result) if variant == "before" else (*result, {}),
            _calculate_rewards=lambda *a: rewards.clone(), group_filter_func=lambda group_completions, group_rewards: group_rewards,
            accelerator=SimpleNamespace(device=torch.device("cpu"), process_index=0, is_main_process=True, gather=lambda x: x, autocast=nullcontext),
            model=copy.deepcopy(model).train(), processing_class=SimpleNamespace(batch_decode=lambda ids, **k: ["text"] * len(ids)),
            args=SimpleNamespace(per_device_train_batch_size=4, per_device_eval_batch_size=4, steps_per_generation=2, gradient_accumulation_steps=2, report_to=[]),
            state=SimpleNamespace(global_step=0), pad_token_id=0, eos_token_id=2, mask_truncated_completions=False, temperature=1.0, beta=0.0,
            use_vllm=True, vllm_importance_sampling_correction=True, vllm_importance_sampling_cap=2.0, num_iterations=1, ref_model=None,
            num_generations=PER_GROUP, num_remains_in_group=KEEP, scale_rewards="group", reward_weights=torch.ones(1), reward_func_names=["r"],
            model_kwarg_keys=("input_ids", "attention_mask", "logits_to_keep"), _metrics={"train": defaultdict(list)},
            _logs={"prompt": [], "completion": [], "rewards": defaultdict(list), "advantages": []})
        batch = trainer._generate_and_score_completions([{"prompt": f"q{i // PER_GROUP}"} for i in range(len(prompts))])
        P, R, M, C, A = [], [], [], [], []
        for chunk in load("trl.trainer.utils").split_tensor_dict(batch, 2):
            for row in range(len(chunk["prompt_ids"])):
                n = int(chunk["completion_mask"][row].sum())
                P.append(chunk["prompt_ids"][row][chunk["prompt_mask"][row].bool()].tolist())
                R.append(chunk["completion_ids"][row, :n].tolist())
                M.append(chunk["completion_mask"][row, :n].tolist())
                C.append(chunk["old_per_token_logps"][row, :n].tolist())
                source, = [i for i in range(len(prompts)) if prompts[i] == P[-1] and responses[i] == R[-1]]
                A.append(lps[source])
        assert len(P) == GROUPS * KEEP
        B, truth = score_all(engine, P, R), score_all(model, P, R)
        keys = [f"b{i}" for i in range(len(P))]
        bad = variant == "before"
        finish(args, "t16", "trl-4454", variant, dict(
            keys=keys, prompts=P, responses=R, response_mask=M, rollout_log_probs=A, old_log_probs=C, prefill=prefill_field(keys, R, B),
            rollout_revision="global_step-0", actor_revision="global_step-0", source="frozen_recompute", temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous run. Engine logprobs were matched to the rows of the training batch by token ids."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=truth,
            explanation=(
                f"Only {KEEP} of {PER_GROUP} samples per group are kept. Tokens and masks were filtered, old_per_token_logps was not, so row i of C belongs to the i-th generated sample instead of the i-th kept one. "
                "Rows that happen to keep their place are correct, and values past the end of a shorter source row are scores of padding."
                if bad else "old_per_token_logps is filtered with the same indices as the tokens. A, B and C agree."))


if __name__ == "__main__":
    main()
