"""Miles #2476, https://github.com/radixark/miles/pull/2476 (fix 79eeaec, before 8a8b86d).

Upstream, run as is: update_sample_with_tool_responses (stores 0.0 as the rollout logprob of tool tokens), Miles' whole
dump pipeline (save_debug_rollout_data, convert_samples_to_train_data, split_train_data_by_dp_raw,
process_rollout_data_shard, save_debug_train_data_for_rank), get_log_probs_and_entropy for the trainer's logprobs, and
DumpReader.tokens, the view that showed a disagreement of many nats on tokens that never train.
Harness: a tiny Qwen2, its bfloat16 copy as the engine, tool replies made of random token ids, a chat template that
wraps a message in two marker tokens.
"""
import tempfile
from pathlib import Path

from _miles_loss import *

FIX, BEFORE = "79eeaec6de1328547b4f60125e3f2fbdae1759a7", "8a8b86de49e201d8e9bc68085a8ac739caa72be8"
PLAN = [((14, 9), 11), ((20,), 0), ((8, 12), 17), ((10, 6), 7)]  # tokens per assistant turn, tokens in the tool reply


class ChatTokenizer:
    """Token ids written as decimal text; every message is wrapped in the ids 3 and 4."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, return_dict):
        ids = []
        for m in messages:
            ids += [3, *(int(x) for x in m["content"].split() if x.isdigit()), 4]
        return ids + [3] * add_generation_prompt

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def episodes(sha, engine, prompts):
    """Multi-turn samples the way Miles' tool-call rollout builds them."""
    from miles.utils.types import Sample

    ns = cut("miles", sha, "miles/rollout/generate_utils/tool_call_utils.py",
             ["update_sample_with_tool_responses", "tokenize_tool_responses", "_tokenize_postfix_messages",
              "_build_dummy_assistant", "_DUMMY_USER"], {})
    samples = []
    for i, (p, (turns, reply)) in enumerate(zip(prompts, PLAN)):
        s = Sample(group_index=i, index=i, prompt="", tokens=list(p), response="", response_length=0, reward=float(i % 2),
                   loss_mask=[], rollout_log_probs=[], weight_versions=["1"] * len(turns), status=Sample.Status.COMPLETED)
        for t, n in enumerate(turns):
            if t:
                text = " ".join(map(str, make_prompts(2100 + i, [reply], 320, low=5)[0]))
                ns["update_sample_with_tool_responses"](s, [{"role": "tool", "name": "python", "content": text}],
                                                        ChatTokenizer())
            ids, lps, _ = generate(engine, s.tokens, n, seed=2100 + 10 * i + t, banned=(0, 1, 2, 3, 4))
            s.tokens, s.response_length = s.tokens + ids, s.response_length + n
            s.loss_mask, s.rollout_log_probs = s.loss_mask + [1] * n, s.rollout_log_probs + lps
        samples.append(s)
    return samples


def viewed(sha, model, engine, prompts):
    allow_missing("sglang", "sglang_router", "httpx", "wandb")
    import_miles(sha)
    from miles.dashboard.dump_reader import DumpReader
    from miles.ray.rollout.debug_data import save_debug_rollout_data
    from miles.ray.rollout.train_data_conversion import (convert_samples_to_train_data, process_rollout_data_shard,
                                                         split_train_data_by_dp_raw)
    from miles.utils.train_dump_utils import save_debug_train_data_for_rank

    samples = episodes(sha, engine, prompts)
    with tempfile.TemporaryDirectory() as d:
        args = Namespace(save_debug_rollout_data=f"{d}/rollout_data/{{rollout_id}}.pt",
                         save_debug_trajectory_data=None, save_debug_train_data=f"{d}/train_data/{{rollout_id}}_{{rank}}.pt",
                         balance_data=True, use_dynamic_global_batch_size=False, advantage_estimator="grpo",
                         rewards_normalization=False, grpo_std_normalization=False, rollout_batch_size=4,
                         n_samples_per_prompt=1, reward_key=None)
        save_debug_rollout_data(args, samples, rollout_id=0, evaluation=False)
        data = convert_samples_to_train_data(args, samples, metadata={}, custom_convert_samples_to_train_data_func=None,
                                             custom_reward_post_process_func=None)
        for rank, shard in enumerate(split_train_data_by_dp_raw(args, data, dp_size=2)):
            shard = process_rollout_data_shard(args, shard)
            cut_at = [len(t) - r for t, r in zip(shard["tokens"], shard["response_lengths"])]
            shard["log_probs"] = policy_rows(Namespace(**ARGS), model, [t[:c] for t, c in zip(shard["tokens"], cut_at)],
                                             [t[c:] for t, c in zip(shard["tokens"], cut_at)])
            for k, kind in (("tokens", torch.long), ("loss_masks", torch.int), ("rollout_log_probs", torch.float)):
                shard[k] = [torch.tensor(x, dtype=kind) for x in shard[k]]
            save_debug_train_data_for_rank(args, rollout_id=0, rollout_data=shard, rank=rank)
        reader = DumpReader(d)
        views = [reader.tokens(0, s.index) for s in samples]
    return [(v["token_ids"][:v["prompt_len"]], v["token_ids"][v["prompt_len"]:], v["loss_mask"], v["rollout_log_probs"],
             v["train_log_probs"], v["lp_diff"]) for v in views]


def main():
    model = tiny_hf(seed=211)
    engine = as_engine(model)
    prompts, keys = make_prompts(211, [9, 7, 12, 8], 320, low=5), [str(i) for i in range(4)]
    recs, views = [], []
    for sha in (BEFORE, FIX):
        p, r, mask, a, c, shown = zip(*viewed(sha, model, engine, prompts))
        recs.append(record(keys=keys, prompts=p, responses=r, response_mask=mask, rollout_log_probs=a, old_log_probs=c,
                           notes="Miles tool-call rollout, read back from the --dump-details directory through the "
                                 "dashboard's token view. Tool replies are part of the response with loss_mask 0; the "
                                 "engine did not generate them. log_probs were computed by the actor before the first "
                                 "optimizer step of this rollout. The server was not asked to re-score the tokens."))
        views.append((r, mask, a, c, max(abs(x) for row_ in shown for x in row_)))
    (r, m, ab, cb, shown_b), (_, _, aa, ca, shown_a) = views
    finish("f21", recs[0], recs[1],
           dict(catalogue_id="miles-2476", side="none", noise=gap(aa, ca, m), diff_before=gap(ab, cb, m),
                diff_after=gap(aa, ca, m), masked_diff_before=gap(ab, cb), masked_diff_after=gap(aa, ca),
                dashboard_max_lp_diff=[shown_b, shown_a], positions=[]))


if __name__ == "__main__":
    main()
