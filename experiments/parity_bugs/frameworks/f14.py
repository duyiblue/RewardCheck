"""slime #1130, https://github.com/THUDM/slime/pull/1130 (fix ef9a2ec, before cecba06).

Upstream, run as is: generate() of examples/retool/generate_with_retool.py and Sample. Before the fix every turn after
the first sent the server `prompt + response` as text. The server tokenizes that text again, and where the ids differ
from the sampled ones the logprobs belong to a context that is not the one saved for training.
Harness: a tiny Qwen2 and tokenizer trained on the example's text; an SGLang-like endpoint that tokenizes `text`.
"""
import asyncio

from _common import *
from _retool import ARGS, WORDS, example, policy

FIX, BEFORE = "ef9a2ec56bb248df3d1ad4a891699f0198dc4c00", "cecba064b275fa84a3b5dfca57f4bc81e1e8e05a"
PLAN = [[(22, "stop"), (27, "length")],
        [(34, "length")],
        [(18, "stop"), (16, "stop"), (24, "length")],
        [(25, "stop"), (20, "length")],
        [(29, "length")]]


def rollout(sha, tok, engine):
    ex = example(sha, tok)
    samples = []
    for i, calls in enumerate(PLAN):
        ex.post = sglang_post(engine, tok, calls, seed=1400 + 100 * i)
        s = ex.Sample(index=i, prompt=WORDS[i])
        samples.append(asyncio.run(ex.generate(ARGS, s, {"temperature": 1.0, "max_new_tokens": 64})))
    return samples


def main():
    tok, model = policy(BEFORE, 141)
    engine = as_engine(model)
    keys = [f"{i}" for i in range(len(PLAN))]
    recs, info = {}, {}
    for tag, sha in (("before", BEFORE), ("after", FIX)):
        ss = rollout(sha, tok, engine)
        prompts, responses = [s.tokens[:-s.response_length] for s in ss], [s.tokens[-s.response_length:] for s in ss]
        a, m = [s.rollout_log_probs for s in ss], [s.loss_mask for s in ss]
        c = [score(model, p, r) for p, r in zip(prompts, responses)]
        recs[tag] = record(
            keys=keys, prompts=prompts, responses=responses, response_mask=m, rollout_log_probs=a, old_log_probs=c,
            prefill=prefill(engine, prompts, responses, keys),
            notes="slime, retool example. Tokens with mask 0 are text returned to the model between turns; their "
                  "rollout_log_probs are filled with 0.0. log_probs were computed by the actor before the first "
                  "optimizer step of this rollout. The server re-scored the saved token ids afterwards.")
        same = sum(tok(tok.decode(s.tokens), add_special_tokens=False)["input_ids"] == s.tokens for s in ss)
        info[tag] = (a, c, m, same)
    noise = gap(*info["after"][:3])
    a, c, m, same = info["before"]
    right = [[lp for lp, _ in recs["before"]["prefill"][k]] for k in keys]  # the engine scoring the saved ids
    finish("f14", recs["before"], recs["after"],
           dict(catalogue_id="slime-1130", side="A", noise=noise, diff_before=gap(a, c, m), diff_after=noise,
                samples_that_retokenize_identically=same, positions=wrong(keys, a, right, noise, m)))


if __name__ == "__main__":
    main()
