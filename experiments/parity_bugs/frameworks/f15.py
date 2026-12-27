"""slime #1995, https://github.com/THUDM/slime/pull/1995 (fix d719f03, before d3912f4).

Upstream, run as is: generate_response() of examples/multi_agent/agent_system.py and Sample. Before the fix the function
asked the server for logprobs, kept the token ids and dropped the logprobs, so a sample has no rollout_log_probs.
Harness: a tiny Qwen2 and tokenizer trained on the example's text; an SGLang-like endpoint.
"""
import asyncio
from argparse import Namespace

from _common import *

FIX, BEFORE = "d719f0361aab548743f0a3c7a8abe0ee26b00bb1", "d3912f4ea52f3048f350f2c6f15790204a930592"
DIR = "examples/multi_agent/"
SIZES = [31, 24, 37, 28]


def rollout(sha, tok, engine, prompts):
    drop_modules("slime")
    drop_modules("multi_agent")
    stub("slime.rollout.rm_hub", batched_async_rm=None)
    stub("slime.utils.http_utils", post=None)
    stub("multi_agent")
    types_ = module_from("slime", sha, "slime/utils/types.py", "slime.utils.types")
    module_from("slime", sha, DIR + "prompts.py", "multi_agent.prompts")
    ex = module_from("slime", sha, DIR + "agent_system.py", "multi_agent.agent_system", {"__package__": "multi_agent"})
    samples = []
    for i, (p, n) in enumerate(zip(prompts, SIZES)):
        ex.post = sglang_post(engine, tok, [(n, "stop" if i % 2 else "length")], seed=1500 + i)
        args = Namespace(sampling_params={"temperature": 1.0, "max_new_tokens": 64}, tokenizer=tok,
                         rollout_max_context_len=1000, sample=types_.Sample(index=i), results_dict={"solver": []},
                         sglang_router_ip="127.0.0.1", sglang_router_port=0)
        asyncio.run(ex.generate_response(args, p, "solver"))
        samples += args.results_dict["solver"]
    assert len(samples) == len(prompts)
    return samples


def main():
    text = read("slime", BEFORE, DIR + "agent_system.py") + read("slime", BEFORE, DIR + "prompts.py")
    tok = tiny_bpe(text, 420)
    model = fit(tiny_hf(seed=151, vocab=len(tok)), tok(text)["input_ids"], 100, 151)
    engine = as_engine(model)
    ask = ["Solve: x + 3 = 10.", "Which solution is correct?", "Rewrite the answer clearly.", "Count the primes below 30."]
    keys, recs, got = [f"{i}" for i in range(4)], {}, {}
    for tag, sha in (("before", BEFORE), ("after", FIX)):
        ss = rollout(sha, tok, engine, ask)
        prompts, responses = [s.tokens[:-s.response_length] for s in ss], [s.tokens[-s.response_length:] for s in ss]
        a = [s.rollout_log_probs for s in ss]
        a = None if a == [None] * len(ss) else a
        got[tag] = (a, [score(model, p, r) for p, r in zip(prompts, responses)])
        recs[tag] = record(keys=keys, prompts=prompts, responses=responses,
                           response_mask=[[1] * len(r) for r in responses], rollout_log_probs=a,
                           old_log_probs=got[tag][1],
                           notes="slime, multi-agent example, one solver call per sample. log_probs were computed by "
                                 "the actor before the first optimizer step of this rollout. The server was not asked "
                                 "to re-score the saved tokens.")
    assert got["before"][0] is None
    noise = gap(*got["after"])
    finish("f15", recs["before"], recs["after"],
           dict(catalogue_id="slime-1995", side="none", noise=noise, diff_before=None, diff_after=noise, positions=[]))


if __name__ == "__main__":
    main()
