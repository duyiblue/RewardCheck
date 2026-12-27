"""slime #1861, https://github.com/THUDM/slime/pull/1861 (fix 41dc3b6, before 5b326e6).

Upstream, run as is: generate() of examples/retool/generate_with_retool.py, Sample, and slice_log_prob_with_cp, through
which the trainer takes in the logprobs. A sample whose first attempt was aborted goes back to the buffer and is
generated again. Before the fix the logprobs of the first attempt stayed in it and the new ones were appended.
Harness: a tiny Qwen2 and tokenizer trained on the example's text; an SGLang-like endpoint that aborts the second turn
of two samples once; both samples are then passed to generate() again, as the fully async buffer does.
"""
import asyncio

from _common import *
from _retool import ARGS, WORDS, example, policy

FIX, BEFORE = "41dc3b6d21d3c75b212965077a1cc4117932f06d", "5b326e6587044c886b592183b4173903e47542af"
# per sample: one list of (tokens, finish reason) per attempt
PLAN = [[[(26, "length")]],
        [[(17, "stop"), (0, "abort")], [(31, "length")]],
        [[(15, "stop"), (22, "length")]],
        [[(28, "length")]],
        [[(21, "stop"), (0, "abort")], [(24, "length")]]]


def rollout(sha, tok, engine):
    ex = example(sha, tok)
    samples = []
    for i, attempts in enumerate(PLAN):
        s = ex.Sample(index=i, prompt=WORDS[i])
        for j, calls in enumerate(attempts):
            ex.post = sglang_post(engine, tok, calls, seed=1300 + 100 * i + 10 * j)
            s = asyncio.run(ex.generate(ARGS, s, {"temperature": 1.0, "max_new_tokens": 64}))
        assert s.status in (ex.Sample.Status.TRUNCATED, ex.Sample.Status.COMPLETED)
        samples.append(s)
    return samples


def trainer_accepts(sha, samples):
    """Whether slime's trainer takes these rows in at all."""
    from types import SimpleNamespace

    ns = {"torch": torch, "mpu": SimpleNamespace(get_context_parallel_world_size=lambda: 1)}
    cut("slime", sha, "slime/backends/megatron_utils/cp_utils.py", ["slice_log_prob_with_cp"], ns)
    try:
        for s in samples:
            ns["slice_log_prob_with_cp"](s.rollout_log_probs, len(s.tokens), s.response_length)
        return True
    except AssertionError:
        return False


def main():
    tok, model = policy(BEFORE, 131)
    engine = as_engine(model)
    keys = [f"{i}" for i in range(len(PLAN))]
    recs, info = {}, {}
    for tag, sha in (("before", BEFORE), ("after", FIX)):
        ss = rollout(sha, tok, engine)
        prompts, responses = [s.tokens[:-s.response_length] for s in ss], [s.tokens[-s.response_length:] for s in ss]
        ok, c = trainer_accepts(sha, ss), [score(model, p, r) for p, r in zip(prompts, responses)]
        recs[tag] = record(
            keys=keys, prompts=prompts, responses=responses, response_mask=[s.loss_mask for s in ss],
            rollout_log_probs=[s.rollout_log_probs for s in ss], old_log_probs=c if ok else None,
            source="frozen_recompute" if ok else "unknown", prefill=prefill(engine, prompts, responses, keys),
            notes="slime, retool example with the fully async rollout. Tokens with mask 0 are text returned to the "
                  "model between turns. " + (
                      "log_probs were computed by the actor before the first optimizer step of this rollout."
                      if ok else "The run ended before the actor computed log_probs; these rows come from the saved "
                                 "rollout data.")
                  + " The server re-scored the saved token ids afterwards.")
        info[tag] = ([s.rollout_log_probs for s in ss], c, [s.loss_mask for s in ss], ok)
    (ab, cb, mb, okb), (aa, ca, ma, oka) = info["before"], info["after"]
    assert not okb and oka
    noise = gap(aa, ca, ma)
    assert [len(x) for x in aa] == [len(x) for x in ca]
    cut_to = [x[:len(c)] for x, c in zip(ab, cb)]
    right = [[lp for lp, _ in recs["before"]["prefill"][k]] for k in keys]  # the engine scoring the saved ids
    finish("f13", recs["before"], recs["after"],
           dict(catalogue_id="slime-1861", side="A", noise=noise, diff_before=gap(cut_to, cb, mb), diff_after=noise,
                extra=[len(x) - len(c) for x, c in zip(ab, cb)], positions=wrong(keys, cut_to, right, noise, mb)))


if __name__ == "__main__":
    main()
