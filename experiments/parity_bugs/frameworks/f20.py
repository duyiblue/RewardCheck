"""Miles #1190, https://github.com/radixark/miles/pull/1190 (fix cc93d97, before 839c960).

Upstream, run as is: get_log_probs_and_entropy and everything it calls. It divides the logits by rollout_temperature,
which for greedy rollouts (temperature 0) turns them into inf and the logprobs into nan. The fix skips the division.
Harness: a tiny Qwen2 and its bfloat16 copy as the engine. SGLang turns temperature 0 into temperature 1 with top_k 1
(SamplingParams.__init__), so the engine here picks the most likely token and reports log_softmax of the raw logits.
"""
from _miles_loss import *

FIX, BEFORE = "cc93d97c4e66fedc2fa10850adea546333002f42", "839c960d0151d08481b881c43f716fe457cff545"


def main():
    model = tiny_hf(seed=201)
    engine = as_engine(model)
    prompts = make_prompts(201, [7, 10, 9, 12], 320)
    keys = [str(i) for i in range(4)]
    out = [generate(engine, p, n, seed=2000 + i, top_k=1) for i, (p, n) in enumerate(zip(prompts, [18, 24, 15, 21]))]
    responses, a = [o[0] for o in out], [o[1] for o in out]
    args, rows = Namespace(**{**ARGS, "rollout_temperature": 0.0}), []
    for sha in (BEFORE, FIX):
        import_miles(sha)
        rows.append([x.tolist() for x in policy_rows(args, model, prompts, responses)])
    cb, ca = rows
    ref = [score(model, p, r) for p, r in zip(prompts, responses)]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a, temperature=0.0, prefill=prefill(engine, prompts, responses, keys),
                notes="Miles with greedy rollouts (--rollout-temperature 0). log_probs were computed by the actor "
                      "before the first optimizer step of this rollout. The server re-scored the saved token ids "
                      "afterwards.")
    noise = gap(a, ca)
    finish("f20", record(old_log_probs=cb, **base), record(old_log_probs=ca, **base),
           dict(catalogue_id="miles-1190", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
