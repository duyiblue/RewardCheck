"""Miles #3655, https://github.com/radixark/miles/pull/3655 (fix 5510af6, before 8d7a729).

Upstream, run as is: get_log_probs_and_entropy (the forward-only pass that fills log_probs) and policy_loss_function,
which compares trainer and rollout logprobs for its train_rollout_logprob_abs_diff metric. With --use-rollout-logprobs
the old code compared the rollout logprobs with themselves, so the metric was 0 whatever the trainer computed.
Harness: a tiny Qwen2 and its bfloat16 copy as the engine. old_log_probs are the trainer-side values that reached the
comparison, captured where the loss passes them on.
"""
from _miles_loss import *

FIX, BEFORE = "5510af675238be8271c0a24740f70d5116f6d32b", "8d7a729e9ec38f074045b51847637b0103d85a5e"


def compared(sha, model, prompts, responses, a):
    import_miles(sha)
    from miles.backends.training_utils.loss_hub import losses

    args = Namespace(**{**ARGS, "use_rollout_logprobs": True})
    c = policy_rows(args, model, prompts, responses)
    batch = batch_of(prompts, responses, [torch.ones(len(r)) for r in responses], log_probs=c,
                     rollout_log_probs=[torch.tensor(x) for x in a])
    _, metric, rollout, trainer = loss_and_diagnostic(losses, args, batch, packed_logits(model, batch["unconcat_tokens"]))
    assert gap(rollout, a) < 1e-6
    return trainer, metric, [x.tolist() for x in c]


def main():
    model = tiny_hf(seed=181)
    engine = as_engine(model)
    prompts = make_prompts(181, [8, 12, 6, 10, 9], 320)
    keys = [str(i) for i in range(5)]
    out = [generate(engine, p, n, seed=1800 + i) for i, (p, n) in enumerate(zip(prompts, [21, 16, 27, 24, 18]))]
    responses, a = [o[0] for o in out], [o[1] for o in out]
    (cb, mb, scored), (ca, ma, _) = (compared(s, model, prompts, responses, a) for s in (BEFORE, FIX))
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a)
    note = "Miles with --use-rollout-logprobs. old_log_probs are the values the loss used as the trainer's side of "\
           "train_rollout_logprob_abs_diff. The server was not asked to re-score the saved tokens."
    finish("f18", record(old_log_probs=cb, source="bypass_copy", notes=note, **base),
           record(old_log_probs=ca, notes=note, **base),
           dict(catalogue_id="miles-3655", side="C", noise=gap(a, ca), diff_before=gap(a, cb), diff_after=gap(a, ca),
                metric_before=mb, metric_after=ma, trainer_vs_reference=gap(
                    scored, [score(model, p, r) for p, r in zip(prompts, responses)]), positions=[]))


if __name__ == "__main__":
    main()
