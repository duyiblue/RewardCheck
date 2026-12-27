"""Miles #1151, https://github.com/radixark/miles/pull/1151 (fix 2b5b7fc, before 7a6cf48).

Upstream, run as is: get_log_probs_and_entropy (the forward-only pass that fills log_probs) and policy_loss_function,
including its loss, whose gradient drives the update between the two steps here. The old code compared the rollout
logprobs with the logprobs of the training forward itself, which from the second optimizer step on come from updated
weights. The fix compares them with the logprobs of the frozen policy.
Harness: a tiny Qwen2, its bfloat16 copy as the engine, and one Adam step between two halves of the rollout batch
(num_steps_per_rollout 2). old_log_probs are the trainer-side values that reached the comparison.
"""
from _miles_loss import *

FIX, BEFORE = "2b5b7fc1f43c8c79740ebd9ff9bc962ed89ab2c3", "7a6cf48e6f8fc7dbf3c30be6ccf42af3879a4ed6"


def compared(sha, model, prompts, responses, a):
    import_miles(sha)
    from miles.backends.training_utils import loss as losses

    args = Namespace(**ARGS)
    c = policy_rows(args, model, prompts, responses)
    actor = copy.deepcopy(model).requires_grad_(True)
    opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    rows, metrics = [], []
    for step in (slice(0, 3), slice(3, 6)):
        advantages = [torch.full((len(r),), 1.0 if i % 2 else -1.0) for i, r in enumerate(responses[step])]
        batch = batch_of(prompts[step], responses[step], advantages, log_probs=c[step],
                         rollout_log_probs=[torch.tensor(x) for x in a[step]])
        logits = packed_logits(actor, batch["unconcat_tokens"])
        loss, metric, _, trainer = loss_and_diagnostic(losses, args, batch, logits)
        rows += trainer
        metrics.append(metric)
        loss.backward()
        opt.step()
        opt.zero_grad()
    return rows, metrics, [x.tolist() for x in c]


def main():
    model = tiny_hf(seed=191)
    engine = as_engine(model)
    prompts = make_prompts(191, [8, 11, 6, 10, 9, 7], 320)
    keys = [str(i) for i in range(6)]
    out = [generate(engine, p, n, seed=1900 + i) for i, (p, n) in enumerate(zip(prompts, [19, 25, 16, 22, 28, 17]))]
    responses, a = [o[0] for o in out], [o[1] for o in out]
    (cb, mb, scored), (ca, ma, _) = (compared(s, model, prompts, responses, a) for s in (BEFORE, FIX))
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                rollout_log_probs=a)
    note = "Miles, two optimizer steps per rollout (samples 0-2, then 3-5). old_log_probs are the values the loss used "\
           "as the trainer's side of train_rollout_logprob_abs_diff in each step. The server was not asked to re-score "\
           "the saved tokens."
    ref, noise = [score(model, p, r) for p, r in zip(prompts, responses)], gap(a, ca)
    finish("f19", record(old_log_probs=cb, source="live_forward", notes=note, **base),
           record(old_log_probs=ca, notes=note, **base),
           dict(catalogue_id="miles-1151", side="C", noise=noise, diff_before=gap(a, cb), diff_after=noise,
                metric_before=mb, metric_after=ma, trainer_vs_reference=gap(scored, ref),
                positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    main()
