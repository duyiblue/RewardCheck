"""Harness for the Miles loss cases: runs upstream's policy_loss_function on a tiny Qwen2 and records its inputs.

Nothing here is upstream code. ARGS holds Miles' own defaults for the options the loss reads.
"""
from argparse import Namespace

from _common import *

ARGS = dict(
    qkv_format="thd", rollout_temperature=1.0, allgather_cp=False, log_probs_chunk_size=-1, true_on_policy_mode=False,
    advantage_estimator="grpo", use_rollout_logprobs=False, use_sampling_support_replay=False,
    skip_actor_forward_only=False, kl_coef=0.0, eps_clip=0.2, eps_clip_high=0.2, entropy_coef=0.0,
    observe_training_entropy=False, use_kl_loss=False, kl_loss_coef=0.0, use_unbiased_kl=False, use_tis=False,
    get_mismatch_metrics=False, custom_tis_function_path=None, custom_pg_loss_reducer_function_path=None,
    use_opsm=False, calculate_per_token_loss=False)


def import_miles(sha):
    """The real package of one commit, with a single-process ParallelState set the way Miles' CPU tests do."""
    import torch.distributed as dist

    megatron()
    drop_modules("miles")
    checkout("miles", sha, "miles")
    from miles.backends.training_utils import parallel as mp

    one = lambda group=None: mp.GroupInfo(rank=0, size=1, group=group)  # noqa: E731
    names = [f for f in mp.ParallelState.__dataclass_fields__
             if f in ("intra_dp", "intra_dp_cp", "cp", "pp", "ep", "etp", "indep_dp")]
    mp.set_parallel_state(mp.ParallelState(tp=one(dist.group.WORLD), **{n: one() for n in names}))


def packed_logits(model, samples):
    """One packed row, the way Miles feeds its "thd" format."""
    ids = torch.cat(samples)[None]
    pos = torch.cat([torch.arange(len(s)) for s in samples])[None]
    return model(input_ids=ids, position_ids=pos, use_cache=False).logits


def batch_of(prompts, responses, advantages, **columns):
    tokens = [torch.tensor(p + r) for p, r in zip(prompts, responses)]
    return dict(unconcat_tokens=tokens, response_lengths=[len(r) for r in responses],
                total_lengths=[len(t) for t in tokens], loss_masks=[torch.ones(len(r)) for r in responses],
                advantages=advantages, **columns)


def loss_and_diagnostic(losses, args, batch, logits):
    """policy_loss_function, plus the two per-token rows its train/rollout diagnostic compared: (rollout, trainer)."""
    from miles.backends.training_utils.cp_utils import get_sum_of_sample_mean

    seen, real = [], losses.compute_approx_kl

    def spy(a, b, **kw):
        seen.append((a.detach().clone(), b.detach().clone()))
        return real(a, b, **kw)

    losses.compute_approx_kl = spy
    try:
        reducer = get_sum_of_sample_mean(batch["total_lengths"], batch["response_lengths"], batch["loss_masks"],
                                         args.calculate_per_token_loss, args.qkv_format)
        loss, metrics = losses.policy_loss_function(args, batch, logits, reducer)
    finally:
        losses.compute_approx_kl = real
    (rollout, trainer), = seen
    cut_rows = lambda t: [r.tolist() for r in t.split(batch["response_lengths"])]  # noqa: E731
    return loss, float(metrics["train_rollout_logprob_abs_diff"]), cut_rows(rollout), cut_rows(trainer)


def policy_rows(args, model, prompts, responses):
    """batch["log_probs"]: Miles' forward-only pass through get_log_probs_and_entropy, before any update."""
    try:
        from miles.backends.training_utils.loss_hub.logit_processors import get_log_probs_and_entropy
    except ImportError:
        from miles.backends.training_utils.loss import get_log_probs_and_entropy
    b = batch_of(prompts, responses, None)
    with torch.no_grad():
        out = get_log_probs_and_entropy(packed_logits(model, b["unconcat_tokens"]), args=args, with_entropy=False,
                                        unconcat_tokens=b["unconcat_tokens"], total_lengths=b["total_lengths"],
                                        response_lengths=b["response_lengths"])
    return out["log_probs"]
