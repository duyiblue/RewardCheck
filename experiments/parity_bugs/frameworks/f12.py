"""verl #4248 / issue #4147, https://github.com/verl-project/verl/pull/4248 (fix b96b9ab, before ade6862).

Upstream, run as is: AgentLoopManager.generate_sequences, wake_up, sleep, _run_all, _performance_metrics, DataProto.
wake_up() is also what copies the actor's weights into the server. Before the fix it was skipped when
free_cache_engine=False, so the server kept the weights it was started with.
Harness: a tiny Qwen2 as the actor, moved by three Adam steps at a small learning rate; a replica whose wake_up copies
the actor's weights into a bfloat16 model, as rollout_mode() does; one agent loop worker that samples from it.
"""
import asyncio
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "b96b9ab53f72e047b2e5136683773374101525ae", "ade68624f2cee882b1e23e54f1f8bbbcd628bdeb"
SIZES = [18, 24, 15, 21, 19]


def rollout(sha, start, actor, prompts):
    """One generate_sequences call at the fourth step of a run whose server was started with `start`."""
    import_verl(sha, "openai")
    import ray
    from tensordict import TensorDict

    from verl.experimental.agent_loop.agent_loop import AgentLoopManager
    from verl.protocol import DataProto

    server = as_engine(start)

    async def wake_up():
        server.load_state_dict(actor.state_dict())

    async def sleep():
        pass

    def generate_sequences(chunk):
        out = [generate(server, p, n, seed=1200 + i) for i, (p, n) in enumerate(zip(prompts, SIZES))]
        b = verl_batch(prompts, [o[0] for o in out])
        lp = torch.zeros(b["responses"].shape)
        for i, (_, a, _) in enumerate(out):
            lp[i, :len(a)] = torch.tensor(a)
        metrics = [{"generate_sequences": 1.0, "tool_calls": 0.0}] * len(out)
        return DataProto(batch=TensorDict(b | {"rollout_log_probs": lp}, batch_size=len(out)),
                         meta_info={"metrics": metrics})

    ray.get = lambda refs: refs
    manager = object.__new__(AgentLoopManager)
    rollout_cfg = SimpleNamespace(free_cache_engine=False)
    manager.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rollout_cfg),
                                     reward_model=SimpleNamespace(rollout=rollout_cfg))
    manager.reward_model_manager = None
    manager.rollout_replicas = [SimpleNamespace(wake_up=wake_up, sleep=sleep)]
    manager.agent_loop_workers = [Remote(generate_sequences=generate_sequences)]
    b = manager.generate_sequences(DataProto(batch=TensorDict({"i": torch.arange(len(prompts))}, len(prompts)))).batch
    responses = unpad_rows(b["responses"], [[0] * n for n in SIZES])
    return dict(responses=responses, rollout_log_probs=unpad_rows(b["rollout_log_probs"], responses),
                old_log_probs=[score(actor, p, r) for p, r in zip(prompts, responses)],
                prefill=prefill(server, prompts, responses, [f"uid-{i}" for i in range(len(prompts))]))


def main():
    start = tiny_hf(seed=121)
    actor = copy.deepcopy(start)
    for p in actor.parameters():
        p.requires_grad_(True)
    opt, g = torch.optim.Adam(actor.parameters(), lr=1e-3), torch.Generator().manual_seed(122)
    for _ in range(3):
        ids = torch.randint(3, 320, (4, 24), generator=g)
        actor(input_ids=ids, labels=ids, use_cache=False).loss.backward()
        opt.step()
        opt.zero_grad()
    actor.requires_grad_(False)

    prompts = make_prompts(121, [8, 11, 6, 9, 7], 320)
    keys = [f"uid-{i}" for i in range(5)]
    before, after = (rollout(s, start, actor, prompts) for s in (BEFORE, FIX))
    base = dict(keys=keys, prompts=prompts,
                notes="verl, FSDP hybrid engine, agent loop with vLLM, free_cache_engine=False, fourth training step. "
                      "This verl version does not report which weights a server holds. old_log_probs come from the "
                      "actor's compute_log_prob before the update of this step. The server re-scored the saved token "
                      "ids afterwards.")
    recs = [record(response_mask=[[1] * len(r) for r in x["responses"]], **x, **base) for x in (before, after)]
    noise = gap(after["rollout_log_probs"], after["old_log_probs"])
    a, c = before["rollout_log_probs"], before["old_log_probs"]
    right = [score(as_engine(actor), p, r) for p, r in zip(prompts, before["responses"])]  # the engine, synced
    finish("f12", *recs, dict(catalogue_id="verl-4248", side="A", noise=noise, diff_before=gap(a, c),
                              diff_after=noise, positions=wrong(keys, a, right, noise)))


if __name__ == "__main__":
    main()
