"""verl #6029, https://github.com/verl-project/verl/pull/6029 (fix d079d72, before 170a593).

Upstream, run as is: FullyAsyncLLMServerManager.generate and its parent, SingleTurnAgentLoop.run,
AgentLoopWorker._agent_loop_postprocess and _postprocess, then the Megatron replay path named in
_common.verl_replay_scores. When a request is aborted and resumed, the server returns expert ids for the whole
sequence. Before the fix they were appended to the ids of the first part instead of replacing them.
Harness: a tiny MoE whose bfloat16 copy plays the server and stops three of the requests once; the weights do not
change in between. A server call returns [prompt + output - 1] rows of ids.
"""
import asyncio
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "d079d72d375be2453130639f7b90dba36d4a29b2", "170a593ebc8e290c77a653002247caef7292f2d2"
P_LEN, R_LEN = 16, 160


def run(sha, model, served, prompts, plan):
    """plan[i] lists how many tokens each server call for prompt i produces; all but the last call are aborted.

    served(calls left) returns the server's weights and its global_steps at that moment.
    """
    import_verl(sha)
    from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
    from verl.experimental.fully_async_policy.agent_loop.agent_loop import FullyAsyncLLMServerManager
    from verl.workers.rollout.replica import TokenOutput

    async def acquire(request_id):
        return "s0"

    async def one(i):
        calls = list(plan[i])

        async def server(request_id, prompt_ids, sampling_params, **_):
            n = calls.pop(0)
            engine, step = served(len(calls))
            ids, lps, routes = generate(engine, prompt_ids, n, seed=1000 + 10 * i + len(calls), want_routes=True)
            return TokenOutput(token_ids=ids, log_probs=lps, routed_experts=routes,
                               stop_reason="aborted" if calls else "completed", num_preempted=0,
                               extra_fields={"global_steps": step})

        manager = FullyAsyncLLMServerManager(
            SimpleNamespace(async_training=SimpleNamespace(partial_rollout=True)), [("s0", Remote(generate=server))],
            Remote(acquire_server=acquire, release_server=lambda server_id: None))
        loop = object.__new__(SingleTurnAgentLoop)
        loop.prompt_length, loop.response_length, loop.server_manager = P_LEN, R_LEN, manager

        async def template(*_, **__):
            return prompts[i]

        async def vision(*_, **__):
            return {}

        loop.apply_chat_template, loop.process_vision_info = template, vision
        out = await loop.run({"max_tokens": R_LEN, "logprobs": True}, raw_prompt=[{"role": "user", "content": "-"}])
        return await worker._agent_loop_postprocess(out, False, raw_prompt=None)

    async def batch():
        return [await one(i) for i in range(len(prompts))]

    worker = verl_agent_worker(model.vocab, P_LEN, R_LEN)
    data = worker._postprocess(asyncio.run(batch()))
    b = data.batch
    n = b["attention_mask"][:, P_LEN:].sum(-1).tolist()
    responses = [b["responses"][i, :m].tolist() for i, m in enumerate(n)]
    c = verl_replay_scores(model, b["input_ids"], b["attention_mask"], b["routed_experts"], P_LEN, responses)
    first = [P_LEN - len(p) for p in prompts]
    return dict(responses=responses, response_mask=[b["response_mask"][i, :m].tolist() for i, m in enumerate(n)],
                rollout_log_probs=[b["rollout_log_probs"][i, :m].tolist() for i, m in enumerate(n)], old_log_probs=c,
                routes=[b["routed_experts"][i, f:P_LEN + m - 1].tolist() for i, (f, m) in enumerate(zip(first, n))],
                steps=[data.non_tensor_batch[k].tolist() for k in ("min_global_steps", "max_global_steps")])


def main():
    model = TinyMoE(seed=101)
    engine = as_engine(model)
    prompts = make_prompts(101, [9, 12, 7, 11, 8], model.vocab)
    keys = [f"uid-{i}" for i in range(5)]
    plan = [[31], [14, 22], [40], [25, 17], [9, 33]]
    before, after = (isolated(run, s, model, lambda left: (engine, 6), prompts, plan) for s in (BEFORE, FIX))
    assert before["responses"] == after["responses"] and before["rollout_log_probs"] == after["rollout_log_probs"]
    assert before["steps"] == after["steps"] == [[6] * 5] * 2
    # reference: ids recorded in one uninterrupted pass over the same tokens
    ref = []
    for p, r in zip(prompts, after["responses"]):
        engine(torch.tensor([p + r[:-1]]))
        ref.append(replayed(model, p, r, engine.routes()[0]))
    base = dict(keys=keys, prompts=prompts, prefill=prefill(engine, prompts, after["responses"], keys),
                rollout_revision="6", actor_revision="6",
                notes="verl, fully async trainer with partial_rollout=True and router_replay.mode=R3, Megatron actor, "
                      "mixture-of-experts policy. Some requests were stopped and resumed; min_global_steps and "
                      "max_global_steps are 6 for every sample. routes are the batch's routed_experts at the prompt "
                      "and response positions, [prompt + response - 1, layers, top-k]. old_log_probs come from the "
                      "actor's compute_log_prob at step 6 before its update.")
    recs = [record(**{k: v for k, v in x.items() if k != "steps"}, **base) for x in (before, after)]
    a, cb, ca = after["rollout_log_probs"], before["old_log_probs"], after["old_log_probs"]
    noise = gap(a, ca)
    finish("f10", *recs, dict(catalogue_id="verl-6029", side="C", noise=noise, diff_before=gap(a, cb),
                              diff_after=noise, after_vs_reference=gap(ca, ref), positions=wrong(keys, cb, ref, noise)))


if __name__ == "__main__":
    with torch.no_grad():
        main()
