"""AReaL #1569: tokens are labelled with the weight version current when the response arrives.

Upstream: RemoteInfEngine.agenerate (areal/infra/remote_inf_engine.py) with the real ModelRequest and
          ModelResponse, at 6c0f9521 (before) and 62f955c5 (after). It issues the request, collects tokens
          and logprobs, and writes output_versions.
Harness:  the server behind arequest_with_retry (tiny random Qwen2 in bf16, holding weight version 10 and
          then 11), the backend's two small adapters, the moment the update lands (after sampling, before
          the response is read, as in the upstream test), the size of the update, and the trainer's
          float32 forward at version 11. Every request in the batch was in flight at that moment.
"""
import asyncio
from types import SimpleNamespace
from unittest import mock

from _package import use_areal
from _common import *

BEFORE = "6c0f9521e1f01d66864665644f83f9e2015ce327"
AFTER = "62f955c5e0388aebc6fd58c5ad3f8fcf9d7384b8"


def rollout(sha, server, prompts, limit):
    """Run the upstream client against `server`; returns one ModelResponse per prompt."""
    load = use_areal(sha)
    remote, io, cli = load("areal.infra.remote_inf_engine"), load("areal.api.io_struct"), load("areal.api.cli_args")
    client = remote.RemoteInfEngine.__new__(remote.RemoteInfEngine)
    client._version = 10
    client.get_version = lambda: client._version
    client.config = SimpleNamespace(use_lora=False, request_retries=1, request_timeout=1, return_routed_experts=False,
                                    enable_rollout_tracing=False, routing_strategy="round_robin")
    client.addresses, client.rid_to_address, client.rid_queue, client.server_idx = ["127.0.0.1:8000"], {}, [], 0
    client.workflow_executor = SimpleNamespace(is_paused=lambda: False)
    client.backend = SimpleNamespace(
        build_generation_request=lambda req, with_lora, version: SimpleNamespace(
            endpoint="/generate", method="POST", payload=dict(ids=list(req.input_ids), n=req.gconfig.max_new_tokens)),
        parse_generation_response=lambda r: SimpleNamespace(
            output_tokens=r["tokens"], output_logprobs=r["logprobs"], stop_reason=r["stop"], routed_experts=None))
    waiting, landed = [0], asyncio.Event()

    async def send(payload, **_):
        reply = server.sample(payload["ids"], payload["n"])
        waiting[0] += 1
        if waiting[0] == len(prompts):  # everything is sampled: the weight update lands now
            server.update()
            client._version = 11
            landed.set()
        await landed.wait()
        return reply

    async def run():
        ctx = SimpleNamespace(get_aiohttp_session=mock.AsyncMock(return_value=None))
        with mock.patch.object(remote, "arequest_with_retry", new=send), mock.patch.object(remote, "workflow_context", ctx):
            reqs = [io.ModelRequest(rid=f"r{i}", input_ids=list(p), gconfig=cli.GenerationHyperparameters(max_new_tokens=limit)) for i, p in enumerate(prompts)]
            return await asyncio.gather(*(client.agenerate(r) for r in reqs))

    return asyncio.run(run()), client


class Server:
    def __init__(self, v10, v11):
        self.model, self.next, self.calls = as_engine(v10), v11, 0

    def sample(self, ids, n):
        self.calls += 1
        (tokens,), (lps,) = generate(self.model, [ids], n, seed=1000 + self.calls, eos=2)
        return dict(tokens=tokens, logprobs=lps, stop="stop" if tokens[-1] == 2 else "length")

    def update(self):
        self.model = as_engine(self.next)


def main():
    args = arguments()
    v10 = tiny_lm(seed=111, eos_bias=4.0)
    v11 = perturb(v10, 0.12, seed=7)
    prompts = random_prompts(9, 256, seed=112)
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        server = Server(v10, v11)
        replies, client = rollout(sha, server, prompts, 40)
        responses, A = [list(r.output_tokens) for r in replies], [list(r.output_logprobs) for r in replies]
        versions = {v for r in replies for v in r.output_versions}
        assert len(versions) == 1
        B, C = score_all(server.model, prompts, responses), score_all(v11, prompts, responses)
        keys = [f"r{i}" for i in range(len(prompts))]
        bad = variant == "before"
        finish(args, "t11", "areal-1569", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
            rollout_log_probs=A, old_log_probs=C, prefill=prefill_field(keys, responses, B),
            rollout_revision=str(versions.pop()), actor_revision=str(client.get_version()), source="frozen_recompute",
            temperature=1.0, top_p=1.0, top_k=None,
            notes="Asynchronous run. rollout_revision is the per-token version label written by the client; it is the same for every token of this batch. Prefill scores were requested after the batch had been collected."),
            verdict="FAIL" if bad else "UNKNOWN", faulty_side="A" if bad else "none", true_logps=score_all(v11, prompts, responses), tol=0.25,
            explanation=(
                "All tokens were sampled, and A recorded, with weight version 10, but the update to 11 landed before the response was read, so the client labelled them 11. "
                "The labels claim the same weights as the trainer while A is from older weights. positions lists tokens where A is more than 0.25 away from version 11."
                if bad else "Same arrays, but the client labels the tokens with version 10, the weights that produced them. The trainer is at version 11, so A and C are not comparable and the difference is not evidence of a fault."))


if __name__ == "__main__":
    main()
