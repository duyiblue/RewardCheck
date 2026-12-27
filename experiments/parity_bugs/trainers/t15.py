"""TRL #8300: after a weight sync, new requests reuse prefix-cache blocks computed with the old weights.

Upstream: the real `trl` package at 051a2a7c (before) and 41006d03 (after): AsyncRolloutLoop.generate_one_turn builds
          and sends every request; AsyncGRPOTrainer._sync_weight_merged pauses, sends the weights, resumes and
          bumps the version. TRL pauses vLLM with clear_cache=false, so the cache outlives the sync.
Harness:  the server (tiny random Qwen2 in bf16 with real KV tensors). Like vLLM it reuses the longest cached
          run of 16-token prompt blocks whose key matches, keyed on token ids and cache_salt, and never reads the
          cache for a prompt-logprob request (B). Prompts are repeated, as in a second epoch. The size of the
          weight update is the harness's choice.
"""
import asyncio
import multiprocessing as mp
from types import SimpleNamespace

from transformers import DynamicCache

from _common import *
from _package import use_trl

BEFORE = "051a2a7c38f3ddebd1accdd4cb7e969448a3222d"
AFTER = "41006d03312081d6b4cffa22073a0ab8c58ba343"
BLOCK = 16


class Server:
    def __init__(self, model):
        self.model, self.cache, self.calls = as_engine(model), {}, 0

    @torch.no_grad()
    def complete(self, payload):
        """POST /v1/completions."""
        ids, salt = payload["prompt"], payload.get("cache_salt")
        key = lambda n: (salt, tuple(ids[:n]))
        hit = max([n for n in range(BLOCK, len(ids), BLOCK) if key(n) in self.cache], default=0)
        past = DynamicCache(config=self.model.config)
        if hit:
            for layer, (k, v) in enumerate(self.cache[key(hit)]):
                past.update(k.clone(), v.clone(), layer)
        g = torch.Generator().manual_seed(1500 + self.calls)
        self.calls += 1
        step, toks, lps = torch.tensor([ids[hit:]]), [], []
        while len(toks) < payload["max_tokens"] and (not toks or toks[-1] != 2):
            pos = torch.arange(past.get_seq_length(), past.get_seq_length() + step.shape[1])[None]
            lp = self.model(input_ids=step, position_ids=pos, past_key_values=past, use_cache=True).logits[0, -1].float().log_softmax(-1)
            if not toks:  # the prompt is now in the KV cache: publish its full blocks
                for n in range(BLOCK, len(ids) + 1, BLOCK):
                    self.cache.setdefault(key(n), [(l.keys[:, :, :n].clone(), l.values[:, :, :n].clone()) for l in past.layers])
            toks.append(int(torch.multinomial(lp.exp(), 1, generator=g)))
            lps.append(float(lp[toks[-1]]))
            step = torch.tensor([[toks[-1]]])
        return {"choices": [{"token_ids": toks, "logprobs": {"token_logprobs": lps}}]}

    # What the trainer's weight_transfer object asks of the server
    def pause(self):  # /pause?mode=keep&clear_cache=false
        pass

    @torch.no_grad()
    def send_weights(self, items):
        own = dict(self.model.named_parameters())
        for name, value in items:
            own[name].copy_(value)

    def resume(self):
        pass


def main():
    args = arguments()
    use_trl(BEFORE)("accelerate").PartialState(cpu=True)  # its logger refuses to work without this
    old = tiny_lm(seed=115, eos_bias=4.0)
    new = perturb(old, 0.12, seed=15)
    system = random_prompts(1, 256, seed=116, lo=20, hi=20)[0]
    prompts = [system + p for p in random_prompts(8, 256, seed=117, lo=4, hi=26)]
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        module = use_trl(sha)("trl.experimental.async_grpo.async_grpo_trainer")
        server, version = Server(old), mp.Value("i", 0)
        loop = module.AsyncRolloutLoop.__new__(module.AsyncRolloutLoop)
        loop.config = SimpleNamespace(max_completion_length=40, temperature=1.0, top_p=1.0, top_k=0, min_p=None, vllm_server_timeout=1.0)
        loop.model_name, loop.lora_name, loop.sampling_replay, loop.num_sampler_logprobs, loop._model_version_value = "policy", None, False, 0, version

        async def post(path, payload, timeout, server=server):
            assert path == "/v1/completions"
            return server.complete(payload)

        loop._post = post
        trainer = module.AsyncGRPOTrainer.__new__(module.AsyncGRPOTrainer)
        trainer.model, trainer.weight_transfer, trainer.model_version = new, server, 0
        trainer.accelerator = SimpleNamespace(unwrap_model=lambda m: m, is_main_process=True, wait_for_everyone=lambda: None)
        trainer.rollout_worker = SimpleNamespace(update_model_version=lambda v: setattr(version, "value", v))
        trainer._streaming_iter = lambda: list(new.named_parameters())

        first = [asyncio.run(loop.generate_one_turn(p)) for p in prompts]  # version 0 fills the cache
        trainer._sync_weight_merged(0.0)
        turns = [asyncio.run(loop.generate_one_turn(p)) for p in prompts]  # version 1
        assert trainer.model_version == version.value == 1 and len(first) == len(turns)
        responses, A = [t.output_ids for t in turns], [t.output_log_probs for t in turns]
        B, C = score_all(server.model, prompts, responses), score_all(new, prompts, responses)
        keys = [f"m{i}" for i in range(8)]
        bad = variant == "before"
        cached = [len(p) // BLOCK * BLOCK if len(p) % BLOCK else len(p) - BLOCK for p in prompts]
        finish(args, "t15", "trl-8300", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses], rollout_log_probs=A, old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="1", actor_revision="1", source="frozen_recompute",
            temperature=1.0, top_p=1.0, top_k=None,
            notes="Asynchronous run. rollout_revision is the weight version the server held when it received the requests of this batch."),
            verdict="FAIL" if bad else "PASS", faulty_side="A" if bad else "none", true_logps=C, tol=0.25,
            explanation=(
                f"The first {min(cached)} to {max(cached)} prompt tokens of every request were served from KV blocks computed with weight version 0, because the cache key did not include the version. "
                "A mixes old prompt KV with new weights. B recomputes the prompt and agrees with C."
                if bad else "The version is part of the cache key, so the prompt is recomputed after the sync. A, B and C agree."))


if __name__ == "__main__":
    main()
