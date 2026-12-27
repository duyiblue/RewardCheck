"""verl #4755, https://github.com/verl-project/verl/pull/4755 (fix 7a82f2e, before b16e048).

Upstream, run as is: verl's RolloutConfig, vLLMHttpServerBase.launch_server (up to the point where it starts the
server) and vLLMHttpServerBase.generate; vLLM 0.12.0's Sampler, SamplingMetadata and TopKTopPSampler, and the default of
its --logprobs_mode option, all from the PyPI sdist. Before the fix verl did not pass --logprobs_mode, so vLLM returned
logprobs from before the temperature while the trainer divides its logits by the temperature.
Harness: a tiny Qwen2 in bfloat16 supplies the logits to vLLM's sampler; a one-option stand-in for vLLM's command line;
the trainer's side is the plain fp32 reference at the same temperature. `prefill` holds what vLLM returns as
prompt_logprobs, which never include the temperature (Sampler.compute_logprobs on the raw logits).
"""
import asyncio
import logging
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "7a82f2eb6df5c101db17343bfa432a811fbca0f1", "b16e0488a1a0c1c7879117a7ae878f23c8d210b0"
T, VLLM = 0.7, "4fd9d6a85c00ac0186aa9abbeff73fc2ac6c721e"  # v0.12.0


def vllm_default(option):
    cls = next(n for n in ast.parse(read("vllm", VLLM, "vllm/config/model.py")).body
               if isinstance(n, ast.ClassDef) and n.name == "ModelConfig")
    return next(ast.literal_eval(n.value) for n in cls.body
                if isinstance(n, ast.AnnAssign) and n.target.id == option)


def vllm_sampler(mode):
    """vLLM's Sampler. Only its platform, logging and pinned-memory helpers are stand-ins."""
    platform = SimpleNamespace(is_cuda=lambda: False, is_cpu=lambda: False, simple_compile_backend="eager")
    stub("vllm.envs")
    stub("vllm._aiter_ops", rocm_aiter_ops=SimpleNamespace(is_enabled=lambda: False))
    stub("vllm.logger", init_logger=logging.getLogger)
    stub("vllm.platforms", CpuArchEnum=None, current_platform=platform)
    stub("vllm.config.model", LogprobsMode=str)
    stub("vllm.utils.platform_utils", is_pin_memory_available=lambda: False)
    stub("vllm.v1.sample.logits_processor", LogitsProcessors=object)
    stub("vllm.v1.sample.ops.penalties", apply_all_penalties=None)
    for name in ("outputs", "sample.metadata", "sample.ops.bad_words", "sample.ops.logprobs",
                 "sample.ops.topk_topp_sampler", "sample.sampler"):
        module_from("vllm", VLLM, f"vllm/v1/{name.replace('.', '/')}.py", f"vllm.v1.{name}")
    return sys.modules["vllm.v1.sample.sampler"].Sampler(mode), sys.modules["vllm.v1.sample.metadata"].SamplingMetadata


class CommandLine:
    """vLLM's argument parser, reduced to the option at issue."""

    def __init__(self, **_):
        pass

    def add_subparsers(self, **_):
        pass

    def parse_args(self, args):
        given = dict(zip(args, args[1:]))
        return SimpleNamespace(model_tag=args[1], subparser=None,
                               logprobs_mode=given.get("--logprobs_mode") or vllm_default("logprobs_mode"))


class ToyEngine:
    """The part of AsyncLLM that verl calls; every token comes from vLLM's sampler."""

    def __init__(self, model, mode):
        self.model, (self.sampler, self.metadata) = model, vllm_sampler(mode)

    async def generate(self, prompt, sampling_params, request_id, lora_request):
        ids, logprobs = list(prompt["prompt_token_ids"]), []
        gen = torch.Generator().manual_seed(2500 + int(request_id))
        for _ in range(sampling_params.max_tokens):
            meta = self.metadata(
                temperature=torch.tensor([sampling_params.temperature]), all_greedy=False, all_random=True, top_p=None,
                top_k=None, generators={0: gen}, max_num_logprobs=sampling_params.logprobs, no_penalties=True,
                prompt_token_ids=None, frequency_penalties=None, presence_penalties=None, repetition_penalties=None,
                output_token_ids=[[]], allowed_token_ids_mask=None, bad_words_token_ids={},
                logitsprocs=SimpleNamespace(argmax_invariant=[], non_argmax_invariant=[]))
            with torch.no_grad():
                logits = self.model(input_ids=torch.tensor([ids]), use_cache=False).logits[:, -1]
            out = self.sampler(logits, meta)
            t = int(out.sampled_token_ids[0, 0])
            assert int(out.logprobs_tensors.logprob_token_ids[0, 0]) == t
            logprobs.append({t: SimpleNamespace(logprob=float(out.logprobs_tensors.logprobs[0, 0]))})
            ids.append(t)
        new = ids[len(prompt["prompt_token_ids"]):]
        yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=new, logprobs=logprobs, finish_reason="length")])


def rollout(sha, engine_model, prompts, lengths):
    import_verl(sha)
    from verl.workers.config import RolloutConfig

    ns = {"json": json, "os": os, "logger": logging.getLogger("verl"), "pprint": lambda *_: None,
          "ray": SimpleNamespace(get=lambda x: x), "FlexibleArgumentParser": CommandLine,
          "vllm": SimpleNamespace(entrypoints=SimpleNamespace(cli=SimpleNamespace(
              serve=SimpleNamespace(cmd_init=lambda: [])))),
          "SamplingParams": SimpleNamespace, "TokensPrompt": dict, "TokenOutput": SimpleNamespace,
          "_qwen2_5_vl_dedup_image_tokens": lambda ids, processor: ids}
    cut("verl", sha, "verl/workers/rollout/vllm_rollout/vllm_async_server.py",
        ["vLLMHttpServerBase.launch_server", "vLLMHttpServerBase.generate"], ns)
    server = SimpleNamespace(
        node_rank=0, replica_rank=0, nnodes=1, workers=[],
        config=RolloutConfig(name="vllm", temperature=T, max_model_len=1024, calculate_log_probs=True),
        model_config=SimpleNamespace(trust_remote_code=False, lora_rank=0, local_path="toy", processor=None))

    async def run_server(args):
        server.mode, server.engine = args.logprobs_mode, ToyEngine(engine_model, args.logprobs_mode)

    async def run():
        server.run_server = run_server
        await ns["launch_server"](server)
        return [await ns["generate"](server, p, dict(temperature=T, max_tokens=n, logprobs=True), str(i))
                for i, (p, n) in enumerate(zip(prompts, lengths))]

    out = asyncio.run(run())
    return [o.token_ids for o in out], [o.log_probs for o in out], server.mode


def main():
    model = tiny_hf(seed=251)
    engine = as_engine(model)
    prompts, keys = make_prompts(251, [8, 11, 6, 9, 12], 320), [f"uid-{i}" for i in range(5)]
    (rb, ab, mb), (responses, aa, ma) = (rollout(s, engine, prompts, [22, 17, 26, 20, 15]) for s in (BEFORE, FIX))
    assert rb == responses  # the option changes what is reported, not what is sampled
    c = [score(model, p, r, T) for p, r in zip(prompts, responses)]
    base = dict(keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses],
                old_log_probs=c, prefill=prefill(engine, prompts, responses, keys), temperature=T,
                notes="verl, vLLM 0.12.0 rollout at temperature 0.7. old_log_probs come from the actor's forward with "
                      "logits divided by the temperature, before the update of this step. The server re-scored the "
                      "saved token ids afterwards (prompt_logprobs).")
    noise = gap(aa, c)
    right = [score(engine, p, r, T) for p, r in zip(prompts, responses)]
    finish("f25", record(rollout_log_probs=ab, **base), record(rollout_log_probs=aa, **base),
           dict(catalogue_id="verl-4755", side="A", noise=noise, diff_before=gap(ab, c), diff_after=noise,
                after_vs_reference=gap(aa, right), modes=[mb, ma],
                prefill_vs_A=[gap(x, [[v[0] for v in base["prefill"][k]] for k in keys]) for x in (ab, aa)],
                positions=wrong(keys, ab, right, noise)))


if __name__ == "__main__":
    main()
