"""vLLM #41411: prompt logprobs of earlier prefill chunks are lost on batch eviction.

Upstream code executed (before 8c780943, after 422dd025): the scheduler side listed in
_sched.py, and on the worker side GPUModelRunner._update_states and
._get_prompt_logprobs_dict, InputBatch, Sampler.compute_logprobs / gather_logprobs and
LogprobsTensors.empty_cpu. Harness: the forward pass, the self-drafts of the generation
traffic, and torch's deterministic mode, which fills uninitialised memory with NaN and
the largest integer (on a real server the content is arbitrary).

The scored requests are prefilled in chunks while speculative decoding requests ahead of
them in the running queue use up the token budget of some steps.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import types

import _lib as L
import _sched

ID = "e15"
SHAS = {"before": "8c780943b492a26dc2032f40a18a77f92d1931e6", "after": "422dd0259853e5ce2752341109b38293b9bbb5b8"}
NS = types.SimpleNamespace
REAL = [
    "vllm.utils.collection_utils",
    "vllm.v1.sample.logits_processor",
    "vllm.v1.sample.logits_processor.builtin",
    "vllm.v1.sample.logits_processor.interface",
    "vllm.v1.sample.logits_processor.state",
    "vllm.v1.sample.metadata",
    "vllm.v1.sample.sampler",
    "vllm.v1.sample.ops.bad_words",
    "vllm.v1.sample.ops.logprobs",
    "vllm.v1.sample.ops.penalties",
    "vllm.v1.sample.ops.topk_topp_sampler",
    "vllm.v1.worker.block_table",
    "vllm.v1.worker.gpu_input_batch",
]
METHODS = ["GPUModelRunner._update_states", "GPUModelRunner._get_prompt_logprobs_dict"]


def upstream(sha):
    import torch

    import _vllm

    fakes = _vllm.fakes(lambda path: L.source("vllm", sha, path))
    for module, objects in _sched.fakes(sha).items():
        fakes[module] = {**fakes.get(module, {}), **objects}
    utils = {"torch": torch, "np": __import__("numpy")}
    L.extract(L.source("vllm", sha, "vllm/v1/utils.py"), ["copy_slice", "CpuGpuBuffer"], utils)
    fakes["vllm.v1.utils"].update(copy_slice=utils["copy_slice"], CpuGpuBuffer=utils["CpuGpuBuffer"])
    fakes["vllm.v1.sample.thinking_budget_state"] = {"maybe_create_thinking_budget_state_holder": lambda *a, **k: None}
    one = lambda: NS(world_size=1, rank_in_group=0)
    fakes["vllm.distributed"] = {"get_pcp_group": one, "get_dcp_group": one}
    fakes["vllm.v1.worker.cp_utils"] = {"get_total_cp_world_size": lambda: 1}
    return L.Upstream("vllm", sha, real=[*_sched.REAL, *REAL], fakes=fakes)


class WorkerSide(_sched.Runner):
    """The harness runner, with upstream's batch bookkeeping and prompt logprob code."""

    def __init__(self, up, weights, block_size, seed):
        import numpy as np
        import torch

        super().__init__(up, weights, block_size, seed)
        self.min_confidence = 0.35
        self.evicted = {}  # request -> prompt tokens done each time it was dropped from the batch
        ib = up.load("vllm.v1.worker.gpu_input_batch")
        ns = {
            "torch": torch, "np": np, "LogprobsTensors": self.outputs.LogprobsTensors, "CachedRequestState": ib.CachedRequestState,
            "SamplingType": up.load("vllm.sampling_params").SamplingType, "get_pp_group": lambda: NS(is_last_rank=True),
        }
        up.extract("vllm/v1/worker/gpu_model_runner.py", METHODS, ns)
        model = weights(None)
        batch = ib.InputBatch(
            max_num_reqs=16, max_model_len=256, max_num_batched_tokens=256, device=torch.device("cpu"), pin_memory=False,
            vocab_size=model.config.vocab_size, block_sizes=[block_size], kernel_block_sizes=[block_size],
        )
        self.worker = type("Worker", (), {m.split(".")[1]: ns[m.split(".")[1]] for m in METHODS})()
        self.worker.__dict__.update(
            requests={}, num_prompt_logprobs={}, input_batch=batch, encoder_cache={}, late_interaction_runner=L.Quiet(),
            speculative_config=None, is_pooling_model=False, uses_mrope=False, uses_xdrope_dim=0, use_async_spec_decode=False,
            use_async_scheduling=False, _may_reorder_batch=lambda so: None, _sync_device=lambda: None, device=torch.device("cpu"),
            model=NS(compute_logits=lambda h: model.lm_head(h)), sampler=up.load("vllm.v1.sample.sampler").Sampler(),
        )

    def order(self, so):
        w = self.worker
        before = [r for r in w.input_batch.req_id_to_index if r not in so.finished_req_ids]
        w._update_states(so)
        for r in before:
            if r not in w.input_batch.req_id_to_index and self.state[r].prompt_done < self.state[r].prompt:
                self.evicted.setdefault(r, []).append(self.state[r].prompt_done)
        return list(w.input_batch.req_ids)

    def prompt_logprobs(self, so, rids, hidden):
        import numpy as np
        import torch

        starts = np.cumsum([0] + [so.num_scheduled_tokens[r] for r in rids])
        self.worker.query_start_loc = NS(np=starts)
        for r in rids:
            self.state[r].prompt_done = self.state[r].computed + so.num_scheduled_tokens[r]
        done = self.worker._get_prompt_logprobs_dict(torch.cat([hidden[r] for r in rids]), so.num_scheduled_tokens)
        # the worker caches the sampled tokens (GPUModelRunner._bookkeeping_sync does this upstream)
        for r in rids:
            st = self.state[r]
            self.worker.requests[r].output_token_ids[:] = st.tokens[st.prompt :]
        return done


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    engine, trainer = L.engine_and_trainer("qwen3", seed=15)
    rng = np.random.default_rng(15)
    prompts, keys, lengths = L.random_prompts(rng, 4, 512, lo=8, hi=16), [f"s{i}" for i in range(4)], (22, 9, 26, 15)
    traffic = L.random_prompts(rng, 4, 512, lo=5, hi=8)
    with torch.no_grad():
        responses, A, _ = L.rollout(engine, prompts, lengths, L.generator(15))
        C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
    for variant, sha in SHAS.items():
        L.seed_everything(0)
        with torch.no_grad(), upstream(sha) as up:
            eng = _sched.Engine(up, lambda lora: engine, block_size=4, max_batched=12, num_spec=3, seed=15, runner=WorkerSide)
            for i, p in enumerate(traffic):
                eng.add(f"x{i}", p, 40)
            for _ in range(3):
                eng.step()
            for k, p, r in zip(keys, prompts, responses):
                eng.add(k, p + r, 1, prompt_logprobs=0)
            eng.run()
            B = {}
            for k, p, r in zip(keys, prompts, responses):
                rows, n = eng.prompt_rows[k], len(p) - 1
                B[k] = [(float(rows.logprobs[n + t, 0]), int(rows.logprob_token_ids[n + t, 0])) for t in range(len(r))]
            loaded, evicted = list(up.loaded), dict(eng.runner.evicted)
        wrong = [[k, t] for k, r in zip(keys, responses) for t in range(len(r)) if B[k][t][1] != r[t]]
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            notes="Engine: vLLM, logprobs=1. B from requests with max_tokens=1, prompt_logprobs=0 to the same server.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap([[lp for lp, _ in B[k]] for k in keys], C), "evicted_mid_prefill": evicted},
        )
        print(variant, "upstream files:", loaded)


if __name__ == "__main__":
    main(L.outdir_from_argv())
