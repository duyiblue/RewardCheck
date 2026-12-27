"""SGLang #39534: an IPC weight update that failed on one data-parallel rank is reported as done.

Upstream code executed (before 860fa83a, after 06992c92):
TokenizerControlMixin.update_weights_from_ipc / _update_weight_version_if_provided,
communicator.py, SchedulerWeightUpdaterManager (scheduler_components/weight_updater.py),
WeightUpdater.update_weights_from_ipc (model_runner_components/weight_updater.py),
checkpoint_engine_worker.py, weight_versions.py, and the message classes.
Harness: two data-parallel ranks in one process, each with its own copy of a tiny model;
the checkpoint-engine client function (reads the tensors behind a handle and gives them to
the callback); one Adam step between the versions, sized like a usual PPO update (measured
mean KL between them: 0.015). The reason why rank 1 fails is mine: the trainer sends
handles for only the first GPU, as happens when checkpoint-engine is given too small an
inference_parallel_size. When the server reports a failure, my trainer sends the complete
set of handles.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asyncio
import copy
import types
import typing
from unittest import mock

import _lib as L

ID = "e17"
SHAS = {"before": "860fa83a9f2618b6845f510f9f52fcf19f3b3a2e", "after": "06992c92ad4494fe9f9636e75be3e35040512447"}
NS = types.SimpleNamespace
S = "sglang.srt."
IO, MIXIN, RUNNER = (f"python/sglang/srt/{p}.py" for p in (
    "managers/io_struct", "managers/tokenizer_control_mixin", "model_executor/model_runner_components/weight_updater"))
REAL = [S + m for m in ("managers.communicator", "managers.scheduler_components.weight_updater",
                        "checkpoint_engine.checkpoint_engine_worker", "utils.weight_versions")]
GPUS = ["GPU-0", "GPU-1"]


class PolicyModel:
    """One rank's model: load_weights copies in place, as SGLang's models do."""

    def __init__(self, hf):
        self.hf = copy.deepcopy(hf)
        self.hf.set_attn_implementation("eager")

    def named_modules(self):
        return self.hf.named_modules()

    def load_weights(self, named_tensors):
        params = dict(self.hf.named_parameters())
        for name, tensor in named_tensors:
            params[name].copy_(tensor)


class Rank:
    """One data-parallel rank: scheduler, model runner and GPU."""

    def __init__(self, up, ns, gpu, model):
        self.gpu, self.model, self.version = gpu, model, "0"  # started with --weight-version 0
        runner = NS(_assert_weight_cache_inactive=lambda op: None, get_model_runner=lambda: NS(model=model))
        manager = up.load(S + "managers.scheduler_components.weight_updater").SchedulerWeightUpdaterManager
        self.updater = manager(
            tp_worker=NS(update_weights_from_ipc=lambda req: ns["runner_update"](runner, req)), draft_worker=None, tp_cpu_group=None,
            memory_saver_adapter=None, flush_cache=lambda empty_cache: True, is_fully_idle=lambda: True, scheduler=self,
        )

    def record_weight_version_change(self, new_version):  # Scheduler's method, with no request in flight
        self.version = new_version


class Server:
    def __init__(self, up, model):
        import msgspec

        ns = {n: getattr(typing, n) for n in ("Any", "Dict", "List", "Optional", "Tuple", "Union")}
        ns.update(msgspec=msgspec, msgspec_struct_pydantic_core_schema=None, logger=L.Quiet(), fastapi=NS(Request=object),
                  FanOutCommunicator=up.load(S + "managers.communicator").FanOutCommunicator,
                  get_parallel=lambda: NS(dp_size=2, enable_dp_attention=True),
                  _unsupported_derived_weight_cache_error=lambda: None)  # only set with a CUDA kernel option
        up.extract(IO, ["BaseReq", "UpdateWeightsFromIPCReqInput", "UpdateWeightsFromIPCReqOutput"], ns)
        up.fakes[S + "managers.io_struct"] = {n: ns[n] for n in ("UpdateWeightsFromIPCReqInput", "UpdateWeightsFromIPCReqOutput")}
        up.extract(RUNNER, ["WeightUpdater.update_weights_from_ipc"], ns)
        ns["runner_update"] = ns.pop("update_weights_from_ipc")
        methods = ["update_weights_from_ipc", "_update_weight_version_if_provided"]
        up.extract(MIXIN, [f"TokenizerControlMixin.{m}" for m in methods], ns)
        self.up, self.ns, self.label = up, ns, "0"
        self.ranks = [Rank(up, ns, gpu, PolicyModel(model)) for gpu in GPUS]
        self.mgr = type("Manager", (), {m: ns[m] for m in methods})()
        lock = asyncio.Lock()
        self.mgr.__dict__.update(is_pause=True, is_pause_cond=asyncio.Condition(), model_update_lock=NS(writer_lock=lock), mm_processor=None,
                                 auto_create_handle_loop=lambda: None, record_config_updates=self.record)
        self.mgr.update_weights_from_ipc_communicator = ns["FanOutCommunicator"](self.send, 2)

    def record(self, source, weight_version):
        self.label = weight_version

    def send(self, req):  # the scheduler processes answer in rank order
        import torch

        for rank in self.ranks:
            Device.current = rank.gpu
            with mock.patch.object(torch.distributed, "barrier", lambda group=None: None):
                reply = rank.updater.update_weights_from_ipc(req)
            asyncio.get_running_loop().call_soon(self.mgr.update_weights_from_ipc_communicator.handle_recv, reply)

    def meta_info(self, rank, n):
        """The version fields of a finished response: the server's label, then what the rank's scheduler adds."""
        wv = self.up.load(S + "utils.weight_versions")
        meta = {"weight_version": self.label}
        wv.add_weight_versions_to_meta_info(meta, wv.compute_weight_version_spans([], rank.version, n), num_output_tokens=n)
        return meta


class Device:
    current = None


def fakes(sockets):
    def update_weights_from_ipc(ctx, handle, *, device_id, run, post_hook):  # checkpoint_engine.worker
        run(sockets[handle])
        post_hook()

    platform = NS(get_device_uuid=lambda device_id: Device.current.removeprefix("GPU-"))
    module = NS(current_device=lambda: 0)
    return {
        "zmq": {"Context": lambda: None},
        "checkpoint_engine.worker": {"update_weights_from_ipc": update_weights_from_ipc},
        S + "platforms": {"current_platform": platform},
        S + "utils": {"get_device": lambda: "cpu", "get_device_module": lambda: module, "is_npu": lambda: False},
    }


async def sync(server, version):
    """The trainer's side of one weight update: (accepted, message) of every attempt."""
    request, attempts = server.ns["UpdateWeightsFromIPCReqInput"], []
    for gpus in (GPUS[:1], GPUS):  # the second set is sent only if the first update is refused
        attempts.append(await server.mgr.update_weights_from_ipc(request(zmq_handles={g: f"ipc://{g}" for g in gpus}, weight_version=version)))
        if attempts[-1][0]:
            return attempts
    raise AssertionError(attempts)


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    v0 = L.tiny_model("qwen3", seed=17, dtype=torch.bfloat16)
    v1 = L.train(v0, steps=1, lr=5e-4, seed=17)
    trainer = copy.deepcopy(v1).float()
    keys = [f"s{i}" for i in range(5)]
    prompts, lengths = L.random_prompts(np.random.default_rng(17), 5, 512), (16, 22, 12, 19, 14)
    weights = [(n, p.clone()) for n, p in v1.named_parameters()]
    sockets = {f"ipc://{g}": weights for g in GPUS}

    for variant, sha in SHAS.items():
        with torch.no_grad(), L.Upstream("sglang", sha, real=REAL, fakes=fakes(sockets), stubs=("zmq", "checkpoint_engine")) as up:
            server = Server(up, v0)
            attempts = asyncio.run(sync(server, "1"))
            responses, A, B, versions = [], [], {}, []
            for i, (key, prompt, n) in enumerate(zip(keys, prompts, lengths)):
                rank = server.ranks[i % 2]  # round robin; the rescoring request goes to the same rank
                (toks,), (lps,), _ = L.rollout(rank.model.hf, [prompt], [n], L.generator(170 + i))
                responses.append(toks)
                A.append(lps)
                B[key] = L.prefill_scores(rank.model.hf, prompt, toks)
                versions.append(server.meta_info(rank, n)["weight_version"])
            files = [*up.loaded, IO, MIXIN, RUNNER]
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
        fresh = [all(torch.equal(p, q) for (_, p), q in zip(weights, r.model.hf.parameters())) for r in server.ranks]
        wrong = [[k, t] for i, (k, r) in enumerate(zip(keys, responses)) for t in range(len(r)) if not fresh[i % 2]]
        assert fresh == [True, variant == "after"]
        big = sum(abs(a - c) > 0.1 for x, y in zip(A, C) for a, c in zip(x, y))
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            rollout_revision=server.label, actor_revision="1",
            notes="Engine: SGLang, return_logprob=true, 2 data-parallel ranks. rollout_revision is the version for which "
                  "/update_weights_from_ipc last returned success.",
            truth={"positions": wrong, "max_abs_diff": L.max_gap(A, C), "over_0.1": big, "tokens": sum(lengths),
                   "per_sample": [round(L.max_gap([a], [c]), 4) for a, c in zip(A, C)], "attempts": attempts,
                   "meta_info.weight_version": versions},
        )
        print(variant, "upstream files:", ", ".join(files))


if __name__ == "__main__":
    main(L.outdir_from_argv())
