"""SGLang #14064: a weight update sent while generation is paused keeps the old version label.

Upstream code executed (before 5e8f544d, after f0774368): _Communicator and
TokenizerCommunicatorMixin.update_weights_from_tensor / _update_weight_version_if_provided;
TokenizerManager.pause_generation, continue_generation, abort_request,
_handle_batch_output and the logprob methods it calls; ReqState; RWLock;
SchedulerUpdateWeightsMixin.update_weights_from_tensor; ModelRunner's
update_weights_from_tensor / _unwrap_tensor; the message dataclasses.
Harness: an in-process "socket" that hands each message to the scheduler side and the reply
back, a tiny model with a load_weights method, 30 Adam steps between the two versions, and
the output batches a scheduler would send.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abc
import asyncio
import collections
import contextlib
import copy
import dataclasses
import enum
import http
import logging
import time
import types
import typing
import uuid
from unittest import mock

import _lib as L

ID = "e14"
SHAS = {"before": "5e8f544d1b74a7b51f2bd45f3631b659c3489cb4", "after": "f0774368316b2cee6894f2e2c1ab306240e52280"}
NS = types.SimpleNamespace
SRT = "python/sglang/srt/"
FILES = {
    "io": SRT + "managers/io_struct.py", "mixin": SRT + "managers/tokenizer_communicator_mixin.py",
    "manager": SRT + "managers/tokenizer_manager.py", "lock": SRT + "utils/aio_rwlock.py",
    "sched": SRT + "managers/scheduler_update_weights_mixin.py", "runner": SRT + "model_executor/model_runner.py",
}
MANAGER = ["pause_generation", "continue_generation", "abort_request", "_handle_batch_output", "convert_logprob_style",
           "add_logprob_to_meta_info", "detokenize_logprob_tokens"]


class Batch(NS):
    """BatchTokenIDOutput with only the fields that this path reads."""


class Other:
    """Stands for the message types that are not used here."""


class PolicyModel:
    """The engine's model: load_weights copies in place, as SGLang's models do."""

    def __init__(self, hf):
        self.hf = copy.deepcopy(hf)
        self.hf.set_attn_implementation("eager")

    def load_weights(self, named_tensors):
        params = dict(self.hf.named_parameters())
        for name, tensor in named_tensors:
            params.pop(name).copy_(tensor)
        assert not params


def namespace(up):
    import torch

    ns = {n: getattr(typing, n) for n in ("Any", "Deque", "Dict", "Generic", "List", "Literal", "Optional", "Tuple", "Union")}
    ns.update(
        T=typing.TypeVar("T"), ABC=abc.ABC, Enum=enum.Enum, dataclass=dataclasses.dataclass, field=dataclasses.field, dataclasses=dataclasses,
        asyncio=asyncio, copy=copy, deque=collections.deque, uuid=uuid, time=time, nullcontext=contextlib.nullcontext, torch=torch,
        HTTPStatus=http.HTTPStatus, logger=logging.getLogger("sgl"), fastapi=NS(Request=object), zmq=NS(Socket=object),
        BatchTokenIDOutput=Batch, BatchStrOutput=Other, BatchEmbeddingOutput=Other, BatchMultimodalOutput=Other, trace_req_finish=lambda *a, **k: None,
        monkey_patch_torch_reductions=lambda: None,  # changes how GPU tensors cross process borders; nothing does here
    )
    up.extract(FILES["io"], ["BaseReq", "PauseGenerationReqInput", "ContinueGenerationReqInput", "AbortReq",
                             "UpdateWeightsFromTensorReqInput", "UpdateWeightsFromTensorReqOutput"], ns)
    up.extract(FILES["lock"], ["RWLock", "_ReaderLock", "_WriterLock"], ns)
    up.extract(FILES["runner"], ["LocalSerializedTensor", "_unwrap_tensor", "ModelRunner.update_weights_from_tensor"], ns)
    ns["runner_update"] = ns.pop("update_weights_from_tensor")
    up.extract(FILES["sched"], ["SchedulerUpdateWeightsMixin.update_weights_from_tensor"], ns)
    ns["scheduler_update"] = ns.pop("update_weights_from_tensor")
    up.extract(FILES["mixin"], ["_Communicator", "TokenizerCommunicatorMixin.update_weights_from_tensor",
                                "TokenizerCommunicatorMixin._update_weight_version_if_provided"], ns)
    up.extract(FILES["manager"], ["ReqState", *(f"TokenizerManager.{m}" for m in MANAGER)], ns)
    return ns


class Server:
    """One tokenizer manager and one scheduler of an SGLang server started with --weight-version 0."""

    def __init__(self, ns, model):
        self.ns, self.model, self.log = ns, model, []
        runner = NS(device="cpu", tp_rank=0, server_args=NS(custom_weight_loader=[]), model=model)
        self.runner_call = lambda named, load_format: ns["runner_update"](runner, named, load_format)
        # TpWorker.update_weights_from_tensor: deserialise this rank's entry, call the runner
        worker = NS(update_weights_from_tensor=lambda r: self.runner_call(r.serialized_named_tensors[0], r.load_format))
        self.scheduler = NS(tp_worker=worker, draft_worker=None, tp_cpu_group=None, flush_cache=lambda: True)
        methods = [*MANAGER, "update_weights_from_tensor", "_update_weight_version_if_provided"]
        self.mgr = type("Manager", (), {m: ns[m] for m in methods})()
        self.mgr.__dict__.update(
            rid_to_state={}, enable_metrics=False, dump_requests_folder="", crash_dump_folder="", is_pause=False,
            is_pause_cond=asyncio.Condition(), model_update_lock=ns["RWLock"](), send_to_scheduler=self, auto_create_handle_loop=lambda: None,
            server_args=NS(dp_size=1, enable_dp_attention=False, weight_version="0", stream_output=False, skip_tokenizer_init=True,
                           enable_lora=False, speculative_algorithm=None),
        )
        self.mgr.update_weights_from_tensor_communicator = ns["_Communicator"](self, 1)

    def send_pyobj(self, obj):  # the zmq socket between the two processes
        import torch

        self.log.append(type(obj).__name__)
        if isinstance(obj, self.ns["UpdateWeightsFromTensorReqInput"]):
            with mock.patch.object(torch.distributed, "barrier", lambda group=None: None):
                reply = self.ns["scheduler_update"](self.scheduler, obj)
            asyncio.get_running_loop().call_soon(self.mgr.update_weights_from_tensor_communicator.handle_recv, reply)
        done = asyncio.get_running_loop().create_future()
        done.set_result(None)
        return done

    async def generate(self, keys, prompts, lengths, gen):
        toks, lps, _ = L.rollout(self.model.hf, prompts, lengths, gen)
        states = {}
        for rid in keys:
            obj = NS(rid=rid, stream=False, return_logprob=True, top_logprobs_num=0, token_ids_logprob=None, return_text_in_logprobs=False,
                     log_metrics=False)
            states[rid] = self.mgr.rid_to_state[rid] = self.ns["ReqState"]([], False, asyncio.Event(), obj, time.time())
        for rid, t, v, p in zip(keys, toks, lps, prompts):
            self.mgr._handle_batch_output(Batch(
                rids=[rid], output_ids=[list(t)], finished_reasons=[{"type": "length", "length": len(t)}], prompt_tokens=[len(p)],
                completion_tokens=[len(t)], cached_tokens=[0], retraction_counts=[0], input_token_logprobs_val=[[]],
                input_token_logprobs_idx=[[]], output_token_logprobs_val=[list(v)], output_token_logprobs_idx=[list(t)],
            ))
        return [states[rid].out_list[-1] for rid in keys]


async def session(ns, model, weights, keys, prompts, lengths):
    """What the trainer does after a step: pause, send the new weights, continue, sample."""
    server = Server(ns, model)
    await server.mgr.pause_generation(ns["PauseGenerationReqInput"](mode="abort"))
    request = ns["UpdateWeightsFromTensorReqInput"](serialized_named_tensors=[weights], weight_version="1")
    success, message = await server.mgr.update_weights_from_tensor(request)
    assert success, message
    await server.mgr.continue_generation(ns["ContinueGenerationReqInput"]())
    assert server.log == ["AbortReq", "UpdateWeightsFromTensorReqInput", "ContinueGenerationReqInput"]
    return await server.generate(keys, prompts, lengths, L.generator(140)), message


def main(outdir):
    import numpy as np
    import torch

    L.seed_everything(0)
    v0 = L.tiny_model("qwen3", seed=14, dtype=torch.bfloat16)
    v1 = L.train(v0, steps=30, lr=2e-3, seed=14)
    trainer = copy.deepcopy(v1).float()
    keys = [f"s{i}" for i in range(4)]
    prompts, lengths = L.random_prompts(np.random.default_rng(14), 4, 512), (17, 21, 13, 24)
    weights = [(n, p.clone()) for n, p in v1.named_parameters()]

    for variant, sha in SHAS.items():
        model = PolicyModel(v0)
        with torch.no_grad(), L.Upstream("sglang", sha) as up:
            out, message = asyncio.run(session(namespace(up), model, weights, keys, prompts, lengths))
        responses = [o["output_ids"] for o in out]
        A = [[lp for lp, _, _ in o["meta_info"]["output_token_logprobs"]] for o in out]
        (label,) = {o["meta_info"]["weight_version"] for o in out}
        assert all(torch.equal(p, q) for (_, p), q in zip(weights, model.hf.parameters()))  # version 1 is served either way
        with torch.no_grad():
            C = [L.reference_logprobs(trainer, p, r) for p, r in zip(prompts, responses)]
            B = {k: L.prefill_scores(model.hf, p, r) for k, p, r in zip(keys, prompts, responses)}
        L.write_case(
            outdir, ID, variant, keys=keys, prompts=prompts, responses=responses, A=A, C=C, B=B,
            rollout_revision=label, actor_revision="1",
            notes="Engine: SGLang, return_logprob=true. rollout_revision is meta_info.weight_version of the responses (the same for all). "
                  "Weights are sent after every trainer step between pause_generation and continue_generation.",
            truth={"positions": [], "max_abs_diff": L.max_gap(A, C), "label": label, "message": message, "tokens": sum(lengths)},
        )
        print(variant, "upstream files:", ", ".join(FILES.values()))


if __name__ == "__main__":
    main(L.outdir_from_argv())
