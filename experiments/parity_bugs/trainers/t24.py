"""NeMo RL #5589: with pipeline parallelism, the temperature also divides the hidden states between stages.

Upstream: forward_with_post_processing_fn, model_forward, apply_temperature_scaling and the post-processor classes
          (nemo_rl/models/megatron/train.py), ProcessedMicrobatch (megatron/data.py), logits_sampling_utils.py and the
          vocab-parallel logprob code (distributed/model_utils.py), at 2ea03de4 (before) and c2b2c22b (after).
Harness:  the two pipeline stages (tiny random Qwen2 cut after its first layer, float32) run one after the other in this
          process, with the parallel_state helpers answering for the stage that is running; two capture contexts that
          are off; and the engine (the same weights in bf16, temperature 0.7, vLLM-style processed logprobs).
          The engine's prompt logprobs would be raw, so B is absent.
"""
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Optional

import torch.distributed as dist
import torch.nn as nn

from _common import *

BEFORE = "2ea03de43f21a051355115db61442a4f1b3f490e"
AFTER = "c2b2c22b1fcb13f4b8aaa78dc98cfd15b6f40dd0"
TRAIN = "nemo_rl/models/megatron/train.py"
T = 0.7


class Stage(nn.Module):
    """Part of the model. Like Megatron, a later stage takes its input from set_input_tensor."""

    def __init__(self, model, first, last):
        super().__init__()
        model = copy.deepcopy(model)
        self.body, self.head, self.received = model.model, model.lm_head if last else None, None
        self.body.layers = self.body.layers[:1] if first else self.body.layers[1:]
        if not last:
            self.body.norm = nn.Identity()

    def set_input_tensor(self, tensor):
        self.received = tensor

    def forward(self, input_ids, position_ids, attention_mask):
        source = dict(input_ids=input_ids) if self.received is None else dict(inputs_embeds=self.received)
        hidden = self.body(**source, position_ids=position_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
        return hidden if self.head is None else self.head(hidden)


class Batch(dict):
    def get_multimodal_dict(self, as_tensors, device):
        return {}


def main():
    args = arguments()
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    model = tiny_lm(seed=124, eos_bias=4.0)
    engine = as_engine(model)
    prompts = random_prompts(8, 256, seed=125)
    responses, A = generate(engine, prompts, 40, seed=24, temperature=T, eos=2, processed=True)
    truth = score_all(model, prompts, responses, temperature=T)
    lengths = [len(p) + len(r) for p, r in zip(prompts, responses)]
    ids = torch.tensor(right_pad([p + r for p, r in zip(prompts, responses)], 0)[0])
    width = ids.shape[1]
    attention = (torch.arange(width)[None] < torch.tensor(lengths)[:, None]).long()
    positions = torch.arange(width)[None].expand_as(ids)
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        running = {}
        sampling = dict(__name__="logits_sampling_utils")
        exec(compile(upstream("nemorl", sha, "nemo_rl/algorithms/logits_sampling_utils.py"), "logits_sampling_utils", "exec"), sampling)
        ns = dict(torch=torch, nullcontext=nullcontext, dataclass=dataclass, Any=Any, Optional=Optional, __name__="nemo_train",
                  get_tensor_model_parallel_group=lambda: None, get_tensor_model_parallel_rank=lambda: 0, get_context_parallel_group=lambda: None,
                  get_capture_context=lambda model, enabled: (nullcontext(), None), get_opd_full_capture_context=lambda model, enabled: (nullcontext(), None),
                  model_parallel_is_initialized=lambda: True, is_pipeline_last_stage=lambda: running["last"])
        ns.update({k: sampling[k] for k in ("need_top_k_or_top_p_filtering", "replays_sampler_support")})
        sys.modules["nemo_train"] = SimpleModule(ns)
        load_defs("nemorl", sha, "nemo_rl/utils/sequence_lengths.py", ["to_cpu_int_tuple"], ns)
        load_defs("nemorl", sha, "nemo_rl/distributed/model_utils.py", ["_compute_distributed_log_softmax_with_grad", "_compute_distributed_log_softmax", "_compute_distributed_selected_logprobs",
                  "DistributedLogprob", "_get_tokens_on_this_cp_rank", "from_parallel_logits_to_logprobs"], ns)
        load_defs("nemorl", sha, "nemo_rl/models/megatron/data.py", ["ProcessedMicrobatch"], ns)
        load_defs("nemorl", sha, TRAIN, ["LossPostProcessor", "LogprobsPostProcessor", "TeacherFullPayloadPostProcessor", "TopkLogitsPostProcessor",
                  "_prepare_padding_mask_for_model", "model_forward", "apply_temperature_scaling", "forward_with_post_processing_fn"], ns)
        params = sampling["TrainingSamplingParams"](top_k=None, top_p=1.0, temperature=T)
        post = ns["LogprobsPostProcessor"](cfg={"sequence_packing": {"enabled": False}}, sampling_params=params)
        batch = ns["ProcessedMicrobatch"](data_dict=Batch(input_ids=ids), input_ids=ids, input_ids_cp_sharded=ids, attention_mask=attention, position_ids=positions,
                                          packed_seq_params=None, cu_seqlens_padded=None, original_seq_length=width)
        sent = None
        with torch.no_grad():
            for first, last in ((True, False), (False, True)):
                running["last"] = last
                stage = Stage(model, first, last)
                stage.set_input_tensor(sent)
                sent, process = ns["forward_with_post_processing_fn"](iter([batch]), stage, post, sampling_params=params)
            _, result = process(sent)
        C = [result["logprobs"][i, len(p) : lengths[i]].tolist() for i, p in enumerate(prompts)]
        keys = [f"m{i}" for i in range(len(prompts))]
        bad = variant == "before"
        finish(args, "t24", "nemorl-5589", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=[[1] * len(r) for r in responses], rollout_log_probs=A, old_log_probs=C,
            prefill=None, rollout_revision="step-6", actor_revision="step-6", source="frozen_recompute", temperature=T, top_p=1.0, top_k=None,
            notes="Synchronous run. The engine reports processed logprobs (temperature applied). The trainer applies the same temperature."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=truth,
            explanation=(
                "Every pipeline stage divided its output by the temperature. On the last stage that output is logits, which is right. On the first stage it is the hidden state sent to the next one, so the rest of the network ran on wrong activations. C is wrong; the settings on both sides look the same."
                if bad else "Only the last stage applies the temperature. A and C agree."))


class SimpleModule:
    """Lets dataclass find the namespace the upstream code runs in."""

    def __init__(self, namespace):
        self.__dict__ = namespace


if __name__ == "__main__":
    main()
