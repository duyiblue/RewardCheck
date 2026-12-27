"""verl #213 / issue #212, https://github.com/verl-project/verl/pull/213 (fix 3140cc2, before 27484a7).

Upstream, run as is: vLLMRollout.generate_sequences, update_sampling_params, _pre_process_inputs, get_eos_mask,
pad_sequence_to_length, DataProto, and _post_process_outputs of verl's vLLM 0.6.3 wrapper. vLLM stops at every id in the
model's generation_config, but before the fix the mask was built from the tokenizer's single EOS id, so a response that
ended with another stop id kept mask 1 over all of its padding.
Harness: a tiny Qwen2 as the engine; the length of each response and the id it stops with are chosen by the script, the
logprobs are the model's. eos_token_id is passed the way each commit's worker passes it. rollout_log_probs are what
vLLM handed to generate_sequences; this early verl version did not keep them in its batch.
"""
from contextlib import contextmanager
from types import SimpleNamespace

from _common import *

FIX, BEFORE = "3140cc2f9f055f4761825a453de347db43dab304", "27484a7bbbfd585f7a2c45c24f097d54751d91ee"
PAD, EOS, STOPS = 2, 1, [1, 5]  # tokenizer pad, tokenizer EOS, eos_token_id of generation_config
R_LEN, PLAN = 40, [(18, 1), (23, 5), (40, None), (15, 5), (27, 1), (31, 5)]


def rollout(sha, engine, prompts, eos):
    import_verl(sha)
    from tensordict import TensorDict
    from torch.nn.utils.rnn import pad_sequence

    from verl import DataProto

    ns = {"torch": torch, "F": F, "contextmanager": contextmanager, "TensorDict": TensorDict, "DataProto": DataProto,
          "pad_sequence": pad_sequence}
    cut("verl", sha, "verl/utils/torch_functional.py", ["get_eos_mask", "pad_sequence_to_length"], ns)
    cut("verl", sha, "verl/workers/rollout/vllm_rollout/vllm_rollout.py",
        ["_pre_process_inputs", "vLLMRollout.generate_sequences", "vLLMRollout.update_sampling_params"], ns)
    cut("verl", sha, "verl/third_party/vllm/vllm_v_0_6_3/llm.py", ["LLM._post_process_outputs"], ns)
    seen = {}

    def vllm_generate(prompts, sampling_params, prompt_token_ids, use_tqdm):
        outs = []
        for i, (ids, (n, stop)) in enumerate(zip(prompt_token_ids, PLAN)):
            t, lp, _ = generate(engine, ids, n - (stop is not None), seed=1600 + i, banned=(0, 1, 2, 5))
            if stop is not None:
                lp, t = lp + score(engine, ids + t, [stop]), t + [stop]
            outs.append(SimpleNamespace(outputs=[SimpleNamespace(
                token_ids=t, logprobs=[{k: SimpleNamespace(logprob=v)} for k, v in zip(t, lp)])]))
        llm = SimpleNamespace(llm_engine=SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=PAD)))
        seen["out"] = ns["_post_process_outputs"](llm, outs)
        return seen["out"]

    me = SimpleNamespace(pad_token_id=PAD, sampling_params=SimpleNamespace(),
                         config=SimpleNamespace(free_cache_engine=False, response_length=R_LEN, n=1),
                         inference_engine=SimpleNamespace(generate=vllm_generate))
    me.update_sampling_params = lambda **kw: ns["update_sampling_params"](me, **kw)
    b = verl_batch(prompts, [[]] * len(prompts), max_response=1)
    P = b["prompts"].shape[1]
    ask = DataProto(batch=TensorDict({k: b[k][:, :P] for k in ("input_ids", "attention_mask", "position_ids")},
                                     len(prompts)), meta_info={"eos_token_id": eos, "pad_token_id": PAD})
    got = ns["generate_sequences"](me, ask).batch
    return got, ns["pad_sequence_to_length"](seen["out"][1], R_LEN, PAD), P


def main():
    model = tiny_hf(seed=161)
    engine = as_engine(model)
    prompts = make_prompts(161, [8, 11, 6, 9, 7, 10], 320, low=6)
    keys, recs, info = [f"uid-{i}" for i in range(6)], {}, {}
    for tag, sha, eos in (("before", BEFORE, EOS), ("after", FIX, STOPS)):
        b, a, P = rollout(sha, engine, prompts, eos)
        mask = b["attention_mask"][:, -R_LEN:]  # verl's response_mask at this commit
        with torch.no_grad():
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                           position_ids=b["position_ids"].clamp(min=0)).logits
        c = torch.log_softmax(logits[:, P - 1:-1], -1).gather(-1, b["responses"][..., None])[..., 0]
        recs[tag] = record(keys=keys, prompts=prompts, responses=b["responses"], response_mask=mask,
                           rollout_log_probs=a, old_log_probs=c,
                           notes="verl, vLLM 0.6.3 rollout. Rows are padded on the right to response_length 40 with pad "
                                 "token id 2. response_mask is attention_mask[:, -response_length:]. rollout_log_probs "
                                 "is the padded tensor vLLM returned. old_log_probs come from the actor's "
                                 "compute_log_prob before the update of this step. The server was not asked to "
                                 "re-score the saved tokens.")
        info[tag] = (a.tolist(), c.tolist(), mask.tolist())
    noise = gap(*info["after"])
    a, c, m = info["before"]
    assert info["after"][2] == [[int(j < n) for j in range(R_LEN)] for n, _ in PLAN]
    finish("f16", recs["before"], recs["after"],
           dict(catalogue_id="verl-213", side="mask", noise=noise, diff_before=gap(a, c, m), diff_after=noise,
                positions=[[k, j] for k, row, (n, _) in zip(keys, m, PLAN) for j in range(n, R_LEN) if row[j]]))


if __name__ == "__main__":
    main()
