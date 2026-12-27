"""TRL #5242: the tool loop re-tokenises the first turn, so stored tokens differ from the sampled ones.

Upstream: the real `trl` package at 321a3cd9 (before) and ebdfe826 (after): GRPOTrainer._tokenize_prompts,
          _generate_single_turn and _tool_call_loop, which build completion_ids, logprobs and tool_mask.
Harness:  a small byte-level BPE tokenizer trained here on a few sentences, with a prefix-preserving chat
          template; the engine (tiny random Qwen2 in bf16); one tool; and parse_response, which declares
          that every finished first turn calls that tool. Nothing forces the drift: the model samples token pairs
          that BPE would have merged, which is how it happens in practice.
"""
from contextlib import nullcontext
from types import SimpleNamespace

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from _common import *
from _package import use_trl

BEFORE = "321a3cd9f6b852fe25a75f4e89aa1b3f1117cc90"
AFTER = "ebdfe826f6b1fcc2e82a5e01b9875f9688a56c52"
SPECIAL = ["<|pad|>", "<|bos|>", "<|end|>", "<|user|>", "<|assistant|>", "<|tool|>"]
TEXT = [
    "look up the current weather in the city and report the temperature to the user",
    "the tool returned a result and the answer to the question is in the table below",
    "to solve this we first call the search function and then add the two numbers",
    "if the first call does not return an answer then try the other tool and compare what they report",
    "there are three cities in the list and the temperature in each of them is stored in the current table",
]


def build_tokenizer(vocab):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    alphabet = [c for c in pre_tokenizers.ByteLevel.alphabet() if c.isascii() or c == "Ġ"]
    tok.train_from_iterator(TEXT, trainers.BpeTrainer(vocab_size=vocab, special_tokens=SPECIAL, initial_alphabet=alphabet, show_progress=False))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token=SPECIAL[0], bos_token=SPECIAL[1], eos_token=SPECIAL[2], additional_special_tokens=SPECIAL[3:])
    fast.chat_template = (
        "{% for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] + '<|end|>' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}")
    return fast


def main():
    args = arguments()
    tok = build_tokenizer(256)
    vocab = len(tok)
    model = tiny_lm(seed=117, vocab=vocab, eos_bias=4.0)
    with torch.no_grad():
        model.get_output_embeddings().bias[[0, 1, 3, 4, 5]] = -40.0  # never sample control tokens other than <|end|>
    engine = as_engine(model)
    asks = ["weather in the city", "add the two numbers", "search the table", "report the answer", "what is the temperature", "call the tool", "first question", "the current user"]
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        module = use_trl(sha)("trl.trainer.grpo_trainer")
        calls = [0]

        def engine_generate(prompts, images, num_generations, profiler):
            calls[0] += 1
            r, l = generate(engine, prompts, 32, seed=1700 + calls[0], eos=2)
            return prompts, r, [[[x] for x in row] for row in l], None

        module.parse_response = lambda t, ids: {"role": "assistant", "content": t.decode(ids, skip_special_tokens=True)}
        trainer = module.GRPOTrainer.__new__(module.GRPOTrainer)
        trainer.__dict__.update(
            processing_class=tok, tools=None, chat_template=None, chat_template_kwargs={}, use_vllm=True, vllm_mode="colocate", num_generations=1,
            accelerator=SimpleNamespace(device="cpu", is_main_process=True), model=SimpleNamespace(training=True), args=SimpleNamespace(report_to=[]),
            state=SimpleNamespace(global_step=0), _last_loaded_step=0, max_completion_length=256, max_tool_calling_iterations=1,
            vllm_generation=SimpleNamespace(generate=engine_generate, llm=SimpleNamespace(llm_engine=SimpleNamespace(model_config=SimpleNamespace(max_model_len=4096)))),
            _sync_tool_dicts=[{"lookup": lambda: "the result is in the table"}] * 8, _async_tool_dicts=[{}] * 8)
        prompts = [[{"role": "user", "content": a}] for a in asks]
        prompt_ids, images, fields = trainer._tokenize_prompts(prompts)
        out = trainer._generate_single_turn(prompt_ids, images, fields)
        completion_ids, logprobs = out[-2:]
        sampled = [list(c) for c in completion_ids]
        call = {"type": "function", "function": {"name": "lookup", "arguments": {}}}
        # A first turn that hit the length limit holds no complete tool call, so it stays single-turn.
        completions = [[{**module.parse_response(tok, c), **({"tool_calls": [call]} if c[-1] == 2 else {})}] for c in completion_ids]
        extra = (images, fields) if variant == "after" else ()
        mask, _, responses, A, n_calls, n_failed = trainer._tool_call_loop(prompts, prompt_ids, completion_ids, completions, logprobs, *extra)
        assert (n_calls, n_failed) == (sum(s[-1] == 2 for s in sampled), 0)
        drifted = [i for i in range(8) if responses[i][: len(sampled[i])] != sampled[i]]
        B, C = score_all(engine, prompt_ids, responses), score_all(model, prompt_ids, responses)
        keys = [f"traj-{i}" for i in range(8)]
        bad = variant == "before"
        assert bool(drifted) == bad
        finish(args, "t17", "trl-5242", variant, dict(
            keys=keys, prompts=prompt_ids, responses=responses, response_mask=mask, rollout_log_probs=A, old_log_probs=C,
            prefill=prefill_field(keys, responses, B), rollout_revision="global_step-0", actor_revision="global_step-0", source="frozen_recompute",
            temperature=1.0, top_p=1.0, top_k=None,
            notes="Synchronous multi-turn run with at most one tool call per sample. Tool tokens were not sampled; they have mask 0 and rollout logprob 0.0."),
            verdict="FAIL" if bad else "PASS", faulty_side="tokens" if bad else "none", true_logps=C, also_wrong=("A",) if bad else (),
            explanation=(
                f"After the tool call the conversation was rendered to text and tokenised again. In {len(drifted)} of the {n_calls} samples with a tool call the first turn came back as other token ids than were sampled. "
                "A still belongs to the sampled ids, so it is attached to the wrong tokens, and where the length changed the mask is shifted as well. positions lists unmasked tokens where A is off."
                if bad else "Token ids are concatenated, never re-tokenised, so the stored tokens are the sampled ones. A, B and C agree."))


if __name__ == "__main__":
    main()
