"""NeMo RL #4610: at each turn boundary the trainer replays a placeholder instead of the engine's experts.

Upstream: pad_and_align_routed_expert_indices (models/generation/vllm/utils.py), _delta_align_routed_experts
          (vllm_worker_async.py), the whole route_plan.py, route_assembly.py and routed_experts_codec.py, at 67fc59b2
          (before) and fe1d97ce (after), and NeMo Gym's staging/digest.py and staging/routes.py at 17abf2dd, the
          submodule commit both versions pin. Together they turn the engine's per-call routes into the routes the
          trainer replays.
Harness:  the engine (tiny random Qwen3-MoE in bf16 that records its top-k expert ids and, like vLLM, has none
          for the last sampled token of a call), the 3-turn conversations, the calls that connect the upstream
          functions (as the fix's own test does), and the trainer's replay (float32, given expert ids, the
          router's own choice where the id is -1).
"""
import types

from transformers import AutoConfig, AutoModelForCausalLM

from _common import *
from _package import use_nemo

GYM = "17abf2ddc76f74e40d0ba5a15b0401710a46db26"
BEFORE = "67fc59b2ccc6db48dc873eefa86d64506ca38126"
AFTER = "fe1d97ce2b82c2c443a44634b44a894dcf98f568"
LAYERS, EXPERTS, TOPK = 3, 8, 2


def build():
    config = AutoConfig.for_model(
        "qwen3_moe", vocab_size=256, hidden_size=64, intermediate_size=128, moe_intermediate_size=64, num_hidden_layers=LAYERS, num_attention_heads=4,
        num_key_value_heads=4, head_dim=16, num_experts=EXPERTS, num_experts_per_tok=TOPK, norm_topk_prob=True, tie_word_embeddings=False,
        bos_token_id=1, eos_token_id=2, pad_token_id=0)
    torch.manual_seed(119)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").float().eval()
    with torch.no_grad():
        for name, p in model.model.named_parameters():
            if p.ndim > 1:
                p.mul_(4.0)
        model.lm_head.weight.mul_(18.0)
    return model


class Routes:
    """Records the experts each token used, or replays given ones (-1 = let the router choose)."""

    def __init__(self, model, replay=None):
        self.model, self.replay, self.seen = model, replay, []

    def __enter__(self):
        gates = [layer.mlp.gate for layer in self.model.model.layers]
        for index, gate in enumerate(gates):
            def forward(hidden, gate=gate, index=index):
                logits, scores, chosen = type(gate).forward(gate, hidden)
                if self.replay is not None:
                    given = torch.tensor([row[index] for row in self.replay])
                    given = torch.where(given < 0, chosen, given)
                    scores = logits.float().softmax(-1).gather(-1, given)
                    scores, chosen = (scores / scores.sum(-1, keepdim=True)).to(logits.dtype), given
                self.seen.append(chosen.tolist())
                return logits, scores, chosen
            gate.forward = forward
        return self

    def __exit__(self, *_):
        for layer in self.model.model.layers:
            del layer.mlp.gate.forward

    def rows(self):
        """[token][layer][k] over everything seen, in order."""
        out = []
        for i in range(0, len(self.seen), LAYERS):
            out += [list(layers) for layers in zip(*self.seen[i : i + LAYERS])]
        return out


def load_upstream(sha):
    load = use_nemo(sha, GYM)
    up = types.SimpleNamespace(plan=load("nemo_rl.experience.route_plan"), assembly=load("nemo_rl.experience.route_assembly"), codec=load("nemo_rl.utils.routed_experts_codec"),
                               vllm=load("nemo_rl.models.generation.vllm.utils"), digest=load("nemo_gym.token_id_capture.staging.digest"))
    ns = dict(torch=torch, LOGGER=SimpleLogger(), boundary_route_rows=getattr(up.assembly, "boundary_route_rows", None))
    up.delta_align, = load_defs("nemorl", sha, "nemo_rl/models/generation/vllm/vllm_worker_async.py", ["VllmAsyncGenerationWorkerImpl._delta_align_routed_experts"], ns)
    return up


class SimpleLogger:
    def warning(self, message, *a):
        raise AssertionError(message % a)  # upstream only warns and drops the routes; that must not happen here


def assemble(up, calls):
    """The path of one conversation's routes through upstream code. calls = [(engine routes, prev_len, prompt_len, total_len)]"""
    spans, fragments = [], {}
    for index, (routes, prev_len, prompt_len, total) in enumerate(calls):
        assert len(routes) == total - 1  # nothing for the last sampled token
        prompt_part, sampled_part = torch.tensor(routes[:prompt_len]), torch.tensor(routes[prompt_len:]).reshape(-1, LAYERS, TOPK)
        full = up.vllm.pad_and_align_routed_expert_indices(
            types.SimpleNamespace(prompt_routed_experts=prompt_part), types.SimpleNamespace(routed_experts=sampled_part),
            valid_length=total, padded_length=total, device=torch.device("cpu"))
        payload = {"choices": [{"message": {"routed_experts": up.codec.encode_routed_experts(full)}}]}
        up.delta_align(payload, prev_len=prev_len, prompt_len=prompt_len, generated_len=total - prompt_len)
        staged = up.codec.decode_routed_experts(payload["choices"][0]["message"]["routed_experts"], torch.int16)
        digest = up.digest.compute_extras_digest({"routed_experts": up.codec.encode_routed_experts(staged)})
        extra = {"boundary_rows": up.assembly.boundary_route_rows(prev_len)} if hasattr(up.assembly, "boundary_route_rows") else {}
        spans.append(up.plan.RouteSpan(f"call{index}", carry_len=prompt_len - prev_len, generation_len=total - prompt_len, staged_route_len=len(staged),
                                       extras_digest_version=up.digest.EXTRAS_DIGEST_VERSION, extras_digest=digest, **extra))
        fragments[f"call{index}"] = up.assembly.RouteFragment(staged, up.assembly.ROUTE_ENCODING_ENVELOPE, b"null")
    plan = up.plan.RouteAssemblyPlan(schema_version=up.plan.ROUTE_PLAN_SCHEMA_VERSION, staging_partition="staging", spans=tuple(spans),
                                     cleanup_staging_keys=tuple(fragments), expected_token_length=calls[-1][3])
    routed, reason = up.assembly.execute_route_plan(plan, fragments, dims=(LAYERS, TOPK), canonical_len=calls[-1][3])
    assert reason is None, reason
    return routed.tolist()


def main():
    args = arguments()
    model = build()
    engine = as_engine(model)
    n = 8
    firsts = random_prompts(n, 256, seed=120)
    tools = [random_prompts(n, 256, seed=121 + k, lo=3, hi=7) for k in range(2)]
    lengths = torch.randint(6, 15, (n, 3), generator=torch.Generator().manual_seed(19)).tolist()
    prompts, responses, masks, A, calls = [], [], [], [], []
    for i in range(n):
        tokens, mask, lps, record = list(firsts[i]), [], [], []
        for turn in range(3):
            prev = 0 if turn == 0 else len(tokens)
            if turn:
                tokens, mask, lps = tokens + tools[turn - 1][i], mask + [0] * len(tools[turn - 1][i]), lps + [0.0] * len(tools[turn - 1][i])
            start = len(tokens)
            with Routes(engine) as log:
                (new,), (lp,) = generate(engine, [tokens], lengths[i][turn], seed=1900 + 10 * i + turn)
            tokens, mask, lps = tokens + new, mask + [1] * len(new), lps + lp
            record.append((log.rows(), prev, start, len(tokens)))
        p = len(firsts[i])
        prompts.append(tokens[:p]); responses.append(tokens[p:]); masks.append(mask); A.append(lps); calls.append(record)
    B = score_all(engine, prompts, responses)
    # The engine's real routes: the last call routed every token but the final one.
    real = [record[-1][0] + [[[-1] * TOPK] * LAYERS] for record in calls]
    truth = []
    for i in range(n):
        with Routes(model, real[i]):
            truth.append(score(model, prompts[i], responses[i]))
    for variant, sha in (("before", BEFORE), ("after", AFTER)):
        up = load_upstream(sha)
        routes = [assemble(up, record) for record in calls]
        C = []
        for i in range(n):
            with Routes(model, routes[i]):
                C.append(score(model, prompts[i], responses[i]))
        changed = sum(r != t for a, b in zip(routes, real) for r, t in zip(a[:-1], b[:-1]))
        keys = [f"conv{i}" for i in range(n)]
        bad = variant == "before"
        assert bool(changed) == bad
        finish(args, "t19", "nemorl-4610", variant, dict(
            keys=keys, prompts=prompts, responses=responses, response_mask=masks, rollout_log_probs=A, old_log_probs=C, prefill=prefill_field(keys, responses, B),
            rollout_revision="step-3", actor_revision="step-3", source="frozen_recompute", temperature=1.0, top_p=1.0, top_k=None, routes=routes,
            notes="Synchronous multi-turn run of a mixture-of-experts model with router replay. routes[sample][token of prompt+response][layer] lists the expert ids the trainer replays; -1 means that no route was recorded and the trainer's router chooses. Tool tokens have mask 0 and rollout logprob 0.0."),
            verdict="FAIL" if bad else "PASS", faulty_side="C" if bad else "none", true_logps=truth,
            explanation=(
                f"vLLM records no route for the last token of a call. That row was filled with experts 0 and 1 and kept when the next turn was appended, although the next call had routed the token. "
                f"The trainer therefore replays wrong experts on {changed} turn-boundary tokens (the last token of turns 1 and 2). C is off on later tokens, which attend to them. positions lists unmasked tokens where C is more than 0.25 off."
                if bad else "The next call's route replaces the boundary row and the final token stays -1. The trainer replays exactly the experts the engine used."))


if __name__ == "__main__":
    main()
