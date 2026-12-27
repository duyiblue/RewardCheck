"""Shared harness for the case scripts.

Nothing in this file reproduces a bug. It does four things:
  1. loads upstream source text at an exact commit (`git show SHA:path`) and pulls out
     single functions, methods or statement blocks with `ast`, keeping upstream line numbers;
  2. builds a tiny, seeded, randomly initialised transformers model;
  3. samples from it with a KV cache (the "engine"), re-scores the saved tokens in one
     prefill pass (B) and re-scores them in a separate float32 forward (the true logprobs);
  4. writes the JSON input files and, separately, the ground-truth records.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import torch  # noqa: E402

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

WORK = Path(os.environ.get("PARITY_BUGS_WORK", Path(__file__).resolve().parents[1] / "work"))
CLONES = WORK / "clones"
SRC = WORK / "source" / "trainers"


# --------------------------------------------------------------------------- upstream source
def upstream(repo: str, sha: str, path: str) -> str:
    """Text of `path` at commit `sha`. Cached under work/source, never next to these scripts."""
    cached = SRC / repo / sha[:12] / path
    if not cached.exists():
        text = subprocess.run(
            ["git", "-c", "gc.auto=0", "-C", str(CLONES / repo), "show", f"{sha}:{path}"],
            check=True, capture_output=True, text=True,
        ).stdout
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(text)
    return cached.read_text()


def _find(tree: ast.AST, qualname: str) -> ast.AST:
    node = tree
    for part in qualname.split("."):
        for child in ast.walk(node) if node is tree else ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == part:
                node = child
                break
        else:
            raise KeyError(qualname)
    return node


def load_defs(repo, sha, path, names, namespace, *, strip_decorators=True):
    """Execute the named upstream functions/classes in `namespace` and return them.

    The bodies are the upstream syntax trees, unmodified. Decorators are dropped unless asked
    for (they are timers, tracing or torch.no_grad wrappers), and annotations are not evaluated.
    """
    tree = ast.parse(upstream(repo, sha, path))
    out = []
    for name in names:
        node = copy.deepcopy(_find(tree, name))
        if strip_decorators:
            for sub in ast.walk(node):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    sub.decorator_list = [
                        d for d in sub.decorator_list
                        if isinstance(d, ast.Name) and d.id in ("staticmethod", "classmethod", "property")
                    ]
        future = ast.parse("from __future__ import annotations").body
        module = ast.Module(body=[*future, node], type_ignores=[])
        exec(compile(module, f"{repo}@{sha[:10]}:{path}", "exec"), namespace)
        out.append(namespace[name.split(".")[-1]])
    return out


def load_block(repo, sha, path, start, end, args, namespace, name="block", returns=()):
    """Wrap the upstream statements that lie on lines start..end into a function.

    Used where upstream keeps the logic inline in a long training loop.
    """
    text = upstream(repo, sha, path)
    lines = text.splitlines()[start - 1 : end]
    indent = min(len(l) - len(l.lstrip()) for l in lines if l.strip())
    body = ["    " + l[indent:] if l.strip() else "" for l in lines]
    tail = [f"    return {', '.join(returns)}"] if returns else []
    src = "\n".join([f"def {name}({', '.join(args)}):", *body, *tail])
    exec(compile(src, f"{repo}@{sha[:10]}:{path}#L{start}-L{end}", "exec"), namespace)
    return namespace[name]


def line_of(repo, sha, path, needle, nth=0):
    """1-based line number of the nth line containing `needle`."""
    hits = [i for i, l in enumerate(upstream(repo, sha, path).splitlines(), 1) if needle in l]
    return hits[nth]


# --------------------------------------------------------------------------- tiny model
def tiny_lm(seed=0, vocab=256, hidden=64, layers=2, heads=4, kind="qwen2", body=3.0, head=18.0, eos_bias=0.0, **extra):
    """Randomly initialised causal LM in float32.

    `body` and `head` rescale the default init so that the logprobs spread over a realistic range
    (mean about -2.8, min about -9), depend strongly on the context, and move by about 0.01-0.02 on
    average when the same weights are run in bf16, which is what real engine/trainer pairs show.
    `eos_bias` raises the logit of the end token (id 2) so that responses end by themselves.
    """
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    transformers.logging.set_verbosity_error()
    cfg = dict(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden,
        num_hidden_layers=layers, num_attention_heads=heads, max_position_embeddings=2048,
        tie_word_embeddings=False, bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    if kind != "gpt2":
        cfg["num_key_value_heads"] = heads
    cfg.update(extra)
    attn = cfg.pop("attn_implementation", "eager")
    torch.manual_seed(seed)
    config = AutoConfig.for_model(kind, **cfg)
    model = AutoModelForCausalLM.from_config(config, attn_implementation=attn).float().eval()
    skip = ("embed", "lm_head", "wte", "wpe")
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2 and not any(k in name for k in skip):
                p.mul_(body)
        model.get_output_embeddings().weight.mul_(head)
        if eos_bias:
            old = model.get_output_embeddings()
            new = torch.nn.Linear(old.in_features, old.out_features, bias=True)
            new.weight.copy_(old.weight)
            new.bias.zero_()
            new.bias[2] = eos_bias
            model.set_output_embeddings(new)
    return model.eval()


def perturb(model, scale, seed):
    """A second set of weights: the same model after a small random update."""
    new = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in new.parameters():
            if p.dim() >= 2:
                p.add_(torch.randn(p.shape, generator=g) * p.std() * scale)
    return new


def as_engine(model, dtype=torch.bfloat16):
    """The rollout engine's copy: the same weights in bf16, as real engines load them."""
    return copy.deepcopy(model).to(dtype)


def random_prompts(n, vocab, seed, lo=5, hi=14, first=8):
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(lo, hi + 1, (n,), generator=g).tolist()
    return [torch.randint(first, vocab, (k,), generator=g).tolist() for k in lens]


def filter_logits(logits, temperature=1.0, top_k=None, top_p=None):
    """vLLM order: temperature, then top-k/top-p. Excluded tokens become -inf."""
    logits = logits / temperature
    if top_k is not None and top_k > 0:
        kth = logits.topk(top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, -math.inf)
    if top_p is not None and top_p < 1.0:
        srt, idx = logits.sort(dim=-1, descending=True)
        probs = srt.softmax(-1)
        drop = probs.cumsum(-1) - probs > top_p
        logits = logits.masked_fill(drop.scatter(-1, idx, drop), -math.inf)
    return logits


@torch.no_grad()
def generate(model, prompts, max_new, seed, temperature=1.0, top_k=None, top_p=None, eos=None,
             processed=False, stops=None, cache=None):
    """Sample one sequence at a time with a KV cache. Returns (responses, logprobs).

    processed=False records log_softmax(raw logits); True records the distribution that was
    actually sampled from. `stops` optionally fixes the response length of each sample.
    """
    from transformers import DynamicCache

    g = torch.Generator().manual_seed(seed)
    responses, logps = [], []
    for i, prompt in enumerate(prompts):
        past = DynamicCache(config=model.config)
        ids = torch.tensor([prompt])
        toks, lps = [], []
        limit = stops[i] if stops else max_new
        for _ in range(limit):
            out = model(input_ids=ids, past_key_values=past, use_cache=True)
            raw = out.logits[0, -1].float()
            shaped = filter_logits(raw, temperature, top_k, top_p)
            tok = int(torch.multinomial(shaped.softmax(-1), 1, generator=g))
            dist = shaped if processed else raw
            toks.append(tok)
            lps.append(float(dist.log_softmax(-1)[tok]))
            if eos is not None and tok == eos:
                break
            ids = torch.tensor([[tok]])
        responses.append(toks)
        logps.append(lps)
    return responses, logps


@torch.no_grad()
def score(model, prompt, response, temperature=1.0, top_k=None, top_p=None, **kwargs):
    """Logprob of each response token from one full forward over prompt+response."""
    ids = torch.tensor([list(prompt) + list(response)])
    logits = model(input_ids=ids, use_cache=False, **kwargs).logits[0].float()
    rows = logits[len(prompt) - 1 : len(prompt) - 1 + len(response)]
    rows = filter_logits(rows, temperature, top_k, top_p).log_softmax(-1)
    return rows[torch.arange(len(response)), torch.tensor(response)].tolist()


def score_all(model, prompts, responses, **kwargs):
    return [score(model, p, r, **kwargs) for p, r in zip(prompts, responses)]


def left_pad(rows, pad):
    width = max(map(len, rows))
    return [[pad] * (width - len(r)) + list(r) for r in rows], width


def right_pad(rows, pad):
    width = max(map(len, rows))
    return [list(r) + [pad] * (width - len(r)) for r in rows], width


def prefill_field(keys, responses, logps):
    return {k: [[float(lp), int(t)] for lp, t in zip(row, toks)] for k, toks, row in zip(keys, responses, logps)}


# --------------------------------------------------------------------------- output
FIELDS = ["id", "variant", "keys", "prompts", "responses", "response_mask", "rollout_log_probs",
          "old_log_probs", "prefill", "rollout_revision", "actor_revision", "source",
          "temperature", "top_p", "top_k", "routes", "notes"]


def _nested(x, fn):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        x = x.tolist()
    return [fn(v) if not isinstance(v, (list, tuple, torch.Tensor)) else _nested(v, fn) for v in x]


def arguments():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--truth", default=None, help="directory for the ground-truth records (never the input dir)")
    return ap.parse_args()


def finish(args, case_id, catalogue_id, variant, sample, verdict, faulty_side, explanation,
           true_logps, wrong=None, tol=0.25, also_wrong=()):
    """Check one sample set against the true logprobs, then write its input file and ground-truth record.

    `true_logps` are the harness's own float32 scores of the same tokens. Every recorded value on an
    unmasked token is compared with them BEFORE anything is written:
      PASS     A, B and C must all be within `tol`.
      FAIL     the faulty side must be off somewhere, and every other side must be within `tol`.
      UNKNOWN  no claim is made about the values.
    `wrong` lists [key, index] pairs. If it is None, it is the set of tokens where the faulty side is off.
    `also_wrong` names further sides that upstream computes with the same fault.
    """
    row = {k: sample.get(k) for k in FIELDS}
    row["id"], row["variant"] = case_id, variant
    n = len(row["keys"])
    row["prompts"] = _nested(row["prompts"], int)
    row["responses"] = _nested(row["responses"], int)
    row["response_mask"] = _nested(row["response_mask"], int)
    row["rollout_log_probs"] = _nested(row["rollout_log_probs"], float)
    row["old_log_probs"] = _nested(row["old_log_probs"], float)
    if row["routes"] is None:
        row.pop("routes")
    for f in ("prompts", "responses", "response_mask", "rollout_log_probs", "old_log_probs"):
        assert row[f] is None or len(row[f]) == n, f
    for i in range(n):
        want = len(row["responses"][i])
        for f in ("response_mask", "rollout_log_probs", "old_log_probs"):
            assert row[f] is None or len(row[f][i]) == want, (f, i, len(row[f][i]), want)
        assert set(row["response_mask"][i]) <= {0, 1}
    assert row["source"] in ("frozen_recompute", "live_forward", "bypass_copy", "unknown")

    A, C, M = row["rollout_log_probs"], row["old_log_probs"], row["response_mask"]
    B = [[pair[0] for pair in row["prefill"][k]] for k in row["keys"]] if row["prefill"] else None
    off = {}
    for side, rec in (("A", A), ("B", B), ("C", C)):
        if rec is not None:
            assert all(len(rec[i]) == len(true_logps[i]) == len(M[i]) for i in range(n)), side
            off[side] = [[k, t] for i, k in enumerate(row["keys"]) for t in range(len(M[i]))
                         if M[i][t] and not abs(rec[i][t] - true_logps[i][t]) <= tol]
    if verdict == "PASS":
        assert faulty_side == "none" and not wrong and not any(off.values()), (case_id, {k: len(v) for k, v in off.items()})
        wrong = []
    elif verdict == "FAIL":
        if wrong is None:
            wrong = off[faulty_side] if faulty_side in off else [w for tokens in off.values() for w in tokens]
        assert wrong, (case_id, "nothing is wrong")
        listed = {tuple(w) for w in wrong}
        for side, tokens in off.items():
            if side != faulty_side and side not in also_wrong:
                stray = [t for t in tokens if faulty_side in "ABC" or tuple(t) not in listed]
                assert not stray, (case_id, side, "is off as well", stray[:5])
    else:
        assert verdict == "UNKNOWN" and faulty_side == "none" and not wrong
        wrong = []

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{case_id}.{variant}.json").write_text(json.dumps(row, allow_nan=True) + "\n")
    other = C if C is not None else B
    gaps = [abs(x - y) for i in range(n) for x, y, m in zip(A[i], other[i], M[i]) if m] if other else []
    gaps = [g for g in gaps if not math.isnan(g)]
    record = {
        "id": case_id, "variant": variant, "expected_verdict": verdict, "positions": wrong,
        "faulty_side": faulty_side, "max_abs_diff": round(max(gaps), 6) if gaps else 0.0,
        "catalogue_id": catalogue_id, "explanation": explanation,
    }
    mean = sum(gaps) / len(gaps) if gaps else 0.0
    print(f"{case_id}.{variant:<6} {verdict:<7} side={faulty_side:<6} samples={n} masked_tokens={sum(map(sum, M))} "
          f"max|A-C|={record['max_abs_diff']:.4f} mean={mean:.4f} wrong={len(wrong)} off={ {k: len(v) for k, v in off.items()} }")
    if args.truth:
        d = Path(args.truth)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{case_id}.{variant}.json").write_text(json.dumps(record) + "\n")
    return record
