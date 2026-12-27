"""Shared harness for the engine cases. Nothing in this file is upstream code.

It does four jobs:
  1. fetch upstream source at an exact commit (cached under work/source),
  2. import those files as real modules, replacing every import that is not on the
     case's allow-list by a stub that RAISES if the executed path ever uses it,
  3. build tiny randomly initialised transformers models and score tokens with an
     independent full forward pass (the "C" reference),
  4. write the before/after JSON files.
"""
from __future__ import annotations

import abc
import ast
import importlib.abc
import importlib.machinery
import importlib.util
import json
import logging
import math
import os
import subprocess
import sys
import types
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("PARITY_BUGS_WORK", os.path.join(os.path.dirname(HERE), "work"))
CACHE = os.path.join(WORK, "source", "engines")

REPOS = {  # the clone, and the folder its package starts in
    "sglang": (os.path.join(WORK, "clones", "sglang"), "python/"),
    "vllm": (os.path.join(WORK, "clones", "vllm"), ""),
}

# --------------------------------------------------------------------------- source


def _git(repo, *args):
    env = dict(os.environ, GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="gc.auto", GIT_CONFIG_VALUE_0="0")
    return subprocess.run(["git", "-C", REPOS[repo][0], *args], capture_output=True, env=env)


def source(repo, sha, path):
    """Text of `path` at commit `sha` (`git show sha:path`), cached on disk."""
    cached = os.path.join(CACHE, repo, sha, path)
    if not os.path.exists(cached):
        out = _git(repo, "show", f"{sha}:{path}")
        if out.returncode != 0:
            raise FileNotFoundError(f"{repo}@{sha[:10]}:{path}")
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        tmp = f"{cached}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(out.stdout)
        os.replace(tmp, cached)
    with open(cached, encoding="utf-8") as f:
        return f.read()


# --------------------------------------------------------------------------- stubs


class StubUsed(RuntimeError):
    """An upstream code path reached something the harness did not provide."""


_importing = 0


class _StubMeta(abc.ABCMeta):
    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if "_stub_name" not in cls.__dict__:  # a real upstream class deriving from a stub
            raise AttributeError(f"{cls.__name__}.{name}")
        child = make_stub(f"{cls._stub_name}.{name}")
        type.__setattr__(cls, name, child)
        return child

    def __call__(cls, *args, **kwargs):
        if "_stub_name" not in cls.__dict__:
            return super().__call__(*args, **kwargs)
        if _importing:  # decorators and module level constants while a file is imported
            if len(args) == 1 and not kwargs and callable(args[0]) and not _is_stub(args[0]):
                return args[0]
            return make_stub(f"{cls._stub_name}()")
        raise StubUsed(cls._stub_name)

    def __eq__(cls, other):
        if cls is other:
            return True
        if _importing or "_stub_name" not in cls.__dict__:
            return False
        raise StubUsed(f"{cls._stub_name} == ...")

    __hash__ = abc.ABCMeta.__hash__

    def __bool__(cls):
        if _importing or "_stub_name" not in cls.__dict__:
            return True
        raise StubUsed(f"bool({cls._stub_name})")

    def __iter__(cls):
        raise StubUsed(f"iter({cls._stub_name})")


def _is_stub(obj):
    return isinstance(obj, _StubMeta) and "_stub_name" in obj.__dict__


def make_stub(name):
    return _StubMeta(name.rsplit(".", 1)[-1].replace("()", "_value"), (), {"_stub_name": name})


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        value = make_stub(f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


class Quiet:
    """Stand-in for metrics / timing recorders only: every method is a no-op."""

    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


# --------------------------------------------------------------------------- loader


class Upstream(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """`with Upstream("vllm", sha, real=[...]) as up: mod = up.load("vllm.v1.outputs")`

    real:  dotted module names executed from the upstream commit, unmodified.
    fakes: {module: {name: object}} harness objects placed inside a stub module.
    stubs: extra top level packages (third party, not installed here) to stub.
    """

    def __init__(self, repo, sha, real=(), fakes=None, stubs=()):
        self.repo, self.sha = repo, sha
        self.real = set(real)
        self.fakes = fakes or {}
        self.stub_roots = {repo, *stubs}
        self.loaded = []

    # context management: modules of one commit never leak into the other commit
    def __enter__(self):
        self.hidden = self._purge()
        sys.meta_path.insert(0, self)
        return self

    def __exit__(self, *exc):
        sys.meta_path.remove(self)
        self._purge()
        sys.modules.update(self.hidden)  # an installed package that a stub stood in for
        return False

    def _purge(self):
        return {name: sys.modules.pop(name) for name in list(sys.modules) if name.split(".")[0] in self.stub_roots}

    def _path(self, name):
        base = REPOS[self.repo][1] + name.replace(".", "/")
        for cand in (base + ".py", base + "/__init__.py"):
            try:
                return cand, source(self.repo, self.sha, cand)
            except FileNotFoundError:
                continue
        raise FileNotFoundError(f"{name} does not exist at {self.sha[:10]}")

    # finder
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] not in self.stub_roots:
            return None
        package = fullname not in self.real or self._path(fullname)[0].endswith("/__init__.py")
        return importlib.machinery.ModuleSpec(fullname, self, is_package=package)

    # loader
    def create_module(self, spec):
        if spec.name in self.real:
            return types.ModuleType(spec.name)
        mod = _StubModule(spec.name)
        for key, value in self.fakes.get(spec.name, {}).items():
            setattr(mod, key, value)
        return mod

    def exec_module(self, module):
        global _importing
        name = module.__name__
        if name not in self.real:
            module.__path__ = []
            return
        path, text = self._path(name)
        module.__file__ = os.path.join(CACHE, self.repo, self.sha, path)
        code = compile(text, module.__file__, "exec")
        _importing += 1
        try:
            exec(code, module.__dict__)
        finally:
            _importing -= 1
        self.loaded.append(path)

    def load(self, name):
        self.real.add(name)
        return importlib.import_module(name)

    def extract(self, path, names, namespace):
        """exec selected top level definitions, or `Class.method`s, of an upstream file.

        Used for files whose module level needs a GPU. Bodies are not modified. A
        `Class.method` becomes a plain function `method` in the namespace.
        """
        return extract(source(self.repo, self.sha, path), names, namespace, f"{self.repo}@{self.sha[:10]}:{path}")


def extract(text, names, namespace, filename="<upstream>"):
    tree = ast.parse(text)
    wanted, body = set(names), []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in wanted:
                body.append(node)
                wanted.discard(node.name)
            elif isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and f"{node.name}.{sub.name}" in wanted:
                        body.append(sub)
                        wanted.discard(f"{node.name}.{sub.name}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id in wanted:
                    body.append(node)
                    wanted.discard(t.id)
    if wanted:
        raise KeyError(f"not found in {filename}: {sorted(wanted)}")
    future = ast.parse("from __future__ import annotations").body
    module = ast.Module(body=future + body, type_ignores=[])
    exec(compile(module, filename, "exec"), namespace)
    return namespace


def extract_statements(text, func, predicate, filename="<upstream>"):
    """Compile only the statements of `func` (or `Class.method`) selected by `predicate`.

    For bookkeeping that upstream keeps inline in a very long GPU function. Returns a
    code object; the statements run unmodified in the caller supplied namespace.
    """
    tree = ast.parse(text)
    node = None
    parts = func.split(".")
    scope = tree.body
    for part in parts:
        node = next(n for n in scope if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == part)
        scope = node.body
    picked = [n for n in ast.walk(node) if isinstance(n, ast.stmt) and predicate(n, ast.get_source_segment(text, n) or "")]
    if not picked:
        raise KeyError(f"no statement matched in {func}")
    module = ast.Module(body=picked, type_ignores=[])
    return compile(module, filename, "exec")


# --------------------------------------------------------------------------- models


def seed_everything(seed):
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def tiny_model(kind="qwen3", seed=0, vocab=512, hidden=64, layers=2, logit_std=4.0, attn="sdpa", dtype=None, **over):
    """Small randomly initialised causal LM from transformers.

    The LM head is scaled so that the next token distribution is about as peaked as
    a real model's; with the default init every logprob would sit near -log(vocab).
    """
    import torch
    import transformers

    common = dict(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden * 2, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4, max_position_embeddings=1024,
        tie_word_embeddings=False, bos_token_id=None, eos_token_id=None, pad_token_id=None,
        attn_implementation=attn,
    )
    if kind == "qwen3":
        cfg = transformers.Qwen3Config(**{**common, **over})
        cls = transformers.Qwen3ForCausalLM
    elif kind == "qwen3_moe":
        common.update(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=hidden, decoder_sparse_step=1,
                      norm_topk_prob=True, output_router_logits=False)
        cfg = transformers.Qwen3MoeConfig(**{**common, **over})
        cls = transformers.Qwen3MoeForCausalLM
    elif kind == "glm4_moe":
        common.update(n_routed_experts=8, num_experts_per_tok=2, moe_intermediate_size=hidden, n_shared_experts=1,
                      first_k_dense_replace=0, n_group=1, topk_group=1, norm_topk_prob=True, routed_scaling_factor=1.0)
        cfg = transformers.Glm4MoeConfig(**{**common, **over})
        cls = transformers.Glm4MoeForCausalLM
    else:
        raise ValueError(kind)
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    model = cls(cfg).eval()
    with torch.no_grad():
        head = model.get_output_embeddings().weight
        head.copy_(torch.randn_like(head) * (logit_std / math.sqrt(hidden)))
    torch.random.set_rng_state(state)
    if dtype is not None:
        model = model.to(dtype)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def engine_and_trainer(kind="qwen3", seed=0, engine_dtype="bf16", **over):
    """The same bf16 checkpoint loaded twice, as an RL job does.

    engine:  bf16 weights, eager attention, used with a KV cache (A) or one prefill (B)
    trainer: the same values in float32, SDPA attention, full forward pass (C)
    """
    import copy

    import torch

    base = tiny_model(kind, seed, **over).to(torch.bfloat16)
    trainer = copy.deepcopy(base).float()
    engine = copy.deepcopy(base if engine_dtype == "bf16" else trainer)
    engine.set_attn_implementation("eager")
    return engine, trainer


def train(model, steps, lr, seed):
    """A new policy version: Adam on next-token loss over random sequences, saved as bf16."""
    import copy

    import torch

    model = copy.deepcopy(model).float()
    params = [p.requires_grad_(True) for p in model.parameters()]
    opt, gen = torch.optim.Adam(params, lr=lr), generator(seed)
    for _ in range(steps):
        ids = torch.randint(8, model.config.vocab_size, (4, 24), generator=gen)
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    for p in params:
        p.requires_grad_(False)
    return model.to(torch.bfloat16)


def rollout(engine, prompts, lengths, gen, temperature=1.0):
    """Sample responses token by token. Returns tokens, their logprobs at T=1 and the logits."""
    import torch

    responses, logprobs, logits = [], [], []
    for prompt, n in zip(prompts, lengths):
        dec, toks, lps, rows = Decoder(engine, prompt), [], [], []
        for t in range(n):
            row = dec.logits
            tok = sample(row, gen, temperature)
            toks.append(tok)
            rows.append(row)
            lps.append(float(torch.log_softmax(row, -1)[tok]))
            if t + 1 < n:
                dec.step(tok)
        responses.append(toks)
        logprobs.append(lps)
        logits.append(torch.stack(rows))
    return responses, logprobs, logits


def prefill_scores(engine, prompt, response):
    """B for cases whose fault is elsewhere: one engine prefill pass over prompt+response."""
    import torch

    lp = torch.log_softmax(full_logits(engine, list(prompt) + list(response)), -1)
    p = len(prompt)
    return [(float(lp[p - 1 + t, tok]), int(tok)) for t, tok in enumerate(response)]


def random_prompts(rng, n, vocab, lo=5, hi=12, reserve=8):
    return [[int(x) for x in rng.integers(reserve, vocab, size=int(rng.integers(lo, hi + 1)))] for _ in range(n)]


def reference_logprobs(model, prompt, response, temperature=1.0):
    """C: full forward pass over prompt+response, no KV cache, float32 log_softmax."""
    import torch

    ids = torch.tensor([list(prompt) + list(response)])
    logits = model(input_ids=ids, use_cache=False).logits[0].float() / temperature
    lp = torch.log_softmax(logits, dim=-1)
    p = len(prompt)
    return [float(lp[p - 1 + t, tok]) for t, tok in enumerate(response)]


def full_logits(model, ids):
    """Logits at every position of one sequence in a single prefill pass (float32)."""
    import torch

    return model(input_ids=torch.tensor([list(ids)]), use_cache=False).logits[0].float()


class Decoder:
    """KV cached incremental decoding of one sequence, the engine side of the model."""

    def __init__(self, model, prompt):
        import torch

        self.model = model
        out = model(input_ids=torch.tensor([list(prompt)]), use_cache=True)
        self.cache, self.logits = out.past_key_values, out.logits[0, -1].float()

    def step(self, token):
        """Feed one or several tokens, return the float32 logits after each of them."""
        import torch

        toks = [token] if isinstance(token, int) else list(token)
        out = self.model(input_ids=torch.tensor([toks]), past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        rows = out.logits[0].float()
        self.logits = rows[-1]
        return rows


def sample(logits, generator, temperature=1.0):
    import torch

    probs = torch.softmax(logits.float() / temperature, dim=-1)
    return int(torch.multinomial(probs, 1, generator=generator))


def generator(seed):
    import torch

    g = torch.Generator()
    g.manual_seed(seed)
    return g


# --------------------------------------------------------------------------- output


def write_case(outdir, cid, variant, *, keys, prompts, responses, A, C, B=None, response_mask=None,
               rollout_revision=None, actor_revision=None, source="frozen_recompute", temperature=1.0,
               top_p=1.0, top_k=-1, routes=None, notes="", truth=None):
    def num(x):
        return None if x is None else float(x)

    data = {
        "id": cid,
        "variant": variant,
        "keys": list(keys),
        "prompts": [[int(t) for t in p] for p in prompts],
        "responses": [[int(t) for t in r] for r in responses],
        "response_mask": response_mask or [[1] * len(r) for r in responses],
        "rollout_log_probs": [[num(x) for x in row] for row in A],
        "old_log_probs": None if C is None else [[num(x) for x in row] for row in C],
        "prefill": None if B is None else {k: [[num(lp), int(t)] for lp, t in rows] for k, rows in B.items()},
        "rollout_revision": rollout_revision,
        "actor_revision": actor_revision,
        "source": source,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "notes": notes,
    }
    if routes is not None:
        data["routes"] = routes
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"{cid}.{variant}.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    if truth is not None:  # goes to stdout only, never into the sealed input file
        print("TRUTH " + json.dumps({"id": cid, "variant": variant, **truth}))
    return data


def gaps(xs, ys):
    """|x-y| over the positions both rows hold with finite values."""
    out = []
    for x, y in zip(xs, ys):
        if x is None or y is None or not math.isfinite(x) or not math.isfinite(y):
            out.append(None)
        else:
            out.append(abs(x - y))
    return out


def max_gap(rows_x, rows_y):
    vals = [g for x, y in zip(rows_x, rows_y) for g in gaps(x, y) if g is not None]
    return max(vals) if vals else 0.0


def outdir_from_argv():
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: python {sys.argv[0]} OUTDIR")
    logging.disable(logging.CRITICAL)
    return sys.argv[1]
