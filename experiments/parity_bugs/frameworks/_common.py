"""Shared harness. Nothing in this file is upstream code.

It does four things:
  * reads upstream source at a commit (`git show` in the clone, then cached under work/source),
    and can cut single functions/classes out of it with `ast`;
  * builds tiny randomly initialised language models, which supply the true logprobs;
  * plays the rollout engine (sampling one token at a time in bfloat16) and a plain fp32 reference;
  * writes the before/after JSON files, plus a facts file when CASE_FACTS_DIR is set.
"""
import __future__

import ast
import copy
import importlib
import json
import math
import os
import subprocess
import sys
import types

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("PARITY_BUGS_WORK", os.path.join(os.path.dirname(HERE), "work"))
UPSTREAM = os.path.join(WORK, "source", "frameworks")
CLONES = {name: os.path.join(WORK, "clones", name) for name in ("verl", "slime", "miles", "vllm")}
MCORE = os.path.join(WORK, "extra")  # megatron-core, kept off the path of the other cases

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(1)


# ---------------------------------------------------------------- upstream source
def read(repo, sha, path):
    """Text of `path` at `sha`. The first call saves a copy under work/source."""
    dst = os.path.join(UPSTREAM, repo, sha[:10], path)
    if not os.path.exists(dst):
        env = dict(os.environ, GIT_CONFIG_COUNT="2", GIT_CONFIG_KEY_0="gc.auto", GIT_CONFIG_VALUE_0="0",
                   GIT_CONFIG_KEY_1="maintenance.auto", GIT_CONFIG_VALUE_1="false")
        out = subprocess.run(["git", "-C", CLONES[repo], "show", f"{sha}:{path}"], env=env, check=True,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(out)
    with open(dst, encoding="utf-8") as f:
        return f.read()


def cut(repo, sha, path, names, ns):
    """Compile only the named top-level defs / assignments of an upstream file into `ns`.

    "Class.method" compiles that method as a plain function called `method`.
    """
    tree = ast.parse(read(repo, sha, path))
    wanted, body, found = list(names), [], set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in wanted:
                body.append(node)
                found.add(node.name)
            if isinstance(node, ast.ClassDef):
                for sub in node.body:
                    full = f"{node.name}.{getattr(sub, 'name', '')}"
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and full in wanted:
                        body.append(sub)
                        found.add(full)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id in wanted:
                    body.append(node)
                    found.add(t.id)
    missing = set(wanted) - found
    if missing:
        raise KeyError(f"{path}@{sha[:10]}: {sorted(missing)} not found")
    mod = ast.Module(body=body, type_ignores=[])
    # `annotations` keeps type hints as strings, so their names need not exist here
    code = compile(mod, f"<{repo}@{sha[:10]}:{path}>", "exec", dont_inherit=True,
                   flags=__future__.annotations.compiler_flag)
    exec(code, ns)
    return ns


def module_from(repo, sha, path, name, extra=None):
    """Execute a whole upstream file as module `name` (its imports must resolve or be stubbed first)."""
    mod = types.ModuleType(name)
    mod.__file__ = os.path.join(UPSTREAM, repo, sha[:10], path)
    mod.__dict__.update(extra or {})
    src = read(repo, sha, path)
    old = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        exec(compile(src, f"<{repo}@{sha[:10]}:{path}>", "exec", dont_inherit=True), mod.__dict__)
    except BaseException:
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old
        raise
    return mod


def stub(name, **attrs):
    """Register an empty module (and its parents) in sys.modules."""
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        full = ".".join(parts[:i])
        if full not in sys.modules:
            m = types.ModuleType(full)
            m.__path__ = []
            sys.modules[full] = m
            if i > 1:
                setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], m)
    m = sys.modules[name]
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


class _Missing(types.ModuleType):
    """Placeholder for a third-party package that is not installed and not used by the code under test."""
    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = type(name, (), {"__init__": lambda self, *a, **k: None})
        setattr(self, name, value)
        return value


class _MissingFinder:
    def __init__(self, names):
        self.names = set(names)

    def find_spec(self, name, path=None, target=None):
        import importlib.machinery
        if name.split(".")[0] in self.names:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return _Missing(spec.name)

    def exec_module(self, module):
        pass


def allow_missing(*names):
    """Imports of these packages succeed with placeholders if the real package is absent."""
    sys.meta_path.append(_MissingFinder(names))


def checkout(repo, sha, *subdirs):
    """Export `subdirs` of a commit under ../upstream (once) and put that tree first on sys.path."""
    dst = os.path.join(UPSTREAM, repo, sha[:10])
    for sub in subdirs:
        if not os.path.isdir(os.path.join(dst, sub)):
            os.makedirs(dst, exist_ok=True)
            env = dict(os.environ, GIT_CONFIG_COUNT="2", GIT_CONFIG_KEY_0="gc.auto", GIT_CONFIG_VALUE_0="0",
                       GIT_CONFIG_KEY_1="maintenance.auto", GIT_CONFIG_VALUE_1="false")
            tar = subprocess.run(["git", "-C", CLONES[repo], "archive", sha, sub], env=env, check=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
            subprocess.run(["tar", "-x", "-C", dst], input=tar, check=True)
    if dst in sys.path:
        sys.path.remove(dst)
    sys.path.insert(0, dst)
    return dst


def isolated(fn, *args):
    """Run fn(*args) in a forked child and return its (picklable) result, so that patches do not leak."""
    import multiprocessing as mp
    import traceback

    ctx = mp.get_context("fork")
    rx, tx = ctx.Pipe(False)

    def run():
        try:
            tx.send((True, fn(*args)))
        except BaseException:
            tx.send((False, traceback.format_exc()))

    p = ctx.Process(target=run)
    p.start()
    tx.close()
    try:
        ok, value = rx.recv()
    except EOFError:
        ok, value = False, "child died"
    p.join()
    if not ok:
        raise RuntimeError(value)
    return value


def drop_modules(prefix):
    for k in [k for k in sys.modules if k == prefix or k.startswith(prefix + ".")]:
        del sys.modules[k]


def cpu_as_cuda():
    """Let upstream code that asks for "the current CUDA device" run on CPU."""
    torch.cuda.current_device = lambda: "cpu"
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.cuda.synchronize = lambda *a, **k: None
    torch.cuda.empty_cache = lambda *a, **k: None
    torch.cuda.ipc_collect = lambda *a, **k: None
    torch.cuda.mem_get_info = lambda *a, **k: (0, 1)
    torch.cuda.memory_allocated = torch.cuda.memory_reserved = lambda *a, **k: 0
    torch.cpu.empty_cache = lambda *a, **k: None  # verl resolves its device module to torch.cpu here
    if not hasattr(torch.jit, "script"):  # removed in the torch build used here; megatron-core still asks for it
        torch.jit.script = lambda f=None, *a, **k: f
    real_empty_like = torch.empty_like

    def empty_like(t, *a, pin_memory=False, **k):
        return real_empty_like(t, *a, **k)

    torch.empty_like = empty_like


# ---------------------------------------------------------------- tiny models
def tiny_hf(seed=0, vocab=320, hidden=64, layers=2, heads=4, spread=2.6, **kw):
    """A random Qwen2 whose lm_head is scaled so that logits have a realistic spread (std ~ `spread`)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=heads // 2, max_position_embeddings=1024,
                      tie_word_embeddings=False, initializer_range=0.12, bos_token_id=0, eos_token_id=1,
                      pad_token_id=2, **kw)
    cfg._attn_implementation = "eager"
    cfg.use_cache = False  # with a cache, transformers does not split packed rows by position ids
    model = Qwen2ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        ids = torch.randint(3, vocab, (4, 32))
        std = model(input_ids=ids).logits.std()
        model.lm_head.weight.mul_(spread / std)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


class TinyMoE(nn.Module):
    """Small causal MoE LM in plain torch with a pluggable top-k in every router.

    `topk` takes (scores [tokens, experts], k) and returns (weights, ids). `token_order` says how a [B, S] batch is
    flattened before it reaches the router: "BS" (row by row) or "SB" (position by position, what Megatron-Core
    does, because its hidden states are [S, B, H]). `dense` lists layer indices that have no router.
    """

    def __init__(self, seed=0, vocab=320, hidden=48, layers=4, heads=4, experts=16, k=4, dense=(), spread=2.6):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        def P(*shape, std=1.0):
            return nn.Parameter(torch.randn(*shape, generator=g) * std, requires_grad=False)

        self.vocab, self.h, self.heads, self.k, self.dense = vocab, hidden, heads, k, set(dense)
        self.n_layers, self.n_experts = layers, experts
        s = hidden ** -0.5
        self.emb, self.pos = P(vocab, hidden), P(512, hidden, std=0.5)
        self.qkv = nn.ParameterList([P(hidden, 3 * hidden, std=s) for _ in range(layers)])
        self.out = nn.ParameterList([P(hidden, hidden, std=s) for _ in range(layers)])
        self.router = nn.ParameterList([P(hidden, experts, std=s) for _ in range(layers)])
        self.w1 = nn.ParameterList([P(experts, hidden, hidden, std=s) for _ in range(layers)])
        self.w2 = nn.ParameterList([P(experts, hidden, hidden, std=s) for _ in range(layers)])
        self.head = P(hidden, vocab, std=spread * s)
        self.token_order = "BS"
        self.topk = [None] * layers  # per-layer override
        self.taken = [None] * layers  # expert ids used in the last forward, [B, S, k]

    @staticmethod
    def norm(x):
        return x / (x.float().pow(2).mean(-1, keepdim=True).sqrt().to(x.dtype) + 1e-5)

    def forward(self, ids, pos=None, attn=None):
        """ids [B, S]; pos [B, S]; attn bool [B, S, S] (True = may attend). Returns logits [B, S, V]."""
        B, S = ids.shape
        if pos is None:
            pos = torch.arange(S).expand(B, S)
        if attn is None:
            attn = torch.ones(S, S, dtype=torch.bool).tril().expand(B, S, S)
        x = self.emb[ids] + self.pos[pos]
        for l in range(self.n_layers):
            q, k, v = (self.norm(x) @ self.qkv[l]).chunk(3, -1)
            sh = lambda t: t.view(B, S, self.heads, -1).transpose(1, 2)  # noqa: E731
            q, k, v = sh(q), sh(k), sh(v)
            a = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
            a = a.float().masked_fill(~attn[:, None], -1e9).softmax(-1).to(x.dtype)
            x = x + (a @ v).transpose(1, 2).reshape(B, S, -1) @ self.out[l]
            y = self.norm(x)
            if l in self.dense:
                x = x + torch.tanh(y @ self.w1[l][0]) @ self.w2[l][0]
                self.taken[l] = None
                continue
            flat = y.reshape(B * S, -1) if self.token_order == "BS" else y.transpose(0, 1).reshape(B * S, -1)
            probs = (flat @ self.router[l]).float().softmax(-1)
            fn = self.topk[l] or (lambda s, k: torch.topk(s, k, dim=1))
            w, idx = fn(probs, self.k)
            w = (w / w.sum(-1, keepdim=True)).to(x.dtype)
            z = torch.einsum("th,tkho->tko", flat, self.w1[l][idx])
            z = torch.einsum("tkh,tkho->tko", torch.tanh(z), self.w2[l][idx])
            z = (z * w[..., None]).sum(1)
            if self.token_order == "BS":
                z, idx = z.view(B, S, -1), idx.view(B, S, -1)
            else:
                z, idx = z.view(S, B, -1).transpose(0, 1), idx.view(S, B, -1).transpose(0, 1)
            self.taken[l] = idx
            x = x + z
        return self.norm(x) @ self.head

    def routes(self):
        """Expert ids of the last forward as [B, S, layers, k]; dense layers are filled with zeros."""
        some = next(t for t in self.taken if t is not None)
        return torch.stack([torch.zeros_like(some) if t is None else t for t in self.taken], 2)


def packed_layout(lengths):
    """Position ids and attention mask for sequences packed into one row."""
    n = sum(lengths)
    pos, attn, o = torch.zeros(1, n, dtype=torch.long), torch.zeros(1, n, n, dtype=torch.bool), 0
    for m in lengths:
        pos[0, o:o + m] = torch.arange(m)
        attn[0, o:o + m, o:o + m] = torch.ones(m, m, dtype=torch.bool).tril()
        o += m
    return pos, attn


def one_process_group():
    """torch.distributed with a single gloo process, for upstream code that insists on a process group."""
    import atexit
    import shutil
    import tempfile

    import torch.distributed as dist

    if not dist.is_initialized():
        d = tempfile.mkdtemp()
        atexit.register(shutil.rmtree, d, ignore_errors=True)
        dist.init_process_group("gloo", init_method=f"file://{d}/init", rank=0, world_size=1)


def megatron(context_parallel=1):
    """Real megatron-core on gloo. One process, unless `on_ranks` has already joined several for context parallelism."""
    cpu_as_cuda()
    if MCORE not in sys.path:
        sys.path.append(MCORE)
    one_process_group()
    from megatron.core import mpu, parallel_state

    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(context_parallel_size=context_parallel)
    return mpu


def on_ranks(world, fn, *args):
    """Run fn(*args) in `world` forked processes joined by gloo. Returns the results in rank order."""
    import multiprocessing as mp
    import shutil
    import tempfile
    import traceback

    import torch.distributed as dist

    ctx, d, jobs = mp.get_context("fork"), tempfile.mkdtemp(), []

    def run(rank, tx):
        try:
            dist.init_process_group("gloo", init_method=f"file://{d}/init", rank=rank, world_size=world)
            tx.send((True, fn(*args)))
            dist.barrier()
        except BaseException:
            tx.send((False, traceback.format_exc()))

    for rank in range(world):
        rx, tx = ctx.Pipe(False)
        p = ctx.Process(target=run, args=(rank, tx))
        p.start()
        tx.close()
        jobs.append((p, rx))
    got = [rx.recv() for _, rx in jobs]
    for p, _ in jobs:
        p.join()
    shutil.rmtree(d, ignore_errors=True)
    for ok, value in got:
        if not ok:
            raise RuntimeError(value)
    return [value for _, value in got]


def ring_attention(model, mpu):
    """Stand-in for a context-parallel forward: this rank's share of the logits of an ordinary packed forward.

    Megatron cuts each padded sequence into 2 * cp chunks and gives rank r chunks r and 2 * cp - 1 - r.
    """
    import torch.distributed as dist

    cp, me, group = (mpu.get_context_parallel_world_size(), mpu.get_context_parallel_rank(),
                     mpu.get_context_parallel_group())

    def forward(input_ids, packed_seq_params, **_):
        cu = [int(c) for c in packed_seq_params.cu_seqlens_q_padded]
        parts, where = [torch.empty_like(input_ids) for _ in range(cp)], [[] for _ in range(cp)]
        dist.all_gather(parts, input_ids, group=group)
        for a, b in zip(cu, cu[1:]):
            h = (b - a) // cp // 2
            for r in range(cp):
                where[r] += [*range(a + r * h, a + (r + 1) * h), *range(b - (r + 1) * h, b - r * h)]
        full = torch.zeros(1, cu[-1], dtype=input_ids.dtype)
        for r in range(cp):
            full[0, where[r]] = parts[r][0]
        pos = torch.cat([torch.arange(b - a) for a, b in zip(cu, cu[1:])])[None]
        return model(input_ids=full, position_ids=pos, use_cache=False).logits[:, where[me]].float()

    forward.pre_process = forward.post_process = True
    return forward


def moe_config(model, **kw):
    """The Megatron config that describes a TinyMoE."""
    from megatron.core.transformer.transformer_config import TransformerConfig

    return TransformerConfig(num_layers=model.n_layers, hidden_size=model.h, num_attention_heads=model.heads,
                             num_moe_experts=model.n_experts, moe_router_topk=model.k,
                             moe_layer_freq=[0 if l in model.dense else 1 for l in range(model.n_layers)], **kw)


def replay_model(model, register, topk):
    """A copy of a TinyMoE whose routers call `topk`, the upstream replay-aware top-k.

    `register(module)` is the upstream call that attaches a replay buffer and its forward pre-hook to a router.
    """
    m = copy.deepcopy(model)
    m.token_order = "SB"  # Megatron's hidden states are [S, B, H]
    for l in range(m.n_layers):
        if l in m.dense:
            continue
        gate = nn.Identity()
        register(gate)

        def routed(scores, k, gate=gate):
            gate(scores)
            return topk(scores, k)

        m.topk[l] = routed
    return m


def replayed(model, prompt, response, routes):
    """Reference for routing replay: these weights with the engine's expert ids, one sample at a time."""
    m, pad = copy.deepcopy(model), torch.arange(model.k)[None]
    for l in range(m.n_layers):
        if l not in m.dense:
            m.topk[l] = lambda s, k, ids=torch.cat([routes[:, l], pad]): (s.gather(1, ids), ids)
    return score(m, prompt, response)


def packed_forward(model, tokens, cu_seqlens):
    """Run a packed [1, T] row in which `cu_seqlens` marks where each sequence starts."""
    cu = [int(c) for c in cu_seqlens]
    pos, attn = packed_layout([b - a for a, b in zip(cu, cu[1:])])
    return model(tokens, pos, attn)


# ---------------------------------------------------------------- the rollout engine
def as_engine(model, dtype=torch.bfloat16):
    """The rollout engine's copy of the policy: same weights, lower precision."""
    return copy.deepcopy(model).to(dtype)


def _logits(model, ids):
    if isinstance(model, TinyMoE):
        return model(ids)
    return model(input_ids=ids, use_cache=False).logits


@torch.no_grad()
def generate(engine, prompt, n, temperature=1.0, seed=0, top_k=None, top_p=None, want_routes=False, banned=(0, 1, 2)):
    """Sample `n` tokens one at a time. Returns (token ids, logprobs, routes).

    The logprob is log_softmax(logits / temperature) at the sampled token, as SGLang reports it. `routes` follows
    SGLang's shape [prompt + response - 1, layers, k].
    """
    g = torch.Generator().manual_seed(seed)
    ids, lps, routes = list(prompt), [], None
    for _ in range(n):
        logits = _logits(engine, torch.tensor([ids]))[0, -1].float()
        lp = F.log_softmax(logits / temperature, -1)
        draw = lp.clone()
        draw[list(banned)] = -float("inf")
        if top_k:
            draw[draw < draw.topk(top_k).values[-1]] = -float("inf")
        t = int(torch.multinomial(draw.exp(), 1, generator=g))
        lps.append(float(lp[t]))
        if want_routes:
            step = engine.routes()[0]
            routes = step.clone() if routes is None else torch.cat([routes, step[-1:]])
        ids.append(t)
    return ids[len(prompt):], lps, routes


@torch.no_grad()
def score(model, prompt, response, temperature=1.0, routes=None):
    """One forward over prompt + response, returning the response logprobs."""
    ids = torch.tensor([list(prompt) + list(response)])
    lp = F.log_softmax(_logits(model, ids)[0].float() / temperature, -1)
    p = len(prompt)
    return [float(lp[p - 1 + i, t]) for i, t in enumerate(response)]


def prefill(engine, prompts, responses, keys, temperature=1.0):
    """The engine re-scoring saved tokens: {key: [[logprob, token id], ...]}, one entry per response token."""
    return {k: [[f32(lp), int(t)] for lp, t in zip(score(engine, p, r, temperature), r)]
            for k, p, r in zip(keys, prompts, responses)}


def make_prompts(seed, sizes, vocab, low=3):
    g = torch.Generator().manual_seed(1000 + seed)
    return [torch.randint(low, vocab, (n,), generator=g).tolist() for n in sizes]


# ---------------------------------------------------------------- output
def f32(x):
    """Shortest decimal that reads back as the same float32."""
    x = float(x)
    return x if not math.isfinite(x) else float(np.format_float_scientific(np.float32(x), unique=True))


def row(x):
    if x is None:
        return None
    return [f32(v) for v in (x.tolist() if hasattr(x, "tolist") else x)]


def ints(x):
    return [int(v) for v in (x.tolist() if hasattr(x, "tolist") else x)]


FIELDS = ["id", "variant", "keys", "prompts", "responses", "response_mask", "rollout_log_probs", "old_log_probs",
          "prefill", "rollout_revision", "actor_revision", "source", "temperature", "top_p", "top_k", "routes", "notes"]


def record(**kw):
    rec = dict(prefill=None, rollout_revision=None, actor_revision=None, source="frozen_recompute", temperature=1.0,
               top_p=1.0, top_k=-1, notes="")
    rec.update(kw)
    n = len(rec["keys"])
    for k in ("prompts", "responses", "response_mask", "rollout_log_probs", "old_log_probs"):
        assert rec[k] is None or len(rec[k]) == n, (k, len(rec[k]), n)
    rec["prompts"] = [ints(r) for r in rec["prompts"]]
    rec["responses"] = [ints(r) for r in rec["responses"]]
    rec["response_mask"] = [ints(r) for r in rec["response_mask"]]
    for k in ("rollout_log_probs", "old_log_probs"):  # None if the run never recorded them
        if rec[k] is not None:
            rec[k] = [row(r) for r in rec[k]]
    if rec.get("routes") is not None:
        rec["routes"] = [r.tolist() if hasattr(r, "tolist") else r for r in rec["routes"]]
    return rec


def finish(case_id, before, after, facts):
    """Write the two input files, and what the script knows about the truth if CASE_FACTS_DIR is set."""
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(WORK, "out")
    os.makedirs(out, exist_ok=True)
    for variant, rec in (("before", before), ("after", after)):
        rec = dict(rec, id=case_id, variant=variant)
        rec = {k: rec[k] for k in FIELDS if k in rec}
        with open(os.path.join(out, f"{case_id}.{variant}.json"), "w") as f:
            json.dump(rec, f, separators=(", ", ": "))
            f.write("\n")
    d = os.environ.get("CASE_FACTS_DIR")
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"{case_id}.facts.json"), "w") as f:
            json.dump(facts, f, indent=1)
            f.write("\n")
    print(json.dumps({k: v for k, v in facts.items() if k != "positions"}, indent=1), len(facts.get("positions", [])))


def gap(a, c, mask=None):
    """Largest |a - c| over unmasked tokens; rows are compared up to the shorter one."""
    worst = 0.0
    for i, (x, y) in enumerate(zip(a, c)):
        for j, (u, v) in enumerate(zip(x, y)):
            if mask is not None and j < len(mask[i]) and not mask[i][j]:
                continue
            d = abs(float(u) - float(v))
            worst = max(worst, d) if math.isfinite(d) else float("inf")
    return worst


def wrong(keys, recorded, correct, tol, mask=None):
    """[[key, j], ...] where a recorded value is further than `tol` from the correct one (or not finite)."""
    bad = []
    for i, k in enumerate(keys):
        for j, u in enumerate(recorded[i]):
            if mask is not None and not mask[i][j]:
                continue
            v = correct[i][j] if j < len(correct[i]) else float("nan")
            d = abs(float(u) - float(v))
            if not d <= tol:
                bad.append([k, j])
    return bad


# ---------------------------------------------------------------- verl batch layout
def verl_batch(prompts, responses, masks=None, max_prompt=None, max_response=None, pad=2):
    """verl's padded layout: prompts padded on the left, responses padded on the right."""
    P = max_prompt or max(map(len, prompts))
    R = max_response or max(map(len, responses))
    n = len(prompts)
    ids = torch.full((n, P + R), pad)
    att = torch.zeros(n, P + R, dtype=torch.long)
    rmask = torch.zeros(n, R, dtype=torch.long)
    for i, (p, r) in enumerate(zip(prompts, responses)):
        ids[i, P - len(p):P] = torch.tensor(p)
        ids[i, P:P + len(r)] = torch.tensor(r)
        att[i, P - len(p):P + len(r)] = 1
        rmask[i, :len(r)] = torch.tensor(masks[i] if masks else [1] * len(r))
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    return {"prompts": ids[:, :P], "responses": ids[:, P:], "input_ids": ids, "attention_mask": att,
            "position_ids": pos, "response_mask": rmask}


def unpad_rows(t, responses):
    return [t[i, :len(r)].tolist() for i, r in enumerate(responses)]


def import_verl(sha, *missing):
    """Import the verl package of one commit."""
    drop_modules("verl")
    allow_missing("qwen_vl_utils", "vllm", "sglang", "pynvml", "liger_kernel", "mathruler", *missing)
    checkout("verl", sha, "verl")
    import transformers

    if not hasattr(transformers, "AutoModelForVision2Seq"):  # renamed in transformers 5; older verl still imports it
        transformers.AutoModelForVision2Seq = transformers.AutoModelForImageTextToText
    import verl

    assert sha[:10] in verl.__file__
    has_copy = os.path.exists(os.path.join(os.path.dirname(verl.__file__), "utils", "npu_flash_attn_utils.py"))
    if has_copy and "flash_attn.bert_padding" not in sys.modules:
        # verl ships a pure-torch copy of flash_attn.bert_padding for NPUs; use it on CPU too. Only the submodule is
        # registered, so that transformers still sees flash_attn itself as not installed.
        sys.modules["flash_attn.bert_padding"] = importlib.import_module("verl.utils.npu_flash_attn_utils")
    return verl


def verl_replay_scores(model, input_ids, attention_mask, routed_experts, prompt_len, responses):
    """Trainer logprobs with routing replay, through verl's Megatron code (import_verl must have run).

    Upstream parts: apply_router_replay_patch on Megatron-Core's TopKRouter, set_router_replay_data,
    preprocess_packed_seqs, postprocess_packed_seqs. The experts themselves are the TinyMoE's.
    """
    from argparse import Namespace

    mpu = megatron()
    from verl.utils.megatron import router_replay_patch as rp

    rp.apply_router_replay_patch()
    from megatron.core.transformer.moe.router import TopKRouter

    from verl.models.mcore.util import postprocess_packed_seqs, preprocess_packed_seqs
    from verl.utils.megatron.router_replay_utils import set_router_replay_data

    cfg = moe_config(model, moe_router_pre_softmax=True, moe_aux_loss_coeff=0.0, add_bias_linear=False,
                     enable_routing_replay=True)
    tp = mpu.get_tensor_model_parallel_group()
    trainer = copy.deepcopy(model)
    trainer.token_order = "SB"
    for l in range(model.n_layers):
        if l in model.dense:
            continue
        router = TopKRouter(cfg, pg_collection=Namespace(tp=tp, cp=tp, tp_cp=tp, tp_dp_cp=tp)).eval()
        router.set_layer_number(l + 1)  # as Megatron's TransformerLayer does

        def routed(scores, k, router=router):
            probs, used = router.routing(scores.log()[:, None])  # [S, B=1, experts]
            return (probs * used).topk(k, dim=1)

        trainer.topk[l] = routed
    att = attention_mask.bool()
    n, S = input_ids.shape
    set_router_replay_data(routed_experts, att, cfg, None)
    rp.RouterReplay.set_global_router_replay_action(rp.RouterReplayAction.REPLAY_FORWARD)
    packed, params = preprocess_packed_seqs(input_ids, att, pre_process=True)
    with torch.no_grad():
        logits = postprocess_packed_seqs(packed_forward(trainer, packed, params.cu_seqlens_q), params, att, n, S)
    lp = torch.log_softmax(logits, -1)
    return [[float(lp[i, prompt_len - 1 + j, t]) for j, t in enumerate(r)] for i, r in enumerate(responses)]


class Remote:
    """Gives plain functions the shape of a Ray actor handle: `handle.method.remote(...)`."""

    def __init__(self, **methods):
        for name, fn in methods.items():
            setattr(self, name, types.SimpleNamespace(remote=fn))


def pad_tokenizer(vocab):
    """An offline tokenizer with one word per id; only its padding is used."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    names = {f"t{i}": i for i in range(3, vocab)} | {"<bos>": 0, "<eos>": 1, "<pad>": 2}
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(names, unk_token="<pad>")),
                                   bos_token="<bos>", eos_token="<eos>", pad_token="<pad>")


def verl_agent_worker(vocab, prompt_length, response_length):
    """An AgentLoopWorker holding just what its padding and batching methods read."""
    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker

    w = object.__new__(AgentLoopWorker)
    w.tokenizer, w.processor, w.reward_loop_worker_handles = pad_tokenizer(vocab), None, None
    w.rollout_config = types.SimpleNamespace(prompt_length=prompt_length, response_length=response_length)
    w.stream_teacher_with_rollout = w.distillation_enabled = False
    return w


# ---------------------------------------------------------------- text in, text out
def tiny_bpe(corpus, vocab):
    """A byte-level BPE tokenizer trained offline on `corpus`, in the style of GPT-2 and Qwen."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator([corpus], trainers.BpeTrainer(
        vocab_size=vocab, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"], show_progress=False,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet())))
    return PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   clean_up_tokenization_spaces=False)


def fit(model, ids, steps, seed, lr=3e-3, batch=16, length=48):
    """Teach a tiny model the token statistics of `ids`, so that its samples look like the text."""
    ids, g = torch.tensor(ids), torch.Generator().manual_seed(seed)
    model.requires_grad_(True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        at = torch.randint(0, len(ids) - length, (batch,), generator=g)
        x = torch.stack([ids[i:i + length] for i in at.tolist()])
        model(input_ids=x, labels=x, use_cache=False).loss.backward()
        opt.step()
        opt.zero_grad()
    return model.requires_grad_(False)


def sglang_post(engine, tok, plan, seed):
    """An SGLang /generate endpoint. `plan` holds (number of tokens, finish reason) for each coming request."""
    plan = list(plan)

    async def post(url, payload, *_, **__):
        n, reason = plan.pop(0)
        if reason == "abort":
            return {"text": "", "meta_info": {"finish_reason": {"type": "abort"}}}
        ids = payload.get("input_ids")
        if ids is None:
            ids = tok(payload["text"], add_special_tokens=False)["input_ids"]
        out, lps, _ = generate(engine, ids, n, seed=seed + len(plan))
        return {"text": tok.decode(out), "meta_info": {
            "output_token_logprobs": [[lp, t, None] for lp, t in zip(lps, out)], "finish_reason": {"type": reason}}}

    return post
