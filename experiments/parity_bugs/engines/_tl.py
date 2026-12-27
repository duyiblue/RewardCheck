"""A tiny CPU interpreter for the Triton subset used by the engines' sampling kernels.

Upstream kernels are ordinary Python functions over `tl.*`. This file supplies those
primitives on torch CPU tensors and runs one Python call per program id, so the kernel
SOURCE that executes is upstream's, unmodified. Differences from a GPU: the reduction
order inside tl.sum, and tl.rand / tl.randint, which use a torch generator here instead
of Philox (same distribution, other random numbers).
"""
from __future__ import annotations

import itertools
import operator
import types

import torch

_pid = []


class Val(torch.Tensor):
    """Triton values are immutable: `x ^= y` makes a new (broadcast) value."""


for _op in ("add", "sub", "mul", "truediv", "floordiv", "mod", "and", "or", "xor", "lshift", "rshift"):
    _fn = getattr(operator, _op + "_" * (_op in ("and", "or")))
    setattr(Val, f"__i{_op}__", lambda self, other, _fn=_fn: _fn(self, other))


class Ptr:
    __slots__ = ("flat", "off")

    def __init__(self, flat, off=0):
        self.flat, self.off = flat, off

    @classmethod
    def of(cls, t):
        t = t.view({torch.uint32: torch.int32, torch.uint64: torch.int64}.get(t.dtype, t.dtype))  # same bits
        flat = torch.empty(0, dtype=t.dtype)
        flat.set_(t.untyped_storage())
        return cls(flat, t.storage_offset())

    def __add__(self, n):
        return Ptr(self.flat, self.off + n)

    __radd__ = __add__

    def __sub__(self, n):
        return Ptr(self.flat, self.off - n)


def _idx(ptr, *like):
    off = ptr.off if isinstance(ptr.off, torch.Tensor) else torch.tensor(ptr.off)
    off = off.long()
    for x in like:
        if isinstance(x, torch.Tensor):
            off = off.broadcast_to(torch.broadcast_shapes(off.shape, x.shape))
    return off


def load(ptr, mask=None, other=None, **_):
    return _load(ptr, mask, other).as_subclass(Val)


def _load(ptr, mask, other):
    off = _idx(ptr, mask)
    if mask is None:
        return ptr.flat[off]
    mask = torch.as_tensor(mask).broadcast_to(off.shape)
    value = ptr.flat[torch.where(mask, off, torch.zeros_like(off))]
    fill = 0 if other is None else other
    if value.dtype == torch.bool:
        return torch.where(mask, value, torch.as_tensor(bool(fill)))
    return torch.where(mask, value, torch.as_tensor(fill, dtype=value.dtype))


def store(ptr, value, mask=None, **_):
    off = _idx(ptr, mask, value)
    value = torch.as_tensor(value).to(ptr.flat.dtype).broadcast_to(off.shape)
    if mask is None:
        ptr.flat[off] = value
    else:
        mask = torch.as_tensor(mask).broadcast_to(off.shape)
        ptr.flat[off[mask]] = value[mask]


def _axis(axis, keep_dims):
    return {"dim": axis, "keepdim": keep_dims}


def _max(x, axis=None, return_indices=False, keep_dims=False):
    if axis is None and x.dim() == 1:
        axis = 0
    if axis is None:
        return x.max()
    out = x.max(**_axis(axis, keep_dims))
    return (out.values, out.indices) if return_indices else out.values


def _sum(x, axis=None, keep_dims=False, **_):
    return x.sum() if axis is None else x.sum(**_axis(axis, keep_dims))


def _where(cond, a, b):
    ref = next((x for x in (a, b) if isinstance(x, torch.Tensor)), torch.tensor(0.0))
    a, b = (x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=ref.dtype) for x in (a, b))
    return torch.where(torch.as_tensor(cond), a, b)


def _pair(fn):
    def run(a, b):
        ref = next(x for x in (a, b) if isinstance(x, torch.Tensor))
        a, b = (x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=ref.dtype) for x in (a, b))
        return fn(a, b)

    return run


def _rand(seed, offset, *_):
    g = torch.Generator()
    g.manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    return torch.rand(offset.shape, generator=g, dtype=torch.float32)


def _randint(seed, offset, *_):
    return torch.tensor((int(seed) * 1_000_003 + int(offset) * 7_919 + 12_345) & 0x7FFFFFFF)


tl = types.SimpleNamespace(
    constexpr=int, tensor=torch.Tensor,
    int8=torch.int8, int16=torch.int16, int32=torch.int32, int64=torch.int64, uint8=torch.uint8, int1=torch.bool,
    uint32=torch.int64, uint64=torch.int64,  # wide enough: kernels mask to 32 bits themselves
    float16=torch.float16, bfloat16=torch.bfloat16, float32=torch.float32, float64=torch.float64,
    program_id=lambda axis=0: _pid[-1][axis] if axis < len(_pid[-1]) else 0,
    arange=lambda a, b: torch.arange(int(a), int(b)).as_subclass(Val),
    zeros=lambda shape, dtype=torch.float32: torch.zeros(shape, dtype=dtype).as_subclass(Val),
    full=lambda shape, v, dtype=torch.float32: torch.full(shape, v, dtype=dtype).as_subclass(Val),
    load=load, store=store, max=_max, sum=_sum, where=_where,
    min=lambda x, axis=None: x.min() if axis is None else x.min(dim=axis).values,
    argmax=lambda x, axis=None, **_: x.argmax(dim=axis),
    maximum=_pair(torch.maximum), minimum=_pair(torch.minimum),
    exp=torch.exp, log=torch.log, sqrt=torch.sqrt, abs=torch.abs,
    rand=_rand, randint=_randint,
)


class Kernel:
    def __init__(self, fn):
        self.fn = fn
        self.__name__ = fn.__name__

    def __call__(self, *args, **kwargs):  # called from inside another kernel
        return self.fn(*args, **kwargs)

    def __getitem__(self, grid):
        grid = grid if isinstance(grid, tuple) else (grid,)

        def launch(*args, num_warps=None, num_stages=None, **kwargs):
            conv = lambda a: Ptr.of(a) if isinstance(a, torch.Tensor) else a
            args = [conv(a) for a in args]
            kwargs = {k: conv(v) for k, v in kwargs.items()}
            for pid in itertools.product(*(range(int(n)) for n in grid)):
                _pid.append(pid)
                try:
                    self.fn(*args, **kwargs)
                finally:
                    _pid.pop()

        return launch


def jit(fn=None, **_):
    return Kernel(fn) if fn is not None else Kernel


triton = types.SimpleNamespace(
    jit=jit,
    cdiv=lambda a, b: -(-int(a) // int(b)),
    next_power_of_2=lambda n: 1 << (int(n) - 1).bit_length() if n > 0 else 1,
)

FAKES = {
    "vllm.triton_utils": {"tl": tl, "triton": triton, "HAS_TRITON": True},
    "triton": vars(triton),  # with stubs=("triton",): `import triton`
    "triton.language": vars(tl),
}
