"""Framework-free conversion and validation for scalar rollout grids."""

from __future__ import annotations

import math
from typing import Any

Grid = list[list[Any]]


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def _cell_problem(x: Any, flag: bool) -> tuple[str, str]:
    """Return (status, reason) for an invalid cell, or ("", "") when it is usable."""
    if flag and isinstance(x, bool):
        return "", ""
    if not _is_num(x):
        return "UNKNOWN", "is not a number"
    if not _finite(x):
        return "FAIL", "is not finite"
    if flag and x not in (0, 1):
        return "UNKNOWN", "is not a bool or exact 0/1"
    return "", ""


def _plain(x: Any) -> Any:
    """Tensors, arrays and their scalars become plain nested lists and numbers."""
    if getattr(x, "is_nested", False):  # rows of different length without padding
        return [row.tolist() for row in x.unbind()]
    if hasattr(x, "tolist"):
        return x.tolist()
    return [_plain(item) for item in x] if isinstance(x, (list, tuple)) else x


def _shared(a: Any, b: Any) -> bool:
    """Catch obvious aliases, including tensor.detach() and same-origin array views.

    Different starting addresses do not establish that two captures are independent.
    """
    if a is b:
        return isinstance(a, list) or hasattr(a, "tolist")

    def address(x: Any) -> Any:
        pointer = getattr(x, "data_ptr", None)
        if callable(pointer):
            return pointer()
        data = getattr(x, "__array_interface__", {}).get("data")
        return data[0] if isinstance(data, tuple) and data else None

    if str(getattr(a, "device", "cpu")) != str(getattr(b, "device", "cpu")):
        return False
    start = address(a)
    return bool(start) and start == address(b)


def _coarse(name: str, x: Any) -> str:
    """A list of tensor scalars still carries the storage precision of its elements."""
    if isinstance(x, (list, tuple)):
        for item in x:
            if problem := _coarse(name, item):
                return problem
    elif hasattr(x, "dtype"):
        kind = str(x.dtype).rsplit(".", 1)[-1]
        if "float16" in kind:
            return f"{name} are {kind}, too coarse to judge: copy them before the cast to half precision"
    return ""


def _shape(x: Any) -> tuple[int, ...] | None:
    """Shape of a rectangular nested sequence. None when it is ragged."""
    if not isinstance(x, (list, tuple)):
        return ()
    shapes = {_shape(item) for item in x}
    if None in shapes or len(shapes) > 1:
        return None
    inner = shapes.pop() if shapes else ()
    assert inner is not None
    return (len(x), *inner)


def _cells(x: Any) -> list[Any]:
    if not isinstance(x, (list, tuple)):
        return [x]
    return [cell for item in x for cell in _cells(item)]


def _trim(shape: tuple[int, ...]) -> tuple[int, ...]:
    while len(shape) > 2 and shape[-1] == 1:
        shape = shape[:-1]
    return shape


def _grid(x: Any, steps: int, envs: int, time_major: bool) -> Grid | None:
    """[time][env] view of (T, N), (T, N, 1) or, for a single environment, (T,)."""
    shape = _shape(x)
    if shape is None:
        return None
    shape, flat = _trim(shape), _cells(x)
    if shape == (steps,) and envs == 1:
        return [[cell] for cell in flat]
    if shape != ((steps, envs) if time_major else (envs, steps)):
        return None
    if time_major:
        return [flat[t * envs : (t + 1) * envs] for t in range(steps)]
    return [[flat[env * steps + t] for env in range(envs)] for t in range(steps)]


def _dims(x: Any, time_major: bool) -> tuple[int, int] | None:
    """Number of steps and environments in a nonempty scalar grid."""
    shape = _shape(x)
    dims = _trim(shape) if shape is not None else ()
    if not dims or 0 in dims:
        return None
    if len(dims) == 1:
        return dims[0], 1
    if len(dims) != 2:
        return None
    return (dims[0], dims[1]) if time_major else (dims[1], dims[0])
