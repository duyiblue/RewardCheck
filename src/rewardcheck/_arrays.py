"""Framework-free conversion and validation for scalar rollout grids."""

from __future__ import annotations

import math
from typing import Any, NamedTuple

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


def _objects(x: Any) -> bool:
    return getattr(getattr(x, "dtype", None), "kind", None) == "O"


def _plain(x: Any) -> Any:
    """Tensors, arrays and their scalars become plain nested lists and numbers."""
    if getattr(x, "is_nested", False):  # rows of different length without padding
        return [row.tolist() for row in x.unbind()]
    if hasattr(x, "tolist"):
        # Object arrays can still hold tensors or vectors after the outer conversion.
        return _plain(x.tolist()) if _objects(x) or not hasattr(x, "dtype") else x.tolist()
    if isinstance(x, tuple):  # preserve composite action IDs
        return tuple(map(_plain, x))
    return list(map(_plain, x)) if isinstance(x, list) else x


def _snapshot(cache: dict[int, Any], value: Any) -> Any:
    """Read a column once and retain its source so the object ID stays unique."""
    key = id(value)
    if key not in cache:
        cache[key] = value, _plain(value)
    return cache[key][1]


class _View(NamedTuple):
    start: int
    end: int
    width: int
    axes: list[tuple[int, int]]

    def blocks(self) -> list[int] | range:
        """Sorted starts of the contiguous byte runs of a strided view."""
        if len(self.axes) == 1:
            return range(self.start, self.end, self.axes[0][0])
        starts = [self.start]
        for stride, n in self.axes:
            starts = [x + stride * i for i in range(n) for x in starts]
        return sorted(starts)


def _view(x: Any) -> _View | None:
    """Read host or device layout metadata without touching individual tensor values."""
    shape = getattr(x, "shape", ())
    if 0 in shape:
        return None
    if callable(getattr(x, "data_ptr", None)) and callable(getattr(x, "stride", None)):
        width = x.element_size()
        start, strides = x.data_ptr(), [s * width for s in x.stride()]
    else:
        if not shape and not hasattr(x, "__setitem__"):
            return None  # NumPy scalar copies have temporary array-interface addresses
        data = getattr(x, "__array_interface__", {}).get("data")
        if not isinstance(data, tuple) or not data or not data[0]:
            return None
        start, width, strides = data[0], x.itemsize, x.strides
    axes = []
    # Use positive strides from the lowest address, coalescing contiguous inner axes.
    for step, n in sorted((abs(s), n) for s, n in zip(strides, shape, strict=True) if n > 1 and s):
        if step <= width:
            width += (n - 1) * step
        else:
            axes.append((step, n))
    start += sum((n - 1) * min(s, 0) for s, n in zip(strides, shape, strict=True))
    end = start + width + sum((n - 1) * s for s, n in axes)
    return _View(start, end, width, axes)


def _overlap(x: _View, y: _View) -> bool:
    """Check two views whose bounding byte ranges already intersect."""
    if x.start == y.start or not (x.axes or y.axes):
        return True
    # Interleaved columns often share an allocation but have disjoint byte offsets.
    period = math.gcd(*(step for step, _ in x.axes + y.axes))
    offset = (y.start - x.start) % period
    if offset >= x.width and period - offset >= y.width:
        return False
    right = iter(y.blocks())
    pos = next(right)
    for start in x.blocks():
        while pos + y.width <= start:
            pos = next(right, x.end)
        if pos < start + x.width:
            return True
    return False


def _storage(value: Any) -> tuple[set[int], list[tuple[str, _View]]]:
    """Also handle histories saved as lists of views into a rolling buffer."""
    mutable: set[int] = set()
    views: list[tuple[str, _View]] = []

    def visit(x: Any) -> None:
        if isinstance(x, (int, float)) or x is None:
            return
        if getattr(x, "is_nested", False):
            x = x.unbind()
        if isinstance(x, (tuple, list)):
            if isinstance(x, list):
                mutable.add(id(x))
            for row in x:
                visit(row)
        elif hasattr(x, "tolist"):
            if view := _view(x):
                views.append((str(getattr(x, "device", "cpu")), view))
            elif getattr(x, "ndim", None) != 0:
                mutable.add(id(x))
            if _objects(x):
                for item in x.flat:
                    visit(item)

    visit(value)
    return mutable, sorted(views)


def _shared(a: Any, b: Any) -> bool:
    """Check mutable identities and byte ranges without importing an array library."""
    if a is b and (isinstance(a, list) or hasattr(a, "tolist")):
        return bool(getattr(a, "is_nested", False)) or 0 not in getattr(a, "shape", ())
    left, xs = _storage(a)
    right, ys = _storage(b)
    if left & right:
        return True
    first = 0
    for device, x in xs:
        # Skip disjoint earlier rows permanently, even when the two histories are shuffled.
        while first < len(ys) and (ys[first][0], ys[first][1].end) <= (device, x.start):
            first += 1
        for i in range(first, len(ys)):
            other, y = ys[i]
            if other != device or y.start >= x.end:
                break
            if y.end > x.start and _overlap(x, y):
                return True
    return False


def _coarse(name: str, x: Any) -> str:
    """A list of tensor scalars still carries the storage precision of its elements."""
    if _objects(x):
        x = tuple(x.flat)
    if isinstance(x, (list, tuple)):
        for item in x:
            if problem := _coarse(name, item):
                return problem
    elif hasattr(x, "dtype"):
        kind = getattr(x.dtype, "name", None) or str(x.dtype).rsplit(".", 1)[-1]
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
