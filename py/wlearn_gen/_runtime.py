from copy import deepcopy
import numbers
import numpy as np
import ctypes as ct
from . import _native

_lib = ct.CDLL(_native.__file__)
_ptr = ct.c_void_p
_double_ptr = ct.POINTER(ct.c_double)


def _pointer(array):
    return array.ctypes.data_as(_double_ptr)


def _known(value, keys, name):
    if not isinstance(value, dict) or any(k not in keys for k in value):
        raise ValueError("Invalid " + name + " fields")


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(name + " must be finite")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(name + " must be finite") from exc
    if not np.isfinite(result):
        raise ValueError(name + " must be finite")
    return result


def _integer(value, low, high, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Integral)
        or not low <= value <= high
    ):
        raise ValueError("Invalid " + name)
    return int(value)


def _error():
    return ValueError(_lib.wg_error().decode())


def _query_matrix(X, cols, width):
    x = np.asarray(X)
    if x.ndim != 2 or x.shape[1] != cols or x.dtype.kind not in "fiu":
        raise ValueError("Invalid query matrix")
    if x.shape[0] < 1 or x.shape[0] * (cols + width) > 33554432:
        raise ValueError("Invalid query dimensions")
    return np.ascontiguousarray(x, dtype=np.float64)


def _vector(values, limit, name):
    if (
        not isinstance(values, (list, tuple, np.ndarray))
        or np.ndim(values) != 1
        or not 1 <= len(values) <= limit
    ):
        raise ValueError(f"Expected 1..{limit} {name}")
    return [_number(v, name) for v in values]


def _params(recipe, name, keys, version=4):
    _known(recipe, ("version", "generator", "params"), "recipe")
    if recipe.get("version") != version or recipe.get("generator") != name:
        raise ValueError(f"Expected a {name} recipe version {version}")
    params = recipe.get("params")
    _known(params, keys, "recipe parameters")
    if any(v is None for v in params.values()):
        raise ValueError("Null recipe parameter")
    return params


class _Task:
    _disposed = False

    @property
    def recipe(self):
        return deepcopy(self._recipe)

    def _check(self):
        if self._disposed:
            raise RuntimeError("Generator is disposed")

    def dispose(self):
        self._disposed = True

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_):
        self.dispose()


def _group_sizes(group_sizes, offset, cells_per_member=6):
    if (
        not isinstance(group_sizes, (list, tuple, np.ndarray))
        or np.ndim(group_sizes) != 1
    ):
        raise ValueError("Expected a sequence of positive group sizes")
    q = len(group_sizes)
    if q < 1 or q * cells_per_member > 33554432 or q + offset > 2**31:
        raise ValueError("Invalid group range")
    sizes = [_integer(size, 1, 0x7FFFFFFF, "group size") for size in group_sizes]
    n = sum(sizes)
    if n * cells_per_member > 33554432:
        raise ValueError("Group allocation exceeds 256 MiB")
    return sizes, n
