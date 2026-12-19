"""Known-truth random functions, sparse linear models and distribution shifts."""

import ctypes as ct

import numpy as np

from ._catalog import _COMPONENTS, _keywords
from ._runtime import (
    _Task,
    _double_ptr,
    _error,
    _integer,
    _known,
    _lib,
    _number,
    _params,
    _pointer,
    _query_matrix,
)

for _check in (_lib.wg_function_check, _lib.wg_sparse_width, _lib.wg_shift_check):
    _check.argtypes = [_double_ptr, ct.c_int32]
    _check.restype = ct.c_int
for _draw, _width, _outputs in (
    (_lib.wg_function_sample, False, 4),
    (_lib.wg_sparse_sample, True, 4),
    (_lib.wg_shift_sample, False, 2),
):
    _draw.argtypes = (
        [_double_ptr, ct.c_int32]
        + [ct.c_int32] * _width
        + [ct.c_uint32, ct.c_uint32]
        + [_double_ptr] * _outputs
    )
    _draw.restype = ct.c_int
_lib.wg_function_query.argtypes = [
    _double_ptr,
    ct.c_int32,
    _double_ptr,
    ct.c_int32,
    _double_ptr,
]
_lib.wg_function_query.restype = ct.c_int


def _index(keys, value):
    if not isinstance(value, str) or value not in keys:
        raise ValueError(f"Expected one of {keys}")
    return keys.index(value)


def _budget(cells):
    if cells > 33554432:
        raise ValueError("Allocation exceeds 256 MiB")


class _Design(_Task):
    def _init(self, params, config, check):
        self._config = np.array(config, dtype=np.float64)
        self._width = check(_pointer(self._config), len(config))
        if not self._width:
            raise _error()
        self._recipe = dict(version=10, generator=self._name, params=params)

    @classmethod
    def from_recipe(cls, recipe):
        params = _params(recipe, cls._name, cls._keys, version=10)
        return cls(**_keywords(params))

    def sample(self, n_samples, *, seed=0, offset=0):
        seed = _integer(seed, 0, 0xFFFFFFFF, "seed")
        offset = _integer(offset, 0, 0xFFFFFFFF, "offset")
        n = _integer(n_samples, 1, 2**32 - offset, "n_samples")
        self._check()
        x, y, truth = self._sample(n, seed, offset)
        return dict(
            X=x,
            y=y,
            truth=truth,
            metadata=dict(
                recipe=self.recipe, sample_seed=seed, offset=offset, n_samples=n
            ),
        )


def _response(out, n, task):
    truth = dict(score=out[n : 2 * n].copy())
    if task == "classification":
        truth["probabilities"] = out[2 * n :].reshape(n, 2).copy()
        return out[:n].astype(np.int32), truth
    return out[:n].copy(), truth


def _options(name, options):
    base = _COMPONENTS[name]
    binary = _index(["regression", "classification"], options.get("task", base["task"]))
    key = "strength" if binary else "targetR2" if name == "function" else "noise"
    keys = [*base, key]
    if name == "function":
        keys.append("maxInteraction")
    mapping = _keywords({k: k for k in keys})
    _known(options, mapping, name)
    p = {**base, key: _COMPONENTS["difficulty"][key]}
    for field, value in options.items():
        k = mapping[field]
        if k in ("seed", "nFeatures", "nInformative", "nTerms", "maxInteraction"):
            value = _integer(value, 0, 0xFFFFFFFF, field)
        elif k in (key, "nonlinearity", "density"):
            value = _number(value, field)
        p[k] = value
    return p, binary, p[key]


class FunctionGenerator(_Design):
    """Random orthogonal functions on independent uniform features in [-1,1]."""

    _name = "function"
    _keys = (*_COMPONENTS[_name], "maxInteraction", "targetR2", "strength")

    def __init__(self, **options):
        p, binary, scale = _options(self._name, options)
        family = _index(_COMPONENTS["functionFamilies"], p["family"])
        p.setdefault(
            "maxInteraction",
            1 if p["family"] == "additive" else min(3, p["nInformative"]),
        )
        self._init(
            p,
            [
                p["nFeatures"],
                p["nInformative"],
                p["nTerms"],
                p["maxInteraction"],
                p["nonlinearity"],
                family,
                p["seed"],
                binary,
                scale,
            ],
            _lib.wg_function_check,
        )

    def _sample(self, n, seed, offset):
        cols, _, k, a = map(int, self._config[:4])
        _budget(n * (cols + k + 4) + k * a)
        x, out = np.empty((n, cols)), np.empty(4 * n)
        terms, features = np.empty((n, k)), np.empty((k, a))
        if not _lib.wg_function_sample(
            _pointer(self._config),
            n,
            seed,
            offset,
            _pointer(x),
            _pointer(out),
            _pointer(terms),
            _pointer(features),
        ):
            raise _error()
        y, truth = _response(out, n, self._recipe["params"]["task"])
        truth.update(terms=terms, term_features=features.astype(np.int32))
        return x, y, truth

    def _query(self, X, operation):
        self._check()
        cols = int(self._config[0])
        width = cols if operation == 2 else operation + 1
        x = _query_matrix(X, cols, width)
        n = x.shape[0]
        out = np.empty((n, width) if operation else n)
        if not _lib.wg_function_query(
            _pointer(self._config), n, _pointer(x), operation, _pointer(out)
        ):
            raise _error()
        return out

    def mean(self, X):
        return self._query(X, 0)

    def probabilities(self, X):
        return self._query(X, 1)

    def contributions(self, X):
        return self._query(X, 2)


class SparseGenerator(_Design):
    """Fixed-width CSR with Gaussian values and a linear or logistic response."""

    _name = "sparse"
    _keys = (*_COMPONENTS[_name], "noise", "strength")

    def __init__(self, **options):
        p, binary, scale = _options(self._name, options)
        distribution = _index(_COMPONENTS["distributions"], p["distribution"])
        self._init(
            p,
            [
                p["nFeatures"],
                p["nInformative"],
                p["density"],
                distribution,
                p["seed"],
                binary,
                scale,
            ],
            _lib.wg_sparse_width,
        )

    def _sample(self, n, seed, offset):
        p, k = map(int, self._config[:2])
        w = self._width
        _budget(2 * n * w + 4 * n + k)
        indices, values, out, beta = (
            np.empty(n * w),
            np.empty(n * w),
            np.empty(4 * n),
            np.empty(k),
        )
        if not _lib.wg_sparse_sample(
            _pointer(self._config),
            n,
            w,
            seed,
            offset,
            _pointer(indices),
            _pointer(values),
            _pointer(out),
            _pointer(beta),
        ):
            raise _error()
        y, truth = _response(out, n, self._recipe["params"]["task"])
        truth["coefficients"] = beta
        x = dict(
            data=values,
            indices=indices.astype(np.int32),
            indptr=np.arange(n + 1, dtype=np.int32) * w,
            shape=(n, p),
        )
        return x, y, truth


class ShiftGenerator(_Design):
    """Source and target binary classification domains with known posteriors."""

    _name = "shift"
    _keys = ("kind", "domain", "source", "target")

    def __init__(self, *, kind="covariate", domain="source", **options):
        code = _index(_COMPONENTS["shiftKinds"], kind)
        side = _index(["source", "target"], domain)
        _known(options, ("source", "target"), self._name)
        source, target = _COMPONENTS["shifts"][kind]
        source = _number(options.get("source", source), "source")
        target = _number(options.get("target", target), "target")
        self._init(
            dict(kind=kind, domain=domain, source=source, target=target),
            [code, side, source, target],
            _lib.wg_shift_check,
        )

    def _sample(self, n, seed, offset):
        _budget(9 * n)
        x, out = np.empty((n, 2)), np.empty(7 * n)
        if not _lib.wg_shift_sample(
            _pointer(self._config), n, seed, offset, _pointer(x), _pointer(out)
        ):
            raise _error()
        truth = dict(
            probabilities=out[n : 3 * n].reshape(n, 2).copy(),
            original_labels=out[3 * n : 4 * n].astype(np.int32),
            original_probability=out[4 * n : 5 * n].copy(),
            missing=out[5 * n : 6 * n].astype(np.uint8),
            flip_probability=out[6 * n :].copy(),
        )
        return x, out[:n].astype(np.int32), truth
