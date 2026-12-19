"""Controlled clusters and labelled contamination, backed by the shared C engine."""

import ctypes as ct
from copy import deepcopy
import numpy as np
from ._runtime import _lib, _ptr, _double_ptr, _pointer
from ._runtime import _integer, _number, _error, _known

_lib.wg_bayes_center.argtypes = [ct.c_double, ct.c_int32]
_lib.wg_bayes_center.restype = ct.c_double
_lib.wg_cluster_new.argtypes = [
    ct.c_int32,
    ct.c_int32,
    _double_ptr,
    _double_ptr,
    _double_ptr,
    _double_ptr,
    ct.c_double,
]
_lib.wg_cluster_new.restype = _ptr
_lib.wg_cluster_free.argtypes = [_ptr]
_lib.wg_cluster_free.restype = None
_lib.wg_cluster_sample.argtypes = [
    _ptr,
    ct.c_int32,
    ct.c_uint32,
    ct.c_uint32,
    _double_ptr,
    _double_ptr,
    _double_ptr,
]
_lib.wg_cluster_sample.restype = ct.c_int
_lib.wg_contaminate.argtypes = [
    _double_ptr,
    ct.c_int32,
    ct.c_int32,
    ct.c_int32,
    ct.c_double,
    ct.c_double,
    ct.c_uint32,
    _double_ptr,
    ct.POINTER(ct.c_uint8),
]
_lib.wg_contaminate.restype = ct.c_int


class ClusterGenerator:
    """IID Gaussian/Student-t mixtures, optionally distributed along line segments."""

    @classmethod
    def from_bayes_error(cls, error, *, n_features=2):
        """Two equal, spherical Gaussian classes with a target population error."""
        p = _integer(n_features, 1, 128, "n_features")
        center = _lib.wg_bayes_center(_number(error, "error"), p)
        if not np.isfinite(center):
            raise _error()
        return cls([[-center] * p, [center] * p])

    def __init__(self, centers, *, covariances=None, weights=None, lines=None, df=0):
        self._handle = None
        centers = np.asarray(centers, dtype=np.float64)
        if centers.ndim != 2 or not all(1 <= d <= 128 for d in centers.shape):
            raise ValueError("Expected 1..128 centers with 1..128 features")
        k, p = centers.shape
        centers = np.ascontiguousarray(centers)
        covariances = (
            np.broadcast_to(np.eye(p), (k, p, p)).copy()
            if covariances is None
            else np.ascontiguousarray(covariances, dtype=np.float64)
        )
        weights = (
            np.ones(k)
            if weights is None
            else np.ascontiguousarray(weights, dtype=np.float64)
        )
        lines = (
            np.zeros_like(centers)
            if lines is None
            else np.ascontiguousarray(lines, dtype=np.float64)
        )
        if (
            covariances.shape != (k, p, p)
            or weights.shape != (k,)
            or lines.shape != (k, p)
        ):
            raise ValueError("Invalid covariance, weights or lines shape")
        df = _number(df, "df")
        handle = _lib.wg_cluster_new(
            k,
            p,
            _pointer(centers),
            _pointer(covariances),
            _pointer(weights),
            _pointer(lines),
            df,
        )
        if not handle:
            raise _error()
        self._handle = handle
        self._recipe = dict(
            version=3,
            generator="clusters",
            params=dict(
                centers=centers.tolist(),
                covariances=covariances.tolist(),
                weights=weights.tolist(),
                lines=lines.tolist(),
                df=df,
            ),
        )

    @property
    def recipe(self):
        return deepcopy(self._recipe)

    @classmethod
    def from_recipe(cls, recipe):
        _known(recipe, ("version", "generator", "params"), "recipe")
        if recipe.get("version") != 3 or recipe.get("generator") != "clusters":
            raise ValueError("Expected a clusters recipe version 3")
        params = recipe.get("params")
        _known(
            params,
            ("centers", "covariances", "weights", "lines", "df"),
            "recipe parameters",
        )
        if "centers" not in params:
            raise ValueError("Missing centers")
        return cls(**params)

    def sample(self, n_samples, *, seed=0, offset=0):
        if not self._handle:
            raise RuntimeError("Generator is disposed")
        n = _integer(n_samples, 1, 0x7FFFFFFF, "n_samples")
        seed = _integer(seed, 0, 0xFFFFFFFF, "seed")
        offset = _integer(offset, 0, 0xFFFFFFFF, "offset")
        p = len(self._recipe["params"]["centers"][0])
        if n * (2 * p + 1) * 8 > 256 * 1024 * 1024 or offset + n > 2**32:
            raise ValueError("Invalid row range or allocation exceeds 256 MiB")
        X, labels, locations = np.empty((n, p)), np.empty(n), np.empty((n, p))
        if not _lib.wg_cluster_sample(
            self._handle,
            n,
            seed,
            offset,
            _pointer(X),
            _pointer(labels),
            _pointer(locations),
        ):
            raise _error()
        return dict(
            X=X,
            y=labels.astype(np.int32),
            truth=dict(locations=locations),
            metadata=dict(
                recipe=self.recipe, sample_seed=seed, offset=offset, n_samples=n
            ),
        )

    def dispose(self):
        if getattr(self, "_handle", None):
            _lib.wg_cluster_free(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.dispose()

    def __del__(self):
        self.dispose()


def contaminate(X, *, kind="global", rate=0.1, magnitude=5, seed=0):
    """Inject labelled perturbations; labels describe injection, not detectability.

    Scale is measured on this complete input (population SD, one for constants).
    This is a finite-dataset operation, not chunk-invariant process sampling.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not 2 <= X.shape[0] <= 0x7FFFFFFF or not 1 <= X.shape[1] <= 128:
        raise ValueError("Expected at least two rows and 1..128 columns")
    n, p = X.shape
    if n * p * 17 > 256 * 1024 * 1024:
        raise ValueError("Contamination exceeds 256 MiB allocation limit")
    mode = ("global", "local", "dependency", "cluster").index(kind)
    rate, magnitude = _number(rate, "rate"), _number(magnitude, "magnitude")
    seed = _integer(seed, 0, 0xFFFFFFFF, "seed")
    X = np.ascontiguousarray(X)
    out, mask = np.empty_like(X), np.empty(X.shape, dtype=np.uint8)
    if not _lib.wg_contaminate(
        _pointer(X),
        n,
        p,
        mode,
        rate,
        magnitude,
        seed,
        _pointer(out),
        mask.ctypes.data_as(ct.POINTER(ct.c_uint8)),
    ):
        raise _error()
    return dict(
        X=out,
        y=mask.any(axis=1).astype(np.int32),
        truth=dict(clean=X.copy(), affected=mask.astype(bool)),
        metadata=dict(kind=kind, rate=rate, magnitude=magnitude, seed=seed),
    )
