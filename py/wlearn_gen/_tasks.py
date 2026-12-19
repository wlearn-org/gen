"""Known-truth survival and grouped ranking tasks backed by C11."""

import ctypes as ct

import numpy as np

from ._runtime import _lib, _double_ptr, _pointer, _query_matrix
from ._runtime import _Task, _error, _integer, _number, _params, _vector, _group_sizes

_lib.wg_survival_check.argtypes = [_double_ptr, ct.c_int32]
_lib.wg_survival_sample.argtypes = [
    _double_ptr,
    ct.c_int32,
    ct.c_int32,
    ct.c_uint32,
    ct.c_uint32,
    _double_ptr,
    _double_ptr,
]
_lib.wg_survival_evaluate.argtypes = [
    _double_ptr,
    ct.c_int32,
    _double_ptr,
    ct.c_int32,
    ct.c_int32,
    _double_ptr,
    ct.c_int32,
    _double_ptr,
]
_lib.wg_ranking_sample.argtypes = [
    _double_ptr,
    ct.c_int32,
    ct.c_int32,
    ct.c_uint32,
    ct.c_uint32,
    _double_ptr,
    ct.c_int32,
    ct.c_double,
    _double_ptr,
    _double_ptr,
]


def _positive(value, name):
    result = _number(value, name)
    if result <= 0:
        raise ValueError(f"Expected positive {name}")
    return result


class SurvivalGenerator(_Task):
    """Weibull proportional hazards or two exponential periods, with right censoring."""

    def __init__(
        self,
        coefficients,
        *,
        shape=1,
        scale=1,
        censoring=None,
        end_time=None,
        change_time=None,
        after_scale=None,
        after_coefficients=None,
    ):
        beta = _vector(coefficients, 128, "coefficients")
        shape = _positive(shape, "shape")
        scale = _positive(scale, "scale")
        params = dict(coefficients=beta, shape=shape, scale=scale)
        if censoring is not None:
            bounds = _vector(censoring, 2, "censoring bounds")
            if len(bounds) != 2 or not 0 <= bounds[0] < bounds[1]:
                raise ValueError("Expected 0 <= censoring min < max")
            params["censoring"] = bounds
        if end_time is not None:
            params["endTime"] = _positive(end_time, "end_time")
        if any(v is not None for v in (change_time, after_scale, after_coefficients)):
            after = _vector(after_coefficients, 128, "second-period coefficients")
            if len(after) != len(beta):
                raise ValueError("Expected one second-period coefficient per feature")
            params.update(
                changeTime=_positive(change_time, "change_time"),
                afterScale=_positive(after_scale, "after_scale"),
                afterCoefficients=after,
            )
        self._p = len(beta)
        self._config = np.array(
            [
                shape,
                scale,
                *params.get("censoring", [0, 0]),
                params.get("endTime", 0),
                params.get("changeTime", 0),
                params.get("afterScale", 0),
                *beta,
                *params.get("afterCoefficients", []),
            ],
            dtype=np.float64,
        )
        if not _lib.wg_survival_check(_pointer(self._config), self._p):
            raise _error()
        self._recipe = dict(version=4, generator="survival", params=params)

    @classmethod
    def from_recipe(cls, recipe):
        aliases = dict(
            endTime="end_time",
            changeTime="change_time",
            afterScale="after_scale",
            afterCoefficients="after_coefficients",
        )
        params = _params(
            recipe,
            "survival",
            ("coefficients", "shape", "scale", "censoring", *aliases),
        )
        if "coefficients" not in params:
            raise ValueError("Missing coefficients")
        return cls(**{aliases.get(k, k): v for k, v in params.items()})

    def sample(self, n_samples, *, seed=0, offset=0):
        self._check()
        n = _integer(n_samples, 1, 0x7FFFFFFF, "n_samples")
        seed = _integer(seed, 0, 0xFFFFFFFF, "seed")
        offset = _integer(offset, 0, 0xFFFFFFFF, "offset")
        if n * (self._p + 5) > 33554432 or n + offset > 2**32:
            raise ValueError("Invalid row range or allocation exceeds 256 MiB")
        x, out = np.empty((n, self._p)), np.empty((5, n))
        if not _lib.wg_survival_sample(
            _pointer(self._config), self._p, n, seed, offset, _pointer(x), _pointer(out)
        ):
            raise _error()
        return dict(
            X=x,
            y=dict(time=out[0], event=out[1].astype(np.int32)),
            truth=dict(event_time=out[2], censor_time=out[3], log_risk=out[4]),
            metadata=dict(
                recipe=self.recipe, sample_seed=seed, offset=offset, n_samples=n
            ),
        )

    def survival(self, X, times):
        return self._evaluate(X, times, 0)

    def cumulative_hazard(self, X, times):
        return self._evaluate(X, times, 1)

    def hazard(self, X, times):
        return self._evaluate(X, times, 2)

    def quantiles(self, X, levels):
        return self._evaluate(X, levels, 3)

    def _evaluate(self, X, grid, operation):
        self._check()
        values = np.asarray(_vector(grid, 1024, "times or levels"), dtype=np.float64)
        x = _query_matrix(X, self._p, values.size)
        n = x.shape[0]
        out = np.empty((n, values.size))
        if not _lib.wg_survival_evaluate(
            _pointer(self._config),
            self._p,
            _pointer(x),
            n,
            operation,
            _pointer(values),
            values.size,
            _pointer(out),
        ):
            raise _error()
        return out


class RankingGenerator(_Task):
    """Query-dependent relevance grades and latent scores for whole query groups."""

    def __init__(self, *, thresholds=(-0.7, 0, 0.7), noise=0):
        cuts = _vector(thresholds, 31, "thresholds")
        noise = _number(noise, "noise")
        if any(a >= b for a, b in zip(cuts, cuts[1:])) or noise < 0:
            raise ValueError("Expected increasing thresholds and nonnegative noise")
        self._recipe = dict(
            version=4, generator="ranking", params=dict(thresholds=cuts, noise=noise)
        )
        self._cuts = np.array(cuts)

    @classmethod
    def from_recipe(cls, recipe):
        return cls(**_params(recipe, "ranking", ("thresholds", "noise")))

    def sample(self, group_sizes, *, seed=0, offset=0):
        """Draw each complete query. Offset counts queries, not documents."""
        self._check()
        seed = _integer(seed, 0, 0xFFFFFFFF, "seed")
        offset = _integer(offset, 0, 0x7FFFFFFF, "offset")
        sizes, n = _group_sizes(group_sizes, offset)
        q = len(sizes)
        counts = np.asarray(sizes, dtype=np.float64)
        x, out = np.empty((n, 2)), np.empty((3, n))
        if not _lib.wg_ranking_sample(
            _pointer(counts),
            q,
            n,
            seed,
            offset,
            _pointer(self._cuts),
            self._cuts.size,
            self._recipe["params"]["noise"],
            _pointer(x),
            _pointer(out),
        ):
            raise _error()
        return dict(
            X=x,
            y=out[0].astype(np.int32),
            groups=out[1].astype(np.int32),
            truth=dict(score=out[2]),
            metadata=dict(
                recipe=self.recipe,
                sample_seed=seed,
                offset=offset,
                n_samples=n,
                group_sizes=sizes,
            ),
        )
