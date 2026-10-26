"""Mixed tables; all sampling and missingness calculations run in C."""

import ctypes as ct
from copy import deepcopy
import numbers
import numpy as np
from ._runtime import _lib, _ptr, _double_ptr

_DISTRIBUTIONS = (
    "normal",
    "uniform",
    "lognormal",
    "exponential",
    "poisson",
    "binary",
    "ordinal",
    "categorical",
)
_FUNCTIONS = ("linear", "quadratic", "sine", "step", "product")
_MECHANISMS = ("none", "mcar", "mar", "mnar")


class _Column(ct.Structure):
    _fields_ = (
        [(n, ct.c_int32) for n in ("distribution", "function", "driver", "missing")]
        + [
            (n, ct.c_double)
            for n in ("location", "scale", "rate", "missing_rate", "missing_strength")
        ]
        + [(n, ct.c_int32) for n in ("weight_offset", "weight_count")]
    )


_lib.wg_table_new.argtypes = [
    ct.POINTER(_Column),
    ct.c_int32,
    _double_ptr,
    _double_ptr,
    _double_ptr,
    ct.c_int32,
]
_lib.wg_table_new.restype = _ptr
_lib.wg_table_free.argtypes = [_ptr]
_lib.wg_table_free.restype = None
_lib.wg_table_sample.argtypes = [
    _ptr,
    ct.c_int32,
    ct.c_uint32,
    ct.c_uint32,
    _double_ptr,
]
_lib.wg_table_sample.restype = _ptr
_lib.wg_table_data.argtypes = [_ptr, ct.c_int32]
_lib.wg_table_data.restype = _double_ptr
_lib.wg_table_mask.argtypes = [_ptr]
_lib.wg_table_mask.restype = ct.POINTER(ct.c_uint8)
_lib.wg_table_batch_free.argtypes = [_ptr]
_lib.wg_table_batch_free.restype = None


def _known(value, keys, name):
    if not isinstance(value, dict) or any(k not in keys for k in value):
        raise ValueError("Invalid " + name + " fields")


def _number(value, name):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Real)
        or not np.isfinite(value)
    ):
        raise ValueError(name + " must be finite")
    return float(value)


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


class TableGenerator:
    """Fixed mixed-column process with row-addressed sampling and explicit truth."""

    def __init__(self, columns, *, correlation=None, targets=None):
        self._handle = None
        if not isinstance(columns, list) or not 1 <= len(columns) <= 128:
            raise ValueError("Expected 1..128 columns")
        columns = deepcopy(columns)
        names = [c.get("name") if isinstance(c, dict) else None for c in columns]
        if any(not isinstance(n, str) or not n for n in names) or len(
            set(names)
        ) != len(names):
            raise ValueError("Column names must be nonempty and unique")
        p = len(columns)
        targets = [] if targets is None else deepcopy(targets)
        if (
            not isinstance(targets, list)
            or len(targets) >= p
            or any(not isinstance(n, str) or n not in names for n in targets)
            or len(set(targets)) != len(targets)
        ):
            raise ValueError("Invalid targets")
        correlation = (
            np.eye(p)
            if correlation is None
            else np.asarray(correlation, dtype=np.float64)
        )
        if correlation.shape != (p, p) or not np.isfinite(correlation).all():
            raise ValueError("Expected a finite square correlation matrix")
        correlation = np.ascontiguousarray(correlation)
        config = (_Column * p)()
        effects = np.zeros((p, p))
        weights = []
        resolved = []
        for j, c in enumerate(columns):
            _known(
                c,
                (
                    "name",
                    "distribution",
                    "location",
                    "scale",
                    "rate",
                    "parents",
                    "function",
                    "categories",
                    "weights",
                    "missing",
                ),
                "column",
            )
            d = _DISTRIBUTIONS.index(c.get("distribution", "normal"))
            f = _FUNCTIONS.index(c.get("function", "linear"))
            parents = c.get("parents", {})
            _known(parents, names[:j], "parents (must precede child)")
            parents = {
                name: _number(value, "parent coefficient")
                for name, value in parents.items()
            }
            for name, value in parents.items():
                effects[j, names.index(name)] = value
            missing = dict(mechanism="none", rate=0, strength=1)
            if "missing" in c:
                _known(
                    c["missing"],
                    ("mechanism", "rate", "strength", "driver"),
                    "missingness",
                )
                missing.update(c["missing"])
            missing["rate"] = _number(missing["rate"], "missing rate")
            missing["strength"] = _number(missing["strength"], "missing strength")
            mechanism = _MECHANISMS.index(missing["mechanism"])
            driver = names.index(missing["driver"]) if "driver" in missing else -1
            if (mechanism == 2 and driver < 0) or (
                mechanism != 2 and "driver" in missing
            ):
                raise ValueError("Invalid missingness driver")
            if c["name"] in targets and (d == 7 or missing["rate"] != 0):
                raise ValueError("Targets must be numeric and fully observed")
            categories, w = c.get("categories"), c.get("weights")
            if d >= 6:
                if d == 7 and (
                    not isinstance(categories, list)
                    or not 2 <= len(categories) <= 65536
                    or any(not isinstance(v, str) for v in categories)
                    or len(set(categories)) != len(categories)
                ):
                    raise ValueError(
                        "Categorical columns need unique string categories"
                    )
                if d == 7:
                    for category in categories:
                        category.encode("utf-8")
                w = [1] * len(categories) if w is None and d == 7 else w
                if (
                    not isinstance(w, list)
                    or not 2 <= len(w) <= 65536
                    or (d == 7 and len(w) != len(categories))
                ):
                    raise ValueError("Invalid category weights")
                w = [_number(v, "weight") for v in w]
            elif categories is not None or w is not None:
                raise ValueError(
                    "Categories/weights require a categorical or ordinal column"
                )
            if d == 6 and categories is not None:
                raise ValueError("Ordinal columns use numeric codes and weights")
            location = _number(c.get("location", 0), "location")
            scale = _number(c.get("scale", 1), "scale")
            rate = _number(c.get("rate", 1), "rate")
            config[j] = _Column(
                d,
                f,
                driver,
                mechanism,
                location,
                scale,
                rate,
                _number(missing["rate"], "missing rate"),
                _number(missing["strength"], "missing strength"),
                len(weights),
                len(w) if w else 0,
            )
            if w:
                weights.extend(w)
            if len(weights) > 65536:
                raise ValueError("Too many category weights")
            resolved.append(
                dict(
                    name=c["name"],
                    distribution=_DISTRIBUTIONS[d],
                    function=_FUNCTIONS[f],
                    location=location,
                    scale=scale,
                    rate=rate,
                    parents=parents,
                    missing=missing,
                    **({"weights": w} if w else {}),
                    **({"categories": categories} if d == 7 else {}),
                )
            )
        w = np.asarray(weights, dtype=np.float64)
        handle = _lib.wg_table_new(
            config,
            p,
            effects.ctypes.data_as(_double_ptr),
            correlation.ctypes.data_as(_double_ptr),
            w.ctypes.data_as(_double_ptr),
            len(w),
        )
        if not handle:
            raise _error()
        self._handle = handle
        self._recipe = dict(
            version=3,
            generator="table",
            params=dict(
                columns=resolved, correlation=correlation.tolist(), targets=targets
            ),
        )

    @property
    def recipe(self):
        return deepcopy(self._recipe)

    @classmethod
    def from_recipe(cls, recipe):
        _known(recipe, ("version", "generator", "params"), "recipe")
        if recipe.get("version") != 3 or recipe.get("generator") != "table":
            raise ValueError("Expected a table recipe version 3")
        params = recipe.get("params")
        _known(params, ("columns", "correlation", "targets"), "recipe parameters")
        if "columns" not in params:
            raise ValueError("Missing columns")
        return cls(**params)

    def sample(self, n_samples, *, seed=0, offset=0, interventions=None):
        if not self._handle:
            raise RuntimeError("Generator is disposed")
        n = _integer(n_samples, 1, 0x7FFFFFFF, "n_samples")
        seed = _integer(seed, 0, 0xFFFFFFFF, "seed")
        offset = _integer(offset, 0, 0xFFFFFFFF, "offset")
        columns = self._recipe["params"]["columns"]
        targets = self._recipe["params"]["targets"]
        names = [c["name"] for c in columns]
        p = len(columns)
        interventions = {} if interventions is None else interventions
        _known(interventions, names, "interventions")
        values = np.full(p, np.nan)
        for name, value in interventions.items():
            values[names.index(name)] = _number(value, "intervention")
        batch = _lib.wg_table_sample(
            self._handle, n, seed, offset, values.ctypes.data_as(_double_ptr)
        )
        if not batch:
            raise _error()
        try:
            arrays = [
                np.ctypeslib.as_array(_lib.wg_table_data(batch, field), shape=(n * p,))
                .copy()
                .reshape(n, p)
                for field in range(3)
            ]
            missing = (
                np.ctypeslib.as_array(_lib.wg_table_mask(batch), shape=(n * p,))
                .copy()
                .reshape(n, p)
                .astype(bool)
            )
        finally:
            _lib.wg_table_batch_free(batch)
        complete, means, probabilities = arrays
        X = dict(rows=n, schema=[], columns=[])
        for j, c in enumerate(columns):
            if c["name"] in targets:
                continue
            strings = c["distribution"] == "categorical"
            if strings:
                data = [
                    None if missing[i, j] else c["categories"][int(complete[i, j])]
                    for i in range(n)
                ]
            else:
                data = complete[:, j].copy()
                data[missing[:, j]] = np.nan
            X["schema"].append(
                dict(
                    id=c["name"], name=c["name"], dtype="utf8" if strings else "float64"
                )
            )
            X["columns"].append(
                dict(data=data, validity=np.packbits(~missing[:, j], bitorder="little"))
            )
        y = complete[:, [names.index(t) for t in targets]].copy() if targets else None
        if len(targets) == 1:
            y = y[:, 0].copy()
        return dict(
            X=X,
            y=y,
            truth=dict(
                values=complete,
                structural_mean=means,
                missing_probability=probabilities,
                missing=missing,
                names=names,
            ),
            metadata=dict(
                recipe=self.recipe,
                sample_seed=seed,
                offset=offset,
                n_samples=n,
                interventions=deepcopy(interventions),
            ),
        )

    def dispose(self):
        if self._handle:
            _lib.wg_table_free(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.dispose()

    def __del__(self):
        self.dispose()
