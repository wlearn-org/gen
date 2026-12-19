"""Mixed tables; all sampling and missingness calculations run in C."""

import ctypes as ct
from copy import deepcopy
import numpy as np
from ._runtime import _lib, _ptr, _double_ptr, _known, _integer, _number, _error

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
_lib.wg_table_new_streams.argtypes = [*_lib.wg_table_new.argtypes, ct.POINTER(ct.c_uint32)]
_lib.wg_table_new_streams.restype = _ptr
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


class TableGenerator:
    """Fixed mixed-column process with row-addressed sampling and explicit truth."""

    def __init__(
        self, columns, *, correlation=None, targets=None, features=None, treatment=None
    ):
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
        streams = None
        if any("stream" in c for c in columns):
            streams = (ct.c_uint32 * p)(
                *(_integer(c.get("stream"), 0, 0xFFFFFFFF, "stream") for c in columns)
            )
        config = (_Column * p)()
        effects = np.zeros((p, p))
        weights = []
        resolved = []
        for j, c in enumerate(columns):
            _known(
                c,
                (
                    "name",
                    "stream",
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
                    **({"stream": streams[j]} if streams is not None else {}),
                    location=location,
                    scale=scale,
                    rate=rate,
                    parents=parents,
                    missing=missing,
                    **({"weights": w} if w else {}),
                    **({"categories": categories} if d == 7 else {}),
                )
            )
        roles = {}
        if features is not None:
            if (
                not isinstance(features, list)
                or not features
                or any(
                    not isinstance(n, str) or n not in names or n in targets
                    for n in features
                )
                or len(set(features)) != len(features)
            ):
                raise ValueError("Expected distinct non-target features")
            roles["features"] = features.copy()
        if treatment is not None:
            if not isinstance(treatment, str) or treatment not in names:
                raise ValueError("Unknown treatment")
            t = names.index(treatment)
            # Guard against post-treatment leakage through MAR masks as well.
            if (
                not features
                or len(targets) != 1
                or names.index(targets[0]) <= t
                or resolved[t]["distribution"] != "binary"
                or resolved[t]["missing"]["rate"] != 0
                or any(
                    names.index(n) >= t
                    or resolved[names.index(n)]["missing"].get("driver") in names[t:]
                    for n in features
                )
            ):
                raise ValueError(
                    "Expected explicit pretreatment features, a fully observed binary treatment and one later outcome"
                )
            roles["treatment"] = treatment
        w = np.asarray(weights, dtype=np.float64)
        handle = _lib.wg_table_new_streams(
            config,
            p,
            effects.ctypes.data_as(_double_ptr),
            correlation.ctypes.data_as(_double_ptr),
            w.ctypes.data_as(_double_ptr),
            len(w),
            streams,
        )
        if not handle:
            raise _error()
        self._handle = handle
        self._recipe = dict(
            version=5 if streams is not None else 4 if roles else 3,
            generator="table",
            params=dict(
                columns=resolved,
                correlation=correlation.tolist(),
                targets=targets,
                **roles,
            ),
        )

    @property
    def recipe(self):
        return deepcopy(self._recipe)

    @classmethod
    def preset(cls, name, **overrides):
        from ._catalog import _preset
        return cls(**_preset(name, "table", overrides))

    @classmethod
    def uplift(cls, *, selection=1.2, effect=1, heterogeneity=0.75, noise=1):
        """Binary selection with an additive heterogeneous treatment effect."""
        return cls(
            [
                dict(name="x"),
                dict(name="treatment", distribution="binary", parents={"x": selection}),
                dict(
                    name="tau", location=effect, scale=0, parents={"x": heterogeneity}
                ),
                dict(
                    name="gain",
                    function="product",
                    scale=0,
                    parents={"treatment": 1, "tau": 1},
                ),
                dict(name="y", parents={"x": 0.5, "gain": 1}, scale=noise),
            ],
            features=["x"],
            treatment="treatment",
            targets=["y"],
        )

    @classmethod
    def from_recipe(cls, recipe):
        _known(recipe, ("version", "generator", "params"), "recipe")
        if recipe.get("version") not in (3, 4, 5) or recipe.get("generator") != "table":
            raise ValueError("Expected a table recipe version 3, 4 or 5")
        params = recipe.get("params")
        keys = ["columns", "correlation", "targets"]
        if recipe["version"] >= 4:
            keys.extend(["features", "treatment"])
        if recipe["version"] == 4:
            if not isinstance(params, dict) or params.get("features") is None:
                raise ValueError("Missing features")
        _known(params, keys, "recipe parameters")
        if "columns" not in params:
            raise ValueError("Missing columns")
        if not isinstance(params["columns"], list) or any(
            not isinstance(c, dict) or ("stream" in c) != (recipe["version"] == 5)
            for c in params["columns"]
        ):
            raise ValueError("Explicit stream IDs require table recipe version 5")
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
        params = self._recipe["params"]
        for name in params.get("features", [n for n in names if n not in targets]):
            j = names.index(name)
            c = columns[j]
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
        roles = {}
        if "treatment" in params:
            roles["treatment"] = complete[:, names.index(params["treatment"])].astype(
                np.int32
            )
        return dict(
            X=X,
            **roles,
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
        if getattr(self, "_handle", None):
            _lib.wg_table_free(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.dispose()

    def __del__(self):
        self.dispose()
