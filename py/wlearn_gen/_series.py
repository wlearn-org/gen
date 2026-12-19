"""Regular time series and panels. Simulation and forecast laws live in C11."""

import ctypes as ct
import numpy as np
from ._catalog import _preset, _COMPONENTS
from ._runtime import (
    _lib,
    _ptr,
    _double_ptr,
    _pointer,
    _Task,
    _error,
    _integer,
    _known,
    _number,
    _params,
    _vector,
)

_lib.wg_series_check.argtypes = [_double_ptr, ct.c_int32]
_lib.wg_series_sample.argtypes = [
    _double_ptr,
    ct.c_int32,
    ct.c_int32,
    ct.c_int32,
    ct.c_uint32,
    ct.c_uint32,
    _double_ptr,
    ct.c_int32,
]
_lib.wg_series_sample.restype = _ptr
_lib.wg_series_data.argtypes = [_ptr, ct.c_int32, ct.c_int32]
_lib.wg_series_data.restype = _double_ptr
_lib.wg_series_free.argtypes = [_ptr]
_lib.wg_series_free.restype = None
_FAULT_KINDS = ("spike", "gap", "bias")
_KEYS = (
    "series",
    "trend",
    "cycles",
    "residual",
    "events",
    "faults",
    "demand",
    "link",
    "volatility",
)


def _stream(name):
    if not isinstance(name, str) or not 1 <= len(name) <= 256:
        raise ValueError("Invalid series name")
    raw = name.encode("utf-8")
    if len(raw) > 256:
        raise ValueError("Series name exceeds 256 bytes")
    # Same UTF-8 FNV-1a as JS. C rejects collisions inside a panel.
    key = 2166136261
    for byte in raw:
        key = ((key ^ byte) * 16777619) & 0xFFFFFFFF
    return key


def _component(name, value):
    defaults = _COMPONENTS[name]
    _known(value, defaults, name)
    result = {**defaults, **value}
    for key, v in result.items():
        if key == "kind":
            if v != defaults[key]:
                raise ValueError("Invalid residual kind")
        elif key == "knownFuture":
            if not isinstance(v, bool):
                raise ValueError("Expected boolean knownFuture")
        else:
            result[key] = _number(v, key)
    return result


def _parts(items, limit, kinds=None, series=None):
    if not isinstance(items, list) or len(items) > limit:
        raise ValueError("Invalid series components")
    if kinds is None:
        return [_component("cycle", c) for c in items]
    result = []
    for item in items:
        if not isinstance(item, dict) or item.get("kind") not in kinds:
            raise ValueError("Unknown series component")
        args = item.copy()
        kind = args.pop("kind")
        part = dict(kind=kind)
        if series is not None and "seriesId" in args:
            target = args.pop("seriesId")
            if not isinstance(target, str) or target not in series:
                raise ValueError("Unknown fault seriesId")
            part["seriesId"] = target
        result.append({**part, **_component(kind, args)})
    return result


def _local_trend(trend):
    return isinstance(trend, dict) and ("levelSd" in trend or "slopeSd" in trend)


def _extended(options):
    r, d = options.get("residual"), options.get("demand")
    return (
        _local_trend(options.get("trend"))
        or "volatility" in options
        or "link" in options
        or (isinstance(r, dict) and r.get("kind") in ("arma", "var"))
        or (isinstance(d, dict) and "hazards" in d)
    )


def _extended_faults(faults):
    return isinstance(faults, list) and any(
        isinstance(f, dict) and (f.get("kind") == "bias" or "seriesId" in f)
        for f in faults
    )


def _version(options):
    if not isinstance(options, dict):
        return 5
    if _local_trend(options.get("trend")):
        return 9
    if _extended_faults(options.get("faults")):
        return 7
    return 6 if _extended(options) else 5


def _residual(r, k):
    if isinstance(r, dict) and r.get("kind") == "var":
        params = dict(r)
        lag = params.pop("lag", None)
        if (
            k > 16
            or not isinstance(lag, (list, tuple, np.ndarray))
            or np.ndim(lag) != 2
            or len(lag) != k
        ):
            raise ValueError("Expected a square lag matrix with up to 16 series")
        rows = [_vector(row, k, "lag") for row in lag]
        if any(len(row) != k for row in rows):
            raise ValueError("Expected a square lag matrix")
        return dict(**_component("var", params), lag=rows)
    return _component(
        "arma" if isinstance(r, dict) and r.get("kind") == "arma" else "residual", r
    )


def _config(options):
    count = "demand" in options
    _known(options, ("series", "demand", "faults") if count else _KEYS, "series")
    names = options.get("series", ["y"])
    if not isinstance(names, list) or not 1 <= len(names) <= 256:
        raise ValueError("Expected 1..256 series")
    ids = [_stream(name) for name in names]
    faults = _parts(options.get("faults", []), 32, _FAULT_KINDS, names)
    params = dict(series=list(names), faults=faults)
    packed = [int(count)]
    cycles, events = [], []
    extended = _extended(options)
    if count and extended:
        values = dict(options["demand"])
        hazards = _vector(values.pop("hazards"), 64, "hazards")
        d = params["demand"] = dict(**_component("renewal", values), hazards=hazards)
        packed.extend([0, 0, 0, 0, 0, 0, d["meanSize"], 0])
    elif count:
        d = params["demand"] = _component("demand", options["demand"])
        packed.extend(
            [0, 0, 0, 0, 0, d["probability"], d["meanSize"], d["persistence"]]
        )
    else:
        trend = options.get("trend", {})
        t = params["trend"] = _component(
            "localTrend" if _local_trend(trend) else "trend", trend
        )
        r = params["residual"] = _residual(options.get("residual", {}), len(ids))
        if extended:
            link = params["link"] = options.get("link", "identity")
            volatility = options.get("volatility", [])
            if (
                link not in ("identity", "log")
                or not isinstance(volatility, list)
                or len(volatility) > 32
            ):
                raise ValueError("Invalid link or volatility")
            params["volatility"] = [_component("volatility", v) for v in volatility]
        cycles = params["cycles"] = _parts(options.get("cycles", []), 16)
        events = params["events"] = _parts(
            options.get("events", []), 32, ("step", "hinge", "pulse")
        )
        packed.extend(
            [t["level"], t["slope"], r.get("phi", 0), r["sd"], r["common"], 0, 1, 0]
        )
    packed.extend([len(ids), len(cycles), len(events), len(faults), *ids])
    for c in cycles:
        packed.extend([c["period"], c["amplitude"], c["phase"]])
    for e in events:
        packed.extend(
            [
                ("step", "hinge", "pulse").index(e["kind"]),
                e["at"],
                e.get("duration", 1),
                e.get("every", 0),
                e["effect"],
                e["knownFuture"],
            ]
        )
    for f in faults:
        code = _FAULT_KINDS.index(f["kind"])
        if "seriesId" in f:
            code += len(_FAULT_KINDS)
        packed.extend([code, f["at"], f.get("duration", 1), f.get("effect", 0)])
        if "seriesId" in f:
            packed.append(ids[names.index(f["seriesId"])])
    if extended:
        r = params.get("residual", {})
        volatility = params.get("volatility", [])
        hazards = params.get("demand", {}).get("hazards", [])
        packed.extend(
            [
                ("ar1", "arma", "var").index(r.get("kind", "ar1")),
                r.get("theta", 0),
                params.get("link") == "log",
                len(volatility),
                len(hazards),
            ]
        )
        for v in volatility:
            packed.extend([v["at"], v["sd"]])
        packed.extend(hazards)
        for row in r.get("lag", []):
            packed.extend(row)
        if _local_trend(params.get("trend")):
            packed.extend([params["trend"]["levelSd"], params["trend"]["slopeSd"]])
    return params, np.array(packed, dtype=np.float64)


def _unpack(batch, params, meta):
    names = params["series"]
    k = len(names)
    events = params.get("events", [])
    known = sum(e["knownFuture"] for e in events)
    history, horizon, offset = meta["history"], meta["horizon"], meta["offset"]
    n, nq = history + horizon, len(meta["levels"])

    def read(field, *shape, dtype=float):
        # C checks the expected size against its own field layout before copying.
        ptr = _lib.wg_series_data(batch, field, int(np.prod(shape)))
        if not ptr:
            raise _error()
        return np.ctypeslib.as_array(ptr, shape=shape).astype(dtype, copy=True)

    observed = read(1, k, n)
    covariates = read(5, n, known) if known else None
    records = []
    for i, name in enumerate(names):
        # Copy the prefix so ndarray.base cannot disclose future outcomes.
        record = dict(
            series_id=name,
            time=np.arange(offset, offset + history),
            y=observed[i, :history].copy(),
        )
        if known:
            record.update(X=covariates[:history].copy(), known_future=[True] * known)
        records.append(record)
    inputs = dict(history=dict(series=records))
    if known:
        inputs["Xfuture"] = np.tile(covariates[history:], (k, 1))

    def forecast(first, rows):
        return dict(
            outcomes=read(first, rows),
            mean=read(first + 1, rows),
            variance=read(first + 2, rows),
            quantiles=read(first + 3, rows, nq),
        )

    truth = dict(
        clean=read(0, k, n),
        observed=observed,
        signal=read(2, k, n),
        missing=read(3, k, n, dtype=bool),
        spike=read(4, k, n, dtype=bool),
        **forecast(6, k * horizon),
    )
    if "demand" in params:
        truth["arrival_probability"] = read(14, k * horizon)
    elif params.get("link") != "log":
        truth["aggregate"] = forecast(10, horizon)
    residual = params.get("residual", {})
    if "lag" in residual:
        truth["residual_covariance"] = read(15, horizon, k, k)
    if _local_trend(params.get("trend")):
        truth["trend_level"] = read(19, k, n)
        truth["trend_slope"] = read(20, k, n)
    if _extended_faults(params["faults"]):
        truth["bias"] = read(16, k, n, dtype=bool)
        ticks = read(17, len(params["faults"]), 2)
        intervals = []
        for index, (start, end) in enumerate(ticks):
            if start == end:
                continue
            f = params["faults"][index]
            row = dict(index=index, kind=f["kind"], start=int(start), end=int(end))
            if "seriesId" in f:
                row["series_id"] = f["seriesId"]
            intervals.append(row)
        truth["fault_intervals"] = intervals
    truth["conditioning"] = "latent" if read(18, 1)[0] else "history"
    return dict(inputs=inputs, truth=truth, metadata=meta)


class SeriesGenerator(_Task):
    """Simulate an aligned panel with a separate forecast answer key."""

    def __init__(self, **options):
        params, self._packed = _config(options)
        if not _lib.wg_series_check(_pointer(self._packed), self._packed.size):
            raise _error()
        self._recipe = dict(version=_version(params), generator="series", params=params)

    @classmethod
    def from_recipe(cls, recipe):
        options = recipe.get("params") if isinstance(recipe, dict) else None
        return cls(**_params(recipe, "series", _KEYS, version=_version(options)))

    @classmethod
    def preset(cls, name, **overrides):
        return cls(**_preset(name, "series", overrides))

    def sample(self, *, history, horizon, seed=0, offset=0, levels=(0.05, 0.5, 0.95)):
        self._check()
        history = _integer(history, 1, 1048576, "history")
        horizon = _integer(horizon, 1, 1048576, "horizon")
        seed = _integer(seed, 0, 0xFFFFFFFF, "seed")
        offset = _integer(offset, 0, 0xFFFFFFFF, "offset")
        q = np.array(_vector(levels, 128, "levels"), dtype=np.float64)
        batch = _lib.wg_series_sample(
            _pointer(self._packed),
            self._packed.size,
            history,
            horizon,
            seed,
            offset,
            _pointer(q),
            q.size,
        )
        if not batch:
            raise _error()
        try:
            meta = dict(
                recipe=self.recipe,
                sample_seed=seed,
                offset=offset,
                history=history,
                horizon=horizon,
                levels=q.tolist(),
            )
            return _unpack(batch, self._recipe["params"], meta)
        finally:
            _lib.wg_series_free(batch)
