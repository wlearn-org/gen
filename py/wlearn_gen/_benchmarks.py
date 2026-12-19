"""Controlled changes in labels, sequence direction and repeated observations."""

import ctypes as ct
import numpy as np
from ._catalog import _ENTRIES, _COMPONENTS
from ._runtime import (
    _Task,
    _lib,
    _integer,
    _number,
    _error,
    _params,
    _pointer,
    _double_ptr,
    _group_sizes,
)

_lib.wg_benchmark_check.argtypes = [ct.c_int32, _double_ptr, ct.c_int32]
_ROW_ARGS = [
    _double_ptr,
    ct.c_int32,
    ct.c_uint32,
    ct.c_uint32,
    _double_ptr,
    _double_ptr,
]
_lib.wg_drift_extended.argtypes = [
    _double_ptr,
    ct.c_int32,
    ct.c_int32,
    ct.c_int32,
    *_ROW_ARGS[2:],
]
_lib.wg_sequence_sample.argtypes = _ROW_ARGS
_lib.wg_sequence_extended.argtypes = _ROW_ARGS
_lib.wg_grouped_sample.argtypes = [_double_ptr, _double_ptr, ct.c_int32, *_ROW_ARGS[1:]]
_lib.wg_longitudinal_sample.argtypes = _lib.wg_grouped_sample.argtypes

_UNSET = object()
_CHOICES = {
    "kind": {"threshold": 1, "regression": 2, "covariate": 3},
    "assignment": {"group": 0, "subject": 1},
}


class _Benchmark(_Task):
    _extras = ()
    _aliases = {}
    _version = 5

    @classmethod
    def _layout(cls, params):
        if isinstance(params, dict) and any(k in params for k in cls._extras):
            return 6, (*cls._keys, *cls._extras)
        return cls._version, cls._keys

    def _init(self, params):
        version, keys = self._layout(params)
        packed = np.empty(len(keys))
        resolved = {}
        for i, key in enumerate(keys):
            value = params[key]
            if key in _CHOICES:
                if not isinstance(value, str) or value not in _CHOICES[key]:
                    raise ValueError("Invalid " + key)
                packed[i] = _CHOICES[key][value]
                resolved[key] = value
            else:
                resolved[key] = packed[i] = _number(value, key)
        if not _lib.wg_benchmark_check(self._kind, _pointer(packed), packed.size):
            raise _error()
        self._packed = packed
        self._recipe = dict(version=version, generator=self._name, params=resolved)

    @classmethod
    def from_recipe(cls, recipe):
        options = recipe.get("params") if isinstance(recipe, dict) else None
        version, keys = cls._layout(options)
        params = _params(recipe, cls._name, keys, version=version)
        return cls(**{cls._aliases.get(k, k): v for k, v in params.items()})

    def _sample(self, seed, offset):
        self._check()
        seed = _integer(seed, 0, 0xFFFFFFFF, "seed")
        offset = _integer(offset, 0, 0xFFFFFFFF, "offset")
        return dict(recipe=self.recipe, sample_seed=seed, offset=offset)


class DriftGenerator(_Benchmark):
    """Binary or continuous responses with a shared drift schedule."""

    _name, _kind = "drift", 0
    _schedule = ("position", "width", "period")
    _keys = (*_schedule, "slope", "flip")
    _variants = {
        "threshold": ("threshold", "nextThreshold", "flip"),
        "regression": ("slope", "nextSlope", "noise"),
        "covariate": ("slope", "shift", "flip"),
    }
    _defaults = _ENTRIES[_name]["params"]
    _aliases = {"nextSlope": "next_slope", "nextThreshold": "next_threshold"}

    @classmethod
    def _layout(cls, params):
        if not isinstance(params, dict) or "kind" not in params:
            return 5, cls._keys
        kind = params["kind"]
        if not isinstance(kind, str) or kind not in cls._variants:
            raise ValueError("Unknown drift kind")
        return 8, (*cls._schedule, "kind", *cls._variants[kind])

    def __init__(
        self,
        *,
        position=_defaults["position"],
        width=_defaults["width"],
        period=_defaults["period"],
        kind=_UNSET,
        slope=_UNSET,
        flip=_UNSET,
        threshold=_UNSET,
        next_threshold=_UNSET,
        next_slope=_UNSET,
        noise=_UNSET,
        shift=_UNSET,
    ):
        options = dict(
            kind=kind,
            slope=slope,
            flip=flip,
            threshold=threshold,
            nextThreshold=next_threshold,
            nextSlope=next_slope,
            noise=noise,
            shift=shift,
        )
        supplied = {k: v for k, v in options.items() if v is not _UNSET}
        _, keys = self._layout(supplied)
        if any(k not in keys for k in supplied):
            raise ValueError("Parameter does not apply to this drift kind")
        entry = "drift" if kind is _UNSET else kind + "Drift"
        self._init(
            {
                **_ENTRIES[entry]["params"],
                **supplied,
                "position": position,
                "width": width,
                "period": period,
            }
        )

    def sample(self, n_samples, *, seed=0, offset=0):
        meta = self._sample(seed, offset)
        kind = meta["recipe"]["params"].get("kind")
        cols = 3 if kind == "threshold" else 1
        n = _integer(n_samples, 1, 33554432 // (4 + cols), "n_samples")
        if meta["offset"] + n > 2**32:
            raise ValueError("Invalid drift row range")
        x, out = np.empty((n, cols)), np.empty((4, n))
        if not _lib.wg_drift_extended(
            _pointer(self._packed),
            self._packed.size,
            n,
            cols,
            meta["sample_seed"],
            meta["offset"],
            _pointer(x),
            _pointer(out),
        ):
            raise _error()
        meta["n_samples"] = n
        if kind == "regression":
            y = out[0].copy()
            truth = dict(mean=out[1], slope=out[2], mix=out[3])
        else:
            y = out[0].astype(np.int32)
            truth = dict(
                clean_target=out[1].astype(np.int32), probability=out[2], mix=out[3]
            )
        return dict(X=x, y=y, truth=truth, metadata=meta)


class SequenceGenerator(_Benchmark):
    """Paired sequences with time reversal or a delayed response on another channel."""

    _name, _kind = "sequence", 1
    _extras = ("delay", "distractors", "distractorAmplitude")
    _aliases = {"distractorAmplitude": "distractor_amplitude"}
    _keys = ("length", "channels", "channel", "width", "amplitude", "noise")
    _defaults = _ENTRIES[_name]["params"]

    def __init__(
        self,
        *,
        length=_defaults["length"],
        channels=_defaults["channels"],
        channel=_defaults["channel"],
        width=_defaults["width"],
        amplitude=_defaults["amplitude"],
        noise=_defaults["noise"],
        delay=_UNSET,
        distractors=_UNSET,
        distractor_amplitude=_UNSET,
    ):
        kwargs = dict(
            delay=delay,
            distractors=distractors,
            distractorAmplitude=distractor_amplitude,
        )
        supplied = {key: value for key, value in kwargs.items() if value is not _UNSET}
        self._init(
            dict(
                **(_COMPONENTS["sequenceExtras"] | supplied if supplied else {}),
                length=length,
                channels=channels,
                channel=channel,
                width=width,
                amplitude=amplitude,
                noise=noise,
            )
        )

    def sample(self, pairs, *, seed=0, offset=0):
        pairs = _integer(pairs, 1, 2**31 - 1, "pairs")
        meta = self._sample(seed, offset)
        n = pairs * 2
        length, channels = map(int, self._packed[:2])
        if n * (length * channels + 3) > 33554432 or meta["offset"] + pairs > 2**31:
            raise ValueError("Invalid sequence range or allocation exceeds 256 MiB")
        x, out = np.empty((n, length, channels)), np.empty((3, n))
        sample = (
            _lib.wg_sequence_extended
            if self._packed.size == 9
            else _lib.wg_sequence_sample
        )
        if not sample(
            _pointer(self._packed),
            pairs,
            meta["sample_seed"],
            meta["offset"],
            _pointer(x),
            _pointer(out),
        ):
            raise _error()
        meta.update(n_samples=n, pairs=pairs)
        truth = dict(start=out[2].astype(np.int32))
        if self._packed.size == 9 and self._packed[6]:
            truth["response_start"] = truth["start"] + int(self._packed[6])
            truth["response_channel"] = (int(self._packed[2]) + 1) % channels
        return dict(
            X=x,
            y=out[0].astype(np.int32),
            groups=out[1].astype(np.int32),
            truth=truth,
            metadata=meta,
        )


class GroupedGenerator(_Benchmark):
    """Repeated observations with normal random intercepts and slopes."""

    _name, _kind = "grouped", 2
    _keys = ("slope", "interceptSd", "slopeSd", "noise")
    _aliases = {"interceptSd": "intercept_sd", "slopeSd": "slope_sd"}
    _defaults = _ENTRIES[_name]["params"]

    def __init__(
        self,
        *,
        slope=_defaults["slope"],
        intercept_sd=_defaults["interceptSd"],
        slope_sd=_defaults["slopeSd"],
        noise=_defaults["noise"],
    ):
        self._init(
            dict(slope=slope, interceptSd=intercept_sd, slopeSd=slope_sd, noise=noise)
        )

    def sample(self, group_sizes, *, seed=0, offset=0):
        meta = self._sample(seed, offset)
        offset = meta["offset"]
        sizes, n = _group_sizes(group_sizes, offset)
        counts = np.asarray(sizes, dtype=np.float64)
        x, out = np.empty((n, 1)), np.empty((4, n))
        if not _lib.wg_grouped_sample(
            _pointer(self._packed),
            _pointer(counts),
            len(sizes),
            n,
            meta["sample_seed"],
            offset,
            _pointer(x),
            _pointer(out),
        ):
            raise _error()
        meta.update(n_samples=n, group_sizes=sizes)
        return dict(
            X=x,
            y=out[0],
            groups=out[1].astype(np.int32),
            truth=dict(group_mean=out[2], population_mean=out[3]),
            metadata=meta,
        )


class LongitudinalGenerator(_Benchmark):
    """Repeated visits nested within subjects and randomized groups."""

    _name, _kind, _version = "longitudinal", 3, 8
    _keys = (
        *GroupedGenerator._keys,
        "visits",
        "subjectSd",
        "timeSlope",
        "effect",
        "heterogeneity",
        "missing",
        "dropout",
        "assignment",
    )
    _aliases = {
        **GroupedGenerator._aliases,
        "subjectSd": "subject_sd",
        "timeSlope": "time_slope",
    }
    _defaults = _ENTRIES[_name]["params"]

    def __init__(
        self,
        *,
        slope=_defaults["slope"],
        intercept_sd=_defaults["interceptSd"],
        slope_sd=_defaults["slopeSd"],
        noise=_defaults["noise"],
        visits=_defaults["visits"],
        subject_sd=_defaults["subjectSd"],
        time_slope=_defaults["timeSlope"],
        effect=_defaults["effect"],
        heterogeneity=_defaults["heterogeneity"],
        missing=_defaults["missing"],
        dropout=_defaults["dropout"],
        assignment=_defaults["assignment"],
    ):
        self._init(
            dict(
                slope=slope,
                interceptSd=intercept_sd,
                slopeSd=slope_sd,
                noise=noise,
                visits=visits,
                subjectSd=subject_sd,
                timeSlope=time_slope,
                effect=effect,
                heterogeneity=heterogeneity,
                missing=missing,
                dropout=dropout,
                assignment=assignment,
            )
        )

    def sample(self, group_sizes, *, seed=0, offset=0):
        meta = self._sample(seed, offset)
        visits = int(meta["recipe"]["params"]["visits"])
        sizes, subjects = _group_sizes(group_sizes, meta["offset"], 16 * visits)
        counts = np.asarray(sizes, dtype=np.float64)
        n = subjects * visits
        x, out = np.empty((n, 2)), np.empty((13, n))
        if not _lib.wg_longitudinal_sample(
            _pointer(self._packed),
            _pointer(counts),
            len(sizes),
            n,
            meta["sample_seed"],
            meta["offset"],
            _pointer(x),
            _pointer(out),
        ):
            raise _error()
        meta.update(n_samples=n, group_sizes=sizes)
        # Keep the answer key out of the observed outcome's ndarray.base.
        return dict(
            X=x,
            y=out[0].copy(),
            groups=out[1].astype(np.int32),
            subjects=out[2].astype(np.int64),
            treatment=out[3].astype(np.int32),
            truth=dict(
                population_mean=out[4],
                group_mean=out[5],
                subject_mean=out[6],
                y0=out[7],
                y1=out[8],
                effect=out[9],
                missing=out[10].astype(bool),
                dropped=out[11].astype(bool),
                observation_probability=out[12],
            ),
            metadata=meta,
        )
