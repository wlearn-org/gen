"""Shared portable examples using the canonical recipe spelling."""

from copy import deepcopy
from importlib.resources import files
import json
import re

_DATA = json.loads(
    files(__package__).joinpath("catalog.json").read_text(encoding="utf-8")
)

_ENTRIES = _DATA["catalog"]
_COMPONENTS = _DATA["components"]


def catalog():
    """Return a fresh copy of the named examples and their sample settings."""
    return deepcopy(_ENTRIES)


def _preset(name, generator, overrides):
    if (
        not isinstance(name, str)
        or _ENTRIES.get(name, {}).get("generator") != generator
    ):
        raise ValueError(f"Expected a {generator} preset")
    params = deepcopy(_ENTRIES[name]["params"])
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(params.get(key), dict):
            params[key].update(value)
        else:
            params[key] = value
    return params


def _entry(name):
    if not isinstance(name, str) or name not in _ENTRIES:
        raise ValueError("Unknown catalog entry")
    return _ENTRIES[name]


def capabilities(process):
    """Report portable truth query names, intervention support and offset unit."""
    recipe = process.recipe
    name, p = recipe["generator"], recipe["params"]
    c = _DATA["contracts"]
    entry = _ENTRIES.get(name, {})
    unit, queries = entry.get("unit", "rows"), []
    if entry.get("generator") == "dense":
        if name in c["mean"]:
            queries = c["regressionQueries"]
        if name == "classification" or (
            p.get("sampling") == "iid" and name in c["posterior"]
        ):
            queries = c["classQueries"]
    elif name == "survival":
        queries = c["survivalQueries"]
    elif name == "function":
        queries = [
            "probabilities" if p["task"] == "classification" else "mean",
            "contributions",
        ]
    elif name == "series":
        unit = "ticks"
    return dict(queries=list(queries), interventions=name == "table", offset_unit=unit)


def _keywords(params):
    return {re.sub(r"([A-Z])", r"_\1", k).lower(): v for k, v in params.items()}


def from_catalog(name, **overrides):
    """Construct a process by catalog name using Python constructor keywords."""
    from . import (
        Generator,
        TableGenerator,
        ClusterGenerator,
        SeriesGenerator,
        RankingGenerator,
        SurvivalGenerator,
        SequenceGenerator,
        DriftGenerator,
        GroupedGenerator,
        LongitudinalGenerator,
        SparseGenerator,
        FunctionGenerator,
        ShiftGenerator,
    )

    kind = _entry(name)["generator"]
    if kind == "contaminate":
        raise ValueError("Use sample_catalog with a matrix for contamination")
    if kind == "dense":
        return Generator(name, **overrides)
    if kind == "series":
        return SeriesGenerator.preset(name, **overrides)
    if kind == "table":
        return TableGenerator.preset(name, **overrides)
    constructor = {
        "uplift": TableGenerator.uplift,
        "clusters": ClusterGenerator,
        "bayesError": ClusterGenerator.from_bayes_error,
        "survival": SurvivalGenerator,
        "ranking": RankingGenerator,
        "sequence": SequenceGenerator,
        "grouped": GroupedGenerator,
        "drift": DriftGenerator,
        "longitudinal": LongitudinalGenerator,
        "function": FunctionGenerator,
        "sparse": SparseGenerator,
        "shift": ShiftGenerator,
    }[kind]
    params = _keywords(_entry(name)["params"])
    return constructor(**(params | overrides))


def sample_catalog(name, *, params=None, sample=None, seed=0, offset=None):
    """Run a named example, overriding its constructor and draw separately."""
    from . import contaminate
    from ._runtime import _known

    entry = _entry(name)
    unit, defaults = entry["unit"], entry["sample"]
    params = {} if params is None else params
    if not isinstance(params, dict):
        raise ValueError("Expected parameters")
    if unit == "matrix":
        if sample is None or offset is not None or "seed" in params:
            raise ValueError(
                "Contamination requires a matrix, with seed provided separately"
            )
        return contaminate(sample, seed=seed, **(entry["params"] | params))
    draw = dict(seed=seed)
    if offset is not None:
        draw["offset"] = offset
    with from_catalog(name, **params) as process:
        if unit == "ticks":
            settings = {} if sample is None else sample
            _known(settings, ("history", "horizon", "levels"), "series sample")
            return process.sample(**(defaults | settings), **draw)
        if sample is None:
            sample = defaults.get(
                "nSamples", defaults.get("groupSizes", defaults.get("pairs"))
            )
        return process.sample(sample, **draw)
