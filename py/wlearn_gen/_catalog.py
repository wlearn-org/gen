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


def _process_types():
    # Constructors import catalog defaults while the package is loading.
    from . import (
        ClusterGenerator,
        DriftGenerator,
        FunctionGenerator,
        GroupedGenerator,
        LongitudinalGenerator,
        RankingGenerator,
        SequenceGenerator,
        SeriesGenerator,
        ShiftGenerator,
        SparseGenerator,
        SurvivalGenerator,
        TableGenerator,
    )

    return {
        "table": TableGenerator,
        "clusters": ClusterGenerator,
        "series": SeriesGenerator,
        "survival": SurvivalGenerator,
        "ranking": RankingGenerator,
        "sequence": SequenceGenerator,
        "grouped": GroupedGenerator,
        "drift": DriftGenerator,
        "longitudinal": LongitudinalGenerator,
        "function": FunctionGenerator,
        "sparse": SparseGenerator,
        "shift": ShiftGenerator,
    }


def from_recipe(recipe):
    """Restore a generator from its resolved recipe, without applying a preset."""
    from . import Generator, generators

    name = recipe.get("generator") if isinstance(recipe, dict) else None
    if not isinstance(name, str):
        raise ValueError("Expected a recipe with a generator name")
    cls = Generator if name in generators else _process_types().get(name)
    if cls is None:
        raise ValueError("Unknown recipe generator")
    return cls.from_recipe(recipe)


def create(name, **overrides):
    """Create a reusable generator. For randomized processes seed fixes its parameters."""
    from . import Generator

    entry = _entry(name)
    kind = entry["generator"]
    if "seed" in overrides and not entry.get("processSeed"):
        raise ValueError(f"{name} has no process seed")
    if kind == "contaminate":
        raise ValueError("Use sample with a matrix for contamination")
    if kind == "dense":
        return Generator(name, **overrides)
    types = _process_types()
    if kind in ("series", "table"):
        return types[kind].preset(name, **overrides)
    if kind == "uplift":
        constructor = types["table"].uplift
    elif kind == "bayesError":
        constructor = types["clusters"].from_bayes_error
    else:
        constructor = types[kind]
    return constructor(**(_keywords(entry["params"]) | overrides))


def sample(name, n=None, *, seed=0, process_seed=None, offset=None, **options):
    """Draw once. seed selects observations and process_seed fixes parameters.

    Pass a row or pair count, group sizes, or a matrix for contamination.
    Series use history and horizon keywords. Omitted sizes use catalog defaults.
    """
    from . import contaminate

    entry = _entry(name)
    unit, defaults = entry["unit"], entry["sample"]
    if unit == "matrix":
        if n is None or offset is not None or process_seed is not None:
            raise ValueError(
                "Contamination requires a matrix without offset or process_seed"
            )
        return contaminate(n, seed=seed, **(entry["params"] | options))
    if process_seed is not None:
        options["seed"] = process_seed
    draw = dict(seed=seed)
    if offset is not None:
        draw["offset"] = offset
    if unit == "ticks" and n is not None:
        raise ValueError("Use history and horizon for a series")
    for key in ("history", "horizon", "levels", "interventions"):
        if key not in options:
            continue
        if key == "interventions":
            if entry["generator"] not in ("table", "uplift"):
                raise ValueError("Interventions require a table")
        elif unit != "ticks":
            raise ValueError(f"{key} requires a series")
        draw[key] = options.pop(key)
    if "domain" in options and entry["generator"] != "shift":
        raise ValueError("domain requires a shift generator")
    with create(name, **options) as process:
        if unit == "ticks":
            return process.sample(**(defaults | draw))
        if n is None:
            n = defaults.get(
                "nSamples", defaults.get("groupSizes", defaults.get("pairs"))
            )
        return process.sample(n, **draw)
