"""Paired factorial experiments on existing process recipes."""

from copy import deepcopy
from itertools import product

from ._runtime import _integer


def _replace(params, path, value):
    obj = params
    for i, key in enumerate(path):
        if isinstance(obj, list) and key.isascii() and key.isdecimal():
            if len(key) > 10 or str(int(key)) != key or int(key) >= len(obj):
                raise ValueError("Invalid sweep index")
            key = int(key)
        elif not isinstance(obj, dict) or key not in obj:
            raise ValueError("Unknown sweep parameter")
        if i == len(path) - 1:
            obj[key] = value
        else:
            obj = obj[key]


def sweep_grid(generator, axes, *, sample, seeds=(0,), offset=None):
    """Lazy Cartesian product in insertion order, with seeds varying fastest."""
    if (
        not isinstance(axes, dict)
        or not axes
        or not all(isinstance(k, str) and k for k in axes)
    ):
        raise ValueError("Expected nonempty axes")
    for key, values in axes.items():
        if (
            not isinstance(values, (list, tuple))
            or not values
            or any(other.startswith(key + ".") for other in axes)
        ):
            raise ValueError("Expected nonempty, disjoint axes")
    paths = {k: k.split(".") for k in axes}
    if not isinstance(seeds, (list, tuple)) or not seeds:
        raise ValueError("Expected nonempty seeds")
    repeats = [_integer(seed, 0, 0xFFFFFFFF, "seed") for seed in seeds]
    if len(set(repeats)) != len(repeats):
        raise ValueError("Expected distinct seeds")
    series = generator.recipe["generator"] == "series"
    if series and (not isinstance(sample, dict) or "seed" in sample):
        raise ValueError("Pass sample seeds via seeds")
    if series and offset is not None and "offset" in sample:
        raise ValueError("Provide offset only once")
    draw = {} if offset is None else dict(offset=offset)
    sample = deepcopy(sample)
    for point in product(*deepcopy(axes).values()):
        recipe = generator.recipe
        for path, value in zip(paths.values(), point):
            _replace(recipe["params"], path, value)
        with type(generator).from_recipe(recipe) as process:
            for seed in repeats:
                data = (
                    process.sample(**sample, seed=seed, **draw)
                    if series
                    else process.sample(sample, seed=seed, **draw)
                )
                yield dict(values=dict(zip(paths, deepcopy(point))), seed=seed, data=data)


def sweep(generator, parameter, values, *, sample, seeds=(0,), offset=None):
    """Yield one draw for each value and seed using portable recipe keys."""
    if not isinstance(parameter, str):
        raise ValueError("Expected a parameter path")
    for row in sweep_grid(
        generator, {parameter: values}, sample=sample, seeds=seeds, offset=offset
    ):
        yield dict(value=row["values"][parameter], seed=row["seed"], data=row["data"])
