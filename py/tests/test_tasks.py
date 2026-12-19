import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy import stats

from wlearn_gen import (
    ClusterGenerator,
    Generator,
    TableGenerator,
    SurvivalGenerator,
    RankingGenerator,
)


def test_native_wasm_task_recipes():
    path = Path(__file__).resolve().parents[2] / "test/parity-tasks.js"
    raw = subprocess.check_output([os.environ.get("NODE", "node"), str(path)])
    classes = dict(
        ranking=RankingGenerator,
        survival=SurvivalGenerator,
        table=TableGenerator,
        clusters=ClusterGenerator,
    )
    for case in json.loads(raw):
        recipe = case.pop("recipe")
        name = recipe["generator"]
        with classes[name].from_recipe(recipe) as g:
            assert g.recipe == recipe
            d = g.sample(
                [1, 9, 6, 4] if name == "ranking" else 97, seed=2**32 - 1, offset=49
            )
            fields = {**d, **d["truth"]}
            if name == "survival":
                fields.update(d["y"])
                for key in ["survival", "hazard", "cumulative_hazard", "quantiles"]:
                    grid = [0.8, 0.2] if key == "quantiles" else [3, 0, 1]
                    fields[key] = getattr(g, key)(d["X"], grid)
            if name == "table":
                fields["X"] = d["X"]["columns"][0]["data"]
            for key, values in case.items():
                np.testing.assert_allclose(
                    fields[key].ravel(), values, atol=1e-12, rtol=1e-12
                )


@pytest.mark.parametrize("shape", [0.5, 1, 1.4, 3])
def test_survival_reference_and_chunks(shape):
    beta = [0.6, -0.4, 0]
    with SurvivalGenerator(
        beta, shape=shape, scale=4, censoring=[4, 12], end_time=8
    ) as g:
        d = g.sample(50000, seed=11)
        x, y, truth = d["X"], d["y"], d["truth"]
        eta = x @ beta
        t, c = truth["event_time"], truth["censor_time"]
        np.testing.assert_allclose(truth["log_risk"], eta, atol=1e-14)
        np.testing.assert_array_equal(y["time"], np.minimum(np.minimum(t, c), 8))
        np.testing.assert_array_equal(y["event"], t <= np.minimum(c, 8))
        assert np.all((c >= 4) & (c <= 12))
        residual = np.exp(eta) * (t / 4) ** shape
        assert stats.kstest(residual, "expon").statistic < 0.01
        assert abs(np.corrcoef(residual, c)[0, 1]) < 0.02
        times = np.array([3, 1, 4, 1])
        levels = np.array([0.9, 0.3, 0.01, 0.5])
        ref = stats.weibull_min(shape, scale=4 * np.exp(-eta[:100, None] / shape))
        for method, expected in [
            (g.survival, ref.sf(times)),
            (g.cumulative_hazard, -ref.logsf(times)),
            (g.hazard, np.exp(ref.logpdf(times) - ref.logsf(times))),
        ]:
            np.testing.assert_allclose(method(x[:100], times), expected, rtol=1e-12)
        np.testing.assert_allclose(
            g.quantiles(x[:100], levels), ref.ppf(levels), rtol=1e-12
        )
        assert np.all(g.survival(x[:5], [0]) == 1)
        if shape < 1:
            with pytest.raises(ValueError):
                g.hazard(x[:1], [0])
        else:
            assert np.all(g.hazard(x[:5], [0]) >= 0)
        chunk = g.sample(123, seed=11, offset=7)
        for key in ["y", "truth"]:
            for name in d[key]:
                np.testing.assert_array_equal(chunk[key][name], d[key][name][7:130])
        np.testing.assert_array_equal(chunk["X"], x[7:130])
    with pytest.raises(RuntimeError):
        g.survival(x, [1])


def test_survival_admin_ties_and_extremes():
    g = SurvivalGenerator([1])
    d = g.sample(128)
    assert d["y"]["event"].all() and np.isposinf(d["truth"]["censor_time"]).all()
    with SurvivalGenerator([1], end_time=d["y"]["time"][0]) as capped:
        assert capped.sample(1)["y"]["event"][0] == 1
    with SurvivalGenerator([1], end_time=1e-40) as capped:
        assert not capped.sample(128)["y"]["event"].any()
    np.testing.assert_array_equal(
        g.survival([[-1000], [1000]], [0, 1]), [[1, 1], [1, 0]]
    )
    assert np.isfinite(g.cumulative_hazard([[750]], [1e-30])).all()
    for method, x, grid in [
        (g.quantiles, [[1000]], [0.1]),
        (g.quantiles, [[0]], [0]),
        (g.hazard, [[1000]], [1]),
        (g.survival, [[np.nan]], [1]),
        (g.survival, [[0]], [True]),
        (g.survival, [[0]], [-1]),
        (g.survival, [[0]], [1] * 1025),
        (g.survival, [[0, 1]], [1]),
    ]:
        with pytest.raises(ValueError):
            method(x, grid)
    g.sample(1, offset=2**32 - 1)
    for n, offset in [(2, 2**32 - 1), (2**30, 0), (0, 0)]:
        with pytest.raises(ValueError):
            g.sample(n, offset=offset)


def test_piecewise_break_and_inverted_residual():
    g = SurvivalGenerator(
        [0.7], scale=1 / 0.15, change_time=2, after_scale=2, after_coefficients=[-0.7]
    )
    d = g.sample(50000, seed=47)
    x, t = d["X"][:, 0], d["truth"]["event_time"]
    h1, h2 = 0.15 * np.exp(0.7 * x), 0.5 * np.exp(-0.7 * x)
    residual = np.minimum(t, 2) * h1 + np.maximum(t - 2, 0) * h2
    assert stats.kstest(residual, "expon").statistic < 0.01
    np.testing.assert_allclose(
        g.hazard(d["X"], [1, 2, 3]), np.column_stack((h1, h2, h2))
    )
    np.testing.assert_allclose(
        g.cumulative_hazard(d["X"], [2, 3]), np.column_stack((2 * h1, 2 * h1 + h2))
    )
    for u in [0.01, 0.5, 0.99]:
        t = g.quantiles(d["X"], [u])[:, 0]
        np.testing.assert_allclose(
            np.minimum(t, 2) * h1 + np.maximum(t - 2, 0) * h2, -np.log1p(-u), rtol=1e-12
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(after_scale=1),
        dict(shape=0),
        dict(scale=np.inf),
        dict(end_time=-1),
        dict(change_time=1, after_scale=2, after_coefficients=[0], shape=2),
        dict(change_time=1, after_scale=2, after_coefficients=[0, 1]),
        dict(censoring=[1, 1]),
        dict(censoring=[0]),
        dict(censoring=[0, np.nan]),
    ],
)
def test_invalid_survival(kwargs):
    with pytest.raises(ValueError):
        SurvivalGenerator([1], **kwargs)


@pytest.mark.parametrize("error,p", [(0.5, 1), (0.1, 4), (0.025, 2)])
def test_bayes_error(error, p):
    with ClusterGenerator.from_bayes_error(error, n_features=p) as g:
        mu = np.asarray(g.recipe["params"]["centers"])
        np.testing.assert_allclose(stats.norm.sf(np.linalg.norm(mu[0])), error)
        np.testing.assert_array_equal(mu[0], -mu[1])
        d = g.sample(100000, seed=13)
        assert abs(np.mean((d["X"].sum(axis=1) > 0) != d["y"]) - error) < 0.006
    for v in [0, -0.1, 0.51, np.nan, True]:
        with pytest.raises(ValueError):
            ClusterGenerator.from_bayes_error(v)


def test_ranking_query_replay_and_bounds():
    sizes = [1, 9, 5]
    g = RankingGenerator(thresholds=np.arange(-15, 16))
    d = g.sample(np.array(sizes), seed=42)
    np.testing.assert_array_equal(d["groups"], np.repeat(np.arange(3), sizes))
    q, x = d["X"].T
    expected = np.where(q > 0, x, -x)
    np.testing.assert_array_equal(d["truth"]["score"], expected)
    np.testing.assert_array_equal(d["y"], np.searchsorted(np.arange(-15, 16), expected))
    for j, size in enumerate(sizes):
        group = g.sample([size], seed=42, offset=j)
        assert np.unique(group["X"][:, 0]).size == 1
        for key in ["X", "groups", "y"]:
            np.testing.assert_array_equal(d[key][d["groups"] == j], group[key])
    assert RankingGenerator(thresholds=[1e6]).sample([7])["y"].sum() == 0
    assert g.sample([1], offset=2**31 - 1)["groups"][0] == 2**31 - 1
    for sizes in [[], [True], [2, 0], [1.5], [2**30]]:
        with pytest.raises(ValueError):
            g.sample(sizes)
    for thresholds in [[1, 1], [np.nan], [], np.arange(32)]:
        with pytest.raises(ValueError):
            RankingGenerator(thresholds=thresholds)
    with pytest.raises(ValueError):
        g.sample([1, 1], offset=2**31 - 1)
    g.dispose()
    with pytest.raises(RuntimeError):
        g.sample([2])


def test_uplift_replay_and_feature_selection():
    g = TableGenerator.uplift()
    d = g.sample(2000)
    x = d["X"]["columns"][0]["data"]
    assert [s["name"] for s in d["X"]["schema"]] == ["x"]
    np.testing.assert_allclose(
        d["truth"]["structural_mean"][:, 1], 1 / (1 + np.exp(-1.2 * x))
    )
    a, b = [g.sample(2000, interventions={"treatment": v})["y"] for v in (1, 0)]
    np.testing.assert_array_equal(np.where(d["treatment"], a, b), d["y"])
    np.testing.assert_allclose(a - b, 1 + 0.75 * x, atol=1e-14)
    recipe = g.recipe
    recipe["version"] = 3
    with pytest.raises(ValueError):
        TableGenerator.from_recipe(recipe)
    columns = [
        dict(name="x"),
        dict(name="u"),
        dict(name="a", distribution="binary"),
        dict(name="y"),
    ]
    with TableGenerator(
        columns, features=["u", "x"], treatment="a", targets=["y"]
    ) as g:
        assert [s["name"] for s in g.sample(20)["X"]["schema"]] == ["u", "x"]
    for features in (None, [], ["x", "x"], ["a"], ["y"], ["bad"]):
        with pytest.raises(ValueError):
            TableGenerator(columns, features=features, treatment="a", targets=["y"])
    columns[0]["missing"] = dict(mechanism="mar", driver="a", rate=0.3)
    with pytest.raises(ValueError):
        TableGenerator(columns, features=["x"], treatment="a", targets=["y"])


def test_uninitialized_handle_cleanup():
    for cls in (Generator, TableGenerator, ClusterGenerator):
        cls.__new__(cls).dispose()
