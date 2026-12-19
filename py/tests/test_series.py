import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import norm

from wlearn_gen import (
    catalog,
    DriftGenerator,
    GroupedGenerator,
    LongitudinalGenerator,
    SequenceGenerator,
    SeriesGenerator,
    TableGenerator,
)


def test_native_wasm_series_and_benchmark_recipes():
    path = Path(__file__).resolve().parents[2] / "test/parity-series.js"
    result = json.loads(
        subprocess.check_output([os.environ.get("NODE", "node"), str(path)])
    )
    assert result["catalog"] == catalog()
    classes = dict(
        series=SeriesGenerator,
        drift=DriftGenerator,
        sequence=SequenceGenerator,
        grouped=GroupedGenerator,
        longitudinal=LongitudinalGenerator,
        table=TableGenerator,
    )

    def compare(actual, expected):
        if isinstance(expected, str):
            assert actual == expected
        elif isinstance(expected, dict):
            if "dtype" in expected:
                assert actual.shape == (expected["rows"], expected["cols"])
                compare(actual, expected["data"])
            else:
                for key, value in expected.items():
                    name = (
                        re.sub(r"([A-Z])", r"_\1", key).lower() if key != "X" else key
                    )
                    compare(actual[name], value)
        elif isinstance(expected, list) and expected and isinstance(expected[0], dict):
            assert len(actual) == len(expected)
            for a, b in zip(actual, expected):
                compare(a, b)
        else:
            a = np.ravel(actual)
            b = np.array(expected, dtype=float)
            if a.dtype.kind in "biu":
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True)

    for case in result["cases"]:
        recipe = case["recipe"]
        name = recipe["generator"]
        with classes[name].from_recipe(recipe) as g:
            assert json.loads(json.dumps(g.recipe)) == recipe
            if name == "series":
                d = g.sample(**case["draw"])
                compare(d["inputs"]["history"]["series"], case["history"])
                if "future" in case:
                    compare(d["inputs"]["Xfuture"], case["future"])
                else:
                    assert "Xfuture" not in d["inputs"]
            else:
                d = g.sample(case["units"], **case["draw"])
                compare(d["truth"]["values"] if name == "table" else d["X"], case["X"])
                compare(d["y"], case["y"])
                for key in ("groups", "subjects", "treatment"):
                    if key in case:
                        compare(d[key], case[key])
            compare(d["truth"], case["truth"])


def test_local_trend_origin_and_uncertainty():
    params = dict(
        series=["a", "b"],
        trend=dict(level=5, slope=0.1, levelSd=0.4, slopeSd=0.2),
        residual=dict(sd=0.5, phi=0.6, common=0.75),
        cycles=[dict(period=4, amplitude=2)],
        events=[dict(kind="step", effect=3, at=10, knownFuture=True)],
        volatility=[dict(at=11, sd=1)],
    )
    with SeriesGenerator(**params) as g:
        d = g.sample(history=8, horizon=5, seed=18)
        t = d["truth"]
        assert t["conditioning"] == "latent"
        assert g.recipe["version"] == 9
        h = np.arange(1, 6)
        tick = np.arange(13)
        fixed = 2 * np.sin(tick * np.pi / 2) + 3 * (tick >= 10)
        np.testing.assert_allclose(t["signal"], t["trend_level"] + fixed)
        last_residual = t["clean"][:, [7]] - t["signal"][:, [7]]
        expected = t["trend_level"][:, [7]] + h * t["trend_slope"][:, [7]]
        expected += fixed[8:] + last_residual * 0.6**h
        np.testing.assert_allclose(t["mean"].reshape(2, 5), expected)
        np.testing.assert_allclose(t["aggregate"]["mean"], expected.sum(0))
        sd = np.array([0.5, 0.5, 0.5, 1, 1])
        rv = np.convolve(sd**2, 0.6 ** (2 * (h - 1)))[:5]
        tv = 0.4**2 * h + 0.2**2 * np.cumsum((h - 1) ** 2)
        np.testing.assert_allclose(t["variance"], np.tile(rv + tv, 2))
        np.testing.assert_allclose(t["aggregate"]["variance"], 3.5 * rv + 2 * tv)
        u = g.sample(history=3, horizon=5, offset=5, seed=18)["truth"]
        for field in ("clean", "trend_level", "trend_slope"):
            np.testing.assert_array_equal(t[field][:, 5:], u[field])
        np.testing.assert_array_equal(u["mean"], t["mean"])
        np.testing.assert_array_equal(u["variance"], t["variance"])


def test_local_trend_paired_controls_and_links():
    draw = dict(history=10, horizon=6, seed=92)
    config = dict(residual=dict(kind="arma", phi=0.4, theta=-0.1, sd=0.1))

    def sample(**trend):
        with SeriesGenerator(**config, trend=trend) as g:
            return g.sample(**draw)["truth"]

    a = sample()
    b = sample(levelSd=0, slopeSd=0)
    assert b["conditioning"] == "history" and "trend_level" not in a
    for key in ("clean", "mean", "variance", "signal", "quantiles"):
        np.testing.assert_array_equal(a[key], b[key])
    c = sample(slopeSd=0.02)
    d = sample(levelSd=0.1, slopeSd=0.02)
    np.testing.assert_array_equal(c["trend_slope"], d["trend_slope"])
    np.testing.assert_allclose(
        np.diff(c["trend_level"]), c["trend_slope"][:, :-1], atol=1e-14
    )
    np.testing.assert_allclose(d["clean"] - d["signal"], a["clean"], atol=1e-14)
    with SeriesGenerator(
        link="log", trend=dict(levelSd=0.1, slopeSd=0.02), **config
    ) as g:
        t = g.sample(**draw)["truth"]
        np.testing.assert_allclose(t["clean"], np.exp(d["clean"]))
        np.testing.assert_allclose(t["mean"], np.exp(d["mean"] + 0.5 * d["variance"]))
        np.testing.assert_allclose(t["quantiles"], np.exp(d["quantiles"]))
    for bad in [dict(slopeSd=-1), dict(levelSd=True), dict(levelSd=np.inf)]:
        with pytest.raises(ValueError):
            SeriesGenerator(trend=bad)


def test_local_trend_var_preserves_residual_covariance():
    params = dict(
        series=["a", "b"],
        residual=dict(kind="var", lag=[[0.4, 0.3], [0.2, -0.5]], common=0.25),
    )
    draw = dict(history=8, horizon=5, seed=19)
    a = SeriesGenerator(**params).sample(**draw)["truth"]
    b = SeriesGenerator(**params, trend=dict(levelSd=0.3)).sample(**draw)["truth"]
    np.testing.assert_array_equal(a["residual_covariance"], b["residual_covariance"])
    h = np.arange(1, 6)
    np.testing.assert_allclose(b["variance"] - a["variance"], np.tile(0.09 * h, 2))
    np.testing.assert_allclose(
        b["aggregate"]["variance"] - a["aggregate"]["variance"], 0.18 * h
    )
    np.testing.assert_allclose(
        b["mean"].reshape(2, 5),
        a["mean"].reshape(2, 5) + b["trend_level"][:, [7]],
    )


@pytest.mark.parametrize("phi", [-0.7, 0, 0.7, 1])
def test_forecast_law_and_ownership(phi):
    g = SeriesGenerator(
        series=["a", "b", "c"],
        residual={"phi": phi, "sd": 2, "common": 0.35},
        trend={"level": 2, "slope": 0.1},
    )
    d = g.sample(history=15, horizon=10, levels=[0.1, 0.5, 0.9])
    g.dispose()
    truth = d["truth"]
    horizon = np.arange(1, 11)
    signal = 2 + np.arange(25) * 0.1
    state = truth["clean"][:, 14] - signal[14]
    mean = signal[15:] + state[:, None] * phi**horizon
    var = 4 * np.cumsum(phi ** (2 * np.arange(10)))
    np.testing.assert_allclose(truth["mean"], mean.ravel())
    np.testing.assert_allclose(truth["variance"], np.tile(var, 3))
    np.testing.assert_allclose(truth["outcomes"], truth["clean"][:, 15:].ravel())
    agg = truth["aggregate"]
    np.testing.assert_allclose(agg["outcomes"], truth["clean"][:, 15:].sum(0))
    np.testing.assert_allclose(agg["mean"], mean.sum(0))
    np.testing.assert_allclose(agg["variance"], var * 3 * 1.7)
    np.testing.assert_allclose(
        agg["quantiles"],
        mean.sum(0)[:, None]
        + np.sqrt(var * 3 * 1.7)[:, None] * norm.ppf([0.1, 0.5, 0.9]),
    )
    assert truth["conditioning"] == "history"
    for r in d["inputs"]["history"]["series"]:
        assert r["y"].base is None and len(r["y"]) == 15
    with pytest.raises(RuntimeError):
        g.sample(history=1, horizon=1)


def test_faults_and_events_do_not_expose_hidden_state():
    params = dict(
        residual={"sd": 0},
        events=[
            dict(kind="hinge", at=2, effect=2),
            dict(kind="pulse", at=1, duration=2, every=3, effect=1, knownFuture=True),
        ],
    )
    g = SeriesGenerator(**params, faults=[dict(kind="gap", at=2, duration=3)])
    d = g.sample(history=4, horizon=4)
    t = d["truth"]
    np.testing.assert_array_equal(t["clean"], [[0, 1, 1, 2, 5, 7, 8, 11]])
    np.testing.assert_array_equal(t["missing"], [[0, 0, 1, 1, 1, 0, 0, 0]])
    assert t["conditioning"] == "latent"
    record = d["inputs"]["history"]["series"][0]
    assert record["X"].base is None
    np.testing.assert_array_equal(record["X"][:, 0], [0, 1, 1, 0])
    np.testing.assert_array_equal(d["inputs"]["Xfuture"][:, 0], [1, 1, 0, 1])
    clean = SeriesGenerator(**params).sample(history=4, horizon=4)
    np.testing.assert_array_equal(t["clean"], clean["truth"]["clean"])


def test_demand_quantile_jumps_and_persistence():
    g = SeriesGenerator.preset("intermittent")
    d = g.sample(history=100000, horizon=2, seed=8, levels=[0.75, 0.875, 0.9375, 0.95])
    t = d["truth"]
    assert "aggregate" not in t
    np.testing.assert_array_equal(t["quantiles"], [[0, 1, 2, 3]] * 2)
    assert abs(np.mean(t["clean"] == 0) - 0.75) < 0.008
    assert abs(np.mean(t["clean"]) - 0.5) < 0.02
    np.testing.assert_allclose(t["variance"], 1.25)
    for probability in [0, 0.5, 1]:
        g = SeriesGenerator(
            demand=dict(probability=probability, meanSize=1, persistence=0.6)
        )
        t = g.sample(history=13, horizon=5)["truth"]
        expected = probability + 0.6 ** np.arange(1, 6) * (
            t["clean"][0, 12] - probability
        )
        np.testing.assert_allclose(t["mean"], expected)
        np.testing.assert_allclose(t["variance"], expected * (1 - expected))


def test_paired_sequence_reversal_and_group_effects():
    data = SequenceGenerator(channels=2, channel=1, width=8, noise=0).sample(40, seed=1)
    x = data["X"]
    np.testing.assert_array_equal(x[::2], x[1::2, ::-1])
    assert not x[:, :, 0].any()
    assert set(data["y"][::2]) == {0, 1}
    for path, start, y in zip(x, data["truth"]["start"], data["y"]):
        expected = np.arange(1, 9) * 3 / 8
        np.testing.assert_array_equal(
            path[start : start + 8, 1], expected[::-1] if y else expected
        )
    d = GroupedGenerator(slope=2, noise=0).sample([3, 5, 8], offset=12)
    np.testing.assert_array_equal(d["truth"]["group_mean"], d["y"])
    np.testing.assert_array_equal(d["truth"]["population_mean"], 2 * d["X"][:, 0])
    for group in range(12, 15):
        assert (
            np.ptp((d["y"] - d["truth"]["population_mean"])[d["groups"] == group])
            < 1e-14
        )


def test_drift_law_and_counterfactual_flips():
    g = DriftGenerator(position=10, width=5, flip=0.2)
    d = g.sample(30)
    p = expit(3 * d["X"][:, 0])
    w = expit(4 * (np.arange(30) - 10) / 5)
    np.testing.assert_allclose(d["truth"]["mix"], w)
    np.testing.assert_allclose(
        d["truth"]["probability"], 0.2 + 0.6 * ((1 - w) * p + w * (1 - p))
    )
    changed = DriftGenerator(position=10, width=5, flip=1).sample(30)
    np.testing.assert_array_equal(changed["y"], 1 - d["truth"]["clean_target"])
    steps = DriftGenerator(position=2, width=0, period=2).sample(9)
    np.testing.assert_array_equal(steps["truth"]["mix"], [0, 0, 1, 1, 0, 0, 1, 1, 0])


def test_table_stable_masks_and_unrelated_columns():
    x = dict(name="x", stream=0, missing=dict(mechanism="mcar", rate=0.3))
    a = TableGenerator([x]).sample(100, seed=333)
    b = TableGenerator([dict(name="z", stream=4294967295), x]).sample(100, seed=333)
    for key in ["values", "missing"]:
        np.testing.assert_array_equal(a["truth"][key][:, 0], b["truth"][key][:, 1])
    for bad in [0, None, 2**32, -1, False]:
        with pytest.raises(ValueError):
            TableGenerator([x, dict(name="z", stream=bad)])


@pytest.mark.parametrize(
    "options",
    [
        dict(series=["a", "a"]),
        dict(cycles=[dict(period=1, amplitude=1)]),
        dict(residual=dict(phi=1.1)),
        dict(residual=dict(common=-1)),
        dict(demand=dict(probability=-0.1)),
        dict(demand={}, trend={}),
        dict(faults=[dict(kind="spike", at=1)]),
        dict(events=[dict(kind="pulse", at=1, duration=5, every=3, effect=4)]),
        dict(events=[dict(kind="step", at=1, effect=2, knownFuture=1)]),
    ],
)
def test_bad_processes(options):
    with pytest.raises(ValueError):
        SeriesGenerator(**options)


def test_allocation_and_offset_rejections():
    g = SeriesGenerator.preset("panel")
    for opts in [
        dict(horizon=1048575),
        dict(offset=2**32),
        dict(levels=[1]),
        dict(levels=[np.nan]),
    ]:
        with pytest.raises(ValueError):
            g.sample(**dict(dict(history=1, horizon=1), **opts))
    with pytest.raises(ValueError):
        SequenceGenerator(length=1048576, channels=128).sample(1)
    with pytest.raises(ValueError):
        GroupedGenerator().sample([2**30])
    with pytest.raises(ValueError):
        DriftGenerator().sample(2, offset=2**32 - 1)


@pytest.mark.parametrize("value", [10**400, True, float("inf")])
def test_unrepresentable_series_numbers_are_validation_errors(value):
    with pytest.raises(ValueError, match="finite"):
        SeriesGenerator(trend={"level": value})


@pytest.mark.parametrize(
    "opts, past_matters",
    [
        ({}, False),
        ({"residual": {"kind": "arma", "theta": 0.2}}, True),
        ({"residual": {"kind": "var", "lag": [[0, 0.5], [0.2, 0]]}}, False),
        ({"demand": {"persistence": 0.4}}, False),
        ({"demand": {"hazards": [0.3, 1]}}, True),
    ],
)
def test_named_faults_and_forecast_conditioning(opts, past_matters):
    draw = dict(history=5, horizon=3, seed=9)
    names = ["left", "right"]
    with SeriesGenerator(series=names, **opts) as g:
        base = g.sample(**draw)["truth"]
    for at, latent in [(2, past_matters), (4, True), (5, False), (8, False)]:
        fault = dict(kind="bias", seriesId="right", at=at, duration=1, effect=4)
        with SeriesGenerator(series=names, faults=[fault], **opts) as g:
            assert g.recipe["version"] == 7
            t = g.sample(**draw)["truth"]
            with SeriesGenerator.from_recipe(g.recipe) as replay:
                np.testing.assert_array_equal(
                    replay.sample(**draw)["truth"]["observed"], t["observed"]
                )
            with pytest.raises(ValueError):
                SeriesGenerator.from_recipe(dict(g.recipe, version=6))
        assert t["conditioning"] == ("latent" if latent else "history")
        assert t["bias"].dtype == bool
        assert t["bias"].sum() == (at < 8)
        assert len(t["fault_intervals"]) == (at < 8)
        expected = base["clean"].copy()
        if at < 8:
            expected[1, at] += 4
        np.testing.assert_array_equal(t["observed"], expected)
        for key in ("clean", "mean", "outcomes", "variance", "quantiles"):
            np.testing.assert_array_equal(t[key], base[key])


def test_fault_selector_requires_an_exact_series_name():
    for name in [None, "", 0, ["a"], "A", "other"]:
        with pytest.raises(ValueError):
            SeriesGenerator(
                series=["a"], faults=[dict(kind="gap", seriesId=name, at=1, duration=2)]
            )
    with pytest.raises(ValueError):
        SeriesGenerator(faults=[dict(kind="bias", at=0, duration=0, effect=2)])


def test_threshold_drift_uses_conditional_class_probabilities():
    opts = dict(
        kind="threshold", threshold=6, next_threshold=15, position=300, width=120
    )
    d = DriftGenerator(**opts, flip=0.15).sample(600, seed=41)
    z = d["X"][:, :2].sum(axis=1)
    assert d["X"].shape == (600, 3) and np.all((d["X"] > 0) & (d["X"] < 10))
    mix = expit((np.arange(600) - 300) / 30)
    p = (1 - mix) * (z > 6) + mix * (z > 15)
    np.testing.assert_allclose(d["truth"]["probability"], 0.15 + 0.7 * p)
    step = DriftGenerator(**{**opts, "width": 0}).sample(600, seed=41)
    np.testing.assert_array_equal(d["X"], step["X"])
    np.testing.assert_array_equal(step["y"], z > np.where(np.arange(600) < 300, 6, 15))
    midpoint = DriftGenerator(
        kind="threshold", threshold=0, next_threshold=20, position=1
    ).sample(3)
    assert midpoint["truth"]["probability"][1] == 0.5


def test_regression_and_covariate_controls_keep_paired_innovations():
    opts = dict(position=40, width=12, slope=1.5)
    w = expit((np.arange(100) - 40) / 3)
    r = DriftGenerator(kind="regression", next_slope=-3, noise=2, **opts).sample(100)
    control = DriftGenerator(kind="regression", next_slope=1.5, noise=2, **opts).sample(
        100
    )
    assert r["y"].dtype == np.float64 and r["y"].base is None
    np.testing.assert_array_equal(r["X"], control["X"])
    np.testing.assert_allclose(r["truth"]["slope"], 1.5 - 4.5 * w, atol=1e-14)
    np.testing.assert_allclose(
        r["truth"]["mean"], r["X"][:, 0] * (1.5 - 4.5 * w), atol=1e-14
    )
    np.testing.assert_allclose(
        r["y"] - r["truth"]["mean"], control["y"] - control["truth"]["mean"], atol=1e-14
    )
    d = DriftGenerator(kind="covariate", shift=-2, flip=0.2, **opts).sample(100)
    np.testing.assert_allclose(d["X"][:, 0], r["X"][:, 0] - 2 * w, atol=1e-14)
    np.testing.assert_allclose(
        d["truth"]["probability"], 0.2 + 0.6 * expit(1.5 * d["X"][:, 0])
    )
    fixed = DriftGenerator(kind="covariate", shift=0, **opts).sample(100)
    early = DriftGenerator(
        kind="covariate", shift=0, position=0, width=0, slope=1.5
    ).sample(100)
    np.testing.assert_array_equal(fixed["y"], early["y"])
    np.testing.assert_array_equal(
        fixed["truth"]["probability"], early["truth"]["probability"]
    )


def test_nested_visits_and_paired_potential_outcomes():
    opts = dict(
        slope=1.5,
        slope_sd=0.2,
        time_slope=0.3,
        heterogeneity=0.75,
        effect=-1,
        dropout=0.2,
        missing=0.1,
    )
    a = LongitudinalGenerator(**opts, visits=3).sample([4] * 12, seed=73)
    b = LongitudinalGenerator(**opts, visits=4).sample([4] * 12, seed=73)
    assert a["X"].shape == (144, 2) and len(np.unique(a["subjects"])) == 48
    assert a["subjects"].dtype == np.int64 and a["y"].base is None
    assert a["treatment"][::12].sum() == 6
    assert not np.ptp(a["treatment"].reshape(12, 12), axis=1).any()
    assert not np.ptp(a["X"][:, 0].reshape(-1, 3), axis=1).any()
    prefix = b["X"][:, 1] < 3
    for key in ("groups", "subjects", "X", "y", "treatment"):
        np.testing.assert_array_equal(a[key], b[key][prefix])
    for key, v in a["truth"].items():
        np.testing.assert_array_equal(v, b["truth"][key][prefix])
    t = a["truth"]
    x, visit = a["X"].T
    np.testing.assert_array_equal(visit, np.tile(np.arange(3), 48))
    np.testing.assert_allclose(t["effect"], -1 + 0.75 * x)
    np.testing.assert_allclose(t["y1"] - t["y0"], t["effect"], atol=1e-14)
    np.testing.assert_allclose(
        t["population_mean"], 1.5 * x + 0.3 * visit + t["effect"] * a["treatment"]
    )
    np.testing.assert_allclose(t["observation_probability"], 0.9 * 0.8**visit)
    np.testing.assert_array_equal(t["missing"], np.isnan(a["y"]))
    assert not t["dropped"][::3].any()
    assert np.all(np.diff(t["dropped"].reshape(-1, 3).astype(int)) >= 0)
    observed = ~t["missing"]
    np.testing.assert_array_equal(
        a["y"][observed], np.where(a["treatment"], t["y1"], t["y0"])[observed]
    )
    assert len(set(a["subjects"][visit == 0]) & set(a["subjects"][visit == 2])) == 48
    assert not set(a["subjects"][a["groups"] < 8]) & set(
        a["subjects"][a["groups"] >= 8]
    )


def test_subject_assignment_and_noise_free_hierarchy():
    opts = dict(visits=4, subject_sd=0, noise=0, intercept_sd=0, assignment="subject")
    a = LongitudinalGenerator(**opts).sample([5, 2], offset=3)
    arms = a["treatment"].reshape(-1, 4)
    assert not np.ptp(arms, axis=1).any()
    for i in [0, 2, 5]:
        assert arms[i, 0] + arms[i + 1, 0] == 1
    for key in ("population_mean", "group_mean", "subject_mean"):
        np.testing.assert_allclose(a["y"], a["truth"][key])
    hidden = LongitudinalGenerator(**opts, missing=1).sample([5, 2], offset=3)
    assert np.isnan(hidden["y"]).all() and not hidden["truth"]["dropped"].any()
    np.testing.assert_array_equal(hidden["truth"]["y0"], a["truth"]["y0"])


def test_study_and_mechanism_validation():
    for opts in [
        dict(kind="threshold", threshold=-1),
        dict(kind="threshold", slope=2),
        dict(kind="regression", flip=0.1),
        dict(kind="regression", noise=-0.1),
        dict(kind="covariate", shift=None),
        dict(kind=None),
        dict(kind="other"),
    ]:
        with pytest.raises(ValueError):
            DriftGenerator(**opts)
    for opts in [
        dict(assignment="row"),
        dict(assignment=0),
        dict(subject_sd=-1),
        dict(missing=2),
        dict(dropout=-0.1),
        dict(visits=0),
        dict(visits=2**22),
    ]:
        with pytest.raises(ValueError):
            LongitudinalGenerator(**opts)
    with pytest.raises(ValueError):
        LongitudinalGenerator().sample([2**20])
    with pytest.raises(ValueError):
        DriftGenerator(kind="threshold").sample(5000000)
    with pytest.raises(ValueError):
        LongitudinalGenerator().sample([1, 2], offset=2**31 - 1)
    for g in [LongitudinalGenerator(), DriftGenerator(kind="regression")]:
        with pytest.raises(ValueError):
            type(g).from_recipe({**g.recipe, "version": 5})
