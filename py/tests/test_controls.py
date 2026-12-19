"""Independent population moments, controlled pairs and forecast recurrences."""

import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pytest
from scipy.special import roots_legendre
from scipy.stats import norm

from wlearn_gen import Generator, SeriesGenerator, SequenceGenerator, sweep


def test_native_wasm_controls():
    path = Path(__file__).resolve().parents[2] / "test/parity-controls.js"
    cases = json.loads(
        subprocess.check_output([os.environ.get("NODE", "node"), str(path)])
    )

    def compare(actual, expected):
        if isinstance(expected, dict):
            if "dtype" in expected:
                compare(actual, expected["data"])
            else:
                for key, value in expected.items():
                    compare(actual[re.sub("([A-Z])", r"_\1", key).lower()], value)
        else:
            np.testing.assert_allclose(
                np.ravel(actual), np.ravel(expected), rtol=2e-12, atol=2e-12
            )

    for case in cases:
        with Generator.from_recipe(case["recipe"]) as g:
            assert g.recipe == case["recipe"]
            d = g.sample(97, seed=42)
            for key in ("X", "y", "truth"):
                compare(d[key], case[key])


def test_friedman_population_variances():
    # Integrate the independent uniform coordinates. Friedman2 and 3 use a
    # rectangle in (x0, x1*x2 - 1/(x1*x3)). Homogeneity converts its integral
    # to edge integrals by div((x,y)*f) = (2 + degree)*f.
    x, w = roots_legendre(64)
    x, w = (x + 1) / 2, w / 2
    r = 10 * np.sin(np.pi * x[:, None] * x)
    variances = [w @ r**2 @ w - (w @ r @ w) ** 2 + 400 * (1 / 80 - 1 / 144) + 125 / 12]
    a = 40 * np.pi + 520 * np.pi * x
    lo = -1 / (a[:, None] * (1 + 10 * x))
    hi = a[:, None] + lo

    def moment(f, degree, p):
        ans = np.zeros_like(lo)
        for u, weight in zip(x, w):
            for sign, y in [(1, hi), (-1, lo)]:
                ans += (
                    weight
                    * sign
                    * y
                    * (f(100, y * u**4) ** p + f(100 * u**4, y) ** p)
                    * 4
                    * u**3
                )
        return w @ (ans / a[:, None]) @ w / (2 + degree * p)

    for f, degree in ((np.hypot, 1), (lambda x, y: np.arctan2(y, x), 0)):
        variances.append(moment(f, degree, 2) - moment(f, degree, 1) ** 2)
    for i, v in enumerate(variances, 1):
        with Generator(f"friedman{i}", target_r2=0.5) as g:
            assert g.sample(1)["truth"]["calibration"][
                "signal_variance"
            ] == pytest.approx(v, rel=1e-10)


@pytest.mark.parametrize(
    "name", ["regression", "friedman1", "friedman2", "friedman3", "peak"]
)
def test_population_r2_and_same_noise(name):
    opts = dict(noise_slope=0.45, shuffle_seed=123)
    if name == "regression":
        opts.update(intercept=2, interaction=-1.5, correlation=0.6)
    with Generator(name, target_r2=0.6, **opts) as g:
        pair = list(sweep(g, "targetR2", [0.6, 0.75], sample=80000, seeds=[51]))
        a, b = [v["data"] for v in pair]
        t = a["truth"]
        np.testing.assert_array_equal(a["X"], b["X"])
        np.testing.assert_allclose(g.mean(a["X"]), t["clean_target"], atol=1e-12)
        signal = t["clean_target"]
        noise = a["y"] - signal
        np.testing.assert_allclose(noise, (b["y"] - signal) * np.sqrt(2), atol=1e-12)
        assert np.var(signal) / (np.var(signal) + np.var(noise)) == pytest.approx(
            0.6, abs=0.013
        )
        assert np.mean(g.noise_scale(a["X"]) ** 2) == pytest.approx(
            t["calibration"]["noise_variance"], rel=0.02
        )
        with Generator(name, snr=1.5, **opts) as equivalent:
            np.testing.assert_allclose(
                equivalent.noise_scale(a["X"]), g.noise_scale(a["X"])
            )
        if name == "regression":
            beta = t["parameters"]
            cov = 0.6 + 0.4 * np.eye(len(beta))
            assert t["calibration"]["signal_variance"] == pytest.approx(
                beta @ cov @ beta + 1.5**2 * 1.36
            )
            original = a["X"][:, np.argsort(t["feature_order"])]
            np.testing.assert_allclose(
                signal,
                a["X"] @ beta + 2 - 1.5 * original[:, 0] * original[:, 1],
                atol=1e-12,
            )
        assert "noise" not in g.recipe["params"]


def test_label_transition_and_observed_probabilities():
    transition = np.array([[0.9, 0.05, 0.05], [0, 0.35, 0.65], [0.7, 0.3, 0]])
    with Generator(
        "blobs", sampling="iid", shuffle_seed=4, label_transition=transition
    ) as g:
        d = g.sample(60000, seed=7)
        t = d["truth"]
        np.testing.assert_allclose(
            t["probabilities"], t["original_probabilities"] @ transition
        )
        np.testing.assert_allclose(g.probabilities(d["X"]), t["probabilities"])
        np.testing.assert_allclose(
            g.original_probabilities(d["X"]), t["original_probabilities"]
        )
        for i in range(3):
            rates = np.bincount(d["y"][t["original_labels"] == i], minlength=3)
            np.testing.assert_allclose(rates / rates.sum(), transition[i], atol=0.015)
        transition[:] = 0
        assert g.recipe["params"]["labelTransition"][0][0] == 0.9


def test_lagged_panel_covariance_and_shared_volatility():
    lag = np.array([[0.3, -0.4], [0.65, 0.2]])
    params = dict(
        series=["a", "b"],
        residual=dict(kind="var", lag=lag, common=0.4),
        volatility=[dict(at=16, sd=2), dict(at=18, sd=0)],
    )
    g = SeriesGenerator(**params)
    t = g.sample(history=15, horizon=6)["truth"]
    expected = t["clean"][:, 14]
    cov = np.zeros_like(lag)
    for h, sd in enumerate([1, 2, 2, 0, 0, 0]):
        expected = lag @ expected
        cov = lag @ cov @ lag.T + sd**2 * np.array([[1, 0.4], [0.4, 1]])
        np.testing.assert_allclose(t["mean"].reshape(2, 6)[:, h], expected)
        np.testing.assert_allclose(t["residual_covariance"][h], cov)
        np.testing.assert_allclose(t["variance"].reshape(2, 6)[:, h], cov.diagonal())
        np.testing.assert_allclose(t["aggregate"]["variance"][h], cov.sum())
    # Swapping series also permutes both axes of the named panel's lag matrix.
    params["series"].reverse()
    params["residual"]["lag"] = lag[::-1, ::-1]
    moved = SeriesGenerator(**params).sample(history=15, horizon=6)["truth"]
    np.testing.assert_allclose(t["clean"], moved["clean"][::-1])


def test_arma_innovations_and_lognormal_moments():
    params = dict(
        residual=dict(kind="arma", phi=0.5, theta=-0.2, sd=0.2),
        volatility=[dict(at=6, sd=0.4)],
        trend=dict(level=1, slope=0.02),
    )
    t = SeriesGenerator(**params).sample(history=5, horizon=4)["truth"]
    eps = prev = 0
    for v in t["clean"][0, :5] - t["signal"][0, :5]:
        eps = v - 0.5 * prev + 0.2 * eps
        prev = v
    mu = t["signal"][0, 5:] + (0.5 * prev - 0.2 * eps) * 0.5 ** np.arange(4)
    weights = np.array([1, 0.3, 0.15, 0.075])
    var = np.convolve(weights**2, [0.04, 0.16, 0.16, 0.16])[:4]
    np.testing.assert_allclose(t["mean"], mu)
    np.testing.assert_allclose(t["variance"], var)
    u = SeriesGenerator(link="log", **params).sample(history=5, horizon=4)["truth"]
    assert "aggregate" not in u
    np.testing.assert_allclose(u["clean"], np.exp(t["clean"]))
    np.testing.assert_allclose(u["mean"], np.exp(mu + var / 2))
    np.testing.assert_allclose(u["variance"], np.expm1(var) * np.exp(2 * mu + var))
    np.testing.assert_allclose(
        u["quantiles"],
        np.exp(mu[:, None] + np.sqrt(var[:, None]) * norm.ppf([0.05, 0.5, 0.95])),
    )


def test_renewal_forecast_from_age_not_future_observations():
    hazards = np.array([0, 0.25, 0.5, 1.0])
    transition = np.diag(1 - hazards[:-1], 1)
    transition[:, 0] = hazards
    g = SeriesGenerator(demand=dict(hazards=hazards, meanSize=3))
    t = g.sample(history=11, horizon=16, seed=5)["truth"]
    age = 10 - np.flatnonzero(t["clean"][0, :11])[-1]
    law = np.eye(4)[age]
    for h in range(16):
        p = law @ hazards
        assert t["arrival_probability"][h] == pytest.approx(p)
        assert t["mean"][h] == pytest.approx(3 * p)
        assert t["variance"][h] == pytest.approx(15 * p - 9 * p * p)
        law = law @ transition
    periodic = SeriesGenerator(demand=dict(hazards=[0, 0, 1], meanSize=1)).sample(
        history=1, horizon=5
    )["truth"]
    np.testing.assert_array_equal(periodic["mean"], [0, 1, 0, 0, 1])
    np.testing.assert_array_equal(periodic["variance"], np.zeros(5))


@pytest.mark.parametrize("name", ["arma", "volatility", "growth", "coupled", "renewal"])
def test_recursive_offsets_and_observation_faults(name):
    g = SeriesGenerator.preset(name)
    a = g.sample(history=130, horizon=25, seed=13)["truth"]
    b = g.sample(history=30, offset=100, horizon=40, seed=13)["truth"]
    np.testing.assert_array_equal(a["clean"][:, 100:], b["clean"][:, :55])
    np.testing.assert_array_equal(
        a["mean"].reshape(-1, 25), b["mean"].reshape(-1, 40)[:, :25]
    )
    corrupt = SeriesGenerator.preset(
        name, faults=[dict(kind="gap", at=129, duration=3)]
    )
    c = corrupt.sample(history=130, horizon=25, seed=13)["truth"]
    assert c["conditioning"] == "latent"
    np.testing.assert_array_equal(a["mean"], c["mean"])
    np.testing.assert_array_equal(a["clean"], c["clean"])


def test_delayed_response_with_matched_distractors():
    g = SequenceGenerator(
        channels=2, channel=1, delay=4, width=3, noise=0, distractors=0
    )
    d = g.sample(128, seed=4)
    a = d["X"][np.arange(256), d["truth"]["start"], 1]
    b = d["X"][np.arange(256), d["truth"]["response_start"], 0]
    np.testing.assert_array_equal(a * b, 1 - 2 * d["y"])
    assert set(a) == {-1, 1}
    pair = list(sweep(g, "distractors", [0, 3], sample=128, seeds=[4]))
    n = pair[1]["data"]
    np.testing.assert_array_equal(d["truth"]["start"], n["truth"]["start"])
    delta = n["X"] - d["X"]
    np.testing.assert_array_equal(delta[::2], delta[1::2])
    assert np.count_nonzero(delta)
    tail = SequenceGenerator.from_recipe(n["metadata"]["recipe"]).sample(
        8, seed=4, offset=120
    )
    np.testing.assert_array_equal(n["X"][-16:], tail["X"])


def test_validation_and_invalid_draws():
    for opts in [
        dict(snr=0),
        dict(snr=1e-100),
        dict(snr=True),
        dict(target_r2=0.5, noise=0),
        dict(shuffle_seed=-1),
        dict(label_transition=[[1, 0], [0, 1]]),
        dict(target_r2=10**400),
    ]:
        with pytest.raises(ValueError):
            Generator("regression", **opts)
    for opts in [
        dict(demand=dict(hazards=[])),
        dict(demand=dict(hazards=[0, 0])),
        dict(demand=dict(hazards=[0.1], probability=0.2)),
        dict(volatility=[dict(at=1, sd=-1)]),
        dict(series=["a", "b"], residual=dict(kind="var", lag=[[0.4, 0.6], [0.1, 0]])),
        dict(series=["a", "b"], residual=dict(kind="var", lag=[[1], [1]])),
        dict(residual=dict(kind="arma", theta=1)),
    ]:
        with pytest.raises(ValueError):
            SeriesGenerator(**opts)
    with pytest.raises(ValueError):
        SeriesGenerator(link="log", trend=dict(level=1000)).sample(history=1, horizon=1)
    with pytest.raises(ValueError):
        SequenceGenerator(delay=1000, channels=2)
    g = SeriesGenerator.preset("arma")
    for path in ["residual.bogus", "residual.__class__", "cycles.0.phase"]:
        with pytest.raises(ValueError):
            list(sweep(g, path, [1], sample=dict(history=2, horizon=4)))


def test_log_offset_skips_observation_link_until_signal_is_complete():
    process = SeriesGenerator(
        link="log",
        trend={"level": 800},
        events=[dict(kind="step", at=0, effect=-800, knownFuture=True)],
    )
    whole = process.sample(history=4, horizon=2)
    suffix = process.sample(history=2, horizon=2, offset=2)
    np.testing.assert_array_equal(
        whole["truth"]["clean"][:, 2:], suffix["truth"]["clean"]
    )
