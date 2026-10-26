"""Independent process truth and sampling checks; no model accuracy targets."""

import numpy as np
import pytest
from wlearn_gen import Generator


def test_nonlinear_mean_and_quantiles():
    x = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-2.0, 1.0, 4.0]])
    with Generator(
        "regression",
        n_features=3,
        n_informative=2,
        intercept=7,
        interaction=3,
        noise=2,
        noise_slope=0.5,
    ) as g:
        mean = x @ g.parameters + 7 + 3 * x[:, 0] * x[:, 1]
        scale = 2 * (1 + 0.5 * np.abs(x[:, 0]))
        np.testing.assert_allclose(g.mean(x), mean, atol=1e-14)
        np.testing.assert_allclose(g.noise_scale(x), scale)
        q = g.quantiles(x, [0.025, 0.5, 0.975])
        np.testing.assert_allclose(
            q,
            mean[:, None]
            + scale[:, None] * np.array([-1.959963984540054, 0.0, 1.959963984540054]),
        )
        assert g.recipe["version"] == 2
        with Generator.from_recipe(g.recipe) as replay:
            np.testing.assert_array_equal(replay.sample(100)["y"], g.sample(100)["y"])


@pytest.mark.parametrize(
    "distribution", ["gaussian", "laplace", "logistic", "exponential"]
)
def test_conditional_noise_and_quantile_coverage(distribution):
    with Generator(
        "regression",
        n_features=3,
        n_informative=2,
        noise=2,
        noise_slope=1,
        noise_distribution=distribution,
    ) as g:
        d = g.sample(40000, seed=19)
        mean = g.mean(d["X"])
        scale = g.noise_scale(d["X"])
        z = (d["y"] - mean) / scale
        assert abs(z.mean()) < 0.025
        assert abs(z.var() - 1) < 0.06
        q = g.quantiles(d["X"], [0.1, 0.5, 0.9])
        for group in [np.abs(d["X"][:, 0]) < 0.7, np.abs(d["X"][:, 0]) >= 0.7]:
            np.testing.assert_allclose(
                (d["y"][group, None] <= q[group]).mean(axis=0),
                [0.1, 0.5, 0.9],
                atol=0.015,
            )
        np.testing.assert_allclose(mean, d["truth"]["clean_target"], atol=1e-14)


def test_iid_class_counts_and_prior_copy():
    weights = [7.0, 2.0, 1.0]
    with Generator("blobs", n_features=2, sampling="iid", class_weights=weights) as g:
        weights[0] = 0
        counts = np.array(
            [np.bincount(g.sample(80, seed=s)["y"], minlength=3) for s in range(500)]
        )
        np.testing.assert_allclose(counts.mean(axis=0), [56, 16, 8], atol=0.8)
        np.testing.assert_allclose(
            counts.var(axis=0),
            80 * np.array([0.7, 0.2, 0.1]) * np.array([0.3, 0.8, 0.9]),
            rtol=0.2,
        )
        assert g.recipe["params"]["classWeights"] == [7, 2, 1]
        r = g.recipe
        r["params"]["classWeights"][0] = 0
        assert g.recipe["params"]["classWeights"][0] == 7


def test_probability_query():
    with Generator("classification", n_features=3, n_informative=2, n_classes=4) as g:
        x = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, -3.0]])
        logits = x @ g.parameters.reshape(4, 3).T
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(g.probabilities(x), p, atol=1e-14)
        d = g.sample(20)
        np.testing.assert_array_equal(
            g.probabilities(d["X"]), d["truth"]["probabilities"]
        )


def test_truth_validation():
    with Generator("regression") as g:
        for x in [[], [[1]], [[np.nan] * 10], [[np.inf] * 10]]:
            with pytest.raises(ValueError):
                g.mean(x)
        for levels in [[], [0], [1], [np.nan], [True], "0.5"]:
            with pytest.raises(ValueError):
                g.quantiles([[0] * 10], levels)
    with Generator("swissRoll", noise=1) as g:
        with pytest.raises(ValueError, match="supported"):
            g.mean([[1.0, 2.0, 3.0]])


@pytest.mark.parametrize(
    "name, params",
    [
        ("regression", {"sampling": "iid"}),
        ("moons", {"noise_slope": 1}),
        ("classification", {"intercept": 1}),
        ("regression", {"noise_distribution": "other"}),
        ("blobs", {"class_weights": [1, 1, 1]}),
        ("blobs", {"sampling": "iid", "class_weights": [0, 0, 0]}),
        ("blobs", {"sampling": "iid", "class_weights": [1, -1, 1]}),
        ("blobs", {"sampling": "iid", "class_weights": [1, 1]}),
    ],
)
def test_options_reject_irrelevant_or_invalid(name, params):
    with pytest.raises(ValueError):
        Generator(name, **params)


@pytest.mark.parametrize("name", ["blobs", "ringnorm", "twonorm", "threenorm"])
def test_iid_mixture_bayes_probabilities_with_feature_noise(name):
    classes = 3 if name == "blobs" else 2
    weights = np.arange(1, classes + 1, dtype=float)
    with Generator(
        name, n_features=4, noise=0.7, sampling="iid", class_weights=weights.tolist()
    ) as g:
        d = g.sample(10000, seed=25)
        x = d["X"]
        scores = []
        for c in range(classes):
            if name == "blobs":
                mean = g.parameters.reshape(classes, 4)[c]
            elif name == "ringnorm":
                mean = 0 if c else 0.5
            elif name == "twonorm":
                mean = 1 if c else -1
            else:
                mean = np.array([1, -1, 1, -1]) if c else 1
            variance = (4 if name == "ringnorm" and c else 1) + 0.7**2
            density = (
                np.exp(-np.sum((x - mean) ** 2, axis=1) / (2 * variance)) / variance**2
            )
            if name == "threenorm" and c == 0:
                density = (
                    density
                    + np.exp(-np.sum((x + 1) ** 2, axis=1) / (2 * variance))
                    / variance**2
                ) / 2
            scores.append(density * weights[c])
        expected = np.array(scores).T
        expected /= expected.sum(axis=1, keepdims=True)
        p = g.probabilities(x)
        np.testing.assert_allclose(p, expected, atol=1e-14)
        np.testing.assert_array_equal(p, d["truth"]["probabilities"])
        for c in range(classes):
            assert abs(np.mean(d["y"] == c) - p[:, c].mean()) < 0.025


def test_overlapping_blobs_probabilities_are_calibrated_in_bins():
    # Deliberately overlapping components exercise uncertain posteriors; the
    # default well-separated blobs are useful for geometry, not calibration.
    with Generator("blobs", n_features=2, separation=0.5, cluster_std=1,
                   sampling="iid", noise=0.2, seed=7) as g:
        d = g.sample(30000, seed=25)
        p = g.probabilities(d["X"])
    assert np.mean(p.max(axis=1) < 0.9) > 0.8
    checked = 0
    for c in range(3):
        for low in np.arange(0, 1, 0.2):
            mask = (p[:, c] >= low) & (p[:, c] < low + 0.2)
            if mask.sum() < 100:
                continue
            expected = p[mask, c]
            error = abs(np.mean(d["y"][mask] == c) - expected.mean())
            stderr = np.sqrt(np.sum(expected * (1 - expected))) / mask.sum()
            assert error < 6 * stderr + 0.005
            checked += 1
    assert checked >= 6


def test_quantile_tails_and_degenerate_response():
    from statistics import NormalDist

    levels = [1e-12, 0.001, 0.9, 0.001, 1 - 1e-12]
    with Generator("regression", noise=1) as g:
        q = g.quantiles(np.zeros((1, 10)), levels)[0]
        np.testing.assert_allclose(
            q, [NormalDist().inv_cdf(p) for p in levels], atol=2e-14
        )
    with Generator("regression", interaction=1) as g:
        with pytest.raises(ValueError):
            g.mean(np.full((1, 10), 1e308))
    with Generator("regression", noise_slope=5, noise=0, intercept=3) as g:
        np.testing.assert_array_equal(
            g.quantiles(np.zeros((1, 10)), levels), [[3] * len(levels)]
        )
    with Generator("friedman3") as g:
        with pytest.raises(ValueError):
            g.mean([[0, 0, 0, 0]])


def test_zero_and_large_prior_weights():
    with Generator("blobs", sampling="iid", class_weights=[0, 1e308, 0]) as g:
        d = g.sample(100)
        assert np.all(d["y"] == 1)
        np.testing.assert_array_equal(
            g.probabilities(d["X"]), np.tile([0, 1, 0], (100, 1))
        )


def test_subnormal_gaussian_quantiles():
    # Independent scipy.special.ndtri references; direct erfc inversion loses
    # information when the tail probability rounds into subnormal bins.
    with Generator("regression", noise=1) as g:
        q = g.quantiles(np.zeros((1, 10)), [np.nextafter(0.0, 1.0), 1e-320])[0]
    np.testing.assert_allclose(
        q, [-38.467405617144344, -38.26912534303265], rtol=0, atol=2e-14
    )


@pytest.mark.parametrize('df', [2.1, 3, 5, 30, 1000])
def test_student_t_standardized_noise_and_quantiles(df):
    from scipy.stats import t
    with Generator('regression', n_features=2, n_informative=1,
                   noise=2, noise_distribution='studentT', noise_df=df) as g:
        X = np.array([[0., 0.], [1., 2.]])
        levels = np.array([1e-12, .001, .1, .5, .9, .999, 1-1e-12])
        expected = g.mean(X)[:, None] + 2*np.sqrt((df-2)/df)*t.ppf(levels, df)
        np.testing.assert_allclose(g.quantiles(X, levels), expected, rtol=2e-8, atol=1e-9)
        d = g.sample(50000, seed=42)
        residual = (d['y']-g.mean(d['X']))/2
        np.testing.assert_allclose(np.quantile(residual, [.05, .5, .95]),
                                   np.sqrt((df-2)/df)*t.ppf([.05, .5, .95], df), atol=.045)
        if df >= 5:
            assert abs(residual.var()-1) < .05
        with Generator.from_recipe(g.recipe) as replay:
            np.testing.assert_array_equal(d['y'][:], replay.sample(50000, seed=42)['y'])


@pytest.mark.parametrize('df', [2.1, 3., 5.])
def test_student_t_subnormal_tail(df):
    # At this probability the power-law tail's next term is negligible.
    import math
    u = float.fromhex('0x0.0000000000001p-1022')
    with Generator('regression', n_features=1, n_informative=1,
                   noise=1, noise_distribution='studentT', noise_df=df) as g:
        q = g.quantiles([[0]], [u])[0, 0]
    raw = abs(q) / math.sqrt((df-2)/df)
    log_tail = (math.lgamma((df+1)/2)-math.lgamma(df/2)-.5*math.log(math.pi)
                + (df/2-1)*math.log(df)-df*math.log(raw))
    assert np.isfinite(q) and q < 0
    assert abs(log_tail-math.log(u)) < 2e-11
