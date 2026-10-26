import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from wlearn_gen import Generator, generators


@pytest.mark.parametrize("name", generators)
@pytest.mark.parametrize("n", [1, 2, 3, 199, 200, 201])
def test_counts_determinism_and_replay(name, n):
    with Generator(name) as g:
        a = g.sample(n, seed=0)
        b = g.sample(n, seed=0)
        assert a["X"].shape[0] == len(a["y"]) == n
        np.testing.assert_array_equal(a["X"], b["X"])
        np.testing.assert_array_equal(a["y"], b["y"])
        assert np.isfinite(a["X"]).all() and np.isfinite(a["y"]).all()
        assert a["metadata"]["nSamples"] == n
        recipe = g.recipe
        recipe["params"]["noise"] = 99
        assert g.recipe["params"]["noise"] == 0


@pytest.mark.parametrize("kind", [1, 2, 3])
def test_friedman_formulas(kind):
    with Generator(f"friedman{kind}") as g:
        d = g.sample(300)
    x = d["X"].T
    if kind == 1:
        expected = (
            10 * np.sin(np.pi * x[0] * x[1])
            + 20 * (x[2] - 0.5) ** 2
            + 10 * x[3]
            + 5 * x[4]
        )
    elif kind == 2:
        expected = np.sqrt(x[0] ** 2 + (x[1] * x[2] - 1 / (x[1] * x[3])) ** 2)
    else:
        expected = np.arctan((x[1] * x[2] - 1 / (x[1] * x[3])) / x[0])
    np.testing.assert_allclose(d["y"], expected, atol=1e-12)


def test_noise_is_gaussian_and_does_not_change_x():
    with Generator("friedman1") as clean, Generator("friedman1", noise=2) as noisy:
        a, b = clean.sample(30000), noisy.sample(30000)
    np.testing.assert_array_equal(a["X"], b["X"])
    error = b["y"] - a["y"]
    assert abs(error.mean()) < 0.05
    assert abs(error.std() - 2) < 0.05
    assert abs(np.mean(error**4) / np.mean(error**2) ** 2 - 3) < 0.15


def test_process_fixed_across_samples():
    with Generator(
        "regression", n_features=8, n_informative=3, correlation=0.7, seed=9
    ) as g:
        beta = g.parameters
        a, b = g.sample(10000, seed=1), g.sample(10000, seed=2)
        np.testing.assert_array_equal(beta, g.parameters)
    for d in (a, b):
        np.testing.assert_allclose(d["y"], d["X"] @ beta, atol=1e-12)
        assert abs(np.corrcoef(d["X"].T)[0, 1] - 0.7) < 0.03
    assert not np.array_equal(a["X"], b["X"])
    assert np.count_nonzero(beta[3:]) == 0
    with Generator("regression", n_features=8, n_informative=3, seed=10) as other:
        assert not np.array_equal(beta, other.parameters)


def test_logistic_probabilities_and_sampling():
    with Generator(
        "classification", n_features=6, n_informative=3, n_classes=4, seed=9
    ) as g:
        d = g.sample(30000, seed=4)
        logits = d["X"] @ g.parameters.reshape(4, 6).T
    pr = np.exp(logits - logits.max(axis=1, keepdims=True))
    pr /= pr.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(d["truth"]["probabilities"], pr, atol=1e-14)
    np.testing.assert_array_equal(d["truth"]["clean_target"], pr.argmax(axis=1))
    for c in range(4):
        assert abs(np.mean(d["y"] == c) - pr[:, c].mean()) < 0.015


@pytest.mark.parametrize("name", ["moons", "circles", "spirals"])
def test_geometric_noise_is_effective(name):
    with Generator(name) as a, Generator(name, noise=0.1) as b:
        da, db = a.sample(200), b.sample(200)
    assert not np.array_equal(da["X"], db["X"])
    np.testing.assert_array_equal(da["y"], db["y"])
    assert np.bincount(da["y"]).tolist() == [100, 100]


def test_peak_hastie_xor_and_moons_truth():
    for name in ["peak", "hastie", "xor", "moons"]:
        with Generator(name) as g:
            d = g.sample(1000)
        x, y = d["X"], d["y"]
        if name == "peak":
            expected = 25 * np.exp(-0.5 * np.sum(x * x, axis=1))
        elif name == "hastie":
            expected = np.sum(x * x, axis=1) > 9.34
        elif name == "xor":
            expected = (x[:, 0] > 0) != (x[:, 1] > 0)
        else:
            radii = np.where(
                y == 0,
                x[:, 0] ** 2 + x[:, 1] ** 2,
                (x[:, 0] - 1) ** 2 + (x[:, 1] - 0.5) ** 2,
            )
            np.testing.assert_allclose(radii, 1, atol=1e-14)
            continue
        np.testing.assert_allclose(y, expected, atol=1e-13)


def test_blobs_truth_and_scale():
    with Generator("blobs", n_features=3, n_classes=4, cluster_std=0.4, seed=7) as g:
        d = g.sample(20000)
        centers = g.parameters.reshape(4, 3)
    residual = d["X"] - centers[d["y"]]
    assert abs(residual.mean()) < 0.01
    assert abs(residual.std() - 0.4) < 0.01
    assert np.bincount(d["y"]).tolist() == [5000] * 4


@pytest.mark.parametrize(
    "params",
    [
        dict(seed=-1),
        dict(seed=True),
        dict(seed=2**32),
        dict(noise=float("nan")),
        dict(n_features=0),
        dict(n_informative=11),
        dict(correlation=1),
        dict(unknown=1),
    ],
)
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        Generator("regression", **params)


def test_lifecycle_and_bounds():
    g = Generator("moons")
    for n in [0, -1, True, 1.5, 2**31 - 1]:
        with pytest.raises(ValueError):
            g.sample(n)
    for seed in [True, -1, 2**32, 1.5]:
        with pytest.raises(ValueError):
            g.sample(1, seed=seed)
    d = g.sample(200)
    g.dispose()
    g.dispose()
    assert len(d["y"]) == 200
    with pytest.raises(RuntimeError):
        g.sample(1)


def test_cross_language():
    root = Path(__file__).resolve().parents[2]
    raw = subprocess.check_output(
        [os.environ.get("NODE", "node"), str(root / "test" / "parity.js")]
    )
    for case in json.loads(raw):
        with Generator.from_recipe(case["recipe"]) as g:
            np.testing.assert_allclose(
                g.parameters, case["parameters"], rtol=1e-12, atol=1e-12
            )
            py = g.sample(37, seed=42)
            if case.get("query"):
                query = case["query"]
                np.testing.assert_allclose(
                    g.mean(py["X"]), query["mean"], rtol=1e-12, atol=1e-12
                )
                np.testing.assert_allclose(
                    g.noise_scale(py["X"]), query["scale"], rtol=1e-12, atol=1e-12
                )
                np.testing.assert_allclose(
                    g.quantiles(py["X"], [1e-12, 0.1, 0.5, 0.9, 1 - 1e-12]).ravel(),
                    query["quantiles"],
                    rtol=1e-12,
                    atol=1e-12,
                )
        if case["probabilities"] is not None:
            np.testing.assert_allclose(
                py["truth"]["probabilities"].ravel(),
                case["probabilities"],
                rtol=1e-12,
                atol=1e-12,
            )
        np.testing.assert_allclose(py["X"], case["X"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(py["y"], case["y"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            py["truth"]["clean_target"], case["clean"], rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize(
    "name,params",
    [
        ("moons", {"cycles": 3}),
        ("regression", {"cluster_std": 3}),
        ("peak", {"separation": 4}),
        ("xor", {"n_informative": 2}),
        ("regression", {"n_classes": 3}),
    ],
)
def test_irrelevant_options(name, params):
    with pytest.raises(ValueError):
        Generator(name, **params)


def test_recipe_replay():
    with Generator("blobs", seed=42) as g:
        recipe = json.loads(json.dumps(g.recipe))
        with Generator.from_recipe(recipe) as replay:
            np.testing.assert_array_equal(g.sample(200)["X"], replay.sample(200)["X"])
    recipe["version"] = 999  # Unsupported future recipe version.
    with pytest.raises(ValueError):
        Generator.from_recipe(recipe)


@pytest.mark.parametrize("name", ["ringnorm", "twonorm", "threenorm"])
def test_normal_mixture_moments(name):
    with Generator(name) as g:
        d = g.sample(30000, seed=11)
    p = d["X"].shape[1]
    for c in range(2):
        x = d["X"][d["y"] == c]
        if name == "ringnorm":
            mean, variance = (1 / np.sqrt(p), 1) if c == 0 else (0, 4)
        elif name == "twonorm":
            mean, variance = (-2 if c == 0 else 2) / np.sqrt(p), 1
        elif c == 0:
            mean, variance = 0, 1 + 4 / p
            # Mixture signs shared across coordinates create positive covariance.
            assert abs(np.cov(x.T)[0, 1] - 4 / p) < 0.04
        else:
            mean = np.where(np.arange(p) % 2, -2, 2) / np.sqrt(p)
            variance = 1
        np.testing.assert_allclose(x.mean(axis=0), mean, atol=0.06)
        np.testing.assert_allclose(x.var(axis=0), variance, atol=0.15)


def test_manifold_geometry():
    with Generator("swissRoll") as g:
        d = g.sample(200)
    np.testing.assert_allclose(d["X"][:, 0], d["y"] * np.cos(d["y"]), atol=1e-13)
    np.testing.assert_allclose(d["X"][:, 2], d["y"] * np.sin(d["y"]), atol=1e-13)
    with Generator("circles") as g:
        d = g.sample(201)
    np.testing.assert_allclose(
        np.linalg.norm(d["X"], axis=1), np.where(d["y"], 0.5, 1), atol=1e-14
    )
    with Generator("spirals", cycles=2) as g:
        d = g.sample(200)
    x = d["X"] * np.where(d["y"][:, None], -1, 1)
    radius = np.linalg.norm(x, axis=1)
    angle = np.pi * (3 * radius - 1)
    np.testing.assert_allclose(x[:, 0], radius * np.cos(angle), atol=1e-13)
    np.testing.assert_allclose(x[:, 1], radius * np.sin(angle), atol=1e-13)


def test_waveform_moments():
    with Generator("waveform") as g:
        d = g.sample(60000, seed=12)
    j = np.arange(21)
    for c, (a, b) in enumerate([(0, 8), (0, 4), (4, 8)]):
        h1, h2 = (
            np.maximum(0, 6 - np.abs(j - 6 - a)),
            np.maximum(0, 6 - np.abs(j - 6 - b)),
        )
        x = d["X"][d["y"] == c]
        np.testing.assert_allclose(x.mean(axis=0), 0.5 * (h1 + h2), atol=0.05)
        np.testing.assert_allclose(x.var(axis=0), 1 + (h1 - h2) ** 2 / 12, atol=0.1)


def test_immutable_version1_fixtures():
    fixture = json.loads(
        (Path(__file__).resolve().parents[2] / "test/fixtures-v1.json").read_text()
    )
    for case in fixture["cases"]:
        with Generator(case["name"]) as g:
            d = g.sample(len(case["y"]), seed=case["seed"])
        np.testing.assert_allclose(d["X"], case["X"], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(d["y"], case["y"], rtol=1e-12, atol=1e-12)
