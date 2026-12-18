import numpy as np
from wlearn_gen import ClusterGenerator, contaminate


def test_cluster_covariance_lines_and_replay():
    with ClusterGenerator(
        [[0, 0], [10, 5]],
        weights=[1, 3],
        covariances=[[[1, 0.7], [0.7, 2]], [[0, 0], [0, 0]]],
        lines=[[0, 0], [4, 2]],
    ) as g:
        d = g.sample(30000, seed=12)
        assert abs((d["y"] == 1).mean() - 0.75) < 0.015
        np.testing.assert_allclose(
            np.cov(d["X"][d["y"] == 0].T), [[1, 0.7], [0.7, 2]], atol=0.07
        )
        selected = d["X"][d["y"] == 1] - [10, 5]
        np.testing.assert_allclose(selected[:, 0], 2 * selected[:, 1], atol=1e-14)
        np.testing.assert_allclose(
            d["X"][:500], g.sample(500, seed=12)["X"], atol=0, rtol=0
        )
        with ClusterGenerator.from_recipe(g.recipe) as replay:
            np.testing.assert_array_equal(
                d["X"][500:700], replay.sample(200, seed=12, offset=500)["X"]
            )


def test_contamination_preserves_input_and_reports_cells():
    x = np.column_stack([np.arange(1000) / 100, np.arange(1000) / 50])
    original = x.copy()
    for kind in ["global", "local", "dependency", "cluster"]:
        d = contaminate(x, kind=kind, rate=0.2, magnitude=5, seed=42)
        np.testing.assert_array_equal(x, original)
        np.testing.assert_array_equal(
            d["X"][~d["truth"]["affected"]], x[~d["truth"]["affected"]]
        )
        np.testing.assert_array_equal(d["y"], d["truth"]["affected"].any(axis=1))
        assert 0.15 < d["y"].mean() < 0.25


def test_student_t_reference_and_validation():
    import pytest
    from scipy.stats import t

    with ClusterGenerator([[2, -1]], covariances=[[[1, 0.5], [0.5, 2]]], df=6) as g:
        x = g.sample(100000, seed=923)["X"] - [2, -1]
    np.testing.assert_allclose(
        np.cov(x.T), np.array([[1, 0.5], [0.5, 2]]) * 1.5, atol=0.055
    )
    np.testing.assert_allclose(
        np.quantile(x[:, 0], [0.01, 0.1, 0.5, 0.9, 0.99]),
        t.ppf([0.01, 0.1, 0.5, 0.9, 0.99], df=6),
        atol=0.09,
    )
    for options in [
        {"df": 2},
        {"weights": [0]},
        {"covariances": [[[1, 2], [2, 1]]]},
        {"covariances": [[[1, 0], [1, 1]]]},
    ]:
        with pytest.raises(ValueError):
            ClusterGenerator([[0, 0]], **options)
    with ClusterGenerator([[0, 0]]) as g:
        with pytest.raises(ValueError):
            g.sample(2**30)
        with pytest.raises(ValueError):
            g.sample(2, offset=2**32 - 1)
    with pytest.raises(RuntimeError):
        g.sample(2)
    for x in [np.array([[1, np.inf], [2, 3]]), np.ones((1, 2))]:
        with pytest.raises(ValueError):
            contaminate(x)


def test_contamination_boundaries_and_dependency():
    x = np.column_stack([np.arange(1000), np.arange(1000)])
    np.testing.assert_array_equal(contaminate(x, rate=0)["X"], x)
    d = contaminate(x, rate=1, kind="dependency", seed=11)
    assert (d["truth"]["affected"].sum(axis=1) == 1).all()
    assert (d["X"][:, 0] != d["X"][:, 1]).all()
    for j in range(2):
        assert set(d["X"][:, j]) <= set(x[:, j])
    assert np.isfinite(contaminate(np.ones((100, 2)), rate=1)["X"]).all()


def test_cloud_native_wasm_parity():
    import json
    import os
    from pathlib import Path
    import subprocess

    root = Path(__file__).resolve().parents[2]
    raw = subprocess.check_output(
        [os.environ.get("NODE", "node"), str(root / "test/parity-cloud.js")], text=True
    )
    for case in json.loads(raw):
        with ClusterGenerator.from_recipe(case["recipe"]) as g:
            d = g.sample(201, seed=981, offset=1023)
        np.testing.assert_allclose(d["X"].ravel(), case["X"], rtol=1e-11, atol=1e-11)
        np.testing.assert_array_equal(d["y"], case["y"])
        for kind, out in case["contamination"].items():
            a = contaminate(d["X"], kind=kind, rate=0.3, seed=45)
            np.testing.assert_allclose(a["X"].ravel(), out["X"], rtol=1e-11, atol=1e-11)
            np.testing.assert_array_equal(
                a["truth"]["affected"].ravel(), out["affected"]
            )


def test_covariance_checks_are_local_to_each_pair_of_features():
    import pytest

    for upper in (0, 2):
        bad = [[1e16, 0, 0], [0, 1, upper], [0, 2, 1]]
        with pytest.raises(ValueError, match="covariance"):
            ClusterGenerator([[0, 0, 0]], covariances=[bad])

    singular = [[1e16, 0, 0], [0, 1, 2], [0, 2, 4]]
    with ClusterGenerator([[0, 0, 0]], covariances=[singular]) as generator:
        x = generator.sample(13)["X"]
        np.testing.assert_array_equal(x[:, 2], 2 * x[:, 1])
