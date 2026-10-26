import numpy as np
import pytest
from wlearn_gen import TableGenerator


def test_categorical_mean_is_undefined_even_under_intervention():
    columns = [
        {"name": "category", "distribution": "categorical", "categories": ["a", "b", "c"]},
        {"name": "ordinal", "distribution": "ordinal", "weights": [1, 1, 1]},
    ]
    with TableGenerator(columns) as g:
        for options in [{}, {"interventions": {"category": 2}}]:
            d = g.sample(20, **options)
            assert np.isnan(d["truth"]["structural_mean"][:, 0]).all()
            np.testing.assert_allclose(d["truth"]["structural_mean"][:, 1], 1)
            assert np.isfinite(d["truth"]["values"]).all()


def test_target_descendant_is_allowed_but_structural_mean_is_not_optimal_predictor():
    with TableGenerator([
        {"name": "y"},
        {"name": "leaked", "parents": {"y": 1}, "scale": 0},
    ], targets=["y"]) as g:
        d = g.sample(1000, seed=42)
    # Exact target leakage reveals the innovation, unlike the structural mean.
    np.testing.assert_array_equal(d["X"]["columns"][0]["data"], d["y"])
    np.testing.assert_array_equal(d["truth"]["structural_mean"][:, 0], 0)
    assert np.mean(d["y"] ** 2) > 0.5


def test_mixed_missingness_and_chunk_replay():
    columns = [
        {"name": "age", "distribution": "normal"},
        {
            "name": "city",
            "distribution": "categorical",
            "categories": ["東京", "Paris", ""],
            "weights": [1, 2, 1],
            "missing": {
                "mechanism": "mar",
                "driver": "age",
                "rate": 0.2,
                "strength": 1,
            },
        },
        {"name": "count", "distribution": "poisson", "rate": 4},
        {"name": "y", "distribution": "normal", "scale": 0.2, "parents": {"age": 2}},
    ]
    with TableGenerator(columns, targets=["y"]) as g:
        a = g.sample(1000, seed=42)
        left, right = g.sample(400, seed=42), g.sample(600, seed=42, offset=400)
        np.testing.assert_array_equal(
            a["truth"]["values"],
            np.vstack([left["truth"]["values"], right["truth"]["values"]]),
        )
        assert len(a["X"]["schema"]) == 3
        assert a["X"]["schema"][1]["dtype"] == "utf8"
        assert a["y"].shape == (1000,)
        np.testing.assert_allclose(
            a["truth"]["structural_mean"][:, 3], 2 * a["truth"]["values"][:, 0]
        )
        assert a["truth"]["missing"][:, 1].sum() > 100
        assert not a["truth"]["missing"][:, [0, 2, 3]].any()
        with TableGenerator.from_recipe(g.recipe) as replay:
            np.testing.assert_array_equal(
                a["truth"]["values"], replay.sample(1000, seed=42)["truth"]["values"]
            )


def test_covariance_redundancy_and_interventions():
    columns = [
        {"name": "x"},
        {"name": "z"},
        {"name": "copy", "scale": 0, "parents": {"x": 2, "z": -1}},
        {"name": "y", "scale": 0, "parents": {"copy": 3}},
    ]
    corr = np.eye(4)
    corr[0, 1] = corr[1, 0] = -0.7
    with TableGenerator(columns, correlation=corr.tolist(), targets=["y"]) as g:
        d = g.sample(20000)
        v = d["truth"]["values"]
        assert abs(np.corrcoef(v[:, :2].T)[0, 1] + 0.7) < 0.02
        np.testing.assert_array_equal(v[:, 2], 2 * v[:, 0] - v[:, 1])
        other = g.sample(20000, interventions={"x": 3})
        w = other["truth"]["values"]
        np.testing.assert_array_equal(w[:, 1], v[:, 1])
        np.testing.assert_array_equal(w[:, 2], 6 - v[:, 1])


def test_invalid_mar_driver_and_cycles():
    with pytest.raises(ValueError):
        TableGenerator([{"name": "x", "parents": {"y": 1}}, {"name": "y"}])
    with pytest.raises(ValueError):
        TableGenerator(
            [
                {"name": "x", "missing": {"rate": 0.2}},
                {
                    "name": "z",
                    "missing": {"mechanism": "mar", "driver": "x", "rate": 0.3},
                },
            ]
        )


def test_marginals_and_missingness_probabilities():
    columns = [
        {"name": "driver"},
        {"name": "uniform", "distribution": "uniform", "location": -2, "scale": 4},
        {"name": "lognormal", "distribution": "lognormal", "scale": 0.5},
        {"name": "exponential", "distribution": "exponential", "scale": 2},
        {"name": "poisson", "distribution": "poisson", "rate": 50},
        {"name": "binary", "distribution": "binary", "location": np.log(3)},
        {"name": "ordinal", "distribution": "ordinal", "weights": [0, 2, 1]},
        {"name": "mcar", "missing": {"mechanism": "mcar", "rate": 0.3}},
        {
            "name": "mar",
            "missing": {
                "mechanism": "mar",
                "rate": 0.2,
                "driver": "driver",
                "strength": 2,
            },
        },
        {"name": "mnar", "missing": {"mechanism": "mnar", "rate": 0.2, "strength": 2}},
    ]
    with TableGenerator(columns) as g:
        d = g.sample(70000, seed=10)
    v, prob, mask = (
        d["truth"][key] for key in ["values", "missing_probability", "missing"]
    )
    np.testing.assert_allclose(
        v.mean(axis=0)[:7], [0, 0, np.exp(0.125), 2, 50, 0.75, 4 / 3], atol=0.06
    )
    np.testing.assert_allclose(
        v.var(axis=0)[:7],
        [1, 4 / 3, np.expm1(0.25) * np.exp(0.25), 4, 50, 0.1875, 2 / 9],
        rtol=0.04,
        atol=0.025,
    )
    np.testing.assert_allclose(mask.mean(axis=0), prob.mean(axis=0), atol=0.008)
    np.testing.assert_allclose(
        prob[:, 8], 1 / (1 + np.exp(-np.log(0.2 / 0.8) - 2 * v[:, 0])), atol=1e-15
    )
    np.testing.assert_allclose(
        prob[:, 9], 1 / (1 + np.exp(-np.log(0.2 / 0.8) - 2 * v[:, 9])), atol=1e-15
    )
    # Turning missingness off must not change the complete data stream.
    for c in columns:
        c.pop("missing", None)
    with TableGenerator(columns) as complete:
        np.testing.assert_array_equal(
            v, complete.sample(70000, seed=10)["truth"]["values"]
        )


@pytest.mark.parametrize("function", ["linear", "quadratic", "sine", "step", "product"])
def test_functions_multioutput_and_structural_truth(function):
    columns = [
        {"name": "a"},
        {"name": "b"},
        {"name": "y", "parents": {"a": 2, "b": -1}, "scale": 0, "function": function},
        {"name": "z", "parents": {"y": 3}, "scale": 0},
    ]
    with TableGenerator(columns, targets=["y", "z"]) as g:
        d = g.sample(100)
    v = d["truth"]["values"]
    t = 2 * v[:, 0] - v[:, 1]
    expected = {
        "linear": t,
        "quadratic": t * t,
        "sine": np.sin(t),
        "step": (t > 0).astype(float),
        "product": -2 * v[:, 0] * v[:, 1],
    }[function]
    np.testing.assert_allclose(d["y"][:, 0], expected, atol=1e-14)
    np.testing.assert_array_equal(d["y"][:, 1], 3 * d["y"][:, 0])
    assert len(d["X"]["columns"]) == 2


def test_psd_zero_pivot_and_validation():
    with TableGenerator(
        [{"name": "x"}, {"name": "y"}], correlation=[[1, 1], [1, 1]]
    ) as g:
        x = g.sample(10)["truth"]["values"]
        np.testing.assert_array_equal(x[:, 0], x[:, 1])
    bad = [
        ([{"name": "x", "distribution": "poisson", "rate": 101}], {}),
        ([{"name": "x", "distribution": "categorical", "categories": ["a", "a"]}], {}),
        ([{"name": "x", "distribution": "ordinal", "weights": [0, 0]}], {}),
        ([{"name": "x", "missing": {"rate": 0.5}}], {}),
        ([{"name": "x", "scale": True}], {}),
        ([{"name": "x"}, {"name": "y"}], {"correlation": [[1, 2], [2, 1]]}),
        ([{"name": "x"}, {"name": "y"}], {"correlation": [[1, 0.5], [0, 1]]}),
        (
            [
                {"name": "x"},
                {"name": "y", "missing": {"mechanism": "mcar", "rate": 0.1}},
            ],
            {"targets": ["y"]},
        ),
    ]
    for columns, options in bad:
        with pytest.raises(ValueError):
            TableGenerator(columns, **options)
    with TableGenerator([{"name": "x"}]) as g:
        for options in [
            {"offset": 2**32 - 1},
            {"interventions": {"x": np.inf}},
            {"interventions": {"unknown": 1}},
        ]:
            with pytest.raises(ValueError):
                g.sample(2, **options)
        g.sample(1, offset=2**32 - 1)
        with pytest.raises(ValueError):
            g.sample(2**30)
        recipe = g.recipe
        recipe["params"]["columns"][0]["scale"] = 999
        assert g.recipe["params"]["columns"][0]["scale"] == 1
    with pytest.raises(RuntimeError):
        g.sample(2)


def test_native_wasm_recipe_and_table_parity():
    import json
    import os
    from pathlib import Path
    import subprocess

    root = Path(__file__).resolve().parents[2]
    raw = subprocess.check_output(
        [os.environ.get("NODE", "node"), str(root / "test/parity-table.js")], text=True
    )
    for case in json.loads(raw):
        with TableGenerator.from_recipe(case["recipe"]) as g:
            d = g.sample(101, seed=42, offset=12)
        for key, js_key in [
            ("values", "values"),
            ("structural_mean", "structuralMean"),
            ("missing_probability", "missingProbability"),
        ]:
            # JSON maps JS NaN to null; float conversion restores categorical NaN.
            np.testing.assert_allclose(
                d["truth"][key].ravel(), np.asarray(case[js_key], dtype=float),
                rtol=2e-12, atol=2e-12,
            )
        np.testing.assert_array_equal(d["truth"]["missing"].ravel(), case["missing"])
        assert d["X"]["schema"] == case["schema"]
        for i, field in enumerate(d["X"]["schema"]):
            if field["dtype"] == "utf8":
                assert d["X"]["columns"][i]["data"] == case["strings"][i]


def test_poisson_upper_tail_does_not_return_iteration_limit():
    from scipy.stats import poisson

    # Adversarial covariance aligns one innovation with this row's normal vector,
    # forcing Phi(z) into the upper rounding boundary. Numerical probe, not a
    # dataset offered for comparing model quality.
    columns = [{"name": f"x{i}"} for i in range(128)]
    with TableGenerator(columns) as g:
        z = g.sample(1)["truth"]["values"][0, :127]
    corr = np.eye(128)
    corr[127, :127] = corr[:127, 127] = z / np.linalg.norm(z)
    for rate in [1e-30, 1e-6, 0.1, 1.749174587293647, 50, 100]:
        columns[-1] = {"name": "x127", "distribution": "poisson", "rate": rate}
        with TableGenerator(columns, correlation=corr) as g:
            value = g.sample(1)["truth"]["values"][0, -1]
        assert poisson.sf(value, rate) <= np.finfo(float).eps
        assert value == 0 or poisson.sf(value - 1, rate) > np.finfo(float).eps


def test_binary_preserves_gaussian_copula_order():
    with TableGenerator(
        [{"name": "x"}, {"name": "b", "distribution": "binary"}],
        correlation=[[1, 1], [1, 1]],
    ) as g:
        d = g.sample(1000)["truth"]["values"]
    np.testing.assert_array_equal(d[:, 1], d[:, 0] > 0)


def test_reject_unused_rate():
    with pytest.raises(ValueError):
        TableGenerator([{"name": "x", "rate": 10}])


def test_numpy_parameters_have_json_portable_recipes():
    import json
    from wlearn_gen import Generator

    with TableGenerator(
        [
            {
                "name": "x",
                "missing": {
                    "mechanism": "mcar",
                    "rate": np.int64(0),
                    "strength": np.int64(1),
                },
            },
            {"name": "y", "parents": {"x": np.int64(2)}},
        ]
    ) as g:
        with TableGenerator.from_recipe(json.loads(json.dumps(g.recipe))) as replay:
            np.testing.assert_array_equal(
                g.sample(5)["truth"]["values"], replay.sample(5)["truth"]["values"]
            )
    with Generator("regression", noise_df=np.int64(5), intercept=np.int64(2)) as g:
        with Generator.from_recipe(json.loads(json.dumps(g.recipe))) as replay:
            np.testing.assert_array_equal(g.sample(5)["y"], replay.sample(5)["y"])
