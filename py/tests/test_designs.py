"""Portable designs and independent checks of the probability laws."""

import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.sparse import csr_matrix
from scipy.special import expit

from wlearn_gen import (
    Generator,
    SparseGenerator,
    FunctionGenerator,
    ShiftGenerator,
    capabilities,
    catalog,
    create,
    sample,
    sweep_grid,
    generators,
)


def snake(name):
    return re.sub(r"([A-Z])", r"_\1", name).lower()


def test_catalog():
    for name, example in catalog().items():
        if name == "contaminate":
            d = sample(name, np.arange(200).reshape(100, 2))
        else:
            d = sample(name)
            with create(name) as g:
                assert g.recipe == d["metadata"]["recipe"]
                for method in capabilities(g)["queries"]:
                    assert callable(getattr(g, snake(method)))
        assert all(snake(k) in d["truth"] for k in example["truth"]), name
    with pytest.raises(ValueError):
        sample("contaminate")
    with pytest.raises(ValueError):
        sample("volatility", sample={"seed": 3})


def test_design_parity():
    script = Path(__file__).resolve().parents[2] / "test/parity-designs.js"
    cases = json.loads(
        subprocess.check_output([os.environ.get("NODE", "node"), str(script)])
    )

    def compare(actual, expected):
        if isinstance(expected, dict):
            if "rows" in expected and "data" in expected:
                if "indptr" in expected:
                    assert actual["shape"] == (expected["rows"], expected["cols"])
                    for k in ("data", "indices", "indptr"):
                        compare(actual[k], expected[k])
                else:
                    assert actual.shape == (expected["rows"], expected["cols"])
                    compare(actual, expected["data"])
            else:
                assert set(actual) == {snake(k) for k in expected}
                for k, v in expected.items():
                    compare(actual[snake(k)], v)
        elif isinstance(expected, list):
            values = np.asarray(expected, dtype=float)
            if actual.dtype.kind in "iu":
                np.testing.assert_array_equal(actual.ravel(), values)
            else:
                np.testing.assert_allclose(
                    actual.ravel(), values, rtol=1e-10, atol=1e-11
                )
        else:
            assert actual == pytest.approx(expected, abs=1e-10)

    for case in cases:
        d = case["d"]
        with (
            create(case["name"]) as base,
            type(base).from_recipe(d["metadata"]["recipe"]) as g,
        ):
            data = g.sample(37, seed=42, offset=77)
            assert g.recipe == d["metadata"]["recipe"]
            assert capabilities(g) == {
                snake(k): v for k, v in case["capabilities"].items()
            }
            for k in ("X", "y", "truth"):
                compare(data[k], d[k])
            if "credit" in case:
                compare(g.contributions(data["X"]), case["credit"])


MIXTURES = (
    "moons",
    "spirals",
    "circles",
    "ringnorm",
    "twonorm",
    "threenorm",
    "blobs",
    "waveform",
)


@pytest.mark.parametrize(
    "name,iid",
    [(name, False) for name in generators] + [(name, True) for name in MIXTURES],
)
def test_dense_offsets(name, iid):
    with Generator(name, sampling="iid" if iid else "balanced") as g:
        assert capabilities(g)["offset_unit"] == "rows"
        whole = g.sample(37, seed=8, offset=0)
        if name in MIXTURES and not iid:
            k = int(g.recipe["params"]["nClasses"])
            for i in range(1, len(whole["y"]) + 1):
                counts = np.bincount(whole["y"][:i], minlength=k)
                assert np.ptp(counts) <= 1
        b = g.sample(13, seed=8, offset=24)
        for key in ["X", "y"]:
            np.testing.assert_array_equal(whole[key][24:], b[key])
        assert "offset" not in g.sample(2)["metadata"]
        with pytest.raises(ValueError):
            g.sample(2, offset=2**32 - 1)


@pytest.mark.parametrize(
    "prior,sd", [(0.001, 4), (0.5, 0), (0.07, 1), (0.98, 16), (0.5, 16), (1e-6, 16)]
)
def test_calibrated_binary(prior, sd):
    with Generator(
        "classification",
        prevalence=prior,
        strength=sd,
        correlation=0.65,
        seed=16,
        label_transition=[[0.9, 0.1], [0.3, 0.7]],
        shuffle_seed=8,
    ) as g:
        d = g.sample(200, seed=11, offset=10)
        t = d["truth"]
        balance = t["class_balance"]
        assert (
            0
            <= balance["bayes_error"]
            <= min(balance["prevalence"], 1 - balance["prevalence"])
        )
        b = balance["intercept"]
        coef = t["parameters"].reshape(2, -1)
        w = coef[1] - coef[0]
        np.testing.assert_allclose(
            0.35 * w @ w + 0.65 * w.sum() ** 2, sd**2, atol=1e-12
        )
        raw = expit(d["X"] @ w + b)
        np.testing.assert_allclose(
            raw, g.original_probabilities(d["X"])[:, 1], atol=1e-13
        )
        np.testing.assert_allclose(
            0.1 + 0.6 * raw, g.probabilities(d["X"])[:, 1], atol=1e-13
        )
        for error in (False, True):

            def density(z):
                p = expit(b + sd * z)
                return (
                    (min(p, 1 - p) if error else p)
                    * np.exp(-0.5 * z * z)
                    / np.sqrt(2 * np.pi)
                )

            exact = quad(
                density, -12, 12, points=[-b / sd] if sd else None, epsabs=1e-13
            )[0]
            assert exact == pytest.approx(
                balance["bayes_error" if error else "prevalence"], abs=1e-9
            )
            if not error:
                assert abs(exact - prior) < 1e-12


@pytest.mark.parametrize(
    "family", ["mixed", "fourier", "polynomial", "piecewise", "additive"]
)
def test_function_law(family):
    with FunctionGenerator(family=family, seed=7, target_r2=0.6) as g:
        d = g.sample(40000, seed=3)
        score = d["truth"]["score"]
        np.testing.assert_array_equal(score, g.mean(d["X"]))
        np.testing.assert_allclose(score, d["truth"]["terms"].sum(axis=1), atol=1e-13)
        credit = g.contributions(d["X"])
        np.testing.assert_allclose(credit.sum(axis=1), score, atol=1e-13)
        assert not credit[:, 4:].any()
        assert abs(np.var(score) - 1) < 0.05
        assert abs(1 - np.var(d["y"] - score) / np.var(d["y"]) - 0.6) < 0.02
        with pytest.raises(ValueError):
            g.probabilities(d["X"])
        with pytest.raises(ValueError):
            g.mean([[np.nan] * 10])
        with FunctionGenerator(
            n_features=17, family=family, seed=7, target_r2=0.6
        ) as wider:
            more = wider.sample(90, seed=3, offset=110)
            np.testing.assert_array_equal(more["X"][:, :10], d["X"][110:200])
            np.testing.assert_array_equal(more["y"], d["y"][110:200])


def test_interaction_credit():
    with FunctionGenerator(
        n_features=2, n_informative=2, n_terms=6, nonlinearity=1, family="fourier"
    ) as g:
        d = g.sample(100)
        t = d["truth"]
        assert (t["term_features"][2:, 1] >= 0).all()
        pair_share = t["terms"][:, 2:].sum(axis=1) / 2
        np.testing.assert_allclose(
            g.contributions(d["X"]), t["terms"][:, :2] + pair_share[:, None], atol=1e-14
        )


@pytest.mark.parametrize("distribution", ["uniform", "powerLaw"])
def test_direct_sparse(distribution):
    with SparseGenerator(
        n_features=1000000,
        density=1e-5,
        distribution=distribution,
        n_informative=1000,
        task="classification",
        strength=4,
    ) as g:
        d = g.sample(4000, seed=7)
        x = d["X"]
        m = csr_matrix((x["data"], x["indices"], x["indptr"]), shape=x["shape"])
        assert m.has_canonical_format and m.nnz == 40000
        assert (np.diff(m.indptr) == 10).all()
        t = d["truth"]
        expected = m[:, :1000] @ t["coefficients"]
        np.testing.assert_allclose(expected, t["score"], atol=1e-15)
        np.testing.assert_allclose(
            expit(4 * expected), t["probabilities"][:, 1], atol=1e-15
        )
        tail = g.sample(17, seed=7, offset=3983)
        for k in ("indices", "data"):
            np.testing.assert_array_equal(tail["X"][k], x[k][-170:])


@pytest.mark.parametrize(
    "kind",
    [
        "covariate",
        "concept",
        "label",
        "shortcut",
        "extrapolation",
        "missingness",
        "corruption",
    ],
)
def test_domain_posteriors(kind):
    with ShiftGenerator(kind=kind) as g:
        for run in sweep_grid(
            g, {"domain": ["source", "target"]}, sample=12000, seeds=[1, 4]
        ):
            d = run["data"]
            t = d["truth"]
            v = g.recipe["params"][run["values"]["domain"]]
            a, b = d["X"].T
            logit = 2 * a
            flip = np.zeros_like(a)
            if kind == "covariate":
                assert abs(a.mean() - v) < 0.04
            elif kind == "extrapolation":
                assert (abs(a - v) <= 1).all()
            elif kind == "concept":
                logit = v * a
            elif kind == "label":
                logit += np.log(v / (1 - v))
                assert abs(d["y"].mean() - v) < 0.02
            elif kind == "shortcut":
                logit += 2 * v * b
            elif kind == "missingness":
                logit += 2 * np.nan_to_num(b)
                assert abs(t["missing"].mean() - v) < 0.02
            else:
                flip[a > 0] = v
            np.testing.assert_array_equal(np.isnan(b), t["missing"])
            np.testing.assert_array_equal(flip, t["flip_probability"])
            raw = expit(logit)
            np.testing.assert_allclose(raw, t["original_probability"], atol=1e-14)
            observed = raw * (1 - flip) + (1 - raw) * flip
            np.testing.assert_allclose(observed, t["probabilities"][:, 1], atol=1e-14)
            assert abs(np.mean(observed - d["y"])) < 0.02


def test_factorial_order_and_invalid():
    with FunctionGenerator() as g:
        grid = list(
            sweep_grid(
                g,
                {"targetR2": [0.6, 1], "nonlinearity": [0, 1]},
                sample=8,
                seeds=[1, 3],
            )
        )
        assert [
            (d["values"]["targetR2"], d["values"]["nonlinearity"], d["seed"])
            for d in grid
        ] == [(a, b, s) for a in [0.6, 1] for b in [0, 1] for s in [1, 3]]
        with pytest.raises(ValueError):
            next(sweep_grid(g, {"seed": [1], "seed.0": [1]}, sample=1))
    with pytest.raises(RuntimeError):
        g.sample(1)
    for invalid in (
        lambda: FunctionGenerator(nonLinearity=0.1),
        lambda: SparseGenerator(density=True),
        lambda: FunctionGenerator(family="additive", max_interaction=2),
        lambda: SparseGenerator(task="classification", noise=0),
        lambda: ShiftGenerator(kind="label", target=0),
        lambda: Generator("classification", n_classes=3, strength=1),
    ):
        with pytest.raises(ValueError):
            invalid()


def test_null_signal_and_offset_grid():
    with Generator("classification", prevalence=0.3, strength=0) as g:
        assert not g.sample(3)["truth"]["informative_features"].size
        a, b = list(sweep_grid(g, {"nFeatures": [5, 15]}, sample=40, offset=0))
        assert b["data"]["metadata"]["offset"] == 0
        np.testing.assert_array_equal(a["data"]["X"], b["data"]["X"][:, :5])
        np.testing.assert_array_equal(a["data"]["y"], b["data"]["y"])


def test_multiclass_rare_against_gaussian_quadrature():
    from scipy.special import softmax

    # Integrate directly over the two input normals, including the low-mass tails.
    grid = np.linspace(-9, 9, 541)
    x = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    weights = np.exp(-0.5 * (x * x).sum(axis=1))
    target = np.array([1e-6, 0.4999995, 0.4999995])
    with Generator(
        "classification",
        prevalence=target,
        strength=16,
        n_features=2,
        n_informative=2,
        seed=13,
    ) as g:
        truth = g.sample(2)["truth"]
        balance = truth["class_balance"]
        prob = softmax(
            x @ truth["parameters"].reshape(3, 2).T + balance["intercept"], axis=1
        )
        actual = np.average(prob, axis=0, weights=weights)
        assert abs(actual[0] / target[0] - 1) < 0.05
        np.testing.assert_allclose(actual, target, atol=0.0005)
        assert (
            abs(
                1
                - np.average(prob.max(axis=1), weights=weights)
                - balance["bayes_error"]
            )
            < 0.0005
        )


def test_sweep_values_are_isolated_from_replicates():
    axes = {"labelTransition": [[[0.5, 0.5], [0.25, 0.75]]]}
    with Generator("classification", label_transition=[[1, 0], [0, 1]]) as g:
        runs = sweep_grid(g, axes, sample=4, seeds=[1, 2])
        first = next(runs)
        first["values"]["labelTransition"][0][0] = 0.2
        assert axes["labelTransition"][0][0][0] == 0.5
        axes["labelTransition"][0][0][0] = 0.4
        second = next(runs)
        assert (
            second["values"]["labelTransition"]
            == second["data"]["metadata"]["recipe"]["params"]["labelTransition"]
        )


@pytest.mark.parametrize(
    "classes,width,rho,sd",
    [(3, 1, 0.6, 3), (4, 9, 0.7, 2), (5, 5, 0, 0), (128, 4, 0.4, 1)],
)
def test_multiclass_softmax(classes, width, rho, sd):
    from scipy.special import softmax

    target = np.arange(1, classes + 1, dtype=float)
    target /= target.sum()
    transition = np.roll(np.eye(classes), 1, axis=1)
    with Generator(
        "classification",
        prevalence=target,
        strength=sd,
        n_features=width + 2,
        n_informative=width,
        seed=3,
        shuffle_seed=31,
        correlation=rho,
        label_transition=transition,
    ) as g:
        d = g.sample(241, seed=91, offset=0)
        t = d["truth"]
        bal = t["class_balance"]
        assert g.recipe["params"]["nClasses"] == classes
        assert t["informative_features"].size == (width if sd else 0)
        np.testing.assert_allclose(bal["prevalence"], target, rtol=1e-9)
        coef = t["parameters"].reshape(classes, -1)
        v = coef - coef.mean(axis=0)
        pair_variance = (
            2
            * ((1 - rho) * (v * v).sum() + rho * (v.sum(axis=1) ** 2).sum())
            / (classes - 1)
        )
        assert abs(np.sqrt(pair_variance) - sd) < 1e-11
        raw = softmax(d["X"] @ coef.T + bal["intercept"], axis=1)
        np.testing.assert_allclose(raw, t["original_probabilities"], atol=1e-13)
        np.testing.assert_allclose(raw @ transition, t["probabilities"], atol=1e-13)
        np.testing.assert_array_equal(d["y"], (t["original_labels"] + 1) % classes)
        np.testing.assert_array_equal(
            d["y"][97:], g.sample(144, seed=91, offset=97)["y"]
        )
        if sd == 0:
            assert bal["bayes_error"] == pytest.approx(1 - target.max())
        if classes < 10:
            test = g.sample(70000, seed=81)
            p = test["truth"]["original_probabilities"]
            np.testing.assert_allclose(p.mean(axis=0), target, atol=0.006)
            assert abs(1 - p.max(axis=1).mean() - bal["bayes_error"]) < 0.006
        with Generator.from_recipe(json.loads(json.dumps(g.recipe))) as replay:
            np.testing.assert_array_equal(
                d["y"], replay.sample(241, seed=91, offset=0)["y"]
            )


@pytest.mark.parametrize(
    "invalid",
    [
        {"prevalence": [0, 0.5, 0.5]},
        {"prevalence": [0.3, 0.3, 0.3]},
        {"prevalence": [0.3, 0.3, 0.4], "n_classes": 4},
        {"prevalence": [0.3, 0.3, 0.4], "strength": np.inf},
        {"prevalence": [True, 0.25, 0.25]},
        {"prevalence": [1 / 129] * 129},
    ],
)
def test_multiclass_invalid(invalid):
    with pytest.raises(ValueError):
        Generator("classification", **invalid)


def test_unified_draws_and_recipe_replay():
    import wlearn_gen as gen

    reserved = {
        "seed",
        "processSeed",
        "offset",
        "history",
        "horizon",
        "levels",
        "interventions",
        "domain",
    }
    for name, entry in gen.catalog().items():
        assert not reserved.intersection(entry["params"])
        if name == "contaminate":
            X = gen.sample("moons", 40)["X"]
            np.testing.assert_equal(
                gen.sample(name, X, seed=33),
                gen.contaminate(X, seed=33, **entry["params"]),
            )
            continue
        draw = dict(seed=13, offset=2)
        args = (entry["sample"].get("groupSizes", 9),)
        if entry["unit"] == "ticks":
            args = ()
            draw.update(history=16, horizon=4, levels=[0.2, 0.8])
        if name == "uplift":
            draw["interventions"] = {"treatment": 1}
        params = dict(domain="target") if entry["generator"] == "shift" else {}
        options = params
        if entry.get("processSeed"):
            params, options = dict(seed=67), dict(process_seed=67)
        d = gen.sample(name, *args, **draw, **options)
        recipe = json.loads(json.dumps(d["metadata"]["recipe"]))
        with gen.create(name, **params) as g, gen.from_recipe(recipe) as replay:
            np.testing.assert_equal(d, g.sample(*args, **draw))
            np.testing.assert_equal(d, replay.sample(*args, **draw))


def test_one_off_seeds_and_bad_options():
    import wlearn_gen as gen

    seeded = {k for k, v in gen.catalog().items() if v.get("processSeed")}
    assert seeded == {
        "regression",
        "classification",
        "blobs",
        "randomFunction",
        "randomBoundary",
        "sparseRegression",
        "sparseClassification",
    }
    for name in seeded:
        with gen.create(name) as g:
            data = gen.sample(name, 100, seed=5)
            np.testing.assert_equal(data, g.sample(100, seed=5))
            np.testing.assert_equal(data, gen.sample(name, seed=5, process_seed=0))
            assert gen.sample(name, process_seed=5)["metadata"]["recipe"] != g.recipe
    assert gen.sample("electricity", horizon=6)["metadata"]["history"] == 336
    for name, n, options in [
        ("moons", 10, {"process_seed": 1}),
        ("electricity", 8, {}),
        ("survival", None, {"history": 5}),
        ("table", None, {"domain": "source"}),
        ("ranking", 9, {}),
        ("regression", 9, {"interventions": {}}),
        ("contaminate", [[1], [2]], {"offset": 0}),
        ("contaminate", [[1], [2]], {"process_seed": 0}),
        ("moons", None, {"seed": -1}),
    ]:
        with pytest.raises(ValueError):
            gen.sample(name, n, **options)
    for generator in ("dense", "electricity", "uplift", "contaminate", [], None):
        with pytest.raises(ValueError):
            gen.from_recipe(dict(generator=generator, params={}, version=1))
    with pytest.raises(ValueError):
        gen.from_recipe(None)


def test_one_off_releases_generator(monkeypatch):
    from wlearn_gen import _catalog

    # Retain the handles so destruction cannot mask a missing context exit.
    handles = []

    def track(*args, **kwargs):
        g = create(*args, **kwargs)
        handles.append(g)
        return g

    monkeypatch.setattr(_catalog, "create", track)
    d = sample("regression", 5)
    with pytest.raises(ValueError):
        sample("regression", 0)
    assert len(handles) == 2
    for g in handles:
        with pytest.raises(RuntimeError, match="disposed"):
            g.sample(2)
    assert d["y"].shape == (5,)
