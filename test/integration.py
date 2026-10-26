"""Optional public Wlearn consumer test; dependencies resolved from environment."""

import numpy as np
from wlearn_gen import TableGenerator
from wlearn.preprocess import Preprocessor
from wlearn.pipeline import Pipeline
from wlearn.cv import cross_val_score

with TableGenerator(
    [
        {"name": "x", "missing": {"mechanism": "mcar", "rate": 0.2}},
        {
            "name": "city",
            "distribution": "categorical",
            "categories": ["Paris", "東京", ""],
            "missing": {"mechanism": "mcar", "rate": 0.2},
        },
        {"name": "y", "parents": {"x": 2}, "scale": 0.1},
    ],
    targets=["y"],
) as g:
    d = g.sample(301, seed=12)
pp = Preprocessor(encode="onehot", impute="mean", scale="standard")
restored = None
try:
    transformed = pp.fit_transform(d["X"])
    assert np.isfinite(transformed).all()
    restored = Preprocessor.load(pp.save())
    np.testing.assert_array_equal(restored.transform(d["X"]), transformed)
finally:
    pp.dispose()
    if restored:
        restored.dispose()
fits = []


class Probe:
    def fit(self, X, y):
        assert np.isfinite(X).all()
        fits.append(len(X))

    def predict(self, X):
        assert np.isfinite(X).all()
        return np.zeros(len(X))

    def dispose(self):
        pass


class Factory:
    @staticmethod
    def create(params):
        return Pipeline(
            [
                ("prepare", Preprocessor(encode="onehot", impute="mean")),
                ("probe", Probe()),
            ]
        )


cross_val_score(Factory, d["X"], d["y"], task="regression", scoring="neg_mse", cv=3)
assert len(fits) == 3
print(
    "Typed generated data: preprocessing persistence and three Python CV folds passed"
)
