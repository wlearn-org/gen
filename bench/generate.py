"""Generation throughput, not estimator-quality evidence."""

import json
import os
import platform
import statistics
import time
from wlearn_gen import (
    Generator,
    TableGenerator,
    ClusterGenerator,
    SurvivalGenerator,
    RankingGenerator,
    SeriesGenerator,
    SequenceGenerator,
    DriftGenerator,
    GroupedGenerator,
    LongitudinalGenerator,
    contaminate,
    generators,
    from_catalog,
    __version__,
)

def sample(process, rows, seed):
    if isinstance(process, SeriesGenerator):
        ticks = rows // len(process.recipe["params"]["series"])
        return process.sample(history=ticks * 4 // 5, horizon=ticks // 5, seed=seed)
    if isinstance(process, (RankingGenerator, GroupedGenerator)):
        return process.sample([10] * (rows // 10), seed=seed)
    if isinstance(process, LongitudinalGenerator):
        return process.sample([10] * (rows // 50), seed=seed)
    if isinstance(process, SequenceGenerator):
        return process.sample(rows // 2, seed=seed)
    return process.sample(rows, seed=seed)


results = []
for name in generators:
    with Generator(name) as g:
        g.sample(100)
        timings = []
        for seed in range(5):
            start = time.perf_counter()
            d = g.sample(10000, seed=seed)
            timings.append((time.perf_counter() - start) * 1000)
        results.append(
            {
                "name": name,
                "rows": 10000,
                "cols": d["X"].shape[1],
                "median_ms": statistics.median(timings),
                "xy_bytes": d["X"].nbytes + d["y"].nbytes,
            }
        )
columns = [dict(name=f"x{i}") for i in range(8)] + [
    dict(name="city", distribution="categorical", categories=["Paris", "東京", ""]),
    dict(name="y", parents={"x0": 2, "x1": 1}, scale=0.2),
]
for name, g in [
    *((name, from_catalog(name)) for name in ("randomFunction", "randomBoundary", "sparseRegression", "sparseClassification", "shortcutShift")),
    ("survival", SurvivalGenerator([.6, -.4], shape=1.4, scale=4, censoring=[2, 8])),
    ("uplift", TableGenerator.uplift()),
    ("bayes_error", ClusterGenerator.from_bayes_error(.1, n_features=4)),
    ("ranking", RankingGenerator()),
    ("calibrated", Generator("regression", interaction=2, shuffle_seed=0, target_r2=.65)),
    ("corruption", Generator("classification", label_transition=[[.8, .2], [.1, .9]])),
    ("delayed", SequenceGenerator(channels=2, delay=6, distractors=4)),
    *((name, SeriesGenerator.preset(name)) for name in ("arma", "volatility", "growth", "coupled", "renewal", "localTrend")),
    ("panel", SeriesGenerator.preset("panel")),
    ("intermittent", SeriesGenerator.preset("intermittent")),
    ("drift", DriftGenerator()),
    *((kind+"Drift", DriftGenerator(kind=kind)) for kind in ("threshold","regression","covariate")),
    ("longitudinal", LongitudinalGenerator(visits=5, dropout=.1, missing=.05)),
    ("sequence", SequenceGenerator()),
    ("grouped", GroupedGenerator()),
    ("mixed_table", TableGenerator(columns, targets=["y"])),
    (
        "correlated_table",
        TableGenerator(
            [dict(name=f"x{i}") for i in range(10)],
            correlation=[[1 if i == j else 0.5 for j in range(10)] for i in range(10)],
        ),
    ),
    ("student_clusters", ClusterGenerator([[0] * 10, [3] * 10], df=5)),
    (
        "student_response",
        Generator("regression", noise=1, noise_distribution="studentT"),
    ),
]:
    with g:
        sample(g, 100, 0)
        timings = []
        for seed in range(5):
            start = time.perf_counter()
            d = sample(g, 10000, seed)
            timings.append((time.perf_counter() - start) * 1000)
        results.append(
            dict(
                name=name,
                rows=10000,
                median_ms=statistics.median(timings),
                recipe=g.recipe,
            )
        )
        if name == "student_clusters":
            for kind in ["global", "local", "dependency", "cluster"]:
                contaminate(d["X"][:100], kind=kind)
                timings = []
                for seed in range(5):
                    start = time.perf_counter()
                    contaminate(d["X"], kind=kind, seed=seed)
                    timings.append((time.perf_counter() - start) * 1000)
                results.append(
                    dict(
                        name="contaminate_" + kind,
                        rows=10000,
                        cols=10,
                        median_ms=statistics.median(timings),
                    )
                )
print(
    json.dumps(
        {
            "version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "affinity": sorted(os.sched_getaffinity(0)),
            "results": results,
        },
        indent=2,
    )
)
