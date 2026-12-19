# Wlearn Gen for Python

Generate NumPy datasets with known coefficients, probabilities and outcomes.
Use the same process for training and testing, or vary one parameter to see
where a method starts to fail.

[Project and mathematical reference](https://github.com/wlearn-org/gen#readme) · [JavaScript guide](https://github.com/wlearn-org/gen/blob/main/js/README.md) · [Python API](#api-reference)

## Install

```sh
python -m pip install wlearn-gen
```

Requires Python 3.9+ and NumPy 1.23+. The Linux x86-64 wheel supports standard
CPython with glibc 2.28+. Building from source needs a C compiler and Python
development headers.

## Generate a dataset

```python
import wlearn_gen as gen

d = gen.sample("regression", 1000, target_r2=0.8, seed=5)
X, y = d["X"], d["y"]
print(X.shape, y.shape)  # (1000, 10) (1000,)
print(d["truth"]["calibration"])
```

`X` contains the inputs and `y` the noisy responses. For each row,
`d["truth"]["clean_target"]` gives the expected response before noise.
The target R² of 0.8 describes the population. The measured R² of a model
depends on the observations and the fit.

## Reuse a generator

To compare classification methods, draw two independent samples from one
fixed process. Here only four columns directly affect the label distribution.
Gen shuffles the columns and records their new positions.

```python
import wlearn_gen as gen

g = gen.create("classification", n_features=20, n_informative=4,
               prevalence=[0.8, 0.15, 0.05], strength=2, shuffle_seed=17, seed=7)
train = g.sample(5000, seed=1)
test = g.sample(1000, seed=2)

print(train["truth"]["informative_features"])  # [ 5  7  9 14]
p = g.probabilities(test["X"])
print(p[0].round(4))  # [0.8173 0.168  0.0147]
```

Fit on `train["X"]` and `train["y"]`. Compare predicted probabilities with
`p`, or compare predicted labels with `test["y"]`. Even the most likely class
can differ from the observed label.

## Main concepts

**Preset and process.** A preset supplies defaults. `gen.create("electricity")`
returns a `SeriesGenerator` with daily and weekly cycles. A named process
keeps its parameters across draws. `gen.sample` constructs a temporary
process, draws once and closes it. You only need the class name when
constructing a process directly.

**Seeds.** A process seed fixes random coefficients or centres. A sample seed
draws observations. Both default to zero and accept integers from 0 to
4,294,967,295. Reusing the same seed and settings repeats the same data.
These calls are equivalent.

```python
import numpy as np
import wlearn_gen as gen

a = gen.sample("regression", 100, process_seed=42, seed=5)
g = gen.create("regression", seed=42)
b = g.sample(100, seed=5)
np.testing.assert_array_equal(a["y"], b["y"])
```

**Truth and metadata.** Keep `truth` for evaluation and `metadata` for
reproduction. Recipes contain resolved parameters. Save the draw settings
separately, including the seed, size, offset and any interventions.

```python
import json
import numpy as np
import wlearn_gen as gen

d = gen.sample("electricity", history=336, horizon=24, seed=7)
saved = json.dumps(d["metadata"]["recipe"])
g = gen.from_recipe(json.loads(saved))
again = g.sample(history=336, horizon=24, seed=7)
np.testing.assert_array_equal(again["truth"]["outcomes"], d["truth"]["outcomes"])
```

**Names.** Use snake_case for Python keywords, methods and result fields.
Preset names such as `randomFunction`, keys inside component dictionaries
such as `seriesId` and `levelSd`, and paths inside recipes such as `targetR2`
use the same spelling in both languages.

## API reference

[Drawing data](#drawing-data) · [Experiments](#paired-experiments) · [Dense data](#dense-data) · [Functions and CSR](#functions-and-sparse-data) · [Shifts](#source-and-target-domains) · [Time series](#time-series) · [Drift and groups](#streams-sequences-and-groups) · [Tables](#mixed-tables-and-interventions) · [Survival and ranking](#survival-and-ranking) · [Anomalies](#clusters-and-anomalies)

### Drawing data

| Call | Returns |
|---|---|
| `gen.sample(name, n=None, *, seed=0, process_seed=None, offset=None, **options)` | One dataset dictionary |
| `gen.create(name, **options)` | A reusable generator with preset defaults and your overrides |
| `g.sample(n, *, seed=0, offset=…)` | A dataset from the existing generator. See the size rules below |
| `g.recipe` | A copy of the JSON-compatible process definition |
| `gen.from_recipe(recipe)` | The appropriate generator, without applying preset defaults again |
| `gen.catalog()` | A fresh dictionary of all 58 named examples |
| `gen.capabilities(g)` | `queries`, `interventions` and `offset_unit` for the configured process |
| `gen.generators` | The 17 names accepted by the dense `Generator` class |
| `g.dispose()` | Release native state. Calling it again is safe |

```python
import wlearn_gen as gen

for name, entry in gen.catalog().items():
    if entry["unit"] == "ticks":
        print(name, entry["sample"])
print(gen.capabilities(gen.create("regression")))
```

Catalog entries contain `task`, `generator`, `unit`, `params`, `sample` and
selected `truth` fields. The optional `processSeed` flag marks the seven
presets that accept `seed` during construction or `process_seed` in a one-off
draw. These are `regression`, `classification`, `blobs`, `randomFunction`,
`randomBoundary`, `sparseRegression` and `sparseClassification`.
Capability query names are portable, so `noiseScale` means `g.noise_scale`.

| Family | What to pass for `n` | What `offset` counts |
|---|---|---|
| Dense, functions, sparse, shifts, tables, clusters, survival, drift | Number of rows | Rows |
| `sequence` | Number of pairs, two examples each | Pairs |
| `ranking` | Documents per query, e.g. `[3, 6, 2]` | Queries |
| `grouped`, `longitudinal` | Rows or subjects per group | Groups |
| Series | Omit `n` and pass `history`, `horizon` and optional `levels` | Ticks |
| `contaminate` | Original dense matrix | Unsupported |

Only top-level `sample` supplies a default size. On a reusable generator
specify the size or both window lengths. All classes support
`Class.from_recipe(recipe)`, `g.recipe`, `g.sample`, `g.dispose()` and
the context manager protocol. Python releases native state on destruction.
Use `with gen.create(...) as g:` to close generators promptly in loops.
Returned arrays remain valid after closing. A single native allocation
is limited to 256 MiB.

### Paired experiments

`gen.sweep(g, parameter, values, *, sample, seeds=(0,), offset=None)`
yields dictionaries with `value`, `seed` and `data`.
`gen.sweep_grid(g, axes, *, sample, seeds=(0,), offset=None)` varies
multiple paths and returns a `values` dictionary for each combination.

```python
import wlearn_gen as gen

g = gen.create("regression", target_r2=0.8, n_features=20)
axes = {"targetR2": [0.5, 0.8], "nInformative": [2, 5]}
for run in gen.sweep_grid(g, axes, sample=500, seeds=[3, 4]):
    d = run["data"]
    print(run["values"], run["seed"], d["truth"]["calibration"]["noise"])
```

Use paths that exist in `g.recipe["params"]`, including numeric indices
such as `volatility.0.sd`. The last axis varies fastest and each combination
gets every seed. Iteration is lazy. For a series pass a window dictionary
as `sample`. The base process stays unchanged.

### Dense data

`gen.Generator(name, **params)` accepts `regression`, `classification`,
`friedman1`, `friedman2`, `friedman3`, `peak`, `moons`, `circles`, `spirals`,
`blobs`, `hastie`, `ringnorm`, `twonorm`, `threenorm`, `xor`, `swissRoll`
and `waveform`. See the [dimensions and formulas](https://github.com/wlearn-org/gen#dense-benchmarks).

`X` is a contiguous float64 matrix. `y` is a float64 vector for regression
or int32 class indices. `g.parameters` contains the coefficients or centres
for a randomized dense process.

| Control | Options |
|---|---|
| Features | `n_features`, `n_informative`, `correlation`, `shuffle_seed` |
| Regression | `intercept`, `interaction` and one of `noise`, `target_r2` or `snr` |
| Noise | `noise_distribution`, `noise_slope`, `noise_df` for Student-t noise |
| Classification | `n_classes`, `prevalence`, `strength`, `label_transition` |
| Geometry and mixtures | `cycles`, `cluster_std`, `separation`, `sampling`, `class_weights` |

Use a scalar `prevalence` for binary class 1 or a vector for 3–128 classes.
Targets describe the population before label corruption. Multiclass
prevalence and Bayes error are numerical estimates. Each row of
`label_transition` gives the distribution of observed labels for one true
class. Inspect `truth["original_labels"]` when applying a transition.

For regression, Friedman and Peak, `g.mean(X)` and `g.noise_scale(X)`
return vectors. `g.quantiles(X, levels)` returns one column per level.
For classification and IID Gaussian mixtures, `g.probabilities(X)` and
`g.original_probabilities(X)` return probabilities after and before
label corruption. Supported mixtures are `blobs`, `ringnorm`, `twonorm`
and `threenorm` with `sampling="iid"`.

```python
import wlearn_gen as gen

g = gen.create("regression", noise=0.5, noise_slope=1,
               noise_distribution="exponential", interaction=2)
d = g.sample(200, seed=1)
print(g.mean(d["X"]).shape, g.quantiles(d["X"], [0.05, 0.95]).shape)
```

For dense chunks set `offset=0` on the first draw. Omitting it selects a
different whole-draw random stream. Balanced mixtures put one of each class
in every aligned block of K rows before label corruption. An interior
slice can include two partial blocks.

```python
import numpy as np
import wlearn_gen as gen

g = gen.create("blobs", n_classes=3)
whole = g.sample(99, seed=6, offset=0)
tail = g.sample(82, seed=6, offset=17)
np.testing.assert_array_equal(tail["X"], whole["X"][17:])
assert np.bincount(whole["y"]).tolist() == [33, 33, 33]
```

### Functions and sparse data

`gen.FunctionGenerator(**options)` underlies `randomFunction` and
`randomBoundary`. Both accept `n_features`, `n_informative`, `seed`,
`family`, `n_terms`, `max_interaction` and `nonlinearity`. Choose
`task="regression"` with `target_r2` or `task="classification"` with
`strength`. Use `mean(X)` for regression and `probabilities(X)` for
classification. `contributions(X)` divides each term's score among its
features. These contributions sum to the raw score.

```python
import numpy as np
import wlearn_gen as gen

g = gen.create("randomBoundary", family="fourier", strength=3, seed=8)
d = g.sample(100, seed=4)
np.testing.assert_allclose(g.contributions(d["X"]).sum(axis=1),
                           d["truth"]["score"], atol=1e-12)
```

`gen.SparseGenerator(**options)` supports `sparseRegression` with `noise`
and `sparseClassification` with `strength`. Choose `task`, `n_features`,
`n_informative`, `density`, `distribution` (`"powerLaw"` or `"uniform"`)
and `seed`. `X` contains `data`, `indices`, `indptr` and `shape` for a CSR
matrix. Truth contains the score and active coefficient prefix.

```python
import wlearn_gen as gen

d = gen.sample("sparseRegression", 200, n_features=1_000_000, density=1e-5)
x = d["X"]
print(x["shape"], x["indptr"][-1])  # (200, 1000000) 2000
```

With SciPy installed, use `scipy.sparse.csr_matrix((x["data"], x["indices"],
x["indptr"]), shape=x["shape"])`.

### Source and target domains

`gen.ShiftGenerator(kind=…, domain=…, source=…, target=…)` fixes the
domain in the recipe. Use `covariateShift`, `conceptShift`, `labelShift`,
`shortcutShift`, `extrapolationShift`, `missingnessShift` or `corruptionShift`.
The [shift definitions](https://github.com/wlearn-org/gen#source-and-target-shifts)
explain the meaning of each parameter. Use matching seeds for paired
comparisons or separate seeds for training and testing.

```python
import wlearn_gen as gen

train = gen.sample("shortcutShift", 1000, domain="source", seed=1)
test = gen.sample("shortcutShift", 500, domain="target", seed=2)
print(test["truth"]["probabilities"].shape)  # (500, 2)
```

### Time series

`gen.SeriesGenerator.preset(name, **overrides)` is the series-specific
form of `gen.create(name, **overrides)`. Available presets are `electricity`,
`panel`, `promotions`, `intermittent`, `levelShift`, `randomWalk`, `localTrend`,
`sensor`, `arma`, `volatility`, `growth`, `coupled` and `renewal`.

```python
import wlearn_gen as gen

d = gen.sample("electricity", history=336, horizon=24, levels=[0.1, 0.9], seed=7)
past = d["inputs"]["history"]["series"][0]["y"]
print(len(past), d["truth"]["quantiles"].shape)  # 336 (24, 2)
print(d["truth"]["mean"][:3].round(6))  # [51.458115 52.389558 53.363936]
```

`gen.SeriesGenerator(**options)` builds a custom process. Set `series` IDs,
`trend`, `cycles`, `residual`, `volatility`, `events`, `link` and `faults`.
For intermittent demand use `demand` with optional `series` and `faults`.
A preset override updates individual keys in a component and replaces lists.
The [series reference](https://github.com/wlearn-org/gen#time-series-and-panels)
gives the component fields and equations.

```python
import wlearn_gen as gen

g = gen.SeriesGenerator(
    series=["north", "south"],
    trend={"level": 50, "slope": 0.1, "levelSd": 0.2},
    residual={"phi": 0.7, "common": 0.4},
    faults=[{"kind": "gap", "seriesId": "south", "at": 20, "duration": 3}],
)
d = g.sample(history=60, horizon=12, seed=7)
assert d["truth"]["missing"].sum() == 3
print(d["truth"]["conditioning"])  # latent
```

Pass only `inputs` to the forecaster. `truth` contains the realized future
in `outcomes`, its `mean`, `variance` and `quantiles` in series-major order.
The clean and observed timelines have shape `(series, history + horizon)`.
When `conditioning` is `"latent"`, the forecast uses information such as
the true trend state that a learner may have to infer.

### Streams, sequences and groups

| Constructor | Options and results |
|---|---|
| `gen.DriftGenerator(**options)` | `position`, `width` and `period` set timing. Default drift uses `slope` and `flip`. `kind="threshold"` adds `threshold` and `next_threshold`, `"covariate"` uses `shift` and `"regression"` uses `slope`, `next_slope` and `noise`. Inspect `truth["mix"]` and `probability` or `mean`. |
| `gen.SequenceGenerator(**options)` | `length`, `channels`, `channel`, `width`, `amplitude`, `noise`, `delay`, `distractors` and `distractor_amplitude`. Returns paired examples and motif starts. |
| `gen.GroupedGenerator(**options)` | `slope`, `intercept_sd`, `slope_sd` and `noise`. Compare `group_mean` and `population_mean`. |
| `gen.LongitudinalGenerator(**options)` | Group controls plus `visits`, `subject_sd`, `time_slope`, `assignment`, `effect`, `heterogeneity`, `missing` and `dropout`. Returns group and subject IDs, treatment and potential outcomes. |

```python
import numpy as np
import wlearn_gen as gen

stream = gen.sample("regressionDrift", 500, position=250, width=0)
pairs = gen.sample("sequence", 20, channels=2, delay=6, distractors=3)
print(pairs["X"].shape)  # (40, 64, 2)
groups = gen.sample("grouped", [2, 1, 3], intercept_sd=2)
study = gen.sample("longitudinal", [4] * 12, visits=3, dropout=0.1, seed=73)
assert len(study["y"]) == 144
np.testing.assert_array_equal(np.isnan(study["y"]), study["truth"]["missing"])
```

Use `regressionDrift` for a changing slope. The binary presets are `drift`,
`thresholdDrift` and `covariateDrift`.
Use `groups` to hold out entire pairs or groups. In repeated measurements,
choose whether you want to test new subjects, new groups or future visits.

### Mixed tables and interventions

The `uplift` preset returns treatment assignments separately from the
features. For other tables you choose which columns to expose.

Use `gen.TableGenerator.preset(name, **overrides)` for `table`, `proxies`,
`multioutput` or `multilabel`. For a custom schema use
`gen.TableGenerator(columns, *, correlation=None, targets=None,
features=None, treatment=None)`. Define parents before their children.

```python
import wlearn_gen as gen

columns = [
    {"name": "x"},
    {"name": "z", "parents": {"x": 0.5},
     "missing": {"mechanism": "mar", "rate": 0.2, "driver": "x"}},
    {"name": "y", "parents": {"z": 2}},
]
g = gen.TableGenerator(columns, targets=["y"])
d = g.sample(200, seed=7)
print(d["X"]["schema"], d["truth"]["missing"].sum())
```

`X` has `rows`, `schema` and `columns`. Each column has `data` and a packed
`validity` bitmap. `y` is a vector, a matrix for multiple targets, or
`None` for no targets. `truth` retains complete `values`, `missing`,
`missing_probability` and `structural_mean`. See the [column options](https://github.com/wlearn-org/gen#column-parameters-and-correlation)
for distributions, dependencies and missingness.

`gen.TableGenerator.uplift(selection=1.2, effect=1, heterogeneity=0.75,
noise=1)` creates a binary treatment with an effect that depends on `x`.
Use the same seed for both interventions to hold the other draws fixed.

```python
import numpy as np
import wlearn_gen as gen

treated = gen.sample("uplift", 500, seed=7, interventions={"treatment": 1})
control = gen.sample("uplift", 500, seed=7, interventions={"treatment": 0})
x = treated["X"]["columns"][0]["data"]
np.testing.assert_allclose(treated["y"] - control["y"], 1 + 0.75*x, atol=1e-12)
```

### Survival and ranking

The `survival` preset starts with coefficients `[0.6, -0.4]`, shape 1.4,
scale 4 and uniform censoring between 2 and 8. The direct constructor
requires coefficients and defaults to an uncensored exponential process.

`gen.SurvivalGenerator(coefficients, **options)` accepts Weibull `shape`
and `scale`, random `censoring` bounds and an administrative `end_time`.
With shape 1 you can switch rates using `change_time`, `after_scale` and
`after_coefficients` together. `y` contains observed `time` and `event`.
Use `survival(X, times)`, `hazard(X, times)`, `cumulative_hazard(X, times)`
and `quantiles(X, levels)` for the latent event distribution.

```python
import wlearn_gen as gen

g = gen.create("survival", coefficients=[0.6, -0.4], shape=1.4, scale=4,
               censoring=[2, 8], end_time=6)
d = g.sample(500, seed=7)
print(g.survival(d["X"], [1, 2, 4]).shape)  # (500, 3)
print(d["y"]["event"].mean())
```

`gen.RankingGenerator(thresholds=(-0.7, 0, 0.7), noise=0)` assigns integer
grades using a score and optional noise. Keep each query in one fold.

```python
import wlearn_gen as gen

d = gen.sample("ranking", [1, 8, 3], offset=10, seed=7)
print(d["groups"].tolist())  # query IDs 10, 11 and 12
print(d["truth"]["score"].shape)  # (12,)
```

### Clusters and anomalies

The `clusters` preset places centres at (0, 0) and (4, 5). Choose
`bayesError` instead to specify the overlap between two Gaussian classes.

`gen.ClusterGenerator(centers, *, covariances=None, weights=None, lines=None,
df=0)` draws Gaussian or Student-t mixtures. `truth["locations"]` holds
positions before noise. With Student-t noise supply scale matrices.
`gen.ClusterGenerator.from_bayes_error(error, n_features=2)` chooses two
Gaussian centres for a specified population classification error.

```python
import wlearn_gen as gen

d = gen.sample("bayesError", 10000, error=0.1, n_features=4, seed=7)
predicted = d["X"].sum(axis=1) > 0
print((predicted != d["y"]).mean())  # varies around 0.1
changed = gen.sample("contaminate", d["X"], kind="dependency", rate=0.05, seed=7)
print(changed["truth"]["affected"].sum())
```

`gen.contaminate(X, *, kind="global", rate=0.1, magnitude=5, seed=0)`
accepts `global`, `local`, `dependency` and `cluster`. The `contaminate`
preset defaults to `dependency`. Both return a modified copy, a binary
injection label for each row and a cell mask. An injection can leave a
value unchanged. This operation uses the entire supplied matrix.

## License

Apache-2.0. See the [project references](https://github.com/wlearn-org/gen#references-and-license).
