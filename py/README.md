# wlearn-gen

Reproducible synthetic datasets from one C11 implementation, available in browsers,
Node.js and Python. Each draw separates learner inputs from generator-specific truth.

## Quick start

### Python

```sh
python -m pip install wlearn-gen
```

```python
from wlearn_gen import Generator

generator = Generator('regression', n_features=8, n_informative=3,
                      correlation=0.5, noise=0.2, seed=7)
train = generator.sample(200, seed=1)
test = generator.sample(100, seed=2)
print(train['X'].shape, test['X'].shape)  # (200, 8) (100, 8)
```

### JavaScript

```sh
npm install @wlearn/gen
```

```js
const { Generator } = require('@wlearn/gen')

async function main() {
  const generator = await Generator.create('regression', {
    nFeatures: 8, nInformative: 3, correlation: 0.5, noise: 0.2, seed: 7
  })
  const train = generator.sample(200, { seed: 1 })
  const test = generator.sample(100, { seed: 2 })
  console.log(train.X.rows, test.X.rows) // 200 100
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

The process seed fixes regression/classification coefficients or blob centres.
The sample seed draws new observations without changing those parameters. Seed zero
is valid. Defaults are deterministic. This is a new implementation, not a bitwise
replacement for mkdata, sklearn or R generators.

Explore [controlled experiments](#control-difficulty), [the catalog](#catalog-and-matched-experiments),
[time series](#time-series-and-panels), [local trends](#local-linear-trends),
[drift and sequences](#drift-sequences-and-repeated-observations),
[longitudinal data](#longitudinal-and-hierarchical-data),
[regression truth](#query-ground-truth),
[mixed tables](#mixed-tables-and-missingness),
[uplift](#uplift-and-feature-selection),
[survival](#survival-and-censoring),
[ranking](#grouped-ranking),
[controlled classification error](#target-a-classification-error)
and [clusters and anomalies](#controlled-clusters-and-anomalies).

<details>
<summary>Generator catalogue, parameters and sampling rules</summary>

## Generators

| Name | Features | Target and convention |
|---|---:|---|
| `friedman1` | >=5, default 10 | Standard Friedman 1 function; uniform inputs |
| `friedman2`, `friedman3` | 4 | Standard Friedman domains and functions |
| `regression` | default 10 | Linear response, optional intercept and interaction; first `nInformative` coefficients nonzero |
| `classification` | default 10 | Multiclass softmax model, sampled labels; known probabilities |
| `blobs` | default 10 | Gaussian mixture; fixed centres and spherical `clusterStd` |
| `moons` | 2 | Two semicircles, centres (0,0) and (1,0.5), independent uniform angles |
| `circles` | 2 | Concentric circles of radius 1 and 0.5 |
| `spirals` | 2 | Opposite Archimedean spirals, independent uniform positions |
| `peak` | default 10 | Radius uniform in (0,3); random direction; response 25 exp(-r^2/2) |
| `hastie` | 10 | Standard normal features; label = sum of squares >9.34 |
| `ringnorm` | default 20 | Class0 N(1/sqrt(p),I); class1 N(0,4I) |
| `twonorm` | default 20 | Normal classes with means +/-2/sqrt(p), identity covariance |
| `threenorm` | default 20 | Class0 mixes those two means; class1 alternates coordinate signs |
| `xor` | >=2, default 10 | Opposite signs of the first two independent normal features |
| `swissRoll` | 3 | Swiss roll; target is the latent roll coordinate |
| `waveform` | 21 | Mixtures of two of three triangular waves with unit normal feature noise |

`generators` exports the supported dense names. Dimensions and names are validated in C.
JavaScript uses camelCase parameters; Python uses snake_case, but generator names
are identical, including `swissRoll`.

## Parameters and noise

- `nFeatures`: 1..4096, subject to each generator's fixed dimension.
- `nInformative`: default 5; used by regression/classification, must not exceed width.
- `nClasses`: 2..128 for classification/blobs, default 2/3 respectively.
  Other classification generators have two classes; waveform has three.
- `correlation`: [0,1), regression/classification only. Equicorrelated normal inputs.
  Correlated proxy features can be predictive even when their coefficient is zero.
- `noise`: default 0. Response SD for Friedman, regression and Peak (Gaussian by default);
  additional Gaussian feature SD for other generators. Classification uses intrinsic
  categorical sampling and requires noise=0. Waveform always includes unit feature noise.
- `clusterStd`: positive, default 1, Gaussian blob SD.
- `separation`: nonnegative, default 3, SD of random blob centres. It does not
  guarantee an overlap or Bayes error.
- `cycles`: positive, default 1, spiral turns.

- `seed`: unsigned 32-bit integer, default 0, process parameter randomness.

Nondefault settings that do not apply to a generator are rejected.

Fixed geometric/mixture classes use quotas differing by at most one, then shuffle
all rows together. Hastie, XOR and softmax classification do not force class counts.
Tiny draws may omit classes. Omitting `offset` preserves the original
whole-draw shuffle. For chunked sampling, pass an explicit offset on every
call, starting at zero. With the same sample seed, rows 0 to 99 followed by
rows 100 to 199 then equal one 200-row draw starting at zero. Each row index
must fit uint32. With fixed informative count and no feature shuffle,
regression and softmax classification also preserve existing features
and responses when appending nuisance columns in this mode.

For balanced mixtures with an explicit offset, each aligned block of K rows
contains a seeded permutation of the K classes. Counts in every prefix
starting at zero differ by at most one before label corruption. A slice
starting inside a block can include partial blocks at both ends. Adjacent
labels are dependent. Use `sampling: 'iid'` when you need independent labels
or custom class weights. Keep the offset setting when replaying a draw.

```python
import numpy as np
from wlearn_gen import Generator

with Generator("blobs", n_classes=3) as g:
    whole = g.sample(99, seed=6, offset=0)
    tail = g.sample(82, seed=6, offset=17)
    np.testing.assert_array_equal(tail["X"], whole["X"][17:])
    assert np.bincount(whole["y"]).tolist() == [33, 33, 33]
```

## Control the process

These options use recipe version 2. Existing calls without them retain version 1.

| Option (JS / Python) | Meaning |
|---|---|
| `sampling` | `'balanced'` (default) or `'iid'`; applies to geometric/mixture classes |
| `classWeights` / `class_weights` | Relative nonnegative weights for IID mixture classes; defaults to equal probabilities |
| `intercept` | Regression offset, default 0 |
| `interaction` | Regression coefficient of `X[:,0] * X[:,1]`, default 0; requires at least two informative features |
| `noiseDistribution` / `noise_distribution` | `'gaussian'`, `'laplace'`, `'logistic'`, `'exponential'` or `'studentT'` for response-noise regression |
| `noiseDf` / `noise_df` | Student-t degrees of freedom: (2,1000], default 5; other noise kinds require the default |
| `noiseSlope` / `noise_slope` | Nonnegative input-dependent noise multiplier, default 0 |

Response noise has mean zero and conditional SD
`noise * (1 + noiseSlope * abs(X[:,0]))`. Laplace and logistic draws are scaled
to unit variance; Student-t noise is also standardized to variance one. Exponential draws are centered by subtracting 1. Exponential
noise is asymmetric, so its conditional median differs from its conditional mean.
The noise controls apply to Friedman, regression and Peak, not Swiss roll.

IID sampling works with Moons, circles, spirals, blobs, Ringnorm, Twonorm,
Threenorm and waveform. Counts vary around the requested probabilities; rows
always total exactly `nSamples`. Hastie, XOR and softmax classification already
sample labels through their own generating mechanisms and reject this option.

Changing response-noise settings preserves the sampled feature matrix. Separately
seeded draws share one fixed response function; use separate seeds for training,
calibration and testing. Do not mix independently balanced draws and call them IID.

</details>

## Control difficulty

Set one of `targetR2` (Python `target_r2`), `snr` or `noise` when creating
a regression, Friedman or Peak process. The first two set a population target
before sampling. `snr` is signal variance divided by expected conditional
noise variance, in linear units. `targetR2` is the signal fraction of their
sum. For example, `snr=3` and `targetR2=0.75` specify the same problem.
A finite sample or a fitted model can give a different R².

```python
from wlearn_gen import Generator, sweep

with Generator("regression", n_features=30, n_informative=4,
               target_r2=0.5, shuffle_seed=17, seed=2) as g:
    for run in sweep(g, "targetR2", [0.2, 0.5, 0.9], sample=500, seeds=[3, 4]):
        d = run["data"]
        mu = d["truth"]["clean_target"]
        measured = 1 - ((d["y"] - mu) ** 2).mean() / d["y"].var()
        print(run["value"], run["seed"], measured, d["truth"]["informative_features"])
```

- `targetR2` lies in (0, 1]. One gives noiseless responses. `snr` must be
  positive and finite. The computed baseline SD must fit the supported
  noise range [0, 1e6]. `truth.calibration` reports `signalVariance`,
  `noiseVariance` and baseline `noise` (Python `signal_variance`,
  `noise_variance` and `noise`). The calculation includes correlation,
  interactions and `noiseSlope`. It uses analytic moments for regression and
  Peak, and numerical integration of the fixed Friedman laws.
- `shuffleSeed` (Python `shuffle_seed`) is a uint32 for any dense generator.
  `truth.featureOrder[j]` (`feature_order`) gives the original index of
  displayed column j. The order stays fixed across draws. Parameters and
  informative indices follow the displayed order, and all queries accept it.
  Interactions and input-dependent noise still use the original coordinates.

For classification, each row of `labelTransition` (Python `label_transition`)
gives the probabilities of the observed labels given one original label.
Supply one row and column per class. Entries are in [0, 1] and each row must
sum to one within 1e-12. Gen normalizes the accepted rows. Diagonal entries
preserve the sampled label.

```js
const { Generator, sweep } = require('@wlearn/gen')

async function main() {
  const g = await Generator.create('classification', {
    labelTransition: [[1, 0], [0, 1]], shuffleSeed: 17
  })
  const matrices = [[[1, 0], [0, 1]], [[0.95, 0.05], [0.4, 0.6]]]
  try {
    for await (const { data, seed } of sweep(g, 'labelTransition', matrices,
      { sample: 1000, seeds: [3, 4] })) {
      const changed = data.y.filter((v, i) => v !== data.truth.originalLabels[i])
      console.log(seed, changed.length / data.y.length)
    }
  } finally { g.dispose() }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

`truth.originalLabels` (`original_labels`) stores the sampled labels before
corruption. For softmax this can differ from `cleanTarget`, the modal class.
Where posterior queries are supported, `probabilities(X)` and
`truth.probabilities` describe the observed labels. They equal the original
class probabilities multiplied by the transition matrix. Use
`originalProbabilities(X)` or `truth.originalProbabilities` for the originals
(Python `original_probabilities`). Fixed mixture quotas apply before corruption.

### Rare binary classes

For binary `classification`, set `prevalence` to a population class-1
probability in [0.000001, 0.999999] and `strength` to the population SD of
the log odds in [0, 16]. Supplying either activates calibration. Defaults
in this mode are 0.5 and 1. Zero strength gives a constant probability.
Gen normalizes the coefficient difference under the input correlation and
solves for the intercept by integrating over a standard normal variable.

```python
from wlearn_gen import Generator

with Generator("classification", prevalence=0.001, strength=3, seed=7) as g:
    first = g.sample(100, seed=5, offset=0)
    second = g.sample(100, seed=5, offset=100)
    print(first["truth"]["class_balance"])
```

`truth.classBalance` reports `intercept`, `strength`, integrated
`prevalence` and estimated `bayesError` before label corruption. A rare
class can be absent from a small sample. Use `labelTransition` to change the
observed labels and probabilities. For example, flipping 10% of negatives
can dominate a 0.1% positive class.

### Multiclass prevalence

For 3 to 128 classes, pass a vector of class probabilities in label order.
Each entry must be at least 0.000001 and the sum must be one within 1e-12.
The vector sets `nClasses`. If you supply both, their sizes must agree.
For two classes keep the scalar class-1 probability shown above.

```js
const { Generator } = require('@wlearn/gen')
async function main() {
  const g = await Generator.create('classification', {
    prevalence: [0.7, 0.2, 0.09, 0.01], strength: 2, correlation: 0.4, seed: 8
  })
  try {
    const { X, truth } = g.sample(500, { offset: 0, seed: 12 })
    console.log(truth.classBalance.intercept, g.probabilities(X).cols)
  } finally { g.dispose() }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

```python
import numpy as np
from wlearn_gen import Generator

with Generator("classification", prevalence=[0.7, 0.2, 0.09, 0.01],
               strength=2, correlation=0.4, seed=8) as g:
    d = g.sample(500, offset=0, seed=12)
    print(d["truth"]["class_balance"]["intercept"])
    np.testing.assert_allclose(g.probabilities(d["X"]).sum(axis=1), 1)
```

`strength` is the root mean square of the pairwise log-odds SDs. The default
is 1 and the range is [0, 16]. Zero gives constant probabilities. Gen rescales
the seeded softmax coefficients under the feature covariance and solves for
one intercept per class, with class zero as reference. Input draws stay paired
when only the target probabilities change.

`classBalance.intercept` and `classBalance.prevalence` are vectors. Gen
estimates the marginals and Bayes error by deterministic numerical integration
over Gaussian log-odds contrasts. Rare classes use additional tail sampling
with importance weights. Marginals on these integration points approximate
the population values. Accuracy varies with the dimension and separation.
For a specific X, `probabilities(X)` evaluates the calibrated softmax directly,
then applies any label transition. Use `originalProbabilities(X)` for the
distribution before corruption.

### Paired parameter sweeps

`sweep` accepts a generator, a path in its resolved recipe parameters, a list
of replacement values, and sample settings. Paths use portable camelCase
names in both languages, for example `residual.phi` or `volatility.0.sd`.
Set optional fields on the base generator before varying them. Use `sample`
for the usual row count, group sizes, pair count or series window object.
`seeds` defaults to `[0]`. Use distinct uint32 seeds for replicates.

The iterator yields one `{value, seed, data}` per value and seed in that
order. It reuses the same sample seeds for each setting. Validation is lazy.
The original process is unchanged. For multiple parameters, use `sweepGrid`
(Python `sweep_grid`) with an object mapping disjoint paths to nonempty
value lists. It yields `{values, seed, data}` lazily. The rightmost axis
varies fastest across settings and seeds repeat inside each setting.
Both sweep helpers accept an optional `offset`, including zero for dense
draws with stable row identities.

Paired randomness depends on what changes.
For instance changing R² preserves X and standardized response draws, while
changing dense width in whole-draw mode can change the entire feature stream.
Keep evaluation seeds separate from training and tuning. Pass only learner
inputs and the intended targets into a model. Recipes and seeds can recover
hidden answers.

## Query ground truth

| Method (JS / Python) | Supported processes | Result |
|---|---|---|
| `mean(X)` | Friedman, regression, Peak | Conditional response mean |
| `noiseScale(X)` / `noise_scale(X)` | Same | Conditional response SD |
| `quantiles(X, levels)` | Same | One column per supplied level |
| `probabilities(X)` | Softmax classification; IID blobs, Ringnorm, Twonorm, Threenorm | One column per class |

```python
from wlearn_gen import Generator

generator = Generator('regression', noise=0.5, noise_slope=1,
                      noise_distribution='exponential', interaction=2)
data = generator.sample(200, seed=1)
mean = generator.mean(data['X'])
intervals = generator.quantiles(data['X'], [0.05, 0.95])
print(mean.shape, intervals.shape)  # (200,) (200, 2)
```

```js
const { Generator } = require('@wlearn/gen')

async function main() {
  const generator = await Generator.create('blobs', {
    nFeatures: 2, separation: 0.5, clusterStd: 1,
    sampling: 'iid', classWeights: [7, 2, 1], noise: 0.2
  })
  const data = generator.sample(200, { seed: 1 })
  const probabilities = generator.probabilities(data.X)
  console.log(probabilities.rows, probabilities.cols) // 200 3
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

The blob example uses overlapping components. Default blobs can be almost
perfectly separable; reduce `separation` or increase `clusterStd` when testing calibration.

JS accepts numeric rows or a contiguous float32/float64 dense matrix. Python
accepts a numeric matrix. Mean/SD return vectors; probabilities/quantiles return
a JS dense matrix or a Python NumPy matrix. Quantile levels must lie strictly
between 0 and 1; their order and duplicates are preserved.

Mixture probabilities use the specified priors and include Gaussian feature
noise. Balanced mixtures and noisy geometric labels have no probability-query
contract. Unsupported queries fail explicitly, including a conditional mean
for the Swiss-roll latent coordinate. Inputs must be finite and calculations
must remain defined: for example Friedman 3 rejects a zero first coordinate.

## Catalog and matched experiments

`catalog()` in both languages returns a fresh dictionary of named examples.
Each entry lists the generator family, task, sampling unit, example parameters,
draw settings and selected truth fields. Names and keys in this dictionary use
the portable JavaScript spelling. `generators` still lists only the 17 names
accepted by the original `Generator`.

Use `fromCatalog(name, overrides)` or Python `from_catalog(name, **overrides)`
for a reusable process. For one draw, `sampleCatalog(name, { params, sample,
seed, offset })` or `sample_catalog(name, params=..., sample=..., seed=...,
offset=...)` constructs and disposes it. Omit settings to use the example.
`params` takes constructor options. `sample` takes a row or pair count, a list
of group or query sizes, or a series window such as `{ history: 48, horizon: 6 }`.
For `contaminate`, pass the original matrix as `sample`. It operates directly
on that matrix and has no process or offset.

`capabilities(g)` reports the supported truth methods in `queries` using
portable camelCase names, whether the process accepts `interventions`, and
what its offset counts in `offsetUnit` (Python `offset_unit`). Balanced mixtures
count rows. The catalog's `truth` lists selected answers returned
with each example draw. For example, a sparse draw includes scores but has
no arbitrary-input query method.

```js
const { fromCatalog, capabilities, sampleCatalog } = require('@wlearn/gen')
async function main() {
  const g = await fromCatalog('randomBoundary', { family: 'fourier', strength: 3 })
  try {
    const { X, truth } = g.sample(50, { seed: 7 })
    console.log(capabilities(g).queries, g.contributions(X).cols, truth.score[0])
  } finally { g.dispose() }
  const sparse = await sampleCatalog('sparseClassification', { sample: 100 })
  console.log(sparse.X.cols, sparse.X.indptr[100]) // 10000, 1000
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

`TableGenerator.preset('proxies')` includes two signal columns, an exact copy,
a noisy proxy and an irrelevant column in mixed order. Use `multioutput` or
`multilabel` for two related responses. The `table` preset gives one numeric
response. JS construction is asynchronous. Python construction is synchronous.

For paired comparisons, set a distinct uint32 `stream` on **every** table column.
Inserting an independent column then preserves the original innovations and
masks. Correlated columns still depend on the ordering of their Cholesky factor.
Omitting all stream IDs keeps the original positional draws.

```python
from wlearn_gen import TableGenerator

x = {"name": "x", "stream": 7}
a = TableGenerator([x]).sample(100, seed=3)
b = TableGenerator([{"name": "other", "stream": 8}, x]).sample(100, seed=3)
assert (a["truth"]["values"][:, 0] == b["truth"]["values"][:, 1]).all()
```

## Random functions and decision boundaries

`FunctionGenerator` draws independent uniform inputs on [-1, 1]. Its process
seed fixes a sum of centered, orthogonal terms with population variance one.
The first `nInformative` columns carry the signal. Increasing `nFeatures` adds
independent distractors and preserves the earlier columns and responses.

```python
import numpy as np
from wlearn_gen import FunctionGenerator

with FunctionGenerator(n_features=20, n_informative=6, n_terms=18,
                       max_interaction=3, nonlinearity=0.8,
                       target_r2=0.6, seed=7) as g:
    d = g.sample(300, seed=4)
    score = g.mean(d["X"])
    np.testing.assert_allclose(g.contributions(d["X"]).sum(axis=1), score, atol=1e-12)
```

- `family` can be `fourier` (cosines), `polynomial` (even Legendre
  polynomials), `piecewise` (Walsh functions of absolute input), `mixed`
  (default, seeded choice per column) or `additive` (mixed, no interactions).
- Defaults are 10 columns, 4 informative, 12 terms and maximum interaction
  order 3, capped by the informative count. The limits are 4096 columns,
  128 informative columns, 1 to 16 terms per informative column on average
  with at most 256 total, and order 1 to 6. The first term per informative
  column is univariate. Additional terms can multiply features together.
- `nonlinearity` in [0, 1] specifies the fraction of signal variance in the
  nonlinear terms, default 0.75. Zero yields a linear score.
- For `task: 'regression'` (default), `mean(X)` returns the score. Independent
  Gaussian noise sets population `targetR2` (Python `target_r2`) in [1e-12, 1],
  default 0.8. For `task: 'classification'`, `probabilities(X)` returns two
  columns with class-1 probability `sigmoid(strength * score)`. Strength
  ranges from 0 to 100 and defaults to 2.
- `truth.terms` contains one column per term. Each row of `truth.termFeatures`
  lists its feature indices padded with -1. Under independent inputs each
  centered product contributes only when all its features are present.
  `contributions(X)` divides it equally among them, giving Shapley values
  for the raw score with a zero baseline. They sum to `truth.score`, including
  on classification draws. Probability explanations would use a different scale.

## Sparse linear and logistic data

`SparseGenerator` writes compressed sparse rows (CSR) directly. Each row has
`round(nFeatures * density)` distinct sorted columns, with halves rounded
up, and independent standard normal values. Defaults are 10,000 columns and
density 0.001. Choose 2 to 16,777,216 columns, density in (0, 0.5] and 1 to
4096 stored values per row. `distribution: 'powerLaw'` (default) proposes
column j with mass proportional to `log((j+2)/(j+1))`. The `uniform` option
gives every column the same chance. Repeated proposals are discarded.

The first `nInformative` columns (default 50, maximum 65,536) have seeded
Gaussian coefficients with SD `1 / sqrt(nInformative)`. Other coefficients
are zero. `truth.coefficients` stores the active prefix. `truth.score` is
the dot product. With uniform sampling, small densities and few active
columns, many rows can have zero signal. Regression adds Gaussian noise
with SD `noise` (default 0.1). Classification uses the same logistic link
as above with `strength` default 2. Both sparse controls accept [0, 1e6].

JS returns `X` with `rows`, `cols`, `dtype`, float64 `data` and int32
`indices` and `indptr`. Python provides the same three arrays and a `shape`
tuple. They can be used with SciPy's `csr_matrix((data, indices, indptr),
shape=shape)`. SciPy is optional.

```python
from wlearn_gen import sample_catalog

d = sample_catalog("sparseRegression", sample=200,
                   params={"n_features": 1000000, "density": 1e-5})
x = d["X"]
assert x["shape"] == (200, 1000000) and x["indptr"][-1] == 2000
```

## Source and target shifts

`ShiftGenerator` produces two input columns and a binary target. The `kind`
sets what changes. Select `domain` as `source` (default) or `target`. The
parameters `source` and `target` specify the value v in each domain.
The baseline uses independent standard normal inputs a and b with class-1
probability `sigmoid(2*a)`.

| Kind | Source | Target | Change |
| --- | ---: | ---: | --- |
| `covariate` | 0 | 2 | Shift the mean of a by v and keep the label law |
| `concept` | 2 | -2 | Use log odds `v*a` |
| `label` | 0.5 | 0.05 | Draw class 1 with probability v, then a with mean +1 or -1 according to class and SD 1 |
| `shortcut` | 2 | -2 | Shift b by +v for class 1 and -v for class 0 |
| `extrapolation` | 0 | 2 | Draw a uniformly from [v-1, v+1] |
| `missingness` | 0.05 | 0.75 | Use shortcut gain 1 and hide b independently with probability v |
| `corruption` | 0 | 0.35 | Flip the label with probability v only where a is positive |

Values have magnitude at most 100. Probabilities are in [0, 1], with both
endpoints excluded for `label`. Each kind also has a catalog name such as
`shortcutShift`. `truth.probabilities` conditions on the visible inputs and
includes any corruption. Missing b is NaN, marked by `truth.missing` and
integrated out of the posterior. `originalLabels`, `originalProbability`
(class 1) and `flipProbability` describe the corruption process.

```python
from wlearn_gen import from_catalog, sweep_grid

with from_catalog("shortcutShift") as g:
    for run in sweep_grid(g, {"domain": ["source", "target"], "target": [-2, 0]},
                          sample=200, seeds=[3, 4]):
        print(run["values"], run["seed"], run["data"]["X"].shape)
```

The example pairs draws for controlled comparisons. Changing `target` leaves
source rows identical for each seed. Use different sample seeds for independent
training and test sets. All three classes accept absolute row offsets and
limit native draws to 256 MiB. Python uses snake_case for arguments and
returned fields, including `term_features` and `original_probability`.

## Time series and panels

Use `SeriesGenerator.preset` for a named example, or `SeriesGenerator.create`
in JS and `SeriesGenerator(...)` in Python to specify the process directly.

```js
const { SeriesGenerator } = require('@wlearn/gen')

async function main() {
  const g = await SeriesGenerator.preset('panel', { residual: { common: 0.3 } })
  const { inputs, truth } = g.sample({ history: 140, horizon: 14, seed: 7 })
  console.log(inputs.history.series.length, truth.mean.length) // 5 70
  console.log(truth.aggregate.quantiles.rows) // 14
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

```python
from wlearn_gen import SeriesGenerator

g = SeriesGenerator(
    series=["north", "south"],
    trend={"level": 50, "slope": 0.02},
    cycles=[{"period": 24, "amplitude": 5}, {"period": 168, "amplitude": 2}],
    residual={"phi": 0.7, "sd": 1, "common": 0.3},
    events=[{"kind": "pulse", "at": 3, "duration": 3, "every": 23,
             "effect": 6, "knownFuture": True}],
)
result = g.sample(history=336, horizon=48, seed=7, levels=[0.1, 0.5, 0.9])
print(result["inputs"]["Xfuture"].shape)  # (96, 1)
print(result["truth"]["quantiles"].shape)  # (96, 3)
```

| Preset | Process |
|---|---|
| `electricity` | Hourly cycles of 24 and 168 steps |
| `panel` | Five related series with a weekly cycle and shared noise |
| `promotions` | Repeating three-step pulse with a known schedule |
| `intermittent` | 25% chance of an order, mean positive size 2 |
| `levelShift` | Announced step at time 146 |
| `randomWalk` | Accumulating shocks and linear drift |
| `localTrend` | Independent level and slope shocks with AR(1) residuals |
| `sensor` | Daily cycle with a measurement spike and outage |
| `arma` | ARMA(1,1) with partially cancelling AR and MA effects |
| `volatility` | Innovation SD changes at ticks 80 and 148 |
| `growth` | Multiplicative trend, weekly seasonality and lognormal noise |
| `coupled` | Two series with feedback through lagged residuals |
| `renewal` | Orders with a mandatory waiting period and increasing hazards |

Preset overrides update individual fields of nested objects and replace lists.
Both languages use the same keys inside component dictionaries.

- `series` contains 1–256 distinct nonempty string IDs of at most 256 UTF-8 bytes.
  The default is `['y']`. An ID selects its own random stream. Reordering the
  panel preserves individual innovation streams. Reorder both axes of a VAR lag matrix with the panel. Colliding 32-bit ID hashes are rejected.
- `trend` defaults to zero `level` and `slope`. Up to 16 `cycles` add
  `amplitude * sin(2*pi*t/period + phase)`. Periods are at least 2 and phases
  default to zero radians. Time starts at zero. Optional `levelSd` and
  `slopeSd` in `trend` control [local trends](#local-linear-trends).
- `residual` defaults to Gaussian AR(1) noise. `phi` in (−1, 1] defaults to 0.
  Innovation `sd` defaults to 1. `common` in [0, 1] is the pairwise innovation
  correlation, default 0. The stationary process starts at equilibrium.
  A walk (`phi=1`) starts with one innovation.
- `residual.kind='arma'` uses `r[t] = phi*r[t-1] + e[t] + theta*e[t-1]`.
  Both coefficients lie in (−1, 1) and default to zero. The initial residual
  and innovation before tick 0 are zero.
- `residual.kind='var'` takes a square `lag` matrix for 2–16 series. Entry
  `[i][j]` multiplies series j's previous residual when generating series i.
  Each row's absolute values must sum to less than one, a sufficient stability
  condition. Initial residuals are zero. `truth.residualCovariance`
  (`residual_covariance`) contains the forecast error covariance on the
  residual scale at each lead, flat in JS and [lead, series, series] in Python.
- `volatility` sets up to 32 changes in innovation SD, each with a strictly
  increasing nonnegative integer `at` and nonnegative `sd`. The new SD
  applies from that tick onward. The forecast assumes the schedule is known.
- `link='log'` exponentiates signal plus residual before measurement faults.
  `truth.signal` remains on the log scale. Forecasts use lognormal means,
  variances and quantiles on the original scale. No sum forecast is returned
  for this link. Unrepresentable values cause a sampling error.
- Up to 32 `events` add an `effect` times a regressor starting at `at`.
  A `step` turns on immediately. A `hinge` uses the elapsed ticks since the
  break. A `pulse` lasts `duration` ticks (default 1) and repeats every `every`
  ticks (default 0, once). Only `knownFuture: true` exposes the regressor to
  the learner. All series share the schedule.
- `demand` selects a separate integer process. `probability` sets the stationary
  order probability, `meanSize` sets the mean of the geometric distribution
  for positive sizes (support 1, 2, …), and
  `persistence` in [0, 1] sets how strongly occurrence follows the previous
  order indicator. Defaults are 0.25, 2 and 0. Arrival probability after h
  steps is `p + persistence^h * (last_indicator - p)`. This model accepts
  `series` and `faults` only. It has no aggregate query.
- Use `demand.hazards` in place of `probability` and `persistence` for renewal
  arrivals. Each of 1–64 entries is an order probability in [0, 1]. Start at
  the first entry, reset after each order and advance on each empty tick,
  repeating the positive final entry indefinitely. For example, `[0, 0, 1]`
  gives one order every third tick. Both demand models return conditional
  `truth.arrivalProbability` (`arrival_probability`) for each lead. The
  timeline `signal` gives the unconditional expected demand.
- Up to 32 `faults` change the measurements while preserving the clean process.
  Set `seriesId` to an exact name in `series` to target that channel. Omit
  it to affect the entire panel. All times are absolute zero-based ticks.
  - A `spike` adds `effect` at `at` for one tick.
  - A `bias` adds `effect` for `duration` ticks starting at `at`.
  - A `gap` sets observations to NaN for `duration` ticks starting at `at`.
  - Additive effects sum. A gap takes precedence over that sum. Each mask
    records its injections even if another fault hides or cancels them.

### Local linear trends

Use `trend.levelSd` for lasting jumps in level and `trend.slopeSd` for
changes in the rate of growth. Both default to zero. A level shock and
short-lived residual noise can coexist. For example, a store's demand
can move to a new level while daily fluctuations still decay.

```js
const { SeriesGenerator, sweep } = require('@wlearn/gen')

async function main() {
  const g = await SeriesGenerator.preset('localTrend', {
    trend: { levelSd: 0.3 }, residual: { sd: 0.5 }
  })
  for await (const { value, data } of sweep(g, 'trend.slopeSd', [0, 0.02], {
    sample: { history: 60, horizon: 12 }, seeds: [7]
  })) {
    console.log(value, data.truth.variance[11])
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

```python
import numpy as np
from wlearn_gen import SeriesGenerator

g = SeriesGenerator(trend={"level": 50, "levelSd": 0.3, "slopeSd": 0.02},
                    residual={"sd": 0.5})
t = g.sample(history=60, horizon=12, seed=7)["truth"]
h = np.arange(1, 13)
np.testing.assert_allclose(t["mean"], t["trend_level"][0, 59] + h*t["trend_slope"][0, 59])
np.testing.assert_allclose(t["variance"], 0.5**2 + h*0.3**2 + np.cumsum((h-1)**2)*0.02**2)
```

At tick zero the level is `level` plus a Gaussian shock and the slope is
`slope` plus a separate Gaussian shock. Each later level adds the previous
slope and a new level shock. Each later slope adds a new slope shock.
The shocks are independent across ticks and series, and independent of
the residuals. Changing either SD preserves the other innovation stream.

Specifying either SD adds `truth.trendLevel` and `truth.trendSlope`
(Python `trend_level` and `trend_slope`) for every tick. The level plus
cycles and events gives `truth.signal` before residual noise and the link.
With either SD positive, `conditioning` is `latent`. The forecast uses the
true level and slope at the end of the history. At lead `h`, the trend
contributes `level_at_origin + h*slope_at_origin` to the mean and
`h*levelSd² + (h-1)*h*(2*h-1)*slopeSd²/6` to the variance before the link.
A new slope shock first affects the next tick, so it adds no uncertainty
at lead one. For VAR panels, `residualCovariance` covers the residuals alone.

### Measuring a fault on one channel

```js
const { SeriesGenerator } = require('@wlearn/gen')

async function main() {
  const panel = await SeriesGenerator.create({
    series: ['north', 'south'],
    faults: [{ kind: 'bias', seriesId: 'south', at: 20, duration: 6, effect: 3 }]
  })
  const { truth } = panel.sample({ history: 16, horizon: 8, offset: 8, seed: 1 })
  console.log(truth.faultIntervals[0].start, truth.faultIntervals[0].end) // 20 26
  console.log(truth.bias[12], truth.bias[24 + 12]) // 0 1
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

```python
from wlearn_gen import SeriesGenerator

panel = SeriesGenerator(
    series=["north", "south"],
    faults=[{"kind": "bias", "seriesId": "south", "at": 20, "duration": 6, "effect": 3}],
)
truth = panel.sample(history=16, horizon=8, offset=8, seed=1)["truth"]
assert truth["bias"].sum(axis=1).tolist() == [0, 6]
assert truth["fault_intervals"][0]["series_id"] == "south"
```

Using a bias or a named fault adds a `bias` mask and `faultIntervals`
(Python `fault_intervals`) to truth. Each interval identifies the zero-based
`index` into the recipe's faults, `kind`, optional `seriesId` (Python output
`series_id`) and absolute ticks `[start, end)` clipped to the sampled history
and horizon. Empty intersections are omitted. Use `seriesId` in the input
dictionary in both languages. A process `step` changes the clean signal.
A measurement bias leaves forecast targets and the clean signal unchanged.

**Give the learner only `inputs`.** The history collection contains one record
per series with `seriesId`, numeric `time`, `y` and, for known events, `X` and
`knownFuture`. Python uses `series_id` and `known_future`. If present, `Xfuture`
contains the same event columns for the forecast horizon. Keep missing histories
for mask-aware consumers. Classical estimators may require complete histories or
nonconstant, full-rank training covariates.

`truth.clean`, `observed`, `signal`, `missing` and `spike` cover history and
future. These arrays are flat in JS and shaped [series, time] in Python.
`outcomes`, `mean` and `variance` cover the clean future in series-major order,
then ascending time. `quantiles` has one column per requested level in (0,1).
Defaults are 0.05, 0.5 and 0.95. Discrete intervals can exceed nominal coverage.
`aggregate` gives the corresponding Gaussian forecast for the sum, accounting
for shared shocks.

All forecast answers assume known parameters and the clean origin state.
`conditioning` is `latent` when any schedule is hidden or the origin is
corrupted on any channel. ARMA and renewal processes also mark a skipped prefix or
any corrupted history as latent, even if some states can be reconstructed.
A stochastic local trend also sets `conditioning` to `latent`. Otherwise
`conditioning` is `history`. Intervals are pointwise.

Provide positive `history` and `horizon` and optionally `seed`, `offset` and
up to 128 `levels`. Offset replays earlier shocks from time zero and discards
the prefix. It costs linear time in the skipped ticks. At most 1,048,576
ticks including the prefix and 33,554,432 series-ticks can be simulated per
call, subject to the 256 MiB native allocation cap.

## Drift, sequences and repeated observations

```js
const { DriftGenerator, SequenceGenerator, GroupedGenerator } = require('@wlearn/gen')

async function main() {
  const drift = await DriftGenerator.create({ position: 500, width: 100 })
  const pairs = await SequenceGenerator.create({ channels: 2, channel: 1 })
  const subjects = await GroupedGenerator.create({ slopeSd: 0.3 })
  console.log(drift.sample(1000).truth.mix[500]) // 0.5
  console.log(pairs.sample(40).X.shape) // [80, 64, 2]
  console.log(Array.from(subjects.sample([2, 1, 3]).groups)) // [0, 0, 1, 2, 2, 2]
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

```python
from wlearn_gen import DriftGenerator, SequenceGenerator, GroupedGenerator

d = DriftGenerator(position=100, width=0, period=200).sample(500)
s = SequenceGenerator(length=48, width=9).sample(20, seed=7)
r = GroupedGenerator(intercept_sd=2, slope_sd=0.3).sample([2, 1, 3])
print(d["y"].shape, s["X"].shape, r["groups"].tolist())
```

- **Default drift.** A standard normal feature stays fixed in distribution while the
  binary label probability changes from `sigmoid(slope*x)` to its complement.
  The mixing weight is `sigmoid(4*(t-position)/width)`, or a step for zero
  width. Defaults are position 500, width 100 and slope 3. Positive `period`
  alternates the direction at successive changes, with the transition mirrored
  midway between changes. Zero disables recurrence. `flip` independently reverses
  labels with the supplied probability (default 0). Truth includes `mix`,
  pre-flip `cleanTarget` (`clean_target`) and post-flip class-1 `probability`.
  Offset counts rows.
- **Sequences.** Each pair shares a background and a linear ramp. Class 1 is
  the time reversal of class 0, with randomized pair order. Defaults are
  `length=64`, `channels=1`, zero-based `channel=0`, `width=11`, `amplitude=3`
  and Gaussian `noise=1`. Features use [case, time, channel] order.
  `truth.start` gives the motif start per case. Offset counts complete pairs.
  A positive `delay` switches to a two-channel task. A random signed ramp
  reappears after `delay` ticks on the next channel (wrapping at the end).
  Class 0 preserves polarity and class 1 reverses it. Both cases share the
  background. Use at least two channels and `width + delay <= length`.
  Truth includes `responseStart` and `responseChannel` (Python
  `response_start` and `response_channel`). For either task, add 0–32
  `distractors` with random signs, locations and channels. Their
  `distractorAmplitude` (`distractor_amplitude`) defaults to 3. They can
  overlap the signal. Set `amplitude=0` for a no-signal control.
- **Groups.** Pass a list of positive group sizes. Each group has a normal
  random intercept and slope. Default population `slope` is 1, `interceptSd`
  is 2, `slopeSd` is 0 and `noise` is 1. Python uses `intercept_sd` and
  `slope_sd`. Compare `groupMean` with `populationMean` (`group_mean` and
  `population_mean`) to distinguish group-specific and unseen-group answers.
  Offset counts complete groups.

Use `groups` to keep pairs or subjects together during validation. Never use
their IDs as ordinary features unless testing an explicit memorization scenario.

### Concept drift and covariate shift

`DriftGenerator` uses zero-based absolute row time. Keep `position`, `width`
and `period` fixed to compare mechanisms on the same schedule. With a fixed
sample seed, changing the schedule preserves the input draws for threshold
classification and regression. Covariate shift deliberately changes the input.

| `kind` | Inputs and target law | Controls and defaults |
|---|---|---|
| Omitted | Standard normal input. Binary probability moves from `sigmoid(slope*x)` to its complement. | `slope=3`, `flip=0` |
| `threshold` | Three independent uniforms on (0,10). The first two inputs determine the label. The third is irrelevant. | `threshold=8`, `nextThreshold=9` in [0,20], `flip=0` |
| `regression` | Standard normal input. The coefficient moves from `slope` to `nextSlope`. Responses add independent normal noise. | `slope=1`, `nextSlope=-1`, `noise=1` (SD) |
| `covariate` | A normal input with mean `mix * shift` and unit variance. The conditional probability stays `sigmoid(slope*x)` before flips. | `shift=2`, `slope=3`, `flip=0` |

For threshold classification, let `s` be the sum of the first two inputs
and `w = truth.mix[t]` for the local row. Before flips the class-1 probability
is `(1-w)*(s > threshold) + w*(s > nextThreshold)`. A change in the weight
affects only the region where the two rules disagree. No latent regime is
drawn. For all binary tasks `truth.cleanTarget` records the sampled label
before flips and `truth.probability` gives the probability after flips.
Regression returns floating-point `y`, `truth.slope`, `truth.mean` and
`truth.mix`. Its conditional variance is `noise * noise`. Offsets count rows.

```js
const { DriftGenerator } = require('@wlearn/gen')

async function main() {
  const g = await DriftGenerator.create({
    kind: 'threshold', threshold: 6, nextThreshold: 14, position: 100, width: 20
  })
  const { X, truth } = g.sample(50, { seed: 7, offset: 75 })
  console.log(X.cols, truth.mix[25]) // 3 0.5
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

```python
from wlearn_gen import DriftGenerator

g = DriftGenerator(kind="regression", slope=2, next_slope=-2, position=50, width=8)
d = g.sample(100, seed=7)
assert d["truth"]["slope"][50] == 0
assert d["truth"]["mean"][50] == 0
```

Python uses `next_threshold`, `next_slope` and `clean_target`. Set both
thresholds or both slopes equal for a stationary control. For covariate
shift, set `shift=0`. Keep label delivery delays in the consuming application.

### Longitudinal and hierarchical data

`LongitudinalGenerator` simulates repeated visits for subjects nested in
groups. The size list counts **subjects per group**. Records are ordered
by group, subject and then visit. A school with four students and three
visits contributes twelve rows. Visit zero is the first measurement.

```js
const { LongitudinalGenerator } = require('@wlearn/gen')

async function main() {
  const g = await LongitudinalGenerator.create({
    visits: 3, assignment: 'group', effect: 2, missing: 0.05, dropout: 0.1
  })
  const d = g.sample(Array(12).fill(4), { seed: 73 })
  console.log(d.X.rows, new Set(d.subjects).size) // 144 48
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

```python
import numpy as np
from wlearn_gen import LongitudinalGenerator

g = LongitudinalGenerator(visits=3, assignment="group", effect=2, heterogeneity=0.5,
                          subject_sd=1, time_slope=1, missing=0.05, dropout=0.1)
d = g.sample([4] * 12, seed=73)
assert d["treatment"][::12].sum() == 6
assert np.array_equal(np.isnan(d["y"]), d["truth"]["missing"])
np.testing.assert_allclose(d["truth"]["y1"] - d["truth"]["y0"], 2 + 0.5*d["X"][:, 0])
```

- `X` contains a standard normal baseline `x` fixed per subject and the visit
  index `t`. Group IDs, subject IDs and assignment are separate vectors
  `groups`, `subjects` and `treatment`. Treat IDs as opaque. Subject IDs
  may exceed int32. JS uses exact integers in a Float64Array and Python
  uses int64. Include treatment explicitly if your task requires it.
- `assignment='group'` randomizes each pair of consecutive absolute group
  IDs starting with (0,1). One group in each pair receives treatment.
  `assignment='subject'` pairs consecutive subjects within each group
  instead. An unmatched member still has a random assignment. Every visit
  of the same subject keeps its assignment. Counts of treated rows can be
  unequal for groups of different sizes.
- `visits=3` by default. The untreated response is
  `groupIntercept + (slope + groupSlopeChange)*x + timeSlope*t + subjectIntercept + error`.
  The two group effects, subject intercept and per-visit error are independent
  centered normals with SDs `interceptSd=2`, `slopeSd=0`, `subjectSd=1`
  and `noise=1`. Both `slope` and `timeSlope` default to 1.
- The treated response adds `effect + heterogeneity*x` (defaults 2 and 0)
  to the same untreated draw. Truth contains both complete potential outcomes
  `y0`, `y1`, the individual `effect` and the factual response means
  `populationMean`, `groupMean` and `subjectMean`. The latter two include the
  group effects, then also the subject intercept. These means assume the
  corresponding effects are known. They do not condition on past responses.
- `missing` is the independent per-visit absence probability. `dropout` is
  the probability of permanent loss before each visit after visit zero.
  Both default to zero. Missing outcomes are NaN in `y`. `truth.missing`
  marks either cause and `truth.dropped` marks permanent loss.
  `truth.observationProbability` is `(1-missing)*(1-dropout)^t`.
  All scheduled rows remain in the output.
- Python spells multiword constructor and output fields in snake_case.
  `offset` counts whole groups. Appending visits preserves earlier
  observations and masks when matched by group, subject and visit.
  Changing missingness preserves the potential outcomes. Each call accepts
  up to 2,097,152 scheduled rows. Use a smaller draw if host memory is limited.

For unseen schools, hold out whole groups. To assess future visits for
known subjects, hold out later visits and keep their outcomes hidden.
For unseen subjects within existing schools, split by subject. Keep truth
and the recipe away from the learner.

## Mixed tables and missingness

`TableGenerator` produces typed columns. To pass them directly to Wlearn
preprocessing, use `@wlearn/preprocess` 0.1.2 with `@wlearn/core` 0.3.3 in
JavaScript or `wlearn[preprocess]` 0.4.0 in Python. Earlier versions accept
dense numeric matrices. Encode string columns before fitting numeric estimators.

```python
from wlearn_gen import TableGenerator

columns = [
    {'name': 'income', 'distribution': 'lognormal', 'scale': 0.5},
    {'name': 'city', 'distribution': 'categorical',
     'categories': ['Paris', '東京', ''], 'weights': [3, 2, 1],
     'missing': {'mechanism': 'mar', 'driver': 'income', 'rate': 0.1}},
    {'name': 'target', 'parents': {'income': 2}, 'scale': 0.2},
]
generator = TableGenerator(columns, targets=['target'])
data = generator.sample(200, seed=1)
print(data['X']['rows'], data['y'].shape)  # 200 (200,)
```

```js
const { TableGenerator } = require('@wlearn/gen')

async function main() {
  const generator = await TableGenerator.create([
    { name: 'x' },
    { name: 'copy', parents: { x: 2 }, scale: 0 },
    { name: 'y', parents: { x: 3 }, scale: 0.5 }
  ], { targets: ['y'] })
  const first = generator.sample(100, { seed: 7 })
  const next = generator.sample(100, { seed: 7, offset: 100 })
  console.log(first.X.rows + next.X.rows) // 200
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

The two chunks equal one 200-row draw. A row is identified by `(seed, offset + row)`;
that index must fit uint32. Row offsets work for `TableGenerator`,
`ClusterGenerator` and `SurvivalGenerator`.

<details>
<summary>Column parameters and correlation</summary>

| Column option | Meaning |
|---|---|
| `name` | Unique nonempty field name |
| `distribution` | `normal` (default), `uniform`, `lognormal`, `exponential`, `poisson`, `binary`, `ordinal`, `categorical` |
| `location`, `scale` | Normal mean/SD; uniform lower bound/width; lognormal log-mean/log-SD; exponential offset/mean. Defaults 0 and 1; scale 0 allows exact copies |
| `rate` | Poisson mean, strictly positive and at most 100 |
| `categories`, `weights` | Unique UTF-8 strings and relative probabilities for categorical columns; ordinal columns use weights and zero-based numeric codes |
| `parents` | Coefficients keyed by earlier column names; forward references/cycles fail |
| `function` | `linear`, `quadratic`, `sine`, `step` or `product`; applied to the weighted parent sum, or product of weighted parent values |
| `missing` | Mechanism, rate, optional strength and driver |

Parent contributions add to `location`. For binary columns, the sigmoid of that
sum is the success probability; `scale` must be 1. Poisson/ordinal/categorical
columns have no parents and require location 0, scale 1. A step returns 1 for a
positive sum and 0 otherwise. No parents means zero contribution for every function.

`correlation` is a positive-semidefinite matrix for **Gaussian innovations**.
It supports negative correlations and singular matrices. After marginal transforms
or dependencies, it is generally not the observed Pearson correlation. Targets are
fully observed numeric columns removed from `X`; one returns a vector, several a
matrix, none returns null/None. Limits: 128 columns, 65,536 total category weights.

</details>

Missingness is applied after generating the complete table:

- **MCAR:** each value is missing with the specified probability `rate`.
- **MAR:** probability is `sigmoid(logit(rate) + strength * driver)`.
  The named driver must be guaranteed observed.
- **MNAR:** the same formula uses that column's complete value.

`strength` defaults to 1. Rates 0/1 are exact. For MAR/MNAR, rate is the probability
at driver value zero, not a requested exact fraction. Separate mask randomness
means changing missingness does not change complete values.

The `truth` fields let you inspect what was generated:

| Field (JS / Python) | Meaning |
|---|---|
| `values`, `names` | Complete numeric values; categorical columns use codes |
| `missing` | Which cells were hidden |
| `missingProbability` / `missing_probability` | Each cell's missingness probability |
| `structuralMean` / `structural_mean` | Each equation's mean under its marginal noise law; **NaN for nominal categories** |

**A structural mean is not an optimal prediction from all of `X`.** Correlated
innovations can reveal additional information. So can a feature derived from the
target: `y ~ N(0,1)` followed by `x = y + small_noise` is allowed for leakage
experiments. Here y's structural mean is zero, but x predicts it much better.
Exclude target descendants from ordinary predictive benchmarks. Ordinal means
remain numeric expectations of their declared codes.

`X` has `rows`, `schema` and `columns`. Each column carries host-owned data and a
packed validity bitmap (one means valid, least-significant bit first). Missing
numeric values are NaN; missing strings are null/None. Complete truth never leaks
into `X`. `sample(..., interventions={...})` replaces named values before evaluating
descendants, retaining the other innovation draws. This is a structural simulation,
not a claim that causal effects are identifiable from observations.

## Uplift and feature selection

Use `features` to choose exactly which columns enter `X`, in the supplied order.
By default every non-target column enters `X`. An explicit list must be nonempty,
unique and disjoint from `targets`. Hidden variables still drive later columns
and appear in `truth`.

Set `treatment` to the name of a fully observed binary column to return an
additional int32 vector alongside `X` and `y`. Supply explicit features and one
later numeric target. Features and their MAR drivers must precede treatment.
The generator preserves the full table in `truth` for checking effects.

```python
import numpy as np
from wlearn_gen import TableGenerator

g = TableGenerator.uplift(selection=1.2, effect=1, heterogeneity=0.75, noise=1)
d = g.sample(500, seed=7)
treated = g.sample(500, seed=7, interventions={"treatment": 1})
control = g.sample(500, seed=7, interventions={"treatment": 0})
x = d["X"]["columns"][0]["data"]
np.testing.assert_allclose(treated["y"] - control["y"], 1 + 0.75*x, atol=1e-12)
assert np.array_equal(d["y"], np.where(d["treatment"], treated["y"], control["y"]))
```

JS uses `await TableGenerator.uplift(options)` with the same option names.
The example shows the defaults. The five columns are `x` (standard normal),
`treatment`, `tau`, `gain` and `y`. Only `x` is exposed in `X`.
The probability of treatment is `sigmoid(selection * x)`. Zero selection
assigns treatment with probability 0.5. The conditional mean effect is
`tau = effect + heterogeneity * x`. The response adds `gain = treatment * tau`
and independent normal noise of the given SD to `0.5 * x`. Matching seed and
offset holds the noise fixed across interventions. In custom tables a paired
outcome difference need not equal a conditional mean effect.

## Survival and censoring

```js
const { SurvivalGenerator } = require('@wlearn/gen')

async function main() {
  const g = await SurvivalGenerator.create([0.6, -0.4], {
    shape: 1.4, scale: 4, censoring: [2, 8], endTime: 6
  })
  const { X, y, truth } = g.sample(500, { seed: 7 })
  const curves = g.survival(X, [1, 2, 4])
  console.log(y.time.length, y.event.length, truth.eventTime.length, curves.cols) // 500 500 500 3
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

Each of the 1–128 coefficients corresponds to an independent standard normal
feature. Write `eta = X @ coefficients`. Positive `shape` and `scale` default
to 1. The Weibull cumulative hazard is `H(t) = exp(eta) * (t/scale)^shape`.
Shape 1 gives an exponential lifetime.

Optional `censoring: [low, high]` draws an independent uniform censoring time C
with `0 <= low < high`. Optional positive `endTime` (`end_time`) ends follow-up.
The target contains `time = min(T, C, endTime)` and `event = 1` when the latent
event time T is observed, including ties. Both limits default to infinity.
Changing either leaves the features and latent event times unchanged.
`truth.eventTime`, `truth.censorTime` and `truth.logRisk` give T, C before the
administrative limit, and the initial eta. Python uses `event_time`,
`censor_time` and `log_risk`. The observed censoring fraction varies by draw.

For a change in risk, use shape 1 and supply `changeTime`, `afterScale` and
`afterCoefficients` together. The example reverses the covariate effect at
time 2. Cumulative hazard stays continuous and the new rate applies at the break.

```python
from wlearn_gen import SurvivalGenerator

g = SurvivalGenerator([0.7], scale=1/0.15, change_time=2,
                      after_scale=2, after_coefficients=[-0.7])
d = g.sample(100, seed=42)
print(g.hazard([[1]], [1, 2, 3]))
print(g.quantiles(d["X"], [0.1, 0.5, 0.9]).shape)  # (100, 3)
```

For arbitrary finite feature rows, `survival` returns `exp(-H)`,
`cumulativeHazard` (`cumulative_hazard`) returns H and `hazard` returns the
instantaneous rate. Supply 1–1024 nonnegative finite times in any order.
Hazard at zero is undefined for shape below 1 and raises an error.
`quantiles` uses event-time CDF levels strictly between 0 and 1.
Each result has one row per subject and one column per requested value.
Queries describe latent lifetimes before censoring. Out-of-range event
times and nonfinite results raise errors. Survival probabilities can round to zero.

## Grouped ranking

```js
const { RankingGenerator } = require('@wlearn/gen')

async function main() {
  const g = await RankingGenerator.create({ thresholds: [-0.7, 0, 0.7], noise: 0 })
  const { X, y, groups, truth } = g.sample([1, 8, 3], { seed: 7, offset: 10 })
  console.log(X.rows, y.length, groups[0], groups[11], truth.score.length) // 12 12 10 12 12
}
main().catch(error => { console.error(error); process.exitCode = 1 })
```

Python uses `RankingGenerator().sample([1, 8, 3], seed=7, offset=10)`.
Each positive size requests one complete query. **Offset counts queries**.
The int32 group IDs here are 10, 11 and 12. Split training and validation
by query. Pass `groups` separately to the ranker.

The two feature columns are a standard normal context shared within a query
and an independent standard normal document value. `truth.score` is the
document value for positive contexts and its negative otherwise. The integer
grade `y` counts thresholds strictly below the score plus independent normal
noise. Supply 1–31 increasing finite thresholds and a nonnegative noise SD.
The example shows the defaults. At zero noise sorting by score orders the
grades, including ties. With noise the realized order can differ.

## Controlled clusters and anomalies

`ClusterGenerator` accepts fixed centers, one covariance/scale matrix per component,
relative weights, and optional full support-line vectors. Each row samples an IID
component, a uniform position along its line, and Gaussian or Student-t noise.

```python
from wlearn_gen import ClusterGenerator, contaminate

generator = ClusterGenerator([[0, 0], [5, 3]], weights=[3, 1],
                             covariances=[[[1, 0.7], [0.7, 1]], [[0.2, 0], [0, 0.2]]],
                             lines=[[3, 0], [0, 0]], df=5)
data = generator.sample(500, seed=1)
corrupted = contaminate(data['X'], kind='dependency', rate=0.1, seed=2)
print(data['X'].shape, corrupted['truth']['affected'].shape)  # (500, 2) (500, 2)
```

JS uses `await ClusterGenerator.create(centers, options)` and
`await contaminate(X, options)`. Sampling remains synchronous. Defaults: equal weights,
identity covariance matrices, zero line lengths, `df=0` (Gaussian).
For Student-t, `2 < df <= 1e6`; the supplied matrices are **scale matrices**, so
noise covariance is `matrix * df / (df - 2)`. A support vector adds
`outer(line, line) / 12` to covariance. Zero matrices and zero-weight components
are allowed; at least one weight must be positive. Limit: 128 components/features.
`truth.locations` records sampled line positions before noise. Labels are mixture
memberships, not a guarantee of separated density clusters or specified overlap.

`contaminate` preserves the input and returns modified `X`, binary injection labels,
`truth.clean` and `truth.affected` (row-major bytes in JS, Boolean matrix in Python).
Selection is Bernoulli with `rate`; its realized count can vary.

| Kind | Injected change |
|---|---|
| `global` | Shift every feature by +/-magnitude times its input SD |
| `local` | Perturb one randomly selected feature by Gaussian noise with that SD multiplier |
| `dependency` | Replace one feature with its value from a different input row |
| `cluster` | Replace the row near a fixed center: input mean + magnitude * SD, with 0.1 * SD noise |

Default rate is 0.1, magnitude 5. Scale uses the complete input's population SD;
constant columns use scale 1. Dependency replacement ignores magnitude. At least
two finite rows are required. These are labelled stress mechanisms inspired by
anomaly benchmarks, not exact ADBench reproductions. An injected change can be
undetectable or leave a repeated value unchanged. This finite-data operation is
not chunk-invariant; fit any downstream preprocessing only on its training split.

### Target a classification error

```python
from wlearn_gen import ClusterGenerator

g = ClusterGenerator.from_bayes_error(0.1, n_features=4)
d = g.sample(10000, seed=7)
predicted = d["X"].sum(axis=1) > 0
print((predicted != d["y"]).mean())  # varies around 0.1
```

JS uses `await ClusterGenerator.fromBayesError(0.1, { nFeatures: 4 })`.
Choose 1–128 features (default 2) and population Bayes error in `(0, 0.5]`.
Two equally likely Gaussian classes have identity covariance and centres
with every coordinate equal to `±m`. For p features, the normalized feature
sum has SD 1 and means `±sqrt(p) * m`. Gen solves
`m = -Phi_inverse(error) / sqrt(p)` and stores the centres in a standard
cluster recipe. Error 0.5 gives identical classes. Finite samples fluctuate
and cannot reliably measure very small probabilities.

Ordinary table and cluster recipes use version 3. Explicit feature selection,
survival and ranking use version 4. Replay each with the corresponding class's
`fromRecipe`/`from_recipe` methods. Column dictionaries use the same keys in JS
and Python; Python uses snake_case only for method arguments and returned fields.

## Results and truth

For the original `Generator`, JS returns `X = {data: Float64Array, rows, cols, dtype: 'float64'}` and typed `y`.
Python returns a dictionary with a contiguous NumPy matrix and target vector.
Classification targets are int32, regression targets float64.

`truth.cleanTarget` (Python `clean_target`) is the noiseless regression response,
original geometric label, or maximum-probability class for softmax classification.
For Swiss roll it is the latent coordinate. A geometric label is not a conditional
probability after feature noise, and mixture membership need not equal density clusters.

`truth.probabilities` exists for softmax classification and the four supported
IID Gaussian mixtures above. `truth.parameters`
contains regression coefficients, class-major softmax coefficients, or class-major
blob centres (empty for fixed formulas). `truth.informativeFeatures` identifies
structurally active linear/softmax inputs, not every correlated predictive proxy.

All returned arrays own their data independently of the generator. Each C output
allocation is capped at 256 MiB; host copies need additional memory.

### Resource management

Normal examples do not require manual cleanup. Python releases native state when
the object is destroyed. JavaScript registers a garbage-collection finalizer when
`FinalizationRegistry` is available. JS finalization has no deadline and may never
run before process exit; it does not guarantee bounded WASM memory in tight loops.
Use `generator.dispose()` for prompt cleanup in repeated creation loops, or Python's
`with Generator(...) as generator:`. In older JS runtimes without finalizers,
explicit disposal is required to reclaim handles. Disposal is idempotent and
leaves returned arrays valid; further sampling from that generator fails.

### Recipes and parity

`recipe` returns its version, generator name and resolved parameters. JS can replay with
`Generator.fromRecipe(recipe)`; Python uses `Generator.from_recipe(recipe)`.
Recipes use canonical camelCase
keys. Python constructor arguments use the snake_case spellings above.
To replay a draw, retain its recipe, sample seed, row count or group sizes,
offset and any interventions. Native/WASM floating-point results are tested with
rtol=atol=1e-12 for original generators and tables, 1e-11 for heavy-tailed clusters; transcendental functions are not promised byte-identical across platforms.
Labels and integer random transitions have exact parity in the reference fixtures.
Version 1 fixtures are retained. Version 2 adds response and mixture controls.
Version 5 covers keyed tables, panels, drift, paired sequences and repeated
groups. Version 6 covers the new dense controls, extended series and
sequence options. Version 7 covers named faults and bias intervals.
Version 8 covers additional drift mechanisms and longitudinal studies.
Version 9 covers series with either trend SD specified.
Version 10 covers calibrated binary and multiclass classification, random functions, sparse
data and source/target shifts. Their cross-runtime fixtures use rtol 1e-10
and atol 1e-11 for floating-point arrays and exact integer comparisons.
Use the corresponding class for replay and retain the sample settings
in `metadata`, including the horizon and levels for a series draw.

## Wlearn and browser use

Dense datasets feed ordinary numeric wlearn estimators directly. Gen is not an estimator,
does not register model loaders and has no dependency on core or Polygrad.
In browsers, load `dist/gen.js` and use `gen.Generator`, or import from
`dist/gen.mjs`. Construction is async; sampling and disposal are synchronous.

## Build and test

C11 compiler, CMake, Node>=18, Emscripten and Python>=3.9 are development tools.
Python source installs need a C compiler; npm includes prebuilt single-file WASM.

```sh
npm install --prefix js
make test PYTHON=python3 JOBS=2
make test-browser
make test-sanitize
```

The sanitizer target uses Clang on Linux. Python tests require NumPy/pytest/SciPy (`pip install -e "./py[test]"`). Browser builds use esbuild; browser checks reuse
`WLEARN_PLAYWRIGHT` or the sibling wlearn Playwright installation and Chromium cache.
Tests cover exact row counts, seed0, independent formulas, probability sampling,
correlation, response-noise moments, native/WASM parity, ownership and allocation limits.

### Evaluation examples

From a source checkout after building JS, run `node bench/evaluation.js`.
This optional Node example uses Gen and built-ins. It prints JSON with
resolved recipes, sample seeds, individual scores and summaries. The
baselines are deterministic. Keep the answer key out of model inputs.

- **Forecasting** compares the last value and last season over one held-out
  season. Monthly series have 156 history ticks and 12 test ticks. Quarterly
  series have 76 and 4, with higher innovation variance from tick 44.
  Each panel crosses three amplitudes, four AR coefficients and four paired
  seeds. The oracle uses the conditional mean of these Gaussian processes.
- **Progressive classification** estimates a decision direction from past
  signed features. Prediction precedes the label update, even with zero
  delay. Compare stationary, abrupt and gradual changes at delays 0 and 64.
  `afterMidpoint` scores the first 128 predictions from the midpoint.
- **Sensor monitoring** fits a three-standard-deviation threshold per
  channel using clean draws with seed equal to test seed plus 1000. Each
  test history contains a spike or a 12-tick bias on one channel. Scores
  include event recall, mean first-alarm delay among detected events
  (null if none) and false alarms per 1,000 clean channel-ticks.

Optionally run `node bench/evaluation.js panels.json` with a JSON object
containing `monthly` or `quarterly` arrays of complete numeric series
of length 168 or 80 respectively. The report counts reference histories
that share a cell with a generated history on a fixed 8 × 8 grid of
lag-one and seasonal autocorrelation. Constant histories have their own
cell. Compare coverage alongside seasonal wins and within-panel errors.
Absolute errors depend on the units. These checks do not establish a model
ranking or measure transfer to real data.

## References and license

Apache-2.0; original C implementation. No GPL package code is included.

- Friedman, Multivariate Adaptive Regression Splines (1991); formula/domain reference:
  https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_friedman3.html
- Hastie et al. binary benchmark:
  https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_hastie_10_2.html
- Breiman et al., Classification and Regression Trees (1984), waveform;
  Breiman, Bias, Variance, and Arcing Classifiers (1996), normal-mixture benchmarks.
- CluGen support-line geometry: https://arxiv.org/abs/2301.10327
- ADBench anomaly taxonomy: https://arxiv.org/abs/2206.09426
- Marsaglia and Tsang, A Simple Method for Generating Gamma Variables (2000):
  https://doi.org/10.1145/358407.358414
- Incomplete beta continued fractions for Student-t quantiles: https://dlmf.nist.gov/8.17
- PCG-XSH-RR algorithm: O'Neill (2014), https://www.pcg-random.org/

Arbitrary mixture overlap and learned synthesis remain outside the current API.
