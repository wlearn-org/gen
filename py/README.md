# wlearn-gen

Reproducible synthetic datasets from one C11 implementation, available in browsers,
Node.js and Python. Every draw contains features, targets and generator-specific truth.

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

Choose a task: [regression truth](#query-ground-truth),
[mixed tables](#mixed-tables-and-missingness), or
[clusters and anomalies](#controlled-clusters-and-anomalies).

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

`generators` exports the supported names. Dimensions and names are validated in C.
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
Tiny draws may omit classes. These are finite draws, not IID-labelled mixture
streams or chunkable streams by default. Use `sampling: 'iid'` for independent
mixture labels. Requesting two chunks does not equal one large draw in either mode.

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
that index must fit uint32. This guarantee applies to `TableGenerator` and
`ClusterGenerator`, not the original `Generator` or `contaminate`.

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

Table and cluster recipes use version 3, replayed by their respective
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
keys; Python constructor arguments use the snake_case spellings above. Seed plus recipe
replays a draw within a runtime. Native/WASM floating-point results are tested with
rtol=atol=1e-12 for original generators and tables, 1e-11 for heavy-tailed clusters; transcendental functions are not promised byte-identical across platforms.
Labels and integer random transitions have exact parity in the reference fixtures.
Version 1 fixtures are retained; version 2 adds response/mixture controls; version 3 covers tables and clusters.

## Wlearn and browser use

Datasets feed ordinary numeric wlearn estimators directly. Gen is not an estimator,
does not register model loaders and has no dependency on core or Polygrad.
In browsers, load `dist/gen.js` and use `gen.Generator`, or import from
`dist/gen.mjs`. Construction is async; sampling and disposal are synchronous.

## Build and test

C11 compiler, CMake, Node>=18, Emscripten and Python>=3.9 are development tools.
Python source installs need a C compiler; npm includes prebuilt single-file WASM.

```sh
make test PYTHON=python3 JOBS=2
make test-browser
```

Python tests require NumPy/pytest/SciPy (`pip install -e "./py[test]"`). Browser builds use esbuild; browser checks reuse
`WLEARN_PLAYWRIGHT` or the sibling wlearn Playwright installation and Chromium cache.
Tests cover exact row counts, seed0, independent formulas, probability sampling,
correlation, response-noise moments, native/WASM parity, ownership and allocation limits.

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

Solved overlap targets, survival/censoring models, explicit drift and learned synthesis
remain future work. No privacy or general benchmark-superiority
claim is made.
