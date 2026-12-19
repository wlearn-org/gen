# Wlearn Gen for JavaScript

Generate datasets in Node.js, a browser or a Web Worker. The package includes
the C11 generator engine compiled to WebAssembly. Data stays in the calling
process. Each draw includes the answers you can use to evaluate a model.

[Project and mathematical reference](https://github.com/wlearn-org/gen#readme) · [Python guide](https://github.com/wlearn-org/gen/blob/main/py/README.md) · [JavaScript API](#api-reference)

## Install

```sh
npm install @wlearn/gen
```

Use Node.js 18+ or a browser with WebAssembly. The examples use ES modules.
Save a snippet as `example.mjs` and run `node example.mjs`.

## Generate a dataset

```js
import * as gen from '@wlearn/gen'

const d = await gen.sample('regression', 1000, { targetR2: 0.8, seed: 5 })
console.log(d.X.rows, d.X.cols, d.y.length) // 1000 10 1000
console.log(d.truth.calibration)
```

Each row has an observed response in `d.y` and a noiseless response in
`d.truth.cleanTarget`. The signal accounts for 80% of population response
variance. A model's measured R² depends on the observations and the fit.

## Reuse a generator

Draw training and test sets with the same class probabilities and feature
roles. Four of the twenty columns directly affect the label distribution.
Gen shuffles the columns and records their new positions.

```js
import * as gen from '@wlearn/gen'

const g = await gen.create('classification', {
  nFeatures: 20, nInformative: 4, prevalence: [0.8, 0.15, 0.05],
  strength: 2, shuffleSeed: 17, seed: 7
})
const train = g.sample(5000, { seed: 1 })
const test = g.sample(1000, { seed: 2 })

console.log([...train.truth.informativeFeatures]) // [5, 7, 9, 14]
const p = g.probabilities(test.X)
console.log([...p.data.slice(0, p.cols)].map(v => v.toFixed(4)))
// ['0.8173', '0.1680', '0.0147']
```

Fit on `train.X` and `train.y`. Compare predicted probabilities with `p`,
or predicted labels with `test.y`. Even the most likely class can differ
from the observed label.

## Main concepts

**Preset and process.** A preset supplies defaults. For example,
`await gen.create('electricity')` returns a `SeriesGenerator` with daily
and weekly cycles. A generator keeps its parameters across draws.
Top-level `gen.sample` constructs a temporary generator, samples once
and releases it. You only need the class name for direct construction.

**Async boundaries.** The top-level `sample`, `create`, `fromRecipe` and
`contaminate` functions return promises. After construction, `g.sample`,
truth queries and `g.dispose` are synchronous. For long draws in a browser,
use a Worker to keep the page responsive.

**Seeds.** A process seed fixes coefficients or centres. A sample seed draws
observations. Both default to zero and accept unsigned 32-bit integers.
Repeating a call with the same settings reproduces the same data.

```js
import * as gen from '@wlearn/gen'

const a = await gen.sample('regression', 100, { processSeed: 42, seed: 5 })
const g = await gen.create('regression', { seed: 42 })
const b = g.sample(100, { seed: 5 })
console.log(a.y.every((y, i) => y === b.y[i])) // true
```

**Data layout.** A dense matrix has `rows`, `cols`, `dtype: 'float64'` and
a row-major `Float64Array` named `data`. Read cell `(i, j)` at
`X.data[i * X.cols + j]`. Dense regression targets use `Float64Array` and
classification targets use `Int32Array`. The arrays remain usable after
the generator is released.

**Truth and metadata.** Keep `truth` for evaluation and `metadata` for
reproduction. Recipes contain the resolved parameters. Save the draw settings
separately, including the seed, size, offset and any interventions.

```js
import * as gen from '@wlearn/gen'

const first = await gen.sample('electricity', { history: 336, horizon: 24, seed: 7 })
const saved = JSON.stringify(first.metadata.recipe)
const g = await gen.fromRecipe(JSON.parse(saved))
const again = g.sample({ history: 336, horizon: 24, seed: 7 })
console.log(first.truth.outcomes.every((y, i) => y === again.truth.outcomes[i])) // true
```

## Browser and CommonJS

With a bundler use the imports above. For direct browser use, serve the
package's `dist/gen.mjs` file and import it from a module script or module
Worker. The WebAssembly bytes are embedded. The classic script build
`dist/gen.js` exposes the same API as `globalThis.gen`.

```html
<script type="module">
  import { sample } from './dist/gen.mjs'
  const { X } = await sample('moons', 500, { noise: 0.1 })
  console.log(X.rows, X.cols)
</script>
```

In Node.js, CommonJS exposes the same names.

```js
const gen = require('@wlearn/gen')

gen.sample('moons', 500, { noise: 0.1 }).then(({ X }) => {
  console.log(X.rows, X.cols)
})
```

## API reference

[Drawing data](#drawing-data) · [Experiments](#paired-experiments) · [Dense data](#dense-data) · [Functions and CSR](#functions-and-sparse-data) · [Shifts](#source-and-target-domains) · [Time series](#time-series) · [Drift and groups](#streams-sequences-and-groups) · [Tables](#mixed-tables-and-interventions) · [Survival and ranking](#survival-and-ranking) · [Anomalies](#clusters-and-anomalies)

### Drawing data

| Call | Returns |
|---|---|
| `await gen.sample(name, size, options)` | One dataset. Use `sample(name, options)` for a series or a default size |
| `await gen.create(name, options)` | A reusable generator with preset defaults and your overrides |
| `g.sample(size, { seed, offset })` | A dataset. Series take one window object |
| `g.recipe` | A copy of the JSON-compatible process definition |
| `await gen.fromRecipe(recipe)` | The appropriate generator without applying preset defaults again |
| `gen.catalog()` | A fresh object with 58 named examples |
| `gen.capabilities(g)` | `queries`, `interventions` and `offsetUnit` for the configured process |
| `gen.generators` | The 17 names accepted by the dense `Generator` class |
| `g.dispose()` | Release resources immediately. Calling it again is safe |

```js
import * as gen from '@wlearn/gen'

for (const [name, entry] of Object.entries(gen.catalog())) {
  if (entry.unit === 'ticks') console.log(name, entry.sample)
}
console.log(gen.capabilities(await gen.create('regression')))
```

Catalog entries contain `task`, `generator`, `unit`, `params`, `sample` and
selected `truth` fields. The optional `processSeed` flag marks the seven
presets that accept `seed` during construction or `processSeed` in a one-off
draw. These are `regression`, `classification`, `blobs`, `randomFunction`,
`randomBoundary`, `sparseRegression` and `sparseClassification`.

| Family | Size | What `offset` counts |
|---|---|---|
| Dense, functions, sparse, shifts, tables, clusters, survival, drift | Number of rows | Rows |
| `sequence` | Number of pairs, two examples each | Pairs |
| `ranking` | Documents per query, e.g. `[3, 6, 2]` | Queries |
| `grouped`, `longitudinal` | Rows or subjects per group | Groups |
| Series | Pass `{ history, horizon, levels }` instead of a size. Levels are optional | Ticks |
| `contaminate` | Original dense matrix | Unsupported |

Only top-level `sample` supplies a default size. On a reusable generator
specify the size or both window lengths. Every class provides
`await Class.fromRecipe(recipe)`, `g.recipe`, `g.sample` and `g.dispose()`.
See the [TypeScript declarations](https://github.com/wlearn-org/gen/blob/main/js/index.d.ts)
for exact input and output types.

### Resource management

Where available, `FinalizationRegistry` can free native handles after
garbage collection. Its timing is unpredictable. Release generators explicitly
when constructing many of them in a loop. A single native allocation is
limited to 256 MiB and copies also occupy JavaScript memory.

```js
import * as gen from '@wlearn/gen'

for (const seed of [1, 2, 3]) {
  const g = await gen.create('regression', { seed })
  try {
    console.log(g.parameters[0])
  } finally {
    g.dispose()
  }
}
```

### Paired experiments

`gen.sweep(g, parameter, values, { sample, seeds, offset })` yields
`{ value, seed, data }`. `gen.sweepGrid(g, axes, { sample, seeds, offset })`
varies several paths and yields `{ values, seed, data }`. Both are async
iterators. Only `sample` is required in the options.

```js
import * as gen from '@wlearn/gen'

const g = await gen.create('regression', { targetR2: 0.8, nFeatures: 20 })
const axes = { targetR2: [0.5, 0.8], nInformative: [2, 5] }
for await (const run of gen.sweepGrid(g, axes, { sample: 500, seeds: [3, 4] })) {
  console.log(run.values, run.seed, run.data.truth.calibration.noise)
}
```

Use paths present in `g.recipe.params`, including numeric indices such as
`volatility.0.sd`. The last axis varies fastest and every combination gets
all the seeds. For series use a window object as `sample`. The base process
stays unchanged.

### Dense data

`await gen.Generator.create(name, options)` accepts `regression`,
`classification`, `friedman1`, `friedman2`, `friedman3`, `peak`, `moons`,
`circles`, `spirals`, `blobs`, `hastie`, `ringnorm`, `twonorm`, `threenorm`,
`xor`, `swissRoll` and `waveform`. See the [dimensions and formulas](https://github.com/wlearn-org/gen#dense-benchmarks).

| Control | Options |
|---|---|
| Features | `nFeatures`, `nInformative`, `correlation`, `shuffleSeed` |
| Regression | `intercept`, `interaction` and one of `noise`, `targetR2` or `snr` |
| Noise | `noiseDistribution`, `noiseSlope`, `noiseDf` for Student-t noise |
| Classification | `nClasses`, `prevalence`, `strength`, `labelTransition` |
| Geometry and mixtures | `cycles`, `clusterStd`, `separation`, `sampling`, `classWeights` |

Use scalar `prevalence` for binary class 1 or a vector for 3–128 classes.
Targets describe the population before label corruption. Multiclass
prevalence and Bayes error are numerical estimates. Each row of
`labelTransition` gives the distribution of observed labels for one true
class. Inspect `truth.originalLabels` when applying a transition.

For regression, Friedman and Peak, `g.mean(X)` and `g.noiseScale(X)`
return vectors. `g.quantiles(X, levels)` returns one column per level.
For classification and IID Gaussian mixtures, `g.probabilities(X)` and
`g.originalProbabilities(X)` return probabilities after and before label
corruption. Supported mixtures are `blobs`, `ringnorm`, `twonorm` and
`threenorm` with `sampling: 'iid'`. Pass a dense matrix or numeric rows
to a query. `g.parameters` contains the coefficients or centres of a
randomized dense process.

```js
import * as gen from '@wlearn/gen'

const g = await gen.create('blobs', {
  nFeatures: 2, separation: 0.5, sampling: 'iid', classWeights: [7, 2, 1]
})
const d = g.sample(200, { seed: 1 })
console.log(g.probabilities(d.X).cols) // 3
```

For dense chunks set `offset: 0` on the first draw. Omitting it selects a
different whole-draw random stream. Balanced mixtures put one of each class
in every aligned block of K rows before label corruption. An interior
slice can include two partial blocks.

```js
import * as gen from '@wlearn/gen'

const g = await gen.create('blobs', { nClasses: 3 })
const whole = g.sample(99, { seed: 6, offset: 0 })
const tail = g.sample(82, { seed: 6, offset: 17 })
console.log(tail.y.every((y, i) => y === whole.y[i + 17])) // true
```

### Functions and sparse data

`await gen.FunctionGenerator.create(options)` underlies `randomFunction`
and `randomBoundary`. Both accept `nFeatures`, `nInformative`, `seed`,
`family`, `nTerms`, `maxInteraction` and `nonlinearity`. Choose
`task: 'regression'` with `targetR2` or `task: 'classification'` with
`strength`. Use `mean(X)` for regression and `probabilities(X)` for
classification. `contributions(X)` divides each term's raw score among
its features.

```js
import * as gen from '@wlearn/gen'

const g = await gen.create('randomBoundary', { family: 'fourier', strength: 3, seed: 8 })
const d = g.sample(100, { seed: 4 })
const credit = g.contributions(d.X)
const first = credit.data.slice(0, credit.cols).reduce((a, b) => a + b, 0)
console.log(Math.abs(first - d.truth.score[0]) < 1e-12) // true
```

`await gen.SparseGenerator.create(options)` supports `sparseRegression`
with `noise` and `sparseClassification` with `strength`. Choose `task`,
`nFeatures`, `nInformative`, `density`, `distribution` (`'powerLaw'` or
`'uniform'`) and `seed`. `X` is a CSR matrix with float64 `data` and int32
`indices` and `indptr`. Truth contains the score and active coefficients.

```js
import * as gen from '@wlearn/gen'

const { X } = await gen.sample('sparseRegression', 200, { nFeatures: 1_000_000, density: 1e-5 })
console.log(X.rows, X.cols, X.indptr[X.rows]) // 200 1000000 2000
```

### Source and target domains

`await gen.ShiftGenerator.create({ kind, domain, source, target })` fixes
the domain in the recipe. Use `covariateShift`, `conceptShift`, `labelShift`,
`shortcutShift`, `extrapolationShift`, `missingnessShift` or `corruptionShift`.
The [shift definitions](https://github.com/wlearn-org/gen#source-and-target-shifts)
explain the meaning of each parameter.

```js
import * as gen from '@wlearn/gen'

const train = await gen.sample('shortcutShift', 1000, { domain: 'source', seed: 1 })
const test = await gen.sample('shortcutShift', 500, { domain: 'target', seed: 2 })
console.log(test.truth.probabilities.cols) // 2
```

### Time series

`await gen.SeriesGenerator.preset(name, overrides)` is the series-specific
form of `await gen.create(name, overrides)`. Presets include `electricity`,
`panel`, `promotions`, `intermittent`, `levelShift`, `randomWalk`, `localTrend`,
`sensor`, `arma`, `volatility`, `growth`, `coupled` and `renewal`.

```js
import * as gen from '@wlearn/gen'

const d = await gen.sample('electricity', {
  history: 336, horizon: 24, levels: [0.1, 0.9], seed: 7
})
const past = d.inputs.history.series[0].y
console.log(past.length, d.truth.quantiles.rows, d.truth.quantiles.cols) // 336 24 2
console.log(d.truth.mean.slice(0, 3))
```

`await gen.SeriesGenerator.create(options)` builds a custom process.
Set `series` IDs, `trend`, `cycles`, `residual`, `volatility`, `events`,
`link` and `faults`. For intermittent demand use `demand` with optional
`series` and `faults`. A preset override updates individual keys in a
component and replaces lists. See the [component reference](https://github.com/wlearn-org/gen#time-series-and-panels).

```js
import * as gen from '@wlearn/gen'

const g = await gen.SeriesGenerator.create({
  series: ['north', 'south'],
  trend: { level: 50, slope: 0.1, levelSd: 0.2 },
  residual: { phi: 0.7, common: 0.4 },
  faults: [{ kind: 'gap', seriesId: 'south', at: 20, duration: 3 }]
})
const d = g.sample({ history: 60, horizon: 12, seed: 7 })
console.log(d.truth.missing.reduce((a, b) => a + b, 0)) // 3
console.log(d.truth.conditioning) // latent
```

Pass only `inputs` to the forecaster. `truth` contains the realized future
in `outcomes`, its `mean`, `variance` and `quantiles`. The timeline arrays
are flat, with each series in chronological order. When `conditioning`
is `'latent'`, the forecast uses information such as the true trend state
that a learner may have to infer.

### Streams, sequences and groups

Construct any of these classes with `await Class.create(options)`.

| Class | Options and results |
|---|---|
| `DriftGenerator` | `position`, `width` and `period` set timing. Default drift uses `slope` and `flip`. For `kind: 'threshold'` use `threshold` and `nextThreshold`, for `'covariate'` use `shift` and for `'regression'` use `slope`, `nextSlope` and `noise`. Inspect `truth.mix` and `probability` or `mean`. |
| `SequenceGenerator` | `length`, `channels`, `channel`, `width`, `amplitude`, `noise`, `delay`, `distractors` and `distractorAmplitude`. Returns paired examples and motif starts. |
| `GroupedGenerator` | `slope`, `interceptSd`, `slopeSd` and `noise`. Compare `groupMean` and `populationMean`. |
| `LongitudinalGenerator` | Group controls plus `visits`, `subjectSd`, `timeSlope`, `assignment`, `effect`, `heterogeneity`, `missing` and `dropout`. Returns group and subject IDs, treatment and potential outcomes. |

```js
import * as gen from '@wlearn/gen'

const stream = await gen.sample('regressionDrift', 500, { position: 250, width: 0 })
const pairs = await gen.sample('sequence', 20, { channels: 2, delay: 6, distractors: 3 })
console.log(pairs.X.shape) // [40, 64, 2]
const groups = await gen.sample('grouped', [2, 1, 3], { interceptSd: 2 })
const sizes = Array(12).fill(4)
const study = await gen.sample('longitudinal', sizes, { visits: 3, dropout: 0.1, seed: 73 })
console.log(study.y.length) // 144
```

Use `regressionDrift` for a changing slope. The binary presets are `drift`,
`thresholdDrift` and `covariateDrift`.
Use `groups` to hold out entire pairs or groups. In repeated measurements,
choose whether you want to test new subjects, new groups or future visits.

### Mixed tables and interventions

The `uplift` preset returns treatment assignments separately from the
features. For other tables you choose which columns to expose.

Use `await gen.TableGenerator.preset(name, overrides)` for `table`, `proxies`,
`multioutput` or `multilabel`. For a custom schema use
`await gen.TableGenerator.create(columns, { correlation, targets, features, treatment })`.
Define parents before their children.

```js
import * as gen from '@wlearn/gen'

const g = await gen.TableGenerator.create([
  { name: 'x' },
  { name: 'z', parents: { x: 0.5 }, missing: { mechanism: 'mar', rate: 0.2, driver: 'x' } },
  { name: 'y', parents: { z: 2 } }
], { targets: ['y'] })
const d = g.sample(200, { seed: 7 })
console.log(d.X.schema, d.truth.missing.reduce((a, b) => a + b, 0))
```

`X` has `rows`, `schema` and `columns`. Each column has `data` and a packed
`validity` bitmap. `y` is a vector, a matrix for multiple targets, or `null`
for no targets. `truth` retains complete `values`, `missing`,
`missingProbability` and `structuralMean`. See the [column options](https://github.com/wlearn-org/gen#column-parameters-and-correlation)
for distributions, dependencies and missingness.

`await gen.TableGenerator.uplift({ selection, effect, heterogeneity, noise })`
creates a binary treatment with an effect that depends on `x`. Use the same
seed for both interventions to hold the other draws fixed.

```js
import * as gen from '@wlearn/gen'

const treated = await gen.sample('uplift', 500, { seed: 7, interventions: { treatment: 1 } })
const control = await gen.sample('uplift', 500, { seed: 7, interventions: { treatment: 0 } })
const x = treated.X.columns[0].data
const effect = treated.y.map((y, i) => y - control.y[i])
console.log(effect.every((v, i) => Math.abs(v - (1 + 0.75 * x[i])) < 1e-12)) // true
```

### Survival and ranking

The `survival` preset starts with coefficients `[0.6, -0.4]`, shape 1.4,
scale 4 and uniform censoring between 2 and 8. The direct constructor
requires coefficients and defaults to an uncensored exponential process.

`await gen.SurvivalGenerator.create(coefficients, options)` accepts Weibull
`shape` and `scale`, random `censoring` bounds and an administrative `endTime`.
With shape 1 you can switch rates using `changeTime`, `afterScale` and
`afterCoefficients` together. `y` contains observed `time` and `event`.
Use `survival(X, times)`, `hazard(X, times)`, `cumulativeHazard(X, times)`
and `quantiles(X, levels)` for the latent event distribution.

```js
import * as gen from '@wlearn/gen'

const g = await gen.create('survival', {
  coefficients: [0.6, -0.4], shape: 1.4, scale: 4, censoring: [2, 8], endTime: 6
})
const d = g.sample(500, { seed: 7 })
console.log(g.survival(d.X, [1, 2, 4]).cols) // 3
console.log(d.y.event.reduce((a, b) => a + b, 0) / d.y.time.length)
```

`await gen.RankingGenerator.create({ thresholds, noise })` assigns
integer grades using a score and optional noise. Keep each query in one fold.

```js
import * as gen from '@wlearn/gen'

const d = await gen.sample('ranking', [1, 8, 3], { offset: 10, seed: 7 })
console.log([...d.groups]) // query IDs 10, 11 and 12
console.log(d.truth.score.length) // 12
```

### Clusters and anomalies

The `clusters` preset places centres at (0, 0) and (4, 5). Choose
`bayesError` instead to specify the overlap between two Gaussian classes.

`await gen.ClusterGenerator.create(centers, { covariances, weights, lines, df })`
draws Gaussian or Student-t mixtures. `truth.locations` holds positions before
noise. With Student-t noise supply scale matrices.
`await gen.ClusterGenerator.fromBayesError(error, { nFeatures })` chooses
two Gaussian centres for a specified population classification error.

```js
import * as gen from '@wlearn/gen'

const d = await gen.sample('bayesError', 10000, { error: 0.1, nFeatures: 4, seed: 7 })
const changed = await gen.sample('contaminate', d.X, { kind: 'dependency', rate: 0.05, seed: 7 })
console.log(changed.truth.affected.reduce((a, b) => a + b, 0))
```

`await gen.contaminate(X, { kind, rate, magnitude, seed })` accepts
`global`, `local`, `dependency` and `cluster`. Defaults are `global`, 0.1,
5 and 0. The `contaminate` preset defaults to `dependency`. Both return a
modified copy, binary injection labels and a row-major cell mask. An injection
can leave a value unchanged. This operation uses the entire supplied matrix.

## License

Apache-2.0. See the [project references](https://github.com/wlearn-org/gen#references-and-license).
