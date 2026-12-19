import { Generator, Dataset } from '../js'
async function run() {
  const g = await Generator.create('classification', { nClasses: 3 })
  const d: Dataset = g.sample(201, { seed: 0 })
  const replay = await Generator.fromRecipe(g.recipe)
  replay.sample(d.X.rows)
  g.probabilities(d.X)
  const regression = await Generator.create('regression', { noiseDistribution: 'laplace', noiseSlope: 1, interaction: 2 })
  regression.mean([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
  regression.quantiles(regression.sample(2).X, [0.1, 0.9])
  regression.dispose()
  g.dispose()
  replay.dispose()
}
void run
import { TableGenerator, ClusterGenerator, contaminate, TableDataset } from '../js'
async function structured() {
  const t = await TableGenerator.create([{ name: 'x' }, { name: 'y', parents: { x: 2 } }], { targets: ['y'] })
  const d: TableDataset = t.sample(3, { offset: 10, interventions: { x: 2 } })
  const replay = await TableGenerator.fromRecipe(d.metadata.recipe)
  replay.dispose(); t.dispose()
  const c = await ClusterGenerator.create([[0, 0]], { df: 5, lines: [[1, 2]] })
  await contaminate(c.sample(10).X, { kind: 'dependency' })
  c.dispose()
}
void structured

import { SurvivalGenerator, RankingGenerator, SurvivalDataset, RankingDataset } from '../js'
async function tasks() {
  const sg = await SurvivalGenerator.create([.6], { shape: 1.4, scale: 4, censoring: [2, 8] })
  const sd: SurvivalDataset = sg.sample(5, { seed: 1 })
  const replay = await SurvivalGenerator.fromRecipe(sd.metadata.recipe)
  sg.hazard(sd.X, [2])
  sg.cumulativeHazard(sd.X, [2])
  sg.survival(sd.X, [2])
  sg.quantiles(sd.X, [.5])
  const rg = await RankingGenerator.create({ thresholds: [-1, 0, 1] })
  const rd: RankingDataset = rg.sample([5, 2], { offset: 2 })
  const r = await RankingGenerator.fromRecipe(rd.metadata.recipe)
  const cg = await ClusterGenerator.fromBayesError(.1, { nFeatures: 2 })
  const table = await TableGenerator.uplift({ selection: 0 })
  table.sample(5).treatment?.slice()
  for (const g of [sg, replay, rg, r, cg, table]) g.dispose()
}
void tasks

import { catalog, SeriesGenerator, SeriesDataset, DriftGenerator, SequenceGenerator, GroupedGenerator, LongitudinalGenerator } from '../js'
async function seriesAndGroups() {
  const local = await SeriesGenerator.preset('localTrend', { trend: { levelSd: .3, slopeSd: .01 } })
  const state = local.sample({ history: 3, horizon: 2 }).truth
  state.trendLevel?.slice()
  state.trendSlope?.slice()
  local.dispose()
  const sg = await SeriesGenerator.preset('panel', { residual: { common: .7 },
    faults: [{ kind: 'bias', seriesId: 'north', at: 3, duration: 2, effect: -4 }] })
  const d: SeriesDataset = sg.sample({ history: 24, horizon: 10, levels: [.1, .9] })
  d.inputs.history.series[0].y.slice()
  d.truth.bias?.slice()
  d.truth.faultIntervals?.map(f => f.seriesId)
  // @ts-expect-error a bias requires a duration
  await SeriesGenerator.create({ faults: [{ kind: 'bias', at: 0, effect: 2 }] })
  d.truth.aggregate?.quantiles.data.slice()
  const replay = await SeriesGenerator.fromRecipe(d.metadata.recipe)
  const dg = await DriftGenerator.create({ position: 2, flip: .1 })
  dg.sample(40).truth.mix.slice()
  dg.sample(40).truth.probability.slice()
  const regression = await DriftGenerator.create({ kind: 'regression', nextSlope: 2 })
  const repeated = await DriftGenerator.fromRecipe(regression.recipe)
  repeated.sample(8).truth.mean.slice()
  const threshold = await DriftGenerator.create({ kind: 'threshold' })
  threshold.recipe.params.nextThreshold.toFixed()
  const replayDrift = await DriftGenerator.fromRecipe(dg.recipe)
  replayDrift.sample(8).truth.probability.slice()
  for await (const { data } of sweep(regression, 'noise', [0, 1], { sample: 8 })) data.truth.mean.slice()
  const study = await LongitudinalGenerator.create({ visits: 4, assignment: 'subject' })
  study.sample([2, 4]).truth.observationProbability.slice()
  // @ts-expect-error regression has a conditional mean
  regression.sample(8).truth.probability.slice()
  // @ts-expect-error threshold drift has no regression noise
  await DriftGenerator.create({ kind: 'threshold', noise: 1 })
  const pairs = await SequenceGenerator.create({ width: 5, channels: 2 })
  pairs.sample(10).X.shape[2]
  const groups = await GroupedGenerator.create({ slopeSd: .5 })
  groups.sample([3, 5]).truth.populationMean.slice()
  const table = await TableGenerator.preset('proxies')
  catalog().proxies.truth.slice()
  for (const g of [sg, replay, dg, replayDrift, regression, repeated, threshold, study, pairs, groups, table]) g.dispose()
  // @ts-expect-error Continuous noise is not part of the order model.
  await SeriesGenerator.create({ demand: {}, residual: { sd: 1 } })
}
void seriesAndGroups

import { sweep } from '../js'
async function controls() {
  const g = await Generator.create('regression', { targetR2: .4, shuffleSeed: 0 })
  for await (const { data } of sweep(g, 'targetR2', [.5, .8], { sample: 100, seeds: [1, 2] })) {
    data.truth.calibration?.signalVariance.toFixed()
    data.truth.featureOrder?.slice()
  }
  const c = await Generator.create('moons', { labelTransition: [[.9, .1], [.2, .8]] })
  c.sample(5).truth.originalLabels?.slice()
  const s = await SeriesGenerator.create({
    series: ['a', 'b'], residual: { kind: 'var', lag: [[.2, .5], [.1, .2]] },
    volatility: [{ at: 20, sd: .4 }], link: 'log'
  })
  for await (const { data } of sweep(s, 'volatility.0.sd', [0, 1], { sample: { history: 20, horizon: 5 } })) {
    data.truth.residualCovariance?.slice()
  }
  const d = await SeriesGenerator.create({ demand: { hazards: [0, .5, 1] } })
  d.sample({ history: 24, horizon: 4 }).truth.arrivalProbability?.slice()
  const seq = await SequenceGenerator.create({ delay: 5, channels: 2, distractors: 2 })
  seq.sample(10).truth.responseStart?.slice()
  for (const p of [g, c, s, d, seq]) p.dispose()
}
void controls

import { FunctionGenerator, SparseGenerator, ShiftGenerator, create, sample, fromRecipe, capabilities, sweepGrid } from '../js'
async function designs() {
  const f = await create('randomBoundary', { strength: 3 })
  const copy = await FunctionGenerator.fromRecipe(f.recipe)
  copy.contributions(f.sample(3).X)
  const s = await SparseGenerator.create({ distribution: 'powerLaw', density: .01 })
  s.sample(3).X.indptr.slice()
  const shift = await ShiftGenerator.create({ kind: 'label', target: .05 })
  capabilities(shift).queries.slice()
  for await (const { values, data } of sweepGrid(shift, { target: [.05, .2], domain: ['target'] }, { sample: 10 })) {
    values.target.toFixed(2)
    data.truth.originalLabels.slice()
  }
  const multi = await sample('classification', { prevalence: [.4, .4, .2] })
  const balance = multi.truth.classBalance
  if (balance && balance.prevalence instanceof Float64Array) balance.prevalence.slice()
  const rare = await sample('classification', 40, { prevalence: .001, offset: 0 })
  rare.truth.classBalance?.bayesError.toFixed(3)
  const reusable = await fromRecipe(rare.metadata.recipe)
  reusable.probabilities(rare.X)
  const series = await sample('electricity', { history: 16, horizon: 4, levels: [.3] })
  const replayed = await fromRecipe(series.metadata.recipe)
  replayed.sample({ history: 20, horizon: 2 }).inputs.history
  const sparse = await sample('sparseRegression', 100, { seed: 1, processSeed: 7 })
  sparse.X.indptr.slice()
  await sample('regression', 100, { targetR2: .8, processSeed: 42, seed: 5 })
  await sample('uplift', 17, { interventions: { treatment: 1 } })
  await sample('ranking', [4, 3], { offset: 2 })
  await sample('shortcutShift', 4, { domain: 'target' })
  // @ts-expect-error no process seed for fixed formulas
  await sample('moons', 5, { processSeed: 1 })
  // @ts-expect-error series windows use named settings
  await sample('electricity', 4)
  // @ts-expect-error interventions are table-specific
  await sample('regression', { interventions: { treatment: 1 } })
  const churn = await sample('shortcutShift')
  churn.truth.flipProbability.slice()
  await sample('contaminate', [[1], [2]])
  // @ts-expect-error classification takes strength
  await FunctionGenerator.create({ task: 'classification', targetR2: .4 })
  // @ts-expect-error ranking requires query sizes
  await sample('ranking', 100)
  // @ts-expect-error contamination needs a matrix
  await sample('contaminate')
  for (const g of [copy, f, s, shift, reusable, replayed]) g.dispose()
}
void designs
