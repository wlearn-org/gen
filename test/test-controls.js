const { test } = require('node:test')
const assert = require('node:assert/strict')
const { Generator, generators, SeriesGenerator, SequenceGenerator, sweep } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
const invalid = { code: 'ERR_VALIDATION' }

test('feature order preserves draws and queries on every dense process', async () => {
  for (const name of generators) {
    const base = await Generator.create(name)
    const mixed = await Generator.create(name, { shuffleSeed: 0 })
    const replay = await Generator.fromRecipe(mixed.recipe)
    try {
      const a = base.sample(29), b = mixed.sample(29)
      assert.deepEqual(b, replay.sample(29))
      assert.deepEqual(b.y, a.y)
      const order = b.truth.featureOrder
      assert.equal(new Set(order).size, b.X.cols)
      for (let j = 0; j < b.X.data.length; j += order.length) {
        order.forEach((v, i) => assert.equal(b.X.data[j + i], a.X.data[j + v]))
      }
      if (['regression', 'peak', 'friedman1', 'friedman2', 'friedman3'].includes(name)) {
        assert.deepEqual(mixed.mean(b.X), base.mean(a.X))
        assert.deepEqual(mixed.noiseScale(b.X), base.noiseScale(a.X))
      }
      if (b.truth.informativeFeatures) {
        assert.deepEqual(Array.from(b.truth.informativeFeatures, j => order[j]).sort(), [0, 1, 2, 3, 4])
      }
      if (a.truth.probabilities) assert.deepEqual(mixed.probabilities(b.X), base.probabilities(a.X))
    } finally { base.dispose(); mixed.dispose(); replay.dispose() }
  }
})

test('matrix corruption preserves the sampled class, mode and posterior separately', async () => {
  const t = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
  const raw = await Generator.create('classification', { nClasses: 3 })
  const g = await Generator.create('classification', { nClasses: 3, labelTransition: t, shuffleSeed: 32 })
  t[0][1] = 0
  g.recipe.params.labelTransition[0][1] = 2
  try {
    assert.equal(g.recipe.params.labelTransition[0][1], 1)
    const a = raw.sample(300), b = g.sample(300)
    assert.deepEqual(a.y, b.truth.originalLabels)
    assert.deepEqual(a.truth.cleanTarget, b.truth.cleanTarget)
    assert.deepEqual(b.y, a.y.map(v => (v + 1) % 3))
    assert.deepEqual(a.truth.probabilities, b.truth.originalProbabilities)
    assert.deepEqual(g.originalProbabilities(b.X), b.truth.originalProbabilities)
    assert.deepEqual(g.probabilities(b.X), b.truth.probabilities)
    b.truth.probabilities.data.forEach((p, i) => assert.equal(p, a.truth.probabilities.data[i % 3 ? i - 1 : i + 2]))
  } finally { raw.dispose(); g.dispose() }
})

test('lazy sweeps reuse paired seeds, including nested array paths', async () => {
  const g = await Generator.create('regression', { targetR2: .4, shuffleSeed: 3 })
  const s = await SeriesGenerator.preset('volatility')
  try {
    const draws = []
    for await (const row of sweep(g, 'targetR2', [.5, 1], { sample: 100, seeds: [0, 7] })) draws.push(row)
    assert.deepEqual(draws.map(d => d.seed), [0, 7, 0, 7])
    const [a, b, c] = draws.map(r => r.data)
    assert.deepEqual(a.X, c.X)
    assert.notDeepEqual(a.X, b.X)
    assert.deepEqual(c.y, a.truth.cleanTarget)
    assert.equal(a.truth.calibration.noiseVariance, a.truth.calibration.signalVariance)
    assert.equal(g.recipe.params.targetR2, .4)
    for await (const row of sweep(s, 'volatility.0.sd', [0, 1], { sample: { history: 80, horizon: 5 } })) {
      assert.equal(row.data.truth.variance[0], row.value ** 2)
    }
    for (const path of ['bogus', 'volatility.01.sd', 'volatility.length', '__proto__.x', 'trend.toString']) {
      await assert.rejects(sweep(s, path, [0], { sample: { history: 8, horizon: 5 } }).next(), invalid)
    }
    await assert.rejects(sweep(g, 'targetR2', [1], { sample: 1, seeds: [0, 0] }).next(), invalid)
  } finally { s.dispose(); g.dispose() }
})

test('reject ambiguous, sparse, out-of-range and incompatible controls', async () => {
  for (const params of [{ targetR2: 0 }, { targetR2: NaN }, { targetR2: 1.1 }, { snr: -1 }, { snr: Infinity },
    { targetR2: .7, noise: 0 }, { snr: 1, targetR2: .5 }, { shuffleSeed: -1 }, { shuffleSeed: null },
    { labelTransition: [[1, 0], [0, 1]] }]) await assert.rejects(Generator.create('regression', params), invalid)
  for (const labelTransition of [[], Array(2), [Array(2), [1, 0]], [[0, 1], [0, .8]], [[1, 0], [-1, 2]],
    [[true, 0], [0, 1]], [[NaN]], [[1, 0, 0], [1, 0, 0], [1, 0, 0]]]) {
    await assert.rejects(Generator.create('moons', { labelTransition }), invalid)
  }
  await assert.rejects(Generator.fromRecipe({ version: 2, generator: 'regression', params: { snr: 1 } }), invalid)
  await assert.rejects(SequenceGenerator.create({ delay: 1 }), invalid)
  for (const params of [{ demand: { hazards: [0] } }, { demand: { hazards: [1], persistence: 1 } },
    { residual: { kind: 'var', lag: [[0, .2], Array(2)] }, series: ['a', 'b'] },
    { volatility: [{ at: 2, sd: 1 }, { at: 2, sd: 0 }] }, { link: 'logit' }]) {
    await assert.rejects(SeriesGenerator.create(params), invalid)
  }
})

test('log-scale suffix replay skips unobserved, incomplete signals', async () => {
  const g = await SeriesGenerator.create({
    link: 'log', trend: { level: 800 }, events: [{ kind: 'step', effect: -800, at: 0 }]
  })
  try {
    const whole = g.sample({ history: 4, horizon: 2 })
    const suffix = g.sample({ history: 2, horizon: 2, offset: 2 })
    assert.deepEqual(whole.truth.clean.slice(2), suffix.truth.clean)
  } finally { g.dispose() }
})

test('largest feature width and isolated delayed channels in WASM', async () => {
  const g = await Generator.create('regression', { nFeatures: 4096, snr: 4, shuffleSeed: 0xffffffff })
  const s = await SequenceGenerator.create({ channels: 3, channel: 2, delay: 6, noise: 0, distractors: 0 })
  try {
    const { X, truth } = g.sample(4)
    assert.deepEqual(g.quantiles(X, [.5]).data, truth.cleanTarget)
    const d = s.sample(10)
    assert.equal(d.truth.responseChannel, 0)
    assert.deepEqual(d.truth.responseStart, d.truth.start.map(v => v + 6))
    const replay = await SequenceGenerator.fromRecipe(s.recipe)
    try { assert.deepEqual(d, replay.sample(10)) } finally { replay.dispose() }
  } finally { g.dispose(); s.dispose() }
})

const { create, sample, catalog, capabilities, sweepGrid, FunctionGenerator,
  SparseGenerator, ShiftGenerator } = require(process.env.WLEARN_GEN_PACKAGE || '../js')

test('catalog entries construct, sample and declare truth and offset units', async () => {
  for (const [name, entry] of Object.entries(catalog())) {
    const matrix = entry.unit === 'matrix'
    const d = await sample(name, matrix ? Array.from({ length: 60 }, (_, i) => [i, i + 1]) : {})
    for (const key of entry.truth) assert.ok(key in d.truth, name + '.' + key)
    if (matrix) continue
    const g = await create(name)
    try {
      const caps = capabilities(g)
      assert.deepEqual(d.metadata.recipe, g.recipe)
      for (const method of caps.queries) assert.equal(typeof g[method], 'function')
      assert.equal(caps.interventions, g.recipe.generator === 'table')
      assert.equal(caps.offsetUnit, entry.unit)
    } finally { g.dispose() }
  }
  await assert.rejects(sample('contaminate'), invalid)
  await assert.rejects(create('contaminate'), invalid)
  await assert.rejects(create('constructor'), invalid)
  await assert.rejects(sample('arma', { sample: { seed: 1 } }), invalid)
})

test('absolute rows concatenate across all dense families and preserve nuisance prefixes', async () => {
  for (const name of generators) {
    const mixture = ['moons', 'spirals', 'circles', 'ringnorm', 'twonorm', 'threenorm', 'blobs', 'waveform'].includes(name)
    const g = await Generator.create(name, mixture ? { sampling: 'iid', shuffleSeed: 1 } : { shuffleSeed: 1 })
    try {
      const all = g.sample(24, { seed: 1, offset: 0 })
      const part = g.sample(17, { seed: 1, offset: 7 })
      assert.deepEqual(all.X.data.slice(7 * all.X.cols), part.X.data)
      assert.deepEqual(all.y.slice(7), part.y)
      assert.deepEqual(all.truth.cleanTarget.slice(7), part.truth.cleanTarget)
      assert.equal('offset' in g.sample(3).metadata, false)
      assert.throws(() => g.sample(2, { offset: 0xffffffff }), invalid)
    } finally { g.dispose() }
  }
  for (const name of ['classification', 'regression']) {
    const base = name === 'classification'
      ? { prevalence: .07, strength: 3, labelTransition: [[.9, .1], [.8, .2]] } : { targetR2: .4 }
    const draw = nFeatures => sample(name, 200, { ...base, nFeatures, seed: 42, offset: 17 })
    const a = await draw(5), b = await draw(25)
    assert.deepEqual(a.y, b.y)
    assert.deepEqual(a.X.data, b.X.data.filter((_, i) => i % 25 < 5))
  }
})

test('factorial sweeps vary seeds fastest and leave the parent unchanged', async () => {
  const g = await FunctionGenerator.create()
  try {
    const grid = { nonlinearity: [0, 1], targetR2: [.6, 1] }
    const result = []
    let first
    for await (const { values, seed, data } of sweepGrid(g, grid, { sample: 9, seeds: [3, 5] })) {
      if (!first) first = data.X
      if (seed === 3) assert.deepEqual(first, data.X)
      result.push([values.nonlinearity, values.targetR2, seed])
      grid.targetR2.length = 0
    }
    assert.deepEqual(result, [0, 1].flatMap(a => [.6, 1].flatMap(b => [3, 5].map(s => [a, b, s]))))
    assert.equal(g.recipe.params.nonlinearity, .75)
    for (const axes of [{}, { seed: [] }, { seed: [0], 'seed.0': [0] }, { bogus: [1] }]) {
      await assert.rejects(sweepGrid(g, axes, { sample: 3 }).next(), invalid)
    }
  } finally { g.dispose() }
})

test('design replay, score decomposition, sparse structure, shift masks and bounds', async () => {
  for (const name of ['randomFunction', 'randomBoundary', 'sparseRegression', 'sparseClassification', 'missingnessShift']) {
    const g = await create(name)
    const replay = await g.constructor.fromRecipe(g.recipe)
    try {
      const d = g.sample(31, { seed: 3, offset: 13 })
      assert.deepEqual(d, replay.sample(31, { seed: 3, offset: 13 }))
      assert.deepEqual(d.y, replay.sample(44, { seed: 3 }).y.slice(13))
      assert.throws(() => g.sample(2, { offset: 0xffffffff }), invalid)
      assert.throws(() => g.sample(0xffffffff), invalid)
      if (g instanceof FunctionGenerator) {
        const c = g.contributions(d.X)
        d.truth.score.forEach((v, i) => assert.ok(Math.abs(c.data.slice(i * c.cols, (i + 1) * c.cols).reduce((a, b) => a + b) - v) < 1e-12))
        if (d.truth.probabilities) assert.deepEqual(g.probabilities(d.X), d.truth.probabilities)
        else assert.deepEqual(g.mean(d.X), d.truth.score)
        assert.throws(() => g.contributions([Array(10).fill(1.1)]), invalid)
      } else if (g instanceof SparseGenerator) {
        assert.equal(d.X.indptr[31], 310)
        assert.equal(d.X.indices.length, d.X.data.length)
      } else {
        d.truth.missing.forEach((v, i) => assert.equal(Boolean(v), Number.isNaN(d.X.data[2 * i + 1])))
      }
    } finally { g.dispose(); replay.dispose() }
    assert.throws(() => g.sample(1), { code: 'ERR_DISPOSED' })
  }
  for (const options of [{ prevalence: 0 }, { strength: -1 }, { prevalence: .1, nClasses: 3 }, { strength: 2, snr: 1 }]) {
    await assert.rejects(Generator.create('classification', options), invalid)
  }
  await assert.rejects(FunctionGenerator.create({ family: 'additive', maxInteraction: 2 }), invalid)
  await assert.rejects(FunctionGenerator.create({ task: 'classification', targetR2: .5 }), invalid)
  await assert.rejects(SparseGenerator.create({ density: .000001 }), invalid)
  await assert.rejects(ShiftGenerator.create({ kind: 'label', target: 1 }), invalid)
})

test('zero logit strength leaves no informative features and grid offsets pair widths', async () => {
  const g = await Generator.create('classification', { prevalence: .3, strength: 0 })
  try {
    assert.equal(g.sample(5).truth.informativeFeatures.length, 0)
    const draws = []
    for await (const { data } of sweepGrid(g, { nFeatures: [5, 15] }, { sample: 40, offset: 0 })) {
      assert.equal(data.metadata.offset, 0)
      draws.push(data)
    }
    assert.deepEqual(draws[0].y, draws[1].y)
    assert.deepEqual(draws[0].X.data, draws[1].X.data.filter((_, i) => i % 15 < 5))
  } finally { g.dispose() }
})

test('balanced offsets splice class permutations without replacing the finite shuffle', async () => {
  for (const name of ['moons', 'spirals', 'circles', 'ringnorm', 'twonorm', 'threenorm', 'blobs', 'waveform']) {
    const k = name === 'blobs' ? 7 : name === 'waveform' ? 3 : 2
    const transition = Array.from({ length: k }, (_, i) =>
      Array.from({ length: k }, (_, j) => i === j ? .8 : .2 / (k - 1)))
    const g = await Generator.create(name, { nClasses: k, labelTransition: transition, shuffleSeed: 11 })
    try {
      const all = g.sample(103, { seed: 33, offset: 0 })
      const counts = Array(k).fill(0)
      for (const label of all.truth.originalLabels) {
        counts[label]++
        assert.ok(Math.max(...counts) - Math.min(...counts) <= 1)
      }
      for (const [offset, size] of [[17, 47], [0, 17], [64, 39]]) {
        const d = g.sample(size, { seed: 33, offset })
        assert.deepEqual(d.X.data, all.X.data.slice(offset * all.X.cols, (offset + size) * all.X.cols))
        assert.deepEqual(d.y, all.y.slice(offset, offset + size))
        assert.deepEqual(d.truth.originalLabels, all.truth.originalLabels.slice(offset, offset + size))
      }
      assert.equal(capabilities(g).offsetUnit, 'rows')
      assert.equal(all.truth.probabilities, undefined)
      assert.deepEqual(g.sample(1, { offset: 0xffffffff }).y, g.sample(2, { offset: 0xfffffffe }).y.slice(1))
    } finally { g.dispose() }
  }
})

test('multiclass prevalence calibrates the softmax before corruption', async () => {
  const prevalence = [.7, .2, .09, .01]
  const g = await Generator.create('classification', { prevalence, strength: 2, correlation: .7, seed: 7, shuffleSeed: 8 })
  prevalence[0] = 0
  const replay = await Generator.fromRecipe(g.recipe)
  try {
    const d = g.sample(101, { seed: 1, offset: 0 })
    assert.deepEqual(d, replay.sample(101, { seed: 1, offset: 0 }))
    assert.equal(d.truth.probabilities.cols, 4)
    assert.deepEqual(d.truth.probabilities, g.probabilities(d.X))
    assert.ok(Math.abs(d.truth.classBalance.prevalence[0] - .7) < 1e-8)
    assert.equal(d.truth.classBalance.intercept.length, 4)
    assert.equal(g.recipe.params.prevalence[0], .7)
  } finally { g.dispose(); replay.dispose() }
  for (const options of [{ prevalence: [.8, .2, .1] }, { prevalence: [0, .2, .8] },
    { prevalence: [.5, .2, .3], nClasses: 4 }, { prevalence: Array(4) }]) {
    await assert.rejects(Generator.create('classification', options), invalid)
  }
})

test('mutating a sweep result cannot relabel a later replicate', async () => {
  const axes = { labelTransition: [[[.5, .5], [.25, .75]]] }
  const g = await Generator.create('classification', { labelTransition: [[1, 0], [0, 1]] })
  const runs = sweepGrid(g, axes, { sample: 4, seeds: [1, 2] })
  try {
    const first = (await runs.next()).value
    first.values.labelTransition[0][0] = .2
    assert.equal(axes.labelTransition[0][0][0], .5)
    axes.labelTransition[0][0][0] = .4
    const second = (await runs.next()).value
    assert.deepEqual(second.values.labelTransition, second.data.metadata.recipe.params.labelTransition)
  } finally { await runs.return(); g.dispose() }
})

test('one-off draws, reusable processes and JSON recipes agree across the catalog', async () => {
  const gen = require(process.env.WLEARN_GEN_PACKAGE || '../js')
  const reserved = ['seed', 'processSeed', 'offset', 'history', 'horizon', 'levels', 'interventions', 'domain']
  for (const [name, entry] of Object.entries(gen.catalog())) {
    assert.deepEqual(reserved.filter(key => Object.hasOwn(entry.params, key)), [], name)
    if (name === 'contaminate') {
      const X = (await gen.sample('moons', 40)).X
      assert.deepEqual(await gen.sample(name, X, { seed: 33 }), await gen.contaminate(X, { ...entry.params, seed: 33 }))
      continue
    }
    const ticks = entry.unit === 'ticks'
    const size = entry.sample.groupSizes ?? 9
    const draw = { seed: 13, offset: 2 }
    if (ticks) Object.assign(draw, { history: 16, horizon: 4, levels: [.2, .8] })
    if (name === 'uplift') draw.interventions = { treatment: 1 }
    const params = entry.processSeed ? { seed: 67 } : entry.generator === 'shift' ? { domain: 'target' } : {}
    const opts = entry.processSeed ? { ...draw, processSeed: 67 } : { ...draw, ...params }
    const data = ticks ? await gen.sample(name, opts) : await gen.sample(name, size, opts)
    const process = await gen.create(name, params)
    const replay = await gen.fromRecipe(JSON.parse(JSON.stringify(data.metadata.recipe)))
    try {
      for (const g of [process, replay]) {
        assert.deepEqual(ticks ? g.sample(draw) : g.sample(size, draw), data, name)
      }
    } finally { process.dispose(); replay.dispose() }
  }
})

test('draw seeds and process seeds are independent and invalid combinations fail', async () => {
  const gen = require(process.env.WLEARN_GEN_PACKAGE || '../js')
  const seeded = Object.entries(gen.catalog()).filter(([, p]) => p.processSeed).map(([name]) => name)
  assert.deepEqual(seeded.sort(), ['blobs', 'classification', 'randomBoundary', 'randomFunction',
    'regression', 'sparseClassification', 'sparseRegression'])
  for (const name of seeded) {
    const g = await gen.create(name)
    try {
      const d = await gen.sample(name, 100, { seed: 5 })
      assert.deepEqual(d, g.sample(100, { seed: 5 }))
      assert.deepEqual(d, await gen.sample(name, { seed: 5, processSeed: 0 }))
      assert.notDeepEqual(d.metadata.recipe, (await gen.sample(name, 100, { processSeed: 5 })).metadata.recipe)
    } finally { g.dispose() }
  }
  assert.equal((await gen.sample('electricity', { horizon: 6 })).metadata.history, 336)
  for (const args of [
    ['moons', 10, { processSeed: 1 }], ['electricity', 8], ['survival', { history: 5 }],
    ['table', { domain: 'source' }], ['ranking', 9], ['regression', { interventions: {} }],
    ['contaminate', [[1], [2]], { offset: 0 }], ['contaminate', [[1], [2]], { processSeed: 0 }],
    ['regression', { seed: 7 }, { seed: 4 }], ['moons', 4, null], ['moons', { seed: -1 }]
  ]) await assert.rejects(gen.sample(...args), invalid)
  for (const generator of ['constructor', 'dense', 'electricity', 'uplift', 'contaminate', null]) {
    await assert.rejects(gen.fromRecipe({ generator, params: {}, version: 1 }), invalid)
  }
  await assert.rejects(gen.fromRecipe(null), invalid)
})

test('one-off draws release the generator on success and validation failure', async () => {
  const dispose = Generator.prototype.dispose
  const released = []
  Generator.prototype.dispose = function () {
    released.push(this)
    return dispose.call(this)
  }
  try {
    const d = await sample('regression', 5)
    await assert.rejects(sample('regression', 0), invalid)
    assert.equal(released.length, 2)
    for (const g of released) assert.throws(() => g.sample(2), { code: 'ERR_DISPOSED' })
    assert.equal(d.y.length, 5)
  } finally { Generator.prototype.dispose = dispose }
})
