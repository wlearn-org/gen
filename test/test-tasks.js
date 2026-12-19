const { test } = require('node:test')
const assert = require('node:assert/strict')
const { TableGenerator, ClusterGenerator, SurvivalGenerator, RankingGenerator } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
const invalid = { code: 'ERR_VALIDATION' }

test('table roles select only observed features and return treatment separately', async () => {
  const columns = [{ name: 'x' }, { name: 'u' }, { name: 'a', distribution: 'binary' },
    { name: 'gain', parents: { a: 2 }, scale: 0 }, { name: 'y', parents: { gain: 1 } }]
  const options = { features: ['x'], treatment: 'a', targets: ['y'] }
  const g = await TableGenerator.create(columns, options)
  try {
    const d = g.sample(50)
    assert.equal(g.recipe.version, 4)
    assert.deepEqual(d.X.schema.map(c => c.name), ['x'])
    assert.equal(d.truth.names.length, 5)
    assert(d.treatment.every((a, i) => a === d.truth.values.data[i * 5 + 2]))
    const replay = await TableGenerator.fromRecipe(g.recipe)
    try { assert.deepEqual(replay.sample(50), d) } finally { replay.dispose() }
    assert.throws(() => TableGenerator.fromRecipe({ ...g.recipe, version: 3 }), invalid)
  } finally { g.dispose() }
  for (const features of [[], ['x', 'x'], ['a'], ['y'], ['gain'], ['bad']]) {
    await assert.rejects(TableGenerator.create(columns, { ...options, features }), invalid)
  }
  await assert.rejects(TableGenerator.create(columns, { ...options, treatment: 'u' }), invalid)
  await assert.rejects(TableGenerator.create(columns, { targets: ['y'], treatment: 'a' }), invalid)
})

test('uplift keeps paired potential outcomes and propensity out of X', async () => {
  const g = await TableGenerator.uplift({ effect: -1, heterogeneity: 2, selection: 0 })
  try {
    const d = g.sample(100), a = g.sample(100, { interventions: { treatment: 1 } })
    const b = g.sample(100, { interventions: { treatment: 0 } })
    assert.deepEqual(d.X.schema.map(c => c.name), ['x'])
    for (let i = 0; i < d.y.length; i++) {
      assert.equal(d.y[i], d.treatment[i] ? a.y[i] : b.y[i])
      assert.equal(d.truth.structuralMean.data[5 * i + 1], .5)
      assert(Math.abs(a.y[i] - b.y[i] - (-1 + 2 * d.X.columns[0].data[i])) < 1e-12)
    }
  } finally { g.dispose() }
})

test('Weibull survival, independent follow-up, ordering, inverse and replay', async () => {
  const options = { scale: 4, shape: 1.4, censoring: [2, 8], endTime: 5 }
  const g = await SurvivalGenerator.create([.6, -.4], options)
  const uncensored = await SurvivalGenerator.create([.6, -.4], { scale: 4, shape: 1.4 })
  const replay = await SurvivalGenerator.fromRecipe(JSON.parse(JSON.stringify(g.recipe)))
  try {
    const d = g.sample(100, { seed: 13 }), chunk = g.sample(40, { seed: 13, offset: 60 })
    const u = uncensored.sample(100, { seed: 13 })
    assert.deepEqual(replay.sample(100, { seed: 13 }), d)
    assert.deepEqual(d.X, u.X)
    assert.deepEqual(d.truth.eventTime, u.y.time)
    assert.deepEqual(d.y.time.slice(60), chunk.y.time)
    assert(d.y.time.every((t, i) => t === Math.min(d.truth.eventTime[i], d.truth.censorTime[i], 5)))
    assert(d.y.event.every((e, i) => e === +(d.y.time[i] === d.truth.eventTime[i])))
    const x = [[0, 0], [1, 0]]
    const s = g.survival(x, [4, 0])
    assert.equal(s.cols, 2)
    assert.deepEqual(Array.from(s.data), [Math.exp(-1), 1, Math.exp(-Math.exp(.6)), 1])
    assert(Math.abs(g.quantiles(x, [1 - Math.exp(-1)]).data[0] - 4) < 1e-12)
    assert(Math.abs(g.hazard(x, [4]).data[0] - .35) < 1e-12)
    assert.equal(g.cumulativeHazard(x, [4]).data[0], 1)
    for (const bad of [[], [-1], [Infinity], Array(2)]) assert.throws(() => g.survival(x, bad), invalid)
    assert.throws(() => g.quantiles(x, [1]), invalid)
    assert.throws(() => g.survival([[0]], [1]), invalid)
    assert.throws(() => g.sample(2, { offset: 0xffffffff }), invalid)
  } finally { g.dispose(); replay.dispose(); uncensored.dispose() }
  assert.throws(() => g.sample(1), { code: 'ERR_DISPOSED' })
})

test('piecewise rates and invalid survival models', async () => {
  const g = await SurvivalGenerator.create([.7], { scale: 1 / .15, changeTime: 2, afterScale: 2, afterCoefficients: [-.7] })
  try {
    const h = g.cumulativeHazard([[1]], [1, 2, 3]).data
    assert(Math.abs(h[2] - (.3 * Math.exp(.7) + .5 * Math.exp(-.7))) < 1e-12)
    assert.equal(h[1], 2 * h[0])
    assert(Math.abs(g.quantiles([[1]], [1 - Math.exp(-h[2])]).data[0] - 3) < 1e-12)
  } finally { g.dispose() }
  for (const opts of [{ changeTime: 2 }, { censoring: [2, 1] }, { endTime: 0 }, { shape: 0 }, { scale: null }, { extra: 1 }]) {
    await assert.rejects(SurvivalGenerator.create([1], opts), invalid)
  }
  await assert.rejects(SurvivalGenerator.create(Array(3)), invalid)
})

test('targeted Gaussian overlap resolves to replayable equal clusters', async () => {
  const g = await ClusterGenerator.fromBayesError(.1, { nFeatures: 4 })
  try {
    const centers = g.recipe.params.centers
    assert(Math.abs(Math.hypot(...centers[0]) - 1.2815515655446004) < 1e-12)
    assert(centers[0].every((v, j) => v === -centers[1][j]))
    const replay = await ClusterGenerator.fromRecipe(g.recipe)
    try { assert.deepEqual(g.sample(32), replay.sample(32)) } finally { replay.dispose() }
  } finally { g.dispose() }
  for (const v of [0, -.2, .501, true, NaN]) await assert.rejects(ClusterGenerator.fromBayesError(v), invalid)
})

test('ranking keeps unequal queries intact across chunks and noise changes', async () => {
  const options = { thresholds: [-.2, .2], noise: 0 }
  const g = await RankingGenerator.create(options), noisy = await RankingGenerator.create({ ...options, noise: 1 })
  const again = await RankingGenerator.fromRecipe(g.recipe)
  try {
    const sizes = [1, 8, 3], d = g.sample(sizes), a = g.sample([8, 3], { offset: 1 })
    assert.deepEqual(d, again.sample(sizes))
    assert.deepEqual(d.X, noisy.sample(sizes).X)
    assert.deepEqual(d.truth.score, noisy.sample(sizes).truth.score)
    assert.deepEqual(d.X.data.slice(2), a.X.data)
    assert.deepEqual(d.groups.slice(1), a.groups)
    assert.deepEqual(d.y.slice(1), a.y)
    assert.deepEqual([...d.groups], [0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2])
    for (let i = 0; i < d.y.length; i++) {
      const q = d.X.data[i * 2], x = d.X.data[i * 2 + 1]
      assert.equal(d.truth.score[i], q > 0 ? x : -x)
      assert.equal(d.y[i], +(d.truth.score[i] > -.2) + +(d.truth.score[i] > .2))
    }
    for (const sizes of [[], [0], [2, 1.5], Array(3), [2 ** 30]]) assert.throws(() => g.sample(sizes), invalid)
    assert.throws(() => g.sample([1, 1], { offset: 0x7fffffff }), invalid)
  } finally { g.dispose(); again.dispose(); noisy.dispose() }
  for (const thresholds of [[], [1, 1], [2, 1], [Infinity], Array(32).fill(0)]) {
    await assert.rejects(RankingGenerator.create({ thresholds }), invalid)
  }
})
