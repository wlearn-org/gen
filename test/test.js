const { test } = require('node:test')
const assert = require('node:assert/strict')
const { Generator, generators } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
for (const name of generators) {
  test(name + ' counts, seed zero, repeatability, recipe replay and ownership', async () => {
    const g = await Generator.create(name)
    const recipe = g.recipe
    const replay = await Generator.create(recipe.generator, recipe.params)
    try {
      for (const n of [1, 2, 3, 199, 200, 201, 1000]) {
        const a = g.sample(n)
        assert.equal(a.X.rows, n)
        assert.equal(a.X.data.length, n * a.X.cols)
        assert.equal(a.y.length, n)
        assert.ok(a.X.data.every(Number.isFinite))
        assert.deepEqual(a, replay.sample(n, { seed: 0 }))
        assert.notDeepEqual(a.X.data, g.sample(n, { seed: 1 }).X.data)
      }
      const a = g.sample(3)
      g.dispose()
      assert.equal(a.y.length, 3)
      assert.throws(() => g.sample(1), { code: 'ERR_DISPOSED' })
    } finally { g.dispose(); replay.dispose() }
  })
}
test('validation and memory bounds', async () => {
  for (const params of [{ seed: -1 }, { seed: true }, { noise: NaN }, { nFeatures: 0 }, { nInformative: 11 }, { foo: 1 }, { correlation: 1 }]) {
    await assert.rejects(Generator.create('regression', params), { code: 'ERR_VALIDATION' })
  }
  await assert.rejects(Generator.create('unknown'), { code: 'ERR_VALIDATION' })
  const g = await Generator.create('moons')
  try {
    for (const n of [0, -1, true, 1.1, 0x7fffffff]) assert.throws(() => g.sample(n), { code: 'ERR_VALIDATION' })
    assert.throws(() => g.sample(1, { seed: -1 }), { code: 'ERR_VALIDATION' })
    assert.throws(() => g.sample(1, { extra: 1 }), { code: 'ERR_VALIDATION' })
  } finally { g.dispose() }
})
test('process coefficients and logistic probabilities', async () => {
  const g = await Generator.create('classification', { nFeatures: 3, nInformative: 2, nClasses: 4, seed: 9 })
  try {
    const beta = g.parameters
    const d = g.sample(100)
    assert.deepEqual(g.parameters, beta)
    for (let i = 0; i < 100; i++) {
      const logits = Array.from({ length: 4 }, (_, c) => Array.from({ length: 3 }, (_, j) => beta[c * 3 + j] * d.X.data[i * 3 + j]).reduce((a, b) => a + b, 0))
      const exps = logits.map(v => Math.exp(v - Math.max(...logits)))
      const sum = exps.reduce((a, b) => a + b, 0)
      for (let c = 0; c < 4; c++) assert.ok(Math.abs(d.truth.probabilities.data[i * 4 + c] - exps[c] / sum) < 1e-14)
    }
  } finally { g.dispose() }
})
test('irrelevant options are rejected rather than silently ignored', async () => {
  for (const [name, params] of [['moons', { cycles: 3 }], ['regression', { clusterStd: 3 }], ['peak', { separation: 4 }], ['xor', { nInformative: 2 }], ['regression', { nClasses: 3 }]]) {
    await assert.rejects(Generator.create(name, params), { code: 'ERR_VALIDATION' })
  }
  const g = await Generator.create('moons')
  try { assert.throws(() => g.sample(1, { seed: null }), { code: 'ERR_VALIDATION' }) } finally { g.dispose() }
})
test('versioned recipe import', async () => {
  const g = await Generator.create('blobs', { seed: 42 })
  const replay = await Generator.fromRecipe(JSON.parse(JSON.stringify(g.recipe)))
  try { assert.deepEqual(replay.sample(200), g.sample(200)) } finally { replay.dispose(); g.dispose() }
  await assert.rejects(Generator.fromRecipe({ version: 2 }), { code: 'ERR_VALIDATION' })
})
test('recipe import requires all top-level fields', async () => {
  await assert.rejects(Generator.fromRecipe({ version: 1, generator: 'moons' }), { code: 'ERR_VALIDATION' })
})
test('immutable version1 replay fixtures', async () => {
  const fixture = require('./fixtures-v1.json')
  assert.equal(fixture.recipeVersion, 1)
  for (const { name, seed, X, y } of fixture.cases) {
    const g = await Generator.create(name)
    try {
      const actual = g.sample(y.length, { seed })
      const close = (a, b) => assert.ok(Math.abs(a - b) <= 1e-12 + 1e-12 * Math.abs(b))
      X.flat().forEach((v, i) => close(actual.X.data[i], v))
      y.forEach((v, i) => close(actual.y[i], v))
    } finally { g.dispose() }
  }
})
test('version2 regression truth, quantiles, replay and ownership', async () => {
  const g = await Generator.create('regression', { nFeatures: 3, nInformative: 2, noise: 2, noiseSlope: 0.5, intercept: 7, interaction: 3 })
  const replay = await Generator.fromRecipe(JSON.parse(JSON.stringify(g.recipe)))
  try {
    assert.equal(g.recipe.version, 2)
    const X = [[0, 0, 0], [1, 2, 3], [-2, 1, 4]]
    const beta = g.parameters
    const expected = X.map(x => x.reduce((s, v, j) => s + v * beta[j], 0) + 7 + 3 * x[0] * x[1])
    assert.deepEqual(Array.from(g.mean(X)), expected)
    assert.deepEqual(Array.from(g.noiseScale(X)), [2, 3, 4])
    const q = g.quantiles(X, [0.025, 0.5, 0.975])
    for (let i = 0; i < 3; i++) {
      assert.ok(Math.abs(q.data[i * 3] - (expected[i] - (i + 2) * 1.959963984540054)) < 1e-12)
      assert.equal(q.data[i * 3 + 1], expected[i])
    }
    assert.deepEqual(g.sample(200), replay.sample(200))
    g.dispose()
    assert.ok(q.data.every(Number.isFinite))
    assert.throws(() => g.mean(X), { code: 'ERR_DISPOSED' })
  } finally { g.dispose(); replay.dispose() }
})
test('IID mixtures copy priors and expose conditional probabilities', async () => {
  const weights = [7, 2, 1]
  const g = await Generator.create('blobs', { sampling: 'iid', classWeights: weights, separation: 0 })
  weights[0] = 0
  try {
    const recipe = g.recipe
    recipe.params.classWeights[0] = 0
    assert.deepEqual(g.recipe.params.classWeights, [7, 2, 1])
    const d = g.sample(10000, { seed: 9 })
    const p = g.probabilities(d.X)
    assert.deepEqual(p, d.truth.probabilities)
    for (let c = 0; c < 3; c++) {
      const prior = [0.7, 0.2, 0.1][c]
      assert.ok(Math.abs(p.data[c] - prior) < 1e-14)
      assert.ok(Math.abs(d.y.filter(y => y === c).length / d.y.length - prior) < 0.02)
    }
  } finally { g.dispose() }
})
test('truth validation, unsupported queries and recipe versions', async () => {
  const g = await Generator.create('regression')
  try {
    for (const X of [[], [[1]], [[...Array(10).fill(NaN)]], [[...Array(10).fill('1')]], { rows: 1, cols: 10, data: new Float64Array(9) }]) {
      assert.throws(() => g.mean(X), { code: 'ERR_VALIDATION' })
    }
    for (const levels of [[], [0], [1], [NaN], [true], '0.5', null]) assert.throws(() => g.quantiles([Array(10).fill(0)], levels), { code: 'ERR_VALIDATION' })
    await assert.rejects(Generator.fromRecipe({ ...g.recipe, params: { noiseSlope: 1 } }), { code: 'ERR_VALIDATION' })
  } finally { g.dispose() }
  const moon = await Generator.create('moons', { noise: 1 })
  try { assert.throws(() => moon.probabilities([[0, 0]]), /not supported/) } finally { moon.dispose() }
  for (const classWeights of [3, 'abc', [], [1, 1], [0, 0, 0], [1, -1, 1], [true, 1, 1]]) {
    await assert.rejects(Generator.create('blobs', { sampling: 'iid', classWeights }), { code: 'ERR_VALIDATION' })
  }
})
for (const noiseDistribution of ['laplace', 'logistic']) {
  test(noiseDistribution + ' quantile formula and independent noise stream', async () => {
    const g = await Generator.create('regression', { noiseDistribution, noise: 2 })
    const clean = await Generator.create('regression')
    try {
      const q = g.quantiles([Array(10).fill(0)], [0.1, 0.9])
      const lower = noiseDistribution === 'laplace' ? 2 * Math.log(0.2) / Math.sqrt(2) : 2 * Math.log(1 / 9) * Math.sqrt(3) / Math.PI
      assert.ok(Math.abs(q.data[0] - lower) < 1e-14)
      assert.ok(Math.abs(q.data[1] + lower) < 1e-14)
      assert.deepEqual(g.sample(100).X, clean.sample(100).X)
    } finally { g.dispose(); clean.dispose() }
  })
}

test('Node ES modules expose the same named API as CommonJS', async () => {
  const entry = require.resolve(process.env.WLEARN_GEN_PACKAGE || '../js')
  const esm = await import(require('node:url').pathToFileURL(entry).href)
  for (const [name, value] of Object.entries(require(entry))) assert.equal(esm[name], value, name)
})

test('truth queries reject missing rows and coordinates', async () => {
  const g = await Generator.create('regression', { nFeatures: 2, nInformative: 2 })
  try {
    assert.throws(() => g.mean([[1, ,]]), { code: 'ERR_VALIDATION' })
    assert.throws(() => g.mean(new Array(1)), { code: 'ERR_VALIDATION' })
  } finally { g.dispose() }
})
