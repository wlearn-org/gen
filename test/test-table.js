const { test } = require('node:test')
const assert = require('node:assert/strict')
const { TableGenerator, ClusterGenerator, contaminate } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
test('nominal category means are undefined, including interventions; ordinal means remain numeric', async () => {
  const g = await TableGenerator.create([
    { name: 'category', distribution: 'categorical', categories: ['a', 'b', 'c'] },
    { name: 'ordinal', distribution: 'ordinal', weights: [1, 1, 1] }
  ])
  try {
    for (const options of [{}, { interventions: { category: 2 } }]) {
      const d = g.sample(20, options)
      for (let i = 0; i < 20; i++) {
        assert(Number.isNaN(d.truth.structuralMean.data[2 * i]))
        assert.equal(d.truth.structuralMean.data[2 * i + 1], 1)
        assert(Number.isFinite(d.truth.values.data[2 * i]))
      }
    }
  } finally { g.dispose() }
})
test('table chunk replay, typed missing columns, interventions and immutable recipes', async () => {
  const columns = [{ name: 'x' }, { name: 'city', distribution: 'categorical', categories: ['東京', 'Paris', ''], missing: { mechanism: 'mar', driver: 'x', rate: .4 } }, { name: 'y', parents: { x: 2 }, scale: 0 }]
  const g = await TableGenerator.create(columns, { targets: ['y'] })
  try {
    columns[1].categories[0] = 'changed'
    const d = g.sample(501, { seed: 4294967295 })
    const a = g.sample(200, { seed: 4294967295 }), b = g.sample(301, { seed: 4294967295, offset: 200 })
    assert.deepEqual(d.truth.values.data, Float64Array.from([...a.truth.values.data, ...b.truth.values.data]))
    assert.equal(d.X.schema[1].dtype, 'utf8')
    for (let i = 0; i < 501; i++) {
      assert.equal(d.y[i], 2 * d.truth.values.data[i * 3])
      assert.equal(d.X.columns[1].data[i] === null, !!d.truth.missing[i * 3 + 1])
      assert.equal(!!(d.X.columns[1].validity[i >> 3] & (1 << (i & 7))), !d.truth.missing[i * 3 + 1])
    }
    assert(g.sample(10, { interventions: { x: 3 } }).y.every(v => v === 6))
    const replay = await TableGenerator.fromRecipe(g.recipe)
    try { assert.deepEqual(replay.sample(501, { seed: 4294967295 }).truth, d.truth) } finally { replay.dispose() }
    assert.throws(() => g.sample(2, { offset: 4294967295 }), { code: 'ERR_VALIDATION' })
    assert.throws(() => g.sample(2 ** 30), { code: 'ERR_VALIDATION' })
  } finally { g.dispose() }
  assert.throws(() => g.sample(2), { code: 'ERR_DISPOSED' })
})
test('table validates configuration and refuses invalid covariance or hidden MAR drivers', async () => {
  for (const columns of [
    [{ name: 'a', parents: { b: 1 } }, { name: 'b' }],
    [{ name: 'a', missing: { mechanism: 'mar', driver: 'a', rate: .1 } }],
    [{ name: 'a', distribution: 'categorical', categories: ['a', 'a'] }],
    [{ name: 'a', distribution: 'ordinal', weights: [0, 0] }],
    [{ name: 'a', scale: true }], [{ name: 'a', unexpected: 1 }]
  ]) await assert.rejects(TableGenerator.create(columns), { code: 'ERR_VALIDATION' })
  await assert.rejects(TableGenerator.create([{ name: 'a' }, { name: 'b' }], { correlation: [[1, 2], [2, 1]] }), { code: 'ERR_VALIDATION' })
  const g = await TableGenerator.create([{ name: 'a' }, { name: 'b' }], { correlation: [[1, -1], [-1, 1]] })
  try { const d = g.sample(200).truth.values.data; for (let i = 0; i < 200; i++) assert.equal(d[2 * i], -d[2 * i + 1]) } finally { g.dispose() }
})
test('cluster mixtures replay chunks and preserve degenerate line geometry', async () => {
  const g = await ClusterGenerator.create([[1, 2], [10, 20]], { weights: [0, 1], covariances: [[[0, 0], [0, 0]], [[0, 0], [0, 0]]], lines: [[0, 0], [2, 4]] })
  try {
    const d = g.sample(101, { seed: 12 })
    assert(d.y.every(v => v === 1))
    assert.deepEqual(d.X, d.truth.locations)
    for (let i = 0; i < 101; i++) assert.equal(d.X.data[2 * i + 1], 2 * d.X.data[2 * i])
    assert.deepEqual(g.sample(20, { seed: 12, offset: 81 }).X.data, d.X.data.slice(81 * 2))
    const replay = await ClusterGenerator.fromRecipe(g.recipe)
    try { assert.deepEqual(replay.sample(101, { seed: 12 }), d) } finally { replay.dispose() }
    assert.throws(() => g.sample(2 ** 30), { code: 'ERR_VALIDATION' })
  } finally { g.dispose() }
  assert.throws(() => g.sample(2), { code: 'ERR_DISPOSED' })
  await assert.rejects(ClusterGenerator.create([[0]], { weights: [0] }), { code: 'ERR_VALIDATION' })
})
test('all contamination modes report affected cells and leave input untouched', async () => {
  const X = Array.from({ length: 1001 }, (_, i) => [i, i])
  const original = JSON.stringify(X)
  for (const kind of ['global', 'local', 'dependency', 'cluster']) {
    const d = await contaminate(X, { kind, rate: .3, seed: 42 })
    assert.equal(JSON.stringify(X), original)
    const replay = await contaminate(X, { kind, rate: .3, seed: 42 })
    assert.deepEqual(replay, d)
    for (let i = 0; i < X.length; i++) {
      assert.equal(d.y[i], +(d.truth.affected[2 * i] || d.truth.affected[2 * i + 1]))
      for (let j = 0; j < 2; j++) if (!d.truth.affected[2 * i + j]) assert.equal(d.X.data[2 * i + j], X[i][j])
    }
  }
  assert.deepEqual((await contaminate(X, { rate: 0 })).X.data, Float64Array.from(X.flat()))
  await assert.rejects(contaminate([[NaN], [1]]), { code: 'ERR_VALIDATION' })
})

test('sparse arrays cannot stand in for dense inputs', async () => {
  const invalid = { code: 'ERR_VALIDATION' }
  await assert.rejects(ClusterGenerator.create([[1, ,]]), invalid)
  await assert.rejects(ClusterGenerator.create([[0]], { covariances: new Array(1) }), invalid)
  await assert.rejects(contaminate([[1, 2], [3, ,]]), invalid)
  await assert.rejects(TableGenerator.create(new Array(1)), invalid)
  await assert.rejects(TableGenerator.create([{ name: 'x' }, { name: 'y' }],
    { correlation: [[1, ,], [0, 1]] }), invalid)
})

test('a large unrelated variance cannot hide an invalid covariance block', async () => {
  for (const upper of [0, 2]) {
    const covariances = [[[1e16, 0, 0], [0, 1, upper], [0, 2, 1]]]
    await assert.rejects(ClusterGenerator.create([[0, 0, 0]], { covariances }), { code: 'ERR_VALIDATION' })
  }
})
