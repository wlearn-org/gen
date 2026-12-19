const { test } = require('node:test')
const assert = require('node:assert/strict')
const api = require(process.env.WLEARN_GEN_PACKAGE || '../js')
const { TableGenerator, SeriesGenerator } = api
const invalid = { code: 'ERR_VALIDATION' }

test('stable column streams preserve values and masks when independent columns move', async () => {
  const x = { name: 'x', stream: 7, missing: { mechanism: 'mcar', rate: .4 } }
  const z = { name: 'z', stream: 0xffffffff }
  const a = await TableGenerator.create([x])
  const b = await TableGenerator.create([z, x], { features: ['x'] })
  const replay = await TableGenerator.fromRecipe(b.recipe)
  try {
    assert.equal(a.recipe.version, 5)
    assert.deepEqual(a.sample(256, { seed: 7 }).X, b.sample(256, { seed: 7 }).X)
    assert.deepEqual(replay.sample(30), b.sample(30))
    assert.throws(() => TableGenerator.fromRecipe({ ...b.recipe, version: 4 }), invalid)
  } finally { a.dispose(); b.dispose(); replay.dispose() }
  for (const stream of [7, -1, 0x100000000, .5, null, undefined]) {
    await assert.rejects(TableGenerator.create([x, { name: 'z', stream }]), invalid)
  }
})

test('forecasting catalog includes thirteen replayable processes', async () => {
  const entries = Object.entries(api.catalog()).filter(([, entry]) => entry.generator === 'series')
  assert.equal(entries.length, 13)
  for (const [name, entry] of entries) {
    const g = await SeriesGenerator.preset(name)
    const replay = await SeriesGenerator.fromRecipe(JSON.parse(JSON.stringify(g.recipe)))
    try {
      const d = g.sample(entry.sample)
      assert.deepEqual(replay.sample(entry.sample), d)
      assert.equal(d.inputs.history.series[0].y.length, entry.sample.history)
      assert.equal(d.truth.mean.length, entry.sample.horizon * g.recipe.params.series.length)
    } finally { g.dispose(); replay.dispose() }
  }
})

test('local trend separates future shocks from origin forecasts and measurement faults', async () => {
  const opts = { series: ['a', 'b'], trend: { level: 8, slope: .2, slopeSd: .5 }, residual: { sd: 0 } }
  const g = await SeriesGenerator.create(opts)
  const moved = await SeriesGenerator.create({ ...opts, series: ['b', 'a'],
    faults: [{ kind: 'bias', at: 7, duration: 5, effect: 10, seriesId: 'a' }] })
  const settings = { history: 9, horizon: 5, seed: 70 }
  try {
    assert.equal(g.recipe.version, 9)
    assert.equal(g.recipe.params.trend.levelSd, 0)
    await assert.rejects(SeriesGenerator.fromRecipe({ ...g.recipe, version: 6 }), invalid)
    const { inputs, truth: t } = g.sample(settings)
    assert.equal(t.conditioning, 'latent')
    assert.deepEqual(t.trendLevel, t.signal)
    assert.deepEqual(t.trendLevel, t.clean)
    assert.equal(t.trendLevel[0], 8)
    assert.equal(t.variance[0], 0)
    assert.equal(t.variance[4], 7.5)
    assert.equal(t.aggregate.variance[4], 15)
    assert.ok(Math.abs(t.mean[4] - t.trendLevel[8] - 5 * t.trendSlope[8]) < 1e-12)
    assert.ok(!('trendSlope' in inputs.history.series[0]))
    const u = moved.sample({ ...settings, history: 5, offset: 4 }).truth
    for (const key of ['clean', 'trendLevel', 'trendSlope']) assert.deepEqual(u[key].slice(10), t[key].slice(4, 14))
    assert.deepEqual(u.mean.slice(5), t.mean.slice(0, 5))
    assert.deepEqual(u.faultIntervals, [{ index: 0, kind: 'bias', start: 7, end: 12, seriesId: 'a' }])
    assert.equal(u.bias[13], 1)
  } finally { g.dispose(); moved.dispose() }
  for (const bad of [{ levelSd: -1 }, { slopeSd: NaN }, { slopeSd: true }, { levelSd: undefined }]) {
    await assert.rejects(SeriesGenerator.create({ trend: bad }), invalid)
  }
  await assert.rejects(SeriesGenerator.create({ demand: {}, trend: { slopeSd: 1 } }), invalid)
})

test('time, pair and subject offsets preserve complete units', async () => {
  for (const [factory, params, count, tail, width] of [
    [api.DriftGenerator, { position: 2, width: 0 }, 5, 3, 1],
    [api.SequenceGenerator, { length: 16, channels: 2 }, 5, 3, 32],
    [api.GroupedGenerator, { slopeSd: .8 }, [1, 3, 2, 4], [2, 4], 1]
  ]) {
    const g = await factory.create(params)
    const replay = await factory.fromRecipe(g.recipe)
    try {
      const a = g.sample(count, { seed: 3 }), b = replay.sample(tail, { seed: 3, offset: 2 })
      assert.deepEqual(a.X.data.slice(-b.y.length * width), b.X.data)
      assert.deepEqual(a.y.slice(-b.y.length), b.y)
      if (a.groups) assert.deepEqual(a.groups.slice(-b.groups.length), b.groups)
    } finally { g.dispose(); replay.dispose() }
    assert.throws(() => g.sample(count), { code: 'ERR_DISPOSED' })
  }
})

test('series IDs, observation faults, schedule visibility and suffixes are independent', async () => {
  const events = [
    { kind: 'pulse', at: 1, duration: 2, every: 4, effect: 3, knownFuture: true },
    { kind: 'step', at: 7, effect: 55 }
  ]
  const options = { series: ['a', '東京'], residual: { phi: .7, common: .2 }, events }
  const g = await SeriesGenerator.create(options)
  const moved = await SeriesGenerator.create({ ...options, series: ['東京', 'b', 'a'],
    faults: [{ kind: 'gap', at: 4, duration: 2 }, { kind: 'spike', at: 1, effect: 7 }] })
  const a = g.sample({ history: 6, horizon: 4, seed: 7 })
  const b = moved.sample({ history: 6, horizon: 6, seed: 7 })
  const c = g.sample({ history: 3, horizon: 4, seed: 7, offset: 3 })
  assert.deepEqual(a.truth.clean.slice(0, 10), b.truth.clean.slice(24, 34))
  assert.deepEqual(a.truth.clean.slice(10), b.truth.clean.slice(0, 10))
  assert.deepEqual(c.truth.clean.slice(0, 7), a.truth.clean.slice(3, 10))
  assert.deepEqual(c.truth.mean, a.truth.mean)
  assert.deepEqual(c.truth.quantiles, a.truth.quantiles)
  assert.deepEqual(Array.from(a.inputs.Xfuture.data), [1, 0, 0, 1, 1, 0, 0, 1])
  assert.equal(a.truth.conditioning, 'latent')
  const history = a.inputs.history.series[0]
  assert.deepEqual(history.knownFuture, [true])
  assert.equal(history.y.buffer.byteLength, 6 * 8)
  assert.equal(history.X.data.buffer.byteLength, 6 * 8)
  assert.ok(Number.isNaN(b.inputs.history.series[0].y[4]))
  assert.equal(b.truth.observed[1], b.truth.clean[1] + 7)
  history.y[0] = NaN
  assert.ok(Number.isFinite(a.truth.observed[0]))
  events[0].effect = 99
  assert.equal(g.recipe.params.events[0].effect, 3)
  g.dispose()
  moved.dispose()
  assert.throws(() => g.sample({ history: 1, horizon: 1 }), { code: 'ERR_DISPOSED' })
})

test('shuffled signal, multioutput and multilabel presets use existing table operations', async () => {
  const catalog = api.catalog()
  catalog.proxies.params.targets[0] = 'x'
  for (const name of ['proxies', 'multioutput', 'multilabel']) {
    const g = await TableGenerator.preset(name)
    try {
      const d = g.sample(50)
      if (name === 'proxies') {
        assert.deepEqual(d.X.columns[1], d.X.columns[4])
        assert.equal(d.X.schema[0].name, 'irrelevant')
      } else {
        assert.equal(d.y.cols, 2)
        if (name === 'multilabel') assert.ok(d.y.data.every(v => v === 0 || v === 1))
      }
    } finally { g.dispose() }
  }
})

test('new generators reject unsupported combinations, sparse inputs and oversized draws', async () => {
  for (const opts of [null, { series: Array(1) }, { series: ['a', 'a'] }, { series: [''] }, { series: ['\ud800'] },
    { cycles: Array(1) }, { cycles: [{ period: 0, amplitude: 2 }] }, { trend: { typo: true } },
    { residual: { phi: -1 } }, { residual: { sd: -1 } }, { residual: { common: 1.1 } },
    { demand: { persistence: 2 } }, { demand: {}, trend: {} }, { demand: { meanSize: .5 } },
    { events: [{ kind: 'pulse', at: 2, duration: 4, every: 3, effect: 1 }] },
    { events: [{ kind: 'step', at: 2, knownFuture: 1, effect: 1 }] },
    { faults: [{ kind: 'gap', at: -1, duration: 1 }] }, { faults: [{ kind: 'spike', at: 3 }] }]) {
    await assert.rejects(SeriesGenerator.create(opts), invalid)
  }
  await assert.rejects(SeriesGenerator.preset('toString'), invalid)
  await assert.rejects(SeriesGenerator.fromRecipe({ version: 4, generator: 'series', params: {} }), invalid)
  await assert.rejects(api.DriftGenerator.create({ width: NaN }), invalid)
  await assert.rejects(api.SequenceGenerator.create({ channels: 1, channel: 1 }), invalid)
  await assert.rejects(api.GroupedGenerator.create({ slopeSd: -1 }), invalid)
  const g = await SeriesGenerator.preset('panel')
  for (const opts of [{ history: 0 }, { horizon: Infinity }, { levels: [0] }, { levels: Array(2) },
    { levels: [1] }, { offset: 2 ** 32 }, { horizon: 1000000 }, { seed: -1 }]) {
    assert.throws(() => g.sample({ history: 2, horizon: 2, ...opts }), invalid)
  }
  g.dispose()
})

test('catalog identifies each dense generator without changing the legacy list', () => {
  const dense = Object.entries(api.catalog()).filter(([, d]) => d.generator === 'dense')
  assert.deepEqual(dense.map(([name]) => name), api.generators)
})

test('named faults are clipped to absolute time and keep the clean panel intact', async () => {
  const faults = [
    { kind: 'gap', at: 0, duration: 2 },
    { kind: 'bias', seriesId: '東京', at: 1, duration: 6, effect: 3 },
    { kind: 'spike', seriesId: '東京', at: 4, effect: -1 },
    { kind: 'gap', seriesId: '東京', at: 3, duration: 1 },
    { kind: 'bias', at: 6, duration: 10, effect: 2 },
    { kind: 'spike', at: 8, effect: 9 }
  ]
  const options = { series: ['a', '東京'], residual: { sd: 0 } }
  const draw = { history: 3, horizon: 3, offset: 2, seed: 2 }
  const base = await SeriesGenerator.create(options)
  const g = await SeriesGenerator.create({ ...options, faults })
  const moved = await SeriesGenerator.create({ ...options, faults, series: ['東京', 'a'] })
  const replay = await SeriesGenerator.fromRecipe(JSON.parse(JSON.stringify(g.recipe)))
  try {
    assert.equal(g.recipe.version, 7)
    await assert.rejects(SeriesGenerator.fromRecipe({ ...g.recipe, version: 6 }), invalid)
    const d = g.sample(draw)
    assert.deepEqual(d, replay.sample(draw))
    const { truth: t } = d
    assert.deepEqual(Array.from(t.observed), [0, 0, 0, 0, 2, 2, 3, NaN, 2, 3, 5, 2])
    assert.deepEqual(Array.from(t.bias), [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    assert.deepEqual(t.faultIntervals, [
      { index: 1, kind: 'bias', seriesId: '東京', start: 2, end: 7 },
      { index: 2, kind: 'spike', seriesId: '東京', start: 4, end: 5 },
      { index: 3, kind: 'gap', seriesId: '東京', start: 3, end: 4 },
      { index: 4, kind: 'bias', start: 6, end: 8 }
    ])
    assert.equal(t.conditioning, 'latent')
    const clean = base.sample(draw).truth
    for (const key of ['clean', 'signal', 'mean', 'outcomes', 'quantiles', 'variance', 'aggregate']) {
      assert.deepEqual(t[key], clean[key])
    }
    const reversed = moved.sample(draw).truth
    const full = g.sample({ ...draw, offset: 0, history: 5 }).truth
    for (const key of ['clean', 'observed', 'missing', 'spike', 'bias']) {
      assert.deepEqual(t[key].slice(6), reversed[key].slice(0, 6))
      assert.deepEqual(t[key].slice(6), full[key].slice(10))
    }
    assert.deepEqual(d.inputs.history.series[1].y, t.observed.slice(6, 9))
    assert.equal(d.inputs.history.series[1].y.buffer.byteLength, 24)
    assert.equal('faultIntervals' in d.inputs, false)
  } finally { g.dispose(); base.dispose(); moved.dispose(); replay.dispose() }
})

test('fault selectors and bias parameters reject ambiguous recipes', async () => {
  const bias = { kind: 'bias', at: 1, duration: 2, effect: -1 }
  for (const f of [
    ...[null, undefined, '', 0, 'absent', ['y']].map(seriesId => ({ ...bias, seriesId })),
    { ...bias, duration: 0 }, { ...bias, duration: 1.5 }, { ...bias, effect: Infinity },
    { kind: 'bias', at: 1, effect: 2 }, { kind: 'bias', at: 1, duration: 2 },
    { kind: 'spike', at: 1, seriesId: 'absent', effect: 10 }
  ]) await assert.rejects(SeriesGenerator.create({ faults: [f] }), invalid)
  await assert.rejects(SeriesGenerator.create({ events: [{ kind: 'step', at: 0, effect: 1, seriesId: 'y' }] }), invalid)
})

test('all drift mechanisms replay arbitrary chunks with the same schedule', async () => {
  const options = { position: 4, width: 0, period: 7 }
  for (const kind of ['threshold', 'regression', 'covariate']) {
    const g = await api.DriftGenerator.create({ ...options, kind })
    const replay = await api.DriftGenerator.fromRecipe(JSON.parse(JSON.stringify(g.recipe)))
    try {
      assert.equal(g.recipe.version, 8)
      await assert.rejects(api.DriftGenerator.fromRecipe({ ...g.recipe, version: 5 }), invalid)
      const a = g.sample(50, { seed: 7 }), b = replay.sample(37, { seed: 7, offset: 13 })
      assert.equal(a.X.cols, kind === 'threshold' ? 3 : 1)
      assert.deepEqual(a.X.data.slice(13 * a.X.cols), b.X.data)
      assert.deepEqual(a.y.slice(13), b.y)
      for (const key of Object.keys(a.truth)) assert.deepEqual(a.truth[key].slice(13), b.truth[key])
      assert.deepEqual([...a.truth.mix.slice(3, 12)], [0, 1, 1, 1, 1, 1, 1, 1, 0])
      assert.ok(kind === 'regression' ? a.y instanceof Float64Array : a.y instanceof Int32Array)
      assert.equal(g.sample(1, { offset: 0xffffffff }).y.length, 1)
      assert.throws(() => g.sample(2, { offset: 0xffffffff }), invalid)
    } finally { g.dispose(); replay.dispose() }
  }
})

test('longitudinal samples preserve groups, assignments and visits across draws', async () => {
  const g = await api.LongitudinalGenerator.create({ visits: 3, missing: .1, dropout: .2, heterogeneity: .5 })
  const replay = await api.LongitudinalGenerator.fromRecipe(JSON.parse(JSON.stringify(g.recipe)))
  try {
    const draw = g.sample([4, 2, 5], { seed: 73 })
    const part = replay.sample(Int32Array.of(2, 5), { seed: 73, offset: 1 })
    assert.deepEqual(draw.X.data.slice(24), part.X.data)
    for (const key of ['groups', 'subjects', 'treatment', 'y']) {
      assert.deepEqual(draw[key].slice(12), part[key])
    }
    for (const key of Object.keys(draw.truth)) assert.deepEqual(draw.truth[key].slice(12), part.truth[key])
    assert.equal(new Set(draw.subjects).size, 11)
    assert.equal(draw.X.cols, 2)
    assert.ok(draw.truth.missing instanceof Uint8Array)
    assert.ok(draw.y.every((y, i) => draw.truth.missing[i] ? Number.isNaN(y)
      : y === (draw.treatment[i] ? draw.truth.y1[i] : draw.truth.y0[i])))
    assert.equal(draw.treatment[0] + draw.treatment[12], 1)
    assert.ok(draw.treatment.slice(0, 12).every(v => v === draw.treatment[0]))
    const last = g.sample([2], { offset: 0x7fffffff })
    assert.ok(last.subjects.every(Number.isSafeInteger))
    assert.equal(last.subjects[3] - last.subjects[0], 1)
    assert.throws(() => g.sample([1, 1], { offset: 0x7fffffff }), invalid)
    assert.throws(() => g.sample([1000000]), invalid)
    assert.throws(() => g.sample([1,, 2]), invalid)
    await assert.rejects(api.LongitudinalGenerator.fromRecipe({ ...g.recipe, version: 5 }), invalid)
    for await (const { data, value } of api.sweep(g, 'dropout', [0, 1], { sample: [4, 2, 5], seeds: [73] })) {
      assert.deepEqual(draw.truth.y0, data.truth.y0)
      assert.ok(data.truth.dropped.every((v, i) => v === +(value && i % 3 !== 0)))
    }
  } finally { g.dispose(); replay.dispose() }
  assert.throws(() => g.sample([1]), { code: 'ERR_DISPOSED' })
})

test('drift and longitudinal reject irrelevant fields and impossible designs', async () => {
  for (const options of [{ kind: null }, { kind: 'bad' }, { kind: 'regression', flip: 0 },
    { kind: 'covariate', shift: true }, { kind: 'threshold', slope: 3 }, { nextSlope: 2 },
    { kind: 'threshold', nextThreshold: 21 }, { kind: 'regression', noise: -1 }]) {
    await assert.rejects(api.DriftGenerator.create(options), invalid)
  }
  for (const options of [{ assignment: 0 }, { assignment: 'row' }, { visits: 1.5 },
    { visits: 0 }, { visits: 2 ** 22 }, { subjectSd: -1 }, { missing: 2 }, { dropout: -.1 }]) {
    await assert.rejects(api.LongitudinalGenerator.create(options), invalid)
  }
})
