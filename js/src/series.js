const { engine, invalid, fields, plain, arrayOf, finiteMatrix, uint32, active, buffers, matrix, vector, clone, replay } = require('./runtime.js')
const { preset, components } = require('./catalog.js')

function streamId(name) {
  if (typeof name !== 'string' || !name.length || name.length > 256 || /[\uD800-\uDFFF]/u.test(name)) throw invalid('Invalid series name')
  // FNV-1a on UTF-8. C rejects collisions inside a panel.
  const bytes = new TextEncoder().encode(name)
  if (bytes.length > 256) throw invalid('Series name exceeds 256 bytes')
  let id = 2166136261
  for (const byte of bytes) id = Math.imul(id ^ byte, 16777619)
  return id >>> 0
}

// Shared catalog keys specify defaults. Null denotes a required number.
// Numeric bounds and compatibility of individual values are checked in C.
function component(name, value) {
  const defaults = components[name]
  fields(value, Object.keys(defaults), name)
  const result = { ...defaults, ...value }
  for (const [k, v] of Object.entries(result)) {
    if (k === 'kind' ? v !== defaults.kind : k === 'knownFuture' ? typeof v !== 'boolean' : !Number.isFinite(v)) {
      throw invalid('Invalid ' + name + '.' + k)
    }
  }
  return result
}
const faultKinds = ['spike', 'gap', 'bias']

function parts(items, limit, kinds, series) {
  if (!Array.isArray(items) || items.length > limit || !arrayOf(items, plain)) throw invalid('Invalid series components')
  return items.map(({ kind, ...options }) => {
    if (!kinds.includes(kind)) throw invalid('Unknown series component')
    if (series && Object.hasOwn(options, 'seriesId')) {
      const { seriesId, ...rest } = options
      if (!series.includes(seriesId)) throw invalid('Unknown fault seriesId')
      return { kind, seriesId, ...component(kind, rest) }
    }
    return { kind, ...component(kind, options) }
  })
}
function localTrend(trend) {
  return plain(trend) && (Object.hasOwn(trend, 'levelSd') || Object.hasOwn(trend, 'slopeSd'))
}

function extended(o) {
  return plain(o) && (localTrend(o.trend) || Object.hasOwn(o, 'link') || Object.hasOwn(o, 'volatility') ||
    ['arma', 'var'].includes(o.residual?.kind) || (plain(o.demand) && Object.hasOwn(o.demand, 'hazards')))
}

function extendedFaults(faults) {
  return Array.isArray(faults) && faults.some(f => plain(f) && (f.kind === 'bias' || Object.hasOwn(f, 'seriesId')))
}

function version(params) {
  if (localTrend(params?.trend)) return 9
  if (extendedFaults(params?.faults)) return 7
  return extended(params) ? 6 : 5
}

function residualParams(r, k) {
  if (r?.kind === 'var') {
    const { lag, ...params } = r
    if (!plain(r) || k > 16 || !finiteMatrix(lag, k, k)) throw invalid('Expected a square lag matrix with up to 16 series')
    return { ...component('var', params), lag: lag.map(row => row.slice()) }
  }
  return component(r?.kind === 'arma' ? 'arma' : 'residual', r)
}

function config(options) {
  const count = Object.hasOwn(options, 'demand')
  fields(options, count ? ['series', 'demand', 'faults'] : ['series', 'trend', 'cycles', 'residual', 'events', 'faults', 'volatility', 'link'])
  const { series = ['y'], cycles = [], events = [], faults = [], trend = {}, residual = {} } = options
  if (!Array.isArray(series) || !series.length || series.length > 256) throw invalid('Expected 1..256 series')
  const ids = Array.from(series, streamId)
  const params = { series: series.slice(), faults: parts(faults, 32, faultKinds, series) }
  const packed = [+count]
  const dynamics = extended(options)
  if (count) {
    if (dynamics) {
      const { hazards, ...rest } = options.demand
      params.demand = { ...component('renewal', rest), hazards: vector(hazards, 64, 'hazards') }
      packed.push(0, 0, 0, 0, 0, 0, params.demand.meanSize, 0)
    } else {
      const d = params.demand = component('demand', options.demand)
      packed.push(0, 0, 0, 0, 0, d.probability, d.meanSize, d.persistence)
    }
  } else {
    const t = params.trend = component(localTrend(trend) ? 'localTrend' : 'trend', trend)
    const r = params.residual = residualParams(residual, ids.length)
    if (dynamics) {
      const { link = 'identity', volatility = [] } = options
      if (!['identity', 'log'].includes(link) || !Array.isArray(volatility) || volatility.length > 32) throw invalid('Invalid link or volatility')
      params.link = link
      params.volatility = Array.from(volatility, v => component('volatility', v))
    }
    if (!Array.isArray(cycles) || cycles.length > 16) throw invalid('Invalid cycles')
    params.cycles = Array.from(cycles, c => component('cycle', c))
    params.events = parts(events, 32, ['step', 'hinge', 'pulse'])
    packed.push(t.level, t.slope, r.phi ?? 0, r.sd, r.common, 0, 1, 0)
  }
  packed.push(ids.length, cycles.length, events.length, faults.length, ...ids)
  for (const c of params.cycles ?? []) packed.push(c.period, c.amplitude, c.phase)
  for (const e of params.events ?? []) packed.push(['step', 'hinge', 'pulse'].indexOf(e.kind), e.at, e.duration ?? 1, e.every ?? 0, e.effect, +e.knownFuture)
  for (const f of params.faults) {
    const target = Object.hasOwn(f, 'seriesId')
    packed.push(faultKinds.indexOf(f.kind) + (target ? faultKinds.length : 0), f.at, f.duration ?? 1, f.effect ?? 0)
    if (target) packed.push(ids[series.indexOf(f.seriesId)])
  }
  if (dynamics) {
    const { residual: r, volatility = [] } = params
    const hazards = params.demand?.hazards ?? []
    packed.push(['ar1', 'arma', 'var'].indexOf(r?.kind ?? 'ar1'), r?.theta ?? 0,
      +(params.link === 'log'), volatility.length, hazards.length)
    for (const v of volatility) packed.push(v.at, v.sd)
    packed.push(...hazards, ...(r?.lag?.flat() ?? []))
    if (localTrend(params.trend)) packed.push(params.trend.levelSd, params.trend.slopeSd)
  }
  return { params, packed }
}

function unpack(m, batch, params, meta) {
  const { series, events = [], demand } = params
  const { history, horizon, offset, levels } = meta
  const k = series.length, n = history + horizon, known = events.filter(e => e.knownFuture).length
  // Field IDs come from wg_series_field. Never infer native byte offsets.
  const read = (field, length, mask = false) => {
    const ptr = m._wg_series_data(batch, field, length)
    if (!ptr) throw invalid(m.UTF8ToString(m._wg_error()))
    const view = m.HEAPF64.subarray(ptr / 8, ptr / 8 + length)
    return mask ? Uint8Array.from(view) : view.slice()
  }
  const observed = read(1, k * n)
  const schedule = known ? read(5, n * known) : null
  const records = series.map((seriesId, s) => ({
    seriesId, time: Float64Array.from({ length: history }, (_, t) => t + offset),
    y: observed.slice(s * n, s * n + history),
    ...(known ? { X: matrix(schedule.slice(0, history * known), history, known), knownFuture: Array(known).fill(true) } : {})
  }))
  const inputs = { history: { series: records } }
  if (known) {
    const future = new Float64Array(k * horizon * known)
    for (let s = 0; s < k; s++) future.set(schedule.subarray(history * known), s * horizon * known)
    inputs.Xfuture = matrix(future, k * horizon, known)
  }
  const forecast = (first, rows) => ({
    outcomes: read(first, rows), mean: read(first + 1, rows), variance: read(first + 2, rows),
    quantiles: matrix(read(first + 3, rows * levels.length), rows, levels.length)
  })
  const truth = {
    clean: read(0, k * n), observed, signal: read(2, k * n),
    missing: read(3, k * n, true), spike: read(4, k * n, true), ...forecast(6, k * horizon)
  }
  if (demand) truth.arrivalProbability = read(14, k * horizon)
  else if (params.link !== 'log') truth.aggregate = forecast(10, horizon)
  if (params.residual?.lag) truth.residualCovariance = read(15, horizon * k * k)
  if (localTrend(params.trend)) {
    truth.trendLevel = read(19, k * n)
    truth.trendSlope = read(20, k * n)
  }
  if (extendedFaults(params.faults)) {
    truth.bias = read(16, k * n, true)
    const ticks = read(17, 2 * params.faults.length)
    truth.faultIntervals = []
    params.faults.forEach(({ kind, seriesId }, index) => {
      const start = ticks[2 * index], end = ticks[2 * index + 1]
      if (start < end) truth.faultIntervals.push({ index, kind, start, end, ...(seriesId ? { seriesId } : {}) })
    })
  }
  truth.conditioning = read(18, 1)[0] ? 'latent' : 'history'
  return { inputs, truth, metadata: meta }
}

class SeriesGenerator {
  #module
  #packed
  #params
  constructor(token, m, { packed, params }) {
    if (token !== engine) throw invalid('Use SeriesGenerator.create()')
    this.#module = m
    this.#packed = packed
    this.#params = params
  }
  static async create(options = {}) {
    if (!plain(options)) throw invalid('Expected series options')
    const c = config(options), m = await engine()
    buffers(m, [c.packed], ptr => {
      if (!m._wg_series_check(ptr, c.packed.length)) throw invalid(m.UTF8ToString(m._wg_error()))
    })
    return new SeriesGenerator(engine, m, c)
  }
  static async preset(name, overrides = {}) {
    return SeriesGenerator.create(preset(name, 'series', overrides))
  }
  static async fromRecipe(recipe) { return SeriesGenerator.create(replay(recipe, 'series', version(recipe?.params))) }
  get recipe() { return { version: version(this.#params), generator: 'series', params: clone(this.#params) } }
  sample(options) {
    const m = active(this.#module)
    fields(options, ['history', 'horizon', 'levels', 'seed', 'offset'])
    const { history, horizon, seed = 0, offset = 0, levels = [.05, .5, .95] } = options
    const q = vector(levels, 128, 'levels')
    uint32(seed, 'seed')
    uint32(offset, 'offset')
    if (!Number.isInteger(history) || history < 1 || !Number.isInteger(horizon) || horizon < 1 ||
        offset + history + horizon > 1048576) throw invalid('Invalid series window')
    return buffers(m, [this.#packed, q], (cfg, grid) => {
      const batch = m._wg_series_sample(cfg, this.#packed.length, history, horizon, seed, offset, grid, q.length)
      if (!batch) throw invalid(m.UTF8ToString(m._wg_error()))
      try {
        return unpack(m, batch, this.#params, { recipe: this.recipe, sampleSeed: seed, offset, history, horizon, levels: q })
      } finally { m._wg_series_free(batch) }
    })
  }
  dispose() { this.#module = null }
}
module.exports = { SeriesGenerator }
