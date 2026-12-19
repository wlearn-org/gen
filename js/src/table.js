const { engine, invalid, uint32, fields, arrayOf, finiteMatrix, registerHandle, unregisterHandle } = require('./runtime.js')
const distributions = ['normal', 'uniform', 'lognormal', 'exponential', 'poisson', 'binary', 'ordinal', 'categorical']
const functions = ['linear', 'quadratic', 'sine', 'step', 'product']
const mechanisms = ['none', 'mcar', 'mar', 'mnar']
const clone = value => JSON.parse(JSON.stringify(value))
function numeric(value, name) {
  if (typeof value !== 'number' || !Number.isFinite(value)) throw invalid(name + ' must be finite')
  return value
}
class TableGenerator {
  #module
  #ptr
  #recipe
  constructor(token, module, ptr, recipe) {
    if (token !== engine) throw invalid('Use await TableGenerator.create(columns, options)')
    this.#module = module; this.#ptr = ptr; this.#recipe = recipe
    registerHandle(this, module, ptr, '_wg_table_free')
  }
  static async create(columns, options = {}) {
    fields(options, ['correlation', 'targets', 'features', 'treatment'], 'table options')
    if (!Array.isArray(columns) || !columns.length || columns.length > 128) throw invalid('Expected 1..128 columns')
    const p = columns.length, names = columns.map(c => c?.name)
    if (!arrayOf(names, n => typeof n === 'string' && n.length) || new Set(names).size !== p) throw invalid('Column names must be nonempty and unique')
    const targets = options.targets ?? []
    if (targets.length >= p || !arrayOf(targets, n => names.includes(n)) || new Set(targets).size !== targets.length) throw invalid('Invalid targets')
    const correlation = options.correlation ?? Array.from({ length: p }, (_, j) => Array.from({ length: p }, (_, k) => +(j === k)))
    if (!finiteMatrix(correlation, p, p)) throw invalid('Expected a finite square correlation matrix')
    const config = new ArrayBuffer(p * 64), view = new DataView(config)
    const effects = new Float64Array(p * p), weights = []
    const keyed = columns.some(c => Object.hasOwn(c, 'stream'))
    const resolved = columns.map((c, j) => {
      fields(c, ['name', 'stream', 'distribution', 'location', 'scale', 'rate', 'parents', 'function', 'categories', 'weights', 'missing'], 'column')
      const d = distributions.indexOf(c.distribution ?? 'normal'), f = functions.indexOf(c.function ?? 'linear')
      if (d < 0 || f < 0) throw invalid('Unknown distribution or function')
      const parents = c.parents ?? {}
      fields(parents, names.slice(0, j), 'parents (must precede child)')
      for (const [name, value] of Object.entries(parents)) effects[j * p + names.indexOf(name)] = numeric(value, 'parent coefficient')
      if (c.missing !== undefined) fields(c.missing, ['mechanism', 'rate', 'strength', 'driver'], 'missingness')
      const missing = { mechanism: 'none', rate: 0, strength: 1, ...(c.missing ?? {}) }
      fields(missing, ['mechanism', 'rate', 'strength', 'driver'], 'missingness')
      const mechanism = mechanisms.indexOf(missing.mechanism)
      const driver = names.indexOf(missing.driver)
      if (mechanism < 0 || (mechanism === 2 && driver < 0) || (mechanism !== 2 && missing.driver !== undefined)) throw invalid('Invalid missingness driver')
      if (targets.includes(c.name) && (d === 7 || missing.rate !== 0)) throw invalid('Targets must be numeric and fully observed')
      let categories = c.categories, w = c.weights
      if (d >= 6) {
        if (d === 7 && (!Array.isArray(categories) || categories.length < 2 || categories.length > 65536 || !arrayOf(categories, v => typeof v === 'string' && !/[\uD800-\uDFFF]/u.test(v)) || new Set(categories).size !== categories.length)) throw invalid('Categorical columns need unique string categories')
        w = w ?? (d === 7 ? categories.map(() => 1) : null)
        if (!Array.isArray(w) || w.length < 2 || w.length > 65536 || (d === 7 && w.length !== categories.length)) throw invalid('Invalid category weights')
        for (const weight of w) numeric(weight, 'weight')
      } else if (categories !== undefined || w !== undefined) throw invalid('Categories/weights require a categorical or ordinal column')
      if (d === 6 && categories !== undefined) throw invalid('Ordinal columns use numeric codes and weights')
      const location = numeric(c.location ?? 0, 'location'), scale = numeric(c.scale ?? 1, 'scale'), rate = numeric(c.rate ?? 1, 'rate')
      view.setInt32(j * 64, d, true); view.setInt32(j * 64 + 4, f, true)
      view.setInt32(j * 64 + 8, driver, true); view.setInt32(j * 64 + 12, mechanism, true)
      ;[location, scale, rate, numeric(missing.rate, 'missing rate'), numeric(missing.strength, 'missing strength')].forEach((v, i) => view.setFloat64(j * 64 + 16 + i * 8, v, true))
      view.setInt32(j * 64 + 56, weights.length, true); view.setInt32(j * 64 + 60, w?.length ?? 0, true)
      if (w) weights.push(...w)
      if (weights.length > 65536) throw invalid('Too many category weights')
      return { name: c.name, ...(keyed ? { stream: uint32(c.stream, 'stream') } : {}), distribution: distributions[d], function: functions[f], location, scale, rate, parents: { ...parents }, missing, ...(w ? { weights: w.slice() } : {}), ...(d === 7 ? { categories: categories.slice() } : {}) }
    })
    const { features, treatment } = options
    if (features !== undefined && (!arrayOf(features, n => names.includes(n) && !targets.includes(n)) ||
        !features.length || new Set(features).size !== features.length)) throw invalid('Expected distinct non-target features')
    if (treatment !== undefined) {
      const t = names.indexOf(treatment)
      // A later MAR driver could disclose treatment through a feature's mask.
      if (!features || targets.length !== 1 || t < 0 || names.indexOf(targets[0]) <= t ||
          resolved[t].distribution !== 'binary' || resolved[t].missing.rate !== 0 ||
          features.some(n => names.indexOf(n) >= t || names.indexOf(resolved[names.indexOf(n)].missing.driver) >= t)) {
        throw invalid('Expected explicit pretreatment features, a fully observed binary treatment and one later outcome')
      }
    }
    // Snapshot all user data before the asynchronous engine initialization.
    const recipe = clone({ version: keyed ? 5 : features ? 4 : 3, generator: 'table', params: { columns: resolved, correlation, targets, features, treatment } })
    const m = await engine(), allocations = []
    const put = data => {
      const ptr = m._malloc(data.byteLength || 8)
      if (!ptr) throw new Error('Allocation failed')
      allocations.push(ptr)
      m.HEAPU8.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), ptr)
      return ptr
    }
    try {
      const cfg = put(new Uint8Array(config)), e = put(effects)
      const corr = put(Float64Array.from(recipe.params.correlation.flat())), w = put(Float64Array.from(weights))
      const streams = keyed ? put(Uint32Array.from(resolved, c => c.stream)) : 0
      const ptr = m._wg_table_new_streams(cfg, p, e, corr, w, weights.length, streams)
      if (!ptr) throw invalid(m.UTF8ToString(m._wg_error()))
      return new TableGenerator(engine, m, ptr, recipe)
    } finally { allocations.forEach(ptr => m._free(ptr)) }
  }
  static async preset(name, overrides = {}) {
    const { columns, ...options } = require('./catalog.js').preset(name, 'table', overrides)
    return TableGenerator.create(columns, options)
  }
  static async uplift(options = {}) {
    fields(options, ['selection', 'effect', 'heterogeneity', 'noise'], 'uplift options')
    const { selection = 1.2, effect = 1, heterogeneity = .75, noise = 1 } = options
    return TableGenerator.create([
      { name: 'x' },
      { name: 'treatment', distribution: 'binary', parents: { x: selection } },
      { name: 'tau', location: numeric(effect, 'effect'), scale: 0, parents: { x: heterogeneity } },
      { name: 'gain', function: 'product', scale: 0, parents: { treatment: 1, tau: 1 } },
      { name: 'y', parents: { x: .5, gain: 1 }, scale: numeric(noise, 'noise') }
    ], { features: ['x'], treatment: 'treatment', targets: ['y'] })
  }
  static fromRecipe(recipe) {
    fields(recipe, ['version', 'generator', 'params'], 'recipe')
    if (![3, 4, 5].includes(recipe.version) || recipe.generator !== 'table') throw invalid('Expected a table recipe version 3, 4 or 5')
    const keys = ['columns', 'correlation', 'targets']
    if (recipe.version >= 4) {
      keys.push('features', 'treatment')
      if (recipe.version === 4 && !Array.isArray(recipe.params?.features)) throw invalid('Missing features')
    }
    fields(recipe.params, keys, 'recipe parameters')
    const { columns, ...options } = recipe.params
    if (!arrayOf(columns, c => c != null && Object.hasOwn(c, 'stream') === (recipe.version === 5))) {
      throw invalid('Explicit stream IDs require table recipe version 5')
    }
    return TableGenerator.create(columns, options)
  }
  get recipe() { return clone(this.#recipe) }
  sample(n, options = {}) {
    if (!this.#ptr) { const e = new Error('Generator is disposed'); e.code = 'ERR_DISPOSED'; throw e }
    if (!Number.isInteger(n) || n < 1 || n > 0x7fffffff) throw invalid('nSamples must be a positive int32')
    fields(options, ['seed', 'offset', 'interventions'], 'sample options')
    const seed = uint32(options.seed ?? 0, 'seed'), offset = uint32(options.offset ?? 0, 'offset')
    const { columns, targets, features, treatment } = this.#recipe.params, p = columns.length, names = columns.map(c => c.name)
    const interventions = options.interventions ?? {}
    fields(interventions, names, 'interventions')
    const values = new Float64Array(p).fill(NaN)
    for (const [name, value] of Object.entries(interventions)) values[names.indexOf(name)] = numeric(value, 'intervention')
    const m = this.#module, ptr = m._malloc(p * 8)
    if (!ptr) throw new Error('Allocation failed')
    let batch = 0
    try {
      m.HEAPF64.set(values, ptr / 8)
      batch = m._wg_table_sample(this.#ptr, n, seed, offset, ptr)
      if (!batch) throw invalid(m.UTF8ToString(m._wg_error()))
      const copy = field => {
        const at = m._wg_table_data(batch, field) / 8
        return { data: m.HEAPF64.slice(at, at + n * p), rows: n, cols: p, dtype: 'float64' }
      }
      const complete = copy(0), structuralMean = copy(1), missingProbability = copy(2)
      const at = m._wg_table_mask(batch), missing = m.HEAPU8.slice(at, at + n * p)
      const X = { rows: n, schema: [], columns: [] }
      for (const name of features ?? names.filter(n => !targets.includes(n))) {
        const j = names.indexOf(name), c = columns[j]
        const strings = c.distribution === 'categorical'
        const data = strings ? new Array(n) : new Float64Array(n), validity = new Uint8Array(Math.ceil(n / 8))
        for (let i = 0; i < n; i++) {
          const valid = !missing[i * p + j], value = complete.data[i * p + j]
          if (valid) validity[i >> 3] |= 1 << (i & 7)
          data[i] = valid ? (strings ? c.categories[value] : value) : (strings ? null : NaN)
        }
        X.schema.push({ id: c.name, name: c.name, dtype: strings ? 'utf8' : 'float64' })
        X.columns.push({ data, validity })
      }
      const yData = Float64Array.from({ length: n * targets.length }, (_, i) => complete.data[Math.floor(i / targets.length) * p + names.indexOf(targets[i % targets.length])])
      const y = targets.length === 0 ? null : targets.length === 1 ? yData : { data: yData, rows: n, cols: targets.length, dtype: 'float64' }
      const t = names.indexOf(treatment)
      const roles = t < 0 ? {} : { treatment: Int32Array.from({ length: n }, (_, i) => complete.data[i * p + t]) }
      return { X, y, ...roles, truth: { values: complete, structuralMean, missingProbability, missing, names }, metadata: { recipe: this.recipe, sampleSeed: seed, offset, nSamples: n, interventions: { ...interventions } } }
    } finally { if (batch) m._wg_table_batch_free(batch); m._free(ptr) }
  }
  dispose() {
    if (this.#ptr) {
      unregisterHandle(this)
      this.#module._wg_table_free(this.#ptr)
      this.#ptr = 0
    }
  }
}
module.exports = { TableGenerator }
