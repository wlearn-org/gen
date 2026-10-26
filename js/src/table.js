const { engine, invalid, uint32, plain, registerHandle, unregisterHandle } = require('./runtime.js')
const distributions = ['normal', 'uniform', 'lognormal', 'exponential', 'poisson', 'binary', 'ordinal', 'categorical']
const functions = ['linear', 'quadratic', 'sine', 'step', 'product']
const mechanisms = ['none', 'mcar', 'mar', 'mnar']
const clone = value => JSON.parse(JSON.stringify(value))
const known = (value, keys, name) => {
  if (!plain(value) || Object.keys(value).some(k => !keys.includes(k))) throw invalid('Invalid ' + name + ' fields')
}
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
    known(options, ['correlation', 'targets'], 'table options')
    if (!Array.isArray(columns) || !columns.length || columns.length > 128) throw invalid('Expected 1..128 columns')
    const p = columns.length, names = columns.map(c => c?.name)
    if (names.some(n => typeof n !== 'string' || !n.length) || new Set(names).size !== p) throw invalid('Column names must be nonempty and unique')
    const targets = options.targets ?? []
    if (!Array.isArray(targets) || targets.length >= p || new Set(targets).size !== targets.length || targets.some(n => !names.includes(n))) throw invalid('Invalid targets')
    const correlation = options.correlation ?? Array.from({ length: p }, (_, j) => Array.from({ length: p }, (_, k) => +(j === k)))
    if (!Array.isArray(correlation) || correlation.length !== p || correlation.some(row => !Array.isArray(row) || row.length !== p || row.some(v => typeof v !== 'number' || !Number.isFinite(v)))) throw invalid('Expected a finite square correlation matrix')
    const config = new ArrayBuffer(p * 64), view = new DataView(config)
    const effects = new Float64Array(p * p), weights = []
    const resolved = columns.map((c, j) => {
      known(c, ['name', 'distribution', 'location', 'scale', 'rate', 'parents', 'function', 'categories', 'weights', 'missing'], 'column')
      const d = distributions.indexOf(c.distribution ?? 'normal'), f = functions.indexOf(c.function ?? 'linear')
      if (d < 0 || f < 0) throw invalid('Unknown distribution or function')
      const parents = c.parents ?? {}
      known(parents, names.slice(0, j), 'parents (must precede child)')
      for (const [name, value] of Object.entries(parents)) effects[j * p + names.indexOf(name)] = numeric(value, 'parent coefficient')
      if (c.missing !== undefined) known(c.missing, ['mechanism', 'rate', 'strength', 'driver'], 'missingness')
      const missing = { mechanism: 'none', rate: 0, strength: 1, ...(c.missing ?? {}) }
      known(missing, ['mechanism', 'rate', 'strength', 'driver'], 'missingness')
      const mechanism = mechanisms.indexOf(missing.mechanism)
      const driver = names.indexOf(missing.driver)
      if (mechanism < 0 || (mechanism === 2 && driver < 0) || (mechanism !== 2 && missing.driver !== undefined)) throw invalid('Invalid missingness driver')
      if (targets.includes(c.name) && (d === 7 || missing.rate !== 0)) throw invalid('Targets must be numeric and fully observed')
      let categories = c.categories, w = c.weights
      if (d >= 6) {
        if (d === 7 && (!Array.isArray(categories) || categories.length < 2 || categories.length > 65536 || categories.some(v => typeof v !== 'string' || /[\uD800-\uDFFF]/u.test(v)) || new Set(categories).size !== categories.length)) throw invalid('Categorical columns need unique string categories')
        w = w ?? (d === 7 ? categories.map(() => 1) : null)
        if (!Array.isArray(w) || w.length < 2 || w.length > 65536 || (d === 7 && w.length !== categories.length)) throw invalid('Invalid category weights')
        w.forEach(v => numeric(v, 'weight'))
      } else if (categories !== undefined || w !== undefined) throw invalid('Categories/weights require a categorical or ordinal column')
      if (d === 6 && categories !== undefined) throw invalid('Ordinal columns use numeric codes and weights')
      const location = numeric(c.location ?? 0, 'location'), scale = numeric(c.scale ?? 1, 'scale'), rate = numeric(c.rate ?? 1, 'rate')
      view.setInt32(j * 64, d, true); view.setInt32(j * 64 + 4, f, true)
      view.setInt32(j * 64 + 8, driver, true); view.setInt32(j * 64 + 12, mechanism, true)
      ;[location, scale, rate, numeric(missing.rate, 'missing rate'), numeric(missing.strength, 'missing strength')].forEach((v, i) => view.setFloat64(j * 64 + 16 + i * 8, v, true))
      view.setInt32(j * 64 + 56, weights.length, true); view.setInt32(j * 64 + 60, w?.length ?? 0, true)
      if (w) weights.push(...w)
      if (weights.length > 65536) throw invalid('Too many category weights')
      return { name: c.name, distribution: distributions[d], function: functions[f], location, scale, rate, parents: { ...parents }, missing, ...(w ? { weights: w.slice() } : {}), ...(d === 7 ? { categories: categories.slice() } : {}) }
    })
    // Snapshot all user data before the asynchronous engine initialization.
    const recipe = clone({ version: 3, generator: 'table', params: { columns: resolved, correlation, targets } })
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
      const ptr = m._wg_table_new(cfg, p, e, corr, w, weights.length)
      if (!ptr) throw invalid(m.UTF8ToString(m._wg_error()))
      return new TableGenerator(engine, m, ptr, recipe)
    } finally { allocations.forEach(ptr => m._free(ptr)) }
  }
  static fromRecipe(recipe) {
    known(recipe, ['version', 'generator', 'params'], 'recipe')
    if (recipe.version !== 3 || recipe.generator !== 'table') throw invalid('Expected a table recipe version 3')
    known(recipe.params, ['columns', 'correlation', 'targets'], 'recipe parameters')
    return TableGenerator.create(recipe.params.columns, { correlation: recipe.params.correlation, targets: recipe.params.targets })
  }
  get recipe() { return clone(this.#recipe) }
  sample(n, options = {}) {
    if (!this.#ptr) { const e = new Error('Generator is disposed'); e.code = 'ERR_DISPOSED'; throw e }
    if (!Number.isInteger(n) || n < 1 || n > 0x7fffffff) throw invalid('nSamples must be a positive int32')
    known(options, ['seed', 'offset', 'interventions'], 'sample options')
    const seed = uint32(options.seed ?? 0, 'seed'), offset = uint32(options.offset ?? 0, 'offset')
    const { columns, targets } = this.#recipe.params, p = columns.length, names = columns.map(c => c.name)
    const interventions = options.interventions ?? {}
    known(interventions, names, 'interventions')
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
      columns.forEach((c, j) => {
        if (targets.includes(c.name)) return
        const strings = c.distribution === 'categorical'
        const data = strings ? new Array(n) : new Float64Array(n), validity = new Uint8Array(Math.ceil(n / 8))
        for (let i = 0; i < n; i++) {
          const valid = !missing[i * p + j], value = complete.data[i * p + j]
          if (valid) validity[i >> 3] |= 1 << (i & 7)
          data[i] = valid ? (strings ? c.categories[value] : value) : (strings ? null : NaN)
        }
        X.schema.push({ id: c.name, name: c.name, dtype: strings ? 'utf8' : 'float64' })
        X.columns.push({ data, validity })
      })
      const yData = Float64Array.from({ length: n * targets.length }, (_, i) => complete.data[Math.floor(i / targets.length) * p + names.indexOf(targets[i % targets.length])])
      const y = targets.length === 0 ? null : targets.length === 1 ? yData : { data: yData, rows: n, cols: targets.length, dtype: 'float64' }
      return { X, y, truth: { values: complete, structuralMean, missingProbability, missing, names }, metadata: { recipe: this.recipe, sampleSeed: seed, offset, nSamples: n, interventions: { ...interventions } } }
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
