const names = Object.freeze(['friedman1', 'friedman2', 'friedman3', 'hastie', 'moons', 'spirals', 'peak', 'ringnorm', 'circles', 'blobs', 'regression', 'classification', 'xor', 'twonorm', 'threenorm', 'swissRoll', 'waveform'])
const fields = ['nFeatures', 'nInformative', 'nClasses', 'noise', 'correlation', 'clusterStd', 'separation', 'cycles', 'seed']
const extended = { sampling: 'balanced', noiseDistribution: 'gaussian', noiseSlope: 0, noiseDf: 5, intercept: 0, interaction: 0, classWeights: null }
const distributions = ['gaussian', 'laplace', 'logistic', 'exponential', 'studentT']
const cloneParams = p => ({ ...p, ...(Array.isArray(p.classWeights) ? { classWeights: p.classWeights.slice() } : {}) })
const { engine, invalid, uint32, plain, arrayOf, finiteMatrix, registerHandle, unregisterHandle } = require('./runtime.js')
class Generator {
  #module
  #ptr
  #recipe
  constructor(token, module, ptr, recipe) {
    if (token !== engine) throw invalid('Use await Generator.create(name, params)')
    this.#module = module
    this.#ptr = ptr
    this.#recipe = recipe
    registerHandle(this, module, ptr, '_wg_free')
  }
  static async create(name, params = {}) {
    const kind = names.indexOf(name)
    if (kind < 0) throw invalid('Unknown generator: ' + name)
    if (!plain(params)) throw invalid('params must be a plain object')
    params = cloneParams(params)
    const version = Object.keys(params).some(key => Object.hasOwn(extended, key)) ? 2 : 1
    for (const [key, value] of Object.entries(params)) {
      if (Object.hasOwn(extended, key)) continue
      if (!fields.includes(key)) throw invalid('Unknown parameter: ' + key)
      if (typeof value !== 'number' || !Number.isFinite(value)) throw invalid(key + ' must be finite')
    }
    const opts = { ...extended, ...params }
    if (!['balanced', 'iid'].includes(opts.sampling) || !distributions.includes(opts.noiseDistribution)) throw invalid('Unknown sampling or noise distribution')
    for (const key of ['noiseSlope', 'noiseDf', 'intercept', 'interaction']) {
      if (typeof opts[key] !== 'number' || !Number.isFinite(opts[key])) throw invalid(key + ' must be finite')
    }
    if (opts.classWeights !== null && (!Array.isArray(opts.classWeights) || opts.classWeights.length < 1 || opts.classWeights.length > 128 || !arrayOf(opts.classWeights, Number.isFinite))) throw invalid('classWeights must be a finite number array')
    const m = await engine()
    const config = m._malloc(80)
    if (!config) throw new Error('Allocation failed')
    let weights = 0
    try {
      m._wg_defaults(kind, config)
      for (const key of fields) if (Object.hasOwn(params, key)) m.HEAPF64[config / 8 + fields.indexOf(key) + 1] = params[key]
      const resolved = Object.fromEntries(fields.map((key, i) => [key, m.HEAPF64[config / 8 + i + 1]]))
      if (opts.classWeights) {
        weights = m._malloc(opts.classWeights.length * 8)
        if (!weights) throw new Error('Allocation failed')
        m.HEAPF64.set(opts.classWeights, weights / 8)
      }
      const ptr = version === 1 ? m._wg_new(config) : m._wg_new_extended(config,
        opts.sampling === 'iid' ? 1 : 0, distributions.indexOf(opts.noiseDistribution),
        opts.noiseSlope, opts.intercept, opts.interaction, weights, opts.classWeights?.length || 0, opts.noiseDf)
      if (!ptr) throw invalid(m.UTF8ToString(m._wg_error()))
      if (version === 2) for (const key of Object.keys(extended)) resolved[key] = opts[key]
      return new Generator(engine, m, ptr, { version, generator: name, params: resolved })
    } finally { m._free(config); if (weights) m._free(weights) }
  }
  static async fromRecipe(recipe) {
    if (!plain(recipe) || ![1, 2].includes(recipe.version) || !plain(recipe.params) || Object.keys(recipe).length !== 3 || Object.keys(recipe).some(key => !['version', 'generator', 'params'].includes(key))) throw invalid('Expected a version 1 or 2 generator recipe')
    if (recipe.version === 1 && Object.keys(recipe.params).some(key => Object.hasOwn(extended, key))) throw invalid('Extended options require recipe version 2')
    return Generator.create(recipe.generator, recipe.version === 2 ? { ...extended, ...recipe.params } : recipe.params)
  }
  get recipe() { return { ...this.#recipe, params: cloneParams(this.#recipe.params) } }
  #check() {
    if (!this.#ptr) {
      const error = new Error('Generator is disposed')
      error.code = 'ERR_DISPOSED'
      throw error
    }
  }
  get parameters() {
    this.#check()
    const m = this.#module
    const count = m._wg_parameter_count(this.#ptr)
    if (!count) return new Float64Array()
    const start = m._wg_parameters(this.#ptr) / 8
    return m.HEAPF64.slice(start, start + count)
  }
  mean(X) { return this.#evaluate(X, 0) }
  probabilities(X) { return this.#evaluate(X, 1) }
  quantiles(X, levels) { return this.#evaluate(X, 2, levels) }
  noiseScale(X) { return this.#evaluate(X, 3) }
  #evaluate(X, operation, levels) {
    this.#check()
    const cols = this.#recipe.params.nFeatures
    let data, rows
    if (Array.isArray(X)) {
      rows = X.length
      if (!rows || !finiteMatrix(X, rows, cols)) throw invalid('Expected a nonempty finite rectangular matrix with ' + cols + ' columns')
      if (rows * cols > 33554432) throw invalid('Truth query exceeds 256 MiB allocation limit')
      data = Float64Array.from(X.flat())
    } else {
      if (!plain(X) || !Number.isInteger(X.rows) || X.rows < 1 || X.rows > 0x7fffffff || X.cols !== cols || !(X.data instanceof Float64Array || X.data instanceof Float32Array) || X.data.length !== X.rows * cols) throw invalid('Invalid dense truth matrix')
      rows = X.rows
      data = X.data
    }
    const isQuantile = operation === 2
    if (isQuantile && (!(Array.isArray(levels) || levels instanceof Float64Array || levels instanceof Float32Array) || !levels.length || levels.length > 1024 || Array.from(levels).some(v => typeof v !== 'number' || !Number.isFinite(v) || v <= 0 || v >= 1))) throw invalid('Quantile levels must be strictly between 0 and 1')
    const width = operation === 1 ? this.#recipe.params.nClasses : (isQuantile ? levels.length : 1)
    if (data.length > 33554432 || rows * width > 33554432) throw invalid('Truth query exceeds 256 MiB allocation limit')
    const m = this.#module
    let input = 0, output = 0, quantiles = 0
    try {
      input = m._malloc(data.length * 8)
      output = m._malloc(rows * width * 8)
      if (isQuantile) quantiles = m._malloc(levels.length * 8)
      if (!input || !output || (isQuantile && !quantiles)) throw new Error('Allocation failed')
      // Allocate before taking heap views: growth can replace the ArrayBuffer.
      m.HEAPF64.set(data, input / 8)
      if (isQuantile) m.HEAPF64.set(levels, quantiles / 8)
      if (!m._wg_evaluate(this.#ptr, input, rows, cols, operation, quantiles, isQuantile ? levels.length : 0, output)) throw invalid(m.UTF8ToString(m._wg_error()))
      const result = m.HEAPF64.slice(output / 8, output / 8 + rows * width)
      return operation === 1 || isQuantile ? { data: result, rows, cols: width, dtype: 'float64' } : result
    } finally {
      if (input) m._free(input)
      if (output) m._free(output)
      if (quantiles) m._free(quantiles)
    }
  }
  sample(nSamples, options = {}) {
    this.#check()
    if (!Number.isInteger(nSamples) || nSamples < 1 || nSamples > 0x7fffffff) throw invalid('nSamples must be a positive int32')
    if (!plain(options) || Object.keys(options).some(key => key !== 'seed')) throw invalid('sample accepts only { seed }')
    const seed = uint32(options.seed === undefined ? 0 : options.seed, 'seed')
    const m = this.#module
    const ptr = m._wg_sample(this.#ptr, nSamples, seed)
    if (!ptr) throw invalid(m.UTF8ToString(m._wg_error()))
    try {
      const cols = m._wg_cols(this.#ptr)
      const classes = m._wg_classes(this.#ptr)
      const copy = (field, size) => {
        const start = m._wg_data(ptr, field) / 8
        return m.HEAPF64.slice(start, start + size)
      }
      const labels = copy(1, nSamples)
      const truth = { cleanTarget: copy(2, nSamples), parameters: this.parameters }
      if (m._wg_data(ptr, 3)) truth.probabilities = {
        data: copy(3, nSamples * classes), rows: nSamples, cols: classes, dtype: 'float64'
      }
      if (['regression', 'classification'].includes(this.#recipe.generator)) truth.informativeFeatures = Int32Array.from({ length: this.#recipe.params.nInformative }, (_, i) => i)
      return {
        X: { data: copy(0, nSamples * cols), rows: nSamples, cols, dtype: 'float64' },
        y: classes ? Int32Array.from(labels) : labels,
        truth,
        metadata: { recipe: this.recipe, sampleSeed: seed, nSamples, nClasses: classes }
      }
    } finally { m._wg_data_free(ptr) }
  }
  dispose() {
    if (this.#ptr) {
      unregisterHandle(this)
      this.#module._wg_free(this.#ptr)
      this.#ptr = 0
    }
  }
}
exports.Generator = Generator
exports.generators = names
exports.TableGenerator = require('./table.js').TableGenerator
exports.ClusterGenerator = require('./cloud.js').ClusterGenerator
exports.contaminate = require('./cloud.js').contaminate
