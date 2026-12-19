const names = Object.freeze(['friedman1', 'friedman2', 'friedman3', 'hastie', 'moons', 'spirals', 'peak', 'ringnorm', 'circles', 'blobs', 'regression', 'classification', 'xor', 'twonorm', 'threenorm', 'swissRoll', 'waveform'])
const fields = ['nFeatures', 'nInformative', 'nClasses', 'noise', 'correlation', 'clusterStd', 'separation', 'cycles', 'seed']
const extended = { sampling: 'balanced', noiseDistribution: 'gaussian', noiseSlope: 0, noiseDf: 5, intercept: 0, interaction: 0, classWeights: null }
const distributions = ['gaussian', 'laplace', 'logistic', 'exponential', 'studentT']
const { engine, invalid, uint32, plain, arrayOf, finiteMatrix, registerHandle, unregisterHandle, buffers, clone, matrix } = require('./runtime.js')
const controls = ['targetR2', 'snr', 'shuffleSeed', 'labelTransition', 'prevalence', 'strength']
const balanced = p => Object.hasOwn(p, 'prevalence') || Object.hasOwn(p, 'strength')

function packControls(params) {
  const has = key => Object.hasOwn(params, key)
  if (Number(has('noise')) + Number(has('snr')) + Number(has('targetR2')) > 1) {
    throw invalid('Choose one of noise, targetR2 or snr')
  }
  const mode = has('targetR2') ? 1 : has('snr') ? 2 : 0
  const values = [has('shuffleSeed') ? uint32(params.shuffleSeed, 'shuffleSeed') : -1,
    mode, mode === 1 ? params.targetR2 : mode === 2 ? params.snr : 0]
  if (balanced(params)) {
    if (mode) throw invalid('Class calibration and regression targets cannot be combined')
    if (!has('strength')) params.strength = 1
    if (!has('prevalence')) params.prevalence = .5
    if (Array.isArray(params.prevalence)) {
      const k = params.prevalence.length
      if (k < 3 || k > 128 || !arrayOf(params.prevalence, Number.isFinite) ||
          (has('nClasses') && params.nClasses !== k)) throw invalid('Expected one prevalence per class for 3..128 classes')
      params.nClasses = k
      params.prevalence = params.prevalence.slice()
      values.splice(1, 2, 4, params.strength, ...params.prevalence)
    } else values.splice(1, 2, 3, params.prevalence, params.strength)
  }
  if (has('labelTransition')) {
    const t = params.labelTransition
    if (!Array.isArray(t) || t.length < 2 || t.length > 128 || !finiteMatrix(t, t.length, t.length)) {
      throw invalid('Expected a finite square labelTransition matrix')
    }
    params.labelTransition = t.map(row => row.slice())
    values.push(...t.flat())
  }
  return values
}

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
    params = { ...params }
    const controlled = controls.some(key => Object.hasOwn(params, key))
    const packed = controlled ? packControls(params) : []
    const version = balanced(params) ? 10 : controlled ? 6 : Object.keys(params).some(key => Object.hasOwn(extended, key)) ? 2 : 1
    for (const [key, value] of Object.entries(params)) {
      if (Object.hasOwn(extended, key) || key === 'labelTransition' || (key === 'prevalence' && Array.isArray(value))) continue
      if (!fields.includes(key) && !controls.includes(key)) throw invalid('Unknown parameter: ' + key)
      if (typeof value !== 'number' || !Number.isFinite(value)) throw invalid(key + ' must be finite')
    }
    const opts = { ...extended, ...params }
    if (!['balanced', 'iid'].includes(opts.sampling) || !distributions.includes(opts.noiseDistribution)) throw invalid('Unknown sampling or noise distribution')
    for (const key of ['noiseSlope', 'noiseDf', 'intercept', 'interaction']) {
      if (typeof opts[key] !== 'number' || !Number.isFinite(opts[key])) throw invalid(key + ' must be finite')
    }
    if (opts.classWeights !== null && (!Array.isArray(opts.classWeights) || opts.classWeights.length < 1 || opts.classWeights.length > 128 || !arrayOf(opts.classWeights, Number.isFinite))) throw invalid('classWeights must be a finite number array')
    if (opts.classWeights) opts.classWeights = opts.classWeights.slice()
    const m = await engine()
    return buffers(m, [10, opts.classWeights || [], packed], (config, weights, control) => {
      m._wg_defaults(kind, config)
      for (const key of fields) if (Object.hasOwn(params, key)) m.HEAPF64[config / 8 + fields.indexOf(key) + 1] = params[key]
      const resolved = Object.fromEntries(fields.map((key, i) => [key, m.HEAPF64[config / 8 + i + 1]]))
      const args = [config, opts.sampling === 'iid' ? 1 : 0, distributions.indexOf(opts.noiseDistribution),
        opts.noiseSlope, opts.intercept, opts.interaction, opts.classWeights ? weights : 0, opts.classWeights?.length || 0, opts.noiseDf]
      const ptr = controlled ? m._wg_new_controlled(...args, control, packed.length)
        : version === 1 ? m._wg_new(config) : m._wg_new_extended(...args)
      if (!ptr) throw invalid(m.UTF8ToString(m._wg_error()))
      if (version !== 1) for (const key of Object.keys(extended)) resolved[key] = opts[key]
      if (packed[1] === 1 || packed[1] === 2) delete resolved.noise
      for (const key of controls) if (Object.hasOwn(params, key)) resolved[key] = params[key]
      return new Generator(engine, m, ptr, { version, generator: name, params: resolved })
    })
  }
  static async fromRecipe(recipe) {
    if (!plain(recipe) || ![1, 2, 6, 10].includes(recipe.version) || !plain(recipe.params) || Object.keys(recipe).length !== 3 || Object.keys(recipe).some(key => !['version', 'generator', 'params'].includes(key))) throw invalid('Expected a version 1, 2, 6 or 10 generator recipe')
    if (balanced(recipe.params) !== (recipe.version === 10) ||
        controls.some(k => Object.hasOwn(recipe.params, k)) !== (recipe.version >= 6)) throw invalid('Incompatible control recipe version')
    if (recipe.version === 1 && Object.keys(recipe.params).some(key => Object.hasOwn(extended, key))) throw invalid('Extended options require recipe version 2')
    return Generator.create(recipe.generator, recipe.version === 2 ? { ...extended, ...recipe.params } : recipe.params)
  }
  get recipe() { return clone(this.#recipe) }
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
  originalProbabilities(X) { return this.#evaluate(X, 4) }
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
    const probability = operation === 1 || operation === 4
    const width = probability ? this.#recipe.params.nClasses : (isQuantile ? levels.length : 1)
    if (data.length > 33554432 || rows * width > 33554432) throw invalid('Truth query exceeds 256 MiB allocation limit')
    const m = this.#module
    const q = isQuantile ? levels : []
    return buffers(m, [data, rows * width, q], (input, output, grid) => {
      if (!m._wg_evaluate(this.#ptr, input, rows, cols, operation, isQuantile ? grid : 0, q.length, output)) {
        throw invalid(m.UTF8ToString(m._wg_error()))
      }
      const result = m.HEAPF64.slice(output / 8, output / 8 + rows * width)
      return probability || isQuantile ? matrix(result, rows, width) : result
    })
  }
  sample(nSamples, options = {}) {
    this.#check()
    if (!Number.isInteger(nSamples) || nSamples < 1 || nSamples > 0x7fffffff) throw invalid('nSamples must be a positive int32')
    if (!plain(options) || Object.keys(options).some(key => key !== 'seed' && key !== 'offset')) throw invalid('sample accepts seed and offset')
    const seed = uint32(options.seed === undefined ? 0 : options.seed, 'seed')
    const offset = Object.hasOwn(options, 'offset') ? uint32(options.offset, 'offset') : undefined
    const m = this.#module
    const ptr = offset === undefined ? m._wg_sample(this.#ptr, nSamples, seed)
      : m._wg_sample_rows(this.#ptr, nSamples, seed, offset)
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
      if (m._wg_data(ptr, 3)) truth.probabilities = matrix(copy(3, nSamples * classes), nSamples, classes)
      if (m._wg_data(ptr, 4)) truth.originalLabels = Int32Array.from(copy(4, nSamples))
      if (m._wg_data(ptr, 5)) truth.originalProbabilities = matrix(copy(5, nSamples * classes), nSamples, classes)
      const order = m._wg_feature_order(this.#ptr) / 8
      if (order) truth.featureOrder = Int32Array.from(m.HEAPF64.subarray(order, order + cols))
      if (['regression', 'classification'].includes(this.#recipe.generator)) {
        const count = this.#recipe.params.strength === 0 ? 0 : this.#recipe.params.nInformative
        truth.informativeFeatures = Int32Array.from({ length: cols }, (_, i) => i)
          .filter(i => (truth.featureOrder?.[i] ?? i) < count)
      }
      const c = m._wg_calibration(this.#ptr) / 8
      if (c) truth.calibration = { signalVariance: m.HEAPF64[c], noiseVariance: m.HEAPF64[c + 1], noise: m.HEAPF64[c + 2] }
      const b = m._wg_balance(this.#ptr) / 8
      if (b && classes > 2) {
        truth.classBalance = {
          intercept: m.HEAPF64.slice(b, b + classes),
          prevalence: m.HEAPF64.slice(b + classes, b + 2 * classes),
          strength: m.HEAPF64[b + 2 * classes], bayesError: m.HEAPF64[b + 2 * classes + 1]
        }
      } else if (b) truth.classBalance = { intercept: m.HEAPF64[b], strength: m.HEAPF64[b + 1],
        prevalence: m.HEAPF64[b + 2], bayesError: m.HEAPF64[b + 3] }
      return {
        X: { data: copy(0, nSamples * cols), rows: nSamples, cols, dtype: 'float64' },
        y: classes ? Int32Array.from(labels) : labels,
        truth,
        metadata: { recipe: this.recipe, sampleSeed: seed, nSamples, nClasses: classes, ...(offset === undefined ? {} : { offset }) }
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
exports.DriftGenerator = require('./benchmarks.js').DriftGenerator
exports.SequenceGenerator = require('./benchmarks.js').SequenceGenerator
exports.GroupedGenerator = require('./benchmarks.js').GroupedGenerator
exports.LongitudinalGenerator = require('./benchmarks.js').LongitudinalGenerator
exports.catalog = require('./catalog.js').catalog
exports.SeriesGenerator = require('./series.js').SeriesGenerator
exports.Generator = Generator
exports.generators = names
exports.TableGenerator = require('./table.js').TableGenerator
exports.ClusterGenerator = require('./cloud.js').ClusterGenerator
exports.contaminate = require('./cloud.js').contaminate
exports.SurvivalGenerator = require('./tasks.js').SurvivalGenerator
exports.RankingGenerator = require('./tasks.js').RankingGenerator

exports.sweep = require('./sweep.js').sweep
exports.sweepGrid = require('./sweep.js').sweepGrid
exports.FunctionGenerator = require('./designs.js').FunctionGenerator
exports.SparseGenerator = require('./designs.js').SparseGenerator
exports.ShiftGenerator = require('./designs.js').ShiftGenerator
const catalogAPI = require('./catalog-api.js').catalogAPI(exports)
exports.create = catalogAPI.create
exports.sample = catalogAPI.sample
exports.fromRecipe = catalogAPI.fromRecipe
exports.capabilities = require('./catalog.js').capabilities
