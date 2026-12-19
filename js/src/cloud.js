const { engine, invalid, uint32, fields, arrayOf, finiteMatrix, registerHandle, unregisterHandle } = require('./runtime.js')
const clone = value => JSON.parse(JSON.stringify(value))
function finite(v) { return typeof v === 'number' && Number.isFinite(v) }
function matrix(value, rows, cols) {
  if (!finiteMatrix(value, rows, cols)) throw invalid('Invalid finite matrix')
  return Float64Array.from(value.flat())
}
function allocate(m, allocations, bytes, data) {
  const ptr = m._malloc(bytes)
  if (!ptr) throw new Error('Allocation failed')
  allocations.push(ptr)
  if (data) m.HEAPF64.set(data, ptr / 8)
  return ptr
}
class ClusterGenerator {
  #module
  #ptr
  #recipe
  constructor(token, m, ptr, recipe) {
    if (token !== engine) throw invalid('Use await ClusterGenerator.create(centers, options)')
    this.#module = m; this.#ptr = ptr; this.#recipe = recipe
    registerHandle(this, m, ptr, '_wg_cluster_free')
  }
  static async create(centers, options = {}) {
    fields(options, ['covariances', 'weights', 'lines', 'df'])
    if (!Array.isArray(centers) || !centers.length || centers.length > 128 || !Array.isArray(centers[0]) || !centers[0].length || centers[0].length > 128) throw invalid('Expected 1..128 centers with 1..128 features')
    const k = centers.length, p = centers[0].length
    const data = matrix(centers, k, p)
    const covariances = options.covariances ?? Array.from({ length: k }, () => Array.from({ length: p }, (_, j) => Array.from({ length: p }, (_, a) => +(j === a))))
    if (!Array.isArray(covariances) || covariances.length !== k) throw invalid('Invalid covariances')
    const covariance = new Float64Array(k * p * p)
    for (let i = 0; i < k; i++) covariance.set(matrix(covariances[i], p, p), i * p * p)
    const weights = options.weights ?? new Array(k).fill(1)
    if (weights.length !== k || !arrayOf(weights, finite)) throw invalid('Invalid weights')
    const lines = options.lines ?? Array.from({ length: k }, () => new Array(p).fill(0))
    const lineData = matrix(lines, k, p), df = options.df ?? 0
    if (!finite(df)) throw invalid('df must be finite')
    const recipe = clone({ version: 3, generator: 'clusters', params: { centers, covariances, weights, lines, df } })
    const m = await engine(), allocations = []
    try {
      const put = v => allocate(m, allocations, v.length * 8, v)
      const c = put(data), cov = put(covariance), w = put(recipe.params.weights), l = put(lineData)
      const ptr = m._wg_cluster_new(k, p, c, cov, w, l, df)
      if (!ptr) throw invalid(m.UTF8ToString(m._wg_error()))
      return new ClusterGenerator(engine, m, ptr, recipe)
    } finally { allocations.forEach(ptr => m._free(ptr)) }
  }
  static async fromBayesError(error, options = {}) {
    fields(options, ['nFeatures'])
    const { nFeatures = 2 } = options
    if (!finite(error) || !Number.isInteger(nFeatures) || nFeatures < 1 || nFeatures > 128) throw invalid('Invalid Bayes error or feature count')
    const m = await engine()
    const center = m._wg_bayes_center(error, nFeatures)
    if (!finite(center)) throw invalid(m.UTF8ToString(m._wg_error()))
    return ClusterGenerator.create([Array(nFeatures).fill(-center), Array(nFeatures).fill(center)])
  }
  static fromRecipe(recipe) {
    fields(recipe, ['version', 'generator', 'params'])
    if (recipe.version !== 3 || recipe.generator !== 'clusters') throw invalid('Expected a clusters recipe version 3')
    fields(recipe.params, ['centers', 'covariances', 'weights', 'lines', 'df'])
    const { centers, ...options } = recipe.params
    return ClusterGenerator.create(centers, options)
  }
  get recipe() { return clone(this.#recipe) }
  sample(n, options = {}) {
    if (!this.#ptr) { const e = new Error('Generator is disposed'); e.code = 'ERR_DISPOSED'; throw e }
    fields(options, ['seed', 'offset'])
    const seed = uint32(options.seed ?? 0, 'seed'), offset = uint32(options.offset ?? 0, 'offset')
    const p = this.#recipe.params.centers[0].length
    if (!Number.isInteger(n) || n < 1 || n > 0x7fffffff || n * (2 * p + 1) * 8 > 268435456 || offset + n > 4294967296) throw invalid('Invalid row range or allocation exceeds 256 MiB')
    const m = this.#module, allocations = []
    try {
      const x = allocate(m, allocations, n * p * 8), y = allocate(m, allocations, n * 8), locations = allocate(m, allocations, n * p * 8)
      if (!m._wg_cluster_sample(this.#ptr, n, seed, offset, x, y, locations)) throw invalid(m.UTF8ToString(m._wg_error()))
      const copy = ptr => ({ data: m.HEAPF64.slice(ptr / 8, ptr / 8 + n * p), rows: n, cols: p, dtype: 'float64' })
      return { X: copy(x), y: Int32Array.from(m.HEAPF64.subarray(y / 8, y / 8 + n)), truth: { locations: copy(locations) }, metadata: { recipe: this.recipe, sampleSeed: seed, offset, nSamples: n } }
    } finally { allocations.forEach(ptr => m._free(ptr)) }
  }
  dispose() {
    if (this.#ptr) {
      unregisterHandle(this)
      this.#module._wg_cluster_free(this.#ptr)
      this.#ptr = 0
    }
  }
}
async function contaminate(X, options = {}) {
  fields(options, ['kind', 'rate', 'magnitude', 'seed'])
  const kind = options.kind ?? 'global', mode = ['global', 'local', 'dependency', 'cluster'].indexOf(kind)
  const rate = options.rate ?? .1, magnitude = options.magnitude ?? 5, seed = uint32(options.seed ?? 0, 'seed')
  if (mode < 0 || !finite(rate) || !finite(magnitude)) throw invalid('Invalid contamination options')
  let rows, cols, data
  if (Array.isArray(X)) {
    rows = X.length; cols = X[0]?.length
    if (!Number.isInteger(cols) || cols < 1 || cols > 128 || rows < 2 || rows * cols * 17 > 268435456) throw invalid('Invalid contamination dimensions')
    data = matrix(X, rows, cols)
  } else {
    rows = X?.rows; cols = X?.cols
    if (!Number.isInteger(rows) || rows < 2 || rows > 0x7fffffff || !Number.isInteger(cols) || cols < 1 || cols > 128 || rows * cols * 17 > 268435456 || !(X.data instanceof Float64Array || X.data instanceof Float32Array) || X.data.length !== rows * cols) throw invalid('Invalid contamination matrix')
    data = Float64Array.from(X.data)
  }
  const m = await engine(), allocations = []
  try {
    const input = allocate(m, allocations, data.length * 8, data), output = allocate(m, allocations, data.length * 8), mask = allocate(m, allocations, data.length)
    if (!m._wg_contaminate(input, rows, cols, mode, rate, magnitude, seed, output, mask)) throw invalid(m.UTF8ToString(m._wg_error()))
    const affected = m.HEAPU8.slice(mask, mask + data.length)
    const y = Int32Array.from({ length: rows }, (_, i) => +affected.subarray(i * cols, (i + 1) * cols).some(v => v))
    return { X: { data: m.HEAPF64.slice(output / 8, output / 8 + data.length), rows, cols, dtype: 'float64' }, y, truth: { clean: { data, rows, cols, dtype: 'float64' }, affected }, metadata: { kind, rate, magnitude, seed } }
  } finally { allocations.forEach(ptr => m._free(ptr)) }
}
module.exports = { ClusterGenerator, contaminate }
