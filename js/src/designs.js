const { components: defaults } = require('./catalog.js')
const { active, buffers, clone, column, engine, fields, queryMatrix, invalid, matrix,
  replay, sampleOptions } = require('./runtime.js')

const states = new WeakMap()

async function create(Type, generator, params, config, check, draw) {
  if (!config.every(Number.isFinite)) throw invalid('Expected finite ' + generator + ' parameters')
  const m = await engine()
  const width = buffers(m, [config], ptr => m[check](ptr, config.length))
  if (!width) throw invalid(m.UTF8ToString(m._wg_error()))
  return new Type(engine, { m, config, width, draw, recipe: { version: 10, generator, params } })
}

class Design {
  constructor(token, state) {
    if (token !== engine) throw invalid('Use the generator create() method')
    states.set(this, state)
  }
  get recipe() { return clone(states.get(this).recipe) }
  dispose() { states.get(this).m = null }
  sample(n, options = {}) {
    const state = states.get(this)
    active(state.m)
    const { sampleSeed, offset } = sampleOptions(options)
    if (!Number.isInteger(n) || n < 1 || n + offset > 4294967296) throw invalid('Invalid row range')
    return state.draw(state, n, { recipe: this.recipe, sampleSeed, offset, nSamples: n })
  }
}

// Regression and classification share the same latent score, with different
// response laws. Reject inactive controls instead of carrying them in recipes.
function optionsFor(name, options) {
  const base = defaults[name]
  const p = { ...base, ...options }
  const binary = p.task === 'classification'
  if (!binary && p.task !== 'regression') throw invalid('Unknown task')
  const key = binary ? 'strength' : name === 'function' ? 'targetR2' : 'noise'
  fields(options, [...Object.keys(base), key, ...(name === 'function' ? ['maxInteraction'] : [])])
  if (!Object.hasOwn(options, key)) p[key] = defaults.difficulty[key]
  return [p, +binary, p[key]]
}

function response(m, ptr, n, task) {
  const binary = task === 'classification'
  const truth = { score: column(m, ptr, n, 1) }
  if (binary) truth.probabilities = matrix(column(m, ptr + 16 * n, 2 * n, 0), n, 2)
  return { y: column(m, ptr, n, 0, binary ? Int32Array : Float64Array), truth }
}

function functions({ m, config, recipe: { params: p } }, n, metadata) {
  const { nFeatures: cols, nTerms: k, maxInteraction: a } = p
  if (n * (cols + k + 4) + k * a > 33554432) throw invalid('Function draw exceeds 256 MiB')
  return buffers(m, [config, n * cols, 4 * n, n * k, k * a], (cfg, x, out, terms, indices) => {
    if (!m._wg_function_sample(cfg, n, metadata.sampleSeed, metadata.offset, x, out, terms, indices)) {
      throw invalid(m.UTF8ToString(m._wg_error()))
    }
    const { y, truth } = response(m, out, n, p.task)
    truth.terms = matrix(column(m, terms, n * k, 0), n, k)
    truth.termFeatures = { data: column(m, indices, k * a, 0, Int32Array), rows: k, cols: a }
    return { X: matrix(column(m, x, n * cols, 0), n, cols), y, truth, metadata }
  })
}

function query(g, X, op) {
  const { m, config } = states.get(g)
  active(m)
  const cols = config[0], width = op === 2 ? cols : op + 1
  const { rows, data } = queryMatrix(X, cols, width)
  return buffers(m, [config, data, rows * width], (cfg, x, out) => {
    if (!m._wg_function_query(cfg, rows, x, op, out)) throw invalid(m.UTF8ToString(m._wg_error()))
    const result = column(m, out, rows * width, 0)
    return op === 0 ? result : matrix(result, rows, width)
  })
}

class FunctionGenerator extends Design {
  static async create(options = {}) {
    const [p, task, scale] = optionsFor('function', options)
    if (!Number.isInteger(p.nInformative)) throw invalid('Expected an integer nInformative')
    if (!Object.hasOwn(p, 'maxInteraction')) p.maxInteraction = p.family === 'additive' ? 1 : Math.min(3, p.nInformative)
    return create(FunctionGenerator, 'function', p, [p.nFeatures, p.nInformative, p.nTerms, p.maxInteraction,
      p.nonlinearity, defaults.functionFamilies.indexOf(p.family), p.seed, task, scale], '_wg_function_check', functions)
  }
  static async fromRecipe(recipe) { return this.create(replay(recipe, 'function', 10)) }
  mean(X) { return query(this, X, 0) }
  probabilities(X) { return query(this, X, 1) }
  contributions(X) { return query(this, X, 2) }
}

function sparse({ m, config, width, recipe: { params: p } }, n, metadata) {
  const nnz = n * width, k = p.nInformative
  if (2 * nnz + 4 * n + k > 33554432) throw invalid('CSR draw exceeds 256 MiB')
  return buffers(m, [config, nnz, nnz, n * 4, k], (cfg, indices, values, out, beta) => {
    if (!m._wg_sparse_sample(cfg, n, width, metadata.sampleSeed, metadata.offset, indices, values, out, beta)) {
      throw invalid(m.UTF8ToString(m._wg_error()))
    }
    const { y, truth } = response(m, out, n, p.task)
    truth.coefficients = column(m, beta, k, 0)
    const X = matrix(column(m, values, nnz, 0), n, p.nFeatures)
    X.indices = column(m, indices, nnz, 0, Int32Array)
    X.indptr = Int32Array.from({ length: n + 1 }, (_, i) => i * width)
    return { X, y, truth, metadata }
  })
}

class SparseGenerator extends Design {
  static async create(options = {}) {
    const [p, task, scale] = optionsFor('sparse', options)
    return create(SparseGenerator, 'sparse', p, [p.nFeatures, p.nInformative, p.density,
      defaults.distributions.indexOf(p.distribution), p.seed, task, scale], '_wg_sparse_width', sparse)
  }
  static async fromRecipe(recipe) { return this.create(replay(recipe, 'sparse', 10)) }
}

function shift({ m, config }, n, metadata) {
  if (9 * n > 33554432) throw invalid('Shift draw exceeds 256 MiB')
  return buffers(m, [config, 2 * n, 7 * n], (cfg, x, out) => {
    if (!m._wg_shift_sample(cfg, n, metadata.sampleSeed, metadata.offset, x, out)) throw invalid(m.UTF8ToString(m._wg_error()))
    const truth = {
      probabilities: matrix(column(m, out + 8 * n, 2 * n, 0), n, 2),
      originalLabels: column(m, out, n, 3, Int32Array), originalProbability: column(m, out, n, 4),
      missing: column(m, out, n, 5, Uint8Array), flipProbability: column(m, out, n, 6)
    }
    return { X: matrix(column(m, x, 2 * n, 0), n, 2), y: column(m, out, n, 0, Int32Array), truth, metadata }
  })
}

class ShiftGenerator extends Design {
  static async create(options = {}) {
    fields(options, ['kind', 'domain', 'source', 'target'])
    const { kind = 'covariate', domain = 'source' } = options
    const code = defaults.shiftKinds.indexOf(kind)
    if (code < 0) throw invalid('Unknown shift')
    const [source, target] = defaults.shifts[kind]
    const p = { source, target, ...options, kind, domain }
    return create(ShiftGenerator, 'shift', p, [code, ['source', 'target'].indexOf(domain),
      p.source, p.target], '_wg_shift_check', shift)
  }
  static async fromRecipe(recipe) { return this.create(replay(recipe, 'shift', 10)) }
}
module.exports = { FunctionGenerator, SparseGenerator, ShiftGenerator }
