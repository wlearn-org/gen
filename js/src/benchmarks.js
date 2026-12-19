const { engine, invalid, fields, sampleOptions, groupRows, active, buffers, matrix, column, replay, clone } = require('./runtime.js')
const { entries, components } = require('./catalog.js')

// Keep parameter order explicit at the C boundary, independent of JSON key order.
const groupKeys = ['slope', 'interceptSd', 'slopeSd', 'noise']
const schedule = ['position', 'width', 'period']
const driftKinds = ['threshold', 'regression', 'covariate']
const specs = {
  drift: [0, [...schedule, 'slope', 'flip'], drift],
  thresholdDrift: [0, [...schedule, 'kind', 'threshold', 'nextThreshold', 'flip'], drift],
  regressionDrift: [0, [...schedule, 'kind', 'slope', 'nextSlope', 'noise'], drift],
  covariateDrift: [0, [...schedule, 'kind', 'slope', 'shift', 'flip'], drift],
  sequence: [1, ['length', 'channels', 'channel', 'width', 'amplitude', 'noise'], sequence],
  grouped: [2, groupKeys, grouped],
  longitudinal: [3, [...groupKeys, 'visits', 'subjectSd', 'timeSlope', 'effect', 'heterogeneity',
    'missing', 'dropout', 'assignment'], longitudinal]
}
const sequenceKeys = ['delay', 'distractors', 'distractorAmplitude']
function extended(options) {
  return options && sequenceKeys.some(key => Object.hasOwn(options, key))
}
function driftEntry(options) {
  if (!options || !Object.hasOwn(options, 'kind')) return 'drift'
  if (!driftKinds.includes(options.kind)) throw invalid('Unknown drift kind')
  return options.kind + 'Drift'
}
function version(name, options) {
  if (name === 'longitudinal' || (name === 'drift' && driftEntry(options) !== 'drift')) return 8
  return name === 'sequence' && extended(options) ? 6 : 5
}
async function create(Type, name, options) {
  const entry = name === 'drift' ? driftEntry(options) : name
  const [kind, baseKeys, draw] = specs[entry]
  const extra = name === 'sequence' && extended(options)
  const keys = extra ? [...baseKeys, ...sequenceKeys] : baseKeys
  fields(options, keys)
  const params = { ...entries[entry].params, ...(extra && components.sequenceExtras), ...options }
  const config = keys.map(k => {
    if (k === 'kind') return driftKinds.indexOf(params.kind) + 1
    if (k === 'assignment') return ['group', 'subject'].indexOf(params.assignment)
    return params[k]
  })
  if (!config.every(Number.isFinite)) throw invalid('Expected finite ' + name + ' parameters')
  const m = await engine()
  buffers(m, [config], ptr => {
    if (!m._wg_benchmark_check(kind, ptr, config.length)) throw invalid(m.UTF8ToString(m._wg_error()))
  })
  return new Type(engine, m, { version: version(name, params), generator: name, params }, config, draw)
}

class Benchmark {
  #module
  #config
  #recipe
  #draw
  constructor(token, m, recipe, config, draw) {
    if (token !== engine) throw invalid('Use the generator create() method')
    this.#draw = draw
    this.#module = m
    this.#recipe = recipe
    this.#config = config
  }
  get recipe() { return clone(this.#recipe) }
  dispose() { this.#module = null }
  sample(units, options = {}) {
    const m = active(this.#module)
    const metadata = { recipe: this.recipe, ...sampleOptions(options) }
    return this.#draw(m, this.#config, metadata, units)
  }
}

function drift(m, config, metadata, n) {
  const { offset, sampleSeed, recipe: { params: { kind } } } = metadata
  const cols = kind === 'threshold' ? 3 : 1
  if (!Number.isInteger(n) || n < 1 || n * (cols + 4) > 33554432 || n + offset > 4294967296) throw invalid('Invalid drift row range')
  return buffers(m, [config, n * cols, 4 * n], (cfg, x, out) => {
    if (!m._wg_drift_extended(cfg, config.length, n, cols, sampleSeed, offset, x, out)) throw invalid(m.UTF8ToString(m._wg_error()))
    const regression = kind === 'regression', mix = column(m, out, n, 3)
    const truth = regression
      ? { mean: column(m, out, n, 1), slope: column(m, out, n, 2), mix }
      : { cleanTarget: column(m, out, n, 1, Int32Array), probability: column(m, out, n, 2), mix }
    return { X: matrix(column(m, x, n * cols, 0), n, cols), y: column(m, out, n, 0, regression ? Float64Array : Int32Array), truth, metadata: { ...metadata, nSamples: n } }
  })
}

function sequence(m, config, metadata, pairs) {
  const { offset, sampleSeed, recipe: { params: { length, channels } } } = metadata
  if (!Number.isInteger(pairs) || pairs < 1 || pairs + offset > 2147483648 ||
      2 * pairs * (length * channels + 3) > 33554432) throw invalid('Invalid pair range or allocation exceeds 256 MiB')
  const n = 2 * pairs, cells = n * length * channels
  return buffers(m, [config, cells, 3 * n], (cfg, x, out) => {
    const sample = config.length === 9 ? m._wg_sequence_extended : m._wg_sequence_sample
    if (!sample(cfg, pairs, sampleSeed, offset, x, out)) throw invalid(m.UTF8ToString(m._wg_error()))
    const X = { data: column(m, x, cells, 0), shape: [n, length, channels] }
    const truth = { start: column(m, out, n, 2, Int32Array) }
    const { delay, channel } = metadata.recipe.params
    if (delay) {
      truth.responseStart = truth.start.map(t => t + delay)
      truth.responseChannel = (channel + 1) % channels
    }
    return {
      X, y: column(m, out, n, 0, Int32Array), groups: column(m, out, n, 1, Int32Array),
      truth, metadata: { ...metadata, pairs, nSamples: n }
    }
  })
}

function grouped(m, config, metadata, sizes) {
  const { offset, sampleSeed } = metadata
  const n = groupRows(sizes, offset)
  return buffers(m, [config, sizes, n, 4 * n], (cfg, counts, x, out) => {
    if (!m._wg_grouped_sample(cfg, counts, sizes.length, n, sampleSeed, offset, x, out)) throw invalid(m.UTF8ToString(m._wg_error()))
    return {
      X: matrix(column(m, x, n, 0), n, 1), y: column(m, out, n, 0), groups: column(m, out, n, 1, Int32Array),
      truth: { groupMean: column(m, out, n, 2), populationMean: column(m, out, n, 3) },
      metadata: { ...metadata, groupSizes: Array.from(sizes), nSamples: n }
    }
  })
}

function longitudinal(m, config, metadata, sizes) {
  const { offset, sampleSeed, recipe: { params: { visits } } } = metadata
  const n = groupRows(sizes, offset, 16 * visits) * visits
  return buffers(m, [config, sizes, n * 2, n * 13], (cfg, counts, x, out) => {
    if (!m._wg_longitudinal_sample(cfg, counts, sizes.length, n, sampleSeed, offset, x, out)) throw invalid(m.UTF8ToString(m._wg_error()))
    const read = (j, Type) => column(m, out, n, j, Type)
    return {
      X: matrix(column(m, x, n * 2, 0), n, 2), y: read(0), groups: read(1, Int32Array),
      subjects: read(2), treatment: read(3, Int32Array),
      truth: { populationMean: read(4), groupMean: read(5), subjectMean: read(6),
        y0: read(7), y1: read(8), effect: read(9), missing: read(10, Uint8Array), dropped: read(11, Uint8Array),
        observationProbability: read(12) },
      metadata: { ...metadata, groupSizes: Array.from(sizes), nSamples: n }
    }
  })
}

class DriftGenerator extends Benchmark {
  static create(options = {}) { return create(DriftGenerator, 'drift', options) }
  static async fromRecipe(recipe) { return DriftGenerator.create(replay(recipe, 'drift', version('drift', recipe?.params))) }
}
class SequenceGenerator extends Benchmark {
  static create(options = {}) { return create(SequenceGenerator, 'sequence', options) }
  static async fromRecipe(recipe) { return SequenceGenerator.create(replay(recipe, 'sequence', version('sequence', recipe?.params))) }
}
class GroupedGenerator extends Benchmark {
  static create(options = {}) { return create(GroupedGenerator, 'grouped', options) }
  static async fromRecipe(recipe) { return GroupedGenerator.create(replay(recipe, 'grouped', 5)) }
}
class LongitudinalGenerator extends Benchmark {
  static create(options = {}) { return create(LongitudinalGenerator, 'longitudinal', options) }
  static async fromRecipe(recipe) { return LongitudinalGenerator.create(replay(recipe, 'longitudinal', 8)) }
}
module.exports = { DriftGenerator, SequenceGenerator, GroupedGenerator, LongitudinalGenerator }
