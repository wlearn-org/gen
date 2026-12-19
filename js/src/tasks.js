const { engine, invalid, fields, queryMatrix, vector, sampleOptions, replay, active,
  clone, matrix, buffers, column, groupRows } = require('./runtime.js')

class SurvivalGenerator {
  #module
  #config
  #recipe
  constructor(token, m, config, params) {
    if (token !== engine) throw invalid('Use await SurvivalGenerator.create(coefficients, options)')
    this.#module = m
    this.#config = config
    this.#recipe = { version: 4, generator: 'survival', params }
  }
  static async create(coefficients, options = {}) {
    fields(options, ['shape', 'scale', 'censoring', 'endTime', 'changeTime', 'afterScale', 'afterCoefficients'])
    const beta = vector(coefficients, 128, 'coefficients')
    const { shape = 1, scale = 1, endTime, changeTime, afterScale } = options
    const params = { coefficients: beta, shape, scale }
    const positive = v => Number.isFinite(v) && v > 0
    if (!positive(shape) || !positive(scale)) throw invalid('Shape and scale must be positive')
    if (endTime !== undefined) {
      if (!positive(endTime)) throw invalid('Expected a positive endTime')
      params.endTime = endTime
    }
    if (options.censoring !== undefined) {
      const range = vector(options.censoring, 2, 'censoring bounds')
      if (range.length !== 2 || range[0] < 0 || range[1] <= range[0]) throw invalid('Expected 0 <= censoring min < max')
      params.censoring = range
    }
    if (changeTime !== undefined || afterScale !== undefined || options.afterCoefficients !== undefined) {
      const after = vector(options.afterCoefficients, 128, 'second-period coefficients')
      if (after.length !== beta.length || !positive(changeTime) || !positive(afterScale)) throw invalid('Incomplete rate change')
      Object.assign(params, { changeTime, afterScale, afterCoefficients: after })
    }
    const config = [shape, scale, ...(params.censoring ?? [0, 0]), endTime ?? 0, changeTime ?? 0,
      afterScale ?? 0, ...beta, ...(params.afterCoefficients ?? [])]
    const m = await engine()
    buffers(m, [config], ptr => {
      if (!m._wg_survival_check(ptr, beta.length)) throw invalid(m.UTF8ToString(m._wg_error()))
    })
    return new SurvivalGenerator(engine, m, config, params)
  }
  static async fromRecipe(recipe) {
    const { coefficients, ...options } = replay(recipe, 'survival')
    return SurvivalGenerator.create(coefficients, options)
  }
  get recipe() { return clone(this.#recipe) }
  sample(n, options = {}) {
    const m = active(this.#module), p = this.#recipe.params.coefficients.length
    const { sampleSeed, offset } = sampleOptions(options)
    if (!Number.isInteger(n) || n < 1 || n * (p + 5) > 33554432 || n + offset > 4294967296) throw invalid('Invalid row range or allocation exceeds 256 MiB')
    return buffers(m, [this.#config, n * p, 5 * n], (config, x, out) => {
      if (!m._wg_survival_sample(config, p, n, sampleSeed, offset, x, out)) throw invalid(m.UTF8ToString(m._wg_error()))
      return {
        X: matrix(column(m, x, n * p, 0), n, p),
        y: { time: column(m, out, n, 0), event: column(m, out, n, 1, Int32Array) },
        truth: { eventTime: column(m, out, n, 2), censorTime: column(m, out, n, 3), logRisk: column(m, out, n, 4) },
        metadata: { recipe: this.recipe, sampleSeed, offset, nSamples: n }
      }
    })
  }
  survival(X, times) { return this.#evaluate(X, times, 0) }
  cumulativeHazard(X, times) { return this.#evaluate(X, times, 1) }
  hazard(X, times) { return this.#evaluate(X, times, 2) }
  quantiles(X, levels) { return this.#evaluate(X, levels, 3) }
  #evaluate(X, grid, op) {
    const m = active(this.#module), p = this.#recipe.params.coefficients.length
    const values = vector(grid, 1024, 'times or levels'), k = values.length
    const { rows: n, data } = queryMatrix(X, p, k)
    return buffers(m, [this.#config, data, values, n * k], (config, x, v, out) => {
      if (!m._wg_survival_evaluate(config, p, x, n, op, v, k, out)) throw invalid(m.UTF8ToString(m._wg_error()))
      return matrix(column(m, out, n * k, 0), n, k)
    })
  }
  dispose() { this.#module = null }
}

class RankingGenerator {
  #module
  #recipe
  constructor(token, m, params) {
    if (token !== engine) throw invalid('Use await RankingGenerator.create(options)')
    this.#module = m
    this.#recipe = { version: 4, generator: 'ranking', params }
  }
  static async create(options = {}) {
    fields(options, ['thresholds', 'noise'])
    const { thresholds = [-.7, 0, .7], noise = 0 } = options
    const cuts = vector(thresholds, 31, 'thresholds')
    if (cuts.some((t, i) => i && t <= cuts[i - 1]) || !Number.isFinite(noise) || noise < 0) throw invalid('Expected increasing thresholds and nonnegative noise')
    return new RankingGenerator(engine, await engine(), { thresholds: cuts, noise })
  }
  static async fromRecipe(recipe) { return RankingGenerator.create(replay(recipe, 'ranking')) }
  get recipe() { return clone(this.#recipe) }
  sample(sizes, options = {}) {
    const m = active(this.#module), { noise, thresholds } = this.#recipe.params
    const { sampleSeed, offset } = sampleOptions(options)
    const n = groupRows(sizes, offset)
    return buffers(m, [sizes, thresholds, n * 2, n * 3], (groups, cuts, x, out) => {
      if (!m._wg_ranking_sample(groups, sizes.length, n, sampleSeed, offset, cuts, thresholds.length, noise, x, out)) throw invalid(m.UTF8ToString(m._wg_error()))
      return {
        X: matrix(column(m, x, 2 * n, 0), n, 2),
        y: column(m, out, n, 0, Int32Array), groups: column(m, out, n, 1, Int32Array),
        truth: { score: column(m, out, n, 2) },
        metadata: { recipe: this.recipe, sampleSeed, offset, nSamples: n, groupSizes: Array.from(sizes) }
      }
    })
  }
  dispose() { this.#module = null }
}
module.exports = { SurvivalGenerator, RankingGenerator }
