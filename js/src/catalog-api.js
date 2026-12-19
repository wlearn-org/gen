const { entries, preset } = require('./catalog.js')
const { plain, invalid, uint32 } = require('./runtime.js')

function entry(name) {
  if (typeof name !== 'string' || !Object.hasOwn(entries, name)) throw invalid('Unknown catalog entry')
  return entries[name]
}

function catalogAPI(api) {
  // Presets such as electricity, uplift and bayesError resolve to the recipe
  // of their underlying generator. Replay must never reapply preset defaults.
  const constructors = {
    table: api.TableGenerator, clusters: api.ClusterGenerator, survival: api.SurvivalGenerator,
    drift: api.DriftGenerator, grouped: api.GroupedGenerator, sequence: api.SequenceGenerator,
    ranking: api.RankingGenerator, longitudinal: api.LongitudinalGenerator, series: api.SeriesGenerator,
    function: api.FunctionGenerator, sparse: api.SparseGenerator, shift: api.ShiftGenerator
  }
  async function fromRecipe(recipe) {
    const name = recipe?.generator
    if (api.generators.includes(name)) return api.Generator.fromRecipe(recipe)
    if (typeof name !== 'string' || !Object.hasOwn(constructors, name)) throw invalid('Unknown recipe generator')
    return constructors[name].fromRecipe(recipe)
  }

  async function create(name, overrides = {}) {
    const { generator, processSeed } = entry(name)
    const p = preset(name, generator, overrides)
    if (!processSeed && Object.hasOwn(p, 'seed')) throw invalid(name + ' has no process seed')
    switch (generator) {
      case 'dense': return api.Generator.create(name, p)
      case 'table': {
        const { columns, ...options } = p
        return api.TableGenerator.create(columns, options)
      }
      case 'uplift': return api.TableGenerator.uplift(p)
      case 'clusters': {
        const { centers, ...options } = p
        return api.ClusterGenerator.create(centers, options)
      }
      case 'bayesError': {
        const { error, ...options } = p
        return api.ClusterGenerator.fromBayesError(error, options)
      }
      case 'survival': {
        const { coefficients, ...options } = p
        return api.SurvivalGenerator.create(coefficients, options)
      }
      case 'contaminate': throw invalid('Use sample with a matrix for contamination')
      default: return constructors[generator].create(p)
    }
  }

  async function sample(name, size, options) {
    const { unit, generator, sample: defaults } = entry(name)
    // A dense matrix descriptor is also a plain object. In the matrix slot
    // it always supplies data, even when the caller omits all options.
    if (unit !== 'matrix' && plain(size)) {
      if (options !== undefined) throw invalid('Pass options only once')
      options = size
      size = undefined
    }
    if (options === undefined) options = {}
    if (!plain(options)) throw invalid('Expected sample options')
    const { seed = 0, processSeed, offset, ...params } = options
    const draw = { seed: uint32(seed, 'seed') }
    if (unit === 'matrix') {
      if (size == null || processSeed !== undefined || offset !== undefined) {
        throw invalid('Contamination requires a matrix without offset or processSeed')
      }
      return api.contaminate(size, { ...preset(name, generator, params), ...draw })
    }
    if (processSeed !== undefined) params.seed = processSeed
    if (offset !== undefined) draw.offset = uint32(offset, 'offset')
    if (unit === 'ticks' && size !== undefined) throw invalid('Use history and horizon for a series')
    const keys = unit === 'ticks' ? ['history', 'horizon', 'levels']
      : generator === 'table' || generator === 'uplift' ? ['interventions'] : []
    for (const key of keys) {
      if (Object.hasOwn(params, key)) {
        draw[key] = params[key]
        delete params[key]
      }
    }
    const g = await create(name, params)
    try {
      if (unit === 'ticks') return g.sample({ ...defaults, ...draw })
      if (size === undefined) size = defaults.nSamples ?? defaults.groupSizes ?? defaults.pairs
      return g.sample(size, draw)
    } finally { g.dispose() }
  }
  return { create, sample, fromRecipe }
}

module.exports = { catalogAPI }
