const { entries, preset } = require('./catalog.js')
const { plain, fields, invalid } = require('./runtime.js')

function entry(name) {
  if (typeof name !== 'string' || !Object.hasOwn(entries, name)) throw invalid('Unknown catalog entry')
  return entries[name]
}

// Resolve a named example once. Keep process validation and recipe versions
// with each existing constructor, including the two derived factories.
function catalogAPI(api) {
  const constructors = {
    drift: api.DriftGenerator, grouped: api.GroupedGenerator, sequence: api.SequenceGenerator,
    ranking: api.RankingGenerator, longitudinal: api.LongitudinalGenerator, series: api.SeriesGenerator,
    function: api.FunctionGenerator, sparse: api.SparseGenerator, shift: api.ShiftGenerator
  }
  async function fromCatalog(name, overrides = {}) {
    const { generator } = entry(name)
    const p = preset(name, generator, overrides)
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
      case 'contaminate': throw invalid('Use sampleCatalog with a matrix for contamination')
      default: return constructors[generator].create(p)
    }
  }

  async function sampleCatalog(name, options = {}) {
    fields(options, ['params', 'sample', 'seed', 'offset'])
    const { unit, sample: defaults } = entry(name)
    const { params = {}, seed = 0, sample, offset } = options
    if (unit === 'matrix') {
      if (sample == null || offset !== undefined || !plain(params) || Object.hasOwn(params, 'seed')) {
        throw invalid('Contamination requires a matrix, with seed provided separately')
      }
      return api.contaminate(sample, { ...preset(name, 'contaminate', params), seed })
    }
    const draw = offset === undefined ? { seed } : { seed, offset }
    const g = await fromCatalog(name, params)
    try {
      if (unit === 'ticks') {
        if (sample !== undefined) fields(sample, ['history', 'horizon', 'levels'])
        return g.sample({ ...defaults, ...sample, ...draw })
      }
      const size = sample === undefined ? defaults.nSamples ?? defaults.groupSizes ?? defaults.pairs : sample
      return g.sample(size, draw)
    } finally { g.dispose() }
  }
  return { fromCatalog, sampleCatalog }
}

module.exports = { catalogAPI }
