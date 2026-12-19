const { catalog: entries, components } = require('../csrc/catalog.json')
const { plain, invalid } = require('./runtime.js')

function catalog() { return JSON.parse(JSON.stringify(entries)) }
function preset(name, generator, overrides) {
  if (typeof name !== 'string' || !Object.hasOwn(entries, name) || entries[name].generator !== generator || !plain(overrides)) {
    throw invalid('Expected a ' + generator + ' preset and options')
  }
  const params = { ...entries[name].params }
  for (const [k, v] of Object.entries(overrides)) {
    if (k === '__proto__') throw invalid('Invalid preset key')
    params[k] = plain(v) && plain(params[k]) ? { ...params[k], ...v } : v
  }
  return params
}
module.exports = { catalog, preset, components, entries }

// Query names are portable recipe vocabulary, including on Python.
function capabilities(process) {
  const { generator, params } = process.recipe
  const contract = require('../csrc/catalog.json').contracts
  const dense = entries[generator]?.generator === 'dense'
  let queries = [], offsetUnit = entries[generator]?.unit ?? 'rows'
  if (dense) {
    if (contract.mean.includes(generator)) queries = contract.regressionQueries
    if (generator === 'classification' || (params.sampling === 'iid' && contract.posterior.includes(generator))) {
      queries = contract.classQueries
    }
  } else if (generator === 'survival') queries = contract.survivalQueries
  else if (generator === 'function') queries = [params.task === 'classification' ? 'probabilities' : 'mean', 'contributions']
  else if (generator === 'series') offsetUnit = 'ticks'
  return { queries: queries.slice(), interventions: generator === 'table', offsetUnit }
}
module.exports.capabilities = capabilities
