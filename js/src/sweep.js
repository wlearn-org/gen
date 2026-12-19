const { invalid, fields, plain, uint32, arrayOf } = require('./runtime.js')

// Follow an existing recipe field only. Keep the public recipe spelling in
// both languages, including numeric path segments for array entries.
function replace(params, path, value) {
  let obj = params
  for (const [i, key] of path.entries()) {
    if ((!plain(obj) && !Array.isArray(obj)) || !Object.hasOwn(obj, key) ||
        (Array.isArray(obj) && !/^(0|[1-9][0-9]*)$/.test(key))) {
      throw invalid('Unknown sweep parameter')
    }
    if (i === path.length - 1) obj[key] = value
    else obj = obj[key]
  }
}

// Advance the rightmost axis first. Never allocate the Cartesian product.
async function * sweepGrid(generator, axes, options) {
  fields(options, ['sample', 'seeds', 'offset'])
  const { seeds = [0] } = options
  const sample = structuredClone(options.sample)
  if (!plain(axes) || !Object.keys(axes).length || !Array.isArray(seeds) || !seeds.length) throw invalid('Expected axes and seeds')
  const keys = Object.keys(axes)
  const paths = keys.map(key => {
    if (!key || !arrayOf(axes[key], v => v !== undefined) || !axes[key].length ||
        keys.some(other => other.startsWith(key + '.'))) throw invalid('Expected nonempty, disjoint axes')
    return key.split('.')
  })
  const repeats = Array.from(seeds, seed => uint32(seed, 'seed'))
  if (new Set(repeats).size !== repeats.length) throw invalid('Expected distinct seeds')
  const series = generator.recipe.generator === 'series'
  if (series && (!plain(sample) || Object.hasOwn(sample, 'seed'))) throw invalid('Pass sample seeds via seeds')
  if (series && Object.hasOwn(sample, 'offset') && Object.hasOwn(options, 'offset')) throw invalid('Provide offset only once')
  const draw = Object.hasOwn(options, 'offset') ? { offset: uint32(options.offset, 'offset') } : {}
  const choices = keys.map(key => structuredClone(axes[key]))
  const indices = keys.map(() => 0)
  for (;;) {
    const recipe = generator.recipe
    const values = Object.fromEntries(keys.map((key, i) => {
      const value = choices[i][indices[i]]
      replace(recipe.params, paths[i], value)
      return [key, value]
    }))
    const process = await generator.constructor.fromRecipe(recipe)
    try {
      for (const seed of repeats) {
        const data = series ? process.sample({ ...sample, ...draw, seed }) : process.sample(sample, { ...draw, seed })
        yield { values: structuredClone(values), seed, data }
      }
    } finally { process.dispose() }
    let i = keys.length - 1
    while (i >= 0 && ++indices[i] === choices[i].length) indices[i--] = 0
    if (i < 0) return
  }
}

async function * sweep(generator, parameter, values, options) {
  if (typeof parameter !== 'string') throw invalid('Expected a parameter path')
  for await (const row of sweepGrid(generator, { [parameter]: values }, options)) {
    yield { value: row.values[parameter], seed: row.seed, data: row.data }
  }
}

module.exports = { sweep, sweepGrid }
