const { TableGenerator } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
async function main() {
  const cases = []
  for (const functionName of ['linear', 'quadratic', 'sine', 'step', 'product']) {
    const columns = [
      { name: 'x' }, { name: 'u', distribution: 'uniform', parents: { x: 2 }, function: functionName },
      { name: 'log', distribution: 'lognormal', scale: .5 }, { name: 'exp', distribution: 'exponential' },
      { name: 'count', distribution: 'poisson', rate: 100 }, { name: 'bit', distribution: 'binary', parents: { x: 2 } },
      { name: 'rank', distribution: 'ordinal', weights: [0, 3, 1] },
      { name: 'city', distribution: 'categorical', categories: ['東京', 'Paris', ''], missing: { mechanism: 'mar', driver: 'x', rate: .3 } },
      { name: 'self', missing: { mechanism: 'mnar', rate: .2 } }, { name: 'random', missing: { mechanism: 'mcar', rate: .7 } }
    ]
    const g = await TableGenerator.create(columns)
    try {
      const d = g.sample(101, { seed: 42, offset: 12 })
      cases.push({ recipe: g.recipe, ...Object.fromEntries(['values', 'structuralMean', 'missingProbability'].map(k => [k, Array.from(d.truth[k].data)])), missing: Array.from(d.truth.missing), schema: d.X.schema, strings: d.X.columns.map((c, i) => d.X.schema[i].dtype === 'utf8' ? c.data : null) })
    } finally { g.dispose() }
  }
  console.log(JSON.stringify(cases))
}
main().catch(e => { console.error(e); process.exitCode = 1 })
