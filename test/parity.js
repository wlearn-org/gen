const { Generator, generators } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
async function main() {
  const cases = []
  const scenarios = generators.map(name => ({ name, params: {} })).concat([
    { name: 'regression', params: { nFeatures: 64, nInformative: 7, correlation: 0.999999, noise: 1e-8, seed: 0xffffffff } },
    { name: 'classification', params: { nFeatures: 8, nInformative: 3, nClasses: 5, seed: 0xffffffff } },
    { name: 'moons', params: { noise: 0.3 } },
    { name: 'spirals', params: { cycles: 10000, noise: 0.01 } },
    { name: 'blobs', params: { nFeatures: 4, nClasses: 7, clusterStd: 0.001, separation: 1e6 } },
    { name: 'peak', params: { nFeatures: 1, noise: 5 } },
    ...['gaussian', 'laplace', 'logistic', 'exponential', 'studentT'].map(noiseDistribution => ({ name: 'regression', params: { noiseDistribution, noise: 2, noiseSlope: 0.7, intercept: 5, interaction: -2 } })),
    ...['blobs', 'ringnorm', 'twonorm', 'threenorm'].map(name => ({ name, params: { sampling: 'iid', noise: 0.4, classWeights: name === 'blobs' ? [7, 2, 1] : [9, 1] } })),
    { name: 'moons', params: { sampling: 'iid', classWeights: [0, 1] } }
  ])
  for (const { name, params } of scenarios) {
    const g = await Generator.create(name, params)
    try {
      const d = g.sample(37, { seed: 42 })
      const query = params.noiseDistribution ? {
        mean: Array.from(g.mean(d.X)), scale: Array.from(g.noiseScale(d.X)),
        quantiles: Array.from(g.quantiles(d.X, [1e-12, 0.1, 0.5, 0.9, 1 - 1e-12]).data)
      } : null
      cases.push({ name, recipe: g.recipe, parameters: Array.from(g.parameters), probabilities: d.truth.probabilities ? Array.from(d.truth.probabilities.data) : null, X: Array.from({ length: 37 }, (_, i) => Array.from(d.X.data.slice(i * d.X.cols, (i + 1) * d.X.cols))), y: Array.from(d.y), clean: Array.from(d.truth.cleanTarget), query })
    } finally { g.dispose() }
  }
  console.log(JSON.stringify(cases))
}
main().catch(error => { console.error(error); process.exitCode = 1 })
