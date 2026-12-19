// Optional Wlearn integration. This is a fixed synthetic scenario, with
// independent test draws and a feature budget set before seeing the support.
const { Generator, sweep } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
const { FeatureSelector } = require('@wlearn/select')
const { RFModel } = require('@wlearn/rf')

function r2(y, prediction) {
  const mean = y.reduce((s, v) => s + v, 0) / y.length
  const rss = y.reduce((s, v, i) => s + (v - prediction[i]) ** 2, 0)
  return 1 - rss / y.reduce((s, v) => s + (v - mean) ** 2, 0)
}

async function main() {
  const results = []
  const generator = await Generator.create('regression', {
    nFeatures: 48, nInformative: 5, shuffleSeed: 17, targetR2: .5, seed: 2
  })
  try {
    const settings = { sample: 500, seeds: [0, 1, 2, 3, 4] }
    for await (const { data, seed, value } of sweep(generator, 'targetR2', [.05, .25, .5, .9], settings)) {
      const process = await Generator.fromRecipe(data.metadata.recipe)
      const selector = await FeatureSelector.create({ method: 'correlation', nFeatures: 8 })
      const model = await RFModel.create({ task: 'regression', nEstimators: 40, seed: 11 })
      try {
        const test = process.sample(3000, { seed: seed + 100 })
        selector.fit(data.X, data.y)
        model.fit(selector.transform(data.X), data.y)
        const prediction = model.predict(selector.transform(test.X))
        const support = new Set(data.truth.informativeFeatures)
        const hits = selector.getSupport().filter(j => support.has(j)).length
        results.push({
          targetR2: value, seed, recall: hits / support.size,
          modelR2: r2(test.y, prediction), oracleR2: r2(test.y, test.truth.cleanTarget)
        })
      } finally { model.dispose(); selector.dispose(); process.dispose() }
    }
    console.log(JSON.stringify({ recipe: generator.recipe, results }, null, 2))
  } finally { generator.dispose() }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
