// Optional Wlearn consumers. Keep model dependencies out of the Gen package.
const assert = require('node:assert/strict')
const { SurvivalGenerator, RankingGenerator } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
const { CoxPH } = require('@wlearn/survival')
const { XGBRanker } = require('@wlearn/xgboost')
const { resolveCv, ndcg } = require('@wlearn/core')

async function main() {
  const gen = await SurvivalGenerator.create([.6, -.4], { scale: 4, shape: 1.4, censoring: [2, 8] })
  const model = await CoxPH.create({ lambda: .01 })
  try {
    const train = gen.sample(2500, { seed: 11 }), val = gen.sample(500, { seed: 12 })
    const times = [.5, 1, 2, 3, 4]
    const predicted = model.fit(train.X, train.y).predictSurvival(val.X, times)
    const exact = gen.survival(val.X, times)
    assert.equal(predicted.data.length, exact.data.length)
    const mae = predicted.data.reduce((sum, v, i) => sum + Math.abs(v - exact.data[i]), 0) / exact.data.length
    assert(mae < .1)
    console.log('CoxPH survival MAE', mae)
  } finally { model.dispose(); gen.dispose() }
  const ranking = await RankingGenerator.create()
  const ranker = await XGBRanker.create({ numRound: 20, max_depth: 4, eta: .2, seed: 11 })
  try {
    const sizes = Array.from({ length: 100 }, (_, i) => i % 10 + 3)
    const train = ranking.sample(sizes), val = ranking.sample(sizes, { offset: sizes.length })
    const folds = resolveCv(5, train.y, { task: 'ranking', groups: train.groups, seed: 11, requireComplete: true })
    for (const fold of folds) {
      const ids = new Set(Array.from(fold.train, i => train.groups[i]))
      assert(!Array.from(fold.test, i => train.groups[i]).some(id => ids.has(id)))
    }
    ranker.fit(train.X, train.y, { groups: train.groups })
    const options = { groups: val.groups, k: 3 }
    const ideal = ndcg(val.y, val.truth.score, options)
    const score = ranker.score(val.X, val.y, options)
    assert(Math.abs(ideal - 1) < 1e-12 && score >= 0 && score <= ideal + 1e-12)
    console.log('Grouped folds', folds.length, 'XGBRanker NDCG@3', score, 'ideal', ideal)
  } finally { ranker.dispose(); ranking.dispose() }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
