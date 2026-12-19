const api = require(process.env.WLEARN_GEN_PACKAGE || '../js')
const assert = require('node:assert/strict')
async function main() {
  const cases = []
  for (const g of [
    await api.SurvivalGenerator.create([.6, -.4], { shape: 1.4, scale: 4, censoring: [2, 8], endTime: 6 }),
    await api.SurvivalGenerator.create([.7], { scale: 1 / .15, changeTime: 2, afterScale: 2, afterCoefficients: [-.7], censoring: [4, 12] }),
    await api.RankingGenerator.create({ thresholds: [-1, 0, .3], noise: .2 }),
    await api.TableGenerator.uplift(),
    await api.ClusterGenerator.fromBayesError(.12, { nFeatures: 3 })
  ]) {
    try {
      const d = g.sample(g instanceof api.RankingGenerator ? [1, 9, 6, 4] : 97, { seed: 0xffffffff, offset: 49 })
      const b = { recipe: g.recipe }
      if (g instanceof api.SurvivalGenerator) {
        Object.assign(b, {
          time: d.y.time, event: d.y.event, event_time: d.truth.eventTime, censor_time: d.truth.censorTime,
          log_risk: d.truth.logRisk, survival: g.survival(d.X, [3, 0, 1]).data,
          hazard: g.hazard(d.X, [3, 0, 1]).data, cumulative_hazard: g.cumulativeHazard(d.X, [3, 0, 1]).data,
          quantiles: g.quantiles(d.X, [.8, .2]).data
        })
      } else b.y = d.y
      if (g instanceof api.TableGenerator) {
        assert.deepEqual(d.X.schema.map(c => c.name), ['x'])
        Object.assign(b, { X: d.X.columns[0].data, treatment: d.treatment, values: d.truth.values.data })
      } else b.X = d.X.data
      if (g instanceof api.RankingGenerator) Object.assign(b, { score: d.truth.score, groups: d.groups })
      cases.push(b)
    } finally { g.dispose() }
  }
  console.log(JSON.stringify(cases, (k, v) => ArrayBuffer.isView(v) ? Array.from(v) : v))
}
main().catch(error => { console.error(error); process.exitCode = 1 })
