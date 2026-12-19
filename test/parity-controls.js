const { Generator } = require(process.env.WLEARN_GEN_PACKAGE || '../js')

async function main() {
  const cases = []
  for (const [name, params] of [
    ...['regression', 'peak', 'friedman1', 'friedman2', 'friedman3'].map(name =>
      [name, { targetR2: .63, noiseSlope: .4, noiseDistribution: 'laplace' }]),
    ['regression', { correlation: .7, interaction: -2, snr: 3, seed: 42 }],
    ['classification', { nClasses: 3, labelTransition: [[.2, .5, .3], [0, 1, 0], [.2, 0, .8]] }],
    ['blobs', { nClasses: 2, sampling: 'iid', labelTransition: [[.6, .4], [.05, .95]] }],
    ['xor', { labelTransition: [[0, 1], [1, 0]] }]
  ]) {
    const g = await Generator.create(name, { ...params, shuffleSeed: 0xffffffff })
    try {
      const { X, y, truth } = g.sample(97, { seed: 42 })
      cases.push({ recipe: g.recipe, X: X.data, y, truth })
    } finally { g.dispose() }
  }
  console.log(JSON.stringify(cases, (_, v) => ArrayBuffer.isView(v) ? Array.from(v) : v))
}
main().catch(e => { console.error(e); process.exitCode = 1 })
