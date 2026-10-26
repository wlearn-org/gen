const { ClusterGenerator, contaminate } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
async function main() {
  const cases = []
  for (const df of [0, 3, 6, 100]) {
    const g = await ClusterGenerator.create([[0, 0], [3, 4]], { df, weights: [1, 5], lines: [[1, 2], [0, 0]], covariances: [[[1, .5], [.5, 2]], [[.2, -.1], [-.1, .5]]] })
    try {
      const d = g.sample(201, { seed: 981, offset: 1023 }), contamination = {}
      for (const kind of ['global', 'local', 'dependency', 'cluster']) {
        const a = await contaminate(d.X, { kind, rate: .3, seed: 45 })
        contamination[kind] = { X: Array.from(a.X.data), affected: Array.from(a.truth.affected) }
      }
      cases.push({ recipe: g.recipe, X: Array.from(d.X.data), y: Array.from(d.y), contamination })
    } finally { g.dispose() }
  }
  console.log(JSON.stringify(cases))
}
main().catch(e => { console.error(e); process.exitCode = 1 })
