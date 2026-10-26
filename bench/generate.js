const os = require('node:os')
const { performance } = require('node:perf_hooks')
const { Generator, generators, TableGenerator, ClusterGenerator, contaminate } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
async function main() {
  const results = []
  for (const name of generators) {
    const start = performance.now()
    const g = await Generator.create(name)
    const createMs = performance.now() - start
    try {
      g.sample(100)
      const timings = []
      for (let seed = 0; seed < 5; seed++) {
        const start = performance.now()
        g.sample(10000, { seed })
        timings.push(performance.now() - start)
      }
      timings.sort((a, b) => a - b)
      results.push({ name, rows: 10000, createMs, medianMs: timings[2] })
    } finally { g.dispose() }
  }
  const columns = [...Array.from({ length: 8 }, (_, i) => ({ name: 'x' + i })), { name: 'city', distribution: 'categorical', categories: ['Paris', '東京', ''] }, { name: 'y', parents: { x0: 2, x1: 1 }, scale: .2 }]
  const cases = [
    ['mixed_table', () => TableGenerator.create(columns, { targets: ['y'] })],
    ['correlated_table', () => TableGenerator.create(Array.from({ length: 10 }, (_, i) => ({ name: 'x' + i })), { correlation: Array.from({ length: 10 }, (_, i) => Array.from({ length: 10 }, (_, j) => i === j ? 1 : .5)) })],
    ['student_clusters', () => ClusterGenerator.create([new Array(10).fill(0), new Array(10).fill(3)], { df: 5 })],
    ['student_response', () => Generator.create('regression', { noise: 1, noiseDistribution: 'studentT' })]
  ]
  for (const [name, create] of cases) {
    const start = performance.now(), g = await create(), createMs = performance.now() - start
    try {
      g.sample(100)
      const timings = []
      let d
      for (let seed = 0; seed < 5; seed++) {
        const start = performance.now()
        d = g.sample(10000, { seed })
        timings.push(performance.now() - start)
      }
      results.push({ name, rows: 10000, createMs, medianMs: timings.sort((a, b) => a - b)[2], recipe: g.recipe })
      if (name === 'student_clusters') {
        for (const kind of ['global', 'local', 'dependency', 'cluster']) {
          await contaminate(g.sample(100).X, { kind })
          const timings = []
          for (let seed = 0; seed < 5; seed++) {
            const start = performance.now()
            await contaminate(d.X, { kind, seed })
            timings.push(performance.now() - start)
          }
          results.push({ name: 'contaminate_' + kind, rows: 10000, cols: 10, medianMs: timings.sort((a, b) => a - b)[2] })
        }
      }
    } finally { g.dispose() }
  }
  console.log(JSON.stringify({ node: process.version, cpu: os.cpus()[0].model, results }, null, 2))
}
main().catch(error => { console.error(error); process.exitCode = 1 })
