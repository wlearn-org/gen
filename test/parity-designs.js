const { create, capabilities, sample } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
async function main() {
  const cases = []
  for (const [name, params] of [
    ['blobs', { nClasses: 7, shuffleSeed: 12 }],
    ['classification', { prevalence: [.6, .25, .15], strength: 4, correlation: .7, shuffleSeed: 11,
      labelTransition: [[.9, .1, 0], [.2, .8, 0], [.1, .2, .7]] }],
    ['classification', { prevalence: [.001, .2, .3, .499], nInformative: 2, seed: 8 }],
    ['classification', { prevalence: .001, strength: 4, correlation: .7, shuffleSeed: 11,
      labelTransition: [[.9, .1], [.2, .8]] }],
    ...['mixed', 'polynomial', 'additive', 'fourier', 'piecewise'].map(family => ['randomFunction', { family, seed: 33 }]),
    ['randomBoundary', { maxInteraction: 4 }], ['sparseRegression', { distribution: 'uniform' }],
    ['sparseClassification', { distribution: 'powerLaw' }],
    ...['shortcut', 'covariate', 'concept', 'label', 'corruption', 'missingness', 'extrapolation']
      .map(kind => [kind + 'Shift', { domain: 'target' }])
  ]) {
    const g = await create(name, params)
    try {
      const { seed: processSeed, ...options } = params
      const d = await sample(name, 37, { ...options, processSeed, seed: 42, offset: 77 })
      const credit = g.contributions?.(d.X)
      cases.push({ name, d, credit, capabilities: capabilities(g) })
    } finally { g.dispose() }
  }
  console.log(JSON.stringify(cases, (_, v) => ArrayBuffer.isView(v) ? Array.from(v) : v))
}
main().catch(e => { console.error(e); process.exitCode = 1 })
