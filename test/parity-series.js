const api = require(process.env.WLEARN_GEN_PACKAGE || '../js')
const assert = require('node:assert/strict')
async function main() {
  const cases = []
  const custom = await api.SeriesGenerator.create({
    series: ['north', 'Málaga', '東京'], trend: { slope: .2, level: -10 },
    cycles: [{ amplitude: 3, phase: -.1, period: 4.5 }],
    residual: { phi: -.8, common: .7 },
    events: [{ kind: 'hinge', at: 9, effect: .25 }, { kind: 'pulse', at: 3, duration: 2, every: 4, effect: 1, knownFuture: true }],
    faults: [{ kind: 'spike', at: 8, effect: 7 }, { kind: 'gap', at: 12, duration: 5 }]
  })
  const processes = [custom, await api.SeriesGenerator.preset('intermittent', { demand: { persistence: .8 } })]
  const faults = [
    { kind: 'spike', at: 2, seriesId: '東京', effect: 3 },
    { kind: 'bias', at: 1, seriesId: '東京', duration: 16, effect: -1.5 },
    { kind: 'gap', at: 6, seriesId: 'north', duration: 2 },
    { kind: 'bias', at: 13, duration: 18, effect: 2 }
  ]
  for (const opts of [{ residual: { kind: 'arma', theta: -.2 }, link: 'log' }, { demand: { hazards: [.1, 1] } },
    { trend: { slopeSd: .02 }, residual: { kind: 'var', lag: [[.2, .4], [.1, -.3]] } },
    { trend: { levelSd: .1 }, residual: { kind: 'arma', theta: .2 }, link: 'log' }]) {
    processes.push(await api.SeriesGenerator.create({ series: ['north', '東京'], faults, ...opts }))
  }
  for (const [name, entry] of Object.entries(api.catalog())) {
    if (entry.generator === 'series') processes.push(await api.SeriesGenerator.preset(name))
  }
  for (const g of processes) {
    try {
      for (const seed of [0, 4294967295]) {
        const draw = { history: 12, horizon: 9, levels: [.95, .5, .05, .75], seed, offset: 4 }
        const { inputs, truth } = g.sample(draw)
        cases.push({ recipe: g.recipe, draw, truth, history: inputs.history.series, future: inputs.Xfuture?.data })
      }
    } finally { g.dispose() }
  }
  for (const [g, units] of [
    [await api.DriftGenerator.create({ position: 15, width: 7, period: 19, flip: .12 }), 101],
    [await api.DriftGenerator.create({ kind: 'threshold', threshold: 5, nextThreshold: 13, position: 20, period: 11, flip: .14 }), 101],
    [await api.DriftGenerator.create({ kind: 'regression', nextSlope: 2, position: 20, noise: 2.5 }), 101],
    [await api.DriftGenerator.create({ kind: 'covariate', shift: -2, position: 20, width: 0 }), 101],
    [await api.LongitudinalGenerator.create({ visits: 6, dropout: .2, missing: .15, slopeSd: .3, subjectSd: .2, heterogeneity: -1 }), [3, 2, 7]],
    [await api.LongitudinalGenerator.create({ visits: 2, assignment: 'subject', timeSlope: -.2 }), [2, 5]],
    [await api.SequenceGenerator.create({ channels: 3, channel: 2, noise: .6 }), 9],
    [await api.SequenceGenerator.create({ channels: 2, delay: 4, distractors: 3 }), 8],
    [await api.GroupedGenerator.create({ slopeSd: .4 }), [3, 1, 6, 8]],
    [await api.TableGenerator.preset('proxies'), 21]
  ]) {
    try {
      const draw = { seed: 51, offset: 4 }
      const d = g.sample(units, draw)
      const table = g instanceof api.TableGenerator
      cases.push({ recipe: g.recipe, units, draw, X: table ? d.truth.values.data : d.X.data, y: d.y,
        groups: d.groups, subjects: d.subjects, treatment: d.treatment, truth: table ? {} : d.truth })
    } finally { g.dispose() }
  }
  for (const { recipe } of cases) {
    const p = recipe.params
    const extended = p.delay !== undefined || p.link !== undefined || p.demand?.hazards
    const targeted = p.faults?.some(f => f.seriesId || f.kind === 'bias')
    const study = recipe.generator === 'longitudinal' || (recipe.generator === 'drift' && p.kind)
    assert.equal(recipe.version, p.trend?.levelSd !== undefined ? 9 : study ? 8 : targeted ? 7 : extended ? 6 : 5)
  }
  console.log(JSON.stringify({ cases, catalog: api.catalog() }, (_, v) => ArrayBuffer.isView(v) ? Array.from(v) : v))
}
main().catch(e => { console.error(e); process.exitCode = 1 })
