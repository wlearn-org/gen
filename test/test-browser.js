const fs = require('node:fs')
const path = require('node:path')
const http = require('node:http')
const assert = require('node:assert/strict')
const { chromium } = require(process.env.WLEARN_PLAYWRIGHT || '../../wlearn/node_modules/playwright')
async function checkTasks(api = globalThis.gen) {
  const multi = await api.sample('classification', 8, { prevalence: [.7, .2, .1], processSeed: 4, seed: 7 })
  const balanced = await api.sample('blobs', 3, { offset: 3 })
  if (new Set(balanced.y).size !== 3 || Math.abs(multi.truth.classBalance.prevalence[2] - .1) > 1e-8) {
    throw Error('Multiclass or balanced blocks')
  }
  const replay = await api.fromRecipe(multi.metadata.recipe)
  try {
    if (!replay.sample(8, { seed: 7 }).y.every((v, i) => v === multi.y[i])) throw Error('Recipe replay')
  } finally { replay.dispose() }
  const random = await api.create('randomFunction')
  try {
    let count = 0
    for await (const { data } of api.sweepGrid(random, { targetR2: [.5, 1], nonlinearity: [0, 1] }, { sample: 8 })) {
      if (random.contributions(data.X).rows !== 8 || data.truth.terms.cols !== 12) throw Error('Random function')
      count++
    }
    if (count !== 4 || !api.capabilities(random).queries.includes('mean')) throw Error('Grid')
  } finally { random.dispose() }
  const sparse = await api.sample('sparseClassification', 12, { offset: 1 })
  const missing = await api.sample('missingnessShift', { target: 1, domain: 'target' })
  const rare = await api.sample('classification', { prevalence: .001, offset: 0 })
  if (sparse.X.indptr[12] !== 120 || !Number.isNaN(missing.X.data[1]) ||
      Math.abs(rare.truth.classBalance.prevalence - .001) > 1e-12) throw Error('CSR, shifts or calibration')
  const controlled = await api.Generator.create('regression', { shuffleSeed: 1, targetR2: .5 })
  const classes = await api.Generator.create('classification', { labelTransition: [[0, 1], [1, 0]] })
  const delayed = await api.SequenceGenerator.create({ channels: 2, delay: 5, distractors: 2 })
  try {
    let count = 0
    for await (const { data } of api.sweep(controlled, 'targetR2', [.5, 1], { sample: 40, seeds: [0, 1] })) {
      if (!data.truth.featureOrder || !data.truth.calibration || !controlled.mean(data.X).every(Number.isFinite)) throw Error('Calibration')
      count++
    }
    const c = classes.sample(128)
    if (count !== 4 || !c.y.every((v, i) => v !== c.truth.originalLabels[i])) throw Error('Sweeps or labels')
    if (delayed.sample(4).truth.responseChannel !== 1) throw Error('Sequence delay')
    for (const name of ['arma', 'growth', 'volatility', 'coupled', 'renewal', 'localTrend']) {
      const process = await api.SeriesGenerator.preset(name)
      try {
        const { truth } = process.sample({ history: 80, horizon: 12 })
        if (name === 'localTrend' && (truth.conditioning !== 'latent' ||
            truth.trendSlope.length !== 92 || truth.trendLevel.length !== 92)) throw Error(name)
        if (!truth.quantiles.data.every(Number.isFinite) || (name === 'coupled' && truth.residualCovariance.length !== 48) ||
            (name === 'renewal' && truth.arrivalProbability.length !== 12)) throw Error(name)
      } finally { process.dispose() }
    }
  } finally { controlled.dispose(); classes.dispose(); delayed.dispose() }
  const panel = await api.SeriesGenerator.preset('panel', { series: ['a', '東京'],
    faults: [{ kind: 'bias', seriesId: '東京', at: 15, duration: 10, effect: 3 }] })
  const drift = await api.DriftGenerator.create({ position: 2, width: 0 })
  const regression = await api.DriftGenerator.create({ kind: 'regression', position: 2, width: 0, noise: 0 })
  const study = await api.LongitudinalGenerator.create({ visits: 3, dropout: 1 })
  const pairs = await api.SequenceGenerator.create()
  const grouped = await api.GroupedGenerator.create()
  const proxies = await api.TableGenerator.preset('proxies')
  try {
    const d = panel.sample({ history: 16, horizon: 5 })
    if (d.truth.bias[15] || !d.truth.bias[36] || d.truth.conditioning !== 'latent' ||
        d.truth.faultIntervals[0].end !== 21) throw Error('Targeted bias')
    if (!api.catalog().electricity || d.inputs.history.series.length !== 2 ||
        d.truth.aggregate.variance[0] !== 3.2 || d.truth.mean.length !== 10) throw Error('Panel truth')
    if (drift.sample(4).truth.mix.join() !== '0,0,1,1') throw Error('Drift timing')
    if (regression.sample(4).truth.slope.join() !== '1,1,-1,-1') throw Error('Regression drift')
    const visits = study.sample([2, 3])
    if (visits.X.rows !== 15 || visits.treatment[0] === visits.treatment[6] ||
        !Number.isNaN(visits.y[1]) || visits.truth.dropped[3]) throw Error('Longitudinal panel')
    if (pairs.sample(3).X.shape.join() !== '6,64,1') throw Error('Sequence shape')
    if (grouped.sample([2, 1]).groups.join() !== '0,0,1') throw Error('Group membership')
    if (proxies.sample(10).X.schema.length !== 5) throw Error('Feature selection')
  } finally {
    panel.dispose(); drift.dispose(); regression.dispose(); study.dispose()
    pairs.dispose(); grouped.dispose(); proxies.dispose()
  }
  const sg = await api.SurvivalGenerator.create([.6], { scale: 4, shape: 1.4, censoring: [2, 8] })
  const rg = await api.RankingGenerator.create()
  const table = await api.TableGenerator.uplift()
  const clusters = await api.ClusterGenerator.fromBayesError(.1)
  try {
    const d = sg.sample(500)
    if (!d.y.event.some(Boolean) || !d.y.event.includes(0) ||
        sg.survival(d.X, [1, 2]).data.length !== 1000) throw Error('Survival outputs')
    const r = rg.sample([1, 6, 2], { offset: 101 })
    if (r.groups[7] !== 103 || r.y.length !== 9) throw Error('Ranking groups')
    const t = table.sample(10)
    if (t.X.columns.length !== 1 || t.treatment.length !== 10) throw Error('Uplift roles')
    if (clusters.sample(5).X.cols !== 2) throw Error('Controlled overlap')
  } finally { sg.dispose(); rg.dispose(); table.dispose(); clusters.dispose() }
}
async function main() {
  const pkg = process.env.WLEARN_GEN_PACKAGE || path.resolve(__dirname, '../js')
  const files = { '/gen.js': path.join(pkg, 'dist/gen.js'), '/gen.mjs': path.join(pkg, 'dist/gen.mjs') }
  const server = http.createServer((req, res) => {
    res.setHeader('Content-Type', files[req.url] ? 'application/javascript' : 'text/html')
    res.end(files[req.url] ? fs.readFileSync(files[req.url]) : '<!doctype html>')
  })
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  let executablePath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH || chromium.executablePath()
  if (!fs.existsSync(executablePath)) {
    const cache = process.env.PLAYWRIGHT_BROWSERS_PATH || '/opt/ms-playwright'
    executablePath = fs.readdirSync(cache).filter(n => /^chromium-\d+$/.test(n))
      .sort((a, b) => +b.split('-')[1] - +a.split('-')[1])
      .flatMap(n => ['chrome-linux64/chrome', 'chrome-linux/chrome'].map(s => path.join(cache, n, s))).find(p => fs.existsSync(p))
  }
  let browser
  try {
    browser = await chromium.launch({ executablePath, headless: true })
    for (const format of ['iife', 'esm']) {
      const page = await browser.newPage()
      const errors = []
      page.on('pageerror', e => errors.push(e.message))
      await page.goto(`http://127.0.0.1:${server.address().port}`)
      if (format === 'iife') await page.addScriptTag({ url: '/gen.js' })
      else await page.evaluate(async () => { window.gen = await import('/gen.mjs') })
      const count = await page.evaluate(async () => {
        if (crossOriginIsolated) throw Error('Must work without isolation headers')
        let count = 0
        for (const name of gen.generators) {
          const g = await gen.Generator.create(name)
          try {
            const a = g.sample(201, { seed: 0 }), b = g.sample(201, { seed: 0 })
            if (a.X.rows !== 201 || a.y.length !== 201 || !a.X.data.every(Number.isFinite)) throw Error(name + ': shape/values')
            if (!a.X.data.every((v, i) => v === b.X.data[i])) throw Error(name + ': repeatability')
            count++
          } finally { g.dispose() }
        }
        const regression = await gen.Generator.create('regression', { noise: 2, noiseSlope: 1, noiseDistribution: 'laplace', intercept: 3 })
        try {
          const d = regression.sample(100)
          const q = regression.quantiles(d.X, [0.1, 0.5, 0.9])
          const mean = regression.mean(d.X)
          if (q.cols !== 3 || q.rows !== 100 || !mean.every((v, i) => v === q.data[3 * i + 1])) throw Error('Truth queries failed')
          const replay = await gen.Generator.fromRecipe(regression.recipe)
          try { if (!replay.sample(100).y.every((v, i) => v === d.y[i])) throw Error('v2 replay') } finally { replay.dispose() }
        } finally { regression.dispose() }
        const table = await gen.TableGenerator.create([{ name: 'x' }, { name: 'city', distribution: 'categorical', categories: ['東京', ''], missing: { mechanism: 'mcar', rate: .5 } }, { name: 'y', parents: { x: 2 }, scale: 0 }], { targets: ['y'] })
        try {
          const all = table.sample(31, { seed: 9 }), tail = table.sample(11, { seed: 9, offset: 20 })
          if (!tail.y.every((v, i) => v === all.y[i + 20])) throw Error('Table chunk replay')
          if (!all.truth.structuralMean.data.every((v, i) => i % 3 === 1 ? Number.isNaN(v) : Number.isFinite(v))) throw Error('Categorical mean must be NaN')
          const replay = await gen.TableGenerator.fromRecipe(table.recipe)
          try { if (JSON.stringify(replay.sample(31, { seed: 9 }).X) !== JSON.stringify(all.X)) throw Error('Table replay') } finally { replay.dispose() }
        } finally { table.dispose() }
        const cloud = await gen.ClusterGenerator.create([[0, 0], [4, 5]], { df: 5, lines: [[1, 2], [0, 0]] })
        try {
          const d = cloud.sample(100)
          const changed = await gen.contaminate(d.X, { kind: 'dependency', rate: 1 })
          if (!changed.y.every(v => v === 1) || !changed.X.data.every(Number.isFinite)) throw Error('Contamination')
        } finally { cloud.dispose() }
        const heavy = await gen.Generator.create('regression', { noiseDistribution: 'studentT', noiseDf: 3, noise: 1 })
        try { if (!heavy.quantiles(heavy.sample(5).X, [.1, .9]).data.every(Number.isFinite)) throw Error('Student-t') } finally { heavy.dispose() }
        return count
      })
      await page.evaluate(checkTasks)
      assert.equal(count, 17)
      assert.deepEqual(errors, [])
      console.log(`${format}: ${count} generators + v2 truth + v3 table/cloud/contamination + benchmark tasks + controls + designs passed`)
      const workerCount = await page.evaluate(async ({ format, check }) => {
        const entry = location.origin + (format === 'iife' ? '/gen.js' : '/gen.mjs')
        const load = format === 'iife' ? 'importScripts(' + JSON.stringify(entry) + '); const api = gen;' : 'const api = await import(' + JSON.stringify(entry) + ');'
        const source = '(async () => { try { ' + load + `
          let count = 0
          for (const name of api.generators) {
            const g = await api.Generator.create(name)
            try {
              const data = g.sample(200)
              if (data.y.length !== 200) throw Error('Wrong count')
              count++
            } finally { g.dispose() }
          }
          const g = await api.Generator.create('blobs', { sampling: 'iid', classWeights: [0, 1, 0] })
          try {
            const d = g.sample(200)
            const p = g.probabilities(d.X)
            if (!d.y.every(v => v === 1) || !p.data.every((v, i) => v === (i % 3 === 1 ? 1 : 0))) throw Error('IID probabilities')
          } finally { g.dispose() }
          const table = await api.TableGenerator.create([{ name: 'cat', distribution: 'categorical', categories: ['東京', 'Paris'] }])
          try {
            const d = table.sample(5)
            if (d.X.schema[0].dtype !== 'utf8' || !d.truth.structuralMean.data.every(Number.isNaN)) throw Error('Worker table truth')
          } finally { table.dispose() }
          const cloud = await api.ClusterGenerator.create([[0, 0]], { df: 3 })
          try { const d = await api.contaminate(cloud.sample(5).X, { rate: 1 }); if (!d.y.every(v => v === 1)) throw Error('Worker cloud') } finally { cloud.dispose() }
          await (${check})(api)
          postMessage({ count })
        } catch (e) { postMessage({ error: e.message }) } })()`
        const url = URL.createObjectURL(new Blob([source], { type: 'application/javascript' }))
        const worker = new Worker(url, format === 'esm' ? { type: 'module' } : {})
        try {
          return await new Promise((resolve, reject) => {
            const timer = setTimeout(() => reject(Error('Worker timeout')), 10000)
            worker.onmessage = ({ data }) => { clearTimeout(timer); data.error ? reject(Error(data.error)) : resolve(data.count) }
            worker.onerror = e => { clearTimeout(timer); reject(Error(e.message)) }
          })
        } finally { worker.terminate(); URL.revokeObjectURL(url) }
      }, { format, check: checkTasks.toString() })
      assert.equal(workerCount, 17)
      console.log(`${format} Worker: ${workerCount} generators + IID probabilities + v3 table/cloud + benchmark tasks + controls + designs passed`)
      await page.close()
    }
  } finally {
    if (browser) await browser.close()
    await new Promise(resolve => server.close(resolve))
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
