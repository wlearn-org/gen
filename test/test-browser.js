const fs = require('node:fs')
const path = require('node:path')
const http = require('node:http')
const assert = require('node:assert/strict')
const { chromium } = require(process.env.WLEARN_PLAYWRIGHT || '../../wlearn/node_modules/playwright')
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
      assert.equal(count, 17)
      assert.deepEqual(errors, [])
      console.log(`${format}: ${count} generators + v2 truth + v3 table/cloud/contamination passed`)
      const workerCount = await page.evaluate(async (format) => {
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
      }, format)
      assert.equal(workerCount, 17)
      console.log(`${format} Worker: ${workerCount} generators + IID probabilities + v3 table/cloud passed`)
      await page.close()
    }
  } finally {
    if (browser) await browser.close()
    await new Promise(resolve => server.close(resolve))
  }
}
main().catch(error => { console.error(error); process.exitCode = 1 })
