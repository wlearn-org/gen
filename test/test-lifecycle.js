const { test } = require('node:test')
const { execFileSync } = require('node:child_process')
const path = require('node:path')

test('explicit cleanup still works in runtimes without FinalizationRegistry', () => {
  const pkg = path.resolve(process.env.WLEARN_GEN_PACKAGE || path.join(__dirname, '../js'))
  execFileSync(process.execPath, ['-e', `
    global.FinalizationRegistry = undefined
    const assert = require('node:assert/strict')
    const { Generator, TableGenerator, ClusterGenerator } = require(process.argv[1])
    async function main () {
      const generators = [await Generator.create('regression'),
        await TableGenerator.create([{ name: 'x' }]),
        await ClusterGenerator.create([[0]])]
      for (const g of generators) {
        const data = g.sample(2)
        assert.equal(data.X.rows, 2)
        g.dispose()
        g.dispose()
        assert.throws(() => g.sample(2), { code: 'ERR_DISPOSED' })
      }
    }
    main().catch(error => { console.error(error); process.exitCode = 1 })
  `, pkg], { stdio: 'pipe', timeout: 20000 })
})

test('all generator handles are finalized, explicit disposal unregisters, live handles survive', () => {
  // A separate process exposes GC without changing the normal test runner.
  const pkg = path.resolve(process.env.WLEARN_GEN_PACKAGE || path.join(__dirname, '../js'))
  execFileSync(process.execPath, ['--expose-gc', '-e', `
    const assert = require('node:assert/strict')
    const { setTimeout: delay } = require('node:timers/promises')
    const pkg = process.argv[1]
    const { Generator, TableGenerator, ClusterGenerator } = require(pkg)
    const { engine } = require(pkg + '/src/runtime.js')
    async function main () {
      const m = await engine()
      const counts = [0, 0, 0]
      for (const [i, name] of ['_wg_free', '_wg_table_free', '_wg_cluster_free'].entries()) {
        const free = m[name]
        m[name] = ptr => { counts[i]++; free(ptr) }
      }
      const factories = [
        () => Generator.create('regression'),
        () => TableGenerator.create(Array.from({ length: 64 }, (_, i) => ({ name: 'x' + i }))),
        () => ClusterGenerator.create([[0, 0], [1, 1]])
      ]
      const live = await Promise.all(factories.map(create => create()))
      const expected = live.map(g => g.sample(2))
      const snapshot = structuredClone(expected)
      async function discard () {
        for (const create of factories) {
          const explicit = await create()
          explicit.dispose()
          explicit.dispose()
          assert.throws(() => explicit.sample(2), { code: 'ERR_DISPOSED' })
          for (let i = 0; i < 40; i++) (await create()).sample(2)
        }
      }
      await discard()
      // Let construction promises and V8's current-job roots expire before GC.
      for (let i = 0; i < 200 && counts.some(n => n !== 41); i++) {
        await delay(10)
        global.gc()
      }
      await delay(10)
      assert.deepEqual(counts, [41, 41, 41], 'unreachable native handles must be freed exactly once')
      live.forEach((g, i) => {
        assert.deepEqual(g.sample(2), expected[i])
        g.dispose()
        assert.deepEqual(expected[i], snapshot[i]) // copied data survives native free
      })
      assert.deepEqual(counts, [42, 42, 42])
    }
    main().catch(error => { console.error(error); process.exitCode = 1 })
  `, pkg], { stdio: 'pipe', timeout: 20000 })
})
