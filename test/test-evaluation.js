const { test } = require('node:test')
const assert = require('node:assert/strict')
const { evaluate, forecast, progressive, scoreEvent } = require('../bench/evaluation.js')
const { SeriesGenerator } = require(process.env.WLEARN_GEN_PACKAGE || '../js')

test('forecast cells use history only, with one full held-out season', async () => {
  const h = [1, 5, 1, 5]
  const a = forecast(h, [1, 5])
  const b = forecast(h, [5, 5])
  assert.equal(a.cell, b.cell)
  assert.equal(a.seasonalMAE, 0)
  assert.equal(a.lastMAE, 2)
  assert.equal(b.lastMAE, 0)
  assert.equal(b.seasonalMAE, 2)
  await assert.rejects(evaluate({ monthly: [[1, 2]] }), /168/)
  await assert.rejects(evaluate({ quarterly: [Array(80).fill(null)] }), /80/)
  await assert.rejects(evaluate({}, [2, 1002]), /overlap/)
})

test('progressive prediction precedes each delayed label update', () => {
  const x = [1, 1, 1, 1], y = [1, 0, 0, 1]
  assert.deepEqual([...progressive(x, y, 0)], [0, 1, 0, 0])
  assert.deepEqual([...progressive(x, y, 2)], [0, 0, 0, 1])
  assert.deepEqual([...progressive(x, y, 4)], [0, 0, 0, 0])
})

test('events use the correct channel and exclude the right endpoint', () => {
  const flags = new Map([['a', [0, 1, 0, 0]], ['b', [0, 0, 1, 1]]])
  const event = { start: 1, end: 3, seriesId: 'b' }
  assert.deepEqual(scoreEvent(flags, event), {
    detected: true, delay: 1, falseAlarms: 2, clean: 6, falsePer1000: 2000 / 6
  })
  const miss = scoreEvent(flags, { ...event, end: 2 })
  assert.equal(miss.detected, false)
  assert.equal(miss.delay, null)
})

test('paired evaluations replay by draw independently of job order', async () => {
  const a = await evaluate({}, [0, 9])
  const p = await SeriesGenerator.fromRecipe(a.monthly.rows[0].metadata.recipe)
  let real
  try { real = [...p.sample({ history: 156, horizon: 12, seed: 0 }).truth.clean] } finally { p.dispose() }
  const b = await evaluate({ monthly: [real] }, [9, 0])
  assert.equal(b.monthly.reference.covered, 1)
  for (const key of ['monthly', 'quarterly', 'drift', 'sensors']) {
    const rows = a[key].rows
    const reversed = b[key].rows
    const seed = r => (r.metadata ?? r.test).sampleSeed
    for (const s of [0, 9]) {
      assert.deepEqual(rows.filter(r => seed(r) === s), reversed.filter(r => seed(r) === s))
    }
    assert.ok(rows.every(r => r.metadata || r.train.sampleSeed !== r.test.sampleSeed))
  }
  assert.equal(a.monthly.rows.length, 24)
  assert.equal(a.drift.scores.length, 6)
  assert.equal(a.sensors.scores.length, 6)
  assert.ok(a.sensors.scores.every(r => r.events === 2))
  for (const group of a.sensors.scores) {
    if (!group.recall) assert.equal(group.meanDelay, null)
  }
})
