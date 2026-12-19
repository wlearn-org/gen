// Optional, deterministic baselines. Only the scoring code sees oracle answers.
const { readFileSync } = require('node:fs')
const { SeriesGenerator, DriftGenerator, sweep } = require(process.env.WLEARN_GEN_PACKAGE || '../js')

const sum = xs => xs.reduce((total, x) => total + x, 0)
const mean = xs => sum(xs) / xs.length

// Fixed grid for lag-one and seasonal autocorrelation. Use the prefix alone
// so that changing a test outcome cannot move a series into a different cell.
function cell(history, period) {
  const center = mean(history)
  const z = history.map(v => v - center)
  const ss = z.reduce((sum, v) => sum + v * v, 0)
  if (ss === 0) return 'constant'
  function bin(lag) {
    let cross = 0
    for (let t = lag; t < z.length; t++) cross += z[t] * z[t - lag]
    return Math.max(0, Math.min(7, Math.floor(4 * (1 + cross / ss))))
  }
  return bin(1) + ',' + bin(period)
}

function forecast(history, future) {
  const m = future.length, start = history.length - m
  const last = history.at(-1)
  return {
    cell: cell(history, m),
    lastMAE: mean(future.map(y => Math.abs(y - last))),
    seasonalMAE: mean(future.map((y, i) => Math.abs(y - history[start + i])))
  }
}

function summary(rows) {
  return {
    count: rows.length, occupiedCells: new Set(rows.map(r => r.cell)).size,
    seasonalWins: rows.filter(r => r.seasonalMAE < r.lastMAE).length,
    ties: rows.filter(r => r.seasonalMAE === r.lastMAE).length,
    lastMAE: mean(rows.map(r => r.lastMAE)), seasonalMAE: mean(rows.map(r => r.seasonalMAE))
  }
}

async function forecasts(period, history, seeds, reference) {
  const rows = []
  const sample = { history, horizon: period }
  for (const amplitude of [0, 1, 5]) {
    const process = await SeriesGenerator.create({
      trend: { level: 50, slope: .02 }, cycles: [{ period, amplitude }],
      residual: { phi: 0 }, volatility: period === 4 ? [{ at: 44, sd: 2 }] : []
    })
    try {
      for await (const { data } of sweep(process, 'residual.phi', [0, .5, .9, 1], { sample, seeds })) {
        const { inputs, truth, metadata } = data
        const score = forecast(inputs.history.series[0].y, truth.outcomes)
        rows.push({ metadata, ...score, oracleMAE: mean(truth.outcomes.map((y, i) => Math.abs(y - truth.mean[i]))) })
      }
    } finally { process.dispose() }
  }
  const generated = { ...summary(rows), oracleMAE: mean(rows.map(row => row.oracleMAE)) }
  const result = { period, history, generated, rows }
  if (reference !== undefined) {
    if (!Array.isArray(reference) || !reference.length || !reference.every(row =>
      Array.isArray(row) && row.length === history + period && row.every(Number.isFinite))) {
      throw new Error('Expected complete numeric series of length ' + (history + period))
    }
    const real = reference.map(row => forecast(row.slice(0, history), row.slice(history)))
    const occupied = new Set(rows.map(row => row.cell))
    result.reference = { ...summary(real), covered: real.filter(row => occupied.has(row.cell)).length }
  }
  return result
}

// Predict before revealing the label from t-delay. Learn only the direction
// of the decision boundary from an exponentially weighted signed feature.
function progressive(x, y, delay) {
  let direction = 0
  const predictions = new Int32Array(x.length)
  for (let t = 0; t < x.length; t++) {
    predictions[t] = +(direction * x[t] > 0)
    const i = t - delay
    if (i >= 0) direction = .98 * direction + x[i] * (2 * y[i] - 1)
  }
  return predictions
}

async function streams(seeds) {
  const rows = []
  const n = 2048, delays = [0, 64]
  for (const [scenario, position, width] of [['stationary', n, 0], ['abrupt', n / 2, 0], ['gradual', n / 2, 256]]) {
    const process = await DriftGenerator.create({ position, width })
    try {
      for (const seed of seeds) {
        const { X, y, truth, metadata } = process.sample(n, { seed })
        for (const delay of delays) {
          const estimates = progressive(X.data, y, delay)
          const correct = estimates.map((p, i) => +(p === y[i]))
          rows.push({ scenario, metadata, delay, accuracy: mean(correct),
            afterMidpoint: mean(correct.subarray(n / 2, n / 2 + 128)),
            oracleExpectedAccuracy: mean(truth.probability.map(p => Math.max(p, 1 - p))) })
        }
      }
    } finally { process.dispose() }
  }
  const scores = []
  for (const scenario of new Set(rows.map(r => r.scenario))) {
    for (const delay of delays) {
      const group = rows.filter(r => r.scenario === scenario && r.delay === delay)
      scores.push({ scenario, delay, accuracy: mean(group.map(r => r.accuracy)),
        afterMidpoint: mean(group.map(r => r.afterMidpoint)),
        oracleExpectedAccuracy: mean(group.map(r => r.oracleExpectedAccuracy)) })
    }
  }
  return { scores, rows }
}

function alarms(train, test) {
  const center = mean(train)
  const sd = Math.sqrt(mean(train.map(v => (v - center) ** 2)))
  return Uint8Array.from(test, v => Math.abs(v - center) > 3 * sd)
}

// This suite scores one non-overlapping interval on a named channel.
// Alarms on other channels still count toward the clean-tick denominator.
function scoreEvent(flags, event) {
  let delay = null, clean = 0, falseAlarms = 0
  for (const [id, values] of flags) {
    for (let t = 0; t < values.length; t++) {
      if (id === event.seriesId && t >= event.start && t < event.end) {
        if (values[t] && delay === null) delay = t - event.start
      } else {
        clean++
        falseAlarms += values[t]
      }
    }
  }
  return { detected: delay !== null, delay, clean, falseAlarms, falsePer1000: 1000 * falseAlarms / clean }
}

async function sensors(seeds) {
  const rows = []
  const kinds = ['spike', 'bias'], effects = [1, 3, 5]
  const options = { series: ['a', 'b'], residual: { phi: .4, common: .25 } }
  const sample = { history: 256, horizon: 1 }
  const baseline = await SeriesGenerator.create(options)
  try {
    for (const kind of kinds) {
      const fault = { kind, seriesId: 'b', at: 120, effect: 1, ...(kind === 'bias' ? { duration: 12 } : {}) }
      const process = await SeriesGenerator.create({ ...options, faults: [fault] })
      try {
        for await (const { data, seed } of sweep(process, 'faults.0.effect', effects, { sample, seeds })) {
          const train = baseline.sample({ ...sample, seed: seed + 1000 })
          const flags = new Map(data.inputs.history.series.map(({ seriesId, y }, i) =>
            [seriesId, alarms(train.inputs.history.series[i].y, y)]))
          rows.push({ train: train.metadata, test: data.metadata,
            ...scoreEvent(flags, data.truth.faultIntervals[0]) })
        }
      } finally { process.dispose() }
    }
  } finally { baseline.dispose() }
  const scores = []
  for (const kind of kinds) {
    for (const effect of effects) {
      const group = rows.filter(r => {
        const [fault] = r.test.recipe.params.faults
        return fault.kind === kind && fault.effect === effect
      })
      const hits = group.filter(r => r.detected)
      scores.push({ kind, effect, events: group.length, recall: hits.length / group.length,
        meanDelay: hits.length ? mean(hits.map(r => r.delay)) : null,
        falsePer1000: 1000 * sum(group.map(r => r.falseAlarms)) / sum(group.map(r => r.clean)) })
    }
  }
  return { scores, rows }
}

async function evaluate(reference = {}, seeds = [1, 2, 3, 4]) {
  if (!reference || Array.isArray(reference) || typeof reference !== 'object' ||
      Object.keys(reference).some(k => !['monthly', 'quarterly'].includes(k))) {
    throw new Error('Expected monthly or quarterly reference panels')
  }
  if (seeds.some(seed => seeds.includes(seed + 1000))) throw new Error('Training and test seeds overlap')
  return {
    monthly: await forecasts(12, 156, seeds, reference.monthly),
    quarterly: await forecasts(4, 76, seeds, reference.quarterly),
    drift: await streams(seeds),
    sensors: await sensors(seeds)
  }
}

if (require.main === module) {
  const reference = process.argv[2] ? JSON.parse(readFileSync(process.argv[2], 'utf8')) : {}
  evaluate(reference).then(r => console.log(JSON.stringify(r, null, 2))).catch(e => {
    console.error(e)
    process.exitCode = 1
  })
}

module.exports = { evaluate, forecast, progressive, scoreEvent }
