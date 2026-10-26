// Optional consumer gate: resolve Wlearn from the test environment, not siblings.
const assert = require('node:assert/strict')
const { TableGenerator } = require(process.env.WLEARN_GEN_PACKAGE || '../js')
const { Preprocessor } = require(process.env.WLEARN_GEN_WASM ? '@wlearn/preprocess/wasm' : '@wlearn/preprocess')
const { Pipeline, crossValScore } = require('@wlearn/core')
async function main() {
  const g = await TableGenerator.create([
    { name: 'x', missing: { mechanism: 'mcar', rate: .2 } },
    { name: 'city', distribution: 'categorical', categories: ['Paris', '東京', ''], missing: { mechanism: 'mcar', rate: .2 } },
    { name: 'y', parents: { x: 2 }, scale: .1 }
  ], { targets: ['y'] })
  try {
    const d = g.sample(301, { seed: 12 })
    const pp = await Preprocessor.create({ encode: 'onehot', impute: 'mean', scale: 'standard' })
    let restored
    try {
      const transformed = pp.fitTransform(d.X)
      assert(transformed.data.every(Number.isFinite))
      restored = await Preprocessor.load(pp.save())
      assert.deepEqual(restored.transform(d.X), transformed)
      assert.equal(transformed.rows, 301)
    } finally { restored?.dispose(); pp.dispose() }
    let fits = 0
    const factory = { create: async () => new Pipeline([
      ['prepare', await Preprocessor.create({ encode: 'onehot', impute: 'mean' })],
      ['probe', { fit(X) { assert(X.data.every(Number.isFinite)); fits++ }, predict(X) { assert(X.data.every(Number.isFinite)); return new Float64Array(X.rows) }, dispose() {} }]
    ]) }
    await crossValScore(factory, d.X, d.y, { task: 'regression', scoring: 'neg_mse', cv: 3 })
    assert.equal(fits, 3)
    console.log('Typed generated data: preprocessing persistence and three CV folds passed')
  } finally { g.dispose() }
}
main().catch(e => { console.error(e); process.exitCode = 1 })
