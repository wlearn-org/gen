let pending
// Held values must never reference the owner, even through a bound method.
// Finalization is a fallback; dispose() unregisters before freeing immediately.
const handles = typeof FinalizationRegistry === 'function'
  ? new FinalizationRegistry(({ module, ptr, free }) => module[free](ptr))
  : null
function registerHandle(owner, module, ptr, free) {
  handles?.register(owner, { module, ptr, free }, owner)
}
function unregisterHandle(owner) { handles?.unregister(owner) }
function engine() {
  if (!pending) pending = require('../wasm/gen.js')().catch(error => { pending = null; throw error })
  return pending
}
function invalid(message) {
  const error = new Error(message)
  error.code = 'ERR_VALIDATION'
  return error
}
function uint32(value, name) {
  if (!Number.isInteger(value) || value < 0 || value > 0xffffffff) throw invalid(name + ' must be a uint32 integer')
  return value
}
function plain(value) { return value !== null && typeof value === 'object' && Object.getPrototypeOf(value) === Object.prototype }
function fields(o, keys, name) {
  if (!plain(o) || Object.keys(o).some(k => !keys.includes(k))) {
    throw invalid(name ? 'Invalid ' + name + ' fields' : 'Unknown configuration fields')
  }
}
function arrayOf(values, valid) {
  if (!Array.isArray(values)) return false
  // every(), some() and flat() skip array holes. Check each element before packing.
  for (const value of values) if (!valid(value)) return false
  return true
}
function finiteMatrix(values, rows, cols) {
  return values?.length === rows && arrayOf(values, row => row?.length === cols && arrayOf(row, Number.isFinite))
}
function queryMatrix(X, cols, width) {
  const rows = Array.isArray(X) ? X.length : X?.rows
  if (!Number.isInteger(rows) || rows < 1 || rows * (cols + width) > 33554432) throw invalid('Invalid query dimensions')
  if (Array.isArray(X)) {
    if (!finiteMatrix(X, rows, cols)) throw invalid('Invalid query matrix')
    return { rows, data: X.flat() }
  }
  if (!plain(X) || X.cols !== cols || !(X.data instanceof Float32Array || X.data instanceof Float64Array) ||
      X.data.length !== rows * cols) throw invalid('Invalid query matrix')
  return { rows, data: X.data }
}
function vector(values, max, name) {
  if (!(Array.isArray(values) || values instanceof Float64Array || values instanceof Float32Array) ||
      !values.length || values.length > max) {
    throw invalid('Expected 1..' + max + ' finite ' + name)
  }
  const result = Array.from(values)
  if (!result.every(Number.isFinite)) throw invalid('Expected finite ' + name)
  return result
}
function sampleOptions(options) {
  fields(options, ['seed', 'offset'])
  const { seed = 0, offset = 0 } = options
  return { sampleSeed: uint32(seed, 'seed'), offset: uint32(offset, 'offset') }
}
function replay(recipe, name, version = 4) {
  fields(recipe, ['generator', 'version', 'params'])
  if (recipe.version !== version || recipe.generator !== name || !plain(recipe.params)) throw invalid('Expected a ' + name + ' recipe version ' + version)
  return recipe.params
}
function active(m) {
  if (!m) {
    const error = new Error('Generator is disposed')
    error.code = 'ERR_DISPOSED'
    throw error
  }
  return m
}
const clone = v => JSON.parse(JSON.stringify(v))
const matrix = (data, rows, cols) => ({ data, rows, cols, dtype: 'float64' })

// One temporary block per call. Keep byte offsets until after the last possible
// heap growth and copy all results before releasing the block.
function buffers(m, parts, run) {
  const size = parts.reduce((n, v) => n + (typeof v === 'number' ? v : v.length), 0)
  const base = m._malloc(size * 8)
  if (!base) throw new Error('Allocation failed')
  try {
    let at = base
    const addresses = parts.map(v => {
      const ptr = at
      if (typeof v === 'number') at += v * 8
      else { m.HEAPF64.set(v, ptr / 8); at += v.length * 8 }
      return ptr
    })
    return run(...addresses)
  } finally { m._free(base) }
}
function column(m, ptr, rows, j, Type = Float64Array) {
  const start = ptr / 8 + j * rows
  return new Type(m.HEAPF64.subarray(start, start + rows))
}

function groupRows(sizes, offset, cellsPerMember = 6) {
  if (!(Array.isArray(sizes) || sizes instanceof Int32Array || sizes instanceof Uint32Array) ||
      !sizes.length || sizes.length * cellsPerMember > 33554432 || sizes.length + offset > 2147483648) throw invalid('Invalid group range')
  let n = 0
  for (const size of sizes) {
    if (!Number.isInteger(size) || size < 1) throw invalid('Expected positive integer group sizes')
    n += size
    if (n * cellsPerMember > 33554432) throw invalid('Group allocation exceeds 256 MiB')
  }
  return n
}

module.exports = { active, vector, queryMatrix, sampleOptions, replay, clone, matrix, buffers, column, groupRows, engine, invalid, uint32, plain, fields, arrayOf, finiteMatrix, registerHandle, unregisterHandle }
