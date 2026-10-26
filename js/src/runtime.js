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
module.exports = { engine, invalid, uint32, plain, registerHandle, unregisterHandle }
