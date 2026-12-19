const esbuild = require('esbuild')
const fs = require('node:fs')
const path = require('node:path')
const root = path.resolve(__dirname, '..')
const notices = ['NOTICE', 'LICENSE', ...fs.readdirSync(path.join(root, 'licenses')).sort().map(name => 'licenses/' + name)]
  .map(name => fs.readFileSync(path.join(root, name), 'utf8')).join('\n\n')
const options = {
  absWorkingDir: root, bundle: true, platform: 'browser', minify: true,
  alias: { 'node:fs': './src/empty.js' },
  define: { __dirname: '""', __filename: '""' },
  banner: { js: '/*! ' + notices.replace(/\*\//g, '* /') + ' */' }
}
async function main() {
  // The ecosystem builder can refresh browser bundles independently of WASM.
  fs.copyFileSync(path.join(root, '../src/catalog.json'), path.join(root, 'csrc/catalog.json'))
  await esbuild.build({ ...options, entryPoints: ['src/index.js'], format: 'iife', globalName: 'gen', outfile: 'dist/gen.js' })
  await esbuild.build({ ...options, stdin: { contents: "export { Generator, generators, FunctionGenerator, SparseGenerator, ShiftGenerator, TableGenerator, ClusterGenerator, SurvivalGenerator, RankingGenerator, SeriesGenerator, DriftGenerator, SequenceGenerator, GroupedGenerator, LongitudinalGenerator, catalog, create, sample, fromRecipe, capabilities, sweep, sweepGrid, contaminate } from './src/index.js'", resolveDir: root }, format: 'esm', outfile: 'dist/gen.mjs' })
}
main().catch(error => { console.error(error); process.exitCode = 1 })
