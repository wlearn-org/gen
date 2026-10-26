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
  await esbuild.build({ ...options, entryPoints: ['src/index.js'], format: 'iife', globalName: 'gen', outfile: 'dist/gen.js' })
  await esbuild.build({ ...options, stdin: { contents: "export { Generator, generators, TableGenerator, ClusterGenerator, contaminate } from './src/index.js'", resolveDir: root }, format: 'esm', outfile: 'dist/gen.mjs' })
}
main().catch(error => { console.error(error); process.exitCode = 1 })
