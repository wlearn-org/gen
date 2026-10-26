import { Generator, Dataset } from '../js'
async function run() {
  const g = await Generator.create('classification', { nClasses: 3 })
  const d: Dataset = g.sample(201, { seed: 0 })
  const replay = await Generator.fromRecipe(g.recipe)
  replay.sample(d.X.rows)
  g.probabilities(d.X)
  const regression = await Generator.create('regression', { noiseDistribution: 'laplace', noiseSlope: 1, interaction: 2 })
  regression.mean([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
  regression.quantiles(regression.sample(2).X, [0.1, 0.9])
  regression.dispose()
  g.dispose()
  replay.dispose()
}
void run
import { TableGenerator, ClusterGenerator, contaminate, TableDataset } from '../js'
async function structured() {
  const t = await TableGenerator.create([{ name: 'x' }, { name: 'y', parents: { x: 2 } }], { targets: ['y'] })
  const d: TableDataset = t.sample(3, { offset: 10, interventions: { x: 2 } })
  const replay = await TableGenerator.fromRecipe(d.metadata.recipe)
  replay.dispose(); t.dispose()
  const c = await ClusterGenerator.create([[0, 0]], { df: 5, lines: [[1, 2]] })
  await contaminate(c.sample(10).X, { kind: 'dependency' })
  c.dispose()
}
void structured
