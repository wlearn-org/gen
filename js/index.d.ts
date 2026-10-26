export type GeneratorName = 'friedman1' | 'friedman2' | 'friedman3' | 'hastie' | 'moons' | 'spirals' | 'peak' | 'ringnorm' | 'circles' | 'blobs' | 'regression' | 'classification' | 'xor' | 'twonorm' | 'threenorm' | 'swissRoll' | 'waveform'
export interface Params {
  nFeatures?: number; nInformative?: number; nClasses?: number; noise?: number
  correlation?: number; clusterStd?: number; separation?: number; cycles?: number; seed?: number
  sampling?: 'balanced' | 'iid'
  classWeights?: number[] | null
  noiseDistribution?: 'gaussian' | 'laplace' | 'logistic' | 'exponential' | 'studentT'
  noiseDf?: number
  noiseSlope?: number
  intercept?: number
  interaction?: number
}
export interface Recipe { version: 1 | 2; generator: GeneratorName; params: Params }
export interface Matrix { data: Float64Array; rows: number; cols: number; dtype: 'float64' }
export type MatrixInput = number[][] | { data: Float64Array | Float32Array; rows: number; cols: number; dtype?: 'float64' | 'float32' }
export interface Dataset {
  X: Matrix
  y: Float64Array | Int32Array
  truth: { cleanTarget: Float64Array; parameters: Float64Array; probabilities?: Matrix; informativeFeatures?: Int32Array }
  metadata: { recipe: Recipe; sampleSeed: number; nSamples: number; nClasses: number }
}
export declare class Generator {
  private constructor()
  static create(name: GeneratorName, params?: Params): Promise<Generator>
  static fromRecipe(recipe: Recipe): Promise<Generator>
  readonly recipe: Recipe
  readonly parameters: Float64Array
  sample(nSamples: number, options?: { seed?: number }): Dataset
  mean(X: MatrixInput): Float64Array
  probabilities(X: MatrixInput): Matrix
  quantiles(X: MatrixInput, levels: number[] | Float64Array | Float32Array): Matrix
  noiseScale(X: MatrixInput): Float64Array
  dispose(): void
}
export declare const generators: readonly GeneratorName[]

export interface TableColumn {
  name: string
  distribution?: 'normal' | 'uniform' | 'lognormal' | 'exponential' | 'poisson' | 'binary' | 'ordinal' | 'categorical'
  location?: number; scale?: number; rate?: number
  parents?: Record<string, number>
  function?: 'linear' | 'quadratic' | 'sine' | 'step' | 'product'
  categories?: string[]; weights?: number[]
  missing?: { mechanism: 'none' | 'mcar' | 'mar' | 'mnar'; rate?: number; strength?: number; driver?: string }
}
export interface TypedTable {
  rows: number
  schema: { id: string; name: string; dtype: 'float64' | 'utf8' }[]
  columns: { data: Float64Array | (string | null)[]; validity: Uint8Array }[]
}
export interface TableOptions { correlation?: number[][]; targets?: string[] }
export interface TableRecipe { version: 3; generator: 'table'; params: TableOptions & { columns: TableColumn[] } }
export interface TableDataset {
  X: TypedTable; y: Float64Array | Matrix | null
  truth: { values: Matrix; structuralMean: Matrix; missingProbability: Matrix; missing: Uint8Array; names: string[] }
  metadata: { recipe: TableRecipe; sampleSeed: number; offset: number; nSamples: number; interventions: Record<string, number> }
}
export declare class TableGenerator {
  private constructor()
  static create(columns: TableColumn[], options?: TableOptions): Promise<TableGenerator>
  static fromRecipe(recipe: TableRecipe): Promise<TableGenerator>
  readonly recipe: TableRecipe
  sample(nSamples: number, options?: { seed?: number; offset?: number; interventions?: Record<string, number> }): TableDataset
  dispose(): void
}
export interface ClusterOptions { covariances?: number[][][]; weights?: number[]; lines?: number[][]; df?: number }
export interface ClusterRecipe { version: 3; generator: 'clusters'; params: ClusterOptions & { centers: number[][] } }
export interface ClusterDataset {
  X: Matrix; y: Int32Array; truth: { locations: Matrix }
  metadata: { recipe: ClusterRecipe; sampleSeed: number; offset: number; nSamples: number }
}
export declare class ClusterGenerator {
  private constructor()
  static create(centers: number[][], options?: ClusterOptions): Promise<ClusterGenerator>
  static fromRecipe(recipe: ClusterRecipe): Promise<ClusterGenerator>
  readonly recipe: ClusterRecipe
  sample(nSamples: number, options?: { seed?: number; offset?: number }): ClusterDataset
  dispose(): void
}
export interface ContaminationOptions { kind?: 'global' | 'local' | 'dependency' | 'cluster'; rate?: number; magnitude?: number; seed?: number }
export declare function contaminate(X: MatrixInput, options?: ContaminationOptions): Promise<{
  X: Matrix; y: Int32Array; truth: { clean: Matrix; affected: Uint8Array }
  metadata: Required<ContaminationOptions>
}>
