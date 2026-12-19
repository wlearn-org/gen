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
  shuffleSeed?: number
  labelTransition?: number[][]
  targetR2?: number
  snr?: number
  prevalence?: number | number[]
  strength?: number
}
export interface Recipe { version: 1 | 2 | 6 | 10; generator: GeneratorName; params: Params }
export interface Matrix { data: Float64Array; rows: number; cols: number; dtype: 'float64' }
export type MatrixInput = number[][] | { data: Float64Array | Float32Array; rows: number; cols: number; dtype?: 'float64' | 'float32' }
export interface Dataset {
  X: Matrix
  y: Float64Array | Int32Array
  truth: {
    cleanTarget: Float64Array; parameters: Float64Array; probabilities?: Matrix; informativeFeatures?: Int32Array
    featureOrder?: Int32Array; originalLabels?: Int32Array; originalProbabilities?: Matrix
    calibration?: { signalVariance: number; noiseVariance: number; noise: number }
    classBalance?: { strength: number; bayesError: number } & (
      { intercept: number; prevalence: number } | { intercept: Float64Array; prevalence: Float64Array }
    )
  }
  metadata: { recipe: Recipe; sampleSeed: number; nSamples: number; nClasses: number; offset?: number }
}
export declare class Generator {
  private constructor()
  static create(name: GeneratorName, params?: Params): Promise<Generator>
  static fromRecipe(recipe: Recipe): Promise<Generator>
  readonly recipe: Recipe
  readonly parameters: Float64Array
  sample(nSamples: number, options?: DrawOptions): Dataset
  mean(X: MatrixInput): Float64Array
  probabilities(X: MatrixInput): Matrix
  originalProbabilities(X: MatrixInput): Matrix
  quantiles(X: MatrixInput, levels: number[] | Float64Array | Float32Array): Matrix
  noiseScale(X: MatrixInput): Float64Array
  dispose(): void
}
export declare const generators: readonly GeneratorName[]

export interface TableColumn {
  name: string
  stream?: number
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
export interface TableOptions { correlation?: number[][]; targets?: string[]; features?: string[]; treatment?: string }
export interface TableRecipe { version: 3 | 4 | 5; generator: 'table'; params: TableOptions & { columns: TableColumn[] } }
export interface TableDataset {
  X: TypedTable; treatment?: Int32Array; y: Float64Array | Matrix | null
  truth: { values: Matrix; structuralMean: Matrix; missingProbability: Matrix; missing: Uint8Array; names: string[] }
  metadata: { recipe: TableRecipe; sampleSeed: number; offset: number; nSamples: number; interventions: Record<string, number> }
}
export declare class TableGenerator {
  private constructor()
  static create(columns: TableColumn[], options?: TableOptions): Promise<TableGenerator>
  static preset(name: 'table' | 'proxies' | 'multioutput' | 'multilabel', overrides?: TableOptions & { columns?: TableColumn[] }): Promise<TableGenerator>
  static uplift(options?: { selection?: number; effect?: number; heterogeneity?: number; noise?: number }): Promise<TableGenerator>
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
  static fromBayesError(error: number, options?: { nFeatures?: number }): Promise<ClusterGenerator>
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

type NumericVector = number[] | Float64Array | Float32Array
export interface SurvivalOptions {
  shape?: number
  scale?: number
  censoring?: [number, number]
  endTime?: number
  changeTime?: number
  afterScale?: number
  afterCoefficients?: NumericVector
}
export interface SurvivalRecipe {
  version: 4; generator: 'survival'
  params: SurvivalOptions & { coefficients: number[]; shape: number; scale: number }
}
export interface SurvivalDataset {
  X: Matrix
  y: { time: Float64Array; event: Int32Array }
  truth: { eventTime: Float64Array; censorTime: Float64Array; logRisk: Float64Array }
  metadata: { recipe: SurvivalRecipe; sampleSeed: number; offset: number; nSamples: number }
}
export declare class SurvivalGenerator {
  private constructor()
  static create(coefficients: NumericVector, options?: SurvivalOptions): Promise<SurvivalGenerator>
  static fromRecipe(recipe: SurvivalRecipe): Promise<SurvivalGenerator>
  readonly recipe: SurvivalRecipe
  sample(nSamples: number, options?: { seed?: number; offset?: number }): SurvivalDataset
  survival(X: MatrixInput, times: NumericVector): Matrix
  cumulativeHazard(X: MatrixInput, times: NumericVector): Matrix
  hazard(X: MatrixInput, times: NumericVector): Matrix
  quantiles(X: MatrixInput, levels: NumericVector): Matrix
  dispose(): void
}
export interface RankingRecipe {
  version: 4; generator: 'ranking'
  params: { thresholds: number[]; noise: number }
}
export interface RankingDataset {
  X: Matrix; y: Int32Array; groups: Int32Array
  truth: { score: Float64Array }
  metadata: { recipe: RankingRecipe; sampleSeed: number; offset: number; nSamples: number; groupSizes: number[] }
}
export declare class RankingGenerator {
  private constructor()
  static create(options?: { thresholds?: NumericVector; noise?: number }): Promise<RankingGenerator>
  static fromRecipe(recipe: RankingRecipe): Promise<RankingGenerator>
  readonly recipe: RankingRecipe
  sample(groupSizes: number[] | Int32Array | Uint32Array, options?: { seed?: number; offset?: number }): RankingDataset
  dispose(): void
}

export interface CatalogEntry {
  processSeed?: true
  generator: 'dense' | 'table' | 'clusters' | 'contaminate' | 'bayesError' | 'uplift' | 'survival' | 'ranking' | 'series' | 'drift' | 'sequence' | 'grouped' | 'longitudinal' | 'function' | 'sparse' | 'shift'
  task: string
  unit: 'rows' | 'queries' | 'matrix' | 'ticks' | 'pairs' | 'groups'
  params: Record<string, unknown>
  sample: Record<string, number | number[]>
  truth: string[]
}
export declare function catalog(): Record<string, CatalogEntry>

export type SeriesPreset = 'electricity' | 'panel' | 'randomWalk' | 'localTrend' | 'intermittent' | 'levelShift' | 'sensor' | 'promotions' | 'arma' | 'volatility' | 'growth' | 'coupled' | 'renewal'
export type SeriesEvent = { at: number; effect: number; knownFuture?: boolean } & (
  { kind: 'step' | 'hinge' } | { kind: 'pulse'; duration?: number; every?: number }
)
export type SeriesFault = { at: number; seriesId?: string } & (
  { kind: 'gap'; duration: number } | { kind: 'spike'; effect: number } |
  { kind: 'bias'; duration: number; effect: number }
)
export interface FaultInterval {
  index: number; kind: SeriesFault['kind']; seriesId?: string; start: number; end: number
}
export type SeriesOptions = { series?: string[]; faults?: SeriesFault[] } & (
  {
    demand?: never
    trend?: { level?: number; slope?: number; levelSd?: number; slopeSd?: number }
    cycles?: { period: number; amplitude: number; phase?: number }[]
    residual?: { sd?: number; common?: number } & (
      { kind?: 'ar1'; phi?: number } | { kind: 'arma'; phi?: number; theta?: number } |
      { kind: 'var'; lag: number[][] }
    )
    link?: 'identity' | 'log'
    volatility?: { at: number; sd: number }[]
    events?: SeriesEvent[]
  } | {
    demand: { meanSize?: number } & (
      { probability?: number; persistence?: number; hazards?: never } |
      { hazards: NumericVector; probability?: never; persistence?: never }
    )
    trend?: never; cycles?: never; residual?: never; events?: never; volatility?: never; link?: never
  }
)
export interface SeriesRecipe { version: 5 | 6 | 7 | 9; generator: 'series'; params: SeriesOptions }
export interface SeriesSample {
  history: number; horizon: number; seed?: number; offset?: number; levels?: NumericVector
}
export interface ForecastTruth {
  outcomes: Float64Array; mean: Float64Array; variance: Float64Array; quantiles: Matrix
}
export interface SeriesRecord {
  seriesId: string; time: Float64Array; y: Float64Array; X?: Matrix; knownFuture?: boolean[]
}
export interface SeriesDataset {
  inputs: { history: { series: SeriesRecord[] }; Xfuture?: Matrix }
  truth: ForecastTruth & {
    clean: Float64Array; observed: Float64Array; signal: Float64Array
    trendLevel?: Float64Array; trendSlope?: Float64Array
    missing: Uint8Array; spike: Uint8Array; conditioning: 'history' | 'latent'
    bias?: Uint8Array; faultIntervals?: FaultInterval[]
    aggregate?: ForecastTruth; arrivalProbability?: Float64Array; residualCovariance?: Float64Array
  }
  metadata: { recipe: SeriesRecipe; history: number; horizon: number; sampleSeed: number; offset: number; levels: number[] }
}
export declare class SeriesGenerator {
  private constructor()
  static create(options?: SeriesOptions): Promise<SeriesGenerator>
  static preset(name: SeriesPreset, overrides?: SeriesOptions): Promise<SeriesGenerator>
  static fromRecipe(recipe: SeriesRecipe): Promise<SeriesGenerator>
  readonly recipe: SeriesRecipe
  sample(options: SeriesSample): SeriesDataset
  dispose(): void
}

interface DrawOptions { seed?: number; offset?: number }
interface BenchmarkMetadata<R> { recipe: R; sampleSeed: number; offset: number; nSamples: number }
interface DriftTiming { position?: number; width?: number; period?: number }
type DefaultDrift = DriftTiming & { kind?: never; slope?: number; flip?: number }
type ThresholdDrift = DriftTiming & { kind: 'threshold'; threshold?: number; nextThreshold?: number; flip?: number }
type CovariateDrift = DriftTiming & { kind: 'covariate'; slope?: number; shift?: number; flip?: number }
type RegressionDrift = DriftTiming & { kind: 'regression'; slope?: number; nextSlope?: number; noise?: number }
export type DriftOptions = DefaultDrift | ThresholdDrift | CovariateDrift | RegressionDrift
type DefaultRecipe = { generator: 'drift'; version: 5; params: Required<Omit<DefaultDrift, 'kind'>> & { kind?: never } }
type NamedRecipe<O extends DriftOptions> = { generator: 'drift'; version: 8; params: Required<O> }
type BinaryRecipe = DefaultRecipe | NamedRecipe<ThresholdDrift> | NamedRecipe<CovariateDrift>
export type DriftRecipe = BinaryRecipe | NamedRecipe<RegressionDrift>
export interface DriftDataset<R extends BinaryRecipe = BinaryRecipe> {
  X: Matrix; y: Int32Array
  truth: { cleanTarget: Int32Array; probability: Float64Array; mix: Float64Array }
  metadata: BenchmarkMetadata<R>
}
export interface RegressionDriftDataset {
  X: Matrix; y: Float64Array
  truth: { mean: Float64Array; slope: Float64Array; mix: Float64Array }
  metadata: BenchmarkMetadata<NamedRecipe<RegressionDrift>>
}
export declare class DriftGenerator<R extends DriftRecipe = DriftRecipe> {
  private constructor()
  static create(options?: DefaultDrift): Promise<DriftGenerator<DefaultRecipe>>
  static create(options: ThresholdDrift): Promise<DriftGenerator<NamedRecipe<ThresholdDrift>>>
  static create(options: CovariateDrift): Promise<DriftGenerator<NamedRecipe<CovariateDrift>>>
  static create(options: RegressionDrift): Promise<DriftGenerator<NamedRecipe<RegressionDrift>>>
  static create(options?: DriftOptions): Promise<DriftGenerator>
  static fromRecipe<R extends DriftRecipe>(recipe: R): Promise<DriftGenerator<R>>
  readonly recipe: R
  sample(nSamples: number, options?: DrawOptions): R extends BinaryRecipe ? DriftDataset<R> : RegressionDriftDataset
  dispose(): void
}
export interface SequenceOptions {
  length?: number; channels?: number; channel?: number; width?: number; amplitude?: number; noise?: number
  delay?: number; distractors?: number; distractorAmplitude?: number
}
export interface SequenceRecipe {
  version: 5 | 6; generator: 'sequence'
  params: SequenceOptions & Required<Pick<SequenceOptions, 'length' | 'channels' | 'channel' | 'width' | 'amplitude' | 'noise'>>
}
export interface SequenceDataset {
  X: { data: Float64Array; shape: [number, number, number] }; y: Int32Array; groups: Int32Array
  truth: { start: Int32Array; responseStart?: Int32Array; responseChannel?: number }
  metadata: BenchmarkMetadata<SequenceRecipe> & { pairs: number }
}
export declare class SequenceGenerator {
  private constructor()
  static create(options?: SequenceOptions): Promise<SequenceGenerator>
  static fromRecipe(recipe: SequenceRecipe): Promise<SequenceGenerator>
  readonly recipe: SequenceRecipe
  sample(pairs: number, options?: DrawOptions): SequenceDataset
  dispose(): void
}
export interface GroupedOptions { slope?: number; interceptSd?: number; slopeSd?: number; noise?: number }
export interface GroupedRecipe { version: 5; generator: 'grouped'; params: Required<GroupedOptions> }
export interface GroupedDataset {
  X: Matrix; y: Float64Array; groups: Int32Array
  truth: { groupMean: Float64Array; populationMean: Float64Array }
  metadata: BenchmarkMetadata<GroupedRecipe> & { groupSizes: number[] }
}
export declare class GroupedGenerator {
  private constructor()
  static create(options?: GroupedOptions): Promise<GroupedGenerator>
  static fromRecipe(recipe: GroupedRecipe): Promise<GroupedGenerator>
  readonly recipe: GroupedRecipe
  sample(groupSizes: number[] | Int32Array | Uint32Array, options?: DrawOptions): GroupedDataset
  dispose(): void
}

export interface LongitudinalOptions extends GroupedOptions {
  visits?: number; subjectSd?: number; timeSlope?: number; effect?: number; heterogeneity?: number
  missing?: number; dropout?: number; assignment?: 'group' | 'subject'
}
export interface LongitudinalRecipe { version: 8; generator: 'longitudinal'; params: Required<LongitudinalOptions> }
export interface LongitudinalDataset {
  X: Matrix; y: Float64Array; groups: Int32Array; subjects: Float64Array; treatment: Int32Array
  truth: {
    populationMean: Float64Array; groupMean: Float64Array; subjectMean: Float64Array
    y0: Float64Array; y1: Float64Array; effect: Float64Array
    missing: Uint8Array; dropped: Uint8Array; observationProbability: Float64Array
  }
  metadata: BenchmarkMetadata<LongitudinalRecipe> & { groupSizes: number[] }
}
export declare class LongitudinalGenerator {
  private constructor()
  static create(options?: LongitudinalOptions): Promise<LongitudinalGenerator>
  static fromRecipe(recipe: LongitudinalRecipe): Promise<LongitudinalGenerator>
  readonly recipe: LongitudinalRecipe
  sample(groupSizes: number[] | Int32Array | Uint32Array, options?: DrawOptions): LongitudinalDataset
  dispose(): void
}

type Process = Generator | SeriesGenerator | SequenceGenerator | TableGenerator | ClusterGenerator |
  RankingGenerator | SurvivalGenerator | DriftGenerator | GroupedGenerator | LongitudinalGenerator |
  FunctionGenerator | SparseGenerator | ShiftGenerator
export declare function sweep<G extends Process, V>(
  generator: G, parameter: string, values: readonly V[],
  options: { sample: G extends SeriesGenerator ? Omit<SeriesSample, 'seed'> : Parameters<G['sample']>[0]; seeds?: readonly number[]; offset?: number }
): AsyncGenerator<{ value: V; seed: number; data: ReturnType<G['sample']> }>

interface DesignOptions { nFeatures?: number; nInformative?: number; seed?: number }
type BinaryResponse = { task: 'classification'; strength?: number }
export type FunctionOptions = DesignOptions & {
  nTerms?: number; maxInteraction?: number; nonlinearity?: number
  family?: 'mixed' | 'additive' | 'fourier' | 'polynomial' | 'piecewise'
} & (BinaryResponse | { task?: 'regression'; targetR2?: number })
export type SparseOptions = DesignOptions & {
  density?: number; distribution?: 'uniform' | 'powerLaw'
} & (BinaryResponse | { task?: 'regression'; noise?: number })
export type ShiftKind = 'covariate' | 'concept' | 'label' | 'shortcut' | 'extrapolation' | 'missingness' | 'corruption'
export interface ShiftOptions { kind?: ShiftKind; domain?: 'source' | 'target'; source?: number; target?: number }
export interface FunctionRecipe { version: 10; generator: 'function'; params: Required<FunctionOptions> }
export interface SparseRecipe { version: 10; generator: 'sparse'; params: Required<SparseOptions> }
export interface ShiftRecipe { version: 10; generator: 'shift'; params: Required<ShiftOptions> }
export interface CSRMatrix {
  data: Float64Array; rows: number; cols: number; dtype: 'float64'
  indices: Int32Array; indptr: Int32Array
}
export interface FunctionDataset {
  X: Matrix; y: Float64Array | Int32Array
  truth: { score: Float64Array; probabilities?: Matrix; terms: Matrix; termFeatures: { rows: number; cols: number; data: Int32Array } }
  metadata: BenchmarkMetadata<FunctionRecipe>
}
export interface SparseDataset {
  X: CSRMatrix; y: Float64Array | Int32Array
  truth: { score: Float64Array; probabilities?: Matrix; coefficients: Float64Array }
  metadata: BenchmarkMetadata<SparseRecipe>
}
export interface ShiftDataset {
  X: Matrix; y: Int32Array
  truth: {
    probabilities: Matrix; originalLabels: Int32Array; originalProbability: Float64Array
    missing: Uint8Array; flipProbability: Float64Array
  }
  metadata: BenchmarkMetadata<ShiftRecipe>
}
export declare class FunctionGenerator {
  private constructor()
  static create(options?: FunctionOptions): Promise<FunctionGenerator>
  static fromRecipe(recipe: FunctionRecipe): Promise<FunctionGenerator>
  readonly recipe: FunctionRecipe
  sample(nSamples: number, options?: DrawOptions): FunctionDataset
  mean(X: MatrixInput): Float64Array
  probabilities(X: MatrixInput): Matrix
  contributions(X: MatrixInput): Matrix
  dispose(): void
}
export declare class SparseGenerator {
  private constructor()
  static create(options?: SparseOptions): Promise<SparseGenerator>
  static fromRecipe(recipe: SparseRecipe): Promise<SparseGenerator>
  readonly recipe: SparseRecipe
  sample(nSamples: number, options?: DrawOptions): SparseDataset
  dispose(): void
}
export declare class ShiftGenerator {
  private constructor()
  static create(options?: ShiftOptions): Promise<ShiftGenerator>
  static fromRecipe(recipe: ShiftRecipe): Promise<ShiftGenerator>
  readonly recipe: ShiftRecipe
  sample(nSamples: number, options?: DrawOptions): ShiftDataset
  dispose(): void
}

export declare function sweepGrid<G extends Process, A extends Record<string, readonly unknown[]>>(
  generator: G, axes: A,
  options: { sample: G extends SeriesGenerator ? Omit<SeriesSample, 'seed'> : Parameters<G['sample']>[0]; seeds?: readonly number[]; offset?: number }
): AsyncGenerator<{ values: { [K in keyof A]: A[K][number] }; seed: number; data: ReturnType<G['sample']> }>
export declare function capabilities(process: Process): {
  queries: string[]; interventions: boolean; offsetUnit: Exclude<CatalogEntry['unit'], 'matrix'>
}
type CatalogProcess<N extends string> =
  N extends GeneratorName ? Generator :
  N extends SeriesPreset ? SeriesGenerator :
  N extends 'randomFunction' | 'randomBoundary' ? FunctionGenerator :
  N extends 'sparseRegression' | 'sparseClassification' ? SparseGenerator :
  N extends `${ShiftKind}Shift` ? ShiftGenerator :
  N extends 'table' | 'proxies' | 'multioutput' | 'multilabel' | 'uplift' ? TableGenerator :
  N extends 'clusters' | 'bayesError' ? ClusterGenerator :
  N extends 'survival' ? SurvivalGenerator :
  N extends 'ranking' ? RankingGenerator :
  N extends 'sequence' ? SequenceGenerator :
  N extends 'grouped' ? GroupedGenerator :
  N extends 'longitudinal' ? LongitudinalGenerator :
  N extends 'regressionDrift' ? DriftGenerator<NamedRecipe<RegressionDrift>> :
  N extends 'drift' | 'thresholdDrift' | 'covariateDrift' ? DriftGenerator<BinaryRecipe> : Process
type CatalogParams<N extends string> =
  N extends GeneratorName ? Params :
  N extends SeriesPreset ? Partial<SeriesOptions> :
  N extends 'randomFunction' | 'randomBoundary' ? Partial<FunctionOptions> :
  N extends 'sparseRegression' | 'sparseClassification' ? Partial<SparseOptions> :
  N extends `${ShiftKind}Shift` ? ShiftOptions :
  N extends 'table' | 'proxies' | 'multioutput' | 'multilabel' ? TableOptions & { columns?: TableColumn[] } :
  N extends 'uplift' ? Parameters<typeof TableGenerator.uplift>[0] :
  N extends 'clusters' ? ClusterOptions & { centers?: number[][] } :
  N extends 'bayesError' ? { error?: number; nFeatures?: number } :
  N extends 'survival' ? SurvivalOptions & { coefficients?: NumericVector } :
  N extends 'ranking' ? Parameters<typeof RankingGenerator.create>[0] :
  N extends 'sequence' ? SequenceOptions :
  N extends 'grouped' ? GroupedOptions :
  N extends 'longitudinal' ? LongitudinalOptions :
  N extends 'regressionDrift' ? Partial<RegressionDrift> :
  N extends 'thresholdDrift' ? Partial<ThresholdDrift> :
  N extends 'covariateDrift' ? Partial<CovariateDrift> :
  N extends 'drift' ? DefaultDrift : Record<string, unknown>
type SeededName = 'classification' | 'regression' | 'blobs' | 'randomFunction' | 'randomBoundary' |
  'sparseRegression' | 'sparseClassification'
type WithoutSeed<T> = T extends unknown ? Omit<T, 'seed'> : never
type SampleOptions<N extends string> = object & WithoutSeed<NonNullable<CatalogParams<N>>> & DrawOptions &
  (N extends SeededName ? { processSeed?: number } : {}) &
  (N extends SeriesPreset ? Partial<SeriesSample> :
    CatalogProcess<N> extends TableGenerator ? { interventions?: Record<string, number> } : {})

export declare function create<N extends string>(
  name: Exclude<N, 'contaminate'>,
  options?: N extends SeededName ? CatalogParams<N> : WithoutSeed<CatalogParams<N>>
): Promise<CatalogProcess<N>>
export declare function sample(name: 'contaminate', X: MatrixInput, options?: ContaminationOptions): ReturnType<typeof contaminate>
export declare function sample<N extends string>(
  name: Exclude<N, 'contaminate'>, options?: SampleOptions<N>
): Promise<ReturnType<CatalogProcess<N>['sample']>>
export declare function sample<N extends string>(
  name: Exclude<N, 'contaminate' | SeriesPreset>,
  size: Parameters<CatalogProcess<N>['sample']>[0], options?: SampleOptions<N>
): Promise<ReturnType<CatalogProcess<N>['sample']>>

type Restored<R extends Process['recipe'], G extends Process = Process> =
  G extends Process ? R extends G['recipe'] ? R extends DriftRecipe ? DriftGenerator<R> : G : never : never
export declare function fromRecipe<R extends Process['recipe']>(recipe: R): Promise<Restored<R>>
