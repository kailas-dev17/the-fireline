/**
 * Shared types for the Predictive Wildfire Intelligence module.
 * Kept strictly independent from React UI and prepared for future Adaption AI integration.
 */

export type RiskClass = 'LOW' | 'MODERATE' | 'HIGH' | 'CRITICAL';

export const RISK_CLASSES: readonly RiskClass[] = ['LOW', 'MODERATE', 'HIGH', 'CRITICAL'] as const;

export const RISK_CLASS_COLORS: Record<RiskClass, string> = {
  LOW: '#2d9e68',       // Green
  MODERATE: '#eab308',  // Yellow
  HIGH: '#f97316',      // Orange
  CRITICAL: '#dc2626',  // Red
};

export const RISK_CLASS_RGB: Record<RiskClass, [number, number, number]> = {
  LOW: [45, 158, 104],
  MODERATE: [234, 179, 8],
  HIGH: [249, 115, 22],
  CRITICAL: [220, 38, 38],
};

export const ENGINEERED_FEATURE_NAMES = [
  'temperatureC',
  'humidityPct',
  'windSpeedKmh',
  'windDirectionAlignment',
  'vegetationDensity',
  'vegetationMoisturePct',
  'elevationM',
  'slopeDeg',
  'distanceToFireM',
  'neighborBurningCount',
  'historicalFireOccurrence',
] as const;

export type FeatureName = (typeof ENGINEERED_FEATURE_NAMES)[number];

/**
 * Approved causal 6-feature subset genuinely observable/derivable from BLACKOUT CAL01
 * via B2 weather fusion and B3 fire-front reconstruction (no terrain/fuel/history fabrication).
 */
export const CAL01_CAUSAL_FEATURE_NAMES = [
  'temperatureC',
  'humidityPct',
  'windSpeedKmh',
  'windDirectionAlignment',
  'distanceToFireM',
  'neighborBurningCount',
] as const;

export type Cal01FeatureName = (typeof CAL01_CAUSAL_FEATURE_NAMES)[number];

export const FEATURE_META: Record<
  FeatureName,
  { label: string; unit: string; description: string; min: number; max: number }
> = {
  temperatureC: {
    label: 'Temperature',
    unit: '°C',
    description: 'Ambient air temperature adjusted slightly for cell elevation.',
    min: -10,
    max: 60,
  },
  humidityPct: {
    label: 'Relative Humidity',
    unit: '%',
    description: 'Atmospheric moisture suppressing fine-fuel ignition.',
    min: 0,
    max: 100,
  },
  windSpeedKmh: {
    label: 'Wind Speed',
    unit: 'km/h',
    description: 'Sustained surface wind speed driving convective spread.',
    min: 0,
    max: 150,
  },
  windDirectionAlignment: {
    label: 'Wind Alignment',
    unit: 'cos',
    description: 'Cosine alignment (-1 upwind to +1 downwind) relative to active fire push.',
    min: -1,
    max: 1,
  },
  vegetationDensity: {
    label: 'Vegetation Density',
    unit: 'index',
    description: 'Combined local fuel load and global canopy density multiplier.',
    min: 0,
    max: 2.5,
  },
  vegetationMoisturePct: {
    label: 'Vegetation Moisture',
    unit: '%',
    description: 'Effective live/dead fuel moisture percentage for the cell.',
    min: 0,
    max: 100,
  },
  elevationM: {
    label: 'Terrain Elevation',
    unit: 'm',
    description: 'Height above sea level including baseline terrain offset.',
    min: 0,
    max: 4500,
  },
  slopeDeg: {
    label: 'Terrain Slope',
    unit: '°',
    description: 'Local terrain slope magnitude from central elevation differences.',
    min: 0,
    max: 75,
  },
  distanceToFireM: {
    label: 'Distance to Fire',
    unit: 'm',
    description: 'Euclidean distance from cell center to nearest active burning cell.',
    min: 0,
    max: 9100,
  },
  neighborBurningCount: {
    label: 'Burning Neighbors',
    unit: 'cells',
    description: 'Count of active burning cells in the 8-cell Moore neighborhood (0–8).',
    min: 0,
    max: 8,
  },
  historicalFireOccurrence: {
    label: 'Historical Occurrence',
    unit: 'freq',
    description: 'Normalized historical fire incidence (0–1) when dataset records exist.',
    min: 0,
    max: 1,
  },
};

export type FeatureVector = Record<FeatureName, number>;

export type MissingValueStrategy = 'impute_median' | 'reject_row';

export type IssueSeverity = 'warning' | 'error';

export type DatasetIssueType =
  | 'missing_value'
  | 'invalid_type'
  | 'out_of_range'
  | 'duplicate_row'
  | 'outlier'
  | 'missing_label'
  | 'invalid_label';

export interface DatasetIssue {
  rowIndex: number; // 1-based row number in uploaded file
  field: string;
  type: DatasetIssueType;
  severity: IssueSeverity;
  rawValue: string;
  actionTaken: string;
}

export interface FeatureNormalizationStat {
  feature: FeatureName;
  mean: number;
  std: number;
  min: number;
  max: number;
  median: number;
  q1: number;
  q3: number;
  missingCount: number;
  outlierCount: number;
}

export interface PreparedRecord {
  rowIndex: number;
  x?: number;
  y?: number;
  /** Optional scenario/checkpoint grouping keys (used for CAL01 Leave-One-Checkpoint-Out CV). */
  checkpointStep?: number;
  cellId?: string;
  /** Pre-imputation parsed/domain-clamped feature values (null for missing/invalid) used for leak-free train-only splitting. */
  rawFeatures?: Partial<Record<FeatureName, number | null>>;
  features: FeatureVector;
  normalizedFeatures: number[];
  label: RiskClass | null;
  labelIndex: number | null;
  status: 'valid' | 'repaired' | 'rejected';
  isDuplicate: boolean;
  hasOutlier: boolean;
  issues: DatasetIssue[];
}

export type DatasetClassification =
  | 'user_uploaded'
  | 'synthetic_template_demo'
  | 'blackout_cal01_calibration'
  | 'unknown';

export interface DatasetQualityReport {
  sourceName: string;
  format: 'csv' | 'json';
  uploadedAt: string;
  dataClassification: DatasetClassification;
  missingValueStrategy: MissingValueStrategy;
  totalRows: number;
  validRows: number;
  repairedRows: number;
  rejectedRows: number;
  duplicateRows: number;
  outlierRows: number;
  labelledRows: number;
  unlabelledRows: number;
  hasHistoricalColumn: boolean;
  hasCoordinateColumns: boolean;
  classDistribution: Record<RiskClass, number>;
  featureStats: FeatureNormalizationStat[];
  issuesSample: DatasetIssue[]; // Up to 150 explicit issues; never silently dropped
  totalIssuesCount: number;
  canTrainModel: boolean;
  readinessNotes: string[];
}

export interface PreprocessedDataset {
  report: DatasetQualityReport;
  records: PreparedRecord[];
  featureStatsMap: Record<FeatureName, FeatureNormalizationStat>;
}

export interface RandomForestConfig {
  numTrees: number;          // 5 - 80
  maxDepth: number;          // 2 - 14
  minSamplesSplit: number;   // 2 - 20
  maxFeatures: number;       // 1 - 11
  testSplitRatio: number;    // 0.1 - 0.4
  seed: number;
}

export type DecisionTreeNode =
  | {
      type: 'leaf';
      classCounts: [number, number, number, number];
      probs: [number, number, number, number];
      predictedIndex: number;
    }
  | {
      type: 'split';
      featureIndex: number;
      threshold: number;
      left: DecisionTreeNode;
      right: DecisionTreeNode;
    };

export interface ClassMetric {
  riskClass: RiskClass;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export type EvaluationWarningCode =
  | 'small_test_set'
  | 'low_class_support'
  | 'missing_test_classes'
  | 'synthetic_dataset'
  | 'unknown_dataset_source';

export interface EvaluationWarning {
  code: EvaluationWarningCode;
  severity: 'warning' | 'info';
  title: string;
  message: string;
}

export interface Cal01ClassMetric {
  riskClass: RiskClass;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface Cal01BinaryTargetMetrics {
  sampleCount: number;
  positiveCount: number;
  prAuc: number;
  brierScore: number;
  logLoss: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface Cal01EvaluationSummary {
  sampleCount: number;
  accuracy: number;
  majorityBaselineAccuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  evaluatedClassCount: number;
  perClass: Cal01ClassMetric[];
  confusionMatrix: number[][]; // 4x4 [actual][predicted]
  highBinary: Cal01BinaryTargetMetrics; // HIGH (+1..+3 steps) one-vs-rest
  multiclassBrierScore: number | null;
  multiclassLogLoss: number | null;
  nearFront: {
    distanceThresholdM: number;
    sampleCount: number;
    positiveAnyCount: number; // MODERATE + HIGH
    positiveHighCount: number; // HIGH only
    hardNegativeCount: number; // LOW with distanceToFireM <= threshold
    accuracy: number;
    macroF1: number;
    highPrAuc: number;
    highBrierScore: number;
    highF1: number;
    anySpreadPrAuc: number;
    anySpreadBrierScore: number;
    anySpreadF1: number;
  };
}

export interface Cal01BaselineComparisonRow {
  modelId:
    | 'random_forest_cal01'
    | 'majority_class'
    | 'distance_only'
    | 'heuristic_baseline'
    | 'b4_forecast';
  label: string;
  description: string;
  probabilityStatus: 'calibrated_b4' | 'forest_leaf_proportions' | 'deterministic_baseline' | 'distance_logistic' | 'constant_majority';
  metrics: Cal01EvaluationSummary;
}

export interface Cal01CheckpointFoldReport {
  heldOutCutoffStep: number;
  trainingCutoffs: number[];
  trainCount: number;
  testCount: number;
  classSupport: Record<RiskClass, number>;
  metrics: Cal01EvaluationSummary;
}

export interface FeatureSupportRange {
  feature: Cal01FeatureName;
  min: number;
  max: number;
  q1: number;
  q3: number;
  median: number;
  mean: number;
  std: number;
}

export interface OodFeatureCheck {
  feature: Cal01FeatureName;
  label: string;
  unit: string;
  liveValue: number;
  trainMin: number;
  trainMax: number;
  status: 'in_range' | 'out_of_distribution';
  direction: 'below' | 'above' | 'within';
}

export interface Cal01OodReport {
  isOutOfDistribution: boolean;
  checkedCount: number;
  outOfRangeCount: number;
  checks: OodFeatureCheck[];
  summary: string;
}

export interface Cal01UpstreamIsolationStatus {
  b2TruthRestricted: boolean;
  b2TelemetryRestricted: boolean;
  b3ModelRestricted: boolean;
  b3ThresholdRestricted: boolean;
  b4BaselineRestricted: boolean;
  nestedTrainingOofVerified: boolean;
  checkpoint66UntouchedDuringSelection: boolean;
  blindGroundTruthAccessed: false;
}

export interface Cal01DecisionRuleCandidate {
  rule: 'argmax' | 'balanced_prior_adjusted';
  valAccuracy: number;
  valMacroF1: number;
  valHighF1: number;
  valHighPrAuc: number;
  valMulticlassLogLoss: number | null;
}

export interface Cal01ForwardThreeWayReport {
  validationScheme: 'forward_only_three_way';
  trainCheckpoints: number[];
  validationCheckpoint: number;
  testCheckpoint: number;
  maxCalibrationTelemetryStep: number;
  trainCount: number;
  validationCount: number;
  testCount: number;
  validationClassSupport: Record<RiskClass, number>;
  testClassSupport: Record<RiskClass, number>;
  ruleCandidatesOnValidation: Cal01DecisionRuleCandidate[];
  selectedDecisionRule: 'argmax' | 'balanced_prior_adjusted';
  selectionCriterion: string;
  validationMetrics: Cal01EvaluationSummary;
  validationBaselines: Cal01BaselineComparisonRow[];
  testMetrics: Cal01EvaluationSummary;
  testBaselines: Cal01BaselineComparisonRow[];
  upstreamB3BurningThreshold: number;
  upstreamB3ModelVersion: string;
  upstreamB4ModelVersion: string;
}

export interface LegacyPhase2ModelSnapshot {
  id: string;
  name: string;
  trainedAt: string;
  cohortSize: number;
  b3BurningThreshold: number | null;
  upstreamLeaked: true;
  leakageDisclosure: string;
  locoSummary: Cal01EvaluationSummary;
  locoBaselines: Cal01BaselineComparisonRow[];
  forwardTwoWaySummary?: Cal01EvaluationSummary;
  forwardTwoWayBaselines?: Cal01BaselineComparisonRow[];
}

export interface Cal01TrainingReport {
  version: string;
  validationPipelineVersion?: 'phase2_global_upstream' | 'phase3_leakage_free_nested_v1';
  calibrationScenario: 'CAL01';
  trainedAt: string;
  datasetFingerprint?: string;
  checkpoints: number[];
  cohortDefinition: string;
  cohortSize: number;
  classDistribution: Record<RiskClass, number>;
  trainedClasses: RiskClass[];
  omittedClasses: RiskClass[];
  featureNames: Cal01FeatureName[];
  weightingStrategy: 'inverse_frequency_balanced' | 'none';
  b3ModelVersion: string;
  b4ModelVersion: string;
  b3BurningThreshold: number;
  temporalIntegrityVerified: boolean;
  blindGroundTruthAccessed: false;
  upstreamIsolation?: Cal01UpstreamIsolationStatus;
  featureSupportRanges?: FeatureSupportRange[];
  oodWarningThresholds?: Record<Cal01FeatureName, { min: number; max: number }>;
  nestedPipelineStats?: {
    uniqueRestrictedB2B3Fits: number;
    uniqueRestrictedB4Fits: number;
    durationMs: number;
  };
  loco: {
    validationScheme: 'leave_one_checkpoint_out';
    pooledOof: Cal01EvaluationSummary;
    perCheckpointFolds: Cal01CheckpointFoldReport[];
    baselines: Cal01BaselineComparisonRow[];
  };
  forwardTemporal: {
    validationScheme: 'forward_only_temporal_split';
    trainCheckpoints: number[];
    testCheckpoints: number[];
    trainCount: number;
    testCount: number;
    classSupport: Record<RiskClass, number>;
    metrics: Cal01EvaluationSummary;
    perCheckpoint: Cal01CheckpointFoldReport[];
    baselines: Cal01BaselineComparisonRow[];
  };
  forwardThreeWay?: Cal01ForwardThreeWayReport;
  legacyPhase2Snapshot?: LegacyPhase2ModelSnapshot | null;
  limitations: string[];
}

export interface ModelEvaluationMetrics {
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  perClass: ClassMetric[];
  confusionMatrix: number[][]; // 4x4 [actual][predicted]
  trainCount: number;
  testCount: number;
  testSplitRatio: number;
  validationMethod?: 'row_level_random_stratified' | 'leave_one_checkpoint_out';
  evaluatedClassCount?: number;
  missingTestClasses?: RiskClass[];
  datasetClassification?: DatasetClassification;
  warnings?: EvaluationWarning[];
  majorityBaselineAccuracy?: number;
  highPrAuc?: number;
  highBrierScore?: number;
  multiclassBrierScore?: number | null;
  multiclassLogLoss?: number | null;
}

export interface FeatureImportanceEntry {
  feature: FeatureName;
  label: string;
  importancePct: number; // sums to 100
}

export interface TrainedRandomForestModel {
  id: string;
  name: string;
  algorithm: 'random_forest_classifier';
  trainedAt: string;
  datasetSourceName: string;
  datasetClassification: DatasetClassification;
  config: RandomForestConfig;
  featureNames: FeatureName[];
  featureSchemaVersion?: 'fireline_11_v1' | 'blackout_cal01_6_v1';
  trainedClasses?: RiskClass[];
  classWeighting?: 'none' | 'inverse_frequency_balanced';
  /** Optional training-fold class priors for balanced-accuracy argmax (never alters saved leaf probs). */
  classDecisionPriors?: [number, number, number, number];
  discreteDecisionRule?: 'argmax' | 'balanced_prior_adjusted';
  /** Training-partition-only preprocessing statistics (mean, std, median, etc.) reused for test evaluation and inference. */
  normalizationStats: Record<FeatureName, FeatureNormalizationStat>;
  /** Identifies whether normalizationStats were fit strictly on the training split ('train_only') or on a legacy pre-E3.1 dataset. */
  preprocessingScope?: 'train_only' | 'legacy_global';
  trees: DecisionTreeNode[];
  evaluation: ModelEvaluationMetrics;
  featureImportances: FeatureImportanceEntry[];
  cal01Report?: Cal01TrainingReport;
}

export interface CellFactorContribution {
  feature: FeatureName;
  label: string;
  valueLabel: string;
  contributionPct: number; // relative share of cell risk driver
  direction: 'raises_risk' | 'reduces_risk' | 'neutral';
}

export interface CellPrediction {
  x: number;
  y: number;
  riskClass: RiskClass;
  riskIndex: number; // 0 (LOW) .. 3 (CRITICAL)
  riskScore: number; // 0 - 100 continuous summary score
  classProbs: [number, number, number, number];
  features: FeatureVector;
  topFactors: CellFactorContribution[];
  modelOrigin: 'trained_random_forest' | 'heuristic_baseline';
}

export interface GridPredictionSummary {
  modelOrigin: 'trained_random_forest' | 'heuristic_baseline';
  modelName: string;
  modelId: string | null;
  trainedAt: string | null;
  riskClassGrid: Uint8Array; // length 4096, values 0..3 (LOW..CRITICAL)
  riskScoreGrid: Float32Array; // length 4096, 0..100
  classCounts: Record<RiskClass, number>;
  classPercentages: Record<RiskClass, number>;
  topContributingFactors: FeatureImportanceEntry[];
  highestRiskRegions: {
    sector: string;
    quadrant: string;
    meanScore: number;
    criticalCells: number;
    highCells: number;
    dominantClass: RiskClass;
  }[];
  vulnerableZones: {
    x: number;
    y: number;
    riskClass: RiskClass;
    riskScore: number;
    distanceToFireM: number;
    primaryDriver: string;
  }[];
}

/**
 * Pluggable interface for future predictive ML or Adaption AI risk engines.
 */
export interface PredictiveModelAdapter {
  id: string;
  name: string;
  isTrainedModel: boolean;
  predict(features: FeatureVector[]): {
    riskClasses: Uint8Array;
    riskScores: Float32Array;
    probs: Float32Array; // flat length N * 4
  };
}

export interface PersistedPredictiveState {
  model: TrainedRandomForestModel | null;
  /** Immutable archived Phase 2 CAL01 model preserved verbatim when Phase 3 is promoted. */
  legacyPhase2Model?: TrainedRandomForestModel | null;
  datasetReport: DatasetQualityReport | null;
  preparedRecords: PreparedRecord[]; // stored for retraining with new hyperparameters
  historicalGrid: number[] | null;   // optional 4096 values (0-1) from uploaded coords
  lastUpdatedAt: string;
}
