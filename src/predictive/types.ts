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

export type DatasetClassification = 'user_uploaded' | 'synthetic_template_demo' | 'unknown';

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
  validationMethod?: 'row_level_random_stratified';
  evaluatedClassCount?: number;
  missingTestClasses?: RiskClass[];
  datasetClassification?: DatasetClassification;
  warnings?: EvaluationWarning[];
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
  /** Training-partition-only preprocessing statistics (mean, std, median, etc.) reused for test evaluation and inference. */
  normalizationStats: Record<FeatureName, FeatureNormalizationStat>;
  /** Identifies whether normalizationStats were fit strictly on the training split ('train_only') or on a legacy pre-E3.1 dataset. */
  preprocessingScope?: 'train_only' | 'legacy_global';
  trees: DecisionTreeNode[];
  evaluation: ModelEvaluationMetrics;
  featureImportances: FeatureImportanceEntry[];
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
  datasetReport: DatasetQualityReport | null;
  preparedRecords: PreparedRecord[]; // stored for retraining with new hyperparameters
  historicalGrid: number[] | null;   // optional 4096 values (0-1) from uploaded coords
  lastUpdatedAt: string;
}
