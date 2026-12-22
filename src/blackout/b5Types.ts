import type { ForecastHorizonMinutes } from './b4Types.ts';

export type B5CalibrationScenario = 'CAL01';
export type B5BlindScenario = 'BLIND01' | 'BLIND02';
export type B5ScenarioId = B5CalibrationScenario | B5BlindScenario;

export type B5BaselineId = 'persistence' | 'physics_only' | 'full_b4';

export type B5HorizonKey = '30m' | '60m' | '120m_causal';

export type B5EvaluationTargetKey =
  | 'new_affected_30m'
  | 'new_affected_60m'
  | 'cumulative_affected_30m'
  | 'cumulative_affected_60m'
  | 'active_burning_120m_causal';

// =========================================================================
// Temporal Causality & Blind-Isolation Audit Contracts
// =========================================================================

export interface B5TemporalCausalityAudit {
  enforcedRule: 'available_step <= cutoff_step';
  scenarioId: string;
  cutoffStep: number;
  excludedLateThermalCount: number;
  excludedLateWeatherCount: number;
  maxIncludedAvailableStep: number | null;
  verifiedNoLeakage: boolean;
}

export interface B5IsolationAudit {
  calibrationScenario: B5CalibrationScenario;
  evaluatedTruthScenarios: B5CalibrationScenario[];
  blindScenariosAudited: string[];
  blindGroundTruthAccessed: false;
  originalDatasetMutated: false;
  deterministicSeeds: number[];
  verifiedIsolated: boolean;
}

// =========================================================================
// Core Evaluation Metrics & Calibration Diagnostics Contracts
// =========================================================================

export interface B5BinaryForecastMetrics {
  sampleCount: number;
  positiveCount: number;
  predictedPositiveCount: number;
  threshold: number;
  baseRate: number;
  meanPredictedProbability: number;
  calibrationBias: number; // meanPredictedProbability - baseRate
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  brierScore: number;
  brierSkillScore: number; // 1 - brierScore / (baseRate * (1 - baseRate))
  logLoss: number;
  precision: number;
  recall: number;
  specificity: number;
  accuracy: number;
  f1Score: number;
  iou: number;
  sharpness: number; // variance of predicted probabilities
  expectedCalibrationError: number;
  maxCalibrationError: number;
}

export interface B5ReliabilityBin {
  binIndex: number;
  lower: number;
  upper: number;
  count: number;
  fraction: number;
  meanPredicted: number;
  empiricalRate: number;
  absGap: number;
  signedGap: number; // meanPredicted - empiricalRate
}

export interface B5BrierDecomposition {
  brierScore: number;
  reliability: number; // lower is better (0 = perfectly calibrated)
  resolution: number; // higher is better (ability to separate outcomes from base rate)
  uncertainty: number; // irreducible climatological variance p_bar * (1 - p_bar)
}

export interface B5CalibrationDiagnostics {
  expectedCalibrationError: number;
  maxCalibrationError: number;
  brierDecomposition: B5BrierDecomposition;
  calibrationSlope: number;
  calibrationIntercept: number;
  reliabilityBins: B5ReliabilityBin[];
}

export interface B5StratifiedMetricBundle {
  overall: B5BinaryForecastMetrics;
  directlyObserved: B5BinaryForecastMetrics;
  spatiallyInferred: B5BinaryForecastMetrics;
  calibration: B5CalibrationDiagnostics;
}

export interface B5MetricDelta {
  brierDelta: number; // candidate - reference (negative = improvement)
  logLossDelta: number; // candidate - reference (negative = improvement)
  f1Delta: number; // candidate - reference (positive = improvement)
  iouDelta: number; // candidate - reference (positive = improvement)
  eceDelta: number; // candidate - reference (negative = improvement)
  brierSkillDelta: number; // candidate - reference (positive = improvement)
  improvedBrier: boolean;
  improvedLogLoss: boolean;
  improvedF1: boolean;
}

// =========================================================================
// Baseline Forecast & Comparison Contracts (Persistence, Physics-Only, Full B4)
// =========================================================================

export interface B5BaselineDescriptor {
  id: B5BaselineId;
  name: string;
  description: string;
  usesSensorFusion: boolean;
  usesPhysicsPropagation: boolean;
  usesCal01Calibration: boolean;
  causalOnly: true;
}

export interface B5BaselineCellPrediction {
  cellIndex: number;
  cellId: string;
  newlyAffectedProbability30m: number;
  newlyAffectedProbability60m: number;
  expectedAffectedProbability30m: number;
  expectedAffectedProbability60m: number;
  burningProbability30m: number;
  burningProbability60m: number;
}

export interface B5BaselineCheckpointForecast {
  baselineId: B5BaselineId;
  scenarioId: string;
  cutoffStep: number;
  targetStep30m: number;
  targetStep60m: number;
  predictions: B5BaselineCellPrediction[];
  temporalAudit: B5TemporalCausalityAudit;
}

export interface B5BaselineTargetComparison {
  target: B5EvaluationTargetKey;
  horizon: B5HorizonKey;
  baselineMetrics: Record<B5BaselineId, B5StratifiedMetricBundle>;
  fullB4VsPersistence: B5MetricDelta;
  fullB4VsPhysicsOnly: B5MetricDelta;
}

export interface B5PerCheckpointBaselineComparison {
  cutoffStep: number;
  targetComparisons: B5BaselineTargetComparison[];
}

export interface B5BaselineComparisonReport {
  calibrationScenario: B5CalibrationScenario;
  validationScheme: 'cal01_checkpoint_evaluated_strictly_causal';
  checkpointsEvaluated: number[];
  descriptors: Record<B5BaselineId, B5BaselineDescriptor>;
  pooledComparisons: B5BaselineTargetComparison[];
  perCheckpointComparisons: B5PerCheckpointBaselineComparison[];
}

// =========================================================================
// Uncertainty Analysis Contracts
// =========================================================================

export interface B5UncertaintySliceMetrics {
  sliceName: string;
  cellCount: number;
  meanUncertainty: number;
  meanConfidence: number;
  meanAbsError: number | null;
  brierScore: number | null;
  errorRate: number | null;
  meanPredictedProbability?: number | null;
  empiricalRate?: number | null;
  expectedCalibrationError?: number | null;
}

export interface B5UncertaintyErrorCorrelation {
  target: B5EvaluationTargetKey;
  sampleCount: number;
  pearsonUncertaintyVsAbsError: number;
  spearmanUncertaintyVsAbsError: number;
  lowUncertaintyQuartileError: number;
  highUncertaintyQuartileError: number;
  uncertaintyDiscriminatesErrors: boolean;
  overallErrorRate?: number;
  highConfidenceCellCount?: number;
  highConfidenceErrorRate?: number;
  highConfidenceMeanAbsError?: number;
  highConfidenceDisproportionatelyWrong?: boolean;
  quartiles: B5UncertaintySliceMetrics[];
}

export interface B5BlindUncertaintySnapshot {
  scenarioId: B5BlindScenario;
  cutoffStep: number;
  meanUncertainty30m: number;
  meanUncertainty60m: number;
  observedMeanUncertainty60m: number;
  inferredMeanUncertainty60m: number;
  monotonicGrowthFraction: number;
}

export interface B5UncertaintyAnalysisReport {
  calibrationScenario: B5CalibrationScenario;
  observedVsInferred30m?: {
    directlyObserved: B5UncertaintySliceMetrics;
    spatiallyInferred: B5UncertaintySliceMetrics;
  };
  observedVsInferred60m: {
    directlyObserved: B5UncertaintySliceMetrics;
    spatiallyInferred: B5UncertaintySliceMetrics;
  };
  horizonUncertaintyGrowth: {
    meanUncertainty30m: number;
    meanUncertainty60m: number;
    meanGrowthDelta: number;
    monotonicGrowthFraction: number;
  };
  errorCalibrationByTarget: B5UncertaintyErrorCorrelation[];
  blindUncertaintySnapshots: B5BlindUncertaintySnapshot[];
}

// =========================================================================
// Robustness & Sensitivity Experiment Contracts
// =========================================================================

export type B5RobustnessPerturbationType =
  | 'sensor_dropout'
  | 'missing_weather_observations'
  | 'packet_delay_inflation'
  | 'thermal_noise_injection'
  | 'sensor_disagreement'
  | 'reduced_sensor_quality'
  | 'weather_direction_perturbation'
  | 'weather_speed_spike_injection'
  | 'source_blackout';

export interface B5RobustnessExperimentConfig {
  experimentId: string;
  perturbationType: B5RobustnessPerturbationType;
  label: string;
  description: string;
  seed: number;
  severityLevel: number; // normalized [0, 1] or physical magnitude documented in params
  targetScenario: B5ScenarioId;
  cutoffSteps: number[];
  params: Record<string, number | string | boolean>;
}

export interface B5ProbabilityInvariantCheck {
  totalCellsChecked: number;
  boundsPreserved: boolean;
  monotonicNewAffectedPreserved: boolean;
  alreadyAffectedCapPreserved: boolean;
  burningWithinAffectedPreserved: boolean;
  horizonUncertaintyMonotonicPreserved: boolean;
  allInvariantsPreserved: boolean;
  violationCount: number;
}

export interface B5RobustnessDegradationMetrics {
  referenceMetrics: B5BinaryForecastMetrics | null;
  perturbedMetrics: B5BinaryForecastMetrics | null;
  metricDelta: B5MetricDelta | null;
  meanAbsoluteProbabilityShift: number;
  maxAbsoluteProbabilityShift: number;
  meanUncertaintyShift: number;
}

export interface B5RobustnessExperimentResult {
  config: B5RobustnessExperimentConfig;
  status?: 'completed' | 'failed';
  errorMessage?: string | null;
  sampleSizeCells?: number;
  affectedThermalPacketCount?: number;
  affectedWeatherPacketCount?: number;
  provenancePreserved?: boolean;
  originalDatasetMutated: false;
  blindGroundTruthAccessed: false;
  temporalCausalityPreserved: boolean;
  invariants: B5ProbabilityInvariantCheck;
  cal01TargetDegradation: Partial<Record<B5EvaluationTargetKey, B5RobustnessDegradationMetrics>>;
  stabilitySummary: {
    meanProbShift30m: number;
    meanProbShift60m: number;
    meanUncertaintyShift30m: number;
    meanUncertaintyShift60m: number;
    expectedExpansionShift30m: number;
    expectedExpansionShift60m: number;
  };
}

export type B5SensitivityFactor =
  | 'wind_speed_multiplier'
  | 'wind_direction_offset_deg'
  | 'humidity_offset_pct'
  | 'missing_weather_variables'
  | 'thermal_dropout_rate'
  | 'horizon_minutes';

export interface B5SensitivityPoint {
  factorValue: number;
  label: string;
  // 1. Physical propagation model response
  physicsExpectedNew30mCells?: number;
  physicsExpectedNew60mCells?: number;
  atmosphericSpreadIndex?: number;
  dominantSpreadBearingDeg?: number | null;
  // 2. Calibrated forecast probability response
  expectedNewlyAffected30mCells: number;
  expectedNewlyAffected60mCells: number;
  expectedBurning30mCells: number;
  expectedBurning60mCells: number;
  meanAbsProbShift60m?: number;
  meanUncertainty60m: number;
  // 3. CAL01 predictive accuracy response (null on blind scenarios)
  cal01New30Brier: number | null;
  cal01New60Brier: number | null;
  cal01New30F1?: number | null;
  cal01New60F1?: number | null;
  cal01New60LogLoss?: number | null;
  cal01New60Ece?: number | null;
}

export interface B5SensitivitySweepResult {
  sweepId: string;
  factor: B5SensitivityFactor;
  label: string;
  description: string;
  scenarioId: B5ScenarioId;
  cutoffStep: number;
  seed: number;
  originalDatasetMutated: false;
  blindGroundTruthAccessed: false;
  points: B5SensitivityPoint[];
  physicsResponseRangeNew60mCells?: number;
  responseRangeNew60mCells: number;
  physicallyConsistentResponse: boolean;
  accuracyCaveat?: string;
}

// =========================================================================
// Machine-Readable Evaluation & Visualization Payloads
// =========================================================================

export interface B5EvaluationReport {
  version: string;
  generatedOffline: true;
  deterministic: true;
  isolationAudit: B5IsolationAudit;
  temporalAudits: B5TemporalCausalityAudit[];
  baselineComparison: B5BaselineComparisonReport;
  uncertaintyAnalysis: B5UncertaintyAnalysisReport;
  robustnessResults: B5RobustnessExperimentResult[];
  sensitivityResults: B5SensitivitySweepResult[];
  limitations: string[];
}

export interface B5BaselineTableRow {
  target: B5EvaluationTargetKey;
  horizon: B5HorizonKey;
  baselineId: B5BaselineId;
  baselineName: string;
  brierScore: number;
  brierSkillScore: number;
  logLoss: number;
  precision: number;
  recall: number;
  f1Score: number;
  iou: number;
  expectedCalibrationError: number;
}

export interface B5ReliabilityDiagramSeries {
  target: B5EvaluationTargetKey;
  baselineId: B5BaselineId;
  expectedCalibrationError: number;
  maxCalibrationError: number;
  bins: B5ReliabilityBin[];
}

export interface B5RobustnessChartSeries {
  experimentId: string;
  perturbationType: B5RobustnessPerturbationType;
  label: string;
  targetScenario: B5ScenarioId;
  severityLevel: number;
  meanProbShift30m: number;
  meanProbShift60m: number;
  meanUncertaintyShift60m: number;
  cal01New60BrierDelta: number | null;
  allInvariantsPreserved: boolean;
}

export interface B5VisualizationPayload {
  version: string;
  calibrationScenario: B5CalibrationScenario;
  horizonsEvaluatedMinutes: ForecastHorizonMinutes[];
  baselineComparisonTable: B5BaselineTableRow[];
  reliabilityDiagrams: B5ReliabilityDiagramSeries[];
  uncertaintyErrorQuartiles: B5UncertaintyErrorCorrelation[];
  robustnessSeries: B5RobustnessChartSeries[];
  sensitivityCurves: B5SensitivitySweepResult[];
  blindUncertaintySnapshots: B5BlindUncertaintySnapshot[];
  auditSummary: {
    blindGroundTruthAccessed: false;
    originalDatasetMutated: false;
    allTemporalCausalityVerified: boolean;
    deterministicSeedsCount: number;
  };
}

// =========================================================================
// Stage B5.4 Unified Evaluation Service & Executive Summary Contracts
// =========================================================================

export type B5ExecutionStatus = 'idle' | 'running' | 'completed' | 'failed';

export interface B5BestApproachFinding {
  target: B5EvaluationTargetKey;
  horizon: B5HorizonKey;
  bestBrierBaseline: B5BaselineId;
  bestBrierValue: number;
  bestLogLossBaseline: B5BaselineId;
  bestLogLossValue: number;
  bestF1Baseline: B5BaselineId;
  bestF1Value: number;
  bestIouBaseline: B5BaselineId;
  bestIouValue: number;
  bestEceBaseline: B5BaselineId;
  bestEceValue: number;
}

export interface B5ExecutiveSummary {
  overallStatus: 'completed' | 'failed';
  headlineVerdict: string;
  keyFindings: string[];
  bestApproachByTarget: B5BestApproachFinding[];
  datasetSummary: {
    datasetName: string;
    dataOrigin: string;
    thermalPacketCount: number;
    weatherPacketCount: number;
    calibrationTruthCount: number;
    checkpointCount: number;
    scenarios: string[];
    calibrationScenario: B5CalibrationScenario;
    cal01CheckpointsEvaluated: number[];
    blindScenariosIsolated: string[];
  };
  auditHighlights: {
    blindGroundTruthAccessed: false;
    originalDatasetMutated: false;
    allTemporalCausalityVerified: boolean;
    allRobustnessInvariantsPreserved: boolean;
    completedRobustnessExperiments: number;
    failedRobustnessExperiments: number;
    totalTemporalAudits: number;
  };
  keyLimitations: string[];
}

export interface B5EvaluationRunMetadata {
  runId: string;
  evaluationVersion: string;
  generatedOffline: true;
  deterministic: true;
  generatedAtIso: string | null;
  durationMs: number | null;
  datasetSourceDirectory: string | null;
  fileHashes: Record<string, string | null>;
  seedsUsed: number[];
  b3ModelVersion: string;
  b4ModelVersion: string;
}

export interface B5UnifiedEvaluationBundle {
  status: 'completed' | 'failed';
  errorMessage: string | null;
  metadata: B5EvaluationRunMetadata;
  executiveSummary: B5ExecutiveSummary | null;
  report: B5EvaluationReport | null;
  visualizationPayload: B5VisualizationPayload | null;
}

export interface B5EvaluationExportSummary {
  schemaVersion: string;
  exportedAtIso: string;
  metadata: B5EvaluationRunMetadata;
  executiveSummary: B5ExecutiveSummary;
  isolationAudit: B5IsolationAudit;
  baselineComparisonTable: B5BaselineTableRow[];
  robustnessSeries: B5RobustnessChartSeries[];
  uncertaintySummary: {
    horizonUncertaintyGrowth: B5UncertaintyAnalysisReport['horizonUncertaintyGrowth'];
    errorCalibrationByTarget: Array<{
      target: B5EvaluationTargetKey;
      pearsonUncertaintyVsAbsError: number;
      spearmanUncertaintyVsAbsError: number;
      overallErrorRate?: number;
      highConfidenceErrorRate?: number;
      highConfidenceDisproportionatelyWrong?: boolean;
    }>;
    blindUncertaintySnapshots: B5BlindUncertaintySnapshot[];
  };
  sensitivitySummary: Array<{
    sweepId: string;
    factor: B5SensitivityFactor;
    scenarioId: B5ScenarioId;
    cutoffStep: number;
    physicallyConsistentResponse: boolean;
    physicsResponseRangeNew60mCells?: number;
    responseRangeNew60mCells: number;
    blindGroundTruthAccessed: false;
  }>;
  limitations: string[];
}

