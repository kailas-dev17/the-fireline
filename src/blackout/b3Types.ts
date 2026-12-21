import type { BlackoutProvenance } from './types.ts';
import type { WeatherFusionResult } from './b2Types.ts';

export type ReconstructedCellState =
  | 'active_burning'
  | 'previously_affected'
  | 'unaffected'
  | 'unknown_insufficient_evidence';

export type CellObservationStatus = 'directly_observed' | 'spatially_inferred';

export type LowConfidenceReason =
  | 'unobserved_cell'
  | 'stale_observations'
  | 'sensor_conflict'
  | 'missing_or_rejected_packets_only'
  | 'single_source_only'
  | 'transition_boundary_ambiguity'
  | 'low_weather_directional_consensus'
  | 'unknown_local_fuel_or_barrier';

export interface CellEnvironmentalEvidence {
  windSpeedMs: number | null;
  windFromDeg: number | null;
  windBlowVectorCartesian: { dx: number; dy: number } | null; // +x East, +y North (BLACKOUT Cartesian)
  temperatureC: number | null;
  humidityPct: number | null;
  atmosphericSpreadIndex: number; // derived via FIRELINE deriveAtmosphericFactors
  upwindNeighborFireSupport: number; // [0, 1]
  neighborAffectedSupport: number; // [0, 1]
  physicsBurningPrior: number; // [0, 1]
  physicsAffectedPrior: number; // [0, 1]
  estimatedArrivalStep: number | null;
  distanceFromIgnitionCells: number;
}

export interface ReconstructedCellEstimate {
  cellId: string;
  cellIndex: number;
  x: number;
  y: number;
  burningProbability: number; // [0, 1]
  affectedProbability: number; // [0, 1], always >= burningProbability
  previouslyAffectedProbability: number; // max(0, affectedProbability - burningProbability)
  stateClassification: ReconstructedCellState;
  confidence: number; // [0, 1]
  uncertainty: number; // [0, 1]
  observationStatus: CellObservationStatus;
  directFusedThermalPct: number | null;
  recentThermalPct: number | null; // reliability-weighted thermal in [cutoff-4, cutoff]
  historicalPeakThermalPct: number | null; // max valid eligible thermal up to cutoff
  contributingObservationIds: string[];
  environmentalEvidence: CellEnvironmentalEvidence;
  reconstructionMethod: string;
  lowConfidenceReasons: LowConfidenceReason[];
}

export interface ReconstructedCheckpointSummary {
  totalCells: number;
  directlyObservedCells: number;
  spatiallyInferredCells: number;
  activeBurningCells: number;
  previouslyAffectedCells: number;
  unaffectedCells: number;
  unknownInsufficientEvidenceCells: number;
  expectedBurningAreaCells: number; // sum of burningProbability
  expectedAffectedAreaCells: number; // sum of affectedProbability
  meanConfidence: number;
  meanUncertainty: number;
  meanUncertaintyObserved: number;
  meanUncertaintyInferred: number;
}

export interface ReconstructedCheckpointBundle {
  scenarioId: string;
  cutoffStep: number;
  cutoffMinute: number | null;
  initialIgnitionCell: string;
  calibrationScenario: 'CAL01';
  cells: ReconstructedCellEstimate[]; // dense 4,096-cell row-major array
  summary: ReconstructedCheckpointSummary;
  weatherAtCutoff: WeatherFusionResult;
  temporalIntegrity: {
    enforcedRule: 'available_step <= cutoff_step';
    excludedLateThermalCount: number;
    excludedLateWeatherCount: number;
    maxIncludedAvailableStep: number | null;
    verifiedNoLeakage: boolean;
  };
  provenance: {
    datasetName: 'THE BLACKOUT';
    dataOrigin: BlackoutProvenance['dataOrigin'];
    sourceDirectory: string | null;
    offlineCapable: true;
    blindGroundTruthAccessed: false;
    calibrationModelVersion: string;
    calibrationCaveat: string;
  };
}

export interface BinaryMetrics {
  sampleCount: number;
  positiveCount: number;
  predictedPositiveCount: number;
  brierScore: number;
  logLoss: number;
  precision: number;
  recall: number;
  f1Score: number;
  iou: number;
  expectedCalibrationError: number;
}

export interface CalibrationBin {
  binIndex: number;
  lower: number;
  upper: number;
  count: number;
  meanPredicted: number;
  empiricalRate: number;
  absGap: number;
}

export interface TargetValidationReport {
  overall: BinaryMetrics;
  directlyObserved: BinaryMetrics;
  spatiallyInferred: BinaryMetrics;
  calibrationBins: CalibrationBin[];
}

export interface CheckpointFoldValidation {
  heldOutCutoffStep: number;
  trainingCutoffs: number[];
  burning: TargetValidationReport;
  affected: TargetValidationReport;
}

export interface B3CalibrationValidationReport {
  calibrationScenario: 'CAL01';
  validationScheme: 'leave_one_checkpoint_out_cv';
  checkpointsEvaluated: number[];
  burningPooledLoco: TargetValidationReport;
  affectedPooledLoco: TargetValidationReport;
  perCheckpointFolds: CheckpointFoldValidation[];
  limitations: string[];
}

export interface LogisticModelWeights {
  featureNames: readonly string[];
  bias: number;
  weights: number[];
  featureMeans: number[];
  featureStds: number[];
  l2Lambda: number;
  trainingCheckpoints: number[];
}

export interface B3CalibratedParameters {
  version: string;
  calibrationScenario: 'CAL01';
  burningModel: LogisticModelWeights;
  affectedModel: LogisticModelWeights;
  burningThreshold: number;
  affectedThreshold: number;
  unknownUncertaintyThreshold: number;
}

// Visualization Data Interface (clean dashboard-ready view models; no UI coupling)
export interface B3HeatmapLayer {
  width: number;
  height: number;
  values: number[]; // length 4,096 in [0, 1]
  min: number;
  max: number;
  label: string;
  unit: string;
}

export interface B3ObservedVsInferredMap {
  width: number;
  height: number;
  // 0 = spatially_inferred_unobserved, 1 = directly_observed_stale_or_low_conf, 2 = directly_observed_reliable
  codes: number[];
  observedCount: number;
  inferredCount: number;
  legend: Record<number, string>;
}

export interface B3PerimeterLayer {
  activeBurningPerimeterCellIds: string[];
  activeBurningPerimeterIndices: number[];
  affectedPerimeterCellIds: string[];
  affectedPerimeterIndices: number[];
  activeBurningCellCount: number;
  affectedCellCount: number;
}

export interface B3VisualizationPayload {
  scenarioId: string;
  cutoffStep: number;
  cutoffMinute: number | null;
  burningProbabilityHeatmap: B3HeatmapLayer;
  affectedProbabilityHeatmap: B3HeatmapLayer;
  uncertaintyHeatmap: B3HeatmapLayer;
  observedVsInferredMap: B3ObservedVsInferredMap;
  perimeter: B3PerimeterLayer;
  stateCounts: Record<ReconstructedCellState, number>;
}

export interface B3CheckpointComparison {
  scenarioId: string;
  fromCutoffStep: number;
  toCutoffStep: number;
  burningProbDeltaGrid: number[]; // to - from (length 4,096)
  affectedProbDeltaGrid: number[]; // to - from (length 4,096)
  uncertaintyDeltaGrid: number[]; // to - from (length 4,096)
  newlyClassifiedBurningCount: number;
  newlyClassifiedAffectedCount: number;
  newlyBurnedOutCount: number;
  meanUncertaintyChange: number;
}
