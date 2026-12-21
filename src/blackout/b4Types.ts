import type { BlackoutProvenance } from './types.ts';
import type { WeatherFusionResult } from './b2Types.ts';
import type {
  B3HeatmapLayer,
  CellObservationStatus,
  LogisticModelWeights,
  ReconstructedCellState,
  ReconstructedCheckpointSummary,
  TargetValidationReport,
} from './b3Types.ts';

export type ForecastHorizonMinutes = 30 | 60;

export type ForecastLowConfidenceReason =
  | 'unobserved_current_state'
  | 'high_current_state_uncertainty'
  | 'sensor_conflict_at_cutoff'
  | 'low_weather_directional_consensus'
  | 'horizon_amplified_uncertainty'
  | 'unknown_local_fuel_or_barrier'
  | 'missing_weather_variables'
  | 'boundary_transition_ambiguity';

export interface ForecastSpreadDirection {
  blowVectorCartesian: { dx: number; dy: number } | null; // +x East, +y North
  dominantSpreadBearingDeg: number | null; // compass bearing TOWARD spread [0, 360)
  localFrontAdvanceVector: { dx: number; dy: number } | null; // unit vector of local front approach
  windAlignmentScore: number; // [-1, 1], alignment between local front advance and wind blow vector
}

export interface ForecastContributingEvidence {
  currentBurningProbability: number;
  currentAffectedProbability: number;
  currentObservationStatus: CellObservationStatus;
  currentUncertainty: number;
  directFusedThermalPct: number | null;
  windSpeedMs: number | null;
  windFromDeg: number | null;
  temperatureC: number | null;
  humidityPct: number | null;
  atmosphericSpreadIndex: number;
  fuelMoistureProxyPct: number;
  physicsNewAffected30Prior: number; // [0, 1]
  physicsNewAffected60Prior: number; // [0, 1]
  physicsBurning30Prior: number; // [0, 1]
  physicsBurning60Prior: number; // [0, 1]
  upwindActiveFireExposure30: number; // [0, 1]
  upwindActiveFireExposure60: number; // [0, 1]
  distanceToActiveFrontCells: number;
  contributingObservationIds: string[];
}

export interface CellForecastEstimate {
  cellId: string;
  cellIndex: number;
  x: number;
  y: number;
  currentState: ReconstructedCellState;
  currentBurningProbability: number;
  currentAffectedProbability: number;
  currentObservationStatus: CellObservationStatus;
  // Required Stage B4 probabilistic targets (strictly distinct definitions):
  burningProbability30m: number; // P(actively burning at t + 3 steps / 30 min)
  burningProbability60m: number; // P(actively burning at t + 6 steps / 60 min)
  newlyAffectedProbability30m: number; // P(unaffected at t AND affected by t + 3)
  newlyAffectedProbability60m: number; // P(unaffected at t AND affected by t + 6), always >= 30m
  // Cumulative expected affected probabilities at both horizons:
  expectedAffectedProbability30m: number; // P(affected by t + 3)
  expectedAffectedProbability60m: number; // P(affected by t + 6), always >= 30m
  // Horizon-specific and combined confidence / uncertainty:
  confidence30m: number;
  uncertainty30m: number;
  confidence60m: number;
  uncertainty60m: number;
  confidence: number;
  uncertainty: number;
  predictedSpreadDirection: ForecastSpreadDirection;
  contributingEvidence: ForecastContributingEvidence;
  lowConfidenceReasons: ForecastLowConfidenceReason[];
  forecastMethod: string;
}

export interface ForecastCheckpointSummary {
  totalCells: number;
  directlyObservedCells: number;
  spatiallyInferredCells: number;
  expectedCurrentBurningAreaCells: number;
  expectedCurrentAffectedAreaCells: number;
  expectedBurningArea30mCells: number;
  expectedBurningArea60mCells: number;
  expectedNewlyAffectedArea30mCells: number;
  expectedNewlyAffectedArea60mCells: number;
  expectedAffectedArea30mCells: number;
  expectedAffectedArea60mCells: number;
  predictedBurningCells30m: number;
  predictedBurningCells60m: number;
  predictedNewlyAffectedCells30m: number;
  predictedNewlyAffectedCells60m: number;
  meanConfidence30m: number;
  meanUncertainty30m: number;
  meanConfidence60m: number;
  meanUncertainty60m: number;
  dominantWindBlowVectorCartesian: { dx: number; dy: number } | null;
  dominantSpreadBearingDeg: number | null;
}

export interface ForecastCheckpointBundle {
  scenarioId: string;
  cutoffStep: number;
  cutoffMinute: number | null;
  horizon30mSteps: number; // 3
  horizon60mSteps: number; // 6
  targetStep30m: number;
  targetStep60m: number;
  calibrationScenario: 'CAL01';
  cells: CellForecastEstimate[]; // dense 4,096-cell row-major array
  summary: ForecastCheckpointSummary;
  weatherAtCutoff: WeatherFusionResult;
  reconstructedSummary: ReconstructedCheckpointSummary;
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
    b3ModelVersion: string;
    b4ModelVersion: string;
    calibrationCaveat: string;
  };
}

export interface EmpiricalBurnSurvivalCurve {
  calibrationSource: 'CAL01_12step_transitions';
  meanBurnDurationSteps: number;
  survivalAge0to2: number; // P(still burning at age 0..2 steps)
  survivalAge3to5: number; // P(still burning at age 3..5 steps)
  survivalAge6to8: number; // P(still burning at age 6..8 steps)
  survivalAge9Plus: number; // P(still burning at age >= 9 steps)
  remainingSurvival3Steps: number; // average P(burning at t+3 | burning at t)
  remainingSurvival6Steps: number; // average P(burning at t+6 | burning at t)
  stepSurvivalTable: number[]; // S(age) for age = 0..10
}

export interface B4CalibratedParameters {
  version: string;
  calibrationScenario: 'CAL01';
  newAffected30Model: LogisticModelWeights;
  newAffected60Model: LogisticModelWeights;
  newAffected30Threshold: number;
  newAffected60Threshold: number;
  burning30Threshold: number;
  burning60Threshold: number;
  survivalCurve: EmpiricalBurnSurvivalCurve;
}

export interface B4CheckpointFoldValidation {
  heldOutCutoffStep: number;
  trainingCutoffs: number[];
  newAffected30m: TargetValidationReport;
  newAffected60m: TargetValidationReport;
  cumulativeAffected30m: TargetValidationReport;
  cumulativeAffected60m: TargetValidationReport;
}

export interface ActiveBurningHorizonDiagnostic {
  cutoffStep: number;
  expectedBurningCurrent: number;
  expectedBurning30m: number;
  expectedBurning60m: number;
  trueBurningCurrent: number;
  meanBurnProb30OnTrueNew3: number;
  meanBurnProb30OnAlreadyBurnedOutInterior: number;
  meanBurnProb60OnTrueNew6: number;
  meanBurnProb60OnAlreadyBurnedOutInterior: number;
}

export interface B4CalibrationValidationReport {
  calibrationScenario: 'CAL01';
  validationScheme: 'leave_one_checkpoint_out_cv';
  checkpointsEvaluated: number[];
  newAffected30mPooledLoco: TargetValidationReport;
  newAffected60mPooledLoco: TargetValidationReport;
  cumulativeAffected30mPooledLoco: TargetValidationReport;
  cumulativeAffected60mPooledLoco: TargetValidationReport;
  perCheckpointFolds: B4CheckpointFoldValidation[];
  // Direct causal validation of future active burning where ground truth exists in calibration_truth.csv (t -> t+12):
  activeBurning120mCausalValidation: {
    evaluatedPairs: Array<{ fromCutoffStep: number; toTargetStep: number }>;
    metrics: TargetValidationReport;
    note: string;
  };
  // Transparent structural diagnostics for 30m and 60m active burning (since calibration_truth.csv has no burning_3 / burning_6 columns):
  activeBurningHorizonDiagnostics: {
    directTruthAvailableAt30m60m: false;
    explanation: string;
    perCheckpoint: ActiveBurningHorizonDiagnostic[];
  };
  empiricalBurnSurvivalCurve: EmpiricalBurnSurvivalCurve;
  limitations: string[];
}

// Visualization Data Interfaces (clean view models, no UI coupling)
export interface B4PerimeterLayer {
  horizonMinutes: ForecastHorizonMinutes;
  predictedBurningPerimeterCellIds: string[];
  predictedBurningPerimeterIndices: number[];
  predictedAffectedPerimeterCellIds: string[];
  predictedAffectedPerimeterIndices: number[];
  newlyAffectedZoneCellIds: string[];
  newlyAffectedZoneIndices: number[];
  predictedBurningCellCount: number;
  predictedAffectedCellCount: number;
  newlyAffectedCellCount: number;
}

export interface B4CurrentVsForecastComparison {
  scenarioId: string;
  cutoffStep: number;
  targetStep30m: number;
  targetStep60m: number;
  burningDelta30mGrid: number[]; // burning30m - currentBurning (length 4,096)
  burningDelta60mGrid: number[]; // burning60m - currentBurning (length 4,096)
  affectedDelta30mGrid: number[]; // expectedAffected30m - currentAffected (length 4,096)
  affectedDelta60mGrid: number[]; // expectedAffected60m - currentAffected (length 4,096)
  uncertaintyDelta30mGrid: number[]; // uncertainty30m - currentUncertainty (length 4,096)
  uncertaintyDelta60mGrid: number[]; // uncertainty60m - currentUncertainty (length 4,096)
  expectedExpansionCells30m: number;
  expectedExpansionCells60m: number;
  expectedBurnoutCells30m: number;
  expectedBurnoutCells60m: number;
  dominantSpreadBearingDeg: number | null;
}

export interface B4VisualizationPayload {
  scenarioId: string;
  cutoffStep: number;
  cutoffMinute: number | null;
  targetStep30m: number;
  targetStep60m: number;
  burning30mHeatmap: B3HeatmapLayer;
  burning60mHeatmap: B3HeatmapLayer;
  newlyAffected30mHeatmap: B3HeatmapLayer;
  newlyAffected60mHeatmap: B3HeatmapLayer;
  expectedAffected30mHeatmap: B3HeatmapLayer;
  expectedAffected60mHeatmap: B3HeatmapLayer;
  uncertainty30mHeatmap: B3HeatmapLayer;
  uncertainty60mHeatmap: B3HeatmapLayer;
  predictedPerimeter30m: B4PerimeterLayer;
  predictedPerimeter60m: B4PerimeterLayer;
  currentVsForecastComparison: B4CurrentVsForecastComparison;
}
