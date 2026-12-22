/**
 * Shared frontend TypeScript contracts for Stage I/II BLACKOUT Predictive Intelligence
 * (`/api/blackout/intelligence/*`).
 *
 * Strictly mirrors the live JSON payloads emitted by:
 * - server/blackoutIntelligenceWorker.ts
 * - server/blackoutIntelligenceRoutes.ts
 *
 * Reuses existing B1–B4 types from src/blackout/* without duplicating their definitions,
 * preserves all nullable fields accurately (never coercing missing values to zero), and
 * remains 100% browser-safe (no server/Node imports).
 */

import type {
  BlackoutFileKey,
  BlackoutProvenance,
  GridCellCoord,
  SensorSourceRecord,
} from './types.ts';
import type { WeatherFusionResult } from './b2Types.ts';
import type {
  B3HeatmapLayer,
  B3ObservedVsInferredMap,
  B3PerimeterLayer,
  B3VisualizationPayload,
  BinaryMetrics,
  CellObservationStatus,
  LowConfidenceReason,
  ReconstructedCellEstimate,
  ReconstructedCellState,
  ReconstructedCheckpointSummary,
} from './b3Types.ts';
import type {
  B4CurrentVsForecastComparison,
  B4PerimeterLayer,
  B4VisualizationPayload,
  CellForecastEstimate,
  ForecastCheckpointSummary,
  ForecastHorizonMinutes,
  ForecastLowConfidenceReason,
} from './b4Types.ts';

// Re-export reused B1–B4 contract types for convenient typed consumption
export type {
  BlackoutFileKey,
  BlackoutProvenance,
  GridCellCoord,
  SensorSourceRecord,
  WeatherFusionResult,
  B3HeatmapLayer,
  B3ObservedVsInferredMap,
  B3PerimeterLayer,
  B3VisualizationPayload,
  BinaryMetrics,
  CellObservationStatus,
  LowConfidenceReason,
  ReconstructedCellEstimate,
  ReconstructedCellState,
  ReconstructedCheckpointSummary,
  B4CurrentVsForecastComparison,
  B4PerimeterLayer,
  B4VisualizationPayload,
  CellForecastEstimate,
  ForecastCheckpointSummary,
  ForecastHorizonMinutes,
  ForecastLowConfidenceReason,
};

/** Cartesian quadrant identifier (+x East, +y North). */
export type CartesianQuadrantId = 'NW' | 'NE' | 'SW' | 'SE';

export type BlackoutStateClassificationLegend = Record<number, ReconstructedCellState>;

export const BLACKOUT_STATE_CLASSIFICATION_CODES: Readonly<Record<ReconstructedCellState, number>> = {
  unaffected: 0,
  active_burning: 1,
  previously_affected: 2,
  unknown_insufficient_evidence: 3,
};

export const BLACKOUT_STATE_CLASSIFICATION_LEGEND: Readonly<BlackoutStateClassificationLegend> = {
  0: 'unaffected',
  1: 'active_burning',
  2: 'previously_affected',
  3: 'unknown_insufficient_evidence',
};

// ---------------------------------------------------------------------------
// Cache & Coordinate Metadata
// ---------------------------------------------------------------------------

export interface BlackoutIntelligenceCacheMetadata {
  hit: boolean;
  cacheSize: number;
  maxCacheEntries: number;
  cacheHits: number;
  cacheMisses: number;
  cacheEvictions: number;
}

export interface BlackoutCatalogCoordinateConvention {
  gridSize: number;
  totalCells: number;
  cellMeters: number;
  minutesPerStep: number;
  indexFormula: 'y * 64 + x';
  xAxis: 'east_increasing';
  yAxis: 'north_increasing';
  note: string;
}

export interface BlackoutCheckpointCoordinateConvention {
  gridSize: number;
  totalCells: number;
  indexFormula: 'y * 64 + x';
  xAxis: 'east_increasing';
  yAxis: 'north_increasing';
}

export interface BlackoutCellCoordinateInfo {
  x: number;
  y: number;
  index: number;
  cellId: string;
  quadrant: CartesianQuadrantId;
  indexFormula: 'y * 64 + x';
  xAxis: 'east_increasing';
  yAxis: 'north_increasing';
}

// ---------------------------------------------------------------------------
// Catalog Endpoint Contracts — GET /api/blackout/intelligence/catalog
// ---------------------------------------------------------------------------

export interface BlackoutCatalogCheckpointItem {
  cutoffStep: number;
  cutoffMinute: number | null;
  horizon30mSteps: number;
  horizon60mSteps: number;
  targetStep30m: number;
  targetStep60m: number;
}

export interface BlackoutCatalogScenarioItem {
  scenarioId: string;
  split: string;
  isCalibrationScenario: boolean;
  isBlindScenario: boolean;
  groundTruthAccessible: boolean;
  initialStep: number | null;
  lastTruthStep: number | null;
  initialIgnitionCell: string;
  initialIgnitionCoord: GridCellCoord | null;
  checkpoints: BlackoutCatalogCheckpointItem[];
}

export interface BlackoutB3ModelMetadata {
  version: string;
  methodology: 'cal01_calibrated_hidden_state_logistic_plus_physics_prior';
  calibrationScenario: 'CAL01';
  validationScheme: 'leave_one_checkpoint_out_cv';
  checkpointsEvaluated: number[];
  burningThreshold: number;
  affectedThreshold: number;
  unknownUncertaintyThreshold: number;
}

export interface BlackoutB4ModelMetadata {
  version: string;
  methodology: 'cal01_calibrated_causal_spread_logistic_plus_survival_curve';
  calibrationScenario: 'CAL01';
  validationScheme: 'leave_one_checkpoint_out_cv';
  checkpointsEvaluated: number[];
  newAffected30Threshold: number;
  newAffected60Threshold: number;
  burning30Threshold: number;
  burning60Threshold: number;
  meanBurnDurationSteps: number;
}

export interface BlackoutIntelligenceModelsMetadata {
  b3: BlackoutB3ModelMetadata;
  b4: BlackoutB4ModelMetadata;
}

export interface BlackoutCal01ValidationSummary {
  calibrationScenario: 'CAL01';
  validationScopeNote: string;
  b3: {
    burningPooledLoco: BinaryMetrics;
    affectedPooledLoco: BinaryMetrics;
  };
  b4: {
    newAffected30mPooledLoco: BinaryMetrics;
    newAffected60mPooledLoco: BinaryMetrics;
    cumulativeAffected30mPooledLoco: BinaryMetrics;
    cumulativeAffected60mPooledLoco: BinaryMetrics;
    activeBurning120mCausalValidation: {
      evaluatedPairs: Array<{ fromCutoffStep: number; toTargetStep: number }>;
      overall: BinaryMetrics;
      note: string;
    };
    directActiveBurningTruthAt30m60m: false;
  };
}

export interface BlackoutCatalogProvenance {
  datasetName: 'THE BLACKOUT';
  dataOrigin: BlackoutProvenance['dataOrigin'];
  sourceDirectory: string | null;
  offlineCapable: true;
  fileHashes: Record<BlackoutFileKey, string | null>;
  blindScenariosIsolated: string[];
  blindGroundTruthAccessed: false;
  assetRegistryAvailable: false;
  terrainRasterAvailable: false;
  limitations: string[];
}

export interface BlackoutWorkerMetadata {
  initializedInWorker: true;
  initDurationMs: number;
  maxCacheEntries: number;
}

export interface BlackoutIntelligenceCatalogPayload {
  datasetAvailable: true;
  coordinateConvention: BlackoutCatalogCoordinateConvention;
  scenarios: BlackoutCatalogScenarioItem[];
  sensorSources: SensorSourceRecord[];
  models: BlackoutIntelligenceModelsMetadata;
  cal01ValidationSummary: BlackoutCal01ValidationSummary;
  provenance: BlackoutCatalogProvenance;
  workerMetadata: BlackoutWorkerMetadata;
}

export interface BlackoutIntelligenceCatalogResponse
  extends BlackoutIntelligenceCatalogPayload {
  ok: true;
}

// ---------------------------------------------------------------------------
// Checkpoint Endpoint Contracts — GET /api/blackout/intelligence/checkpoint
// ---------------------------------------------------------------------------

export interface B4VulnerableZoneItem {
  cellId: string;
  cellIndex: number;
  x: number;
  y: number;
  quadrant: CartesianQuadrantId;
  newlyAffectedProbability30m: number;
  newlyAffectedProbability60m: number;
  expectedAffectedProbability60m: number;
  burningProbability60m: number;
  uncertainty30m: number;
  uncertainty60m: number;
  currentState: ReconstructedCellState;
  currentObservationStatus: CellObservationStatus;
  distanceToActiveFrontCells: number;
  dominantSpreadBearingDeg: number | null;
  windAlignmentScore: number;
}

export interface BlackoutCartesianQuadrantSummary {
  quadrant: CartesianQuadrantId;
  label: string;
  xRange: [number, number];
  yRange: [number, number];
  coordinateConvention: 'cartesian_plus_x_east_plus_y_north';
  cellCount: number;
  expectedCurrentBurningHa: number;
  expectedCurrentAffectedHa: number;
  expectedNewlyAffected30mHa: number;
  expectedNewlyAffected60mHa: number;
  expectedCumulativeAffected60mHa: number;
  maxNewlyAffected60mProb: number;
  meanUncertainty60m: number;
  unknownStateCells: number;
  directlyObservedCells: number;
  spatiallyInferredCells: number;
}

export interface HighUncertaintyPerimeterZone {
  cellId: string;
  cellIndex: number;
  x: number;
  y: number;
  quadrant: CartesianQuadrantId;
  currentUncertainty: number;
  uncertainty30m: number;
  uncertainty60m: number;
  newlyAffectedProbability60m: number;
  burningProbability60m: number;
  currentState: ReconstructedCellState;
  currentObservationStatus: CellObservationStatus;
  lowConfidenceReasons: ForecastLowConfidenceReason[];
}

export interface BlackoutTemporalIntegrity {
  enforcedRule: 'available_step <= cutoff_step';
  excludedLateThermalCount: number;
  excludedLateWeatherCount: number;
  maxIncludedAvailableStep: number | null;
  verifiedNoLeakage: boolean;
}

export interface BlackoutCheckpointProvenance {
  datasetName: 'THE BLACKOUT';
  dataOrigin: BlackoutProvenance['dataOrigin'];
  sourceDirectory: string | null;
  offlineCapable: true;
  calibrationScenario: 'CAL01';
  b3ModelVersion: string;
  b4ModelVersion: string;
  blindGroundTruthAccessed: false;
  assetRegistryAvailable: false;
  terrainRasterAvailable: false;
  b3CalibrationCaveat: string;
  b4CalibrationCaveat: string;
}

export interface BlackoutCheckpointB3Section {
  summary: ReconstructedCheckpointSummary;
  visualization: B3VisualizationPayload;
  previouslyAffectedHeatmap: B3HeatmapLayer;
  stateClassificationGrid: number[];
  stateClassificationLegend: BlackoutStateClassificationLegend;
}

export interface BlackoutCheckpointB4Section {
  summary: ForecastCheckpointSummary;
  visualization: B4VisualizationPayload;
  vulnerableZones: B4VulnerableZoneItem[];
  quadrantSummaries: BlackoutCartesianQuadrantSummary[];
  highUncertaintyPerimeterZones: HighUncertaintyPerimeterZone[];
}

export interface BlackoutIntelligenceCheckpointPayload {
  scenarioId: string;
  split: string;
  isBlindScenario: boolean;
  cutoffStep: number;
  cutoffMinute: number | null;
  horizon30mSteps: number;
  horizon60mSteps: number;
  targetStep30m: number;
  targetStep60m: number;
  initialIgnitionCell: string;
  coordinateConvention: BlackoutCheckpointCoordinateConvention;
  weatherAtCutoff: WeatherFusionResult;
  b3: BlackoutCheckpointB3Section;
  b4: BlackoutCheckpointB4Section;
  temporalIntegrity: BlackoutTemporalIntegrity;
  provenance: BlackoutCheckpointProvenance;
  cache: BlackoutIntelligenceCacheMetadata;
}

export interface BlackoutIntelligenceCheckpointResponse
  extends BlackoutIntelligenceCheckpointPayload {
  ok: true;
}

// ---------------------------------------------------------------------------
// Cell Detail Endpoint Contracts — GET /api/blackout/intelligence/cell
// ---------------------------------------------------------------------------

export interface BlackoutIntelligenceCellPayload {
  scenarioId: string;
  split: string;
  isBlindScenario: boolean;
  cutoffStep: number;
  cutoffMinute: number | null;
  targetStep30m: number;
  targetStep60m: number;
  coordinate: BlackoutCellCoordinateInfo;
  currentState: ReconstructedCellEstimate;
  spreadForecast: CellForecastEstimate;
  temporalIntegrity: BlackoutTemporalIntegrity;
  provenance: BlackoutCheckpointProvenance;
  cache: BlackoutIntelligenceCacheMetadata;
}

export interface BlackoutIntelligenceCellResponse
  extends BlackoutIntelligenceCellPayload {
  ok: true;
}

// ---------------------------------------------------------------------------
// API Error Contracts — 400 / 404 / 503 / 500 + Client Malformed Handling
// ---------------------------------------------------------------------------

export type BlackoutIntelligenceBackendErrorCode =
  | 'INVALID_PARAMETER'
  | 'NOT_FOUND'
  | 'DATASET_UNAVAILABLE'
  | 'BLIND_ISOLATION_VIOLATION'
  | 'TEMPORAL_CAUSALITY_VIOLATION'
  | 'INTERNAL_ERROR'
  | 'WORKER_ERROR';

export type BlackoutIntelligenceClientErrorCode =
  | BlackoutIntelligenceBackendErrorCode
  | 'MALFORMED_RESPONSE';

export interface BlackoutIntelligenceErrorResponse {
  ok: false;
  code: BlackoutIntelligenceBackendErrorCode;
  error: string;
}

export interface BlackoutIntelligenceApiError extends Error {
  status?: number;
  code?: BlackoutIntelligenceClientErrorCode | string;
  payload?: unknown;
}
