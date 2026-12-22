import { parentPort, workerData } from 'node:worker_threads';
import {
  DEFAULT_BLACKOUT_DIR,
  loadBlackoutDatasetFromDir,
  type BlackoutDatasetService,
} from '../src/blackout/datasetService.ts';
import {
  createBlackoutFusionService,
  type BlackoutFusionService,
} from '../src/blackout/fusionService.ts';
import {
  createBlackoutReconstructionService,
  type BlackoutReconstructionService,
} from '../src/blackout/b3ReconstructionService.ts';
import {
  createBlackoutForecastService,
  type BlackoutForecastService,
} from '../src/blackout/b4ForecastService.ts';
import { buildB3VisualizationPayload } from '../src/blackout/b3Visualization.ts';
import { buildB4VisualizationPayload } from '../src/blackout/b4Visualization.ts';
import { formatCellIdFromCoords } from '../src/blackout/cellMapping.ts';
import {
  BLACKOUT_CELL_METERS,
  BLACKOUT_GRID_SIZE,
  BLACKOUT_MINUTES_PER_STEP,
  BLACKOUT_TOTAL_CELLS,
  type BlackoutFileKey,
  type BlackoutProvenance,
  type GridCellCoord,
  type SensorSourceRecord,
} from '../src/blackout/types.ts';
import type { WeatherFusionResult } from '../src/blackout/b2Types.ts';
import type {
  B3HeatmapLayer,
  B3VisualizationPayload,
  BinaryMetrics,
  CellObservationStatus,
  ReconstructedCellEstimate,
  ReconstructedCellState,
  ReconstructedCheckpointBundle,
  ReconstructedCheckpointSummary,
} from '../src/blackout/b3Types.ts';
import type {
  B4VisualizationPayload,
  CellForecastEstimate,
  ForecastCheckpointBundle,
  ForecastCheckpointSummary,
  ForecastLowConfidenceReason,
} from '../src/blackout/b4Types.ts';

export type CartesianQuadrantId = 'NW' | 'NE' | 'SW' | 'SE';

export const STATE_CLASSIFICATION_CODES: Record<ReconstructedCellState, number> = {
  unaffected: 0,
  active_burning: 1,
  previously_affected: 2,
  unknown_insufficient_evidence: 3,
};

export const STATE_CLASSIFICATION_LEGEND: Record<number, ReconstructedCellState> = {
  0: 'unaffected',
  1: 'active_burning',
  2: 'previously_affected',
  3: 'unknown_insufficient_evidence',
};

export interface BlackoutIntelligenceWorkerConfig {
  datasetDir: string;
  maxCacheEntries: number;
}

export type BlackoutIntelligenceWorkerRequest =
  | { requestId: number; kind: 'catalog' }
  | { requestId: number; kind: 'checkpoint'; scenarioId: string; cutoffStep: number }
  | {
      requestId: number;
      kind: 'cell';
      scenarioId: string;
      cutoffStep: number;
      x: number;
      y: number;
    };

export type BlackoutIntelligenceWorkerErrorCode =
  | 'INVALID_PARAMETER'
  | 'NOT_FOUND'
  | 'DATASET_UNAVAILABLE'
  | 'BLIND_ISOLATION_VIOLATION'
  | 'TEMPORAL_CAUSALITY_VIOLATION'
  | 'INTERNAL_ERROR';

export interface BlackoutIntelligenceCacheMetadata {
  hit: boolean;
  cacheSize: number;
  maxCacheEntries: number;
  cacheHits: number;
  cacheMisses: number;
  cacheEvictions: number;
}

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

export interface BlackoutIntelligenceCatalogPayload {
  datasetAvailable: true;
  coordinateConvention: {
    gridSize: number;
    totalCells: number;
    cellMeters: number;
    minutesPerStep: number;
    indexFormula: 'y * 64 + x';
    xAxis: 'east_increasing';
    yAxis: 'north_increasing';
    note: string;
  };
  scenarios: BlackoutCatalogScenarioItem[];
  sensorSources: SensorSourceRecord[];
  models: {
    b3: {
      version: string;
      methodology: 'cal01_calibrated_hidden_state_logistic_plus_physics_prior';
      calibrationScenario: 'CAL01';
      validationScheme: 'leave_one_checkpoint_out_cv';
      checkpointsEvaluated: number[];
      burningThreshold: number;
      affectedThreshold: number;
      unknownUncertaintyThreshold: number;
    };
    b4: {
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
    };
  };
  cal01ValidationSummary: {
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
  };
  provenance: {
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
  };
  workerMetadata: {
    initializedInWorker: true;
    initDurationMs: number;
    maxCacheEntries: number;
  };
}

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
  coordinateConvention: {
    gridSize: number;
    totalCells: number;
    indexFormula: 'y * 64 + x';
    xAxis: 'east_increasing';
    yAxis: 'north_increasing';
  };
  weatherAtCutoff: WeatherFusionResult;
  b3: {
    summary: ReconstructedCheckpointSummary;
    visualization: B3VisualizationPayload;
    previouslyAffectedHeatmap: B3HeatmapLayer;
    stateClassificationGrid: number[];
    stateClassificationLegend: Record<number, ReconstructedCellState>;
  };
  b4: {
    summary: ForecastCheckpointSummary;
    visualization: B4VisualizationPayload;
    vulnerableZones: B4VulnerableZoneItem[];
    quadrantSummaries: BlackoutCartesianQuadrantSummary[];
    highUncertaintyPerimeterZones: HighUncertaintyPerimeterZone[];
  };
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
    calibrationScenario: 'CAL01';
    b3ModelVersion: string;
    b4ModelVersion: string;
    blindGroundTruthAccessed: false;
    assetRegistryAvailable: false;
    terrainRasterAvailable: false;
    b3CalibrationCaveat: string;
    b4CalibrationCaveat: string;
  };
  cache: BlackoutIntelligenceCacheMetadata;
}

export interface BlackoutIntelligenceCellPayload {
  scenarioId: string;
  split: string;
  isBlindScenario: boolean;
  cutoffStep: number;
  cutoffMinute: number | null;
  targetStep30m: number;
  targetStep60m: number;
  coordinate: {
    x: number;
    y: number;
    index: number;
    cellId: string;
    quadrant: CartesianQuadrantId;
    indexFormula: 'y * 64 + x';
    xAxis: 'east_increasing';
    yAxis: 'north_increasing';
  };
  currentState: ReconstructedCellEstimate;
  spreadForecast: CellForecastEstimate;
  temporalIntegrity: BlackoutIntelligenceCheckpointPayload['temporalIntegrity'];
  provenance: BlackoutIntelligenceCheckpointPayload['provenance'];
  cache: BlackoutIntelligenceCacheMetadata;
}

export type BlackoutIntelligenceWorkerResponse =
  | {
      requestId: number;
      ok: true;
      kind: 'catalog';
      payload: BlackoutIntelligenceCatalogPayload;
    }
  | {
      requestId: number;
      ok: true;
      kind: 'checkpoint';
      payload: BlackoutIntelligenceCheckpointPayload;
    }
  | {
      requestId: number;
      ok: true;
      kind: 'cell';
      payload: BlackoutIntelligenceCellPayload;
    }
  | {
      requestId: number;
      ok: false;
      code: BlackoutIntelligenceWorkerErrorCode;
      error: string;
    };

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function getCartesianQuadrant(x: number, y: number): CartesianQuadrantId {
  const isNorth = y >= 32;
  const isEast = x >= 32;
  if (isNorth && !isEast) return 'NW';
  if (isNorth && isEast) return 'NE';
  if (!isNorth && !isEast) return 'SW';
  return 'SE';
}

const CARTESIAN_QUADRANT_DEFS: ReadonlyArray<{
  quadrant: CartesianQuadrantId;
  label: string;
  xRange: [number, number];
  yRange: [number, number];
}> = [
  { quadrant: 'NW', label: 'Northwest Quadrant (Cartesian +y North)', xRange: [0, 31], yRange: [32, 63] },
  { quadrant: 'NE', label: 'Northeast Quadrant (Cartesian +y North)', xRange: [32, 63], yRange: [32, 63] },
  { quadrant: 'SW', label: 'Southwest Quadrant (Cartesian +y North)', xRange: [0, 31], yRange: [0, 31] },
  { quadrant: 'SE', label: 'Southeast Quadrant (Cartesian +y North)', xRange: [32, 63], yRange: [0, 31] },
];

class WorkerApiError extends Error {
  readonly code: BlackoutIntelligenceWorkerErrorCode;

  constructor(code: BlackoutIntelligenceWorkerErrorCode, message: string) {
    super(message);
    this.code = code;
  }
}

/**
 * Wraps a BlackoutDatasetService so any attempt to read calibration ground truth for a
 * scenario other than CAL01 throws immediately, enforcing hard blind-scenario isolation.
 */
function createBlindIsolatedDatasetService(
  inner: BlackoutDatasetService
): BlackoutDatasetService {
  return {
    ...inner,
    getCalibrationTruth: (scenarioId?: string, cutoffStep?: number) => {
      if (scenarioId !== 'CAL01') {
        throw new WorkerApiError(
          'BLIND_ISOLATION_VIOLATION',
          `Forbidden ground-truth read attempted for scenario "${String(scenarioId)}". Only CAL01 truth may be read.`
        );
      }
      return inner.getCalibrationTruth('CAL01', cutoffStep);
    },
  };
}

function buildPreviouslyAffectedHeatmap(bundle: ReconstructedCheckpointBundle): B3HeatmapLayer {
  const values = new Array<number>(BLACKOUT_TOTAL_CELLS);
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    const v = bundle.cells[i].previouslyAffectedProbability;
    values[i] = v;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  return {
    width: BLACKOUT_GRID_SIZE,
    height: BLACKOUT_GRID_SIZE,
    values,
    min: Number.isFinite(min) ? round4(min) : 0,
    max: Number.isFinite(max) ? round4(max) : 0,
    label: 'Reconstructed Previously Affected Probability',
    unit: 'probability',
  };
}

function buildStateClassificationGrid(bundle: ReconstructedCheckpointBundle): number[] {
  const grid = new Array<number>(BLACKOUT_TOTAL_CELLS);
  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    grid[i] = STATE_CLASSIFICATION_CODES[bundle.cells[i].stateClassification];
  }
  return grid;
}

function buildB4VulnerableZones(
  b4Bundle: ForecastCheckpointBundle,
  minThreshold: number
): B4VulnerableZoneItem[] {
  const floor = Math.max(0.05, Math.min(0.25, minThreshold * 0.5));
  const candidates = b4Bundle.cells
    .filter((c) => c.newlyAffectedProbability60m >= floor || c.newlyAffectedProbability30m >= floor)
    .sort(
      (a, b) =>
        b.newlyAffectedProbability60m - a.newlyAffectedProbability60m ||
        b.newlyAffectedProbability30m - a.newlyAffectedProbability30m ||
        a.contributingEvidence.distanceToActiveFrontCells -
          b.contributingEvidence.distanceToActiveFrontCells
    );

  const selected: B4VulnerableZoneItem[] = [];
  for (const c of candidates) {
    if (selected.length >= 8) break;
    const tooClose = selected.some((s) => Math.hypot(s.x - c.x, s.y - c.y) < 4);
    if (tooClose) continue;
    selected.push({
      cellId: c.cellId,
      cellIndex: c.cellIndex,
      x: c.x,
      y: c.y,
      quadrant: getCartesianQuadrant(c.x, c.y),
      newlyAffectedProbability30m: c.newlyAffectedProbability30m,
      newlyAffectedProbability60m: c.newlyAffectedProbability60m,
      expectedAffectedProbability60m: c.expectedAffectedProbability60m,
      burningProbability60m: c.burningProbability60m,
      uncertainty30m: c.uncertainty30m,
      uncertainty60m: c.uncertainty60m,
      currentState: c.currentState,
      currentObservationStatus: c.currentObservationStatus,
      distanceToActiveFrontCells: c.contributingEvidence.distanceToActiveFrontCells,
      dominantSpreadBearingDeg: c.predictedSpreadDirection.dominantSpreadBearingDeg,
      windAlignmentScore: c.predictedSpreadDirection.windAlignmentScore,
    });
  }
  return selected;
}

function buildCartesianQuadrantSummaries(
  b3Bundle: ReconstructedCheckpointBundle,
  b4Bundle: ForecastCheckpointBundle
): BlackoutCartesianQuadrantSummary[] {
  return CARTESIAN_QUADRANT_DEFS.map((def) => {
    let expectedCurrentBurningHa = 0;
    let expectedCurrentAffectedHa = 0;
    let expectedNewlyAffected30mHa = 0;
    let expectedNewlyAffected60mHa = 0;
    let expectedCumulativeAffected60mHa = 0;
    let maxNewlyAffected60mProb = 0;
    let uncertainty60mSum = 0;
    let unknownStateCells = 0;
    let directlyObservedCells = 0;
    let spatiallyInferredCells = 0;
    let cellCount = 0;

    for (let y = def.yRange[0]; y <= def.yRange[1]; y++) {
      for (let x = def.xRange[0]; x <= def.xRange[1]; x++) {
        const idx = y * BLACKOUT_GRID_SIZE + x;
        const b3c = b3Bundle.cells[idx];
        const b4c = b4Bundle.cells[idx];
        cellCount++;
        expectedCurrentBurningHa += b3c.burningProbability;
        expectedCurrentAffectedHa += b3c.affectedProbability;
        expectedNewlyAffected30mHa += b4c.newlyAffectedProbability30m;
        expectedNewlyAffected60mHa += b4c.newlyAffectedProbability60m;
        expectedCumulativeAffected60mHa += b4c.expectedAffectedProbability60m;
        if (b4c.newlyAffectedProbability60m > maxNewlyAffected60mProb) {
          maxNewlyAffected60mProb = b4c.newlyAffectedProbability60m;
        }
        uncertainty60mSum += b4c.uncertainty60m;
        if (b3c.stateClassification === 'unknown_insufficient_evidence') unknownStateCells++;
        if (b3c.observationStatus === 'directly_observed') directlyObservedCells++;
        else spatiallyInferredCells++;
      }
    }

    return {
      quadrant: def.quadrant,
      label: def.label,
      xRange: def.xRange,
      yRange: def.yRange,
      coordinateConvention: 'cartesian_plus_x_east_plus_y_north',
      cellCount,
      expectedCurrentBurningHa: round4(expectedCurrentBurningHa),
      expectedCurrentAffectedHa: round4(expectedCurrentAffectedHa),
      expectedNewlyAffected30mHa: round4(expectedNewlyAffected30mHa),
      expectedNewlyAffected60mHa: round4(expectedNewlyAffected60mHa),
      expectedCumulativeAffected60mHa: round4(expectedCumulativeAffected60mHa),
      maxNewlyAffected60mProb: round4(maxNewlyAffected60mProb),
      meanUncertainty60m: cellCount > 0 ? round4(uncertainty60mSum / cellCount) : 0,
      unknownStateCells,
      directlyObservedCells,
      spatiallyInferredCells,
    };
  });
}

function buildHighUncertaintyPerimeterZones(
  b3Bundle: ReconstructedCheckpointBundle,
  b3Viz: B3VisualizationPayload,
  b4Bundle: ForecastCheckpointBundle,
  b4Viz: B4VisualizationPayload
): HighUncertaintyPerimeterZone[] {
  const perimeterIndices = new Set<number>([
    ...b3Viz.perimeter.activeBurningPerimeterIndices,
    ...b3Viz.perimeter.affectedPerimeterIndices,
    ...b4Viz.predictedPerimeter30m.predictedBurningPerimeterIndices,
    ...b4Viz.predictedPerimeter30m.predictedAffectedPerimeterIndices,
    ...b4Viz.predictedPerimeter30m.newlyAffectedZoneIndices,
    ...b4Viz.predictedPerimeter60m.predictedBurningPerimeterIndices,
    ...b4Viz.predictedPerimeter60m.predictedAffectedPerimeterIndices,
    ...b4Viz.predictedPerimeter60m.newlyAffectedZoneIndices,
  ]);

  const candidates = Array.from(perimeterIndices)
    .map((idx) => ({
      b3: b3Bundle.cells[idx],
      b4: b4Bundle.cells[idx],
    }))
    .filter(({ b3, b4 }) => Math.max(b3.uncertainty, b4.uncertainty60m) >= 0.25)
    .sort(
      (a, b) =>
        b.b4.uncertainty60m - a.b4.uncertainty60m ||
        b.b3.uncertainty - a.b3.uncertainty ||
        b.b4.newlyAffectedProbability60m - a.b4.newlyAffectedProbability60m
    );

  const selected: HighUncertaintyPerimeterZone[] = [];
  for (const { b3, b4 } of candidates) {
    if (selected.length >= 8) break;
    const tooClose = selected.some((s) => Math.hypot(s.x - b4.x, s.y - b4.y) < 3);
    if (tooClose) continue;
    selected.push({
      cellId: b4.cellId,
      cellIndex: b4.cellIndex,
      x: b4.x,
      y: b4.y,
      quadrant: getCartesianQuadrant(b4.x, b4.y),
      currentUncertainty: b3.uncertainty,
      uncertainty30m: b4.uncertainty30m,
      uncertainty60m: b4.uncertainty60m,
      newlyAffectedProbability60m: b4.newlyAffectedProbability60m,
      burningProbability60m: b4.burningProbability60m,
      currentState: b3.stateClassification,
      currentObservationStatus: b3.observationStatus,
      lowConfidenceReasons: b4.lowConfidenceReasons,
    });
  }
  return selected;
}

interface CachedCheckpointEntry {
  key: string;
  b3Bundle: ReconstructedCheckpointBundle;
  b4Bundle: ForecastCheckpointBundle;
  checkpointBase: Omit<BlackoutIntelligenceCheckpointPayload, 'cache'>;
}

interface InitializedStack {
  datasetService: BlackoutDatasetService;
  fusionService: BlackoutFusionService;
  reconstructionService: BlackoutReconstructionService;
  forecastService: BlackoutForecastService;
  catalogPayload: BlackoutIntelligenceCatalogPayload;
  initDurationMs: number;
}

/**
 * Persistent off-main-thread Stage I BLACKOUT B1->B4 intelligence engine.
 * - Lazily initializes B1->B2->B3->B4 once per worker lifetime.
 * - Enforces hard runtime CAL01-only ground-truth isolation.
 * - Maintains a bounded LRU checkpoint cache so memory remains capped.
 */
function startPersistentWorker(config: BlackoutIntelligenceWorkerConfig): void {
  const datasetDir = config.datasetDir || DEFAULT_BLACKOUT_DIR;
  const maxCacheEntries = Math.max(1, Math.min(15, Math.floor(config.maxCacheEntries || 6)));

  let stack: InitializedStack | null = null;
  const checkpointCache = new Map<string, CachedCheckpointEntry>();
  let cacheHits = 0;
  let cacheMisses = 0;
  let cacheEvictions = 0;

  const ensureStack = (): InitializedStack => {
    if (stack) return stack;
    const startedAt = Date.now();
    let rawDataset: BlackoutDatasetService;
    try {
      rawDataset = loadBlackoutDatasetFromDir(datasetDir);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      throw new WorkerApiError('DATASET_UNAVAILABLE', msg);
    }

    const datasetService = createBlindIsolatedDatasetService(rawDataset);
    const fusionService = createBlackoutFusionService(datasetService);
    const reconstructionService = createBlackoutReconstructionService(
      datasetService,
      fusionService
    );
    const forecastService = createBlackoutForecastService(
      datasetService,
      fusionService,
      reconstructionService
    );

    const b3Params = reconstructionService.getCalibratedParameters();
    const b3Validation = reconstructionService.getValidationReport();
    const b4Params = forecastService.getCalibratedParameters();
    const b4Validation = forecastService.getValidationReport();
    const provenance = datasetService.getProvenance();
    const initDurationMs = Math.max(0, Date.now() - startedAt);

    const scenarios: BlackoutCatalogScenarioItem[] = datasetService.getScenarios().map((sc) => {
      const isCalibrationScenario = sc.scenario_id === 'CAL01';
      const isBlindScenario = !isCalibrationScenario;
      const checkpoints: BlackoutCatalogCheckpointItem[] = datasetService
        .getCheckpoints(sc.scenario_id)
        .filter((cp) => cp.cutoff_step !== null)
        .sort((a, b) => a.cutoff_step! - b.cutoff_step!)
        .map((cp) => {
          const h1 = cp.forecast_horizon_steps_1 ?? 3;
          const h2 = cp.forecast_horizon_steps_2 ?? 6;
          return {
            cutoffStep: cp.cutoff_step!,
            cutoffMinute: cp.cutoff_minute,
            horizon30mSteps: h1,
            horizon60mSteps: h2,
            targetStep30m: cp.cutoff_step! + h1,
            targetStep60m: cp.cutoff_step! + h2,
          };
        });

      return {
        scenarioId: sc.scenario_id,
        split: sc.split,
        isCalibrationScenario,
        isBlindScenario,
        groundTruthAccessible: false, // Never exposed through inference API
        initialStep: sc.initial_step,
        lastTruthStep: sc.last_truth_step,
        initialIgnitionCell: sc.initial_ignition_cell,
        initialIgnitionCoord: sc.initialIgnitionCoord,
        checkpoints,
      };
    });

    const blindScenariosIsolated = scenarios
      .filter((s) => s.isBlindScenario)
      .map((s) => s.scenarioId);

    const catalogPayload: BlackoutIntelligenceCatalogPayload = {
      datasetAvailable: true,
      coordinateConvention: {
        gridSize: BLACKOUT_GRID_SIZE,
        totalCells: BLACKOUT_TOTAL_CELLS,
        cellMeters: BLACKOUT_CELL_METERS,
        minutesPerStep: BLACKOUT_MINUTES_PER_STEP,
        indexFormula: 'y * 64 + x',
        xAxis: 'east_increasing',
        yAxis: 'north_increasing',
        note: 'THE BLACKOUT uses Cartesian coordinates (+x East, +y North), distinct from FIRELINE synthetic screen-space (+y South).',
      },
      scenarios,
      sensorSources: datasetService.getSensorSources(),
      models: {
        b3: {
          version: b3Params.version,
          methodology: 'cal01_calibrated_hidden_state_logistic_plus_physics_prior',
          calibrationScenario: 'CAL01',
          validationScheme: 'leave_one_checkpoint_out_cv',
          checkpointsEvaluated: b3Validation.checkpointsEvaluated,
          burningThreshold: b3Params.burningThreshold,
          affectedThreshold: b3Params.affectedThreshold,
          unknownUncertaintyThreshold: b3Params.unknownUncertaintyThreshold,
        },
        b4: {
          version: b4Params.version,
          methodology: 'cal01_calibrated_causal_spread_logistic_plus_survival_curve',
          calibrationScenario: 'CAL01',
          validationScheme: 'leave_one_checkpoint_out_cv',
          checkpointsEvaluated: b4Validation.checkpointsEvaluated,
          newAffected30Threshold: b4Params.newAffected30Threshold,
          newAffected60Threshold: b4Params.newAffected60Threshold,
          burning30Threshold: b4Params.burning30Threshold,
          burning60Threshold: b4Params.burning60Threshold,
          meanBurnDurationSteps: b4Params.survivalCurve.meanBurnDurationSteps,
        },
      },
      cal01ValidationSummary: {
        calibrationScenario: 'CAL01',
        validationScopeNote:
          'All supervised metrics below reflect CAL01 leave-one-checkpoint-out CV only. BLIND01 and BLIND02 ground truth are never accessed, evaluated, or used for tuning.',
        b3: {
          burningPooledLoco: b3Validation.burningPooledLoco.overall,
          affectedPooledLoco: b3Validation.affectedPooledLoco.overall,
        },
        b4: {
          newAffected30mPooledLoco: b4Validation.newAffected30mPooledLoco.overall,
          newAffected60mPooledLoco: b4Validation.newAffected60mPooledLoco.overall,
          cumulativeAffected30mPooledLoco: b4Validation.cumulativeAffected30mPooledLoco.overall,
          cumulativeAffected60mPooledLoco: b4Validation.cumulativeAffected60mPooledLoco.overall,
          activeBurning120mCausalValidation: {
            evaluatedPairs: b4Validation.activeBurning120mCausalValidation.evaluatedPairs,
            overall: b4Validation.activeBurning120mCausalValidation.metrics.overall,
            note: b4Validation.activeBurning120mCausalValidation.note,
          },
          directActiveBurningTruthAt30m60m: false,
        },
      },
      provenance: {
        datasetName: provenance.datasetName,
        dataOrigin: provenance.dataOrigin,
        sourceDirectory: provenance.sourceDirectory,
        offlineCapable: true,
        fileHashes: { ...provenance.fileHashes },
        blindScenariosIsolated,
        blindGroundTruthAccessed: false,
        assetRegistryAvailable: false,
        terrainRasterAvailable: false,
        limitations: [...b3Validation.limitations, ...b4Validation.limitations],
      },
      workerMetadata: {
        initializedInWorker: true,
        initDurationMs,
        maxCacheEntries,
      },
    };

    stack = {
      datasetService,
      fusionService,
      reconstructionService,
      forecastService,
      catalogPayload,
      initDurationMs,
    };
    return stack;
  };

  const getOrComputeCheckpointEntry = (
    scenarioId: string,
    cutoffStep: number
  ): { entry: CachedCheckpointEntry; cacheHit: boolean } => {
    const s = ensureStack();
    const scenario = s.datasetService.getScenario(scenarioId);
    if (!scenario) {
      throw new WorkerApiError(
        'NOT_FOUND',
        `Unknown BLACKOUT scenarioId "${scenarioId}". Available scenarios: ${s.datasetService
          .getScenarios()
          .map((x) => x.scenario_id)
          .join(', ')}.`
      );
    }

    const validCutoffs = s.datasetService
      .getCheckpoints(scenarioId)
      .filter((c) => c.cutoff_step !== null)
      .map((c) => c.cutoff_step!);
    if (!validCutoffs.includes(cutoffStep)) {
      throw new WorkerApiError(
        'NOT_FOUND',
        `Invalid cutoffStep ${cutoffStep} for scenario "${scenarioId}". Available checkpoints: ${validCutoffs.join(', ')}.`
      );
    }

    const key = `${scenarioId}::${cutoffStep}`;
    const existing = checkpointCache.get(key);
    if (existing) {
      // Refresh LRU recency
      checkpointCache.delete(key);
      checkpointCache.set(key, existing);
      cacheHits++;
      return { entry: existing, cacheHit: true };
    }

    cacheMisses++;

    const b3Bundle = s.reconstructionService.reconstructCheckpoint(scenarioId, cutoffStep);
    const b4Bundle = s.forecastService.forecastCheckpoint(scenarioId, cutoffStep);

    // Explicit temporal causality & blind isolation verification
    if (
      !b3Bundle.temporalIntegrity.verifiedNoLeakage ||
      !b4Bundle.temporalIntegrity.verifiedNoLeakage ||
      (b3Bundle.temporalIntegrity.maxIncludedAvailableStep !== null &&
        b3Bundle.temporalIntegrity.maxIncludedAvailableStep > cutoffStep) ||
      (b4Bundle.temporalIntegrity.maxIncludedAvailableStep !== null &&
        b4Bundle.temporalIntegrity.maxIncludedAvailableStep > cutoffStep)
    ) {
      throw new WorkerApiError(
        'TEMPORAL_CAUSALITY_VIOLATION',
        `Temporal causality check failed for (${scenarioId}, cutoffStep=${cutoffStep}).`
      );
    }

    if (
      b3Bundle.provenance.blindGroundTruthAccessed ||
      b4Bundle.provenance.blindGroundTruthAccessed
    ) {
      throw new WorkerApiError(
        'BLIND_ISOLATION_VIOLATION',
        `Blind ground truth isolation invariant failed for (${scenarioId}, cutoffStep=${cutoffStep}).`
      );
    }

    const b4Params = s.forecastService.getCalibratedParameters();
    const b3Viz = buildB3VisualizationPayload(b3Bundle);
    const b4Viz = buildB4VisualizationPayload(b4Bundle, b4Params);
    const previouslyAffectedHeatmap = buildPreviouslyAffectedHeatmap(b3Bundle);
    const stateClassificationGrid = buildStateClassificationGrid(b3Bundle);
    const vulnerableZones = buildB4VulnerableZones(b4Bundle, b4Params.newAffected60Threshold);
    const quadrantSummaries = buildCartesianQuadrantSummaries(b3Bundle, b4Bundle);
    const highUncertaintyPerimeterZones = buildHighUncertaintyPerimeterZones(
      b3Bundle,
      b3Viz,
      b4Bundle,
      b4Viz
    );

    const checkpointBase: Omit<BlackoutIntelligenceCheckpointPayload, 'cache'> = {
      scenarioId,
      split: scenario.split,
      isBlindScenario: scenarioId !== 'CAL01',
      cutoffStep,
      cutoffMinute: b4Bundle.cutoffMinute,
      horizon30mSteps: b4Bundle.horizon30mSteps,
      horizon60mSteps: b4Bundle.horizon60mSteps,
      targetStep30m: b4Bundle.targetStep30m,
      targetStep60m: b4Bundle.targetStep60m,
      initialIgnitionCell: b3Bundle.initialIgnitionCell,
      coordinateConvention: {
        gridSize: BLACKOUT_GRID_SIZE,
        totalCells: BLACKOUT_TOTAL_CELLS,
        indexFormula: 'y * 64 + x',
        xAxis: 'east_increasing',
        yAxis: 'north_increasing',
      },
      weatherAtCutoff: b3Bundle.weatherAtCutoff,
      b3: {
        summary: b3Bundle.summary,
        visualization: b3Viz,
        previouslyAffectedHeatmap,
        stateClassificationGrid,
        stateClassificationLegend: { ...STATE_CLASSIFICATION_LEGEND },
      },
      b4: {
        summary: b4Bundle.summary,
        visualization: b4Viz,
        vulnerableZones,
        quadrantSummaries,
        highUncertaintyPerimeterZones,
      },
      temporalIntegrity: {
        enforcedRule: 'available_step <= cutoff_step',
        excludedLateThermalCount: b4Bundle.temporalIntegrity.excludedLateThermalCount,
        excludedLateWeatherCount: b4Bundle.temporalIntegrity.excludedLateWeatherCount,
        maxIncludedAvailableStep: b4Bundle.temporalIntegrity.maxIncludedAvailableStep,
        verifiedNoLeakage: true,
      },
      provenance: {
        datasetName: b4Bundle.provenance.datasetName,
        dataOrigin: b4Bundle.provenance.dataOrigin,
        sourceDirectory: b4Bundle.provenance.sourceDirectory,
        offlineCapable: true,
        calibrationScenario: 'CAL01',
        b3ModelVersion: b4Bundle.provenance.b3ModelVersion,
        b4ModelVersion: b4Bundle.provenance.b4ModelVersion,
        blindGroundTruthAccessed: false,
        assetRegistryAvailable: false,
        terrainRasterAvailable: false,
        b3CalibrationCaveat: b3Bundle.provenance.calibrationCaveat,
        b4CalibrationCaveat: b4Bundle.provenance.calibrationCaveat,
      },
    };

    // Enforce bounded LRU eviction
    if (checkpointCache.size >= maxCacheEntries) {
      const oldestKey = checkpointCache.keys().next().value;
      if (oldestKey !== undefined) {
        checkpointCache.delete(oldestKey);
        cacheEvictions++;
      }
    }

    const entry: CachedCheckpointEntry = {
      key,
      b3Bundle,
      b4Bundle,
      checkpointBase,
    };
    checkpointCache.set(key, entry);
    return { entry, cacheHit: false };
  };

  const buildCacheMeta = (hit: boolean): BlackoutIntelligenceCacheMetadata => ({
    hit,
    cacheSize: checkpointCache.size,
    maxCacheEntries,
    cacheHits,
    cacheMisses,
    cacheEvictions,
  });

  parentPort!.on('message', (req: BlackoutIntelligenceWorkerRequest) => {
    try {
      if (req.kind === 'catalog') {
        const s = ensureStack();
        const res: BlackoutIntelligenceWorkerResponse = {
          requestId: req.requestId,
          ok: true,
          kind: 'catalog',
          payload: s.catalogPayload,
        };
        parentPort!.postMessage(res);
        return;
      }

      if (req.kind === 'checkpoint') {
        const { entry, cacheHit } = getOrComputeCheckpointEntry(req.scenarioId, req.cutoffStep);
        const res: BlackoutIntelligenceWorkerResponse = {
          requestId: req.requestId,
          ok: true,
          kind: 'checkpoint',
          payload: {
            ...entry.checkpointBase,
            cache: buildCacheMeta(cacheHit),
          },
        };
        parentPort!.postMessage(res);
        return;
      }

      if (req.kind === 'cell') {
        if (
          !Number.isInteger(req.x) ||
          !Number.isInteger(req.y) ||
          req.x < 0 ||
          req.x >= BLACKOUT_GRID_SIZE ||
          req.y < 0 ||
          req.y >= BLACKOUT_GRID_SIZE
        ) {
          throw new WorkerApiError(
            'INVALID_PARAMETER',
            `Coordinates (x=${req.x}, y=${req.y}) out of bounds. Expected integers in [0, 63].`
          );
        }

        const { entry, cacheHit } = getOrComputeCheckpointEntry(req.scenarioId, req.cutoffStep);
        const index = req.y * BLACKOUT_GRID_SIZE + req.x;
        const b3Cell = entry.b3Bundle.cells[index];
        const b4Cell = entry.b4Bundle.cells[index];
        const expectedCellId = formatCellIdFromCoords(req.x, req.y);

        if (
          !b3Cell ||
          !b4Cell ||
          b3Cell.cellIndex !== index ||
          b4Cell.cellIndex !== index ||
          b3Cell.x !== req.x ||
          b3Cell.y !== req.y ||
          b3Cell.cellId !== expectedCellId
        ) {
          throw new WorkerApiError(
            'INTERNAL_ERROR',
            `Cell index invariant mismatch at (x=${req.x}, y=${req.y}, index=${index}).`
          );
        }

        const res: BlackoutIntelligenceWorkerResponse = {
          requestId: req.requestId,
          ok: true,
          kind: 'cell',
          payload: {
            scenarioId: entry.checkpointBase.scenarioId,
            split: entry.checkpointBase.split,
            isBlindScenario: entry.checkpointBase.isBlindScenario,
            cutoffStep: entry.checkpointBase.cutoffStep,
            cutoffMinute: entry.checkpointBase.cutoffMinute,
            targetStep30m: entry.checkpointBase.targetStep30m,
            targetStep60m: entry.checkpointBase.targetStep60m,
            coordinate: {
              x: req.x,
              y: req.y,
              index,
              cellId: expectedCellId,
              quadrant: getCartesianQuadrant(req.x, req.y),
              indexFormula: 'y * 64 + x',
              xAxis: 'east_increasing',
              yAxis: 'north_increasing',
            },
            currentState: b3Cell,
            spreadForecast: b4Cell,
            temporalIntegrity: entry.checkpointBase.temporalIntegrity,
            provenance: entry.checkpointBase.provenance,
            cache: buildCacheMeta(cacheHit),
          },
        };
        parentPort!.postMessage(res);
        return;
      }

      throw new WorkerApiError('INVALID_PARAMETER', `Unknown worker request kind.`);
    } catch (err) {
      const code: BlackoutIntelligenceWorkerErrorCode =
        err instanceof WorkerApiError ? err.code : 'INTERNAL_ERROR';
      const error = err instanceof Error ? err.message : String(err);
      const res: BlackoutIntelligenceWorkerResponse = {
        requestId: req.requestId,
        ok: false,
        code,
        error,
      };
      parentPort!.postMessage(res);
    }
  });
}

if (parentPort) {
  startPersistentWorker(workerData as BlackoutIntelligenceWorkerConfig);
}
