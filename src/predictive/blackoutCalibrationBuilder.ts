import crypto from 'node:crypto';
import { CELL_METERS, GRID_SIZE } from '../types/fireline.ts';
import { inBounds } from '../engine/gridInit.ts';
import { NEIGHBORS_8 } from '../engine/propagation.ts';
import {
  DEFAULT_BLACKOUT_DIR,
  loadBlackoutDatasetFromDir,
  type BlackoutDatasetService,
} from '../blackout/datasetService.ts';
import {
  createBlackoutFusionService,
  type BlackoutFusionService,
} from '../blackout/fusionService.ts';
import {
  createBlackoutReconstructionService,
  type BlackoutReconstructionService,
} from '../blackout/b3ReconstructionService.ts';
import {
  createBlackoutForecastService,
  type BlackoutForecastService,
} from '../blackout/b4ForecastService.ts';
import type { CalibrationRestrictionOptions } from '../blackout/reliabilityModel.ts';
import type { ReconstructedCellEstimate } from '../blackout/b3Types.ts';
import {
  CAL01_CAUSAL_FEATURE_NAMES,
  RISK_CLASSES,
  type Cal01FeatureName,
  type RiskClass,
} from './types.ts';

export const CAL01_SCENARIO_ID = 'CAL01' as const;
export const CAL01_CHECKPOINTS = [18, 30, 42, 54, 66] as const;

export interface Cal01SampleRecord {
  rowIndex: number;
  checkpointStep: number;
  cellId: string;
  x: number;
  y: number;
  /** Strictly the 6 approved causal features derived from B2 weather + B3 reconstruction (never truth). */
  rawFeatures: Record<Cal01FeatureName, number | null>;
  /** Target label derived strictly from CAL01 calibration_truth.csv (never used in input features). */
  label: 'LOW' | 'MODERATE' | 'HIGH';
  labelIndex: 0 | 1 | 2;
  /** Evaluation-only B4 forecast probabilities for side-by-side benchmarking (NEVER passed as RF features). */
  b4ProbsEvalOnly: [number, number, number, number] | null;
}

export interface Cal01DatasetBuildResult {
  scenarioId: 'CAL01';
  checkpoints: number[];
  cohortDefinition: string;
  featureNames: Cal01FeatureName[];
  records: Cal01SampleRecord[];
  classDistribution: Record<RiskClass, number>;
  checkpointCounts: Record<number, number>;
  b3ModelVersion: string;
  b4ModelVersion: string;
  b3BurningThreshold: number;
  temporalIntegrityVerified: boolean;
  blindGroundTruthAccessed: false;
  excludedLateThermalTotal: number;
  excludedLateWeatherTotal: number;
  datasetFingerprint?: string;
}

export interface Cal01RestrictedPipelineEntry {
  key: string;
  allowedCutoffs: number[];
  maxTelemetryAvailableStep: number;
  fusionService: BlackoutFusionService;
  reconstructionService: BlackoutReconstructionService;
  b3ModelVersion: string;
  b3BurningThreshold: number;
  /** Lazily instantiated B4 forecast service sharing the exact same restricted B2/B3 pipeline. */
  getForecastService: () => BlackoutForecastService;
  hasForecastService: () => boolean;
}

export interface Cal01RestrictedPipelineCache {
  datasetService: BlackoutDatasetService;
  checkpoints: number[];
  datasetFingerprint: string;
  getPipeline: (
    allowedCutoffs: readonly number[],
    maxTelemetryAvailableStep?: number
  ) => Cal01RestrictedPipelineEntry;
  getStats: () => { uniqueRestrictedB2B3Fits: number; uniqueRestrictedB4Fits: number };
}

/**
 * Deterministic SHA-256 fingerprint covering the CAL01 dataset file hashes,
 * scenario ID, checkpoints, cohort definition, and causal feature schema.
 */
export function computeCal01DatasetFingerprint(
  datasetService: BlackoutDatasetService,
  checkpoints: readonly number[]
): string {
  const hashes = datasetService.dataset.provenance.fileHashes;
  const payload = JSON.stringify({
    scenario: CAL01_SCENARIO_ID,
    checkpoints: [...checkpoints].sort((a, b) => a - b),
    features: [...CAL01_CAUSAL_FEATURE_NAMES],
    cohort: 'affected_now===0&&burnable===1',
    fileHashes: {
      sensorSources: hashes.sensorSources ?? null,
      scenarioCatalog: hashes.scenarioCatalog ?? null,
      checkpoints: hashes.checkpoints ?? null,
      thermalPackets: hashes.thermalPackets ?? null,
      weatherPackets: hashes.weatherPackets ?? null,
      calibrationTruth: hashes.calibrationTruth ?? null,
    },
  });
  return crypto.createHash('sha256').update(payload).digest('hex');
}

/**
 * Computes strictly causal fire-front geometry features for every cell from
 * B3 reconstructed active-burning state and B2 fused weather — never from ground truth.
 */
export function extractCausalFrontFeatures(
  cells: readonly ReconstructedCellEstimate[],
  blowVec: { dx: number; dy: number } | null
): { distanceToFireM: Float32Array; neighborBurningCount: Uint8Array; windAlignment: Float32Array } {
  const n = cells.length;
  const distanceToFireM = new Float32Array(n);
  const neighborBurningCount = new Uint8Array(n);
  const windAlignment = new Float32Array(n);

  const isActive = new Uint8Array(n);
  const activePts: Array<{ x: number; y: number }> = [];
  for (let i = 0; i < n; i++) {
    if (cells[i].stateClassification === 'active_burning') {
      isActive[i] = 1;
      activePts.push({ x: cells[i].x, y: cells[i].y });
    }
  }

  const maxDomainDistM = Math.round(Math.hypot(GRID_SIZE, GRID_SIZE) * CELL_METERS);
  const bx = blowVec ? blowVec.dx : 0;
  const by = blowVec ? blowVec.dy : 0;
  const hasWindVec = blowVec !== null && Math.hypot(bx, by) > 1e-4;

  for (let i = 0; i < n; i++) {
    const c = cells[i];
    let nb = 0;
    for (const d of NEIGHBORS_8) {
      const nx = c.x + d.dx;
      const ny = c.y + d.dy;
      if (inBounds(nx, ny) && isActive[ny * GRID_SIZE + nx] === 1) {
        nb++;
      }
    }
    neighborBurningCount[i] = nb;

    if (isActive[i] === 1) {
      distanceToFireM[i] = 0;
      windAlignment[i] = hasWindVec ? 1 : 0;
    } else if (activePts.length > 0) {
      let bestCells = Infinity;
      let bestDot = 0;
      for (let k = 0; k < activePts.length; k++) {
        const dx = c.x - activePts[k].x;
        const dy = c.y - activePts[k].y;
        const dist = Math.hypot(dx, dy);
        if (dist < bestCells) {
          bestCells = dist;
          if (hasWindVec && dist > 0) {
            bestDot = (dx / dist) * bx + (dy / dist) * by;
          }
        }
      }
      distanceToFireM[i] = Math.round(bestCells * CELL_METERS);
      windAlignment[i] = Math.round(Math.max(-1, Math.min(1, bestDot)) * 1000) / 1000;
    } else {
      distanceToFireM[i] = maxDomainDistM;
      windAlignment[i] = 0;
    }
  }

  return { distanceToFireM, neighborBurningCount, windAlignment };
}

/**
 * Memoizes checkpoint-restricted B2/B3/B4 pipelines strictly within a single training/audit run.
 * Avoids redundant recomputation of shared nested subsets (e.g. 10 unordered 3-checkpoint subsets
 * across the 5 outer LOCO folds) while guaranteeing zero cross-subset state sharing.
 */
export function createCal01RestrictedPipelineCache(options?: {
  datasetService?: BlackoutDatasetService;
  datasetDir?: string;
}): Cal01RestrictedPipelineCache {
  const datasetService =
    options?.datasetService ?? loadBlackoutDatasetFromDir(options?.datasetDir ?? DEFAULT_BLACKOUT_DIR);

  const scenario = datasetService.getScenario(CAL01_SCENARIO_ID);
  if (!scenario || scenario.split !== 'calibration') {
    throw new Error('BLACKOUT calibration scenario CAL01 is missing or not marked split=calibration.');
  }

  const checkpoints = datasetService
    .getCheckpoints(CAL01_SCENARIO_ID)
    .map((c) => c.cutoff_step)
    .filter((s): s is number => typeof s === 'number' && Number.isFinite(s))
    .sort((a, b) => a - b);

  if (checkpoints.length === 0) {
    throw new Error('No CAL01 checkpoints found in BLACKOUT checkpoints.csv.');
  }

  const datasetFingerprint = computeCal01DatasetFingerprint(datasetService, checkpoints);
  const cache = new Map<string, Cal01RestrictedPipelineEntry>();
  let uniqueRestrictedB2B3Fits = 0;
  let uniqueRestrictedB4Fits = 0;

  const getPipeline = (
    allowedCutoffs: readonly number[],
    maxTelemetryAvailableStep?: number
  ): Cal01RestrictedPipelineEntry => {
    const sorted = [...new Set(allowedCutoffs)].sort((a, b) => a - b);
    if (sorted.length === 0) {
      throw new Error('allowedCalibrationCutoffs must contain at least one CAL01 checkpoint.');
    }
    const maxAvail =
      typeof maxTelemetryAvailableStep === 'number' && Number.isFinite(maxTelemetryAvailableStep)
        ? maxTelemetryAvailableStep
        : sorted[sorted.length - 1];
    const key = `cutoffs=[${sorted.join(',')}]::maxAvail=${maxAvail}`;
    const existing = cache.get(key);
    if (existing) return existing;

    const restrictions: CalibrationRestrictionOptions = {
      allowedCalibrationCutoffs: sorted,
      maxTelemetryAvailableStep: maxAvail,
    };

    const fusionService = createBlackoutFusionService(datasetService, restrictions);
    const reconstructionService = createBlackoutReconstructionService(
      datasetService,
      fusionService,
      restrictions
    );
    uniqueRestrictedB2B3Fits++;

    const b3Params = reconstructionService.getCalibratedParameters();
    let forecastService: BlackoutForecastService | null = null;

    const entry: Cal01RestrictedPipelineEntry = {
      key,
      allowedCutoffs: sorted,
      maxTelemetryAvailableStep: maxAvail,
      fusionService,
      reconstructionService,
      b3ModelVersion: b3Params.version,
      b3BurningThreshold: b3Params.burningThreshold,
      getForecastService: () => {
        if (!forecastService) {
          forecastService = createBlackoutForecastService(
            datasetService,
            fusionService,
            reconstructionService,
            restrictions
          );
          uniqueRestrictedB4Fits++;
        }
        return forecastService;
      },
      hasForecastService: () => forecastService !== null,
    };

    cache.set(key, entry);
    return entry;
  };

  return {
    datasetService,
    checkpoints,
    datasetFingerprint,
    getPipeline,
    getStats: () => ({
      uniqueRestrictedB2B3Fits,
      uniqueRestrictedB4Fits,
    }),
  };
}

/**
 * Generates strictly causal CAL01 cohort records for a specific list of `targetCheckpoints`
 * using a supplied B3 reconstruction service (and optional B4 forecast service for eval-only baseline).
 * Never reads ground truth for input features; truth is used ONLY for cohort filter & target label.
 */
export function buildCal01RecordsFromPipeline(params: {
  datasetService: BlackoutDatasetService;
  reconstructionService: BlackoutReconstructionService;
  targetCheckpoints: readonly number[];
  forecastService?: BlackoutForecastService | null;
  startingRowIndex?: number;
}): {
  records: Cal01SampleRecord[];
  classDistribution: Record<RiskClass, number>;
  checkpointCounts: Record<number, number>;
  temporalIntegrityVerified: boolean;
  excludedLateThermalTotal: number;
  excludedLateWeatherTotal: number;
} {
  const {
    datasetService,
    reconstructionService,
    targetCheckpoints,
    forecastService = null,
    startingRowIndex = 1,
  } = params;

  const records: Cal01SampleRecord[] = [];
  const classDistribution: Record<RiskClass, number> = {
    LOW: 0,
    MODERATE: 0,
    HIGH: 0,
    CRITICAL: 0,
  };
  const checkpointCounts: Record<number, number> = {};
  let temporalIntegrityVerified = true;
  let excludedLateThermalTotal = 0;
  let excludedLateWeatherTotal = 0;
  let rowIndex = startingRowIndex;

  for (const cutoffStep of targetCheckpoints) {
    // Strictly CAL01 causal B3 reconstruction (enforces available_step <= cutoff_step)
    const b3Bundle = reconstructionService.reconstructCheckpoint(CAL01_SCENARIO_ID, cutoffStep);
    if (
      b3Bundle.scenarioId !== CAL01_SCENARIO_ID ||
      !b3Bundle.temporalIntegrity.verifiedNoLeakage ||
      (b3Bundle.temporalIntegrity.maxIncludedAvailableStep !== null &&
        b3Bundle.temporalIntegrity.maxIncludedAvailableStep > cutoffStep)
    ) {
      temporalIntegrityVerified = false;
      throw new Error(
        `Temporal or scenario leakage detected while building CAL01 features at cutoff_step=${cutoffStep}.`
      );
    }
    excludedLateThermalTotal += b3Bundle.temporalIntegrity.excludedLateThermalCount;
    excludedLateWeatherTotal += b3Bundle.temporalIntegrity.excludedLateWeatherCount;

    // Optional evaluation-only B4 forecast on the exact same CAL01 checkpoint
    const b4Bundle = forecastService
      ? forecastService.forecastCheckpoint(CAL01_SCENARIO_ID, cutoffStep)
      : null;
    if (
      b4Bundle &&
      (b4Bundle.scenarioId !== CAL01_SCENARIO_ID || !b4Bundle.temporalIntegrity.verifiedNoLeakage)
    ) {
      temporalIntegrityVerified = false;
      throw new Error(
        `Temporal or scenario leakage detected while collecting B4 evaluation baselines at cutoff_step=${cutoffStep}.`
      );
    }

    // Derive causal fire-front features strictly from B3 state & B2 weather blow vector
    const wx = b3Bundle.weatherAtCutoff;
    const sampleBlow =
      b3Bundle.cells.find((c) => c.environmentalEvidence.windBlowVectorCartesian !== null)
        ?.environmentalEvidence.windBlowVectorCartesian ?? null;

    const frontFeatures = extractCausalFrontFeatures(b3Bundle.cells, sampleBlow);

    // Fetch CAL01 ground truth ONLY for target labels & unburned-burnable cohort filter
    const truthRows = datasetService.getCalibrationTruth(CAL01_SCENARIO_ID, cutoffStep);
    if (truthRows.length === 0) {
      throw new Error(`Missing CAL01 calibration_truth rows for cutoff_step=${cutoffStep}.`);
    }

    const truthByCellId = new Map(truthRows.map((t) => [t.cell_id, t]));
    let cpCount = 0;

    for (let i = 0; i < b3Bundle.cells.length; i++) {
      const cell = b3Bundle.cells[i];
      const truth = truthByCellId.get(cell.cellId);
      if (!truth) continue;
      if (truth.scenario_id !== CAL01_SCENARIO_ID) {
        throw new Error(`Unexpected non-CAL01 truth scenario detected: ${truth.scenario_id}`);
      }

      // Approved cohort: affected_now === 0 && burnable === 1
      if (truth.affected_now !== 0 || truth.burnable !== 1) continue;

      let label: 'LOW' | 'MODERATE' | 'HIGH';
      let labelIndex: 0 | 1 | 2;
      if (truth.new_affected_3 === 1) {
        label = 'HIGH';
        labelIndex = 2;
      } else if (truth.new_affected_6 === 1) {
        label = 'MODERATE';
        labelIndex = 1;
      } else {
        label = 'LOW';
        labelIndex = 0;
      }

      const rawTemp = wx.temperature.fusedValue ?? cell.environmentalEvidence.temperatureC ?? null;
      const rawRh = wx.humidity.fusedValue ?? cell.environmentalEvidence.humidityPct ?? null;
      const rawWindMs = wx.windSpeed.fusedValue ?? cell.environmentalEvidence.windSpeedMs ?? null;
      const rawWindKmh =
        typeof rawWindMs === 'number' && Number.isFinite(rawWindMs)
          ? Math.round(rawWindMs * 3.6 * 100) / 100
          : null;

      let b4ProbsEvalOnly: [number, number, number, number] | null = null;
      if (b4Bundle) {
        const b4Cell = b4Bundle.cells[i];
        const pHigh = Math.max(0, Math.min(1, b4Cell.newlyAffectedProbability30m));
        const pMod = Math.max(
          0,
          Math.min(1 - pHigh, b4Cell.newlyAffectedProbability60m - b4Cell.newlyAffectedProbability30m)
        );
        const pLow = Math.max(0, 1 - pHigh - pMod);
        b4ProbsEvalOnly = [pLow, pMod, pHigh, 0];
      }

      records.push({
        rowIndex: rowIndex++,
        checkpointStep: cutoffStep,
        cellId: cell.cellId,
        x: cell.x,
        y: cell.y,
        rawFeatures: {
          temperatureC: rawTemp !== null && Number.isFinite(rawTemp) ? rawTemp : null,
          humidityPct: rawRh !== null && Number.isFinite(rawRh) ? rawRh : null,
          windSpeedKmh: rawWindKmh,
          windDirectionAlignment: frontFeatures.windAlignment[i],
          distanceToFireM: frontFeatures.distanceToFireM[i],
          neighborBurningCount: frontFeatures.neighborBurningCount[i],
        },
        label,
        labelIndex,
        b4ProbsEvalOnly,
      });

      classDistribution[RISK_CLASSES[labelIndex]]++;
      cpCount++;
    }

    checkpointCounts[cutoffStep] = cpCount;
  }

  return {
    records,
    classDistribution,
    checkpointCounts,
    temporalIntegrityVerified,
    excludedLateThermalTotal,
    excludedLateWeatherTotal,
  };
}

/**
 * Legacy-compatible single-pipeline builder retained for unit tests and inspection.
 * NOTE: Phase 3 training uses `createCal01RestrictedPipelineCache` + `buildCal01RecordsFromPipeline`
 * inside every LOCO fold and forward three-way split so upstream B2/B3/B4 models are NEVER fit
 * on held-out or future checkpoints.
 */
export function buildCal01CalibrationDataset(options?: {
  datasetService?: BlackoutDatasetService;
  reconstructionService?: BlackoutReconstructionService;
  forecastService?: BlackoutForecastService;
  datasetDir?: string;
}): Cal01DatasetBuildResult {
  const datasetService =
    options?.datasetService ?? loadBlackoutDatasetFromDir(options?.datasetDir ?? DEFAULT_BLACKOUT_DIR);
  const fusionService = createBlackoutFusionService(datasetService);
  const reconstructionService =
    options?.reconstructionService ??
    createBlackoutReconstructionService(datasetService, fusionService);
  const forecastService =
    options?.forecastService ??
    createBlackoutForecastService(datasetService, fusionService, reconstructionService);

  const scenario = datasetService.getScenario(CAL01_SCENARIO_ID);
  if (!scenario || scenario.split !== 'calibration') {
    throw new Error('BLACKOUT calibration scenario CAL01 is missing or not marked split=calibration.');
  }

  const checkpoints = datasetService
    .getCheckpoints(CAL01_SCENARIO_ID)
    .map((c) => c.cutoff_step)
    .filter((s): s is number => typeof s === 'number' && Number.isFinite(s))
    .sort((a, b) => a - b);

  if (checkpoints.length === 0) {
    throw new Error('No CAL01 checkpoints found in BLACKOUT checkpoints.csv.');
  }

  const built = buildCal01RecordsFromPipeline({
    datasetService,
    reconstructionService,
    forecastService,
    targetCheckpoints: checkpoints,
  });

  const b3Params = reconstructionService.getCalibratedParameters();
  const b4Params = forecastService.getCalibratedParameters();

  return {
    scenarioId: CAL01_SCENARIO_ID,
    checkpoints,
    cohortDefinition:
      'CAL01 unburned burnable cells (affected_now === 0 && burnable === 1) across checkpoints 18, 30, 42, 54, 66. LOW: new_affected_6===0; MODERATE: new_affected_3===0 && new_affected_6===1; HIGH: new_affected_3===1; CRITICAL reserved for active-burning deterministic rule.',
    featureNames: [...CAL01_CAUSAL_FEATURE_NAMES],
    records: built.records,
    classDistribution: built.classDistribution,
    checkpointCounts: built.checkpointCounts,
    b3ModelVersion: b3Params.version,
    b4ModelVersion: b4Params.version,
    b3BurningThreshold: b3Params.burningThreshold,
    temporalIntegrityVerified: built.temporalIntegrityVerified,
    blindGroundTruthAccessed: false,
    excludedLateThermalTotal: built.excludedLateThermalTotal,
    excludedLateWeatherTotal: built.excludedLateWeatherTotal,
    datasetFingerprint: computeCal01DatasetFingerprint(datasetService, checkpoints),
  };
}
