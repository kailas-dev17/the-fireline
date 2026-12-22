import { parseCellId } from './cellMapping.ts';
import type { BlackoutDatasetService } from './datasetService.ts';
import {
  createBlackoutFusionService,
  type BlackoutFusionService,
} from './fusionService.ts';
import {
  createBlackoutReconstructionService,
  type BlackoutReconstructionService,
} from './b3ReconstructionService.ts';
import type { CalibrationRestrictionOptions } from './reliabilityModel.ts';
import {
  calibrateAndValidateB4OnCal01,
  forecastCellsFromCalibratedModel,
} from './b4ForecastModel.ts';
import { buildB4VisualizationPayload } from './b4Visualization.ts';
import {
  EXPECTED_FORECAST_HORIZON_1_STEPS,
  EXPECTED_FORECAST_HORIZON_2_STEPS,
} from './types.ts';
import type { ReconstructedCheckpointBundle } from './b3Types.ts';
import type {
  B4CalibratedParameters,
  B4CalibrationValidationReport,
  B4VisualizationPayload,
  CellForecastEstimate,
  ForecastCheckpointBundle,
} from './b4Types.ts';

export interface BlackoutForecastService {
  getCalibratedParameters(): B4CalibratedParameters;
  getValidationReport(): B4CalibrationValidationReport;
  forecastCheckpoint(scenarioId: string, cutoffStep: number): ForecastCheckpointBundle;
  forecastAllCheckpoints(scenarioId?: string): ForecastCheckpointBundle[];
  getCellForecast(
    scenarioId: string,
    cutoffStep: number,
    cellId: string
  ): CellForecastEstimate;
  getVisualizationPayload(scenarioId: string, cutoffStep: number): B4VisualizationPayload;
}

/**
 * Stage B4 Offline Probabilistic Wildfire Spread Forecasting Service (30 min & 60 min).
 *
 * Guarantees:
 * - Uses ONLY causal B3 reconstructed state and B2 fused observations at available_step <= cutoff_step.
 * - Calibrates and validates strictly on CAL01 via leave-one-checkpoint-out CV.
 * - Never accesses BLIND01 or BLIND02 ground truth or tunes on blind outcomes.
 * - Preserves strict scenario isolation and deterministic offline reproducibility.
 */
export function createBlackoutForecastService(
  datasetService: BlackoutDatasetService,
  existingFusionService?: BlackoutFusionService,
  existingReconstructionService?: BlackoutReconstructionService,
  calibrationRestrictions?: CalibrationRestrictionOptions
): BlackoutForecastService {
  const fusionService =
    existingFusionService ??
    createBlackoutFusionService(datasetService, calibrationRestrictions);
  const reconstructionService =
    existingReconstructionService ??
    createBlackoutReconstructionService(
      datasetService,
      fusionService,
      calibrationRestrictions
    );

  // Cache B3 reconstructions deterministically per (scenarioId, cutoffStep) to avoid redundant recomputation
  const b3Cache = new Map<string, ReconstructedCheckpointBundle>();
  const reconstructCached = (
    scenarioId: string,
    cutoffStep: number
  ): ReconstructedCheckpointBundle => {
    const key = `${scenarioId}::${cutoffStep}`;
    const existing = b3Cache.get(key);
    if (existing) return existing;
    const bundle = reconstructionService.reconstructCheckpoint(scenarioId, cutoffStep);
    b3Cache.set(key, bundle);
    return bundle;
  };

  const { parameters, validationReport } = calibrateAndValidateB4OnCal01(
    datasetService,
    reconstructionService,
    reconstructCached,
    calibrationRestrictions
  );

  const forecastCache = new Map<string, ForecastCheckpointBundle>();

  const forecastCheckpoint = (
    scenarioId: string,
    cutoffStep: number
  ): ForecastCheckpointBundle => {
    const key = `${scenarioId}::${cutoffStep}`;
    const cached = forecastCache.get(key);
    if (cached) return cached;

    const b3Bundle = reconstructCached(scenarioId, cutoffStep);
    if (!b3Bundle.temporalIntegrity.verifiedNoLeakage) {
      throw new Error(
        `Temporal or scenario leakage detected in Stage B3 input for Stage B4 forecast (${scenarioId}, cutoff_step=${cutoffStep}).`
      );
    }

    const cpRec = datasetService
      .getCheckpoints(scenarioId)
      .find((c) => c.cutoff_step === cutoffStep);
    const h1Steps = cpRec?.forecast_horizon_steps_1 ?? EXPECTED_FORECAST_HORIZON_1_STEPS;
    const h2Steps = cpRec?.forecast_horizon_steps_2 ?? EXPECTED_FORECAST_HORIZON_2_STEPS;

    const { cells, summary } = forecastCellsFromCalibratedModel({
      b3Bundle,
      parameters,
    });

    const bundle: ForecastCheckpointBundle = {
      scenarioId,
      cutoffStep,
      cutoffMinute: b3Bundle.cutoffMinute,
      horizon30mSteps: h1Steps,
      horizon60mSteps: h2Steps,
      targetStep30m: cutoffStep + h1Steps,
      targetStep60m: cutoffStep + h2Steps,
      calibrationScenario: 'CAL01',
      cells,
      summary,
      weatherAtCutoff: b3Bundle.weatherAtCutoff,
      reconstructedSummary: b3Bundle.summary,
      temporalIntegrity: {
        enforcedRule: 'available_step <= cutoff_step',
        excludedLateThermalCount: b3Bundle.temporalIntegrity.excludedLateThermalCount,
        excludedLateWeatherCount: b3Bundle.temporalIntegrity.excludedLateWeatherCount,
        maxIncludedAvailableStep: b3Bundle.temporalIntegrity.maxIncludedAvailableStep,
        verifiedNoLeakage: b3Bundle.temporalIntegrity.verifiedNoLeakage,
      },
      provenance: {
        datasetName: b3Bundle.provenance.datasetName,
        dataOrigin: b3Bundle.provenance.dataOrigin,
        sourceDirectory: b3Bundle.provenance.sourceDirectory,
        offlineCapable: true,
        blindGroundTruthAccessed: false,
        b3ModelVersion: b3Bundle.provenance.calibrationModelVersion,
        b4ModelVersion: parameters.version,
        calibrationCaveat:
          'Probabilities are empirically calibrated on CAL01 (5 temporally correlated checkpoints); 30m/60m active-burning estimates use CAL01 survival decomposition and are not directly ground-truth validated at t+3/t+6.',
      },
    };

    forecastCache.set(key, bundle);
    return bundle;
  };

  return {
    getCalibratedParameters: () => parameters,
    getValidationReport: () => validationReport,
    forecastCheckpoint,
    forecastAllCheckpoints: (scenarioId?: string) => {
      const cps = datasetService
        .getCheckpoints(scenarioId)
        .filter((c) => c.cutoff_step !== null)
        .sort((a, b) => {
          const sc = a.scenario_id.localeCompare(b.scenario_id);
          if (sc !== 0) return sc;
          return a.cutoff_step! - b.cutoff_step!;
        });
      return cps.map((c) => forecastCheckpoint(c.scenario_id, c.cutoff_step!));
    },
    getCellForecast: (scenarioId: string, cutoffStep: number, cellId: string) => {
      const coord = parseCellId(cellId);
      if (!coord) {
        throw new RangeError(`Invalid BLACKOUT cellId "${cellId}". Expected C0000..C4095.`);
      }
      return forecastCheckpoint(scenarioId, cutoffStep).cells[coord.index];
    },
    getVisualizationPayload: (scenarioId: string, cutoffStep: number) =>
      buildB4VisualizationPayload(forecastCheckpoint(scenarioId, cutoffStep), parameters),
  };
}
