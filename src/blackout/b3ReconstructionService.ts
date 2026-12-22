import { parseCellId } from './cellMapping.ts';
import type { BlackoutDatasetService } from './datasetService.ts';
import {
  createBlackoutFusionService,
  type BlackoutFusionService,
} from './fusionService.ts';
import type { CalibrationRestrictionOptions } from './reliabilityModel.ts';
import { buildPhysicsAndSpatialPrior } from './b3PhysicsPrior.ts';
import {
  calibrateAndValidateB3OnCal01,
  reconstructCellsFromCalibratedModel,
} from './b3StateModel.ts';
import {
  buildB3VisualizationPayload,
  compareReconstructedCheckpoints,
} from './b3Visualization.ts';
import type {
  B3CalibratedParameters,
  B3CalibrationValidationReport,
  B3CheckpointComparison,
  B3VisualizationPayload,
  ReconstructedCellEstimate,
  ReconstructedCheckpointBundle,
} from './b3Types.ts';

export interface BlackoutReconstructionService {
  getCalibratedParameters(): B3CalibratedParameters;
  getValidationReport(): B3CalibrationValidationReport;
  reconstructCheckpoint(
    scenarioId: string,
    cutoffStep: number
  ): ReconstructedCheckpointBundle;
  reconstructAllCheckpoints(scenarioId?: string): ReconstructedCheckpointBundle[];
  getReconstructedCell(
    scenarioId: string,
    cutoffStep: number,
    cellId: string
  ): ReconstructedCellEstimate;
  getVisualizationPayload(
    scenarioId: string,
    cutoffStep: number
  ): B3VisualizationPayload;
  compareCheckpoints(
    scenarioId: string,
    fromCutoffStep: number,
    toCutoffStep: number
  ): B3CheckpointComparison;
}

/**
 * Stage B3 Offline Hidden Wildfire State Reconstruction Service.
 *
 * Guarantees:
 * - Calibrates and validates strictly on CAL01 using leave-one-checkpoint-out CV.
 * - Never accesses BLIND01 or BLIND02 ground truth.
 * - Strictly enforces available_step <= cutoff_step (zero temporal leakage).
 * - Preserves strict scenario isolation across CAL01, BLIND01, and BLIND02.
 * - 100% offline and deterministic.
 */
export function createBlackoutReconstructionService(
  datasetService: BlackoutDatasetService,
  existingFusionService?: BlackoutFusionService,
  calibrationRestrictions?: CalibrationRestrictionOptions
): BlackoutReconstructionService {
  const fusionService =
    existingFusionService ??
    createBlackoutFusionService(datasetService, calibrationRestrictions);

  const { parameters, validationReport } = calibrateAndValidateB3OnCal01(
    datasetService,
    fusionService,
    calibrationRestrictions
  );
  const reliabilityModel = fusionService.getReliabilityModel();
  const dataset = datasetService.dataset;

  const reconstructCheckpoint = (
    scenarioId: string,
    cutoffStep: number
  ): ReconstructedCheckpointBundle => {
    const scenario = datasetService.getScenario(scenarioId);
    if (!scenario || !scenario.initialIgnitionCoord) {
      throw new Error(
        `Cannot reconstruct checkpoint: scenario "${scenarioId}" or its initial_ignition_cell is missing.`
      );
    }

    // B2 checkpoint fusion (already enforces available_step <= cutoffStep & scenario isolation)
    const b2Bundle = fusionService.fuseCheckpoint(scenarioId, cutoffStep);
    const elig = datasetService.getEligibleObservations(scenarioId, cutoffStep);

    // Double-check zero temporal or cross-scenario leakage
    let verifiedNoLeakage = b2Bundle.temporalIntegrity.verifiedNoLeakage;
    for (const p of elig.thermalPackets) {
      if (p.scenario_id !== scenarioId || p.available_step === null || p.available_step > cutoffStep) {
        verifiedNoLeakage = false;
      }
    }
    for (const w of elig.weatherPackets) {
      if (w.scenario_id !== scenarioId || w.available_step === null || w.available_step > cutoffStep) {
        verifiedNoLeakage = false;
      }
    }
    if (!verifiedNoLeakage) {
      throw new Error(
        `Temporal or scenario leakage detected during Stage B3 reconstruction of (${scenarioId}, cutoff_step=${cutoffStep}).`
      );
    }

    const prior = buildPhysicsAndSpatialPrior({
      initialIgnitionCoord: scenario.initialIgnitionCoord,
      eligibleThermalPackets: elig.thermalPackets,
      eligibleWeatherPackets: elig.weatherPackets,
      cutoffStep,
      reliabilityModel,
    });

    const { cells, summary } = reconstructCellsFromCalibratedModel({
      b2Bundle,
      prior,
      initialIgnitionCoord: scenario.initialIgnitionCoord,
      parameters,
    });

    return {
      scenarioId,
      cutoffStep,
      cutoffMinute: b2Bundle.cutoffMinute,
      initialIgnitionCell: scenario.initial_ignition_cell,
      calibrationScenario: 'CAL01',
      cells,
      summary,
      weatherAtCutoff: b2Bundle.weather,
      temporalIntegrity: {
        enforcedRule: 'available_step <= cutoff_step',
        excludedLateThermalCount: b2Bundle.temporalIntegrity.excludedLateThermalCount,
        excludedLateWeatherCount: b2Bundle.temporalIntegrity.excludedLateWeatherCount,
        maxIncludedAvailableStep: b2Bundle.temporalIntegrity.maxIncludedAvailableStep,
        verifiedNoLeakage,
      },
      provenance: {
        datasetName: dataset.provenance.datasetName,
        dataOrigin: dataset.provenance.dataOrigin,
        sourceDirectory: dataset.provenance.sourceDirectory,
        offlineCapable: true,
        blindGroundTruthAccessed: false,
        calibrationModelVersion: parameters.version,
        calibrationCaveat:
          'Probabilities are calibrated empirically on CAL01 (5 temporally correlated checkpoints); blind scenarios lack local burnable/fuel rasters.',
      },
    };
  };

  return {
    getCalibratedParameters: () => parameters,
    getValidationReport: () => validationReport,
    reconstructCheckpoint,
    reconstructAllCheckpoints: (scenarioId?: string) => {
      const cps = datasetService
        .getCheckpoints(scenarioId)
        .filter((c) => c.cutoff_step !== null)
        .sort((a, b) => {
          const sc = a.scenario_id.localeCompare(b.scenario_id);
          if (sc !== 0) return sc;
          return a.cutoff_step! - b.cutoff_step!;
        });
      return cps.map((c) => reconstructCheckpoint(c.scenario_id, c.cutoff_step!));
    },
    getReconstructedCell: (scenarioId: string, cutoffStep: number, cellId: string) => {
      const coord = parseCellId(cellId);
      if (!coord) {
        throw new RangeError(`Invalid BLACKOUT cellId "${cellId}". Expected C0000..C4095.`);
      }
      return reconstructCheckpoint(scenarioId, cutoffStep).cells[coord.index];
    },
    getVisualizationPayload: (scenarioId: string, cutoffStep: number) =>
      buildB3VisualizationPayload(reconstructCheckpoint(scenarioId, cutoffStep)),
    compareCheckpoints: (
      scenarioId: string,
      fromCutoffStep: number,
      toCutoffStep: number
    ) =>
      compareReconstructedCheckpoints(
        reconstructCheckpoint(scenarioId, fromCutoffStep),
        reconstructCheckpoint(scenarioId, toCutoffStep)
      ),
  };
}
