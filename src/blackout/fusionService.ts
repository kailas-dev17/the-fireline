import { parseCellId } from './cellMapping.ts';
import type { BlackoutDatasetService } from './datasetService.ts';
import {
  estimateSensorReliabilityFromCal01,
  type CalibrationRestrictionOptions,
} from './reliabilityModel.ts';
import { fuseThermalObservations } from './thermalFusion.ts';
import { fuseWeatherObservations } from './weatherFusion.ts';
import type {
  CellThermalFusionResult,
  CheckpointFusionBundle,
  SensorReliabilityModel,
} from './b2Types.ts';

export interface BlackoutFusionService {
  getReliabilityModel(): SensorReliabilityModel;
  fuseCheckpoint(scenarioId: string, cutoffStep: number): CheckpointFusionBundle;
  fuseAllCheckpoints(scenarioId?: string): CheckpointFusionBundle[];
  getFusedCell(
    scenarioId: string,
    cutoffStep: number,
    cellId: string
  ): CellThermalFusionResult;
}

/**
 * Offline Stage B2 Multi-Source Observation Fusion Service.
 * - Calibrates sensor reliability ONCE strictly on CAL01 observations & CAL01 truth.
 * - Never accesses BLIND01 or BLIND02 ground truth.
 * - Strictly enforces available_step <= cutoff_step via B1 getEligibleObservations().
 * - Never mixes observations across CAL01, BLIND01, and BLIND02.
 */
export function createBlackoutFusionService(
  datasetService: BlackoutDatasetService,
  calibrationRestrictions?: CalibrationRestrictionOptions
): BlackoutFusionService {
  const bundle = datasetService.dataset;
  const reliabilityModel = estimateSensorReliabilityFromCal01(bundle, calibrationRestrictions);

  const sourceReliabilityScores: Record<string, number> = {};
  for (const [sid, prof] of Object.entries(reliabilityModel.sources)) {
    sourceReliabilityScores[sid] = prof.reliabilityScore;
  }

  const fuseCheckpoint = (
    scenarioId: string,
    cutoffStep: number
  ): CheckpointFusionBundle => {
    const scenario = datasetService.getScenario(scenarioId);
    if (!scenario) {
      throw new Error(`Unknown BLACKOUT scenario "${scenarioId}".`);
    }

    const checkpoint = datasetService
      .getCheckpoints(scenarioId)
      .find((c) => c.cutoff_step === cutoffStep);

    // Strictly enforce available_step <= cutoff_step and scenario isolation via B1 service
    const elig = datasetService.getEligibleObservations(scenarioId, cutoffStep);

    // Explicit temporal leakage verification across all eligible packets
    let maxIncludedAvailableStep: number | null = null;
    let verifiedNoLeakage = true;
    for (const p of elig.thermalPackets) {
      if (p.scenario_id !== scenarioId || p.available_step === null || p.available_step > cutoffStep) {
        verifiedNoLeakage = false;
      } else if (maxIncludedAvailableStep === null || p.available_step > maxIncludedAvailableStep) {
        maxIncludedAvailableStep = p.available_step;
      }
    }
    for (const w of elig.weatherPackets) {
      if (w.scenario_id !== scenarioId || w.available_step === null || w.available_step > cutoffStep) {
        verifiedNoLeakage = false;
      } else if (maxIncludedAvailableStep === null || w.available_step > maxIncludedAvailableStep) {
        maxIncludedAvailableStep = w.available_step;
      }
    }

    if (!verifiedNoLeakage) {
      throw new Error(
        `Temporal or scenario leakage detected while fusing (${scenarioId}, cutoff_step=${cutoffStep}).`
      );
    }

    const thermal = fuseThermalObservations(
      elig.thermalPackets,
      cutoffStep,
      reliabilityModel
    );
    const weather = fuseWeatherObservations(
      elig.weatherPackets,
      scenarioId,
      cutoffStep
    );

    return {
      scenarioId,
      cutoffStep,
      cutoffMinute: checkpoint?.cutoff_minute ?? cutoffStep * bundle.provenance.minutesPerStep,
      calibrationScenario: 'CAL01',
      sourceReliabilityScores: { ...sourceReliabilityScores },
      thermalByCell: thermal.byCell,
      thermalSummary: thermal.summary,
      weather,
      temporalIntegrity: {
        enforcedRule: 'available_step <= cutoff_step',
        excludedLateThermalCount: elig.thermalSummary.excludedLateCount,
        excludedLateWeatherCount: elig.weatherSummary.excludedLateCount,
        excludedInvalidTemporalCount: elig.totalInvalidTemporalRecords,
        maxIncludedAvailableStep,
        verifiedNoLeakage,
      },
      provenance: {
        datasetName: bundle.provenance.datasetName,
        dataOrigin: bundle.provenance.dataOrigin,
        sourceDirectory: bundle.provenance.sourceDirectory,
        offlineCapable: true,
        blindGroundTruthAccessed: false,
      },
    };
  };

  return {
    getReliabilityModel: () => reliabilityModel,
    fuseCheckpoint,
    fuseAllCheckpoints: (scenarioId?: string) => {
      const cps = datasetService
        .getCheckpoints(scenarioId)
        .filter((c) => c.cutoff_step !== null)
        .sort((a, b) => {
          const sc = a.scenario_id.localeCompare(b.scenario_id);
          if (sc !== 0) return sc;
          return a.cutoff_step! - b.cutoff_step!;
        });
      return cps.map((c) => fuseCheckpoint(c.scenario_id, c.cutoff_step!));
    },
    getFusedCell: (scenarioId: string, cutoffStep: number, cellId: string) => {
      const coord = parseCellId(cellId);
      if (!coord) {
        throw new RangeError(`Invalid BLACKOUT cellId "${cellId}". Expected C0000..C4095.`);
      }
      const fused = fuseCheckpoint(scenarioId, cutoffStep);
      return fused.thermalByCell[coord.index];
    },
  };
}
