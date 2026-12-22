import { createSeededRng } from '../engine/random.ts';
import {
  createBlackoutDatasetService,
  type BlackoutDatasetService,
} from './datasetService.ts';
import {
  createBlackoutFusionService,
  type BlackoutFusionService,
} from './fusionService.ts';
import { fuseThermalObservations } from './thermalFusion.ts';
import { fuseWeatherObservations } from './weatherFusion.ts';
import {
  createBlackoutReconstructionService,
  type BlackoutReconstructionService,
} from './b3ReconstructionService.ts';
import { buildPhysicsAndSpatialPrior } from './b3PhysicsPrior.ts';
import { reconstructCellsFromCalibratedModel } from './b3StateModel.ts';
import {
  createBlackoutForecastService,
  type BlackoutForecastService,
} from './b4ForecastService.ts';
import {
  estimateCal01BurnSurvivalCurve,
  propagateForwardWildfirePhysics,
  type ForwardPropagationResult,
} from './b4PhysicsPropagation.ts';
import {
  B4_MODEL_VERSION,
  extractB4ForecastFeatures,
  fitB4LogisticModel,
  forecastCellsFromCalibratedModel,
} from './b4ForecastModel.ts';
import {
  B5_EVALUATION_VERSION,
  assertCal01OnlyValidation,
  assertTemporalCausality,
  computeB5BinaryMetrics,
  computeB5CalibrationDiagnostics,
  computeB5MetricDelta,
  computeUncertaintyErrorAnalysis,
  verifyForecastProbabilityInvariants,
} from './b5Metrics.ts';
import {
  BLACKOUT_TOTAL_CELLS,
  EXPECTED_FORECAST_HORIZON_2_STEPS,
  type BlackoutDatasetBundle,
  type CalibrationTruthRecord,
  type ThermalPacketRecord,
  type WeatherPacketRecord,
} from './types.ts';
import type { CheckpointFusionBundle, SensorReliabilityModel } from './b2Types.ts';
import type {
  B3CalibratedParameters,
  ReconstructedCheckpointBundle,
} from './b3Types.ts';
import type {
  B4CalibratedParameters,
  CellForecastEstimate,
  EmpiricalBurnSurvivalCurve,
} from './b4Types.ts';
import type {
  B5BinaryForecastMetrics,
  B5BlindScenario,
  B5BlindUncertaintySnapshot,
  B5EvaluationTargetKey,
  B5IsolationAudit,
  B5ProbabilityInvariantCheck,
  B5RobustnessChartSeries,
  B5RobustnessDegradationMetrics,
  B5RobustnessExperimentConfig,
  B5RobustnessExperimentResult,
  B5ScenarioId,
  B5SensitivityPoint,
  B5SensitivitySweepResult,
  B5TemporalCausalityAudit,
  B5UncertaintyAnalysisReport,
  B5UncertaintySliceMetrics,
} from './b5Types.ts';

const CALIBRATION_SCENARIO = 'CAL01' as const;
const BLIND_SCENARIOS: readonly B5BlindScenario[] = ['BLIND01', 'BLIND02'];
const DEFAULT_CAL01_CUTOFFS = [18, 30, 42, 54, 66];
const SENSITIVITY_DEFAULT_CUTOFF = 42;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function normalizeDeg(deg: number): number {
  return ((deg % 360) + 360) % 360;
}

// =========================================================================
// Non-Mutating Deterministic Dataset Perturbation Engine
// =========================================================================

export interface PerturbedBundleOutcome {
  bundle: BlackoutDatasetBundle;
  affectedThermalPacketCount: number;
  affectedWeatherPacketCount: number;
  provenancePreserved: boolean;
}

function parseSourceListParam(raw: number | string | boolean | undefined): Set<string> {
  if (typeof raw !== 'string') return new Set();
  return new Set(
    raw
      .split(',')
      .map((s) => s.trim())
      .filter((s) => s.length > 0)
  );
}

/**
 * Produces a non-mutating deterministic perturbation of a BlackoutDatasetBundle
 * for a target scenario while preserving packet provenance (`packet_id`, `source_id`/`station_id`,
 * `event_step`, `raw`) and keeping the original dataset arrays and records 100% untouched.
 *
 * Missing measurements are represented explicitly as `null` + `isMissingMeasurement: true`
 * and are NEVER coerced to zero.
 */
export function createPerturbedDatasetBundle(
  original: BlackoutDatasetBundle,
  config: B5RobustnessExperimentConfig
): PerturbedBundleOutcome {
  const rng = createSeededRng(config.seed);
  const targetScenario = config.targetScenario;
  let affectedThermalPacketCount = 0;
  let affectedWeatherPacketCount = 0;
  let provenancePreserved = true;

  let nextThermalPackets: ThermalPacketRecord[] = original.thermalPackets.slice();
  let nextWeatherPackets: WeatherPacketRecord[] = original.weatherPackets.slice();

  switch (config.perturbationType) {
    case 'source_blackout': {
      const dropped = parseSourceListParam(config.params.droppedSources);
      if (dropped.size === 0) {
        throw new Error(
          `source_blackout experiment "${config.experimentId}" requires non-empty params.droppedSources.`
        );
      }
      const filteredThermal: ThermalPacketRecord[] = [];
      for (const pkt of original.thermalPackets) {
        if (pkt.scenario_id === targetScenario && dropped.has(pkt.source_id)) {
          affectedThermalPacketCount++;
          continue;
        }
        filteredThermal.push(pkt);
      }
      const filteredWeather: WeatherPacketRecord[] = [];
      for (const pkt of original.weatherPackets) {
        if (pkt.scenario_id === targetScenario && dropped.has(pkt.station_id)) {
          affectedWeatherPacketCount++;
          continue;
        }
        filteredWeather.push(pkt);
      }
      nextThermalPackets = filteredThermal;
      nextWeatherPackets = filteredWeather;
      break;
    }

    case 'packet_delay_inflation': {
      const minExtraSteps = Math.max(1, Math.round(Number(config.params.minExtraDelaySteps ?? 2)));
      const maxExtraSteps = Math.max(
        minExtraSteps,
        Math.round(Number(config.params.maxExtraDelaySteps ?? 4))
      );
      const affectedFraction = clamp(Number(config.params.affectedFraction ?? 1.0), 0, 1);

      nextThermalPackets = original.thermalPackets.map((pkt) => {
        if (
          pkt.scenario_id !== targetScenario ||
          pkt.available_step === null ||
          pkt.event_step === null ||
          pkt.hasTemporalError
        ) {
          return pkt;
        }
        if (rng() > affectedFraction) return pkt;
        const extra =
          minExtraSteps + Math.floor(rng() * (maxExtraSteps - minExtraSteps + 1));
        const newAvail = pkt.available_step + extra;
        affectedThermalPacketCount++;
        return {
          ...pkt,
          available_step: newAvail,
          latencySteps: newAvail - pkt.event_step,
          isDelayed: newAvail > pkt.event_step,
        };
      });

      nextWeatherPackets = original.weatherPackets.map((pkt) => {
        if (
          pkt.scenario_id !== targetScenario ||
          pkt.available_step === null ||
          pkt.event_step === null ||
          pkt.hasTemporalError
        ) {
          return pkt;
        }
        if (rng() > affectedFraction) return pkt;
        const extra =
          minExtraSteps + Math.floor(rng() * (maxExtraSteps - minExtraSteps + 1));
        const newAvail = pkt.available_step + extra;
        affectedWeatherPacketCount++;
        return {
          ...pkt,
          available_step: newAvail,
          latencySteps: newAvail - pkt.event_step,
          isDelayed: newAvail > pkt.event_step,
        };
      });
      break;
    }

    case 'sensor_dropout': {
      const missingRate = clamp(Number(config.params.missingRate ?? config.severityLevel), 0, 1);
      nextThermalPackets = original.thermalPackets.map((pkt) => {
        if (pkt.scenario_id !== targetScenario || pkt.isMissingMeasurement) return pkt;
        if (rng() >= missingRate) return pkt;
        affectedThermalPacketCount++;
        // Missing measurement is explicit null (never replaced by zero); provenance kept intact
        return {
          ...pkt,
          thermal_value_raw: '',
          thermal_value: null,
          normalizedThermalPct: null,
          isMissingMeasurement: true,
        };
      });
      break;
    }

    case 'missing_weather_observations': {
      const missingRate = clamp(Number(config.params.missingRate ?? config.severityLevel), 0, 1);
      nextWeatherPackets = original.weatherPackets.map((pkt) => {
        if (pkt.scenario_id !== targetScenario || pkt.isMissingMeasurement) return pkt;
        if (rng() >= missingRate) return pkt;
        affectedWeatherPacketCount++;
        // Missing weather variables are explicit null (never zero); provenance kept intact
        return {
          ...pkt,
          wind_speed_raw: '',
          wind_speed: null,
          normalizedWindSpeedMs: null,
          wind_from_deg_raw: '',
          wind_from_deg: null,
          normalizedWindFromDeg: null,
          temp_c: null,
          humidity_pct: null,
          isMissingMeasurement: true,
        };
      });
      break;
    }

    case 'sensor_disagreement': {
      const biasMagnitudePct = clamp(Number(config.params.biasMagnitudePct ?? 28), 1, 80);
      const affectedFraction = clamp(Number(config.params.affectedFraction ?? 0.65), 0, 1);
      const highSources = parseSourceListParam(
        config.params.positiveBiasSources ?? 'DRONE_A,GROUND_A'
      );
      const lowSources = parseSourceListParam(
        config.params.negativeBiasSources ?? 'SAT_A,DRONE_B'
      );

      nextThermalPackets = original.thermalPackets.map((pkt) => {
        if (
          pkt.scenario_id !== targetScenario ||
          pkt.isMissingMeasurement ||
          pkt.normalizedThermalPct === null
        ) {
          return pkt;
        }
        const isHigh = highSources.has(pkt.source_id);
        const isLow = lowSources.has(pkt.source_id);
        if (!isHigh && !isLow) return pkt;
        if (rng() > affectedFraction) return pkt;

        const signedBias = isHigh ? biasMagnitudePct : -biasMagnitudePct;
        const perturbedPct = round4(clamp(pkt.normalizedThermalPct + signedBias, 0, 100));
        affectedThermalPacketCount++;
        return {
          ...pkt,
          thermal_value: perturbedPct,
          normalizedThermalPct: perturbedPct,
          normalizedThermalUnit: 'pct',
        };
      });
      break;
    }

    case 'weather_speed_spike_injection': {
      const spikeRate = clamp(Number(config.params.spikeRate ?? config.severityLevel), 0, 1);
      const minSpikeMs = Math.max(35, Number(config.params.minSpikeMs ?? 90));
      const maxSpikeMs = Math.max(minSpikeMs, Number(config.params.maxSpikeMs ?? 135));

      nextWeatherPackets = original.weatherPackets.map((pkt) => {
        if (
          pkt.scenario_id !== targetScenario ||
          pkt.isMissingMeasurement ||
          pkt.normalizedWindSpeedMs === null
        ) {
          return pkt;
        }
        if (rng() >= spikeRate) return pkt;
        const spikeMs = round4(minSpikeMs + rng() * (maxSpikeMs - minSpikeMs));
        affectedWeatherPacketCount++;
        return {
          ...pkt,
          wind_speed: spikeMs,
          normalizedWindSpeedMs: spikeMs,
          normalizedWindSpeedUnit: 'm/s',
        };
      });
      break;
    }

    case 'reduced_sensor_quality': {
      const qualityScale = clamp(Number(config.params.qualityScale ?? 0.25), 0.05, 1);
      const jitterStdPct = clamp(Number(config.params.thermalJitterPct ?? 14), 0, 50);
      const affectedFraction = clamp(Number(config.params.affectedFraction ?? 0.8), 0, 1);

      nextThermalPackets = original.thermalPackets.map((pkt) => {
        if (pkt.scenario_id !== targetScenario) return pkt;
        if (rng() > affectedFraction) return pkt;

        const parsedHint = Number(pkt.quality_hint);
        const baseHint = Number.isFinite(parsedHint) ? clamp(parsedHint, 0, 1) : 0.7;
        const degradedHint = round4(clamp(baseHint * qualityScale, 0.05, 1));
        const noise = (rng() * 2 - 1) * jitterStdPct;
        const nextPct =
          pkt.normalizedThermalPct !== null && !pkt.isMissingMeasurement
            ? round4(clamp(pkt.normalizedThermalPct + noise, 0, 100))
            : pkt.normalizedThermalPct;

        affectedThermalPacketCount++;
        return {
          ...pkt,
          quality_hint: degradedHint.toFixed(3),
          thermal_value: nextPct,
          normalizedThermalPct: nextPct,
        };
      });
      break;
    }

    case 'thermal_noise_injection': {
      const jitterPct = clamp(Number(config.params.thermalJitterPct ?? 15), 0, 60);
      nextThermalPackets = original.thermalPackets.map((pkt) => {
        if (
          pkt.scenario_id !== targetScenario ||
          pkt.isMissingMeasurement ||
          pkt.normalizedThermalPct === null
        ) {
          return pkt;
        }
        const noise = (rng() * 2 - 1) * jitterPct;
        const nextPct = round4(clamp(pkt.normalizedThermalPct + noise, 0, 100));
        affectedThermalPacketCount++;
        return {
          ...pkt,
          thermal_value: nextPct,
          normalizedThermalPct: nextPct,
        };
      });
      break;
    }

    case 'weather_direction_perturbation': {
      const offsetDeg = Number(config.params.directionOffsetDeg ?? 45);
      nextWeatherPackets = original.weatherPackets.map((pkt) => {
        if (
          pkt.scenario_id !== targetScenario ||
          pkt.normalizedWindFromDeg === null ||
          pkt.windDirectionInvalid ||
          pkt.windDirectionSentinel
        ) {
          return pkt;
        }
        const shifted = round4(normalizeDeg(pkt.normalizedWindFromDeg + offsetDeg));
        affectedWeatherPacketCount++;
        return {
          ...pkt,
          wind_from_deg: shifted,
          normalizedWindFromDeg: shifted,
        };
      });
      break;
    }

    default: {
      throw new Error(
        `Unsupported B5.3 perturbation type "${String(config.perturbationType)}".`
      );
    }
  }

  // Audit packet provenance preservation (packet_id, source/station, event_step, raw untouched)
  for (const pkt of nextThermalPackets) {
    if (!pkt.raw || pkt.scenario_id.length === 0 || pkt.source_id.length === 0) {
      provenancePreserved = false;
      break;
    }
  }
  if (provenancePreserved) {
    for (const pkt of nextWeatherPackets) {
      if (!pkt.raw || pkt.scenario_id.length === 0 || pkt.station_id.length === 0) {
        provenancePreserved = false;
        break;
      }
    }
  }

  return {
    bundle: {
      ...original,
      thermalPackets: nextThermalPackets,
      weatherPackets: nextWeatherPackets,
    },
    affectedThermalPacketCount,
    affectedWeatherPacketCount,
    provenancePreserved,
  };
}

// =========================================================================
// Strictly Causal Fixed-Model Inference Replay (Zero Model Re-Fitting)
// =========================================================================

interface FixedCalibratedModels {
  reliabilityModel: SensorReliabilityModel;
  b3Parameters: B3CalibratedParameters;
  b4Parameters: B4CalibratedParameters;
}

interface ReplayCheckpointOutput {
  b3Bundle: ReconstructedCheckpointBundle;
  physicsPropagation: ForwardPropagationResult;
  cells: CellForecastEstimate[];
  temporalAudit: B5TemporalCausalityAudit;
  invariants: B5ProbabilityInvariantCheck;
}

function replayCausalForecastWithFixedModels(options: {
  datasetService: BlackoutDatasetService;
  models: FixedCalibratedModels;
  scenarioId: string;
  cutoffStep: number;
}): ReplayCheckpointOutput {
  const { datasetService, models, scenarioId, cutoffStep } = options;
  const scenario = datasetService.getScenario(scenarioId);
  if (!scenario || !scenario.initialIgnitionCoord) {
    throw new Error(
      `Cannot replay causal forecast: scenario "${scenarioId}" or initialIgnitionCoord is missing.`
    );
  }

  const checkpoint = datasetService
    .getCheckpoints(scenarioId)
    .find((c) => c.cutoff_step === cutoffStep);

  // Strict temporal causality & scenario isolation via B1 getEligibleObservations
  const elig = datasetService.getEligibleObservations(scenarioId, cutoffStep);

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

  const temporalAudit: B5TemporalCausalityAudit = {
    enforcedRule: 'available_step <= cutoff_step',
    scenarioId,
    cutoffStep,
    excludedLateThermalCount: elig.thermalSummary.excludedLateCount,
    excludedLateWeatherCount: elig.weatherSummary.excludedLateCount,
    maxIncludedAvailableStep,
    verifiedNoLeakage,
  };
  assertTemporalCausality(temporalAudit);

  const sourceReliabilityScores: Record<string, number> = {};
  for (const [sid, prof] of Object.entries(models.reliabilityModel.sources)) {
    sourceReliabilityScores[sid] = prof.reliabilityScore;
  }

  const thermal = fuseThermalObservations(
    elig.thermalPackets,
    cutoffStep,
    models.reliabilityModel
  );
  const weather = fuseWeatherObservations(elig.weatherPackets, scenarioId, cutoffStep);
  const cutoffMinute =
    checkpoint?.cutoff_minute ?? cutoffStep * datasetService.dataset.provenance.minutesPerStep;

  const b2Bundle: CheckpointFusionBundle = {
    scenarioId,
    cutoffStep,
    cutoffMinute,
    calibrationScenario: CALIBRATION_SCENARIO,
    sourceReliabilityScores,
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
      datasetName: datasetService.dataset.provenance.datasetName,
      dataOrigin: datasetService.dataset.provenance.dataOrigin,
      sourceDirectory: datasetService.dataset.provenance.sourceDirectory,
      offlineCapable: true,
      blindGroundTruthAccessed: false,
    },
  };

  const prior = buildPhysicsAndSpatialPrior({
    initialIgnitionCoord: scenario.initialIgnitionCoord,
    eligibleThermalPackets: elig.thermalPackets,
    eligibleWeatherPackets: elig.weatherPackets,
    cutoffStep,
    reliabilityModel: models.reliabilityModel,
  });

  const b3Out = reconstructCellsFromCalibratedModel({
    b2Bundle,
    prior,
    initialIgnitionCoord: scenario.initialIgnitionCoord,
    parameters: models.b3Parameters,
  });

  const b3Bundle: ReconstructedCheckpointBundle = {
    scenarioId,
    cutoffStep,
    cutoffMinute,
    initialIgnitionCell: scenario.initial_ignition_cell,
    calibrationScenario: CALIBRATION_SCENARIO,
    cells: b3Out.cells,
    summary: b3Out.summary,
    weatherAtCutoff: b2Bundle.weather,
    temporalIntegrity: {
      enforcedRule: 'available_step <= cutoff_step',
      excludedLateThermalCount: elig.thermalSummary.excludedLateCount,
      excludedLateWeatherCount: elig.weatherSummary.excludedLateCount,
      maxIncludedAvailableStep,
      verifiedNoLeakage,
    },
    provenance: {
      datasetName: datasetService.dataset.provenance.datasetName,
      dataOrigin: datasetService.dataset.provenance.dataOrigin,
      sourceDirectory: datasetService.dataset.provenance.sourceDirectory,
      offlineCapable: true,
      blindGroundTruthAccessed: false,
      calibrationModelVersion: models.b3Parameters.version,
      calibrationCaveat:
        'Fixed CAL01-calibrated Stage B3 parameters evaluated under controlled Stage B5.3 perturbation.',
    },
  };

  const physicsPropagation = propagateForwardWildfirePhysics({
    cells: b3Bundle.cells,
    weather: b3Bundle.weatherAtCutoff,
    cutoffStep,
    survivalCurve: models.b4Parameters.survivalCurve,
    horizonSteps: EXPECTED_FORECAST_HORIZON_2_STEPS,
  });

  const b4Out = forecastCellsFromCalibratedModel({
    b3Bundle,
    parameters: models.b4Parameters,
  });

  const invariants = verifyForecastProbabilityInvariants(b4Out.cells);

  return {
    b3Bundle,
    physicsPropagation,
    cells: b4Out.cells,
    temporalAudit,
    invariants,
  };
}

function mergeInvariantChecks(
  checks: readonly B5ProbabilityInvariantCheck[]
): B5ProbabilityInvariantCheck {
  let totalCellsChecked = 0;
  let boundsPreserved = true;
  let monotonicNewAffectedPreserved = true;
  let alreadyAffectedCapPreserved = true;
  let burningWithinAffectedPreserved = true;
  let horizonUncertaintyMonotonicPreserved = true;
  let violationCount = 0;

  for (const c of checks) {
    totalCellsChecked += c.totalCellsChecked;
    boundsPreserved = boundsPreserved && c.boundsPreserved;
    monotonicNewAffectedPreserved =
      monotonicNewAffectedPreserved && c.monotonicNewAffectedPreserved;
    alreadyAffectedCapPreserved =
      alreadyAffectedCapPreserved && c.alreadyAffectedCapPreserved;
    burningWithinAffectedPreserved =
      burningWithinAffectedPreserved && c.burningWithinAffectedPreserved;
    horizonUncertaintyMonotonicPreserved =
      horizonUncertaintyMonotonicPreserved && c.horizonUncertaintyMonotonicPreserved;
    violationCount += c.violationCount;
  }

  return {
    totalCellsChecked,
    boundsPreserved,
    monotonicNewAffectedPreserved,
    alreadyAffectedCapPreserved,
    burningWithinAffectedPreserved,
    horizonUncertaintyMonotonicPreserved,
    allInvariantsPreserved:
      boundsPreserved &&
      monotonicNewAffectedPreserved &&
      alreadyAffectedCapPreserved &&
      burningWithinAffectedPreserved &&
      horizonUncertaintyMonotonicPreserved,
    violationCount,
  };
}

function loadCal01TruthLabelsByCutoff(
  datasetService: BlackoutDatasetService,
  cutoffs: readonly number[]
): Map<number, { new3: Uint8Array; new6: Uint8Array; cum3: Uint8Array; cum6: Uint8Array }> {
  const cal = assertCal01OnlyValidation(CALIBRATION_SCENARIO);
  const map = new Map<
    number,
    { new3: Uint8Array; new6: Uint8Array; cum3: Uint8Array; cum6: Uint8Array }
  >();

  for (const cutoff of cutoffs) {
    const rows = datasetService.getCalibrationTruth(cal, cutoff);
    if (rows.length === 0) continue;
    const new3 = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const new6 = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const cum3 = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const cum6 = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    let validRows = 0;
    for (const r of rows) {
      if (!r.valid || !r.cellCoord) continue;
      validRows++;
      const ci = r.cellCoord.index;
      const aNow = r.affected_now === 1 ? 1 : 0;
      const n3 = r.new_affected_3 === 1 ? 1 : 0;
      const n6 = r.new_affected_6 === 1 ? 1 : 0;
      new3[ci] = n3;
      new6[ci] = n6;
      cum3[ci] = aNow === 1 || n3 === 1 ? 1 : 0;
      cum6[ci] = aNow === 1 || n6 === 1 ? 1 : 0;
    }
    if (validRows > 0) {
      map.set(cutoff, { new3, new6, cum3, cum6 });
    }
  }
  return map;
}

// =========================================================================
// PART 1 — Deterministic Robustness Experiments
// =========================================================================

export const DEFAULT_B5_ROBUSTNESS_EXPERIMENTS: readonly B5RobustnessExperimentConfig[] = [
  // 1. Sensor-source dropout (single sources & combinations)
  {
    experimentId: 'rob_dropout_drone_a',
    perturbationType: 'source_blackout',
    label: 'Source Dropout: DRONE_A Removed',
    description:
      'Removes all DRONE_A thermal packets on CAL01 while retaining DRONE_B, SAT_A, and GROUND_A.',
    seed: 5301,
    severityLevel: 0.35,
    targetScenario: 'CAL01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: { droppedSources: 'DRONE_A' },
  },
  {
    experimentId: 'rob_dropout_sat_a',
    perturbationType: 'source_blackout',
    label: 'Source Dropout: SAT_A Removed',
    description:
      'Removes all SAT_A wide-area satellite thermal packets on CAL01 while retaining drone & ground sensors.',
    seed: 5302,
    severityLevel: 0.4,
    targetScenario: 'CAL01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: { droppedSources: 'SAT_A' },
  },
  {
    experimentId: 'rob_dropout_both_drones',
    perturbationType: 'source_blackout',
    label: 'Combined Source Dropout: DRONE_A + DRONE_B Removed',
    description:
      'Removes both airborne drone thermal sources simultaneously on CAL01, leaving satellite-only thermal coverage.',
    seed: 5303,
    severityLevel: 0.75,
    targetScenario: 'CAL01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: { droppedSources: 'DRONE_A,DRONE_B' },
  },
  // 2. Observation delays
  {
    experimentId: 'rob_delay_moderate_2_4_steps',
    perturbationType: 'packet_delay_inflation',
    label: 'Observation Delays: +2 to +4 Steps (20–40 min)',
    description:
      'Inflates available_step by +2..+4 steps across 80% of CAL01 thermal and weather packets while preserving event_step and provenance.',
    seed: 5304,
    severityLevel: 0.45,
    targetScenario: 'CAL01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: { minExtraDelaySteps: 2, maxExtraDelaySteps: 4, affectedFraction: 0.8 },
  },
  {
    experimentId: 'rob_delay_severe_6_10_steps',
    perturbationType: 'packet_delay_inflation',
    label: 'Observation Delays: +6 to +10 Steps (60–100 min)',
    description:
      'Inflates available_step by +6..+10 steps across 90% of CAL01 packets, causing severe causal blackout of recent fronts.',
    seed: 5305,
    severityLevel: 0.85,
    targetScenario: 'CAL01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: { minExtraDelaySteps: 6, maxExtraDelaySteps: 10, affectedFraction: 0.9 },
  },
  // 3. Missing thermal & weather observations
  {
    experimentId: 'rob_missing_thermal_50pct',
    perturbationType: 'sensor_dropout',
    label: 'Missing Thermal Observations (50%)',
    description:
      'Marks 50% of valid CAL01 thermal packets as missing (null, never zero-coerced) while keeping provenance intact.',
    seed: 5306,
    severityLevel: 0.5,
    targetScenario: 'CAL01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: { missingRate: 0.5 },
  },
  {
    experimentId: 'rob_missing_weather_75pct',
    perturbationType: 'missing_weather_observations',
    label: 'Missing Weather Observations (75%)',
    description:
      'Marks 75% of valid CAL01 weather packets as missing (null, never zero-coerced) while keeping station provenance intact.',
    seed: 5307,
    severityLevel: 0.75,
    targetScenario: 'CAL01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: { missingRate: 0.75 },
  },
  // 4. Sensor disagreement
  {
    experimentId: 'rob_sensor_disagreement_30pct',
    perturbationType: 'sensor_disagreement',
    label: 'Inter-Sensor Thermal Disagreement (±30%)',
    description:
      'Injects opposing thermal bias (+30% on DRONE_A/GROUND_A vs -30% on SAT_A/DRONE_B) across 70% of CAL01 thermal packets.',
    seed: 5308,
    severityLevel: 0.65,
    targetScenario: 'CAL01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: {
      biasMagnitudePct: 30,
      affectedFraction: 0.7,
      positiveBiasSources: 'DRONE_A,GROUND_A',
      negativeBiasSources: 'SAT_A,DRONE_B',
    },
  },
  // 5. Extreme wind anomalies
  {
    experimentId: 'rob_extreme_wind_spikes_35pct',
    perturbationType: 'weather_speed_spike_injection',
    label: 'Extreme Wind Anomalies (35% Packets @ 95–135 m/s)',
    description:
      'Injects physically extreme 95–135 m/s wind speed anomalies into 35% of CAL01 weather packets to stress-test Stage B2 spike filtering.',
    seed: 5309,
    severityLevel: 0.7,
    targetScenario: 'CAL01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: { spikeRate: 0.35, minSpikeMs: 95, maxSpikeMs: 135 },
  },
  // 6. Reduced sensor quality
  {
    experimentId: 'rob_reduced_sensor_quality',
    perturbationType: 'reduced_sensor_quality',
    label: 'Reduced Sensor Quality (0.25x Hint + ±15% Jitter)',
    description:
      'Reduces quality_hint to 25% of original values and adds ±15% uniform thermal jitter across 85% of CAL01 thermal packets.',
    seed: 5310,
    severityLevel: 0.6,
    targetScenario: 'CAL01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: { qualityScale: 0.25, thermalJitterPct: 15, affectedFraction: 0.85 },
  },
  // Blind scenario stability check (zero blind ground-truth access)
  {
    experimentId: 'rob_blind01_dropout_drone_a',
    perturbationType: 'source_blackout',
    label: 'Blind Stability Check (BLIND01): DRONE_A Removed',
    description:
      'Evaluates probability stability, uncertainty response, and invariant preservation under DRONE_A dropout on BLIND01 without accessing blind ground truth.',
    seed: 5311,
    severityLevel: 0.35,
    targetScenario: 'BLIND01',
    cutoffSteps: DEFAULT_CAL01_CUTOFFS,
    params: { droppedSources: 'DRONE_A' },
  },
];

function computeTargetDegradation(options: {
  refProbs: readonly number[];
  pertProbs: readonly number[];
  refUnc: readonly number[];
  pertUnc: readonly number[];
  labels: readonly number[] | null;
  threshold: number;
}): B5RobustnessDegradationMetrics {
  const { refProbs, pertProbs, refUnc, pertUnc, labels, threshold } = options;
  const n = refProbs.length;
  let sumAbsShift = 0;
  let maxAbsShift = 0;
  let sumUncShift = 0;

  for (let i = 0; i < n; i++) {
    const dp = Math.abs(pertProbs[i] - refProbs[i]);
    sumAbsShift += dp;
    if (dp > maxAbsShift) maxAbsShift = dp;
    sumUncShift += pertUnc[i] - refUnc[i];
  }

  let referenceMetrics: B5BinaryForecastMetrics | null = null;
  let perturbedMetrics: B5BinaryForecastMetrics | null = null;
  let metricDelta = null;

  if (labels && labels.length === n && n > 0) {
    referenceMetrics = computeB5BinaryMetrics(refProbs, labels, threshold);
    perturbedMetrics = computeB5BinaryMetrics(pertProbs, labels, threshold);
    metricDelta = computeB5MetricDelta(perturbedMetrics, referenceMetrics);
  }

  return {
    referenceMetrics,
    perturbedMetrics,
    metricDelta,
    meanAbsoluteProbabilityShift: n > 0 ? round4(sumAbsShift / n) : 0,
    maxAbsoluteProbabilityShift: round4(maxAbsShift),
    meanUncertaintyShift: n > 0 ? round4(sumUncShift / n) : 0,
  };
}

export interface B5RobustnessSuiteOutput {
  results: B5RobustnessExperimentResult[];
  chartSeries: B5RobustnessChartSeries[];
  temporalAudits: B5TemporalCausalityAudit[];
  seedsUsed: number[];
}

/**
 * Executes controlled deterministic robustness experiments against fixed CAL01-calibrated
 * B2/B3/B4 models without mutating the original dataset or accessing blind ground truth.
 * Failed experiments are never silently discarded — they are captured with status: 'failed'.
 */
export function runB5RobustnessExperiments(options: {
  datasetService: BlackoutDatasetService;
  fusionService?: BlackoutFusionService;
  reconstructionService?: BlackoutReconstructionService;
  forecastService?: BlackoutForecastService;
  experiments?: readonly B5RobustnessExperimentConfig[];
}): B5RobustnessSuiteOutput {
  const { datasetService } = options;
  const fusionService =
    options.fusionService ?? createBlackoutFusionService(datasetService);
  const reconstructionService =
    options.reconstructionService ??
    createBlackoutReconstructionService(datasetService, fusionService);
  const forecastService =
    options.forecastService ??
    createBlackoutForecastService(datasetService, fusionService, reconstructionService);

  const models: FixedCalibratedModels = {
    reliabilityModel: fusionService.getReliabilityModel(),
    b3Parameters: reconstructionService.getCalibratedParameters(),
    b4Parameters: forecastService.getCalibratedParameters(),
  };

  const experiments = options.experiments ?? DEFAULT_B5_ROBUSTNESS_EXPERIMENTS;
  const referenceCache = new Map<string, ReplayCheckpointOutput>();
  const getReference = (scenarioId: string, cutoffStep: number): ReplayCheckpointOutput => {
    const key = `${scenarioId}::${cutoffStep}`;
    const existing = referenceCache.get(key);
    if (existing) return existing;
    const out = replayCausalForecastWithFixedModels({
      datasetService,
      models,
      scenarioId,
      cutoffStep,
    });
    referenceCache.set(key, out);
    return out;
  };

  const cal01CutoffsNeeded = new Set<number>();
  for (const exp of experiments) {
    if (exp.targetScenario === CALIBRATION_SCENARIO) {
      for (const c of exp.cutoffSteps) cal01CutoffsNeeded.add(c);
    }
  }
  const cal01TruthMap =
    cal01CutoffsNeeded.size > 0
      ? loadCal01TruthLabelsByCutoff(datasetService, Array.from(cal01CutoffsNeeded))
      : new Map();

  const results: B5RobustnessExperimentResult[] = [];
  const chartSeries: B5RobustnessChartSeries[] = [];
  const temporalAudits: B5TemporalCausalityAudit[] = [];
  const seedsUsed: number[] = [];

  for (const config of experiments) {
    seedsUsed.push(config.seed);
    try {
      const scenarioCheckpoints = new Set(
        datasetService
          .getCheckpoints(config.targetScenario)
          .map((c) => c.cutoff_step)
          .filter((s): s is number => s !== null)
      );
      const activeCutoffs = config.cutoffSteps.filter((c) => scenarioCheckpoints.has(c));
      if (activeCutoffs.length === 0) {
        throw new Error(
          `No valid checkpoints found for scenario "${config.targetScenario}" in cutoffs [${config.cutoffSteps.join(', ')}].`
        );
      }

      const perturbedOutcome = createPerturbedDatasetBundle(datasetService.dataset, config);
      const perturbedService = createBlackoutDatasetService(perturbedOutcome.bundle);

      const refNew3: number[] = [];
      const pertNew3: number[] = [];
      const refNew6: number[] = [];
      const pertNew6: number[] = [];
      const refCum3: number[] = [];
      const pertCum3: number[] = [];
      const refCum6: number[] = [];
      const pertCum6: number[] = [];
      const refUnc3: number[] = [];
      const pertUnc3: number[] = [];
      const refUnc6: number[] = [];
      const pertUnc6: number[] = [];

      const isCal01 = config.targetScenario === CALIBRATION_SCENARIO;
      const new3Labels: number[] = [];
      const new6Labels: number[] = [];
      const cum3Labels: number[] = [];
      const cum6Labels: number[] = [];

      const invariantChecks: B5ProbabilityInvariantCheck[] = [];
      let temporalCausalityPreserved = true;
      let refExp30Sum = 0;
      let pertExp30Sum = 0;
      let refExp60Sum = 0;
      let pertExp60Sum = 0;

      for (const cutoff of activeCutoffs) {
        const refOut = getReference(config.targetScenario, cutoff);
        const pertOut = replayCausalForecastWithFixedModels({
          datasetService: perturbedService,
          models,
          scenarioId: config.targetScenario,
          cutoffStep: cutoff,
        });

        temporalAudits.push(pertOut.temporalAudit);
        temporalCausalityPreserved =
          temporalCausalityPreserved && pertOut.temporalAudit.verifiedNoLeakage;
        invariantChecks.push(pertOut.invariants);

        const truth = isCal01 ? cal01TruthMap.get(cutoff) : undefined;
        for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
          const rc = refOut.cells[i];
          const pc = pertOut.cells[i];
          refNew3.push(rc.newlyAffectedProbability30m);
          pertNew3.push(pc.newlyAffectedProbability30m);
          refNew6.push(rc.newlyAffectedProbability60m);
          pertNew6.push(pc.newlyAffectedProbability60m);
          refCum3.push(rc.expectedAffectedProbability30m);
          pertCum3.push(pc.expectedAffectedProbability30m);
          refCum6.push(rc.expectedAffectedProbability60m);
          pertCum6.push(pc.expectedAffectedProbability60m);
          refUnc3.push(rc.uncertainty30m);
          pertUnc3.push(pc.uncertainty30m);
          refUnc6.push(rc.uncertainty60m);
          pertUnc6.push(pc.uncertainty60m);

          refExp30Sum += rc.newlyAffectedProbability30m;
          pertExp30Sum += pc.newlyAffectedProbability30m;
          refExp60Sum += rc.newlyAffectedProbability60m;
          pertExp60Sum += pc.newlyAffectedProbability60m;

          if (truth) {
            new3Labels.push(truth.new3[i]);
            new6Labels.push(truth.new6[i]);
            cum3Labels.push(truth.cum3[i]);
            cum6Labels.push(truth.cum6[i]);
          }
        }
      }

      const nCells = refNew6.length;
      const mergedInvariants = mergeInvariantChecks(invariantChecks);

      const degNew3 = computeTargetDegradation({
        refProbs: refNew3,
        pertProbs: pertNew3,
        refUnc: refUnc3,
        pertUnc: pertUnc3,
        labels: isCal01 && new3Labels.length === nCells ? new3Labels : null,
        threshold: models.b4Parameters.newAffected30Threshold,
      });
      const degNew6 = computeTargetDegradation({
        refProbs: refNew6,
        pertProbs: pertNew6,
        refUnc: refUnc6,
        pertUnc: pertUnc6,
        labels: isCal01 && new6Labels.length === nCells ? new6Labels : null,
        threshold: models.b4Parameters.newAffected60Threshold,
      });
      const degCum3 = computeTargetDegradation({
        refProbs: refCum3,
        pertProbs: pertCum3,
        refUnc: refUnc3,
        pertUnc: pertUnc3,
        labels: isCal01 && cum3Labels.length === nCells ? cum3Labels : null,
        threshold: 0.5,
      });
      const degCum6 = computeTargetDegradation({
        refProbs: refCum6,
        pertProbs: pertCum6,
        refUnc: refUnc6,
        pertUnc: pertUnc6,
        labels: isCal01 && cum6Labels.length === nCells ? cum6Labels : null,
        threshold: 0.5,
      });

      const cal01TargetDegradation: Partial<
        Record<B5EvaluationTargetKey, B5RobustnessDegradationMetrics>
      > = isCal01
        ? {
            new_affected_30m: degNew3,
            new_affected_60m: degNew6,
            cumulative_affected_30m: degCum3,
            cumulative_affected_60m: degCum6,
          }
        : {};

      const expShift30PerCheckpoint = round4(
        (pertExp30Sum - refExp30Sum) / Math.max(1, activeCutoffs.length)
      );
      const expShift60PerCheckpoint = round4(
        (pertExp60Sum - refExp60Sum) / Math.max(1, activeCutoffs.length)
      );

      const result: B5RobustnessExperimentResult = {
        config,
        status: 'completed',
        errorMessage: null,
        sampleSizeCells: nCells,
        affectedThermalPacketCount: perturbedOutcome.affectedThermalPacketCount,
        affectedWeatherPacketCount: perturbedOutcome.affectedWeatherPacketCount,
        provenancePreserved: perturbedOutcome.provenancePreserved,
        originalDatasetMutated: false,
        blindGroundTruthAccessed: false,
        temporalCausalityPreserved,
        invariants: mergedInvariants,
        cal01TargetDegradation,
        stabilitySummary: {
          meanProbShift30m: degNew3.meanAbsoluteProbabilityShift,
          meanProbShift60m: degNew6.meanAbsoluteProbabilityShift,
          meanUncertaintyShift30m: degNew3.meanUncertaintyShift,
          meanUncertaintyShift60m: degNew6.meanUncertaintyShift,
          expectedExpansionShift30m: expShift30PerCheckpoint,
          expectedExpansionShift60m: expShift60PerCheckpoint,
        },
      };

      results.push(result);
      chartSeries.push({
        experimentId: config.experimentId,
        perturbationType: config.perturbationType,
        label: config.label,
        targetScenario: config.targetScenario,
        severityLevel: config.severityLevel,
        meanProbShift30m: result.stabilitySummary.meanProbShift30m,
        meanProbShift60m: result.stabilitySummary.meanProbShift60m,
        meanUncertaintyShift60m: result.stabilitySummary.meanUncertaintyShift60m,
        cal01New60BrierDelta: degNew6.metricDelta?.brierDelta ?? null,
        allInvariantsPreserved: mergedInvariants.allInvariantsPreserved,
      });
    } catch (err) {
      // Never silently discard failed experiments — record explicit failure metadata
      const message = err instanceof Error ? err.message : String(err);
      results.push({
        config,
        status: 'failed',
        errorMessage: message,
        sampleSizeCells: 0,
        affectedThermalPacketCount: 0,
        affectedWeatherPacketCount: 0,
        provenancePreserved: true,
        originalDatasetMutated: false,
        blindGroundTruthAccessed: false,
        temporalCausalityPreserved: false,
        invariants: {
          totalCellsChecked: 0,
          boundsPreserved: false,
          monotonicNewAffectedPreserved: false,
          alreadyAffectedCapPreserved: false,
          burningWithinAffectedPreserved: false,
          horizonUncertaintyMonotonicPreserved: false,
          allInvariantsPreserved: false,
          violationCount: 1,
        },
        cal01TargetDegradation: {},
        stabilitySummary: {
          meanProbShift30m: 0,
          meanProbShift60m: 0,
          meanUncertaintyShift30m: 0,
          meanUncertaintyShift60m: 0,
          expectedExpansionShift30m: 0,
          expectedExpansionShift60m: 0,
        },
      });
    }
  }

  return {
    results,
    chartSeries,
    temporalAudits,
    seedsUsed,
  };
}

// =========================================================================
// PART 2 — Uncertainty Quality Analysis (Strictly Out-of-Fold on CAL01)
// =========================================================================

function computeObservedSliceMetrics(options: {
  sliceName: string;
  uncertainties: readonly number[];
  probs: readonly number[];
  labels: readonly number[];
  threshold: number;
}): B5UncertaintySliceMetrics {
  const { sliceName, uncertainties, probs, labels, threshold } = options;
  const n = probs.length;
  if (n === 0) {
    return {
      sliceName,
      cellCount: 0,
      meanUncertainty: 0,
      meanConfidence: 1,
      meanAbsError: null,
      brierScore: null,
      errorRate: null,
      meanPredictedProbability: null,
      empiricalRate: null,
      expectedCalibrationError: null,
    };
  }
  let uSum = 0;
  let aeSum = 0;
  let brierSum = 0;
  let misclass = 0;
  let pSum = 0;
  let ySum = 0;
  for (let i = 0; i < n; i++) {
    const u = clamp(uncertainties[i], 0, 1);
    const p = clamp(probs[i], 0, 1);
    const y = labels[i] > 0 ? 1 : 0;
    uSum += u;
    pSum += p;
    ySum += y;
    aeSum += Math.abs(p - y);
    brierSum += (p - y) * (p - y);
    if ((p >= threshold ? 1 : 0) !== y) misclass++;
  }
  const meanU = uSum / n;
  const cal = computeB5CalibrationDiagnostics(probs, labels, 10);
  return {
    sliceName,
    cellCount: n,
    meanUncertainty: round4(meanU),
    meanConfidence: round4(clamp(1 - meanU, 0, 1)),
    meanAbsError: round4(aeSum / n),
    brierScore: round4(brierSum / n),
    errorRate: round4(misclass / n),
    meanPredictedProbability: round4(pSum / n),
    empiricalRate: round4(ySum / n),
    expectedCalibrationError: cal.expectedCalibrationError,
  };
}

/**
 * Evaluates Stage B4 uncertainty quality strictly out-of-fold (checkpoint-separated LOCO-CV)
 * on CAL01 for 30-minute and 60-minute newly affected forecasts separately, plus blind-scenario
 * uncertainty snapshots (BLIND01 & BLIND02) without accessing any blind ground truth.
 */
export function runB5UncertaintyQualityAnalysis(options: {
  datasetService: BlackoutDatasetService;
  fusionService?: BlackoutFusionService;
  reconstructionService?: BlackoutReconstructionService;
  forecastService?: BlackoutForecastService;
}): {
  report: B5UncertaintyAnalysisReport;
  temporalAudits: B5TemporalCausalityAudit[];
} {
  const { datasetService } = options;
  const calScenario = assertCal01OnlyValidation(CALIBRATION_SCENARIO);

  const fusionService =
    options.fusionService ?? createBlackoutFusionService(datasetService);
  const reconstructionService =
    options.reconstructionService ??
    createBlackoutReconstructionService(datasetService, fusionService);
  const forecastService =
    options.forecastService ??
    createBlackoutForecastService(datasetService, fusionService, reconstructionService);

  const calCheckpoints = datasetService
    .getCheckpoints(calScenario)
    .filter((c) => c.cutoff_step !== null)
    .sort((a, b) => a.cutoff_step! - b.cutoff_step!);

  const truthByCutoff = new Map<number, CalibrationTruthRecord[]>();
  for (const cp of calCheckpoints) {
    const rows = datasetService.getCalibrationTruth(calScenario, cp.cutoff_step!);
    if (rows.length > 0) truthByCutoff.set(cp.cutoff_step!, rows);
  }

  interface FoldData {
    cutoffStep: number;
    b3Bundle: ReconstructedCheckpointBundle;
    observedMask: Uint8Array;
    new3Labels: Uint8Array;
    new6Labels: Uint8Array;
  }

  const folds: FoldData[] = [];
  const temporalAudits: B5TemporalCausalityAudit[] = [];

  for (const cp of calCheckpoints) {
    const cutoff = cp.cutoff_step!;
    const rows = truthByCutoff.get(cutoff);
    if (!rows || rows.length === 0) continue;

    const b3Bundle = reconstructionService.reconstructCheckpoint(calScenario, cutoff);
    const audit: B5TemporalCausalityAudit = {
      enforcedRule: b3Bundle.temporalIntegrity.enforcedRule,
      scenarioId: b3Bundle.scenarioId,
      cutoffStep: b3Bundle.cutoffStep,
      excludedLateThermalCount: b3Bundle.temporalIntegrity.excludedLateThermalCount,
      excludedLateWeatherCount: b3Bundle.temporalIntegrity.excludedLateWeatherCount,
      maxIncludedAvailableStep: b3Bundle.temporalIntegrity.maxIncludedAvailableStep,
      verifiedNoLeakage: b3Bundle.temporalIntegrity.verifiedNoLeakage,
    };
    assertTemporalCausality(audit);
    temporalAudits.push(audit);

    const observedMask = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
      observedMask[i] = b3Bundle.cells[i].observationStatus === 'directly_observed' ? 1 : 0;
    }

    const new3Labels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const new6Labels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    let validRows = 0;
    for (const r of rows) {
      if (!r.valid || !r.cellCoord) continue;
      validRows++;
      const ci = r.cellCoord.index;
      new3Labels[ci] = r.new_affected_3 === 1 ? 1 : 0;
      new6Labels[ci] = r.new_affected_6 === 1 ? 1 : 0;
    }
    if (validRows > 0) {
      folds.push({ cutoffStep: cutoff, b3Bundle, observedMask, new3Labels, new6Labels });
    }
  }

  if (folds.length < 2) {
    throw new Error(
      `Stage B5.3 uncertainty analysis requires at least 2 CAL01 checkpoints with ground truth, found ${folds.length}.`
    );
  }

  const b4Params = forecastService.getCalibratedParameters();
  const b3BurnThreshold = clamp(
    reconstructionService.getCalibratedParameters().burningThreshold,
    0.16,
    0.3
  );

  // Collect strictly out-of-fold Stage B4 predictions & uncertainties on CAL01
  const unc30All: number[] = [];
  const prob30All: number[] = [];
  const label30All: number[] = [];
  const unc60All: number[] = [];
  const prob60All: number[] = [];
  const label60All: number[] = [];

  const obsUnc30: number[] = [];
  const obsProb30: number[] = [];
  const obsLabel30: number[] = [];
  const infUnc30: number[] = [];
  const infProb30: number[] = [];
  const infLabel30: number[] = [];

  const obsUnc60: number[] = [];
  const obsProb60: number[] = [];
  const obsLabel60: number[] = [];
  const infUnc60: number[] = [];
  const infProb60: number[] = [];
  const infLabel60: number[] = [];

  let monotonicGrowthCount = 0;

  for (let holdIdx = 0; holdIdx < folds.length; holdIdx++) {
    const held = folds[holdIdx];
    const trainFolds = folds.filter((_, idx) => idx !== holdIdx);
    const trainCutoffs = trainFolds.map((f) => f.cutoffStep);

    const trainTruthMap = new Map<number, CalibrationTruthRecord[]>();
    for (const tf of trainFolds) {
      const r = truthByCutoff.get(tf.cutoffStep);
      if (r) trainTruthMap.set(tf.cutoffStep, r);
    }
    const foldSurvival: EmpiricalBurnSurvivalCurve =
      estimateCal01BurnSurvivalCurve(trainTruthMap);

    const trainFeatures: Float64Array[] = [];
    for (const tf of trainFolds) {
      const prop = propagateForwardWildfirePhysics({
        cells: tf.b3Bundle.cells,
        weather: tf.b3Bundle.weatherAtCutoff,
        cutoffStep: tf.cutoffStep,
        survivalCurve: foldSurvival,
        horizonSteps: EXPECTED_FORECAST_HORIZON_2_STEPS,
      });
      trainFeatures.push(extractB4ForecastFeatures(tf.b3Bundle, prop).features);
    }

    const foldParams: B4CalibratedParameters = {
      version: `${B4_MODEL_VERSION}_b53_unc_hold_${held.cutoffStep}`,
      calibrationScenario: CALIBRATION_SCENARIO,
      newAffected30Model: fitB4LogisticModel({
        featureBlocks: trainFeatures,
        labelBlocks: trainFolds.map((f) => f.new3Labels),
        trainingCheckpoints: trainCutoffs,
      }),
      newAffected60Model: fitB4LogisticModel({
        featureBlocks: trainFeatures,
        labelBlocks: trainFolds.map((f) => f.new6Labels),
        trainingCheckpoints: trainCutoffs,
      }),
      newAffected30Threshold: b4Params.newAffected30Threshold,
      newAffected60Threshold: b4Params.newAffected60Threshold,
      burning30Threshold: b3BurnThreshold,
      burning60Threshold: b3BurnThreshold,
      survivalCurve: foldSurvival,
    };

    const fc = forecastCellsFromCalibratedModel({
      b3Bundle: held.b3Bundle,
      parameters: foldParams,
    });

    for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
      const c = fc.cells[i];
      const u30 = c.uncertainty30m;
      const u60 = c.uncertainty60m;
      const p30 = c.newlyAffectedProbability30m;
      const p60 = c.newlyAffectedProbability60m;
      const y30 = held.new3Labels[i];
      const y60 = held.new6Labels[i];

      unc30All.push(u30);
      prob30All.push(p30);
      label30All.push(y30);
      unc60All.push(u60);
      prob60All.push(p60);
      label60All.push(y60);

      if (u60 >= u30 - 1e-6) monotonicGrowthCount++;

      if (held.observedMask[i] === 1) {
        obsUnc30.push(u30);
        obsProb30.push(p30);
        obsLabel30.push(y30);
        obsUnc60.push(u60);
        obsProb60.push(p60);
        obsLabel60.push(y60);
      } else {
        infUnc30.push(u30);
        infProb30.push(p30);
        infLabel30.push(y30);
        infUnc60.push(u60);
        infProb60.push(p60);
        infLabel60.push(y60);
      }
    }
  }

  const totalN = Math.max(1, unc30All.length);
  const meanU30 = unc30All.reduce((s, v) => s + v, 0) / totalN;
  const meanU60 = unc60All.reduce((s, v) => s + v, 0) / totalN;

  const corr30 = computeUncertaintyErrorAnalysis(
    'new_affected_30m',
    unc30All,
    prob30All,
    label30All,
    b4Params.newAffected30Threshold
  );
  const corr60 = computeUncertaintyErrorAnalysis(
    'new_affected_60m',
    unc60All,
    prob60All,
    label60All,
    b4Params.newAffected60Threshold
  );

  // Blind scenario uncertainty snapshots (strictly no blind ground truth access)
  const blindUncertaintySnapshots: B5BlindUncertaintySnapshot[] = [];
  for (const blindId of BLIND_SCENARIOS) {
    const cps = datasetService
      .getCheckpoints(blindId)
      .filter((c) => c.cutoff_step !== null)
      .sort((a, b) => a.cutoff_step! - b.cutoff_step!);

    for (const cp of cps) {
      const fc = forecastService.forecastCheckpoint(blindId, cp.cutoff_step!);
      const audit: B5TemporalCausalityAudit = {
        enforcedRule: fc.temporalIntegrity.enforcedRule,
        scenarioId: fc.scenarioId,
        cutoffStep: fc.cutoffStep,
        excludedLateThermalCount: fc.temporalIntegrity.excludedLateThermalCount,
        excludedLateWeatherCount: fc.temporalIntegrity.excludedLateWeatherCount,
        maxIncludedAvailableStep: fc.temporalIntegrity.maxIncludedAvailableStep,
        verifiedNoLeakage: fc.temporalIntegrity.verifiedNoLeakage,
      };
      assertTemporalCausality(audit);
      temporalAudits.push(audit);

      let u30Sum = 0;
      let u60Sum = 0;
      let obsU60Sum = 0;
      let obsCount = 0;
      let infU60Sum = 0;
      let infCount = 0;
      let monoCount = 0;

      for (const c of fc.cells) {
        u30Sum += c.uncertainty30m;
        u60Sum += c.uncertainty60m;
        if (c.uncertainty60m >= c.uncertainty30m - 1e-6) monoCount++;
        if (c.currentObservationStatus === 'directly_observed') {
          obsU60Sum += c.uncertainty60m;
          obsCount++;
        } else {
          infU60Sum += c.uncertainty60m;
          infCount++;
        }
      }

      const n = Math.max(1, fc.cells.length);
      blindUncertaintySnapshots.push({
        scenarioId: blindId,
        cutoffStep: cp.cutoff_step!,
        meanUncertainty30m: round4(u30Sum / n),
        meanUncertainty60m: round4(u60Sum / n),
        observedMeanUncertainty60m: obsCount > 0 ? round4(obsU60Sum / obsCount) : 0,
        inferredMeanUncertainty60m: infCount > 0 ? round4(infU60Sum / infCount) : 0,
        monotonicGrowthFraction: round4(monoCount / n),
      });
    }
  }

  return {
    report: {
      calibrationScenario: CALIBRATION_SCENARIO,
      observedVsInferred30m: {
        directlyObserved: computeObservedSliceMetrics({
          sliceName: 'directly_observed_30m',
          uncertainties: obsUnc30,
          probs: obsProb30,
          labels: obsLabel30,
          threshold: b4Params.newAffected30Threshold,
        }),
        spatiallyInferred: computeObservedSliceMetrics({
          sliceName: 'spatially_inferred_30m',
          uncertainties: infUnc30,
          probs: infProb30,
          labels: infLabel30,
          threshold: b4Params.newAffected30Threshold,
        }),
      },
      observedVsInferred60m: {
        directlyObserved: computeObservedSliceMetrics({
          sliceName: 'directly_observed_60m',
          uncertainties: obsUnc60,
          probs: obsProb60,
          labels: obsLabel60,
          threshold: b4Params.newAffected60Threshold,
        }),
        spatiallyInferred: computeObservedSliceMetrics({
          sliceName: 'spatially_inferred_60m',
          uncertainties: infUnc60,
          probs: infProb60,
          labels: infLabel60,
          threshold: b4Params.newAffected60Threshold,
        }),
      },
      horizonUncertaintyGrowth: {
        meanUncertainty30m: round4(meanU30),
        meanUncertainty60m: round4(meanU60),
        meanGrowthDelta: round4(meanU60 - meanU30),
        monotonicGrowthFraction: round4(monotonicGrowthCount / totalN),
      },
      errorCalibrationByTarget: [corr30, corr60],
      blindUncertaintySnapshots,
    },
    temporalAudits,
  };
}

// =========================================================================
// PART 3 — Environmental Sensitivity Sweeps (4 Physical Factors)
// =========================================================================

const SENSITIVITY_ACCURACY_CAVEAT =
  'Physically consistent sensitivity to synthetic weather sweeps confirms mechanistic responsiveness of the propagation and probability layers; it does NOT establish independent-event predictive accuracy.';

function transformWeatherPacketsForSensitivity(
  original: BlackoutDatasetBundle,
  scenarioId: B5ScenarioId,
  transform: (pkt: WeatherPacketRecord) => WeatherPacketRecord
): BlackoutDatasetBundle {
  return {
    ...original,
    weatherPackets: original.weatherPackets.map((pkt) =>
      pkt.scenario_id === scenarioId ? transform(pkt) : pkt
    ),
  };
}

function summarizeSensitivityPoint(options: {
  factorValue: number;
  label: string;
  out: ReplayCheckpointOutput;
  refCells: readonly CellForecastEstimate[];
  cal01Truth: { new3: Uint8Array; new6: Uint8Array } | null;
  b4Params: B4CalibratedParameters;
}): B5SensitivityPoint {
  const { factorValue, label, out, refCells, cal01Truth, b4Params } = options;

  let physExp30 = 0;
  let physExp60 = 0;
  let calExp30 = 0;
  let calExp60 = 0;
  let calBurn30 = 0;
  let calBurn60 = 0;
  let unc60Sum = 0;
  let absShift60Sum = 0;

  const probs30 = new Array<number>(BLACKOUT_TOTAL_CELLS);
  const probs60 = new Array<number>(BLACKOUT_TOTAL_CELLS);

  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    const c = out.cells[i];
    physExp30 += out.physicsPropagation.physicsNewAffected3[i];
    physExp60 += out.physicsPropagation.physicsNewAffected6[i];
    calExp30 += c.newlyAffectedProbability30m;
    calExp60 += c.newlyAffectedProbability60m;
    calBurn30 += c.burningProbability30m;
    calBurn60 += c.burningProbability60m;
    unc60Sum += c.uncertainty60m;
    absShift60Sum += Math.abs(c.newlyAffectedProbability60m - refCells[i].newlyAffectedProbability60m);
    probs30[i] = c.newlyAffectedProbability30m;
    probs60[i] = c.newlyAffectedProbability60m;
  }

  let cal01New30Brier: number | null = null;
  let cal01New60Brier: number | null = null;
  let cal01New30F1: number | null = null;
  let cal01New60F1: number | null = null;
  let cal01New60LogLoss: number | null = null;
  let cal01New60Ece: number | null = null;

  if (cal01Truth) {
    const m30 = computeB5BinaryMetrics(
      probs30,
      Array.from(cal01Truth.new3),
      b4Params.newAffected30Threshold
    );
    const m60 = computeB5BinaryMetrics(
      probs60,
      Array.from(cal01Truth.new6),
      b4Params.newAffected60Threshold
    );
    cal01New30Brier = m30.brierScore;
    cal01New60Brier = m60.brierScore;
    cal01New30F1 = m30.f1Score;
    cal01New60F1 = m60.f1Score;
    cal01New60LogLoss = m60.logLoss;
    cal01New60Ece = m60.expectedCalibrationError;
  }

  return {
    factorValue,
    label,
    physicsExpectedNew30mCells: round4(physExp30),
    physicsExpectedNew60mCells: round4(physExp60),
    atmosphericSpreadIndex: out.physicsPropagation.weather.atmosphericSpreadIndex,
    dominantSpreadBearingDeg: out.physicsPropagation.weather.spreadBearingDeg,
    expectedNewlyAffected30mCells: round4(calExp30),
    expectedNewlyAffected60mCells: round4(calExp60),
    expectedBurning30mCells: round4(calBurn30),
    expectedBurning60mCells: round4(calBurn60),
    meanAbsProbShift60m: round4(absShift60Sum / BLACKOUT_TOTAL_CELLS),
    meanUncertainty60m: round4(unc60Sum / BLACKOUT_TOTAL_CELLS),
    cal01New30Brier,
    cal01New60Brier,
    cal01New30F1,
    cal01New60F1,
    cal01New60LogLoss,
    cal01New60Ece,
  };
}

function rangeOf(values: readonly number[]): number {
  if (values.length === 0) return 0;
  let min = values[0];
  let max = values[0];
  for (const v of values) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  return round4(max - min);
}

/**
 * Runs deterministic environmental sensitivity sweeps across all four atmospheric factors:
 * 1. Wind direction offset (deg)
 * 2. Wind speed multiplier
 * 3. Humidity offset (% points)
 * 4. Missing weather variables (0..4 variables removed)
 * Plus a BLIND01 wind-speed sensitivity check with strictly null CAL01 accuracy fields.
 *
 * Explicitly separates physical propagation response, calibrated probability response,
 * and CAL01 predictive accuracy.
 */
export function runB5EnvironmentalSensitivityAnalysis(options: {
  datasetService: BlackoutDatasetService;
  fusionService?: BlackoutFusionService;
  reconstructionService?: BlackoutReconstructionService;
  forecastService?: BlackoutForecastService;
  cutoffStep?: number;
}): {
  sweeps: B5SensitivitySweepResult[];
  temporalAudits: B5TemporalCausalityAudit[];
  seedsUsed: number[];
} {
  const { datasetService } = options;
  const fusionService =
    options.fusionService ?? createBlackoutFusionService(datasetService);
  const reconstructionService =
    options.reconstructionService ??
    createBlackoutReconstructionService(datasetService, fusionService);
  const forecastService =
    options.forecastService ??
    createBlackoutForecastService(datasetService, fusionService, reconstructionService);

  const models: FixedCalibratedModels = {
    reliabilityModel: fusionService.getReliabilityModel(),
    b3Parameters: reconstructionService.getCalibratedParameters(),
    b4Parameters: forecastService.getCalibratedParameters(),
  };

  const calCps = datasetService
    .getCheckpoints(CALIBRATION_SCENARIO)
    .map((c) => c.cutoff_step)
    .filter((s): s is number => s !== null)
    .sort((a, b) => a - b);
  const cutoffStep =
    options.cutoffStep ??
    (calCps.includes(SENSITIVITY_DEFAULT_CUTOFF)
      ? SENSITIVITY_DEFAULT_CUTOFF
      : calCps[Math.floor(calCps.length / 2)]);

  const cal01TruthMap = loadCal01TruthLabelsByCutoff(datasetService, [cutoffStep]);
  const cal01Truth = cal01TruthMap.get(cutoffStep) ?? null;

  const refCal01 = replayCausalForecastWithFixedModels({
    datasetService,
    models,
    scenarioId: CALIBRATION_SCENARIO,
    cutoffStep,
  });

  const sweeps: B5SensitivitySweepResult[] = [];
  const temporalAudits: B5TemporalCausalityAudit[] = [refCal01.temporalAudit];
  const seedsUsed = [5401, 5402, 5403, 5404, 5405];

  // Sweep 1: Wind Direction Offset (-90, -45, 0, +45, +90 deg)
  {
    const offsets = [-90, -45, 0, 45, 90];
    const points: B5SensitivityPoint[] = [];
    for (const deg of offsets) {
      const perturbed = transformWeatherPacketsForSensitivity(
        datasetService.dataset,
        CALIBRATION_SCENARIO,
        (pkt) => {
          if (
            pkt.normalizedWindFromDeg === null ||
            pkt.windDirectionInvalid ||
            pkt.windDirectionSentinel
          ) {
            return pkt;
          }
          const shifted = round4(normalizeDeg(pkt.normalizedWindFromDeg + deg));
          return { ...pkt, wind_from_deg: shifted, normalizedWindFromDeg: shifted };
        }
      );
      const out = replayCausalForecastWithFixedModels({
        datasetService: createBlackoutDatasetService(perturbed),
        models,
        scenarioId: CALIBRATION_SCENARIO,
        cutoffStep,
      });
      temporalAudits.push(out.temporalAudit);
      points.push(
        summarizeSensitivityPoint({
          factorValue: deg,
          label: deg === 0 ? '0° (Observed)' : `${deg > 0 ? '+' : ''}${deg}°`,
          out,
          refCells: refCal01.cells,
          cal01Truth,
          b4Params: models.b4Parameters,
        })
      );
    }

    const maxShift = Math.max(...points.map((p) => p.meanAbsProbShift60m ?? 0));
    const bearings = new Set(points.map((p) => p.dominantSpreadBearingDeg));
    sweeps.push({
      sweepId: 'sens_cal01_wind_direction',
      factor: 'wind_direction_offset_deg',
      label: 'Wind Direction Sensitivity (CAL01)',
      description:
        'Rotates observed causal wind_from_deg by -90°..+90° on CAL01 to test directional fire-spread steering and spatial redistribution.',
      scenarioId: CALIBRATION_SCENARIO,
      cutoffStep,
      seed: 5401,
      originalDatasetMutated: false,
      blindGroundTruthAccessed: false,
      points,
      physicsResponseRangeNew60mCells: rangeOf(
        points.map((p) => p.physicsExpectedNew60mCells ?? 0)
      ),
      responseRangeNew60mCells: rangeOf(points.map((p) => p.expectedNewlyAffected60mCells)),
      physicallyConsistentResponse: bearings.size >= 3 && maxShift > 0.0005,
      accuracyCaveat: SENSITIVITY_ACCURACY_CAVEAT,
    });
  }

  // Sweep 2: Wind Speed Multiplier (0.5x, 0.75x, 1.0x, 1.5x, 2.0x)
  {
    const multipliers = [0.5, 0.75, 1.0, 1.5, 2.0];
    const points: B5SensitivityPoint[] = [];
    for (const mult of multipliers) {
      const perturbed = transformWeatherPacketsForSensitivity(
        datasetService.dataset,
        CALIBRATION_SCENARIO,
        (pkt) => {
          if (pkt.normalizedWindSpeedMs === null || pkt.isMissingMeasurement) return pkt;
          // Keep synthetic scaling below the 30 m/s spike-rejection threshold so speed scaling tests physics
          const scaled = round4(clamp(pkt.normalizedWindSpeedMs * mult, 0.5, 28));
          return {
            ...pkt,
            wind_speed: scaled,
            normalizedWindSpeedMs: scaled,
            normalizedWindSpeedUnit: 'm/s',
          };
        }
      );
      const out = replayCausalForecastWithFixedModels({
        datasetService: createBlackoutDatasetService(perturbed),
        models,
        scenarioId: CALIBRATION_SCENARIO,
        cutoffStep,
      });
      temporalAudits.push(out.temporalAudit);
      points.push(
        summarizeSensitivityPoint({
          factorValue: mult,
          label: `${mult.toFixed(2)}x Wind Speed`,
          out,
          refCells: refCal01.cells,
          cal01Truth,
          b4Params: models.b4Parameters,
        })
      );
    }

    const firstPhys = points[0]?.physicsExpectedNew60mCells ?? 0;
    const lastPhys = points[points.length - 1]?.physicsExpectedNew60mCells ?? 0;
    const firstAtmo = points[0]?.atmosphericSpreadIndex ?? 0;
    const lastAtmo = points[points.length - 1]?.atmosphericSpreadIndex ?? 0;

    sweeps.push({
      sweepId: 'sens_cal01_wind_speed',
      factor: 'wind_speed_multiplier',
      label: 'Wind Speed Sensitivity (CAL01)',
      description:
        'Scales observed causal wind speed by 0.5x..2.0x on CAL01 to compare physical spread acceleration vs calibrated forecast response and CAL01 accuracy.',
      scenarioId: CALIBRATION_SCENARIO,
      cutoffStep,
      seed: 5402,
      originalDatasetMutated: false,
      blindGroundTruthAccessed: false,
      points,
      physicsResponseRangeNew60mCells: rangeOf(
        points.map((p) => p.physicsExpectedNew60mCells ?? 0)
      ),
      responseRangeNew60mCells: rangeOf(points.map((p) => p.expectedNewlyAffected60mCells)),
      physicallyConsistentResponse: lastPhys > firstPhys && lastAtmo > firstAtmo,
      accuracyCaveat: SENSITIVITY_ACCURACY_CAVEAT,
    });
  }

  // Sweep 3: Humidity Offset (-25%, -12%, 0%, +15%, +30%)
  {
    const offsets = [-25, -12, 0, 15, 30];
    const points: B5SensitivityPoint[] = [];
    for (const deltaPct of offsets) {
      const perturbed = transformWeatherPacketsForSensitivity(
        datasetService.dataset,
        CALIBRATION_SCENARIO,
        (pkt) => {
          if (pkt.humidity_pct === null || pkt.isMissingMeasurement) return pkt;
          const shifted = round4(clamp(pkt.humidity_pct + deltaPct, 5, 98));
          return { ...pkt, humidity_pct: shifted };
        }
      );
      const out = replayCausalForecastWithFixedModels({
        datasetService: createBlackoutDatasetService(perturbed),
        models,
        scenarioId: CALIBRATION_SCENARIO,
        cutoffStep,
      });
      temporalAudits.push(out.temporalAudit);
      points.push(
        summarizeSensitivityPoint({
          factorValue: deltaPct,
          label: deltaPct === 0 ? '0% (Observed)' : `${deltaPct > 0 ? '+' : ''}${deltaPct}% RH`,
          out,
          refCells: refCal01.cells,
          cal01Truth,
          b4Params: models.b4Parameters,
        })
      );
    }

    const dryPhys = points[0]?.physicsExpectedNew60mCells ?? 0;
    const humidPhys = points[points.length - 1]?.physicsExpectedNew60mCells ?? 0;
    const dryAtmo = points[0]?.atmosphericSpreadIndex ?? 0;
    const humidAtmo = points[points.length - 1]?.atmosphericSpreadIndex ?? 0;

    sweeps.push({
      sweepId: 'sens_cal01_humidity',
      factor: 'humidity_offset_pct',
      label: 'Relative Humidity Sensitivity (CAL01)',
      description:
        'Shifts observed causal relative humidity by -25%..+30% percentage points on CAL01 to test moisture-damping physics vs calibrated spread response.',
      scenarioId: CALIBRATION_SCENARIO,
      cutoffStep,
      seed: 5403,
      originalDatasetMutated: false,
      blindGroundTruthAccessed: false,
      points,
      physicsResponseRangeNew60mCells: rangeOf(
        points.map((p) => p.physicsExpectedNew60mCells ?? 0)
      ),
      responseRangeNew60mCells: rangeOf(points.map((p) => p.expectedNewlyAffected60mCells)),
      physicallyConsistentResponse: dryPhys > humidPhys && dryAtmo > humidAtmo,
      accuracyCaveat: SENSITIVITY_ACCURACY_CAVEAT,
    });
  }

  // Sweep 4: Missing Weather Information (0..4 weather variables removed)
  {
    const levels = [
      { level: 0, label: '0 Missing (Complete Weather)' },
      { level: 1, label: '1 Missing (No Humidity)' },
      { level: 2, label: '2 Missing (No Humidity/Temp)' },
      { level: 3, label: '3 Missing (No Humidity/Temp/WindDir)' },
      { level: 4, label: '4 Missing (Complete Weather Blackout)' },
    ];
    const points: B5SensitivityPoint[] = [];
    for (const item of levels) {
      const perturbed = transformWeatherPacketsForSensitivity(
        datasetService.dataset,
        CALIBRATION_SCENARIO,
        (pkt) => {
          if (item.level === 0) return pkt;
          return {
            ...pkt,
            humidity_pct: item.level >= 1 ? null : pkt.humidity_pct,
            temp_c: item.level >= 2 ? null : pkt.temp_c,
            wind_from_deg: item.level >= 3 ? null : pkt.wind_from_deg,
            normalizedWindFromDeg: item.level >= 3 ? null : pkt.normalizedWindFromDeg,
            wind_from_deg_raw: item.level >= 3 ? '' : pkt.wind_from_deg_raw,
            wind_speed: item.level >= 4 ? null : pkt.wind_speed,
            normalizedWindSpeedMs: item.level >= 4 ? null : pkt.normalizedWindSpeedMs,
            wind_speed_raw: item.level >= 4 ? '' : pkt.wind_speed_raw,
            isMissingMeasurement: item.level >= 4 ? true : pkt.isMissingMeasurement,
          };
        }
      );
      const out = replayCausalForecastWithFixedModels({
        datasetService: createBlackoutDatasetService(perturbed),
        models,
        scenarioId: CALIBRATION_SCENARIO,
        cutoffStep,
      });
      temporalAudits.push(out.temporalAudit);
      points.push(
        summarizeSensitivityPoint({
          factorValue: item.level,
          label: item.label,
          out,
          refCells: refCal01.cells,
          cal01Truth,
          b4Params: models.b4Parameters,
        })
      );
    }

    const completeUnc = points[0]?.meanUncertainty60m ?? 0;
    const blackoutUnc = points[points.length - 1]?.meanUncertainty60m ?? 0;
    sweeps.push({
      sweepId: 'sens_cal01_missing_weather',
      factor: 'missing_weather_variables',
      label: 'Missing Weather Information Sensitivity (CAL01)',
      description:
        'Progressively removes 0 to 4 atmospheric variables (humidity, temperature, wind direction, wind speed) on CAL01 while preserving station provenance.',
      scenarioId: CALIBRATION_SCENARIO,
      cutoffStep,
      seed: 5404,
      originalDatasetMutated: false,
      blindGroundTruthAccessed: false,
      points,
      physicsResponseRangeNew60mCells: rangeOf(
        points.map((p) => p.physicsExpectedNew60mCells ?? 0)
      ),
      responseRangeNew60mCells: rangeOf(points.map((p) => p.expectedNewlyAffected60mCells)),
      physicallyConsistentResponse: blackoutUnc > completeUnc,
      accuracyCaveat: SENSITIVITY_ACCURACY_CAVEAT,
    });
  }

  // Sweep 5: Blind Scenario Wind-Speed Sensitivity Check (BLIND01 — zero blind truth access)
  const blindScenario = datasetService.getScenario('BLIND01');
  if (blindScenario) {
    const blindCps = datasetService
      .getCheckpoints('BLIND01')
      .map((c) => c.cutoff_step)
      .filter((s): s is number => s !== null)
      .sort((a, b) => a - b);
    const blindCutoff = blindCps.includes(cutoffStep)
      ? cutoffStep
      : blindCps[Math.floor(blindCps.length / 2)];

    if (blindCutoff !== undefined) {
      const refBlind = replayCausalForecastWithFixedModels({
        datasetService,
        models,
        scenarioId: 'BLIND01',
        cutoffStep: blindCutoff,
      });
      temporalAudits.push(refBlind.temporalAudit);

      const multipliers = [0.5, 1.0, 1.8];
      const points: B5SensitivityPoint[] = [];
      for (const mult of multipliers) {
        const perturbed = transformWeatherPacketsForSensitivity(
          datasetService.dataset,
          'BLIND01',
          (pkt) => {
            if (pkt.normalizedWindSpeedMs === null || pkt.isMissingMeasurement) return pkt;
            const scaled = round4(clamp(pkt.normalizedWindSpeedMs * mult, 0.5, 28));
            return {
              ...pkt,
              wind_speed: scaled,
              normalizedWindSpeedMs: scaled,
              normalizedWindSpeedUnit: 'm/s',
            };
          }
        );
        const out = replayCausalForecastWithFixedModels({
          datasetService: createBlackoutDatasetService(perturbed),
          models,
          scenarioId: 'BLIND01',
          cutoffStep: blindCutoff,
        });
        temporalAudits.push(out.temporalAudit);
        points.push(
          summarizeSensitivityPoint({
            factorValue: mult,
            label: `${mult.toFixed(1)}x Wind Speed`,
            out,
            refCells: refBlind.cells,
            cal01Truth: null, // Strictly null on blind scenarios
            b4Params: models.b4Parameters,
          })
        );
      }

      const firstPhys = points[0]?.physicsExpectedNew60mCells ?? 0;
      const lastPhys = points[points.length - 1]?.physicsExpectedNew60mCells ?? 0;
      sweeps.push({
        sweepId: 'sens_blind01_wind_speed',
        factor: 'wind_speed_multiplier',
        label: 'Wind Speed Sensitivity (BLIND01 — Unsupervised)',
        description:
          'Verifies physical and calibrated spread responsiveness to wind-speed scaling on BLIND01 without accessing blind ground truth.',
        scenarioId: 'BLIND01',
        cutoffStep: blindCutoff,
        seed: 5405,
        originalDatasetMutated: false,
        blindGroundTruthAccessed: false,
        points,
        physicsResponseRangeNew60mCells: rangeOf(
          points.map((p) => p.physicsExpectedNew60mCells ?? 0)
        ),
        responseRangeNew60mCells: rangeOf(points.map((p) => p.expectedNewlyAffected60mCells)),
        physicallyConsistentResponse: lastPhys > firstPhys,
        accuracyCaveat:
          'BLIND01 ground truth is strictly excluded; cal01* accuracy fields remain null by contract.',
      });
    }
  }

  return {
    sweeps,
    temporalAudits,
    seedsUsed,
  };
}

// =========================================================================
// PART 4 — Unified Stage B5.3 Coordinator & Visualization-Ready Summary
// =========================================================================

export interface B5Stage3ExperimentsOutput {
  version: string;
  generatedOffline: true;
  deterministic: true;
  isolationAudit: B5IsolationAudit;
  temporalAudits: B5TemporalCausalityAudit[];
  robustnessResults: B5RobustnessExperimentResult[];
  robustnessSeries: B5RobustnessChartSeries[];
  uncertaintyAnalysis: B5UncertaintyAnalysisReport;
  sensitivityResults: B5SensitivitySweepResult[];
  visualizationData: {
    robustnessSeries: B5RobustnessChartSeries[];
    uncertaintyErrorQuartiles: B5UncertaintyAnalysisReport['errorCalibrationByTarget'];
    sensitivityCurves: B5SensitivitySweepResult[];
    blindUncertaintySnapshots: B5BlindUncertaintySnapshot[];
  };
  limitations: string[];
}

export function runB5Stage3Experiments(options: {
  datasetService: BlackoutDatasetService;
  fusionService?: BlackoutFusionService;
  reconstructionService?: BlackoutReconstructionService;
  forecastService?: BlackoutForecastService;
  experiments?: readonly B5RobustnessExperimentConfig[];
  sensitivityCutoffStep?: number;
}): B5Stage3ExperimentsOutput {
  const { datasetService } = options;
  const fusionService =
    options.fusionService ?? createBlackoutFusionService(datasetService);
  const reconstructionService =
    options.reconstructionService ??
    createBlackoutReconstructionService(datasetService, fusionService);
  const forecastService =
    options.forecastService ??
    createBlackoutForecastService(datasetService, fusionService, reconstructionService);

  const robustness = runB5RobustnessExperiments({
    datasetService,
    fusionService,
    reconstructionService,
    forecastService,
    experiments: options.experiments,
  });

  const uncertainty = runB5UncertaintyQualityAnalysis({
    datasetService,
    fusionService,
    reconstructionService,
    forecastService,
  });

  const sensitivity = runB5EnvironmentalSensitivityAnalysis({
    datasetService,
    fusionService,
    reconstructionService,
    forecastService,
    cutoffStep: options.sensitivityCutoffStep,
  });

  const temporalAudits = [
    ...robustness.temporalAudits,
    ...uncertainty.temporalAudits,
    ...sensitivity.temporalAudits,
  ];
  const deterministicSeeds = [...robustness.seedsUsed, ...sensitivity.seedsUsed];

  const blindAuditedSet = new Set<string>();
  for (const snap of uncertainty.report.blindUncertaintySnapshots) {
    blindAuditedSet.add(snap.scenarioId);
  }
  for (const r of robustness.results) {
    if (r.config.targetScenario !== CALIBRATION_SCENARIO) {
      blindAuditedSet.add(r.config.targetScenario);
    }
  }
  for (const s of sensitivity.sweeps) {
    if (s.scenarioId !== CALIBRATION_SCENARIO) {
      blindAuditedSet.add(s.scenarioId);
    }
  }

  const isolationAudit: B5IsolationAudit = {
    calibrationScenario: CALIBRATION_SCENARIO,
    evaluatedTruthScenarios: [CALIBRATION_SCENARIO],
    blindScenariosAudited: Array.from(blindAuditedSet).sort(),
    blindGroundTruthAccessed: false,
    originalDatasetMutated: false,
    deterministicSeeds,
    verifiedIsolated: temporalAudits.every((a) => a.verifiedNoLeakage),
  };

  const limitations = [
    'All ground-truth accuracy metrics in Stage B5.3 are derived strictly from the single CAL01 wildfire realization (5 temporally correlated checkpoints); results do not establish independent-event generalization.',
    'Robustness and environmental sensitivity experiments apply deterministic synthetic perturbations to cloned observation bundles against fixed CAL01-calibrated Stage B2/B3/B4 parameters, isolating inference-time resilience rather than real-world multi-fire failure rates.',
    'Physically consistent sensitivity to synthetic wind, humidity, and missing-weather sweeps demonstrates mechanistic responsiveness of the physics and probability layers, not predictive accuracy on unseen fire regimes.',
    'Spatially inferred (unobserved) cells are explicitly separated from directly observed cells and missing observations are never treated as confirmed unaffected.',
    'BLIND01 and BLIND02 ground truth were never accessed, evaluated, or used for tuning anywhere in Stage B5.3.',
  ];

  return {
    version: `${B5_EVALUATION_VERSION}_stage53`,
    generatedOffline: true,
    deterministic: true,
    isolationAudit,
    temporalAudits,
    robustnessResults: robustness.results,
    robustnessSeries: robustness.chartSeries,
    uncertaintyAnalysis: uncertainty.report,
    sensitivityResults: sensitivity.sweeps,
    visualizationData: {
      robustnessSeries: robustness.chartSeries,
      uncertaintyErrorQuartiles: uncertainty.report.errorCalibrationByTarget,
      sensitivityCurves: sensitivity.sweeps,
      blindUncertaintySnapshots: uncertainty.report.blindUncertaintySnapshots,
    },
    limitations,
  };
}
