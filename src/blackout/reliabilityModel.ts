import { getEligibleObservations } from './ingestion.ts';
import type {
  BlackoutDatasetBundle,
  CalibrationTruthRecord,
  ThermalPacketRecord,
} from './types.ts';
import type {
  SensorReliabilityModel,
  SourceReliabilityComponents,
  SourceReliabilityProfile,
  SourceSampleStats,
  SourceTruthAgreementStats,
} from './b2Types.ts';

const CALIBRATION_SCENARIO_ID = 'CAL01' as const;
const RECENT_TRUTH_WINDOW_STEPS = 2; // evaluate recent observations within 2 steps of CAL01 cutoffs
const THERMAL_FIRE_THRESHOLD_PCT = 45; // midpoint diagnostic threshold separating cool vs active fire
const LATENCY_DECAY_TAU_STEPS = 12;
const DEFAULT_UNKNOWN_SOURCE_RELIABILITY = 0.45;

export const RELIABILITY_COMPONENT_WEIGHTS = {
  dataIntegrity: 0.20,
  completeness: 0.10,
  timelinessAndDedup: 0.10,
  empiricalTruthAgreement: 0.45,
  interSensorConsensus: 0.15,
} as const;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function parseQualityHint(raw: string): number | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  const n = Number(trimmed);
  if (!Number.isFinite(n)) return null;
  return clamp(n, 0, 1);
}

/**
 * Estimates source-specific reliability profiles STRICTLY using CAL01 observations
 * and CAL01 calibration truth. Never touches BLIND01 or BLIND02 observations or truth.
 *
 * Methodology:
 * 1. Deduplicate CAL01 thermal packets by (scenario_id, packet_id) so retransmissions
 *    are counted in duplicateRate without inflating valid/invalid sample counts.
 * 2. Quantify five orthogonal source reliability dimensions on CAL01:
 *    - Data Integrity (0.20): 1 - invalidRate (penalizes -999 sentinels & out-of-range artifacts).
 *    - Measurement Completeness (0.10): 1 - missingRate (penalizes blank dropouts).
 *    - Timeliness & Deduplication (0.10): (1 - duplicateRate) * exp(-meanLatency / 12).
 *    - Empirical Truth Agreement (0.45): balanced accuracy & burning-vs-cool separation
 *      evaluated strictly on eligible CAL01 checkpoint packets (available_step <= cutoff_step,
 *      cutoff_step - event_step <= 2) against CAL01 calibration_truth.csv.
 *    - Inter-Sensor Consensus (0.15): pairwise agreement with other sensors observing the
 *      exact same (cell_id, event_step) in CAL01: 1 - clamp(meanAbsDiff / 50, 0, 1).
 * 3. Inspect quality_hint distributions on valid vs invalid packets to verify it is NOT
 *    a calibrated probability (on real CAL01, invalid -999 packets carry nearly identical
 *    quality_hint values to valid packets).
 */
export interface CalibrationRestrictionOptions {
  /** Optional explicit whitelist of CAL01 cutoff_step values permitted for calibration. */
  allowedCalibrationCutoffs?: readonly number[];
  /** Optional maximum available_step permitted when aggregating CAL01 packet telemetry/consensus stats. */
  maxTelemetryAvailableStep?: number;
}

export function estimateSensorReliabilityFromCal01(
  dataset: BlackoutDatasetBundle,
  restrictions?: CalibrationRestrictionOptions
): SensorReliabilityModel {
  const calScenario = dataset.scenarios.find((s) => s.scenario_id === CALIBRATION_SCENARIO_ID);
  if (!calScenario) {
    throw new Error(
      `Cannot calibrate B2 sensor reliability model: required scenario "${CALIBRATION_SCENARIO_ID}" not found in scenario_catalog.csv.`
    );
  }

  const allowedCutoffSet = restrictions?.allowedCalibrationCutoffs
    ? new Set(restrictions.allowedCalibrationCutoffs)
    : null;
  const maxAvailStep =
    typeof restrictions?.maxTelemetryAvailableStep === 'number' &&
    Number.isFinite(restrictions.maxTelemetryAvailableStep)
      ? restrictions.maxTelemetryAvailableStep
      : null;

  // Strictly isolate CAL01 packets and CAL01 truth (NEVER access BLIND01 / BLIND02)
  // When maxTelemetryAvailableStep is supplied, exclude future/unavailable packets from sample & consensus stats.
  const calThermal = dataset.thermalPackets.filter((p) => {
    if (p.scenario_id !== CALIBRATION_SCENARIO_ID) return false;
    if (maxAvailStep !== null) {
      if (p.hasTemporalError || p.available_step === null || p.available_step > maxAvailStep) {
        return false;
      }
    }
    return true;
  });
  const calCheckpoints = dataset.checkpoints
    .filter(
      (c) =>
        c.scenario_id === CALIBRATION_SCENARIO_ID &&
        c.cutoff_step !== null &&
        (allowedCutoffSet === null || allowedCutoffSet.has(c.cutoff_step))
    )
    .sort((a, b) => a.cutoff_step! - b.cutoff_step!);
  const calTruth = dataset.calibrationTruth.filter(
    (t) =>
      t.scenario_id === CALIBRATION_SCENARIO_ID &&
      t.valid &&
      t.cutoff_step !== null &&
      (allowedCutoffSet === null || allowedCutoffSet.has(t.cutoff_step))
  );

  // Build CAL01 truth lookup: `${cutoff_step}::${cell_id}` -> CalibrationTruthRecord
  const truthLookup = new Map<string, CalibrationTruthRecord>();
  for (const t of calTruth) {
    truthLookup.set(`${t.cutoff_step}::${t.cell_id}`, t);
  }

  // Determine canonical sensor source list from sensor_sources.csv + any observed CAL01 source_id
  const sourceTypeById = new Map<string, string>();
  for (const src of dataset.sensorSources) {
    if (src.source_id) {
      sourceTypeById.set(src.source_id, src.sensor_type || 'unknown');
    }
  }
  for (const p of calThermal) {
    if (p.source_id && !sourceTypeById.has(p.source_id)) {
      sourceTypeById.set(p.source_id, 'unknown');
    }
  }

  // 1. Sample-level telemetry stats per source on CAL01 (with packet_id deduplication)
  interface RawAccum {
    rawPacketCount: number;
    uniquePacketCount: number;
    duplicatePacketCount: number;
    validPacketCount: number;
    invalidPacketCount: number;
    missingMeasurementCount: number;
    delayedPacketCount: number;
    sumLatency: number;
    latencyCount: number;
    maxLatency: number;
    sumHintValid: number;
    hintValidCount: number;
    sumHintInvalid: number;
    hintInvalidCount: number;
  }

  const sampleAccums = new Map<string, RawAccum>();
  const ensureSample = (sourceId: string): RawAccum => {
    let acc = sampleAccums.get(sourceId);
    if (!acc) {
      acc = {
        rawPacketCount: 0,
        uniquePacketCount: 0,
        duplicatePacketCount: 0,
        validPacketCount: 0,
        invalidPacketCount: 0,
        missingMeasurementCount: 0,
        delayedPacketCount: 0,
        sumLatency: 0,
        latencyCount: 0,
        maxLatency: 0,
        sumHintValid: 0,
        hintValidCount: 0,
        sumHintInvalid: 0,
        hintInvalidCount: 0,
      };
      sampleAccums.set(sourceId, acc);
    }
    return acc;
  };

  for (const sourceId of sourceTypeById.keys()) {
    ensureSample(sourceId);
  }

  const seenCalPacketIds = new Set<string>();
  const uniqueValidCalPackets: ThermalPacketRecord[] = [];

  for (const p of calThermal) {
    if (!p.source_id) continue;
    const acc = ensureSample(p.source_id);
    acc.rawPacketCount++;

    const dedupeKey = p.packet_id ? `${p.scenario_id}::${p.packet_id}` : `row::${p.row}`;
    if (seenCalPacketIds.has(dedupeKey)) {
      acc.duplicatePacketCount++;
      continue;
    }
    seenCalPacketIds.add(dedupeKey);
    acc.uniquePacketCount++;

    if (p.isMissingMeasurement) acc.missingMeasurementCount++;
    if (p.valid) acc.validPacketCount++;
    else acc.invalidPacketCount++;

    if (p.isDelayed) acc.delayedPacketCount++;
    if (p.latencySteps !== null && p.latencySteps >= 0) {
      acc.sumLatency += p.latencySteps;
      acc.latencyCount++;
      if (p.latencySteps > acc.maxLatency) acc.maxLatency = p.latencySteps;
    }

    const hint = parseQualityHint(p.quality_hint);
    if (hint !== null) {
      if (p.valid && !p.isMissingMeasurement) {
        acc.sumHintValid += hint;
        acc.hintValidCount++;
      } else if (!p.valid) {
        acc.sumHintInvalid += hint;
        acc.hintInvalidCount++;
      }
    }

    if (p.valid && !p.isMissingMeasurement && p.normalizedThermalPct !== null && p.event_step !== null) {
      uniqueValidCalPackets.push(p);
    }
  }

  // 2. Empirical truth agreement strictly on eligible CAL01 checkpoint packets
  interface TruthAccum {
    recentWindowMatchedCount: number;
    burningSampleCount: number;
    affectedNotBurningSampleCount: number;
    coolSampleCount: number;
    sumBurning: number;
    sumAffectedOnly: number;
    sumCool: number;
    fpCount: number;
    fnCount: number;
    consensusPairs: number;
    consensusAbsDiffSum: number;
    consensusConflictsGt25: number;
  }

  const truthAccums = new Map<string, TruthAccum>();
  const ensureTruth = (sourceId: string): TruthAccum => {
    let acc = truthAccums.get(sourceId);
    if (!acc) {
      acc = {
        recentWindowMatchedCount: 0,
        burningSampleCount: 0,
        affectedNotBurningSampleCount: 0,
        coolSampleCount: 0,
        sumBurning: 0,
        sumAffectedOnly: 0,
        sumCool: 0,
        fpCount: 0,
        fnCount: 0,
        consensusPairs: 0,
        consensusAbsDiffSum: 0,
        consensusConflictsGt25: 0,
      };
      truthAccums.set(sourceId, acc);
    }
    return acc;
  };
  for (const sourceId of sourceTypeById.keys()) {
    ensureTruth(sourceId);
  }

  for (const cp of calCheckpoints) {
    const cutoff = cp.cutoff_step!;
    // Strictly enforce available_step <= cutoff_step
    const elig = getEligibleObservations(dataset, CALIBRATION_SCENARIO_ID, cutoff);
    const seenAtCutoff = new Set<string>();

    for (const p of elig.thermalPackets) {
      const dk = p.packet_id || `row::${p.row}`;
      if (seenAtCutoff.has(dk)) continue;
      seenAtCutoff.add(dk);

      if (
        !p.valid ||
        p.isMissingMeasurement ||
        p.normalizedThermalPct === null ||
        p.event_step === null
      ) {
        continue;
      }

      const age = cutoff - p.event_step;
      if (age < 0 || age > RECENT_TRUTH_WINDOW_STEPS) continue;

      const truth = truthLookup.get(`${cutoff}::${p.cell_id}`);
      if (!truth) continue;

      const acc = ensureTruth(p.source_id);
      acc.recentWindowMatchedCount++;
      const v = p.normalizedThermalPct;

      if (truth.burning_now === 1) {
        acc.burningSampleCount++;
        acc.sumBurning += v;
        if (v < THERMAL_FIRE_THRESHOLD_PCT) acc.fnCount++;
      } else if (truth.affected_now === 1) {
        acc.affectedNotBurningSampleCount++;
        acc.sumAffectedOnly += v;
      } else {
        acc.coolSampleCount++;
        acc.sumCool += v;
        if (v >= THERMAL_FIRE_THRESHOLD_PCT) acc.fpCount++;
      }
    }
  }

  // 3. Inter-sensor consensus on same (cell_id, event_step) within CAL01
  const cellStepGroups = new Map<string, ThermalPacketRecord[]>();
  for (const p of uniqueValidCalPackets) {
    const key = `${p.cell_id}@${p.event_step}`;
    const arr = cellStepGroups.get(key);
    if (arr) arr.push(p);
    else cellStepGroups.set(key, [p]);
  }

  for (const group of cellStepGroups.values()) {
    if (group.length < 2) continue;
    for (let i = 0; i < group.length; i++) {
      for (let j = i + 1; j < group.length; j++) {
        const a = group[i];
        const b = group[j];
        if (a.source_id === b.source_id) continue;
        const diff = Math.abs(a.normalizedThermalPct! - b.normalizedThermalPct!);
        for (const sid of [a.source_id, b.source_id]) {
          const acc = ensureTruth(sid);
          acc.consensusPairs++;
          acc.consensusAbsDiffSum += diff;
          if (diff >= 25) acc.consensusConflictsGt25++;
        }
      }
    }
  }

  // 4. Assemble per-source reliability profiles deterministically
  const sources: Record<string, SourceReliabilityProfile> = {};
  const sortedSourceIds = [...sourceTypeById.keys()].sort();

  for (const sourceId of sortedSourceIds) {
    const s = ensureSample(sourceId);
    const t = ensureTruth(sourceId);
    const denom = Math.max(1, s.uniquePacketCount);

    const duplicateRate = s.rawPacketCount > 0 ? s.duplicatePacketCount / s.rawPacketCount : 0;
    const invalidRate = s.uniquePacketCount > 0 ? s.invalidPacketCount / denom : 0;
    const missingRate = s.uniquePacketCount > 0 ? s.missingMeasurementCount / denom : 0;
    const delayedRate = s.uniquePacketCount > 0 ? s.delayedPacketCount / denom : 0;
    const meanLatencySteps = s.latencyCount > 0 ? s.sumLatency / s.latencyCount : 0;
    const meanQualityHintValid =
      s.hintValidCount > 0 ? s.sumHintValid / s.hintValidCount : null;
    const meanQualityHintInvalid =
      s.hintInvalidCount > 0 ? s.sumHintInvalid / s.hintInvalidCount : null;

    const sampleStats: SourceSampleStats = {
      rawPacketCount: s.rawPacketCount,
      uniquePacketCount: s.uniquePacketCount,
      duplicatePacketCount: s.duplicatePacketCount,
      validPacketCount: s.validPacketCount,
      invalidPacketCount: s.invalidPacketCount,
      missingMeasurementCount: s.missingMeasurementCount,
      delayedPacketCount: s.delayedPacketCount,
      duplicateRate: round4(duplicateRate),
      invalidRate: round4(invalidRate),
      missingRate: round4(missingRate),
      delayedRate: round4(delayedRate),
      meanLatencySteps: round4(meanLatencySteps),
      maxLatencySteps: s.maxLatency,
      meanQualityHintValid: meanQualityHintValid !== null ? round4(meanQualityHintValid) : null,
      meanQualityHintInvalid:
        meanQualityHintInvalid !== null ? round4(meanQualityHintInvalid) : null,
    };

    const meanBurning =
      t.burningSampleCount > 0 ? t.sumBurning / t.burningSampleCount : null;
    const meanAffectedOnly =
      t.affectedNotBurningSampleCount > 0
        ? t.sumAffectedOnly / t.affectedNotBurningSampleCount
        : null;
    const meanCool = t.coolSampleCount > 0 ? t.sumCool / t.coolSampleCount : null;
    const fpRate = t.coolSampleCount > 0 ? t.fpCount / t.coolSampleCount : null;
    const fnRate = t.burningSampleCount > 0 ? t.fnCount / t.burningSampleCount : null;
    const separationPct =
      meanBurning !== null && meanCool !== null ? meanBurning - meanCool : null;
    const consensusMeanAbsDiff =
      t.consensusPairs > 0 ? t.consensusAbsDiffSum / t.consensusPairs : null;
    const consensusConflictRate =
      t.consensusPairs > 0 ? t.consensusConflictsGt25 / t.consensusPairs : null;

    const truthAgreement: SourceTruthAgreementStats = {
      recentWindowMatchedCount: t.recentWindowMatchedCount,
      burningSampleCount: t.burningSampleCount,
      affectedNotBurningSampleCount: t.affectedNotBurningSampleCount,
      coolSampleCount: t.coolSampleCount,
      meanThermalWhenBurningPct: meanBurning !== null ? round4(meanBurning) : null,
      meanThermalWhenAffectedOnlyPct:
        meanAffectedOnly !== null ? round4(meanAffectedOnly) : null,
      meanThermalWhenCoolPct: meanCool !== null ? round4(meanCool) : null,
      falsePositiveRate: fpRate !== null ? round4(fpRate) : null,
      falseNegativeRate: fnRate !== null ? round4(fnRate) : null,
      separationPct: separationPct !== null ? round4(separationPct) : null,
      consensusPairCount: t.consensusPairs,
      consensusMeanAbsDiffPct:
        consensusMeanAbsDiff !== null ? round4(consensusMeanAbsDiff) : null,
      consensusConflictRateGt25:
        consensusConflictRate !== null ? round4(consensusConflictRate) : null,
    };

    // Component scores in [0, 1]
    const dataIntegrityScore = s.uniquePacketCount > 0 ? clamp(1 - invalidRate, 0, 1) : 0.5;
    const completenessScore = s.uniquePacketCount > 0 ? clamp(1 - missingRate, 0, 1) : 0.5;
    const timelinessAndDedupScore =
      s.uniquePacketCount > 0
        ? clamp(
            (1 - duplicateRate) * Math.exp(-meanLatencySteps / LATENCY_DECAY_TAU_STEPS),
            0,
            1
          )
        : 0.5;

    let empiricalTruthAgreementScore = 0.5;
    if (fpRate !== null && fnRate !== null && separationPct !== null) {
      // Penalize false positives slightly more heavily to reduce phantom fire alarms
      const balancedAccuracy = clamp(1 - (0.55 * fpRate + 0.45 * fnRate), 0, 1);
      const separationScore = clamp(separationPct / 65, 0, 1);
      empiricalTruthAgreementScore = clamp(
        0.70 * balancedAccuracy + 0.30 * separationScore,
        0,
        1
      );
    } else if (fpRate !== null) {
      empiricalTruthAgreementScore = clamp(1 - fpRate, 0, 1);
    } else if (fnRate !== null) {
      empiricalTruthAgreementScore = clamp(1 - fnRate, 0, 1);
    }

    const interSensorConsensusScore =
      consensusMeanAbsDiff !== null
        ? clamp(1 - consensusMeanAbsDiff / 50, 0, 1)
        : 0.5;

    const components: SourceReliabilityComponents = {
      dataIntegrityScore: round4(dataIntegrityScore),
      completenessScore: round4(completenessScore),
      timelinessAndDedupScore: round4(timelinessAndDedupScore),
      empiricalTruthAgreementScore: round4(empiricalTruthAgreementScore),
      interSensorConsensusScore: round4(interSensorConsensusScore),
    };

    const rawComposite =
      RELIABILITY_COMPONENT_WEIGHTS.dataIntegrity * dataIntegrityScore +
      RELIABILITY_COMPONENT_WEIGHTS.completeness * completenessScore +
      RELIABILITY_COMPONENT_WEIGHTS.timelinessAndDedup * timelinessAndDedupScore +
      RELIABILITY_COMPONENT_WEIGHTS.empiricalTruthAgreement * empiricalTruthAgreementScore +
      RELIABILITY_COMPONENT_WEIGHTS.interSensorConsensus * interSensorConsensusScore;

    // Shrink gently toward prior (0.5) if very few CAL01 samples exist (e.g. tiny unit fixtures)
    const sampleTrust = clamp(s.uniquePacketCount / 20, 0.25, 1.0);
    const reliabilityScore = round4(
      clamp(sampleTrust * rawComposite + (1 - sampleTrust) * 0.5, 0.15, 0.98)
    );

    const validVsInvalidHintGap =
      meanQualityHintValid !== null && meanQualityHintInvalid !== null
        ? round4(meanQualityHintValid - meanQualityHintInvalid)
        : null;

    sources[sourceId] = {
      sourceId,
      sensorType: sourceTypeById.get(sourceId) ?? 'unknown',
      calibrationScenario: CALIBRATION_SCENARIO_ID,
      sampleStats,
      truthAgreement,
      components,
      reliabilityScore,
      qualityHintIsCalibratedProbability: false,
      qualityHintDiagnostics: {
        validVsInvalidHintGap,
        note:
          validVsInvalidHintGap !== null && Math.abs(validVsInvalidHintGap) < 0.1
            ? `Invalid packets carry nearly identical quality_hint (gap=${validVsInvalidHintGap}); quality_hint is uncalibrated and used only as a bounded soft modifier.`
            : 'quality_hint is treated strictly as an uncalibrated advisory signal, never as a calibrated probability.',
      },
    };
  }

  return {
    calibrationScenario: CALIBRATION_SCENARIO_ID,
    calibratedCutoffs: calCheckpoints.map((c) => c.cutoff_step!),
    sources,
    defaultUnknownSourceReliability: DEFAULT_UNKNOWN_SOURCE_RELIABILITY,
    weights: { ...RELIABILITY_COMPONENT_WEIGHTS },
    methodology: [
      'Reliability is calibrated strictly on CAL01 observations and CAL01 calibration_truth.csv; BLIND01 and BLIND02 observations and ground truth are never accessed.',
      'Duplicate packet IDs are deduplicated per (scenario_id, packet_id) prior to scoring so retransmissions do not bias validity or truth-agreement metrics.',
      'Composite reliability = 0.20*DataIntegrity + 0.10*Completeness + 0.10*TimelinessAndDedup + 0.45*EmpiricalTruthAgreement + 0.15*InterSensorConsensus, clamped to [0.15, 0.98].',
      'Empirical truth agreement evaluates eligible CAL01 packets (available_step <= cutoff_step, cutoff_step - event_step <= 2) against burning_now and affected_now.',
      'Packet quality_hint is separated from source reliability and never treated as a calibrated probability.',
    ],
    datasetProvenance: {
      datasetName: dataset.provenance.datasetName,
      dataOrigin: dataset.provenance.dataOrigin,
      sourceDirectory: dataset.provenance.sourceDirectory,
      fileHashes: { ...dataset.provenance.fileHashes },
    },
  };
}
