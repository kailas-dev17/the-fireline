import type { ThermalPacketRecord, WeatherPacketRecord } from './types.ts';
import type {
  AssessedThermalPacket,
  AssessedWeatherPacketMeta,
  PacketRejectionReason,
  SensorReliabilityModel,
} from './b2Types.ts';

export const THERMAL_AGE_TAU_STEPS = 8; // 80 minutes decay scale for cell thermal state
export const WEATHER_AGE_TAU_STEPS = 6; // 60 minutes decay scale for evolving weather state
export const LATENCY_TAU_STEPS = 12; // 120 minutes mild penalty scale for transmission delay
export const WEATHER_WIND_SPIKE_HARD_FLOOR_MS = 30; // physical wildfire wind speed threshold before robust MAD check
export const WEATHER_WIND_SPIKE_MAD_Z = 4.5;

const SENTINEL_VALUES = new Set([-999, -9999, 999, 9999]);

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function isSentinelValue(v: number | null): boolean {
  return v !== null && SENTINEL_VALUES.has(v);
}

/**
 * Evaluates temporal freshness in (0, 1] using BOTH event_step (physical staleness relative
 * to cutoff_step) and arrival latency (available_step - event_step).
 *
 *   f(age, latency) = exp(-age / tauAge) * (0.85 + 0.15 * exp(-latency / tauLatency))
 *
 * Returns 0 if temporal fields are missing or impossible (age < 0 or latency < 0).
 */
export function computeTemporalFreshness(
  eventStep: number | null,
  availableStep: number | null,
  cutoffStep: number,
  tauAgeSteps: number
): {
  eventAgeSteps: number | null;
  arrivalLatencySteps: number | null;
  freshness: number;
} {
  if (eventStep === null || availableStep === null) {
    return { eventAgeSteps: null, arrivalLatencySteps: null, freshness: 0 };
  }
  const eventAgeSteps = cutoffStep - eventStep;
  const arrivalLatencySteps = availableStep - eventStep;
  if (eventAgeSteps < 0 || arrivalLatencySteps < 0 || availableStep > cutoffStep) {
    return { eventAgeSteps, arrivalLatencySteps, freshness: 0 };
  }
  const ageDecay = Math.exp(-eventAgeSteps / tauAgeSteps);
  const latencyFactor = 0.85 + 0.15 * Math.exp(-arrivalLatencySteps / LATENCY_TAU_STEPS);
  return {
    eventAgeSteps,
    arrivalLatencySteps,
    freshness: clamp(ageDecay * latencyFactor, 0, 1),
  };
}

/**
 * Parses quality_hint strictly as an uncalibrated advisory signal in [0, 1].
 * Maps it to a bounded conservative packet-quality modifier in [0.65, 1.00]
 * so it NEVER acts as a calibrated probability and cannot override source reliability
 * or reject a valid observation solely due to a low hint.
 */
export function computeThermalPacketQualityScore(rawQualityHint: string): {
  rawHint: number | null;
  packetQualityScore: number;
} {
  const trimmed = rawQualityHint.trim();
  if (!trimmed) {
    return { rawHint: null, packetQualityScore: 0.8 };
  }
  const n = Number(trimmed);
  if (!Number.isFinite(n)) {
    return { rawHint: null, packetQualityScore: 0.8 };
  }
  const clampedHint = clamp(n, 0, 1);
  return {
    rawHint: clampedHint,
    packetQualityScore: 0.65 + 0.35 * clampedHint,
  };
}

/**
 * Assesses all eligible thermal packets for a single (scenarioId, cutoffStep).
 * - Preserves original ThermalPacketRecord references without mutating them.
 * - Deduplicates strictly by (scenario_id, packet_id) so duplicate transmissions are
 *   counted once and never double-weighted.
 * - Flags missing measurements (without zero-coercion), sentinels (-999), and out-of-range
 *   thermal readings (< 0% or > 100%).
 * - Separates source reliability (from CAL01 model) from individual packet quality and freshness.
 */
export function assessEligibleThermalPackets(
  eligiblePackets: readonly ThermalPacketRecord[],
  cutoffStep: number,
  reliabilityModel: SensorReliabilityModel
): AssessedThermalPacket[] {
  const seenPacketIds = new Set<string>();
  const assessed: AssessedThermalPacket[] = [];

  for (const pkt of eligiblePackets) {
    const reasons: PacketRejectionReason[] = [];
    let isDuplicateExcluded = false;
    let isMissing = false;
    let isExtremeOrInvalid = false;

    // 1. Deduplication within eligible checkpoint window
    const dedupeKey = pkt.packet_id ? `${pkt.scenario_id}::${pkt.packet_id}` : '';
    if (dedupeKey) {
      if (seenPacketIds.has(dedupeKey)) {
        isDuplicateExcluded = true;
        reasons.push('duplicate_packet_id');
      } else {
        seenPacketIds.add(dedupeKey);
      }
    }

    // 2. Temporal & spatial structural checks
    const temporal = computeTemporalFreshness(
      pkt.event_step,
      pkt.available_step,
      cutoffStep,
      THERMAL_AGE_TAU_STEPS
    );
    if (
      pkt.hasTemporalError ||
      pkt.event_step === null ||
      pkt.available_step === null ||
      pkt.available_step > cutoffStep ||
      (temporal.eventAgeSteps !== null && temporal.eventAgeSteps < 0) ||
      (temporal.arrivalLatencySteps !== null && temporal.arrivalLatencySteps < 0)
    ) {
      reasons.push('invalid_temporal');
    }

    if (!pkt.cellCoord) {
      reasons.push('invalid_cell_or_coord');
    }

    // 3. Measurement missingness vs sentinel / out-of-range checks (NEVER coerce missing to 0)
    if (pkt.isMissingMeasurement || pkt.thermal_value === null) {
      isMissing = true;
      reasons.push('missing_measurement');
    } else if (isSentinelValue(pkt.thermal_value)) {
      isExtremeOrInvalid = true;
      reasons.push('sentinel_value');
    } else if (
      pkt.normalizedThermalPct === null ||
      pkt.normalizedThermalPct < 0 ||
      pkt.normalizedThermalPct > 100
    ) {
      isExtremeOrInvalid = true;
      reasons.push('invalid_value_range');
    } else if (!pkt.valid) {
      isExtremeOrInvalid = true;
      reasons.push('invalid_value_range');
    }

    const sourceReliability =
      reliabilityModel.sources[pkt.source_id]?.reliabilityScore ??
      reliabilityModel.defaultUnknownSourceReliability;

    const { rawHint, packetQualityScore } = computeThermalPacketQualityScore(pkt.quality_hint);
    const accepted = reasons.length === 0;
    const effectiveWeight = accepted
      ? sourceReliability * packetQualityScore * temporal.freshness
      : 0;

    assessed.push({
      packet: pkt,
      accepted,
      rejectionReasons: reasons,
      isDuplicateExcluded,
      isMissing,
      isExtremeOrInvalid,
      eventAgeSteps: temporal.eventAgeSteps,
      arrivalLatencySteps: temporal.arrivalLatencySteps,
      temporalFreshness: temporal.freshness,
      sourceReliability,
      packetQualityScore: accepted ? packetQualityScore : 0,
      rawQualityHint: rawHint,
      effectiveWeight,
    });
  }

  return assessed;
}

/**
 * Performs structural + deduplication + freshness assessment on eligible weather packets.
 * Per-variable missingness/sentinel/range/spike checks are performed independently per
 * meteorological channel in weatherFusion.ts so a corrupted bearing on one station packet
 * does NOT discard valid temperature, humidity, or wind-speed measurements from that packet.
 */
export function assessEligibleWeatherPacketsMeta(
  eligiblePackets: readonly WeatherPacketRecord[],
  cutoffStep: number
): AssessedWeatherPacketMeta[] {
  const seenPacketIds = new Set<string>();
  const results: AssessedWeatherPacketMeta[] = [];

  for (const pkt of eligiblePackets) {
    const reasons: PacketRejectionReason[] = [];
    let isDuplicateExcluded = false;

    const dedupeKey = pkt.packet_id ? `${pkt.scenario_id}::${pkt.packet_id}` : '';
    if (dedupeKey) {
      if (seenPacketIds.has(dedupeKey)) {
        isDuplicateExcluded = true;
        reasons.push('duplicate_packet_id');
      } else {
        seenPacketIds.add(dedupeKey);
      }
    }

    const temporal = computeTemporalFreshness(
      pkt.event_step,
      pkt.available_step,
      cutoffStep,
      WEATHER_AGE_TAU_STEPS
    );
    if (
      pkt.hasTemporalError ||
      pkt.event_step === null ||
      pkt.available_step === null ||
      pkt.available_step > cutoffStep ||
      (temporal.eventAgeSteps !== null && temporal.eventAgeSteps < 0) ||
      (temporal.arrivalLatencySteps !== null && temporal.arrivalLatencySteps < 0)
    ) {
      reasons.push('invalid_temporal');
    }

    if (!pkt.coordinatesValid) {
      reasons.push('invalid_cell_or_coord');
    }

    results.push({
      packet: pkt,
      isDuplicateExcluded,
      hasStructuralError: reasons.length > 0,
      structuralRejectionReasons: reasons,
      eventAgeSteps: temporal.eventAgeSteps,
      arrivalLatencySteps: temporal.arrivalLatencySteps,
      temporalFreshness: temporal.freshness,
    });
  }

  return results;
}

/**
 * Computes a deterministic median + MAD robust wind-speed spike threshold across eligible
 * non-negative wind speed readings. Extreme spikes (e.g. 55 m/s or 95 m/s artifacts amid
 * 6-15 m/s ambient winds) are flagged as anomaly candidates rather than automatically trusted.
 */
export function computeWindSpeedSpikeThresholdMs(nonNegativeSpeedsMs: readonly number[]): {
  medianMs: number | null;
  madMs: number | null;
  upperThresholdMs: number;
} {
  if (nonNegativeSpeedsMs.length === 0) {
    return {
      medianMs: null,
      madMs: null,
      upperThresholdMs: WEATHER_WIND_SPIKE_HARD_FLOOR_MS,
    };
  }
  const sorted = [...nonNegativeSpeedsMs].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const medianMs =
    sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);

  const absDevs = sorted.map((v) => Math.abs(v - medianMs)).sort((a, b) => a - b);
  const madMs =
    absDevs.length % 2 === 1 ? absDevs[mid] : 0.5 * (absDevs[mid - 1] + absDevs[mid]);

  const robustSigma = Math.max(1.5, 1.4826 * madMs);
  const madUpper = medianMs + WEATHER_WIND_SPIKE_MAD_Z * robustSigma;
  // Require reading to exceed BOTH a physically plausible wildfire wind floor (30 m/s)
  // AND the robust MAD threshold (or be an extreme > 45 m/s gust regardless of small-sample MAD)
  const upperThresholdMs = Math.min(45, Math.max(WEATHER_WIND_SPIKE_HARD_FLOOR_MS, madUpper));

  return { medianMs, madMs, upperThresholdMs };
}
