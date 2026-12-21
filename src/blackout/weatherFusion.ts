import {
  assessEligibleWeatherPacketsMeta,
  computeWindSpeedSpikeThresholdMs,
  isSentinelValue,
} from './packetQuality.ts';
import type { WeatherPacketRecord } from './types.ts';
import type {
  AssessedWeatherPacketMeta,
  CellFreshnessMetrics,
  PacketRejectionReason,
  RejectedPacketProvenance,
  WeatherFusionResult,
  WeatherVariableFusionResult,
  WeatherVariableKey,
} from './b2Types.ts';

const WEATHER_HUBER_K = 1.75;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function weightedMedian(values: readonly number[], weights: readonly number[]): number {
  const pairs = values
    .map((v, idx) => ({ v, w: weights[idx] }))
    .sort((a, b) => a.v - b.v);
  const totalW = pairs.reduce((s, p) => s + p.w, 0);
  if (totalW <= 0) return pairs[Math.floor(pairs.length / 2)].v;
  let cum = 0;
  for (const p of pairs) {
    cum += p.w;
    if (cum >= totalW / 2) return p.v;
  }
  return pairs[pairs.length - 1].v;
}

interface ScalarObs {
  packetId: string;
  stationId: string;
  value: number;
  weight: number;
  eventStep: number;
  eventAgeSteps: number;
  arrivalLatencySteps: number;
  freshness: number;
}

function computeFreshnessMetrics(obs: readonly ScalarObs[], weights: readonly number[]): CellFreshnessMetrics {
  if (obs.length === 0) {
    return {
      latestEventStep: null,
      earliestEventStep: null,
      minAgeSteps: null,
      weightedMeanAgeSteps: null,
      meanLatencySteps: null,
      freshnessScore: 0,
    };
  }
  const sumW = weights.reduce((s, w) => s + w, 0) || 1;
  const steps = obs.map((o) => o.eventStep);
  const latestEventStep = Math.max(...steps);
  const earliestEventStep = Math.min(...steps);
  const minAgeSteps = Math.min(...obs.map((o) => o.eventAgeSteps));
  const weightedMeanAgeSteps =
    obs.reduce((s, o, i) => s + weights[i] * o.eventAgeSteps, 0) / sumW;
  const meanLatencySteps =
    obs.reduce((s, o) => s + o.arrivalLatencySteps, 0) / obs.length;
  const freshnessScore =
    obs.reduce((s, o, i) => s + weights[i] * o.freshness, 0) / sumW;

  return {
    latestEventStep,
    earliestEventStep,
    minAgeSteps,
    weightedMeanAgeSteps: round4(weightedMeanAgeSteps),
    meanLatencySteps: round4(meanLatencySteps),
    freshnessScore: round4(freshnessScore),
  };
}

function fuseScalarWeatherVariable(
  variable: Exclude<WeatherVariableKey, 'wind_from_deg'>,
  unit: 'C' | 'pct' | 'm/s',
  obs: readonly ScalarObs[],
  rejectedCount: number,
  missingCount: number,
  duplicateCount: number,
  anomalyPacketIds: string[],
  rejectedPackets: RejectedPacketProvenance[],
  typicalScale: number,
  bounds?: { min: number; max: number }
): WeatherVariableFusionResult {
  if (obs.length === 0) {
    const hasAnyAttempt = rejectedCount > 0 || missingCount > 0 || duplicateCount > 0;
    return {
      variable,
      unit,
      fusedValue: null,
      evidenceState: hasAnyAttempt ? 'insufficient_evidence' : 'no_observations',
      observationCount: 0,
      uniqueStationCount: 0,
      rejectedCount,
      missingCount,
      duplicateCount,
      anomalyCandidateCount: anomalyPacketIds.length,
      confidence: 0,
      uncertainty: 1,
      spread: null,
      circularResultantLength: null,
      freshness: computeFreshnessMetrics([], []),
      anomalyPacketIds,
      contributingStationIds: [],
      rejectedPackets,
    };
  }

  const values = obs.map((o) => o.value);
  const baseW = obs.map((o) => Math.max(1e-6, o.weight));
  const sumBaseW = baseW.reduce((s, w) => s + w, 0);

  const center =
    obs.length >= 3
      ? weightedMedian(values, baseW)
      : obs.reduce((s, o, i) => s + baseW[i] * o.value, 0) / sumBaseW;

  const absRes = values.map((v) => Math.abs(v - center));
  const wMad = obs.length >= 3 ? weightedMedian(absRes, baseW) : 0;
  const scale = Math.max(typicalScale * 0.25, 1.4826 * wMad);

  const effW = baseW.map((w, i) => {
    if (obs.length < 3) return w;
    const r = absRes[i];
    if (r <= WEATHER_HUBER_K * scale) return w;
    return w * ((WEATHER_HUBER_K * scale) / Math.max(r, 1e-6));
  });
  const sumEffW = effW.reduce((s, w) => s + w, 0);

  let fusedValue = obs.reduce((s, o, i) => s + effW[i] * o.value, 0) / sumEffW;
  if (bounds) {
    fusedValue = clamp(fusedValue, bounds.min, bounds.max);
  }

  const weightedVar =
    obs.reduce((s, o, i) => {
      const d = o.value - fusedValue;
      return s + effW[i] * d * d;
    }, 0) / sumEffW;
  const spread = Math.sqrt(Math.max(0, weightedVar));

  const stationSet = new Set(obs.map((o) => o.stationId));
  const freshness = computeFreshnessMetrics(obs, effW);

  const supportSat = 1 - Math.exp(-0.55 * sumEffW);
  const stationDiversity = clamp(0.7 + 0.3 * Math.min(1, (stationSet.size - 1) / 5), 0.7, 1.0);
  const spreadPenalty = 1 - 0.45 * clamp(spread / (typicalScale * 2), 0, 1);
  const anomalyRatePenalty =
    1 - 0.25 * clamp(anomalyPacketIds.length / Math.max(1, obs.length + anomalyPacketIds.length), 0, 1);

  const confidence = clamp(
    supportSat * (0.3 + 0.7 * freshness.freshnessScore) * stationDiversity * spreadPenalty * anomalyRatePenalty,
    0,
    0.98
  );
  const uncertainty = clamp(
    1 - confidence * (1 - 0.25 * clamp(spread / (typicalScale * 2), 0, 1)),
    0.02,
    1
  );

  return {
    variable,
    unit,
    fusedValue: round4(fusedValue),
    evidenceState: confidence < 0.15 ? 'insufficient_evidence' : 'fused',
    observationCount: obs.length,
    uniqueStationCount: stationSet.size,
    rejectedCount,
    missingCount,
    duplicateCount,
    anomalyCandidateCount: anomalyPacketIds.length,
    confidence: round4(confidence),
    uncertainty: round4(uncertainty),
    spread: round4(spread),
    circularResultantLength: null,
    freshness,
    anomalyPacketIds,
    contributingStationIds: [...stationSet].sort(),
    rejectedPackets,
  };
}

/**
 * Circular vector averaging for meteorological wind direction (degrees FROM in [0, 360)):
 *   S = sum(w_i * sin(theta_i)) / sum(w_i)
 *   C = sum(w_i * cos(theta_i)) / sum(w_i)
 *   mean_deg = (atan2(S, C) * 180 / pi + 360) mod 360
 *   R = sqrt(S^2 + C^2) in [0, 1]  (mean resultant length; 1 = perfect alignment, 0 = opposing/uniform)
 *   circularStdDeg = min(180, sqrt(-2 * ln(max(R, 1e-6))) * 180 / pi)
 */
export function fuseCircularWindDirection(
  obs: readonly ScalarObs[],
  rejectedCount: number,
  missingCount: number,
  duplicateCount: number,
  rejectedPackets: RejectedPacketProvenance[]
): WeatherVariableFusionResult {
  if (obs.length === 0) {
    const hasAnyAttempt = rejectedCount > 0 || missingCount > 0 || duplicateCount > 0;
    return {
      variable: 'wind_from_deg',
      unit: 'deg',
      fusedValue: null,
      evidenceState: hasAnyAttempt ? 'insufficient_evidence' : 'no_observations',
      observationCount: 0,
      uniqueStationCount: 0,
      rejectedCount,
      missingCount,
      duplicateCount,
      anomalyCandidateCount: 0,
      confidence: 0,
      uncertainty: 1,
      spread: null,
      circularResultantLength: null,
      freshness: computeFreshnessMetrics([], []),
      anomalyPacketIds: [],
      contributingStationIds: [],
      rejectedPackets,
    };
  }

  const weights = obs.map((o) => Math.max(1e-6, o.weight));
  const sumW = weights.reduce((s, w) => s + w, 0);

  let sumSin = 0;
  let sumCos = 0;
  for (let i = 0; i < obs.length; i++) {
    const rad = (obs[i].value * Math.PI) / 180;
    sumSin += weights[i] * Math.sin(rad);
    sumCos += weights[i] * Math.cos(rad);
  }

  const meanSin = sumSin / sumW;
  const meanCos = sumCos / sumW;
  const R = clamp(Math.sqrt(meanSin * meanSin + meanCos * meanCos), 0, 1);

  let fusedDeg: number | null = null;
  if (R > 1e-4) {
    const rawDeg = (Math.atan2(meanSin, meanCos) * 180) / Math.PI;
    const mod = ((rawDeg % 360) + 360) % 360;
    fusedDeg = Math.abs(mod - 360) < 1e-9 || Math.abs(mod) < 1e-9 ? 0 : mod;
  }

  const circularStdDeg =
    R >= 0.999999 ? 0 : Math.min(180, Math.sqrt(-2 * Math.log(Math.max(R, 1e-6))) * (180 / Math.PI));

  const stationSet = new Set(obs.map((o) => o.stationId));
  const freshness = computeFreshnessMetrics(obs, weights);

  const supportSat = 1 - Math.exp(-0.55 * sumW);
  const stationDiversity = clamp(0.7 + 0.3 * Math.min(1, (stationSet.size - 1) / 5), 0.7, 1.0);
  // Circular alignment R directly governs directional confidence (opposing winds -> R ~ 0 -> confidence ~ 0)
  const confidence = clamp(
    supportSat * (0.3 + 0.7 * freshness.freshnessScore) * stationDiversity * R,
    0,
    0.98
  );
  const uncertainty = clamp(1 - confidence * Math.sqrt(R), 0.02, 1);

  return {
    variable: 'wind_from_deg',
    unit: 'deg',
    fusedValue: fusedDeg !== null ? round4(fusedDeg) : null,
    evidenceState:
      fusedDeg === null || confidence < 0.15 ? 'insufficient_evidence' : 'fused',
    observationCount: obs.length,
    uniqueStationCount: stationSet.size,
    rejectedCount,
    missingCount,
    duplicateCount,
    anomalyCandidateCount: 0,
    confidence: round4(confidence),
    uncertainty: round4(uncertainty),
    spread: round4(circularStdDeg),
    circularResultantLength: round4(R),
    freshness,
    anomalyPacketIds: [],
    contributingStationIds: [...stationSet].sort(),
    rejectedPackets,
  };
}

/**
 * Fuses eligible weather observations (strictly available_step <= cutoff_step) independently
 * across temperature, humidity, wind speed, and circular wind direction.
 *
 * Key design guarantees:
 * - Deduplicates by (scenario_id, packet_id) before fusion.
 * - Preserves valid variables on partially corrupted packets (e.g., valid temp/wind speed
 *   even when wind_from_deg is -999).
 * - Flags extreme wind-speed spikes (e.g., 55 m/s or 95 m/s) as anomaly candidates via
 *   robust median+MAD detection and excludes them from nominal wind speed fusion.
 * - Uses true circular vector statistics for wind_from_deg.
 */
export function fuseWeatherObservations(
  eligibleWeatherPackets: readonly WeatherPacketRecord[],
  scenarioId: string,
  cutoffStep: number
): WeatherFusionResult {
  const assessed = assessEligibleWeatherPacketsMeta(eligibleWeatherPackets, cutoffStep);
  const duplicatePackets = assessed.filter((a) => a.isDuplicateExcluded).length;
  const uniquePackets = assessed.length - duplicatePackets;

  // Pre-collect non-negative wind speeds from structurally valid packets to calibrate robust spike detector
  const candidateWindSpeedsMs: number[] = [];
  for (const meta of assessed) {
    if (meta.hasStructuralError) continue;
    const spd = meta.packet.normalizedWindSpeedMs;
    if (spd !== null && spd >= 0 && !isSentinelValue(meta.packet.wind_speed)) {
      candidateWindSpeedsMs.push(spd);
    }
  }
  const spikeThreshold = computeWindSpeedSpikeThresholdMs(candidateWindSpeedsMs);

  const tempObs: ScalarObs[] = [];
  const tempRejected: RejectedPacketProvenance[] = [];
  let tempMissing = 0;
  let tempDup = 0;

  const humObs: ScalarObs[] = [];
  const humRejected: RejectedPacketProvenance[] = [];
  let humMissing = 0;
  let humDup = 0;

  const speedObs: ScalarObs[] = [];
  const speedRejected: RejectedPacketProvenance[] = [];
  const speedAnomalyIds: string[] = [];
  let speedMissing = 0;
  let speedDup = 0;

  const dirObs: ScalarObs[] = [];
  const dirRejected: RejectedPacketProvenance[] = [];
  let dirMissing = 0;
  let dirDup = 0;

  const recordStructuralRejection = (
    meta: AssessedWeatherPacketMeta,
    rawVal: string,
    target: RejectedPacketProvenance[]
  ) => {
    target.push({
      packetId: meta.packet.packet_id,
      sourceOrStationId: meta.packet.station_id,
      rawValue: rawVal,
      reasons: [...meta.structuralRejectionReasons],
    });
  };

  for (const meta of assessed) {
    const p = meta.packet;

    if (meta.hasStructuralError) {
      if (meta.isDuplicateExcluded) {
        tempDup++;
        humDup++;
        speedDup++;
        dirDup++;
      }
      recordStructuralRejection(meta, p.raw.temp_c ?? '', tempRejected);
      recordStructuralRejection(meta, p.raw.humidity_pct ?? '', humRejected);
      recordStructuralRejection(meta, p.wind_speed_raw, speedRejected);
      recordStructuralRejection(meta, p.wind_from_deg_raw, dirRejected);
      continue;
    }

    const baseMeta = {
      packetId: p.packet_id,
      stationId: p.station_id,
      weight: meta.temporalFreshness,
      eventStep: p.event_step!,
      eventAgeSteps: meta.eventAgeSteps!,
      arrivalLatencySteps: meta.arrivalLatencySteps!,
      freshness: meta.temporalFreshness,
    };

    // 1. Temperature (temp_c)
    if (p.temp_c === null) {
      tempMissing++;
      tempRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.raw.temp_c ?? '',
        reasons: ['missing_measurement'],
      });
    } else if (isSentinelValue(p.temp_c)) {
      tempRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.raw.temp_c ?? String(p.temp_c),
        reasons: ['sentinel_value'],
      });
    } else if (p.temp_c < -90 || p.temp_c > 70) {
      tempRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.raw.temp_c ?? String(p.temp_c),
        reasons: ['invalid_value_range'],
      });
    } else {
      tempObs.push({ ...baseMeta, value: p.temp_c });
    }

    // 2. Relative Humidity (humidity_pct)
    if (p.humidity_pct === null) {
      humMissing++;
      humRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.raw.humidity_pct ?? '',
        reasons: ['missing_measurement'],
      });
    } else if (isSentinelValue(p.humidity_pct)) {
      humRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.raw.humidity_pct ?? String(p.humidity_pct),
        reasons: ['sentinel_value'],
      });
    } else if (p.humidity_pct < 0 || p.humidity_pct > 100) {
      humRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.raw.humidity_pct ?? String(p.humidity_pct),
        reasons: ['invalid_value_range'],
      });
    } else {
      humObs.push({ ...baseMeta, value: p.humidity_pct });
    }

    // 3. Wind Speed (normalizedWindSpeedMs) with extreme-spike anomaly guard
    if (p.wind_speed === null) {
      speedMissing++;
      speedRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.wind_speed_raw,
        reasons: ['missing_measurement'],
      });
    } else if (isSentinelValue(p.wind_speed)) {
      speedRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.wind_speed_raw,
        reasons: ['sentinel_value'],
      });
    } else if (p.normalizedWindSpeedMs === null || p.normalizedWindSpeedMs < 0) {
      speedRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.wind_speed_raw,
        reasons: ['invalid_value_range'],
      });
    } else if (p.normalizedWindSpeedMs > spikeThreshold.upperThresholdMs) {
      speedAnomalyIds.push(p.packet_id);
      speedRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: `${p.wind_speed_raw} ${p.speed_unit_raw}`.trim(),
        reasons: ['extreme_spike_anomaly'],
      });
    } else {
      speedObs.push({ ...baseMeta, value: p.normalizedWindSpeedMs });
    }

    // 4. Wind Direction (normalizedWindFromDeg) — circular vector averaging
    if (p.wind_from_deg === null) {
      dirMissing++;
      dirRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.wind_from_deg_raw,
        reasons: ['missing_measurement'],
      });
    } else if (p.windDirectionSentinel || isSentinelValue(p.wind_from_deg)) {
      dirRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.wind_from_deg_raw,
        reasons: ['sentinel_value'],
      });
    } else if (p.windDirectionInvalid || p.normalizedWindFromDeg === null) {
      dirRejected.push({
        packetId: p.packet_id,
        sourceOrStationId: p.station_id,
        rawValue: p.wind_from_deg_raw,
        reasons: ['invalid_value_range'],
      });
    } else {
      dirObs.push({ ...baseMeta, value: p.normalizedWindFromDeg });
    }
  }

  const temperature = fuseScalarWeatherVariable(
    'temp_c',
    'C',
    tempObs,
    tempRejected.length,
    tempMissing,
    tempDup,
    [],
    tempRejected,
    5,
    { min: -90, max: 70 }
  );

  const humidity = fuseScalarWeatherVariable(
    'humidity_pct',
    'pct',
    humObs,
    humRejected.length,
    humMissing,
    humDup,
    [],
    humRejected,
    15,
    { min: 0, max: 100 }
  );

  const windSpeed = fuseScalarWeatherVariable(
    'wind_speed_ms',
    'm/s',
    speedObs,
    speedRejected.length,
    speedMissing,
    speedDup,
    speedAnomalyIds,
    speedRejected,
    4,
    { min: 0, max: 100 }
  );

  const windDirection = fuseCircularWindDirection(
    dirObs,
    dirRejected.length,
    dirMissing,
    dirDup,
    dirRejected
  );

  const vars = [temperature, humidity, windSpeed, windDirection];
  const overallConfidence = round4(
    vars.reduce((s, v) => s + v.confidence, 0) / vars.length
  );
  const overallUncertainty = round4(
    vars.reduce((s, v) => s + v.uncertainty, 0) / vars.length
  );

  const notes: string[] = [
    `Weather variables fused independently across eligible packets (available_step <= ${cutoffStep}); partial-packet corruption does not discard healthy channels.`,
    `Wind-speed spike detector upper threshold: ${round4(spikeThreshold.upperThresholdMs)} m/s (median=${spikeThreshold.medianMs !== null ? round4(spikeThreshold.medianMs) : 'n/a'} m/s, MAD=${spikeThreshold.madMs !== null ? round4(spikeThreshold.madMs) : 'n/a'} m/s); ${speedAnomalyIds.length} anomaly candidate(s) excluded from nominal speed estimate.`,
    'Wind direction uses unit-vector circular averaging (atan2(sum w*sin, sum w*cos)) with resultant length R governing directional confidence.',
  ];

  return {
    scenarioId,
    cutoffStep,
    temperature,
    humidity,
    windSpeed,
    windDirection,
    totalEligiblePackets: assessed.length,
    uniquePackets,
    duplicatePackets,
    overallConfidence,
    overallUncertainty,
    notes,
  };
}
