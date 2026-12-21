import { formatCellIdFromCoords } from './cellMapping.ts';
import { assessEligibleThermalPackets } from './packetQuality.ts';
import {
  BLACKOUT_GRID_SIZE,
  BLACKOUT_TOTAL_CELLS,
  type ThermalPacketRecord,
} from './types.ts';
import type {
  AssessedThermalPacket,
  CellSourceContribution,
  CellThermalFusionResult,
  CheckpointThermalSummary,
  RejectedPacketProvenance,
  SensorReliabilityModel,
  ThermalEvidenceState,
} from './b2Types.ts';

const CONFLICT_SPREAD_THRESHOLD_PCT = 25;
const CONFLICT_STD_THRESHOLD_PCT = 15;
const HUBER_K = 1.5;
const MIN_ROBUST_SCALE_PCT = 10;
const SUFFICIENT_CONFIDENCE_THRESHOLD = 0.22;
const MAX_FRESH_AGE_FOR_NO_FIRE_STEPS = 18; // > 180 min stale cannot assert "no fire"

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

/**
 * Fuses all eligible thermal observations for a scenario checkpoint onto the canonical
 * 64×64 (4,096-cell) grid.
 *
 * Fusion equations (per observed cell c):
 * 1. Base packet weight: w_i = R_source(i) * q_pkt(i) * f_time(age_i, latency_i)
 * 2. Robust center m_w = weightedMedian(v_i, w_i)
 * 3. Weighted MAD scale s = max(10, 1.4826 * weightedMedian(|v_i - m_w|, w_i))
 * 4. Huber conflict downweighting: psi_i = min(1, (1.5 * s) / max(|v_i - m_w|, 1e-6))
 * 5. Effective weight: w_eff_i = w_i * psi_i
 * 6. Fused thermal estimate: T_hat = sum(w_eff_i * v_i) / sum(w_eff_i)
 *
 * Explicitly separates:
 * - `no_observations`: 0 eligible packets -> fusedThermalPct = null, confidence = 0, uncertainty = 1
 * - `insufficient_evidence`: all rejected/missing OR too stale/low-confidence to rule out fire
 * - `no_fire_evidence`: reliable, sufficiently fresh low thermal readings (< 20%) without conflict
 */
export function fuseThermalObservations(
  eligibleThermalPackets: readonly ThermalPacketRecord[],
  cutoffStep: number,
  reliabilityModel: SensorReliabilityModel
): {
  byCell: CellThermalFusionResult[];
  summary: CheckpointThermalSummary;
} {
  const assessed = assessEligibleThermalPackets(
    eligibleThermalPackets,
    cutoffStep,
    reliabilityModel
  );

  // Bucket assessed packets by canonical row-major cell index [0..4095]
  const buckets = new Map<number, AssessedThermalPacket[]>();
  let totalUsable = 0;
  let totalRejected = 0;
  let totalDuplicate = 0;
  let totalMissing = 0;

  for (const item of assessed) {
    if (item.accepted) totalUsable++;
    else totalRejected++;
    if (item.isDuplicateExcluded) totalDuplicate++;
    if (item.isMissing && !item.isDuplicateExcluded) totalMissing++;

    const coord = item.packet.cellCoord;
    if (!coord) continue;
    const arr = buckets.get(coord.index);
    if (arr) arr.push(item);
    else buckets.set(coord.index, [item]);
  }

  const byCell: CellThermalFusionResult[] = new Array(BLACKOUT_TOTAL_CELLS);

  let observedCellCount = 0;
  let unobservedCellCount = 0;
  let insufficientEvidenceCellCount = 0;
  let noFireEvidenceCellCount = 0;
  let ambiguousCellCount = 0;
  let elevatedThermalCellCount = 0;
  let strongFireCellCount = 0;
  let conflictedCellCount = 0;
  let sumConfObserved = 0;
  let sumUncObserved = 0;

  for (let cellIndex = 0; cellIndex < BLACKOUT_TOTAL_CELLS; cellIndex++) {
    const y = Math.floor(cellIndex / BLACKOUT_GRID_SIZE);
    const x = cellIndex % BLACKOUT_GRID_SIZE;
    const cellId = formatCellIdFromCoords(x, y);
    const cellPackets = buckets.get(cellIndex);

    if (!cellPackets || cellPackets.length === 0) {
      unobservedCellCount++;
      byCell[cellIndex] = {
        cellId,
        cellIndex,
        x,
        y,
        fusedThermalPct: null,
        rawWeightedMeanPct: null,
        evidenceState: 'no_observations',
        observationCount: 0,
        totalEligiblePacketCount: 0,
        rejectedPacketCount: 0,
        duplicatePacketCount: 0,
        missingMeasurementCount: 0,
        contributingSources: [],
        sourceBreakdown: {},
        confidence: 0,
        uncertainty: 1,
        freshness: {
          latestEventStep: null,
          earliestEventStep: null,
          minAgeSteps: null,
          weightedMeanAgeSteps: null,
          meanLatencySteps: null,
          freshnessScore: 0,
        },
        conflict: {
          hasConflict: false,
          spreadPct: 0,
          weightedStdPct: 0,
          conflictSeverity: 0,
          outlierPacketIds: [],
          conflictingSources: [],
        },
        provenance: {
          contributingPacketIds: [],
          rejectedPackets: [],
        },
      };
      continue;
    }

    const accepted: AssessedThermalPacket[] = [];
    const rejectedPackets: RejectedPacketProvenance[] = [];
    let duplicateCount = 0;
    let missingCount = 0;

    for (const item of cellPackets) {
      if (item.isDuplicateExcluded) duplicateCount++;
      if (item.isMissing && !item.isDuplicateExcluded) missingCount++;
      if (item.accepted) {
        accepted.push(item);
      } else {
        rejectedPackets.push({
          packetId: item.packet.packet_id,
          sourceOrStationId: item.packet.source_id,
          rawValue: item.packet.thermal_value_raw,
          reasons: [...item.rejectionReasons],
        });
      }
    }

    if (accepted.length === 0) {
      // Eligible packets existed (e.g. missing/invalid/duplicate only), NOT evidence of no fire!
      insufficientEvidenceCellCount++;
      byCell[cellIndex] = {
        cellId,
        cellIndex,
        x,
        y,
        fusedThermalPct: null,
        rawWeightedMeanPct: null,
        evidenceState: 'insufficient_evidence',
        observationCount: 0,
        totalEligiblePacketCount: cellPackets.length,
        rejectedPacketCount: rejectedPackets.length,
        duplicatePacketCount: duplicateCount,
        missingMeasurementCount: missingCount,
        contributingSources: [],
        sourceBreakdown: {},
        confidence: 0,
        uncertainty: 1,
        freshness: {
          latestEventStep: null,
          earliestEventStep: null,
          minAgeSteps: null,
          weightedMeanAgeSteps: null,
          meanLatencySteps: null,
          freshnessScore: 0,
        },
        conflict: {
          hasConflict: false,
          spreadPct: 0,
          weightedStdPct: 0,
          conflictSeverity: 0,
          outlierPacketIds: [],
          conflictingSources: [],
        },
        provenance: {
          contributingPacketIds: [],
          rejectedPackets,
        },
      };
      continue;
    }

    // Usable observations >= 1
    observedCellCount++;
    const values = accepted.map((a) => a.packet.normalizedThermalPct!);
    const baseWeights = accepted.map((a) => Math.max(1e-6, a.effectiveWeight));
    const sumBaseW = baseWeights.reduce((s, w) => s + w, 0);

    const rawWeightedMean =
      accepted.reduce((s, a, i) => s + baseWeights[i] * values[i], 0) / sumBaseW;

    // Identify temporally relevant observations near the cell's latest event step so
    // long-ago pre-fire readings do not masquerade as contemporaneous sensor conflicts.
    const eventSteps = accepted.map((a) => a.packet.event_step!);
    const latestEventStep = Math.max(...eventSteps);
    const earliestEventStep = Math.min(...eventSteps);
    const maxFreshness = Math.max(...accepted.map((a) => a.temporalFreshness));
    const activeIndices: number[] = [];
    for (let i = 0; i < accepted.length; i++) {
      const withinWindow = latestEventStep - accepted[i].packet.event_step! <= 6;
      const freshRelative =
        maxFreshness > 0 && accepted[i].temporalFreshness >= 0.15 * maxFreshness;
      if (withinWindow || freshRelative) {
        activeIndices.push(i);
      }
    }

    // Robust weighted median & MAD over all freshness-weighted usable observations
    const center = accepted.length >= 3 ? weightedMedian(values, baseWeights) : rawWeightedMean;
    const absResiduals = values.map((v) => Math.abs(v - center));
    const wMad = accepted.length >= 3 ? weightedMedian(absResiduals, baseWeights) : 0;
    const robustScale = Math.max(MIN_ROBUST_SCALE_PCT, 1.4826 * wMad);

    // Huber downweighting for multi-observation cells (>= 3 observations)
    const huberFactors = accepted.map((_, i) => {
      if (accepted.length < 3) return 1.0;
      const r = absResiduals[i];
      if (r <= HUBER_K * robustScale) return 1.0;
      return (HUBER_K * robustScale) / Math.max(r, 1e-6);
    });

    const effWeights = baseWeights.map((w, i) => w * huberFactors[i]);
    const sumEffW = effWeights.reduce((s, w) => s + w, 0);
    const fusedThermalPct = clamp(
      accepted.reduce((s, _, i) => s + effWeights[i] * values[i], 0) / sumEffW,
      0,
      100
    );

    // Conflict diagnostics computed over temporally relevant observations (prevents historical
    // fire-arrival transitions from being misclassified as sensor conflict)
    const activeValues = activeIndices.map((i) => values[i]);
    const activeBaseWeights = activeIndices.map((i) => baseWeights[i]);
    const sumActiveBaseW = activeBaseWeights.reduce((s, w) => s + w, 0) || 1;
    const activeWeightedMean =
      activeIndices.reduce((s, idx, j) => s + activeBaseWeights[j] * values[idx], 0) /
      sumActiveBaseW;

    const minVal = Math.min(...activeValues);
    const maxVal = Math.max(...activeValues);
    const spreadPct = activeValues.length >= 2 ? maxVal - minVal : 0;
    const weightedVar =
      activeValues.length >= 2
        ? activeIndices.reduce((s, idx, j) => {
            const diff = values[idx] - activeWeightedMean;
            return s + activeBaseWeights[j] * diff * diff;
          }, 0) / sumActiveBaseW
        : 0;
    const weightedStdPct = Math.sqrt(Math.max(0, weightedVar));

    const outlierPacketIds: string[] = [];
    const conflictingSourceSet = new Set<string>();
    for (const i of activeIndices) {
      const dev = Math.abs(values[i] - fusedThermalPct);
      if (
        (activeIndices.length >= 3 && huberFactors[i] < 0.85) ||
        (spreadPct >= CONFLICT_SPREAD_THRESHOLD_PCT && dev >= 20)
      ) {
        outlierPacketIds.push(accepted[i].packet.packet_id);
        conflictingSourceSet.add(accepted[i].packet.source_id);
      }
    }

    // Source breakdown across all usable observations + active-window cross-source conflict check
    const sourceMap = new Map<
      string,
      { rel: number; count: number; sumVal: number; maxFresh: number; sumEffW: number }
    >();
    const activeSourceMap = new Map<string, { count: number; sumVal: number }>();
    for (let i = 0; i < accepted.length; i++) {
      const a = accepted[i];
      const sid = a.packet.source_id;
      const entry = sourceMap.get(sid) ?? {
        rel: a.sourceReliability,
        count: 0,
        sumVal: 0,
        maxFresh: 0,
        sumEffW: 0,
      };
      entry.count++;
      entry.sumVal += values[i];
      if (a.temporalFreshness > entry.maxFresh) entry.maxFresh = a.temporalFreshness;
      entry.sumEffW += effWeights[i];
      sourceMap.set(sid, entry);
    }
    for (const i of activeIndices) {
      const sid = accepted[i].packet.source_id;
      const entry = activeSourceMap.get(sid) ?? { count: 0, sumVal: 0 };
      entry.count++;
      entry.sumVal += values[i];
      activeSourceMap.set(sid, entry);
    }

    const sourceBreakdown: Record<string, CellSourceContribution> = {};
    const contributingSources = [...sourceMap.keys()].sort();
    for (const sid of contributingSources) {
      const e = sourceMap.get(sid)!;
      sourceBreakdown[sid] = {
        sourceId: sid,
        sourceReliability: round4(e.rel),
        observationCount: e.count,
        meanThermalPct: round4(e.sumVal / e.count),
        maxFreshness: round4(e.maxFresh),
        weightShare: round4(e.sumEffW / sumEffW),
      };
    }

    const activeSourceMeans = [...activeSourceMap.entries()].map(([sourceId, e]) => ({
      sourceId,
      mean: e.sumVal / e.count,
    }));
    for (let i = 0; i < activeSourceMeans.length; i++) {
      for (let j = i + 1; j < activeSourceMeans.length; j++) {
        if (
          Math.abs(activeSourceMeans[i].mean - activeSourceMeans[j].mean) >=
          CONFLICT_SPREAD_THRESHOLD_PCT
        ) {
          conflictingSourceSet.add(activeSourceMeans[i].sourceId);
          conflictingSourceSet.add(activeSourceMeans[j].sourceId);
        }
      }
    }

    const hasConflict =
      activeIndices.length >= 2 &&
      (spreadPct >= CONFLICT_SPREAD_THRESHOLD_PCT || weightedStdPct >= CONFLICT_STD_THRESHOLD_PCT);
    if (hasConflict) conflictedCellCount++;

    const conflictSeverity = hasConflict
      ? clamp(Math.max(spreadPct / 70, weightedStdPct / 35), 0, 1)
      : clamp(weightedStdPct / 50, 0, 0.35);

    // Freshness aggregates
    const minAgeSteps = cutoffStep - latestEventStep;
    const weightedMeanAgeSteps =
      accepted.reduce((s, a, i) => s + effWeights[i] * (a.eventAgeSteps ?? 0), 0) / sumEffW;
    const meanLatencySteps =
      accepted.reduce((s, a) => s + (a.arrivalLatencySteps ?? 0), 0) / accepted.length;
    const weightedFreshness =
      accepted.reduce((s, a, i) => s + effWeights[i] * a.temporalFreshness, 0) / sumEffW;
    const effectiveFreshness = 0.5 * maxFreshness + 0.5 * weightedFreshness;

    // Confidence & uncertainty modeling
    const weightedMeanReliability =
      accepted.reduce((s, a, i) => s + effWeights[i] * a.sourceReliability, 0) / sumEffW;
    const supportSaturation = 1 - Math.exp(-1.65 * sumEffW);
    const sourceDiversityFactor = clamp(
      0.78 + 0.11 * (contributingSources.length - 1),
      0.78,
      1.0
    );
    const conflictPenalty = 1 - 0.55 * clamp(weightedStdPct / 45, 0, 1);

    const confidence = clamp(
      supportSaturation *
        (0.25 + 0.75 * effectiveFreshness) *
        sourceDiversityFactor *
        conflictPenalty *
        weightedMeanReliability,
      0,
      0.98
    );

    const uncertainty = clamp(
      1 - confidence * (1 - 0.35 * clamp(weightedStdPct / 50, 0, 1)),
      0.02,
      1
    );

    sumConfObserved += confidence;
    sumUncObserved += uncertainty;

    // Explicit evidence state classification (distinguishing insufficient evidence from no fire)
    let evidenceState: ThermalEvidenceState;
    if (confidence < SUFFICIENT_CONFIDENCE_THRESHOLD || minAgeSteps > MAX_FRESH_AGE_FOR_NO_FIRE_STEPS) {
      evidenceState = 'insufficient_evidence';
      insufficientEvidenceCellCount++;
    } else if (fusedThermalPct >= 65) {
      evidenceState = 'strong_fire_evidence';
      strongFireCellCount++;
    } else if (fusedThermalPct >= 45) {
      evidenceState = 'elevated_thermal_evidence';
      elevatedThermalCellCount++;
    } else if (fusedThermalPct < 20 && !(hasConflict && maxVal >= 45)) {
      evidenceState = 'no_fire_evidence';
      noFireEvidenceCellCount++;
    } else {
      evidenceState = 'ambiguous_or_low_thermal';
      ambiguousCellCount++;
    }

    byCell[cellIndex] = {
      cellId,
      cellIndex,
      x,
      y,
      fusedThermalPct: round4(fusedThermalPct),
      rawWeightedMeanPct: round4(rawWeightedMean),
      evidenceState,
      observationCount: accepted.length,
      totalEligiblePacketCount: cellPackets.length,
      rejectedPacketCount: rejectedPackets.length,
      duplicatePacketCount: duplicateCount,
      missingMeasurementCount: missingCount,
      contributingSources,
      sourceBreakdown,
      confidence: round4(confidence),
      uncertainty: round4(uncertainty),
      freshness: {
        latestEventStep,
        earliestEventStep,
        minAgeSteps,
        weightedMeanAgeSteps: round4(weightedMeanAgeSteps),
        meanLatencySteps: round4(meanLatencySteps),
        freshnessScore: round4(weightedFreshness),
      },
      conflict: {
        hasConflict,
        spreadPct: round4(spreadPct),
        weightedStdPct: round4(weightedStdPct),
        conflictSeverity: round4(conflictSeverity),
        outlierPacketIds,
        conflictingSources: [...conflictingSourceSet].sort(),
      },
      provenance: {
        contributingPacketIds: accepted.map((a) => a.packet.packet_id),
        rejectedPackets,
      },
    };
  }

  return {
    byCell,
    summary: {
      totalCells: BLACKOUT_TOTAL_CELLS,
      observedCellCount,
      unobservedCellCount,
      insufficientEvidenceCellCount,
      noFireEvidenceCellCount,
      ambiguousCellCount,
      elevatedThermalCellCount,
      strongFireCellCount,
      conflictedCellCount,
      meanConfidenceObserved:
        observedCellCount > 0 ? round4(sumConfObserved / observedCellCount) : 0,
      meanUncertaintyObserved:
        observedCellCount > 0 ? round4(sumUncObserved / observedCellCount) : 1,
      totalEligibleThermalPackets: eligibleThermalPackets.length,
      totalUsableThermalObs: totalUsable,
      totalRejectedThermalObs: totalRejected,
      totalDuplicateThermalObs: totalDuplicate,
      totalMissingThermalObs: totalMissing,
    },
  };
}
