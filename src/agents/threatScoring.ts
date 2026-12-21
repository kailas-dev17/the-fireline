import {
  CellState,
  type EnvironmentalParams,
  type SimulationGridData,
} from '../types/fireline.ts';
import { DEFAULT_ENV_PARAMS, getWindBlowVector } from '../engine/envParams.ts';
import { VEGETATION_META, getMonitoredAssetsForPreset, idx, inBounds } from '../engine/gridInit.ts';
import { NEIGHBORS_8, computeSpreadEdgeProbability } from '../engine/propagation.ts';
import type { FeatureVector, GridPredictionSummary } from '../predictive/types.ts';

/**
 * Relative importance weights by monitored asset category from MONITORED_ASSETS.
 */
export const ASSET_TYPE_CRITICALITY: Record<string, number> = {
  'Settlement Edge': 1.0,
  'Operations Base': 0.95,
  'Grid Infrastructure': 0.9,
  'Ecological Reserve': 0.88,
  'Water Utility': 0.85,
  'Wildlife Habitat': 0.82,
  'Communications': 0.8,
};

const LOOKAHEAD_OFFSETS: ReadonlyArray<{ dx: number; dy: number; dist: number }> = (() => {
  const pts: Array<{ dx: number; dy: number; dist: number }> = [];
  for (let dy = -3; dy <= 3; dy++) {
    for (let dx = -3; dx <= 3; dx++) {
      if (dx === 0 && dy === 0) continue;
      const dist = Math.hypot(dx, dy);
      if (dist <= 3.2) pts.push({ dx, dy, dist });
    }
  }
  return pts;
})();

export interface PrecomputedAssetNode {
  id: string;
  name: string;
  x: number;
  y: number;
  criticality: number;
  localRiskNorm: number;
  isEcological: boolean;
}

export interface ThreatEvaluationContext {
  grid: SimulationGridData;
  params: EnvironmentalParams;
  windVec: { dx: number; dy: number };
  windNorm: number;
  featureVectors: FeatureVector[];
  assets: PrecomputedAssetNode[];
}

export interface BurningCellThreat {
  rawThreatScore: number;       // Unrounded [0, 100]
  priorityScore: number;        // Rounded [0, 100]
  spreadScore: number;          // [0, 48]
  fuelScore: number;            // [0, 22]
  assetScore: number;           // [0, 30]
  assetThreatBonus: number;     // [0, 20]
  ecologicalThreatBonus: number;// [0, 20]
  escapeProb: number;           // [0, 1]
  expectedEdgeIgnitions: number;
  unburnedNeighborCount: number;
  downwindFuelContinuity: number;
  nearestAssetDist: number;
  downwindProjection: number;   // (x - 32)*wx + (y - 32)*wy for physical tie-breaking
  reason: string;
}

/**
 * Resolves effective environmental parameters when optional params are omitted by
 * legacy callers, recovering RH/wind speed from precomputed grid featureVectors.
 */
export function resolveThreatParams(
  featureVectors: FeatureVector[],
  explicitParams?: EnvironmentalParams
): EnvironmentalParams {
  if (explicitParams) return explicitParams;
  const fv0 = featureVectors[0];
  if (!fv0) return DEFAULT_ENV_PARAMS;
  return {
    ...DEFAULT_ENV_PARAMS,
    humidityPct: Number.isFinite(fv0.humidityPct) ? fv0.humidityPct : DEFAULT_ENV_PARAMS.humidityPct,
    windSpeedKmh: Number.isFinite(fv0.windSpeedKmh) ? fv0.windSpeedKmh : DEFAULT_ENV_PARAMS.windSpeedKmh,
  };
}

/**
 * Precomputes asset metadata, criticality, local predictive risk, and wind vectors
 * once per tick so per-cell threat scoring avoids redundant work.
 */
export function createThreatEvaluationContext(
  grid: SimulationGridData,
  featureVectors: FeatureVector[],
  prediction: GridPredictionSummary,
  explicitParams?: EnvironmentalParams
): ThreatEvaluationContext {
  const params = resolveThreatParams(featureVectors, explicitParams);
  const windVec = getWindBlowVector(params.windDirectionDeg);
  const windNorm = Math.max(0, Math.min(1, params.windSpeedKmh / 50));

  const assets: PrecomputedAssetNode[] = getMonitoredAssetsForPreset(grid.presetId).map((a) => {
    const ai = idx(a.gridCell.x, a.gridCell.y);
    const localRisk = prediction.riskScoreGrid[ai] ?? 50;
    return {
      id: a.id,
      name: a.name,
      x: a.gridCell.x,
      y: a.gridCell.y,
      criticality: ASSET_TYPE_CRITICALITY[a.assetType] ?? 0.8,
      localRiskNorm: Math.max(0, Math.min(1, localRisk / 100)),
      isEcological:
        a.category === 'ecological' ||
        a.category === 'wildlife' ||
        a.assetType === 'Ecological Reserve' ||
        a.assetType === 'Wildlife Habitat',
    };
  });

  return {
    grid,
    params,
    windVec,
    windNorm,
    featureVectors,
    assets,
  };
}

/**
 * Computes a scientifically grounded, non-saturated threat score [0, 100] for a
 * burning cell (x, y) by combining:
 *  1. Forward Spread Threat [0..48]: exact CA edge ignition probabilities p(b -> u)
 *     across unburned Moore neighbors (incorporating wind, slope, fuel & moisture).
 *  2. Ahead Fuel Continuity & Exposure [0..22]: 3-cell downwind unburned fuel availability,
 *     perimeter exposure ratio, and active burn persistence (0 for dead interior cells).
 *  3. Monitored Infrastructure Threat [0..30]: distance decay, wind-push alignment toward
 *     preset assets, local asset risk, and escape probability.
 */
export function evaluateBurningCellThreat(
  x: number,
  y: number,
  ctx: ThreatEvaluationContext
): BurningCellThreat {
  const { grid, params, windVec, windNorm, featureVectors, assets } = ctx;
  const bi = idx(x, y);
  const burnTimer = grid.burnTimer[bi] ?? 0;

  // 1. Model-derived forward spread estimate using heuristic probabilistic cellular-automaton kernel
  let noIgniteProd = 1;
  let expectedEdgeIgnitions = 0;
  let unburnedNeighborCount = 0;

  for (const n of NEIGHBORS_8) {
    const nx = x + n.dx;
    const ny = y + n.dy;
    if (!inBounds(nx, ny)) continue;
    const ni = idx(nx, ny);
    if (grid.states[ni] !== CellState.Unburned) continue;
    unburnedNeighborCount++;

    const pEdge = computeSpreadEdgeProbability({
      grid,
      params,
      windVec,
      fromX: x,
      fromY: y,
      toX: nx,
      toY: ny,
      stepDist: n.dist,
      suppressionFactor: 0,
    });
    expectedEdgeIgnitions += pEdge;
    noIgniteProd *= 1 - pEdge;
  }

  const escapeProb = unburnedNeighborCount > 0 ? Math.max(0, Math.min(1, 1 - noIgniteProd)) : 0;
  const spreadScore =
    unburnedNeighborCount > 0
      ? 24 * escapeProb + 24 * Math.min(1, expectedEdgeIgnitions / 2.4)
      : 0;

  // 2. Ahead fuel continuity (3-cell downwind sector) & active exposure
  let downwindFuelContinuity = 0;
  let fuelScore = 0;
  if (unburnedNeighborCount > 0) {
    let weightedFuelSum = 0;
    let weightSum = 0;
    for (const off of LOOKAHEAD_OFFSETS) {
      const nx = x + off.dx;
      const ny = y + off.dy;
      if (!inBounds(nx, ny)) continue;
      const dirDot = (off.dx / off.dist) * windVec.dx + (off.dy / off.dist) * windVec.dy;
      if (dirDot < -0.1) continue; // focus on crosswind-to-downwind ahead sector

      const w = (0.35 + 0.65 * Math.max(0, dirDot)) / off.dist;
      weightSum += w;

      const ni = idx(nx, ny);
      if (grid.states[ni] === CellState.Unburned) {
        const vegMeta = VEGETATION_META[grid.vegetation[ni]];
        const density = featureVectors[ni]?.vegetationDensity ?? grid.fuelLoad[ni];
        const cellHazard = Math.min(1.2, vegMeta.flammability * Math.min(1.3, density));
        weightedFuelSum += w * cellHazard;
      }
    }
    downwindFuelContinuity =
      weightSum > 0 ? Math.max(0, Math.min(1, weightedFuelSum / weightSum)) : 0;
    const exposureRatio = unburnedNeighborCount / 8;
    const persistenceRatio = Math.min(1, burnTimer / 10);
    fuelScore = 14 * downwindFuelContinuity + 4 * exposureRatio + 4 * persistenceRatio;
  }

  // 3. Monitored settlement, critical infrastructure & ecological/wildlife threat
  let maxAssetThreat = 0;
  let maxEcologicalThreat = 0;
  let maxSettlementInfraThreat = 0;
  let sumAssetThreat = 0;
  let nearestAssetDist = Infinity;

  for (const asset of assets) {
    const dx = asset.x - x;
    const dy = asset.y - y;
    const d = Math.hypot(dx, dy);
    if (d < nearestAssetDist) nearestAssetDist = d;
    if (d > 24) continue;
    if (unburnedNeighborCount === 0 && d > 2.5) continue;

    const distDecay = Math.exp(-d / 8);
    const cosToAsset = d > 0 ? (dx / d) * windVec.dx + (dy / d) * windVec.dy : 1;
    const dirFactor =
      cosToAsset >= 0
        ? 1 + 0.65 * windNorm * cosToAsset
        : Math.max(0.25, 1 + 0.55 * windNorm * cosToAsset);

    const spreadActivity =
      d <= 2.5
        ? Math.max(0.75, escapeProb)
        : 0.25 + 0.75 * (0.65 * escapeProb + 0.35 * asset.localRiskNorm);

    const threat = Math.min(
      1,
      asset.criticality * distDecay * (dirFactor / 1.45) * spreadActivity
    );
    if (threat > maxAssetThreat) maxAssetThreat = threat;
    if (asset.isEcological && threat > maxEcologicalThreat) {
      maxEcologicalThreat = threat;
    } else if (!asset.isEcological && threat > maxSettlementInfraThreat) {
      maxSettlementInfraThreat = threat;
    }
    sumAssetThreat += threat;
  }

  const assetScore = Math.min(
    30,
    30 * (0.75 * maxAssetThreat + 0.25 * Math.min(1, sumAssetThreat))
  );
  const assetThreatBonus = Math.round(assetScore * (20 / 30));
  const ecologicalThreatBonus = Math.round(Math.min(1, maxEcologicalThreat) * 20);

  const rawThreatScore = Math.max(
    0,
    Math.min(100, spreadScore + fuelScore + assetScore)
  );
  const priorityScore = Math.round(rawThreatScore);
  const downwindProjection = (x - 32) * windVec.dx + (y - 32) * windVec.dy;

  let reason = 'Active perimeter fire';
  if (unburnedNeighborCount === 0) {
    reason = 'Interior burning cell (contained by burn scar)';
  } else if (assetThreatBonus >= 8 && escapeProb >= 0.35) {
    reason =
      maxEcologicalThreat > maxSettlementInfraThreat
        ? 'High-spread front threatening ecological & wildlife reserve'
        : 'High-spread front threatening settlement / critical infrastructure';
  } else if (assetThreatBonus >= 8) {
    reason =
      maxEcologicalThreat > maxSettlementInfraThreat
        ? 'Active fire near ecological / wildlife-sensitive zone'
        : 'Active fire near settlement / monitored infrastructure';
  } else if (spreadScore >= 28) {
    reason = 'High-spread downwind head fire';
  } else if (downwindFuelContinuity >= 0.55) {
    reason = 'Active front with continuous fuel ahead';
  } else if (escapeProb < 0.2) {
    reason = 'Low-spread isolated burning cell';
  }

  return {
    rawThreatScore,
    priorityScore,
    spreadScore,
    fuelScore,
    assetScore,
    assetThreatBonus,
    ecologicalThreatBonus,
    escapeProb,
    expectedEdgeIgnitions,
    unburnedNeighborCount,
    downwindFuelContinuity,
    nearestAssetDist,
    downwindProjection,
    reason,
  };
}

/**
 * Deterministic, scan-order-independent comparator for burning targets.
 */
export function compareBurningThreatOrder(
  a: { x: number; y: number; threat: BurningCellThreat },
  b: { x: number; y: number; threat: BurningCellThreat }
): number {
  const diffRaw = b.threat.rawThreatScore - a.threat.rawThreatScore;
  if (Math.abs(diffRaw) > 1e-6) return diffRaw;

  const diffEscape = b.threat.escapeProb - a.threat.escapeProb;
  if (Math.abs(diffEscape) > 1e-6) return diffEscape;

  const diffAssetBonus = b.threat.assetThreatBonus - a.threat.assetThreatBonus;
  if (diffAssetBonus !== 0) return diffAssetBonus;

  const diffAssetDist = a.threat.nearestAssetDist - b.threat.nearestAssetDist;
  if (Math.abs(diffAssetDist) > 1e-6) return diffAssetDist;

  const diffDownwind = b.threat.downwindProjection - a.threat.downwindProjection;
  if (Math.abs(diffDownwind) > 1e-6) return diffDownwind;

  return a.y - b.y || a.x - b.x;
}
