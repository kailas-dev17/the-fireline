import {
  CellState,
  GRID_SIZE,
  type EnvironmentalParams,
  type SimulationGridData,
} from '../types/fireline.ts';
import { idx, inBounds } from '../engine/gridInit.ts';
import { NEIGHBORS_8 } from '../engine/propagation.ts';
import {
  RISK_CLASSES,
  type FeatureVector,
  type GridPredictionSummary,
} from '../predictive/types.ts';
import { solveHungarianAssignment } from '../optimization/hungarian.ts';
import {
  computeReachabilityMap,
  evaluateTargetReachability,
  findPathAStar,
  isAerialUnit,
  reconstructPathFromMap,
  type ReachabilityMap,
  type TargetReachabilityResult,
} from './pathfinding.ts';
import {
  compareBurningThreatOrder,
  createThreatEvaluationContext,
  evaluateBurningCellThreat,
  type BurningCellThreat,
} from './threatScoring.ts';
import type {
  AgentCoordinationConfig,
  AgentType,
  FirefightingAgent,
  PriorityTarget,
} from './types.ts';

interface ScoredTargetCandidate {
  target: PriorityTarget;
  rawScore: number;
  downwindProjection: number;
  nearestAssetDist: number;
  burningThreat: BurningCellThreat | null;
}

export interface ClaimedCoverageZone {
  agentId: string;
  x: number;
  y: number;
  operationalRange: number;
  maxCells: number;
  etaTicks: number;
}

export function getUnitMaxSuppressionCells(type: AgentType): number {
  if (type === 'air_tanker') return 8;
  if (type === 'helicopter') return 5;
  if (type === 'recon_drone') return 0;
  return 3;
}

/**
 * Checks whether an existing discrete path remains free of new water/burning barriers
 * for ground units (aerial units fly over terrain barriers directly).
 */
export function isPathStillTraversable(
  grid: SimulationGridData,
  agent: FirefightingAgent
): boolean {
  if (agent.path.length === 0) return false;
  if (isAerialUnit(agent.type)) return true;
  for (const pt of agent.path) {
    if (!inBounds(pt.x, pt.y)) return false;
    const st = grid.states[idx(pt.x, pt.y)];
    if (st === CellState.Water || st === CellState.Burning) return false;
  }
  return true;
}

/**
 * Counts how many active claimed units overlap the suppression zone around `(targetX, targetY)`
 * and estimates how many burning cells in that cluster are already covered by equal-or-faster claims.
 */
export function estimateCoveredCellsAtTarget(options: {
  targetX: number;
  targetY: number;
  unitRange: number;
  unitEtaTicks: number;
  claimedZones: ClaimedCoverageZone[];
  minTargetSpacing: number;
  excludeAgentId?: string;
  excludeNearPoint?: { x: number; y: number } | null;
}): { overlappingUnits: number; coveredCellsEstimate: number } {
  const {
    targetX,
    targetY,
    unitRange,
    unitEtaTicks,
    claimedZones,
    minTargetSpacing,
    excludeAgentId,
    excludeNearPoint,
  } = options;

  let overlappingUnits = 0;
  let coveredCellsEstimate = 0;

  for (const cz of claimedZones) {
    if (excludeAgentId && cz.agentId === excludeAgentId) continue;
    const d = Math.hypot(cz.x - targetX, cz.y - targetY);
    const effectiveRadius = Math.max(minTargetSpacing, cz.operationalRange + 0.5, unitRange * 0.85);
    if (d <= effectiveRadius) {
      if (
        excludeNearPoint &&
        cz.agentId === excludeAgentId &&
        Math.hypot(excludeNearPoint.x - cz.x, excludeNearPoint.y - cz.y) < 1e-6
      ) {
        continue;
      }
      overlappingUnits++;
      // Weight full coverage when existing claimant is on scene or arrives before candidate
      const arrivalWeight =
        cz.etaTicks === 0
          ? 1.0
          : cz.etaTicks < unitEtaTicks
            ? 1.0
            : cz.etaTicks === unitEtaTicks
              ? 0.7
              : 0.25;
      const overlapFraction = Math.max(0.35, 1 - d / (cz.operationalRange + unitRange + 0.5));
      coveredCellsEstimate += cz.maxCells * overlapFraction * arrivalWeight;
    }
  }

  return { overlappingUnits, coveredCellsEstimate };
}

/**
 * Identifies ranked priority firefighting targets by combining model-derived forward
 * spread estimates, downwind fuel continuity, settlement / infrastructure / ecological
 * asset exposure, and Predictive Wildfire Intelligence risk fields.
 */
export function identifyPriorityTargets(
  grid: SimulationGridData,
  prediction: GridPredictionSummary,
  featureVectors: FeatureVector[],
  maxTargets = 18,
  params?: EnvironmentalParams
): PriorityTarget[] {
  const threatCtx = createThreatEvaluationContext(grid, featureVectors, prediction, params);
  const candidates: ScoredTargetCandidate[] = [];

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, y);
      const st = grid.states[i];
      if (st === CellState.Water || st === CellState.Firebreak || st === CellState.Burned) {
        continue;
      }

      const fv = featureVectors[i];
      const riskIdx = prediction.riskClassGrid[i] ?? 0;
      const riskScore = prediction.riskScoreGrid[i] ?? 0;
      const riskClass = RISK_CLASSES[riskIdx];
      const isBurning = st === CellState.Burning;

      if (isBurning) {
        let isPerimeter = false;
        for (const n of NEIGHBORS_8) {
          const nx = x + n.dx;
          const ny = y + n.dy;
          if (inBounds(nx, ny) && grid.states[idx(nx, ny)] === CellState.Unburned) {
            isPerimeter = true;
            break;
          }
        }
        if (!isPerimeter) continue;

        const threat = evaluateBurningCellThreat(x, y, threatCtx);
        candidates.push({
          target: {
            x,
            y,
            priorityScore: threat.priorityScore,
            riskClass,
            isBurning: true,
            distanceToFireM: 0,
            assetThreatBonus: threat.assetThreatBonus,
            reason: threat.reason,
            assignedAgentId: null,
          },
          rawScore: threat.rawThreatScore,
          downwindProjection: threat.downwindProjection,
          nearestAssetDist: threat.nearestAssetDist,
          burningThreat: threat,
        });
        continue;
      }

      if (riskIdx < 2 && riskScore < 52) {
        continue;
      }

      // Directional settlement, critical infrastructure & ecological asset threat
      let minAssetDist = Infinity;
      let maxAssetFactor = 0;
      let maxEcoFactor = 0;
      let maxBuiltFactor = 0;
      for (const asset of threatCtx.assets) {
        const dx = asset.x - x;
        const dy = asset.y - y;
        const d = Math.hypot(dx, dy);
        if (d < minAssetDist) minAssetDist = d;
        if (d < 16) {
          const cosToAsset = d > 0 ? (dx / d) * threatCtx.windVec.dx + (dy / d) * threatCtx.windVec.dy : 1;
          const dirBoost = cosToAsset >= 0 ? 1 + 0.35 * threatCtx.windNorm * cosToAsset : 0.75;
          const f = asset.criticality * (1 - d / 16) * dirBoost;
          if (f > maxAssetFactor) maxAssetFactor = f;
          if (asset.isEcological && f > maxEcoFactor) maxEcoFactor = f;
          else if (!asset.isEcological && f > maxBuiltFactor) maxBuiltFactor = f;
        }
      }
      const assetThreatBonus = Math.min(20, Math.round(maxAssetFactor * 20));

      const vegBonus = Math.min(12, fv.vegetationDensity * 9);
      const windBonus = Math.max(0, fv.windDirectionAlignment) * 14;
      const fireBonus = fv.neighborBurningCount > 0 ? 18 : 0;
      const rawScore = Math.min(100, riskScore * 0.56 + fireBonus + vegBonus + windBonus + assetThreatBonus);
      const priorityScore = Math.round(rawScore);

      let reason = 'Elevated risk corridor';
      if (assetThreatBonus >= 10) {
        reason =
          maxEcoFactor > maxBuiltFactor
            ? 'High-risk buffer near ecological / wildlife reserve'
            : 'High-risk buffer near settlement / critical asset';
      } else if (fv.neighborBurningCount > 0) {
        reason = 'Adjacent unburned fuel exposure';
      }

      const downwindProjection = (x - 32) * threatCtx.windVec.dx + (y - 32) * threatCtx.windVec.dy;
      candidates.push({
        target: {
          x,
          y,
          priorityScore,
          riskClass,
          isBurning: false,
          distanceToFireM: Math.round(fv.distanceToFireM),
          assetThreatBonus,
          reason,
          assignedAgentId: null,
        },
        rawScore,
        downwindProjection,
        nearestAssetDist: minAssetDist,
        burningThreat: null,
      });
    }
  }

  // Deterministic scan-order-independent sorting
  candidates.sort((a, b) => {
    if (a.target.isBurning !== b.target.isBurning) {
      return a.target.isBurning ? -1 : 1;
    }
    if (a.burningThreat && b.burningThreat) {
      return compareBurningThreatOrder(
        { x: a.target.x, y: a.target.y, threat: a.burningThreat },
        { x: b.target.x, y: b.target.y, threat: b.burningThreat }
      );
    }
    const diffRaw = b.rawScore - a.rawScore;
    if (Math.abs(diffRaw) > 1e-6) return diffRaw;
    const diffDist = a.target.distanceToFireM - b.target.distanceToFireM;
    if (diffDist !== 0) return diffDist;
    const diffAsset = a.nearestAssetDist - b.nearestAssetDist;
    if (Math.abs(diffAsset) > 1e-6) return diffAsset;
    const diffWind = b.downwindProjection - a.downwindProjection;
    if (Math.abs(diffWind) > 1e-6) return diffWind;
    return a.target.y - b.target.y || a.target.x - b.target.x;
  });

  const selected: PriorityTarget[] = [];
  for (const c of candidates) {
    if (selected.length >= maxTargets) break;
    const tooClose = selected.some((s) => Math.hypot(s.x - c.target.x, s.y - c.target.y) < 3.0);
    if (!tooClose) selected.push(c.target);
  }
  return selected;
}

const LIVE_HUNGARIAN_MAX_COST = 100_000;
const LIVE_MAX_FINITE_COST = 950;
const LIVE_HYSTERESIS_MIN_MARGIN = 14;
const LIVE_REASSIGN_COOLDOWN_TICKS = 3;

function countNearbyActiveBurning(
  grid: SimulationGridData,
  tx: number,
  ty: number,
  range: number
): number {
  const r = Math.max(1, Math.ceil(range));
  let count = 0;
  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      const nx = tx + dx;
      const ny = ty + dy;
      if (!inBounds(nx, ny)) continue;
      if (Math.hypot(dx, dy) <= range && grid.states[idx(nx, ny)] === CellState.Burning) {
        count++;
      }
    }
  }
  return count;
}

function computeLiveAssignmentCost(options: {
  agent: FirefightingAgent;
  target: PriorityTarget;
  grid: SimulationGridData;
  claimedZones: ClaimedCoverageZone[];
  minTargetSpacing: number;
  pathCost: number;
  stepCount: number;
  slotIndex: number;
  excludeSelfZone?: boolean;
}): number {
  const {
    agent,
    target,
    grid,
    claimedZones,
    minTargetSpacing,
    pathCost,
    stepCount,
    slotIndex,
    excludeSelfZone = false,
  } = options;

  if (!Number.isFinite(pathCost)) return Infinity;

  const etaTicks = Math.ceil(stepCount / Math.max(1, Math.round(agent.movementSpeed)));
  const remainingRatio =
    agent.waterCapacity > 0 ? agent.remainingResources / agent.waterCapacity : 1;
  const ti = idx(target.x, target.y);
  const burnTimer = grid.burnTimer[ti] ?? 0;

  const nearbyBurning =
    agent.type === 'recon_drone'
      ? 0
      : countNearbyActiveBurning(grid, target.x, target.y, agent.operationalRange);

  const overlapInfo = estimateCoveredCellsAtTarget({
    targetX: target.x,
    targetY: target.y,
    unitRange: agent.operationalRange,
    unitEtaTicks: etaTicks,
    claimedZones,
    minTargetSpacing,
    excludeAgentId: excludeSelfZone ? agent.id : undefined,
  });

  const uncoveredBurning = Math.max(
    0,
    nearbyBurning - Math.floor(overlapInfo.coveredCellsEstimate)
  );
  const maxCells = getUnitMaxSuppressionCells(agent.type);
  const effectiveFireCells =
    agent.type === 'recon_drone' || !target.isBurning
      ? 0
      : overlapInfo.overlappingUnits === 0 && slotIndex === 0
        ? Math.max(1, nearbyBurning)
        : uncoveredBurning;

  const capabilityImpact =
    agent.type === 'recon_drone' || !target.isBurning
      ? 0
      : Math.min(effectiveFireCells, maxCells) * agent.suppressionPower * 4.0;

  const waterEfficiency =
    agent.type === 'recon_drone'
      ? target.isBurning
        ? -8
        : 18
      : agent.resourceCostPerIntervention > 0
        ? Math.min(26, (effectiveFireCells * 4.8) / Math.max(0.6, agent.resourceCostPerIntervention / 25))
        : 0;

  const staleArrivalPenalty =
    target.isBurning && agent.type !== 'recon_drone' && burnTimer > 0 && burnTimer <= etaTicks && nearbyBurning <= 2
      ? 24
      : 0;

  const riskReward = target.priorityScore * 0.92;
  const assetReward = target.assetThreatBonus * 1.15;
  const fireFocusBonus = agent.type === 'recon_drone' ? (target.isBurning ? -6 : 16) : target.isBurning ? 22 : -18;
  const aerialBonus = isAerialUnit(agent.type) ? (target.priorityScore >= 75 ? 12 : 4) : 0;
  const effectiveKillBonus =
    agent.type === 'recon_drone' || !target.isBurning
      ? 0
      : agent.suppressionPower * (isAerialUnit(agent.type) ? 1.0 : 0.62) * 26;
  const capacityBonus = remainingRatio * 14 + effectiveKillBonus;

  const travelPenalty = etaTicks * 11.0 + pathCost * 0.4;

  const crowdLevel = overlapInfo.overlappingUnits + Math.max(0, slotIndex);
  let overlapPenalty = 0;
  if (crowdLevel > 0) {
    if (agent.type !== 'recon_drone' && uncoveredBurning <= 0) {
      overlapPenalty = 62 + (crowdLevel - 1) * 28;
    } else if (agent.type !== 'recon_drone' && uncoveredBurning >= 3 && target.priorityScore >= 80) {
      overlapPenalty = 14 + Math.max(0, crowdLevel - 1) * 18;
    } else {
      overlapPenalty = 32 + (crowdLevel - 1) * 24;
    }
  }

  const utility =
    riskReward +
    assetReward +
    fireFocusBonus +
    aerialBonus +
    capacityBonus +
    capabilityImpact +
    waterEfficiency -
    travelPenalty -
    staleArrivalPenalty;

  return Math.min(LIVE_MAX_FINITE_COST, Math.max(0, 400 - utility + overlapPenalty));
}

/**
 * Stage F1: Coordinated multi-agent target allocation using terrain-constrained A*
 * reachability maps, global Hungarian matching, operational-range overlap avoidance,
 * and dynamic reassignment when routes block or higher-priority threats emerge.
 */
export function allocateTargetsToAgents(
  grid: SimulationGridData,
  agents: FirefightingAgent[],
  targets: PriorityTarget[],
  config: AgentCoordinationConfig,
  tick: number
): { agents: FirefightingAgent[]; targets: PriorityTarget[] } {
  const updatedTargets = targets.map((t) => ({ ...t, assignedAgentId: null as string | null }));
  const updatedAgents = agents.map((a) => ({
    ...a,
    position: { ...a.position },
    basePosition: { ...a.basePosition },
    path: a.path.map((p) => ({ ...p })),
    assignedTarget: a.assignedTarget ? { ...a.assignedTarget } : null,
  }));

  const targetByCoord = new Map<string, PriorityTarget>();
  for (const t of updatedTargets) {
    targetByCoord.set(`${t.x},${t.y}`, t);
  }

  const claimedSuppressionZones: ClaimedCoverageZone[] = [];
  const claimedReconZones: ClaimedCoverageZone[] = [];
  const eligibleEnRouteIds = new Set<string>();

  // 1. Validate existing assignments, reroute blocked paths, and lock active claims
  for (const a of updatedAgents) {
    if (!a.assignedTarget) continue;

    if (a.manualOverride) {
      if (a.type !== 'recon_drone') {
        claimedSuppressionZones.push({
          agentId: a.id,
          x: a.assignedTarget.x,
          y: a.assignedTarget.y,
          operationalRange: a.operationalRange,
          maxCells: getUnitMaxSuppressionCells(a.type),
          etaTicks: Math.ceil(a.path.length / Math.max(1, Math.round(a.movementSpeed))),
        });
      }
      const match = updatedTargets.find(
        (t) => Math.hypot(t.x - a.assignedTarget!.x, t.y - a.assignedTarget!.y) < 2.2 && !t.assignedAgentId
      );
      if (match) match.assignedAgentId = a.id;
      continue;
    }

    const ti = idx(a.assignedTarget.x, a.assignedTarget.y);
    const st = grid.states[ti];
    const targetStillValid =
      a.type === 'recon_drone'
        ? st === CellState.Unburned || st === CellState.Burning
        : st === CellState.Burning ||
          (st === CellState.Unburned && (updatedTargets.some((t) => t.x === a.assignedTarget!.x && t.y === a.assignedTarget!.y)));

    if (!targetStillValid) {
      a.assignedTarget = null;
      a.path = [];
      if (a.cooldownRemaining === 0 && a.status !== 'refilling') {
        a.status = 'idle';
      }
      continue;
    }

    // If a ground unit's en-route path became obstructed by fire, recompute or free unit
    if (a.status === 'en_route' && a.path.length > 0 && !isPathStillTraversable(grid, a)) {
      const rerouted = findPathAStar(grid, a.type, a.position, {
        x: a.assignedTarget.x,
        y: a.assignedTarget.y,
      });
      const withinRange =
        Math.hypot(a.position.x - a.assignedTarget.x, a.position.y - a.assignedTarget.y) <=
        Math.max(1.2, a.operationalRange * 0.75);
      if (rerouted.length > 0 || withinRange) {
        a.path = rerouted;
        if (withinRange && rerouted.length === 0) a.status = 'suppressing';
      } else {
        a.assignedTarget = null;
        a.path = [];
        if (a.cooldownRemaining === 0) a.status = 'idle';
        continue;
      }
    }

    if (a.type === 'recon_drone') {
      if (a.status === 'suppressing' || (a.status === 'en_route' && a.path.length > 0)) {
        claimedReconZones.push({
          agentId: a.id,
          x: a.assignedTarget.x,
          y: a.assignedTarget.y,
          operationalRange: a.operationalRange,
          maxCells: 1,
          etaTicks: Math.ceil(a.path.length / Math.max(1, Math.round(a.movementSpeed))),
        });
        const match = targetByCoord.get(`${a.assignedTarget.x},${a.assignedTarget.y}`);
        if (match && !match.assignedAgentId) match.assignedAgentId = a.id;
      }
      continue;
    }

    const canReconsiderEnRoute =
      a.status === 'en_route' &&
      a.cooldownRemaining === 0 &&
      a.waterCapacity > 0 &&
      a.remainingResources > 0 &&
      a.remainingResources >= a.resourceCostPerIntervention;

    const etaTicks = Math.ceil(a.path.length / Math.max(1, Math.round(a.movementSpeed)));
    if (canReconsiderEnRoute) {
      eligibleEnRouteIds.add(a.id);
      const tKey = `${a.assignedTarget.x},${a.assignedTarget.y}`;
      if (!targetByCoord.has(tKey)) {
        const synthesized: PriorityTarget = {
          x: a.assignedTarget.x,
          y: a.assignedTarget.y,
          priorityScore: a.assignedTarget.priorityScore,
          riskClass: a.assignedTarget.riskClass,
          isBurning: st === CellState.Burning,
          distanceToFireM: st === CellState.Burning ? 0 : 100,
          assetThreatBonus: 0,
          reason: a.assignedTarget.reason,
          assignedAgentId: null,
        };
        updatedTargets.push(synthesized);
        targetByCoord.set(tKey, synthesized);
      }
      claimedSuppressionZones.push({
        agentId: a.id,
        x: a.assignedTarget.x,
        y: a.assignedTarget.y,
        operationalRange: a.operationalRange,
        maxCells: getUnitMaxSuppressionCells(a.type),
        etaTicks,
      });
    } else if (a.status === 'suppressing' || (a.status === 'en_route' && a.path.length > 0)) {
      claimedSuppressionZones.push({
        agentId: a.id,
        x: a.assignedTarget.x,
        y: a.assignedTarget.y,
        operationalRange: a.operationalRange,
        maxCells: getUnitMaxSuppressionCells(a.type),
        etaTicks: a.status === 'suppressing' ? 0 : etaTicks,
      });
      const match = updatedTargets.find(
        (t) => Math.hypot(t.x - a.assignedTarget!.x, t.y - a.assignedTarget!.y) < 2.2 && !t.assignedAgentId
      );
      if (match) match.assignedAgentId = a.id;
    }
  }

  if (!config.autonomousEnabled) {
    return { agents: updatedAgents, targets: updatedTargets };
  }

  // 2. Partition eligible suppression units vs recon drones
  const eligibleSuppressionAgents = updatedAgents.filter(
    (a) =>
      a.type !== 'recon_drone' &&
      (a.status === 'idle' || eligibleEnRouteIds.has(a.id)) &&
      !a.manualOverride &&
      a.cooldownRemaining === 0 &&
      a.waterCapacity > 0 &&
      a.remainingResources > 0 &&
      a.remainingResources >= a.resourceCostPerIntervention
  );

  const prevEnRouteTargetKeys = new Set<string>();
  for (const a of updatedAgents) {
    if (eligibleEnRouteIds.has(a.id) && a.assignedTarget) {
      prevEnRouteTargetKeys.add(`${a.assignedTarget.x},${a.assignedTarget.y}`);
    }
  }

  const suppressionTargetPool = updatedTargets.filter(
    (t) => t.isBurning || t.priorityScore >= 65 || prevEnRouteTargetKeys.has(`${t.x},${t.y}`)
  );
  const candidateTargets =
    suppressionTargetPool.length > 0 ? suppressionTargetPool : updatedTargets;

  const spacingThreshold = Math.min(Math.max(1.5, config.minTargetSpacing), 3.0);
  const rawThresholdPct = Number(config.reassignmentThresholdPct);
  const thresholdPct = Number.isFinite(rawThresholdPct)
    ? Math.max(0, Math.min(100, rawThresholdPct))
    : 20;
  const thresholdRatio = thresholdPct / 100;

  if (eligibleSuppressionAgents.length > 0 && candidateTargets.length > 0) {
    const reachMaps: ReachabilityMap[] = eligibleSuppressionAgents.map((a) =>
      computeReachabilityMap(grid, a.type, a.position)
    );
    const numAgents = eligibleSuppressionAgents.length;
    const numTargets = candidateTargets.length;
    const reachMatrix: TargetReachabilityResult[][] = eligibleSuppressionAgents.map((agent, ai) =>
      candidateTargets.map((target) =>
        evaluateTargetReachability(reachMaps[ai], target, agent.operationalRange)
      )
    );

    const prevEnRouteSnaps = new Map<
      string,
      { assignedTarget: NonNullable<FirefightingAgent['assignedTarget']>; path: FirefightingAgent['path'] }
    >();
    for (const agent of eligibleSuppressionAgents) {
      if (agent.status === 'en_route' && agent.assignedTarget) {
        prevEnRouteSnaps.set(agent.id, {
          assignedTarget: { ...agent.assignedTarget },
          path: agent.path.map((p) => ({ ...p })),
        });
      }
    }

    const curCostByAgent = new Array<number>(numAgents).fill(Infinity);
    const hasSwitchByAgent = new Array<boolean>(numAgents).fill(false);

    for (let ai = 0; ai < numAgents; ai++) {
      const agent = eligibleSuppressionAgents[ai];
      const snap = prevEnRouteSnaps.get(agent.id);
      if (!snap) continue;

      const curIdx = candidateTargets.findIndex(
        (t) => t.x === snap.assignedTarget.x && t.y === snap.assignedTarget.y
      );
      if (curIdx === -1) continue;

      const curReach = reachMatrix[ai][curIdx];
      if (!curReach.reachable) {
        hasSwitchByAgent[ai] = candidateTargets.some((_t, ti) => ti !== curIdx && reachMatrix[ai][ti].reachable);
        continue;
      }

      const curCost = computeLiveAssignmentCost({
        agent,
        target: candidateTargets[curIdx],
        grid,
        claimedZones: claimedSuppressionZones,
        minTargetSpacing: spacingThreshold,
        pathCost: curReach.pathCost,
        stepCount: curReach.stepCount,
        slotIndex: 0,
        excludeSelfZone: true,
      });
      curCostByAgent[ai] = curCost;

      const ticksSince = Math.max(0, tick - snap.assignedTarget.assignedAtTick);
      const inRecent = (snap.assignedTarget.reassignmentCount ?? 0) > 0 && ticksSince <= LIVE_REASSIGN_COOLDOWN_TICKS;
      const effRatio =
        thresholdPct >= 100
          ? 1.0
          : Math.min(0.95, thresholdRatio + (inRecent ? 0.15 : 0));
      const effMargin = LIVE_HYSTERESIS_MIN_MARGIN + (inRecent ? 14 : 0);

      for (let ti = 0; ti < numTargets; ti++) {
        if (ti === curIdx || !reachMatrix[ai][ti].reachable) continue;
        const reach = reachMatrix[ai][ti];
        const candCost = computeLiveAssignmentCost({
          agent,
          target: candidateTargets[ti],
          grid,
          claimedZones: claimedSuppressionZones,
          minTargetSpacing: spacingThreshold,
          pathCost: reach.pathCost,
          stepCount: reach.stepCount,
          slotIndex: 0,
          excludeSelfZone: true,
        });
        const imp = curCost - candCost;
        const rel = curCost > 0 ? imp / curCost : 0;
        if (rel + 1e-9 >= effRatio && imp + 1e-9 >= effMargin) {
          hasSwitchByAgent[ai] = true;
          break;
        }
      }
    }

    const activeAgents: FirefightingAgent[] = [];
    const activeIndices: number[] = [];
    for (let ai = 0; ai < numAgents; ai++) {
      const agent = eligibleSuppressionAgents[ai];
      const snap = prevEnRouteSnaps.get(agent.id);
      if (snap && !hasSwitchByAgent[ai]) {
        const curIdx = candidateTargets.findIndex(
          (t) => t.x === snap.assignedTarget.x && t.y === snap.assignedTarget.y
        );
        if (curIdx !== -1 && reachMatrix[ai][curIdx].reachable && !isPathStillTraversable(grid, agent)) {
          const rerouted = reconstructPathFromMap(reachMaps[ai], reachMatrix[ai][curIdx].stagingIdx);
          if (rerouted.length > 0) agent.path = rerouted;
        }
        const match = candidateTargets.find(
          (t) => t.x === snap.assignedTarget.x && t.y === snap.assignedTarget.y
        );
        if (match && !match.assignedAgentId) match.assignedAgentId = agent.id;
        continue;
      }
      activeAgents.push(agent);
      activeIndices.push(ai);
    }

    if (activeAgents.length > 0) {
      const slots: Array<{ targetIdx: number; target: PriorityTarget; slotIndex: number }> = [];
      for (let ti = 0; ti < numTargets; ti++) {
        const target = candidateTargets[ti];
        const reachers = activeIndices.filter((ai) => reachMatrix[ai][ti].reachable).length;
        if (reachers === 0) continue;
        const localBurning = target.isBurning
          ? countNearbyActiveBurning(grid, target.x, target.y, 2.8)
          : 1;
        const demandSlots =
          localBurning <= 1 ? 1 : localBurning <= 3 ? 2 : Math.min(3, Math.ceil(localBurning / 3));
        const slotCount =
          numTargets < activeAgents.length
            ? Math.min(activeAgents.length, reachers, demandSlots)
            : 1;
        for (let s = 0; s < slotCount; s++) {
          slots.push({ targetIdx: ti, target, slotIndex: s });
        }
      }

      if (slots.length > 0) {
        const costMatrix: number[][] = activeAgents.map((agent, hi) => {
          const ai = activeIndices[hi];
          const snap = prevEnRouteSnaps.get(agent.id);
          const curCost = curCostByAgent[ai];
          return slots.map((slot) => {
            const reach = reachMatrix[ai][slot.targetIdx];
            if (!reach.reachable) return Infinity;
            const candCost = computeLiveAssignmentCost({
              agent,
              target: slot.target,
              grid,
              claimedZones: claimedSuppressionZones,
              minTargetSpacing: spacingThreshold,
              pathCost: reach.pathCost,
              stepCount: reach.stepCount,
              slotIndex: slot.slotIndex,
              excludeSelfZone: Boolean(snap),
            });
            if (!snap || !Number.isFinite(curCost)) return candCost;
            if (slot.target.x === snap.assignedTarget.x && slot.target.y === snap.assignedTarget.y) {
              return candCost;
            }
            const ticksSince = Math.max(0, tick - snap.assignedTarget.assignedAtTick);
            const inRecent = (snap.assignedTarget.reassignmentCount ?? 0) > 0 && ticksSince <= LIVE_REASSIGN_COOLDOWN_TICKS;
            const effRatio =
              thresholdPct >= 100
                ? 1.0
                : Math.min(0.95, thresholdRatio + (inRecent ? 0.15 : 0));
            const effMargin = LIVE_HYSTERESIS_MIN_MARGIN + (inRecent ? 14 : 0);
            const imp = curCost - candCost;
            const rel = curCost > 0 ? imp / curCost : 0;
            return rel + 1e-9 >= effRatio && imp + 1e-9 >= effMargin ? candCost : Infinity;
          });
        });

        const solution = solveHungarianAssignment(costMatrix, LIVE_HUNGARIAN_MAX_COST);
        const handledEnRouteIds = new Set<string>();
        for (const pair of solution.assignments) {
          const agent = activeAgents[pair.row];
          const ai = activeIndices[pair.row];
          const slot = slots[pair.col];
          const reach = reachMatrix[ai][slot.targetIdx];
          if (!reach.reachable) continue;

          const newPath = reconstructPathFromMap(reachMaps[ai], reach.stagingIdx);
          const snap = prevEnRouteSnaps.get(agent.id);
          const distToTarget = Math.hypot(agent.position.x - slot.target.x, agent.position.y - slot.target.y);
          const withinRange = distToTarget <= Math.max(1.2, agent.operationalRange * 0.75);

          if (snap && snap.assignedTarget.x === slot.target.x && snap.assignedTarget.y === slot.target.y) {
            handledEnRouteIds.add(agent.id);
            if (!isPathStillTraversable(grid, agent) && (newPath.length > 0 || withinRange)) {
              agent.path = newPath;
            }
            agent.status = agent.path.length === 0 && withinRange ? 'suppressing' : 'en_route';
            if (!slot.target.assignedAgentId) slot.target.assignedAgentId = agent.id;
            continue;
          }

          if (newPath.length === 0 && !withinRange) continue;

          if (snap) handledEnRouteIds.add(agent.id);
          if (!slot.target.assignedAgentId) slot.target.assignedAgentId = agent.id;
          claimedSuppressionZones.push({
            agentId: agent.id,
            x: slot.target.x,
            y: slot.target.y,
            operationalRange: agent.operationalRange,
            maxCells: getUnitMaxSuppressionCells(agent.type),
            etaTicks: Math.ceil(newPath.length / Math.max(1, Math.round(agent.movementSpeed))),
          });
          agent.assignedTarget = {
            x: slot.target.x,
            y: slot.target.y,
            priorityScore: slot.target.priorityScore,
            riskClass: slot.target.riskClass,
            reason: slot.target.reason,
            assignedAtTick: tick,
            initialDispatchTick: snap
              ? (snap.assignedTarget.initialDispatchTick ?? snap.assignedTarget.assignedAtTick)
              : tick,
            ...(snap
              ? {
                  reassignmentCount: (snap.assignedTarget.reassignmentCount ?? 0) + 1,
                  previousTarget: { x: snap.assignedTarget.x, y: snap.assignedTarget.y },
                }
              : {}),
          };
          agent.path = newPath;
          agent.status = newPath.length === 0 ? 'suppressing' : 'en_route';
        }

        // Retention guard: ensure any switch-eligible en_route unit not matched retains its target
        for (const agent of activeAgents) {
          const snap = prevEnRouteSnaps.get(agent.id);
          if (!snap || handledEnRouteIds.has(agent.id)) continue;
          agent.assignedTarget = { ...snap.assignedTarget };
          agent.path = snap.path;
          agent.status = 'en_route';
          const match = candidateTargets.find(
            (t) => t.x === snap.assignedTarget.x && t.y === snap.assignedTarget.y
          );
          if (match && !match.assignedAgentId) match.assignedAgentId = agent.id;
        }
      }
    }
  }

  // 3. Dedicated scouting allocation for idle recon_drone units (never takes suppression slots)
  const eligibleRecon = updatedAgents.filter(
    (a) =>
      a.type === 'recon_drone' &&
      a.status === 'idle' &&
      !a.manualOverride &&
      a.cooldownRemaining === 0
  );
  const unburnedTargets = updatedTargets.filter((t) => !t.isBurning);
  const reconPool = unburnedTargets.length > 0 ? unburnedTargets : updatedTargets;

  if (eligibleRecon.length > 0 && reconPool.length > 0) {
    const reconSlots: Array<{ target: PriorityTarget; slotIndex: number }> = [];
    const maxSlots = reconPool.length < eligibleRecon.length ? eligibleRecon.length : 1;
    for (const target of reconPool) {
      for (let s = 0; s < maxSlots; s++) {
        reconSlots.push({ target, slotIndex: s });
      }
    }
    const reconCost = eligibleRecon.map((drone) =>
      reconSlots.map((slot) => {
        const d = Math.hypot(drone.position.x - slot.target.x, drone.position.y - slot.target.y);
        return computeLiveAssignmentCost({
          agent: drone,
          target: slot.target,
          grid,
          claimedZones: claimedReconZones,
          minTargetSpacing: spacingThreshold,
          pathCost: d,
          stepCount: Math.ceil(d),
          slotIndex: slot.slotIndex,
        });
      })
    );
    const reconSol = solveHungarianAssignment(reconCost, LIVE_HUNGARIAN_MAX_COST);
    for (const pair of reconSol.assignments) {
      const drone = eligibleRecon[pair.row];
      const target = reconSlots[pair.col].target;
      const path = findPathAStar(grid, drone.type, drone.position, { x: target.x, y: target.y });
      if (!target.assignedAgentId) target.assignedAgentId = drone.id;
      claimedReconZones.push({
        agentId: drone.id,
        x: target.x,
        y: target.y,
        operationalRange: drone.operationalRange,
        maxCells: 1,
        etaTicks: Math.ceil(path.length / Math.max(1, Math.round(drone.movementSpeed))),
      });
      drone.assignedTarget = {
        x: target.x,
        y: target.y,
        priorityScore: target.priorityScore,
        riskClass: target.riskClass,
        reason: target.reason,
        assignedAtTick: tick,
        initialDispatchTick: tick,
      };
      drone.path = path;
      drone.status = path.length === 0 ? 'suppressing' : 'en_route';
    }
  }

  return { agents: updatedAgents, targets: updatedTargets };
}
