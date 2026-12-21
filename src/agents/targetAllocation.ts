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
import { findPathAStar, isAerialUnit } from './pathfinding.ts';
import {
  compareBurningThreatOrder,
  createThreatEvaluationContext,
  evaluateBurningCellThreat,
  type BurningCellThreat,
} from './threatScoring.ts';
import type {
  AgentCoordinationConfig,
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

/**
 * Identifies ranked priority firefighting targets by combining model-derived forward
 * spread estimates, downwind fuel continuity, monitored infrastructure exposure,
 * and Predictive Wildfire Intelligence risk fields.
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

      // Compute directional asset threat using precomputed preset assets
      let minAssetDist = Infinity;
      let maxAssetFactor = 0;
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
        }
      }
      const assetThreatBonus = Math.min(20, Math.round(maxAssetFactor * 20));

      const vegBonus = Math.min(12, fv.vegetationDensity * 9);
      const windBonus = Math.max(0, fv.windDirectionAlignment) * 14;
      const fireBonus = fv.neighborBurningCount > 0 ? 18 : 0;
      const rawScore = Math.min(100, riskScore * 0.56 + fireBonus + vegBonus + windBonus + assetThreatBonus);
      const priorityScore = Math.round(rawScore);

      let reason = 'Elevated risk corridor';
      if (assetThreatBonus >= 10) reason = 'High-risk buffer near monitored asset';
      else if (fv.neighborBurningCount > 0) reason = 'Adjacent unburned fuel exposure';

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
    if (a.burningThreat && b.burningThreat) {
      return compareBurningThreatOrder(
        { x: a.target.x, y: a.target.y, threat: a.burningThreat },
        { x: b.target.x, y: b.target.y, threat: b.burningThreat }
      );
    }
    if (a.target.isBurning !== b.target.isBurning) {
      // Compare rawThreatScore across mixed burning vs unburned candidates first
      const diff = b.rawScore - a.rawScore;
      if (Math.abs(diff) > 1e-6) return diff;
      return a.target.isBurning ? -1 : 1;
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
    const tooClose = selected.some((s) => Math.hypot(s.x - c.target.x, s.y - c.target.y) < 3.4);
    if (!tooClose) selected.push(c.target);
  }
  return selected;
}

/**
 * Coordinates target allocation across idle/eligible agents using a utility function
 * balancing priority score, A* travel distance, remaining resources, and duplicate avoidance.
 */
export function allocateTargetsToAgents(
  grid: SimulationGridData,
  agents: FirefightingAgent[],
  targets: PriorityTarget[],
  config: AgentCoordinationConfig,
  tick: number
): { agents: FirefightingAgent[]; targets: PriorityTarget[] } {
  const updatedTargets = targets.map((t) => ({ ...t, assignedAgentId: null as string | null }));
  const updatedAgents = agents.map((a) => ({ ...a }));

  // Preserve active manual overrides and currently suppressing assignments first
  const claimedPoints: { x: number; y: number }[] = [];
  for (const a of updatedAgents) {
    if (
      a.assignedTarget &&
      (a.manualOverride || a.status === 'suppressing' || (a.status === 'en_route' && a.path.length > 0))
    ) {
      claimedPoints.push({ x: a.assignedTarget.x, y: a.assignedTarget.y });
      const matching = updatedTargets.find(
        (t) => Math.hypot(t.x - a.assignedTarget!.x, t.y - a.assignedTarget!.y) < 2.2 && !t.assignedAgentId
      );
      if (matching) matching.assignedAgentId = a.id;
    }
  }

  if (!config.autonomousEnabled) {
    return { agents: updatedAgents, targets: updatedTargets };
  }

  // Eligible agents awaiting autonomous assignment
  const eligibleAgents = updatedAgents.filter(
    (a) =>
      a.status === 'idle' &&
      !a.manualOverride &&
      a.cooldownRemaining === 0 &&
      (a.type === 'recon_drone' ||
        (a.waterCapacity > 0 &&
          a.remainingResources > 0 &&
          a.remainingResources >= a.resourceCostPerIntervention))
  );

  // Score (agent, target) pairs greedily to prevent duplicate piling on one cell
  for (const agent of eligibleAgents) {
    let bestTarget: PriorityTarget | null = null;
    let bestUtility = -Infinity;

    for (const target of updatedTargets) {
      if (target.assignedAgentId) continue;

      // Recon drone specializes in high-risk unburned monitoring; suppression units prefer active fire
      if (agent.type !== 'recon_drone' && !target.isBurning && target.priorityScore < 65) {
        continue;
      }

      const tooCloseToClaimed = claimedPoints.some(
        (cp) => Math.hypot(cp.x - target.x, cp.y - target.y) < config.minTargetSpacing
      );
      const duplicatePenalty = tooCloseToClaimed ? 38 : 0;

      const dist = Math.hypot(agent.position.x - target.x, agent.position.y - target.y);
      const travelSteps = dist / Math.max(1, agent.movementSpeed);
      const resourceRatio =
        agent.waterCapacity > 0 ? agent.remainingResources / agent.waterCapacity : 1;

      const aerialBonus = isAerialUnit(agent.type) && target.priorityScore >= 75 ? 10 : 0;
      const fireFocusBonus = agent.type === 'recon_drone' ? (target.isBurning ? -8 : 14) : target.isBurning ? 18 : 0;

      const utility =
        target.priorityScore +
        fireFocusBonus +
        aerialBonus +
        resourceRatio * 12 -
        travelSteps * 6.5 -
        duplicatePenalty;

      if (utility > bestUtility) {
        bestUtility = utility;
        bestTarget = target;
      }
    }

    if (bestTarget) {
      const path = findPathAStar(grid, agent.type, agent.position, {
        x: bestTarget.x,
        y: bestTarget.y,
      });
      bestTarget.assignedAgentId = agent.id;
      claimedPoints.push({ x: bestTarget.x, y: bestTarget.y });

      agent.assignedTarget = {
        x: bestTarget.x,
        y: bestTarget.y,
        priorityScore: bestTarget.priorityScore,
        riskClass: bestTarget.riskClass,
        reason: bestTarget.reason,
        assignedAtTick: tick,
      };
      const distToTarget = Math.hypot(agent.position.x - bestTarget.x, agent.position.y - bestTarget.y);
      const withinRange = distToTarget <= Math.max(1.2, agent.operationalRange);
      agent.path = path;
      agent.status =
        path.length === 0 && withinRange
          ? 'suppressing'
          : path.length === 0
            ? 'idle'
            : 'en_route';
    }
  }

  return { agents: updatedAgents, targets: updatedTargets };
}
