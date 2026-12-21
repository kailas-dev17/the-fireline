import {
  CellState,
  GRID_SIZE,
  type EnvironmentalParams,
  type SimulationGridData,
} from '../types/fireline.ts';
import { idx, inBounds } from '../engine/gridInit.ts';
import { NEIGHBORS_8 } from '../engine/propagation.ts';
import {
  computeReachabilityMap,
  evaluateTargetReachability,
  findPathAStar,
  isAerialUnit,
  reconstructPathFromMap,
  type ReachabilityMap,
  type TargetReachabilityResult,
} from '../agents/pathfinding.ts';
import {
  estimateCoveredCellsAtTarget,
  getUnitMaxSuppressionCells,
  identifyPriorityTargets,
  isPathStillTraversable,
  type ClaimedCoverageZone,
} from '../agents/targetAllocation.ts';
import {
  compareBurningThreatOrder,
  createThreatEvaluationContext,
  evaluateBurningCellThreat,
  type BurningCellThreat,
} from '../agents/threatScoring.ts';
import type {
  AgentCoordinationConfig,
  FirefightingAgent,
  PriorityTarget,
} from '../agents/types.ts';
import type { FeatureVector, GridPredictionSummary } from '../predictive/types.ts';
import { solveHungarianAssignment } from './hungarian.ts';
import type { AllocationStrategy } from './types.ts';

/**
 * Finds active burning perimeter cells (falling back to interior burning cells
 * if no perimeter cells exist) for the conventional baseline nearest-fire strategy.
 */
function findActiveBurningCells(grid: SimulationGridData): Array<{ x: number; y: number; burnTimer: number; isPerimeter: boolean }> {
  const perimeter: Array<{ x: number; y: number; burnTimer: number; isPerimeter: boolean }> = [];
  const interior: Array<{ x: number; y: number; burnTimer: number; isPerimeter: boolean }> = [];

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, y);
      if (grid.states[i] !== CellState.Burning) continue;

      let touchesUnburned = false;
      for (const n of NEIGHBORS_8) {
        const nx = x + n.dx;
        const ny = y + n.dy;
        if (inBounds(nx, ny) && grid.states[idx(nx, ny)] === CellState.Unburned) {
          touchesUnburned = true;
          break;
        }
      }

      const rec = { x, y, burnTimer: grid.burnTimer[i] ?? 1, isPerimeter: touchesUnburned };
      if (touchesUnburned) perimeter.push(rec);
      else interior.push(rec);
    }
  }

  return perimeter.length > 0 ? perimeter : interior;
}

/**
 * Collects unique unburned perimeter cells adjacent to active burning cells for
 * baseline perimeter reconnaissance without relying on predictive scoring.
 */
function findPerimeterScoutingCells(
  grid: SimulationGridData,
  burningCells: Array<{ x: number; y: number }>
): Array<{ x: number; y: number; isBurning: boolean }> {
  const seen = new Set<string>();
  const perimeterUnburned: Array<{ x: number; y: number; isBurning: boolean }> = [];

  for (const b of burningCells) {
    for (const n of NEIGHBORS_8) {
      const nx = b.x + n.dx;
      const ny = b.y + n.dy;
      if (!inBounds(nx, ny)) continue;
      if (grid.states[idx(nx, ny)] !== CellState.Unburned) continue;
      const key = `${nx},${ny}`;
      if (seen.has(key)) continue;
      seen.add(key);
      perimeterUnburned.push({ x: nx, y: ny, isBurning: false });
    }
  }

  if (perimeterUnburned.length > 0) return perimeterUnburned;
  return burningCells.map((b) => ({ x: b.x, y: b.y, isBurning: true }));
}

/**
 * BASELINE STRATEGY:
 * Conventional nearest-active-fire assignment.
 * - Uses no predictive risk scoring, wind alignment, asset vulnerability, or global matching.
 * - Assigns each eligible idle water-carrying suppression agent sequentially to the nearest
 *   burning cell not already assigned to another suppression unit.
 * - Routes recon_drone scouts independently onto perimeter scouting cells so drones never
 *   occupy active-fire suppression slots or block water-carrying units via `takenKeys`.
 * - Uses identical A* pathfinding, movement speed, resource capacity, and cooldown rules.
 */
export function allocateBaselineNearest(
  grid: SimulationGridData,
  agents: FirefightingAgent[],
  tick: number
): { agents: FirefightingAgent[]; targets: PriorityTarget[] } {
  const updatedAgents = agents.map((a) => ({ ...a }));
  const burningCells = findActiveBurningCells(grid);

  // `takenKeys` tracks active-fire cells claimed strictly by suppression-capable units
  const takenKeys = new Set<string>();
  const reconTakenKeys = new Set<string>();

  for (const a of updatedAgents) {
    if (a.assignedTarget && (a.status === 'suppressing' || (a.status === 'en_route' && a.path.length > 0))) {
      const tIdx = idx(a.assignedTarget.x, a.assignedTarget.y);
      const st = grid.states[tIdx];
      if (a.type === 'recon_drone') {
        if (st === CellState.Unburned || st === CellState.Burning) {
          reconTakenKeys.add(`${a.assignedTarget.x},${a.assignedTarget.y}`);
        } else {
          a.assignedTarget = null;
          a.path = [];
          if (a.cooldownRemaining === 0) a.status = 'idle';
        }
      } else if (st === CellState.Burning) {
        takenKeys.add(`${a.assignedTarget.x},${a.assignedTarget.y}`);
      } else {
        // Target already burned out or extinguished; free suppression unit to find next nearest fire
        a.assignedTarget = null;
        a.path = [];
        if (a.cooldownRemaining === 0) a.status = 'idle';
      }
    }
  }

  const eligibleSuppressionAgents = updatedAgents.filter(
    (a) =>
      a.status === 'idle' &&
      !a.manualOverride &&
      a.cooldownRemaining === 0 &&
      a.type !== 'recon_drone' &&
      a.waterCapacity > 0 &&
      a.remainingResources >= a.resourceCostPerIntervention
  );

  for (const agent of eligibleSuppressionAgents) {
    if (burningCells.length === 0) break;

    let best: (typeof burningCells)[number] | null = null;
    let bestDist = Infinity;

    for (const c of burningCells) {
      const key = `${c.x},${c.y}`;
      if (takenKeys.has(key)) continue;
      const d = Math.hypot(agent.position.x - c.x, agent.position.y - c.y);
      if (d < bestDist || (d === bestDist && c.x < (best?.x ?? 999))) {
        bestDist = d;
        best = c;
      }
    }

    // Fallback to nearest burning cell if fewer burning cells than suppression agents
    if (!best) {
      for (const c of burningCells) {
        const d = Math.hypot(agent.position.x - c.x, agent.position.y - c.y);
        if (d < bestDist) {
          bestDist = d;
          best = c;
        }
      }
    }

    if (best) {
      const path = findPathAStar(grid, agent.type, agent.position, { x: best.x, y: best.y });
      if (path.length === 0 && Math.hypot(agent.position.x - best.x, agent.position.y - best.y) > Math.max(1.5, agent.operationalRange)) {
        // Unreachable across barrier for ground unit
        continue;
      }
      takenKeys.add(`${best.x},${best.y}`);
      agent.assignedTarget = {
        x: best.x,
        y: best.y,
        priorityScore: 50,
        riskClass: 'HIGH',
        reason: 'Baseline nearest active fire',
        assignedAtTick: tick,
        initialDispatchTick: tick,
      };
      agent.path = path;
      agent.status = path.length === 0 ? 'suppressing' : 'en_route';
    }
  }

  // Assign recon_drone scouts independently without occupying suppression slots
  const eligibleReconAgents = updatedAgents.filter(
    (a) =>
      a.status === 'idle' &&
      !a.manualOverride &&
      a.cooldownRemaining === 0 &&
      a.type === 'recon_drone'
  );

  if (eligibleReconAgents.length > 0 && burningCells.length > 0) {
    const scoutingCells = findPerimeterScoutingCells(grid, burningCells);
    for (const drone of eligibleReconAgents) {
      let bestScout: (typeof scoutingCells)[number] | null = null;
      let bestDist = Infinity;

      for (const sc of scoutingCells) {
        const key = `${sc.x},${sc.y}`;
        if (reconTakenKeys.has(key)) continue;
        const d = Math.hypot(drone.position.x - sc.x, drone.position.y - sc.y);
        if (d < bestDist || (d === bestDist && sc.x < (bestScout?.x ?? 999))) {
          bestDist = d;
          bestScout = sc;
        }
      }

      if (!bestScout) {
        for (const sc of scoutingCells) {
          const d = Math.hypot(drone.position.x - sc.x, drone.position.y - sc.y);
          if (d < bestDist) {
            bestDist = d;
            bestScout = sc;
          }
        }
      }

      if (bestScout) {
        const path = findPathAStar(grid, drone.type, drone.position, {
          x: bestScout.x,
          y: bestScout.y,
        });
        reconTakenKeys.add(`${bestScout.x},${bestScout.y}`);
        drone.assignedTarget = {
          x: bestScout.x,
          y: bestScout.y,
          priorityScore: 45,
          riskClass: 'MODERATE',
          reason: bestScout.isBurning
            ? 'Baseline fire-front reconnaissance'
            : 'Baseline perimeter reconnaissance',
          assignedAtTick: tick,
          initialDispatchTick: tick,
        };
        drone.path = path;
        drone.status = path.length === 0 ? 'suppressing' : 'en_route';
      }
    }
  }

  const pseudoTargets: PriorityTarget[] = burningCells.slice(0, 18).map((c) => ({
    x: c.x,
    y: c.y,
    priorityScore: 50,
    riskClass: 'HIGH',
    isBurning: true,
    distanceToFireM: 0,
    assetThreatBonus: 0,
    reason: 'Active fire (baseline)',
    assignedAgentId:
      updatedAgents.find(
        (a) =>
          a.type !== 'recon_drone' &&
          a.assignedTarget &&
          a.assignedTarget.x === c.x &&
          a.assignedTarget.y === c.y
      )?.id ?? null,
  }));

  for (const a of updatedAgents) {
    if (a.type !== 'recon_drone' || !a.assignedTarget) continue;
    const alreadyListed = pseudoTargets.some(
      (t) => t.x === a.assignedTarget!.x && t.y === a.assignedTarget!.y
    );
    if (!alreadyListed) {
      pseudoTargets.push({
        x: a.assignedTarget.x,
        y: a.assignedTarget.y,
        priorityScore: a.assignedTarget.priorityScore,
        riskClass: a.assignedTarget.riskClass,
        isBurning: grid.states[idx(a.assignedTarget.x, a.assignedTarget.y)] === CellState.Burning,
        distanceToFireM: 0,
        assetThreatBonus: 0,
        reason: a.assignedTarget.reason,
        assignedAgentId: a.id,
      });
    }
  }

  return { agents: updatedAgents, targets: pseudoTargets };
}

const HUNGARIAN_MAX_ACCEPTABLE_COST = 100_000;
const MAX_FINITE_ASSIGNMENT_COST = 950;

// Dynamic en-route reassignment hysteresis parameters (deterministic anti-oscillation)
const HYSTERESIS_MIN_COST_MARGIN = 14;
const REASSIGNMENT_COOLDOWN_TICKS = 3;
const HYSTERESIS_RECENT_SWITCH_EXTRA_PCT = 15;
const HYSTERESIS_RECENT_SWITCH_EXTRA_MARGIN = 14;
const HYSTERESIS_PINGPONG_TICKS = 5;
const HYSTERESIS_PINGPONG_EXTRA_MARGIN = 18;

// Local helper removed: shared `isPathStillTraversable` imported from `../agents/targetAllocation.ts`

/**
 * Computes assignment cost C(agent, targetSlot) for the Hungarian global optimiser.
 * Lower cost = higher utility assignment.
 *
 * Incorporates:
 *  - Actual terrain-weighted A-star / Dijkstra path cost (or Infinity if unreachable)
 *  - Predicted wildfire risk score & active fire intensity (burn timer / nearby cluster)
 *  - Unit capability match (operational range, suppression power, max cell capacity)
 *  - Agent remaining water capacity & resource consumption efficiency
 *  - Vulnerable asset threat & downwind spread alignment
 *  - Progressive slot-stacking & duplicate spacing penalty for capacity-aware matching
 */
export function computeAssignmentCost(options: {
  agent: FirefightingAgent;
  target: PriorityTarget;
  grid: SimulationGridData;
  featureVectors: FeatureVector[];
  claimedPoints: Array<{ x: number; y: number }>;
  minTargetSpacing: number;
  pathCost?: number;
  stepCount?: number;
  existingClaimsNear?: number;
  slotIndex?: number;
  threat?: BurningCellThreat;
  claimedZones?: ClaimedCoverageZone[];
  excludeAgentId?: string;
}): number {
  const {
    agent,
    target,
    grid,
    featureVectors,
    claimedPoints,
    minTargetSpacing,
    pathCost,
    stepCount,
    existingClaimsNear,
    slotIndex = 0,
    threat,
    claimedZones,
    excludeAgentId,
  } = options;

  const effectiveDist =
    pathCost !== undefined
      ? pathCost
      : Math.hypot(agent.position.x - target.x, agent.position.y - target.y);

  if (!Number.isFinite(effectiveDist)) {
    return Infinity;
  }

  const ti = idx(target.x, target.y);
  const fv = featureVectors[ti];
  const burnTimer = grid.burnTimer[ti] ?? 0;

  const discreteSteps = stepCount !== undefined ? stepCount : Math.ceil(effectiveDist);
  const etaTicks = Math.ceil(discreteSteps / Math.max(1, Math.round(agent.movementSpeed)));
  const remainingRatio =
    agent.waterCapacity > 0 ? agent.remainingResources / agent.waterCapacity : 1;

  // Expected burning cells within agent operational range around target
  const rangeInt = Math.max(1, Math.ceil(agent.operationalRange));
  let nearbyBurning = 0;
  for (let dy = -rangeInt; dy <= rangeInt; dy++) {
    for (let dx = -rangeInt; dx <= rangeInt; dx++) {
      const nx = target.x + dx;
      const ny = target.y + dy;
      if (!inBounds(nx, ny)) continue;
      if (Math.hypot(dx, dy) <= agent.operationalRange && grid.states[idx(nx, ny)] === CellState.Burning) {
        nearbyBurning++;
      }
    }
  }

  const maxCellsForType = getUnitMaxSuppressionCells(agent.type);

  const overlapInfo = claimedZones
    ? estimateCoveredCellsAtTarget({
        targetX: target.x,
        targetY: target.y,
        unitRange: agent.operationalRange,
        unitEtaTicks: etaTicks,
        claimedZones,
        minTargetSpacing,
        excludeAgentId,
      })
    : {
        overlappingUnits:
          existingClaimsNear !== undefined
            ? existingClaimsNear
            : claimedPoints.filter(
                (cp) => Math.hypot(cp.x - target.x, cp.y - target.y) < minTargetSpacing
              ).length,
        coveredCellsEstimate:
          (existingClaimsNear !== undefined
            ? existingClaimsNear
            : claimedPoints.filter(
                (cp) => Math.hypot(cp.x - target.x, cp.y - target.y) < minTargetSpacing
              ).length) * 3,
      };

  const uncoveredBurning = Math.max(
    0,
    nearbyBurning - Math.floor(overlapInfo.coveredCellsEstimate)
  );
  const effectiveFireCells =
    agent.type === 'recon_drone' || !target.isBurning
      ? 0
      : overlapInfo.overlappingUnits === 0 && slotIndex === 0
        ? nearbyBurning
        : uncoveredBurning;

  // Reward high-capacity/high-power units hitting uncovered intense clusters cleanly
  const waterEfficiency =
    agent.type === 'recon_drone'
      ? target.isBurning
        ? -6
        : 18
      : agent.resourceCostPerIntervention > 0
        ? Math.min(28, (effectiveFireCells * 5.0) / Math.max(0.6, agent.resourceCostPerIntervention / 25))
        : 0;

  const capabilityImpact =
    agent.type === 'recon_drone' || !target.isBurning
      ? 0
      : Math.min(effectiveFireCells, maxCellsForType) * agent.suppressionPower * 3.8 +
        (agent.type === 'air_tanker' && uncoveredBurning >= 4 ? 10 : 0);

  // Forward-spread escape probability & persistence instead of saturated windAlign=1
  const intensityReward = target.isBurning
    ? threat
      ? Math.min(
          18,
          threat.escapeProb * 12 +
            (threat.unburnedNeighborCount > 0 ? Math.min(6, burnTimer * 0.6) : 0)
        )
      : Math.min(18, burnTimer * 1.4 + nearbyBurning * 1.2)
    : 0;
  const riskReward = (threat ? threat.rawThreatScore : target.priorityScore) * 0.88;
  const assetReward = target.assetThreatBonus * 1.18;
  const propagationReward = threat
    ? threat.escapeProb * 14 + threat.downwindFuelContinuity * 10
    : Math.max(0, fv?.windDirectionAlignment ?? 0) * 14 + (fv?.vegetationDensity ?? 0) * 9;

  // Match fast aerial units cleanly and reserve air tanker drops for high-density fronts when ground units match ETA
  const mobilityFit = isAerialUnit(agent.type)
    ? 6 + (target.priorityScore >= 72 ? 8 : 0)
    : etaTicks <= 3
      ? 8
      : -4;

  // Penalize dispatches likely to arrive after a low-spread fire burns out
  const staleArrivalPenalty =
    target.isBurning && agent.type !== 'recon_drone' && burnTimer > 0 && burnTimer <= etaTicks
      ? threat && threat.escapeProb < 0.3 && nearbyBurning <= 2
        ? 36
        : nearbyBurning <= 1
          ? 24
          : 8
      : 0;

  // Encourage agents with high remaining capacity & overhead/perimeter suppression kill power
  const effectiveKillPower =
    agent.type !== 'recon_drone' && target.isBurning
      ? agent.suppressionPower * (isAerialUnit(agent.type) ? 1.0 : 0.62) * 26
      : 0;
  const capacityFit = remainingRatio * 14 + effectiveKillPower;

  // True ETA travel ticks + terrain path cost
  const travelCost = etaTicks * 10.5 + effectiveDist * 0.4;

  // Radius-aware coverage overlap & slot stacking penalty
  const crowdLevel = overlapInfo.overlappingUnits + Math.max(0, slotIndex);
  let stackingPenalty = 0;
  if (crowdLevel > 0) {
    if (agent.type !== 'recon_drone' && uncoveredBurning <= 0) {
      stackingPenalty = 68 + (crowdLevel - 1) * 30;
    } else if (uncoveredBurning >= 3 && target.priorityScore >= 78) {
      stackingPenalty = 14 + (crowdLevel - 1) * 20;
    } else {
      stackingPenalty = 36 + (crowdLevel - 1) * 24;
    }
  }

  const nonBurningPenalty =
    agent.type !== 'recon_drone' && !target.isBurning ? 34 : 0;

  const utility =
    riskReward +
    intensityReward +
    assetReward +
    propagationReward +
    waterEfficiency +
    capabilityImpact +
    mobilityFit +
    capacityFit -
    travelCost -
    staleArrivalPenalty -
    nonBurningPenalty;

  return Math.min(MAX_FINITE_ASSIGNMENT_COST, Math.max(0, 400 - utility + stackingPenalty));
}

/**
 * OPTIMISED STRATEGY:
 * Capacity-aware, reachability-enforced Hungarian resource allocation.
 * - Precomputes terrain-constrained reachability maps (single-pass Dijkstra for ground,
 *   straight-line flight for aerial) so unreachable pairs receive Infinity cost pre-match.
 * - Expands active target slots proportionally when active fires < eligible suppression
 *   units (or when terrain partitions isolate units), guaranteeing no reachable unit
 *   remains unnecessarily idle.
 * - Isolates recon_drone reconnaissance onto predictive/perimeter intelligence targets so
 *   drones never compete with suppression units for fire slots.
 */
export function allocateOptimizedHungarian(
  grid: SimulationGridData,
  agents: FirefightingAgent[],
  prediction: GridPredictionSummary,
  featureVectors: FeatureVector[],
  config: AgentCoordinationConfig,
  tick: number,
  params?: EnvironmentalParams
): { agents: FirefightingAgent[]; targets: PriorityTarget[] } {
  const updatedAgents = agents.map((a) => ({ ...a }));
  const burningCells = findActiveBurningCells(grid);
  const threatCtx = createThreatEvaluationContext(grid, featureVectors, prediction, params);
  const threatByCoord = new Map<string, BurningCellThreat>();

  // Score every active burning cell using forward spread probabilities, fuel continuity, and monitored asset threat
  const scoredActive: Array<{ target: PriorityTarget; threat: BurningCellThreat }> = burningCells.map((c) => {
    const i = idx(c.x, c.y);
    const riskIdx = prediction.riskClassGrid[i] ?? 2;
    const threat = evaluateBurningCellThreat(c.x, c.y, threatCtx);
    threatByCoord.set(`${c.x},${c.y}`, threat);

    return {
      target: {
        x: c.x,
        y: c.y,
        priorityScore: threat.priorityScore,
        riskClass: riskIdx >= 3 ? 'CRITICAL' : riskIdx === 2 ? 'HIGH' : riskIdx === 1 ? 'MODERATE' : 'LOW',
        isBurning: true,
        distanceToFireM: 0,
        assetThreatBonus: threat.assetThreatBonus,
        reason: threat.reason,
        assignedAgentId: null,
      },
      threat,
    };
  });

  // Sort deterministically by physical threat & spread metrics (never grid scan order)
  scoredActive.sort((a, b) =>
    compareBurningThreatOrder(
      { x: a.target.x, y: a.target.y, threat: a.threat },
      { x: b.target.x, y: b.target.y, threat: b.threat }
    )
  );
  const activeTargets: PriorityTarget[] = scoredActive.map((s) => s.target);

  const countLocalBurning = (cx: number, cy: number, radius = 2.6): number => {
    let cnt = 0;
    const r = Math.ceil(radius);
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        const nx = cx + dx;
        const ny = cy + dy;
        if (inBounds(nx, ny) && Math.hypot(dx, dy) <= radius && grid.states[idx(nx, ny)] === CellState.Burning) {
          cnt++;
        }
      }
    }
    return cnt;
  };

  const selectedActive: PriorityTarget[] = [];
  for (const t of activeTargets) {
    if (selectedActive.length >= 28) break;
    if (!selectedActive.some((s) => Math.hypot(s.x - t.x, s.y - t.y) < 1.9)) {
      selectedActive.push(t);
    }
  }
  if (selectedActive.length < Math.min(10, activeTargets.length)) {
    for (const t of activeTargets) {
      if (selectedActive.length >= 14) break;
      if (!selectedActive.some((s) => s.x === t.x && s.y === t.y)) {
        selectedActive.push(t);
      }
    }
  }

  // Predictive unburned risk targets used strictly by recon_drone units
  const predictiveTargets = identifyPriorityTargets(grid, prediction, featureVectors, 16, params).filter(
    (t) => !t.isBurning
  );

  // Map active targets by coordinate so every valid en-route target can always be found
  const activeTargetByCoord = new Map<string, PriorityTarget>();
  for (const t of activeTargets) {
    activeTargetByCoord.set(`${t.x},${t.y}`, t);
  }

  // 1. Validate existing assignments:
  //    - Immediately free units whose target burned out or was extinguished.
  //    - Keep suppressing units, manual overrides, and non-reconsiderable units locked in
  //      claimedSuppressionZones so they do not get disrupted.
  //    - Reconsider eligible non-manual en_route suppression units jointly in Hungarian
  //      matching while excluding self-coverage via excludeAgentId.
  //    - Keep recon_drone claims strictly separate from suppression claims.
  const claimedSuppressionPoints: Array<{ x: number; y: number }> = [];
  const claimedSuppressionZones: ClaimedCoverageZone[] = [];
  const claimedReconPoints: Array<{ x: number; y: number }> = [];
  const primaryAssignedSuppression = new Map<string, string>();
  const primaryAssignedRecon = new Map<string, string>();
  const eligibleEnRouteIds = new Set<string>();

  for (const a of updatedAgents) {
    if (a.assignedTarget && !a.manualOverride) {
      const ti = idx(a.assignedTarget.x, a.assignedTarget.y);
      const st = grid.states[ti];
      const stillValid =
        a.type === 'recon_drone'
          ? st === CellState.Unburned || st === CellState.Burning
          : st === CellState.Burning;

      if (!stillValid) {
        a.assignedTarget = null;
        a.path = [];
        if (a.cooldownRemaining === 0 && a.status !== 'refilling') a.status = 'idle';
        continue;
      }

      if (a.type === 'recon_drone') {
        if (a.status === 'suppressing' || (a.status === 'en_route' && a.path.length > 0)) {
          const key = `${a.assignedTarget.x},${a.assignedTarget.y}`;
          claimedReconPoints.push({ x: a.assignedTarget.x, y: a.assignedTarget.y });
          if (!primaryAssignedRecon.has(key)) primaryAssignedRecon.set(key, a.id);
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

        // Ensure the en-route unit's existing burning target is NEVER dropped by the
        // candidate cap or perimeter-only filtering.
        const tKey = `${a.assignedTarget.x},${a.assignedTarget.y}`;
        let existingTarget = activeTargetByCoord.get(tKey);
        if (!existingTarget) {
          const riskIdx = prediction.riskClassGrid[ti] ?? 2;
          const threat = evaluateBurningCellThreat(a.assignedTarget.x, a.assignedTarget.y, threatCtx);
          threatByCoord.set(tKey, threat);
          existingTarget = {
            x: a.assignedTarget.x,
            y: a.assignedTarget.y,
            priorityScore: threat.priorityScore,
            riskClass: riskIdx >= 3 ? 'CRITICAL' : riskIdx === 2 ? 'HIGH' : riskIdx === 1 ? 'MODERATE' : 'LOW',
            isBurning: true,
            distanceToFireM: 0,
            assetThreatBonus: threat.assetThreatBonus,
            reason: threat.reason,
            assignedAgentId: null,
          };
          activeTargetByCoord.set(tKey, existingTarget);
        }
        if (!selectedActive.some((s) => s.x === existingTarget!.x && s.y === existingTarget!.y)) {
          selectedActive.push(existingTarget);
        }
        claimedSuppressionPoints.push({ x: a.assignedTarget.x, y: a.assignedTarget.y });
        claimedSuppressionZones.push({
          agentId: a.id,
          x: a.assignedTarget.x,
          y: a.assignedTarget.y,
          operationalRange: a.operationalRange,
          maxCells: getUnitMaxSuppressionCells(a.type),
          etaTicks,
        });
      } else if (a.status === 'suppressing' || (a.status === 'en_route' && a.path.length > 0)) {
        const key = `${a.assignedTarget.x},${a.assignedTarget.y}`;
        claimedSuppressionPoints.push({ x: a.assignedTarget.x, y: a.assignedTarget.y });
        claimedSuppressionZones.push({
          agentId: a.id,
          x: a.assignedTarget.x,
          y: a.assignedTarget.y,
          operationalRange: a.operationalRange,
          maxCells: getUnitMaxSuppressionCells(a.type),
          etaTicks: a.status === 'suppressing' ? 0 : etaTicks,
        });
        if (!primaryAssignedSuppression.has(key)) primaryAssignedSuppression.set(key, a.id);
      }
    } else if (a.assignedTarget && a.manualOverride && a.type !== 'recon_drone') {
      const key = `${a.assignedTarget.x},${a.assignedTarget.y}`;
      claimedSuppressionPoints.push({ x: a.assignedTarget.x, y: a.assignedTarget.y });
      claimedSuppressionZones.push({
        agentId: a.id,
        x: a.assignedTarget.x,
        y: a.assignedTarget.y,
        operationalRange: a.operationalRange,
        maxCells: getUnitMaxSuppressionCells(a.type),
        etaTicks: a.status === 'suppressing' ? 0 : Math.ceil(a.path.length / Math.max(1, Math.round(a.movementSpeed))),
      });
      if (!primaryAssignedSuppression.has(key)) primaryAssignedSuppression.set(key, a.id);
    }
  }

  // 2. Partition eligible suppression units (idle + eligible en_route) vs idle recon_drone units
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

  const eligibleReconAgents = updatedAgents.filter(
    (a) =>
      a.type === 'recon_drone' &&
      a.status === 'idle' &&
      !a.manualOverride &&
      a.cooldownRemaining === 0
  );

  const spacingThreshold = Math.min(Math.max(1.5, config.minTargetSpacing), 3.0);
  const rawThresholdPct = Number(config.reassignmentThresholdPct);
  const thresholdPct = Number.isFinite(rawThresholdPct)
    ? Math.max(0, Math.min(100, rawThresholdPct))
    : 20;
  const thresholdRatio = thresholdPct / 100;

  // Snapshot original en-route assignments so failed/invalid switches safely retain them
  const previousEnRouteSnapshots = new Map<
    string,
    {
      assignedTarget: NonNullable<FirefightingAgent['assignedTarget']>;
      path: FirefightingAgent['path'];
    }
  >();
  for (const agent of eligibleSuppressionAgents) {
    if (agent.status === 'en_route' && agent.assignedTarget) {
      previousEnRouteSnapshots.set(agent.id, {
        assignedTarget: { ...agent.assignedTarget },
        path: agent.path.map((p) => ({ ...p })),
      });
    }
  }

  // 3. Capacity-aware, reachability-enforced Hungarian matching (with dynamic en-route reassignment)
  if (eligibleSuppressionAgents.length > 0 && selectedActive.length > 0) {
    const reachMaps: ReachabilityMap[] = eligibleSuppressionAgents.map((a) =>
      computeReachabilityMap(grid, a.type, a.position)
    );

    // If a ground unit cannot reach any cell in the capped selectedActive subset, rescue at least
    // one reachable burning cell from remaining activeTargets before building slots.
    if (activeTargets.length > selectedActive.length) {
      const selectedCoords = new Set(selectedActive.map((t) => `${t.x},${t.y}`));
      for (let ai = 0; ai < eligibleSuppressionAgents.length; ai++) {
        const agent = eligibleSuppressionAgents[ai];
        const map = reachMaps[ai];
        const hasAnyInSelected = selectedActive.some(
          (t) => evaluateTargetReachability(map, t, agent.operationalRange).reachable
        );
        if (!hasAnyInSelected) {
          let bestFallback: { target: PriorityTarget; cost: number } | null = null;
          for (const candidate of activeTargets) {
            if (selectedCoords.has(`${candidate.x},${candidate.y}`)) continue;
            const r = evaluateTargetReachability(map, candidate, agent.operationalRange);
            if (r.reachable && (!bestFallback || r.pathCost < bestFallback.cost)) {
              bestFallback = { target: candidate, cost: r.pathCost };
            }
          }
          if (bestFallback) {
            selectedActive.push(bestFallback.target);
            selectedCoords.add(`${bestFallback.target.x},${bestFallback.target.y}`);
          }
        }
      }
    }

    const numAgents = eligibleSuppressionAgents.length;
    const numTargets = selectedActive.length;
    const reachMatrix: TargetReachabilityResult[][] = eligibleSuppressionAgents.map((agent, ai) =>
      selectedActive.map((target) =>
        evaluateTargetReachability(reachMaps[ai], target, agent.operationalRange)
      )
    );

    const reachersPerTarget = new Array<number>(numTargets).fill(0);
    const reachableTargetsPerAgent = new Array<number>(numAgents).fill(0);
    for (let ai = 0; ai < numAgents; ai++) {
      for (let ti = 0; ti < numTargets; ti++) {
        if (reachMatrix[ai][ti].reachable) {
          reachersPerTarget[ti]++;
          reachableTargetsPerAgent[ai]++;
        }
      }
    }

    // Determine whether strict 1-to-1 matching already covers every reachable agent, or whether
    // targets need duplicated capacity slots (when fires < units or terrain isolates ground units).
    const needSlotExpansion =
      numTargets < numAgents ||
      reachableTargetsPerAgent.some((cnt) => cnt > 0 && cnt < numAgents);

    // Track which targets are needed by reach-constrained agents so we only expand slots where useful
    const targetNeededByConstrainedAgent = new Array<boolean>(numTargets).fill(false);
    if (needSlotExpansion && numTargets >= numAgents) {
      for (let ai = 0; ai < numAgents; ai++) {
        if (reachableTargetsPerAgent[ai] > 0 && reachableTargetsPerAgent[ai] < numAgents) {
          for (let ti = 0; ti < numTargets; ti++) {
            if (reachMatrix[ai][ti].reachable) {
              targetNeededByConstrainedAgent[ti] = true;
            }
          }
        }
      }
    }

    /**
     * Mathematical Comparison for En-Route Reassignment (Minimization Convention):
     *  - Let C_cur = C(agent, t_current) >= 0 be the assignment cost of keeping the unit's
     *    existing burning target using its remaining terrain-weighted path cost from agent.position
     *    (with the unit's own self-claim excluded so it never self-penalizes),
     *    or Infinity if t_current became unreachable due to wildfire spread.
     *  - Let C_new = C(agent, t_candidate, slotIndex) >= 0 be the assignment cost of switching
     *    to a different reachable target slot from agent.position.
     *  - Because C = clamp(400 - utility + stackingPenalty, 0, 950), lower cost = higher utility.
     *  - A switch from t_current to t_candidate is permitted iff:
     *      (C_cur - C_new) / C_cur >= effectiveThresholdRatio
     *      AND (C_cur - C_new) >= effectiveHysteresisMargin
     *    where effectiveThresholdRatio = tau + recentSwitchPenalty (+ pingPongPenalty),
     *    and effectiveHysteresisMargin prevents alternating between similarly scored targets.
     */
    const currentEnRouteCostByAgent = new Array<number>(numAgents).fill(Infinity);
    const hasValidSwitchByAgent = new Array<boolean>(numAgents).fill(false);

    for (let ai = 0; ai < numAgents; ai++) {
      const agent = eligibleSuppressionAgents[ai];
      const prevSnap = previousEnRouteSnapshots.get(agent.id);
      if (!prevSnap) continue;

      const curIdx = selectedActive.findIndex(
        (t) => t.x === prevSnap.assignedTarget.x && t.y === prevSnap.assignedTarget.y
      );
      if (curIdx === -1) continue;

      const curReach = reachMatrix[ai][curIdx];
      if (!curReach.reachable) {
        currentEnRouteCostByAgent[ai] = Infinity;
        hasValidSwitchByAgent[ai] = selectedActive.some(
          (t, ti) => ti !== curIdx && reachMatrix[ai][ti].reachable
        );
        continue;
      }

      const curTarget = selectedActive[curIdx];
      const curClaimsExclSelf = Math.max(
        0,
        claimedSuppressionPoints.filter(
          (cp) => Math.hypot(cp.x - curTarget.x, cp.y - curTarget.y) < spacingThreshold
        ).length - 1
      );

      const curCost = computeAssignmentCost({
        agent,
        target: curTarget,
        grid,
        featureVectors,
        claimedPoints: claimedSuppressionPoints,
        minTargetSpacing: spacingThreshold,
        pathCost: curReach.pathCost,
        stepCount: curReach.stepCount,
        existingClaimsNear: curClaimsExclSelf,
        slotIndex: 0,
        threat: threatByCoord.get(`${curTarget.x},${curTarget.y}`),
        claimedZones: claimedSuppressionZones,
        excludeAgentId: agent.id,
      });
      currentEnRouteCostByAgent[ai] = curCost;

      // Pre-check whether any other reachable target passes threshold + hysteresis for this unit
      const ticksSinceAssign = Math.max(0, tick - prevSnap.assignedTarget.assignedAtTick);
      const reassignCount = prevSnap.assignedTarget.reassignmentCount ?? 0;
      const inRecentWindow = reassignCount > 0 && ticksSinceAssign <= REASSIGNMENT_COOLDOWN_TICKS;

      for (let ti = 0; ti < numTargets; ti++) {
        if (ti === curIdx) continue;
        const reach = reachMatrix[ai][ti];
        if (!reach.reachable) continue;
        const target = selectedActive[ti];
        const isReturningToPrev =
          Boolean(prevSnap.assignedTarget.previousTarget) &&
          prevSnap.assignedTarget.previousTarget!.x === target.x &&
          prevSnap.assignedTarget.previousTarget!.y === target.y &&
          ticksSinceAssign <= HYSTERESIS_PINGPONG_TICKS;
        const effectiveThresholdRatio =
          thresholdPct >= 100
            ? 1.0
            : Math.min(
                0.95,
                thresholdRatio +
                  (inRecentWindow ? HYSTERESIS_RECENT_SWITCH_EXTRA_PCT / 100 : 0) +
                  (isReturningToPrev ? 0.1 : 0)
              );
        const effectiveMargin =
          HYSTERESIS_MIN_COST_MARGIN +
          (inRecentWindow ? HYSTERESIS_RECENT_SWITCH_EXTRA_MARGIN : 0) +
          (isReturningToPrev ? HYSTERESIS_PINGPONG_EXTRA_MARGIN : 0);

        const rawClaimsNear = claimedSuppressionPoints.filter(
          (cp) => Math.hypot(cp.x - target.x, cp.y - target.y) < spacingThreshold
        ).length;
        const selfOverlap =
          Math.hypot(prevSnap.assignedTarget.x - target.x, prevSnap.assignedTarget.y - target.y) <
          spacingThreshold
            ? 1
            : 0;
        const candCost = computeAssignmentCost({
          agent,
          target,
          grid,
          featureVectors,
          claimedPoints: claimedSuppressionPoints,
          minTargetSpacing: spacingThreshold,
          pathCost: reach.pathCost,
          stepCount: reach.stepCount,
          existingClaimsNear: Math.max(0, rawClaimsNear - selfOverlap),
          slotIndex: 0,
          threat: threatByCoord.get(`${target.x},${target.y}`),
          claimedZones: claimedSuppressionZones,
          excludeAgentId: agent.id,
        });
        const improvement = curCost - candCost;
        const relImprovement = curCost > 0 ? improvement / curCost : 0;
        if (relImprovement + 1e-9 >= effectiveThresholdRatio && improvement + 1e-9 >= effectiveMargin) {
          hasValidSwitchByAgent[ai] = true;
          break;
        }
      }
    }

    // Lock non-switching en-route units out of Hungarian so they neither get displaced
    // nor alter slot expansion / idle unit flank spacing when no target beats the threshold.
    const activeHungarianAgents: FirefightingAgent[] = [];
    const activeHungarianIndices: number[] = [];
    for (let ai = 0; ai < numAgents; ai++) {
      const agent = eligibleSuppressionAgents[ai];
      const isEnRoute = previousEnRouteSnapshots.has(agent.id);
      if (isEnRoute && !hasValidSwitchByAgent[ai]) {
        const snap = previousEnRouteSnapshots.get(agent.id)!;
        const curIdx = selectedActive.findIndex(
          (t) => t.x === snap.assignedTarget.x && t.y === snap.assignedTarget.y
        );
        if (curIdx !== -1 && reachMatrix[ai][curIdx].reachable && !isPathStillTraversable(grid, agent)) {
          const rerouted = reconstructPathFromMap(reachMaps[ai], reachMatrix[ai][curIdx].stagingIdx);
          if (rerouted.length > 0) agent.path = rerouted;
        }
        const key = `${snap.assignedTarget.x},${snap.assignedTarget.y}`;
        if (!primaryAssignedSuppression.has(key)) {
          primaryAssignedSuppression.set(key, agent.id);
        }
        continue;
      }
      activeHungarianAgents.push(agent);
      activeHungarianIndices.push(ai);
    }

    const hungarianAgentCount = activeHungarianAgents.length;
    const expandedSlots: Array<{
      targetIdx: number;
      target: PriorityTarget;
      slotIndex: number;
      existingClaimsNear: number;
    }> = [];

    if (hungarianAgentCount > 0) {
      const hungarianNeedExpansion =
        numTargets < hungarianAgentCount ||
        activeHungarianIndices.some(
          (ai) => reachableTargetsPerAgent[ai] > 0 && reachableTargetsPerAgent[ai] < hungarianAgentCount
        );
      const hungarianTargetNeededByConstrained = new Array<boolean>(numTargets).fill(false);
      if (hungarianNeedExpansion && numTargets >= hungarianAgentCount) {
        for (const ai of activeHungarianIndices) {
          if (reachableTargetsPerAgent[ai] > 0 && reachableTargetsPerAgent[ai] < hungarianAgentCount) {
            for (let ti = 0; ti < numTargets; ti++) {
              if (reachMatrix[ai][ti].reachable) {
                hungarianTargetNeededByConstrained[ti] = true;
              }
            }
          }
        }
      }

      for (let ti = 0; ti < numTargets; ti++) {
        const reachers = activeHungarianIndices.filter((ai) => reachMatrix[ai][ti].reachable).length;
        if (reachers === 0) continue;

        const target = selectedActive[ti];
        const existingClaimsNear = claimedSuppressionPoints.filter(
          (cp) => Math.hypot(cp.x - target.x, cp.y - target.y) < spacingThreshold
        ).length;

        const localBurning = countLocalBurning(target.x, target.y, 2.8);
        const demandSlots =
          localBurning <= 1 ? 1 : localBurning <= 3 ? 2 : Math.min(3, Math.ceil(localBurning / 3));

        let slotCount = 1;
        if (numTargets < hungarianAgentCount || hungarianTargetNeededByConstrained[ti]) {
          slotCount = Math.max(1, Math.min(hungarianAgentCount, reachers, demandSlots));
        }

        for (let s = 0; s < slotCount; s++) {
          expandedSlots.push({
            targetIdx: ti,
            target,
            slotIndex: s,
            existingClaimsNear,
          });
        }
      }
    }

    if (hungarianAgentCount > 0 && expandedSlots.length > 0) {
      const costMatrix: number[][] = activeHungarianAgents.map((agent, hi) => {
        const ai = activeHungarianIndices[hi];
        const prevSnap = previousEnRouteSnapshots.get(agent.id);
        const curCost = currentEnRouteCostByAgent[ai];

        return expandedSlots.map((slot) => {
          const reach = reachMatrix[ai][slot.targetIdx];
          if (!reach.reachable) return Infinity;

          const selfOverlap =
            prevSnap &&
            Math.hypot(
              prevSnap.assignedTarget.x - slot.target.x,
              prevSnap.assignedTarget.y - slot.target.y
            ) < spacingThreshold
              ? 1
              : 0;

          const candCost = computeAssignmentCost({
            agent,
            target: slot.target,
            grid,
            featureVectors,
            claimedPoints: claimedSuppressionPoints,
            minTargetSpacing: spacingThreshold,
            pathCost: reach.pathCost,
            stepCount: reach.stepCount,
            existingClaimsNear: Math.max(0, slot.existingClaimsNear - selfOverlap),
            slotIndex: slot.slotIndex,
            threat: threatByCoord.get(`${slot.target.x},${slot.target.y}`),
            claimedZones: claimedSuppressionZones,
            excludeAgentId: prevSnap ? agent.id : undefined,
          });

          if (!prevSnap) {
            return candCost;
          }

          const isSameTarget =
            slot.target.x === prevSnap.assignedTarget.x &&
            slot.target.y === prevSnap.assignedTarget.y;
          if (isSameTarget) {
            return candCost;
          }

          if (!Number.isFinite(curCost)) {
            return candCost;
          }

          const ticksSinceAssign = Math.max(0, tick - prevSnap.assignedTarget.assignedAtTick);
          const reassignCount = prevSnap.assignedTarget.reassignmentCount ?? 0;
          const inRecentWindow = reassignCount > 0 && ticksSinceAssign <= REASSIGNMENT_COOLDOWN_TICKS;
          const isReturningToPrev =
            Boolean(prevSnap.assignedTarget.previousTarget) &&
            prevSnap.assignedTarget.previousTarget!.x === slot.target.x &&
            prevSnap.assignedTarget.previousTarget!.y === slot.target.y &&
            ticksSinceAssign <= HYSTERESIS_PINGPONG_TICKS;

          const effectiveThresholdRatio =
            thresholdPct >= 100
              ? 1.0
              : Math.min(
                  0.95,
                  thresholdRatio +
                    (inRecentWindow ? HYSTERESIS_RECENT_SWITCH_EXTRA_PCT / 100 : 0) +
                    (isReturningToPrev ? 0.1 : 0)
                );
          const effectiveMargin =
            HYSTERESIS_MIN_COST_MARGIN +
            (inRecentWindow ? HYSTERESIS_RECENT_SWITCH_EXTRA_MARGIN : 0) +
            (isReturningToPrev ? HYSTERESIS_PINGPONG_EXTRA_MARGIN : 0);

          const improvement = curCost - candCost;
          const relativeImprovement = curCost > 0 ? improvement / curCost : 0;

          if (
            relativeImprovement + 1e-9 < effectiveThresholdRatio ||
            improvement + 1e-9 < effectiveMargin
          ) {
            return Infinity;
          }

          return candCost;
        });
      });

      const solution = solveHungarianAssignment(costMatrix, HUNGARIAN_MAX_ACCEPTABLE_COST);
      const handledEnRouteIds = new Set<string>();

      for (const pair of solution.assignments) {
        const agent = activeHungarianAgents[pair.row];
        const ai = activeHungarianIndices[pair.row];
        const slot = expandedSlots[pair.col];
        const target = slot.target;
        const reach = reachMatrix[ai][slot.targetIdx];
        if (!reach.reachable) continue;

        const prevSnap = previousEnRouteSnapshots.get(agent.id);
        const newPath = reconstructPathFromMap(reachMaps[ai], reach.stagingIdx);
        const distToTarget = Math.hypot(agent.position.x - target.x, agent.position.y - target.y);
        const withinRange = distToTarget <= Math.max(1.2, agent.operationalRange * 0.75);

        if (prevSnap) {
          const isSameTarget =
            target.x === prevSnap.assignedTarget.x && target.y === prevSnap.assignedTarget.y;

          if (isSameTarget) {
            handledEnRouteIds.add(agent.id);
            const pathOk = isPathStillTraversable(grid, agent);
            if (!pathOk && (newPath.length > 0 || withinRange)) {
              agent.path = newPath;
            }
            agent.status = agent.path.length === 0 && withinRange ? 'suppressing' : 'en_route';
            const key = `${target.x},${target.y}`;
            if (!primaryAssignedSuppression.has(key)) {
              primaryAssignedSuppression.set(key, agent.id);
            }
            continue;
          }

          // Proposed new route must be valid (reachable path or already within suppression range)
          if (newPath.length === 0 && !withinRange) {
            continue;
          }

          // Safe route replacement: preserve position, water, cooldown, and operational counters
          handledEnRouteIds.add(agent.id);
          const key = `${target.x},${target.y}`;
          if (!primaryAssignedSuppression.has(key)) {
            primaryAssignedSuppression.set(key, agent.id);
          }
          claimedSuppressionPoints.push({ x: target.x, y: target.y });
          claimedSuppressionZones.push({
            agentId: agent.id,
            x: target.x,
            y: target.y,
            operationalRange: agent.operationalRange,
            maxCells: getUnitMaxSuppressionCells(agent.type),
            etaTicks: Math.ceil(newPath.length / Math.max(1, Math.round(agent.movementSpeed))),
          });
          agent.assignedTarget = {
            x: target.x,
            y: target.y,
            priorityScore: target.priorityScore,
            riskClass: target.riskClass,
            reason: target.reason,
            assignedAtTick: tick,
            initialDispatchTick:
              prevSnap.assignedTarget.initialDispatchTick ?? prevSnap.assignedTarget.assignedAtTick,
            reassignmentCount: (prevSnap.assignedTarget.reassignmentCount ?? 0) + 1,
            previousTarget: {
              x: prevSnap.assignedTarget.x,
              y: prevSnap.assignedTarget.y,
            },
          };
          agent.path = newPath;
          agent.status = newPath.length > 0 ? 'en_route' : 'suppressing';
          continue;
        }

        const key = `${target.x},${target.y}`;
        if (!primaryAssignedSuppression.has(key)) {
          primaryAssignedSuppression.set(key, agent.id);
        }
        claimedSuppressionPoints.push({ x: target.x, y: target.y });
        claimedSuppressionZones.push({
          agentId: agent.id,
          x: target.x,
          y: target.y,
          operationalRange: agent.operationalRange,
          maxCells: getUnitMaxSuppressionCells(agent.type),
          etaTicks: Math.ceil(newPath.length / Math.max(1, Math.round(agent.movementSpeed))),
        });
        agent.assignedTarget = {
          x: target.x,
          y: target.y,
          priorityScore: target.priorityScore,
          riskClass: target.riskClass,
          reason: target.reason,
          assignedAtTick: tick,
          initialDispatchTick: tick,
        };
        agent.path = newPath;
        agent.status = newPath.length === 0 ? 'suppressing' : 'en_route';
      }

      // Retention guard: any switch-eligible en_route unit not reassigned safely retains its target
      for (const agent of activeHungarianAgents) {
        const prevSnap = previousEnRouteSnapshots.get(agent.id);
        if (!prevSnap || handledEnRouteIds.has(agent.id)) continue;
        const key = `${prevSnap.assignedTarget.x},${prevSnap.assignedTarget.y}`;
        agent.assignedTarget = { ...prevSnap.assignedTarget };
        agent.path = prevSnap.path;
        agent.status = 'en_route';
        if (!primaryAssignedSuppression.has(key)) {
          primaryAssignedSuppression.set(key, agent.id);
        }
      }
    }
  }

  // 4. Dedicated reconnaissance Hungarian matching for recon_drone units (never steals suppression slots)
  const reconPool = predictiveTargets.length > 0 ? predictiveTargets : selectedActive;
  if (eligibleReconAgents.length > 0 && reconPool.length > 0) {
    const reconSlots: Array<{ target: PriorityTarget; slotIndex: number; existingClaimsNear: number }> = [];
    const maxReconSlotsPerTarget =
      reconPool.length < eligibleReconAgents.length ? eligibleReconAgents.length : 1;

    for (const target of reconPool) {
      const existingClaimsNear = claimedReconPoints.filter(
        (cp) => Math.hypot(cp.x - target.x, cp.y - target.y) < spacingThreshold
      ).length;
      for (let s = 0; s < maxReconSlotsPerTarget; s++) {
        reconSlots.push({ target, slotIndex: s, existingClaimsNear });
      }
    }

    const reconCostMatrix: number[][] = eligibleReconAgents.map((drone) =>
      reconSlots.map((slot) =>
        computeAssignmentCost({
          agent: drone,
          target: slot.target,
          grid,
          featureVectors,
          claimedPoints: claimedReconPoints,
          minTargetSpacing: spacingThreshold,
          pathCost: Math.hypot(drone.position.x - slot.target.x, drone.position.y - slot.target.y),
          existingClaimsNear: slot.existingClaimsNear,
          slotIndex: slot.slotIndex,
        })
      )
    );

    const reconSolution = solveHungarianAssignment(reconCostMatrix, HUNGARIAN_MAX_ACCEPTABLE_COST);
    for (const pair of reconSolution.assignments) {
      const drone = eligibleReconAgents[pair.row];
      const target = reconSlots[pair.col].target;
      const path = findPathAStar(grid, drone.type, drone.position, { x: target.x, y: target.y });
      const key = `${target.x},${target.y}`;
      if (!primaryAssignedRecon.has(key)) {
        primaryAssignedRecon.set(key, drone.id);
      }
      claimedReconPoints.push({ x: target.x, y: target.y });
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

  // Build deduplicated PriorityTarget list for metrics & UI without duplicating fire cells
  const targets: PriorityTarget[] = [...selectedActive, ...predictiveTargets].map((t) => {
    const key = `${t.x},${t.y}`;
    const assignedAgentId =
      t.isBurning
        ? primaryAssignedSuppression.get(key) ?? primaryAssignedRecon.get(key) ?? null
        : primaryAssignedRecon.get(key) ?? null;
    return {
      ...t,
      assignedAgentId,
    };
  });

  return { agents: updatedAgents, targets };
}

export function getStrategyLabel(strategy: AllocationStrategy): string {
  return strategy === 'baseline_nearest'
    ? 'Baseline (Nearest Active Fire)'
    : 'Optimised (Hungarian Risk-Aware)';
}
