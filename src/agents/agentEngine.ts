import {
  MINUTES_PER_STEP,
  type BaseOrigin,
  type EnvironmentalParams,
  type FirefightingUnit,
  type GridPoint,
  type SimulationGridData,
  type TerrainPresetId,
} from '../types/fireline.ts';
import { createSeededRng, normalizeSeed } from '../engine/random.ts';
import type { FeatureVector, GridPredictionSummary } from '../predictive/types.ts';
import {
  PRESET_STATIONS,
  assignUnitCustomBase,
  findNearestValidReachableBase,
  isCustomBaseOrigin,
  isTerrainValidForBase,
  resolveFleetBasesForGrid,
} from './baseStations.ts';
import {
  createDefaultFleet,
  getUnitWaterPct,
  resetFleetForNewRun,
  unitIdsMatch,
} from './fleetModel.ts';
import { findPathAStar } from './pathfinding.ts';
import { executeAgentIntervention } from './suppression.ts';
import { allocateTargetsToAgents, identifyPriorityTargets } from './targetAllocation.ts';
import type {
  AgentCoordinationConfig,
  AgentSystemState,
  CoordinationMetrics,
  FirefightingAgent,
  InterventionEvent,
  PriorityTarget,
} from './types.ts';

export {
  createDefaultFleet,
  createDefaultFleet as createDefaultAgents,
  getUnitWaterPct,
  unitIdsMatch,
  PRESET_STATIONS,
  assignUnitCustomBase,
  findNearestValidReachableBase,
  isCustomBaseOrigin,
  isTerrainValidForBase,
  resolveFleetBasesForGrid,
};

function routeAgentToValidRefillBase(
  grid: SimulationGridData,
  agent: FirefightingAgent
): {
  basePosition: GridPoint;
  baseSector: string;
  baseOrigin: BaseOrigin;
  baseStationId: string | null;
  path: GridPoint[];
} {
  const resolved = findNearestValidReachableBase(
    grid,
    agent.type,
    agent.position,
    grid.presetId,
    agent.basePosition,
    agent.baseSector,
    { origin: agent.baseOrigin, stationId: agent.baseStationId }
  );
  if (resolved) {
    return {
      basePosition: resolved.position,
      baseSector: resolved.sector,
      baseOrigin: resolved.baseOrigin,
      baseStationId: resolved.stationId,
      path: resolved.path,
    };
  }
  return {
    basePosition: { ...agent.basePosition },
    baseSector: agent.baseSector,
    baseOrigin: agent.baseOrigin ?? 'legacy_unknown',
    baseStationId: agent.baseOrigin === 'preset' ? agent.baseStationId ?? null : null,
    path: [],
  };
}

export const DEFAULT_REASSIGNMENT_THRESHOLD_PCT = 20;
export const MIN_REASSIGNMENT_THRESHOLD_PCT = 0;
export const MAX_REASSIGNMENT_THRESHOLD_PCT = 100;

export function clampReassignmentThresholdPct(
  value: unknown,
  fallback = DEFAULT_REASSIGNMENT_THRESHOLD_PCT
): number {
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  const clamped = Math.max(
    MIN_REASSIGNMENT_THRESHOLD_PCT,
    Math.min(MAX_REASSIGNMENT_THRESHOLD_PCT, num)
  );
  return Math.round(clamped * 10) / 10;
}

export const DEFAULT_COORDINATION_CONFIG: AgentCoordinationConfig = {
  autonomousEnabled: true,
  seed: 104729,
  minTargetSpacing: 4,
  refillThresholdPct: 18,
  refillRatePerStep: 35,
  reassignmentThresholdPct: DEFAULT_REASSIGNMENT_THRESHOLD_PCT,
};

export function computeCoordinationMetrics(
  agents: FirefightingAgent[],
  targets: PriorityTarget[]
): CoordinationMetrics {
  let totalTravelDistanceCells = 0;
  let totalResourceConsumption = 0;
  let totalRemainingResources = 0;
  let totalCapacity = 0;
  let interventionsCount = 0;
  let successfulSuppressions = 0;
  let totalRespTicks = 0;
  let totalRespCount = 0;
  let activeInterventions = 0;

  for (const a of agents) {
    totalTravelDistanceCells += a.totalDistanceCells;
    totalResourceConsumption += a.totalResourcesConsumed;
    if (a.waterCapacity > 0 && a.status !== 'offline') {
      totalRemainingResources += a.remainingResources;
      totalCapacity += a.waterCapacity;
    }
    interventionsCount += a.interventionsCount;
    successfulSuppressions += a.suppressionsCount;
    totalRespTicks += a.responseTimeTicks;
    totalRespCount += a.responsesCompleted;
    if (a.status === 'suppressing') activeInterventions++;
  }

  const unassignedHighPriorityTargets = targets.filter(
    (t) => !t.assignedAgentId && (t.riskClass === 'CRITICAL' || t.riskClass === 'HIGH')
  ).length;

  return {
    totalTravelDistanceCells: Math.round(totalTravelDistanceCells * 10) / 10,
    totalTravelDistanceKm: Math.round(totalTravelDistanceCells * 0.1 * 100) / 100,
    totalResourceConsumption: Math.round(totalResourceConsumption * 10) / 10,
    totalRemainingResources: Math.round(totalRemainingResources * 10) / 10,
    totalCapacity,
    remainingResourcePct:
      totalCapacity > 0 ? Math.round((totalRemainingResources / totalCapacity) * 100) : 100,
    interventionsCount,
    successfulSuppressions,
    unassignedHighPriorityTargets,
    averageResponseTimeMin:
      totalRespCount > 0 ? Math.round((totalRespTicks / totalRespCount) * MINUTES_PER_STEP * 10) / 10 : 0,
    activeInterventions,
  };
}

export function createInitialAgentSystemState(
  seed?: number,
  configOverrides?: Partial<AgentCoordinationConfig>,
  initialFleet?: FirefightingUnit[]
): AgentSystemState {
  const agents = initialFleet
    ? initialFleet.map((a) => ({
        ...a,
        position: { ...a.position },
        basePosition: { ...a.basePosition },
        path: a.path.map((p) => ({ ...p })),
        assignedTarget: a.assignedTarget ? { ...a.assignedTarget } : null,
      }))
    : createDefaultFleet();
  const config: AgentCoordinationConfig = {
    ...DEFAULT_COORDINATION_CONFIG,
    ...configOverrides,
    seed: normalizeSeed(seed ?? configOverrides?.seed ?? DEFAULT_COORDINATION_CONFIG.seed),
    reassignmentThresholdPct: clampReassignmentThresholdPct(
      configOverrides?.reassignmentThresholdPct,
      DEFAULT_COORDINATION_CONFIG.reassignmentThresholdPct
    ),
  };
  return {
    agents,
    priorityTargets: [],
    recentEvents: [],
    metrics: computeCoordinationMetrics(agents, []),
    config,
  };
}

/**
 * Reinitializes the agent coordination system for a new or reset simulation run
 * while consistently preserving all operator-configured coordination settings
 * (autonomousEnabled, minTargetSpacing, refillThresholdPct, refillRatePerStep,
 * and reassignmentThresholdPct).
 */
export function reinitializeAgentSystemForRun(
  prevState: AgentSystemState,
  options: {
    seed: number;
    presetId: TerrainPresetId;
    previousPresetId: TerrainPresetId;
    grid: SimulationGridData;
  }
): AgentSystemState {
  const { seed, presetId, previousPresetId, grid } = options;
  return createInitialAgentSystemState(
    seed,
    {
      autonomousEnabled: prevState.config.autonomousEnabled,
      minTargetSpacing: prevState.config.minTargetSpacing,
      refillThresholdPct: prevState.config.refillThresholdPct,
      refillRatePerStep: prevState.config.refillRatePerStep,
      reassignmentThresholdPct: prevState.config.reassignmentThresholdPct,
    },
    resetFleetForNewRun(prevState.agents, {
      presetId,
      previousPresetId,
      grid,
    })
  );
}

/**
 * Manually assigns or repositions a canonical unit to target cell (x, y) using A* pathfinding.
 * Refuses offline units and routes water-depleted suppression units back to base to refill.
 */
export function assignAgentManualTarget(
  state: AgentSystemState,
  grid: SimulationGridData,
  agentId: string,
  target: GridPoint,
  tick: number,
  incidentId = 'INC-2401'
): AgentSystemState {
  const agents = state.agents.map((a) => {
    if (!unitIdsMatch(a.id, agentId)) return a;
    if (a.status === 'offline') return a;

    // Never allow a water-bearing unit with depleted resources to start suppressing
    if (
      a.type !== 'recon_drone' &&
      (a.waterCapacity <= 0 ||
        a.remainingResources <= 0 ||
        a.remainingResources < a.resourceCostPerIntervention)
    ) {
      const refill = routeAgentToValidRefillBase(grid, a);
      return {
        ...a,
        basePosition: refill.basePosition,
        baseSector: refill.baseSector,
        baseOrigin: refill.baseOrigin,
        baseStationId: refill.baseStationId,
        manualOverride: false,
        assignedTarget: null,
        assignedIncidentId: null,
        path: refill.path,
        status: 'refilling' as const,
      };
    }

    const path = findPathAStar(grid, a.type, a.position, target);
    const withinRange = Math.hypot(a.position.x - target.x, a.position.y - target.y) <= Math.max(1.2, a.operationalRange);
    return {
      ...a,
      manualOverride: true,
      assignedIncidentId: incidentId,
      assignedTarget: {
        x: target.x,
        y: target.y,
        priorityScore: 100,
        riskClass: 'CRITICAL' as const,
        reason: 'Manual operator deployment',
        assignedAtTick: tick,
      },
      path,
      status: (path.length === 0 && withinRange ? 'suppressing' : path.length === 0 ? 'idle' : 'en_route') as FirefightingAgent['status'],
    };
  });

  const priorityTargets = state.priorityTargets.map((t) => {
    if (Math.hypot(t.x - target.x, t.y - target.y) < 2.2) {
      return { ...t, assignedAgentId: agentId };
    }
    return t.assignedAgentId && unitIdsMatch(t.assignedAgentId, agentId)
      ? { ...t, assignedAgentId: null }
      : t;
  });

  return {
    ...state,
    agents,
    priorityTargets,
    metrics: computeCoordinationMetrics(agents, priorityTargets),
  };
}

export function sendAgentToRefill(
  state: AgentSystemState,
  grid: SimulationGridData,
  agentId: string
): AgentSystemState {
  const agents = state.agents.map((a) => {
    if (!unitIdsMatch(a.id, agentId)) return a;
    if (a.status === 'offline') return a;
    const refill = routeAgentToValidRefillBase(grid, a);
    if (a.type === 'recon_drone' || a.waterCapacity <= 0) {
      return {
        ...a,
        basePosition: refill.basePosition,
        baseSector: refill.baseSector,
        baseOrigin: refill.baseOrigin,
        baseStationId: refill.baseStationId,
        manualOverride: false,
        assignedTarget: null,
        assignedIncidentId: null,
        path: refill.path,
        status: refill.path.length > 0 ? ('en_route' as const) : ('idle' as const),
      };
    }
    return {
      ...a,
      basePosition: refill.basePosition,
      baseSector: refill.baseSector,
      baseOrigin: refill.baseOrigin,
      baseStationId: refill.baseStationId,
      manualOverride: false,
      assignedTarget: null,
      assignedIncidentId: null,
      path: refill.path,
      status: 'refilling' as const,
    };
  });
  return {
    ...state,
    agents,
    metrics: computeCoordinationMetrics(agents, state.priorityTargets),
  };
}

export function releaseAgentToAuto(
  state: AgentSystemState,
  agentId: string
): AgentSystemState {
  const agents = state.agents.map((a) => {
    if (!unitIdsMatch(a.id, agentId)) return a;
    if (a.status === 'offline') return a;
    return {
      ...a,
      manualOverride: false,
      assignedTarget: null,
      assignedIncidentId: null,
      path: [],
      status: a.cooldownRemaining > 0 ? ('cooldown' as const) : ('idle' as const),
    };
  });
  return {
    ...state,
    agents,
    metrics: computeCoordinationMetrics(agents, state.priorityTargets),
  };
}

/**
 * Advances the canonical multi-agent firefighting fleet for one 10-minute step:
 *  1. Decrements cooldowns & triggers autonomous base refill when depleted
 *  2. Identifies priority targets from Predictive Wildfire Intelligence
 *  3. Runs coordinated target allocation (avoiding duplicate assignments)
 *  4. Moves units along A* paths respecting speed & terrain constraints
 *  5. Executes strictly resource-consuming suppression (max once per unit per tick)
 *     without duplicate targeting of the same burning cell on the same tick.
 */
export function stepAgentCoordination(options: {
  agentState: AgentSystemState;
  grid: SimulationGridData;
  params: EnvironmentalParams;
  prediction: GridPredictionSummary;
  featureVectors: FeatureVector[];
  tick: number;
}): { nextAgentState: AgentSystemState; nextGrid: SimulationGridData } {
  const { agentState, grid, params, prediction, featureVectors, tick } = options;
  const rng = createSeededRng(normalizeSeed(agentState.config.seed) + tick * 6271 + 313);

  const states = grid.states.slice();
  const burnTimer = grid.burnTimer.slice();
  const workingGrid: SimulationGridData = { ...grid, states, burnTimer };

  let agents = agentState.agents.map((a) => ({
    ...a,
    position: { ...a.position },
    basePosition: { ...a.basePosition },
    path: a.path.map((p) => ({ ...p })),
    assignedTarget: a.assignedTarget ? { ...a.assignedTarget } : null,
  }));

  // 1. Update cooldowns & check autonomous refill threshold
  for (const agent of agents) {
    if (agent.status === 'offline') continue;

    if (agent.cooldownRemaining > 0) {
      agent.cooldownRemaining = Math.max(0, agent.cooldownRemaining - 1);
      if (agent.cooldownRemaining === 0 && agent.status === 'cooldown') {
        agent.status = 'idle';
        if (!agent.manualOverride) {
          agent.assignedTarget = null;
          agent.assignedIncidentId = null;
          agent.path = [];
        }
      }
    }

    // Trigger autonomous refill when resources drop below reserve threshold OR cannot afford another intervention
    if (
      agent.waterCapacity > 0 &&
      agent.status !== 'refilling' &&
      ((agent.remainingResources / agent.waterCapacity) * 100 < agentState.config.refillThresholdPct ||
        agent.remainingResources < agent.resourceCostPerIntervention)
    ) {
      agent.status = 'refilling';
      agent.manualOverride = false;
      agent.assignedTarget = null;
      agent.assignedIncidentId = null;
      const refill = routeAgentToValidRefillBase(workingGrid, agent);
      agent.basePosition = refill.basePosition;
      agent.baseSector = refill.baseSector;
      agent.baseOrigin = refill.baseOrigin;
      agent.baseStationId = refill.baseStationId;
      agent.path = refill.path;
    }
  }

  // 2. Identify priority targets from Predictive Wildfire Intelligence & physical threat model
  const rawTargets = identifyPriorityTargets(workingGrid, prediction, featureVectors, 18, params);

  // 3. Allocate targets across idle agents
  const allocated = allocateTargetsToAgents(
    workingGrid,
    agents,
    rawTargets,
    agentState.config,
    tick
  );
  agents = allocated.agents;
  const priorityTargets = allocated.targets;

  const newEvents: InterventionEvent[] = [];
  const actedAgentIds = new Set<string>();
  const targetedCellsThisTick = new Set<number>();

  // 4. Advance agent movement along A* path & execute single intervention per unit per tick
  for (const agent of agents) {
    if (agent.status === 'offline' || agent.status === 'cooldown') continue;
    if (actedAgentIds.has(agent.id)) continue;

    if (agent.status === 'refilling') {
      const baseValid = isTerrainValidForBase(workingGrid, agent.type, agent.basePosition);
      const distToBase = Math.hypot(
        agent.position.x - agent.basePosition.x,
        agent.position.y - agent.basePosition.y
      );
      if (agent.path.length > 0 && baseValid) {
        const stepsToTake = Math.min(agent.path.length, Math.max(1, Math.round(agent.movementSpeed)));
        let prev = agent.position;
        for (let s = 0; s < stepsToTake; s++) {
          const nextPt = agent.path.shift()!;
          agent.totalDistanceCells += Math.hypot(nextPt.x - prev.x, nextPt.y - prev.y);
          prev = nextPt;
        }
        agent.position = prev;
      } else if (baseValid && distToBase <= 2.0) {
        // Strictly refill only when physically arrived at a terrain-valid base
        agent.remainingResources =
          Math.round(
            Math.min(
              agent.waterCapacity,
              agent.remainingResources + agentState.config.refillRatePerStep
            ) * 10
          ) / 10;
        if (agent.remainingResources >= agent.waterCapacity) {
          agent.status = agent.cooldownRemaining > 0 ? 'cooldown' : 'idle';
        }
      } else {
        // Base is invalid, overtaken by fire, or path is empty/blocked: resolve valid reachable alternative
        const refill = routeAgentToValidRefillBase(workingGrid, agent);
        agent.basePosition = refill.basePosition;
        agent.baseSector = refill.baseSector;
        agent.baseOrigin = refill.baseOrigin;
        agent.baseStationId = refill.baseStationId;
        agent.path = refill.path;
      }
      continue;
    }

    if (agent.status === 'en_route') {
      if (agent.path.length > 0) {
        const stepsToTake = Math.min(agent.path.length, Math.max(1, Math.round(agent.movementSpeed)));
        let prev = agent.position;
        for (let s = 0; s < stepsToTake; s++) {
          const nextPt = agent.path.shift()!;
          agent.totalDistanceCells += Math.hypot(nextPt.x - prev.x, nextPt.y - prev.y);
          prev = nextPt;
        }
        agent.position = prev;
      }

      // Check arrival at target or within operational range
      const tgt = agent.assignedTarget;
      const distToTarget = tgt ? Math.hypot(agent.position.x - tgt.x, agent.position.y - tgt.y) : Infinity;
      if (agent.path.length === 0 || (tgt && distToTarget <= Math.max(1.2, agent.operationalRange * 0.75))) {
        agent.path = [];
        if (tgt) {
          agent.status = 'suppressing';
          agent.responseTimeTicks += Math.max(1, tick - tgt.assignedAtTick);
          agent.responsesCompleted++;
        } else {
          agent.status = 'idle';
        }
      }
    }

    // 5. Execute suppression intervention when on target (strictly once per unit per tick)
    if (agent.status === 'suppressing') {
      actedAgentIds.add(agent.id);
      const { event } = executeAgentIntervention({
        agent,
        grid: workingGrid,
        states,
        burnTimer,
        params,
        tick,
        rng,
        alreadyTargetedCells: targetedCellsThisTick,
      });
      if (event.outcome === 'insufficient_resources') {
        agent.manualOverride = false;
        agent.assignedTarget = null;
        agent.assignedIncidentId = null;
        const refill = routeAgentToValidRefillBase(workingGrid, agent);
        agent.basePosition = refill.basePosition;
        agent.baseSector = refill.baseSector;
        agent.baseOrigin = refill.baseOrigin;
        agent.baseStationId = refill.baseStationId;
        agent.path = refill.path;
      }
      if (event.outcome !== 'no_effect') {
        newEvents.push(event);
      }
      if (agent.manualOverride && event.cellsTargeted === 0) {
        agent.manualOverride = false;
        agent.assignedTarget = null;
        agent.assignedIncidentId = null;
      }
    }
  }

  const mergedEvents = [...newEvents, ...agentState.recentEvents].slice(0, 60);
  const metrics = computeCoordinationMetrics(agents, priorityTargets);

  return {
    nextAgentState: {
      ...agentState,
      agents,
      priorityTargets,
      recentEvents: mergedEvents,
      metrics,
    },
    nextGrid: workingGrid,
  };
}
