import {
  CellState,
  MINUTES_PER_STEP,
  type SimulationGridData,
  type TerrainPresetId,
} from '../types/fireline.ts';
import {
  clampReassignmentThresholdPct,
  computeCoordinationMetrics,
  createDefaultFleet,
  evaluateTickCoordinationSnapshot,
} from '../agents/agentEngine.ts';
import {
  findNearestValidReachableBase,
  getPresetUnitPlacement,
  isCustomBaseOrigin,
  isTerrainValidForBase,
  resolveFleetBasesForGrid,
} from '../agents/baseStations.ts';
import { UNIT_TYPE_DEFAULTS } from '../agents/fleetModel.ts';
import { findPathAStar } from '../agents/pathfinding.ts';
import { executeAgentIntervention } from '../agents/suppression.ts';
import { isPathStillTraversable } from '../agents/targetAllocation.ts';
import type { AgentCoordinationConfig, FirefightingAgent } from '../agents/types.ts';
import {
  advanceSimulationState,
  createInitialSimulationState,
  type SimulationStateSnapshot,
} from '../engine/simulationState.ts';
import { PRESET_META } from '../engine/gridInit.ts';
import { clampEnvironmentalParams } from '../engine/envParams.ts';
import { createSeededRng, normalizeSeed } from '../engine/random.ts';
import { extractGridFeatures } from '../predictive/featureEngineering.ts';
import { predictGridRisk } from '../predictive/riskPredictor.ts';
import type { TrainedRandomForestModel } from '../predictive/types.ts';
import {
  allocateBaselineNearest,
  allocateOptimizedHungarian,
  getStrategyLabel,
} from './strategies.ts';
import type {
  AllocationStrategy,
  ExperimentAgentConfig,
  ExperimentComparisonSummary,
  ExperimentConfig,
  ExperimentRecord,
  MetricComparison,
  StrategyMetricsSummary,
  StrategyRunResult,
  StrategyStepPoint,
} from './types.ts';

export function buildDefaultExperimentAgents(
  sourceFleet?: FirefightingAgent[],
  presetId: TerrainPresetId = 'cedar_ridge',
  grid?: SimulationGridData
): ExperimentAgentConfig[] {
  const fleet = sourceFleet && sourceFleet.length > 0 ? sourceFleet : createDefaultFleet(presetId, grid);
  return fleet.map((a) => ({
    id: a.id,
    callsign: a.callsign,
    type: a.type,
    enabled: a.status !== 'offline',
    startPosition: { ...a.position },
    basePosition: { ...a.basePosition },
    baseSector: a.baseSector,
    baseOrigin: a.baseOrigin,
    baseStationId: a.baseStationId ?? null,
    movementSpeed: a.movementSpeed,
    waterCapacity: a.waterCapacity,
    resourceCostPerIntervention: a.resourceCostPerIntervention,
    operationalRange: a.operationalRange,
    suppressionPower: a.suppressionPower,
    cooldownDuration: a.cooldownDuration,
  }));
}

/**
 * Updates experiment agent start/base positions when the terrain preset changes,
 * preserving operator-configured custom base coordinates when they remain valid.
 */
export function resolveExperimentAgentsForPreset(
  agents: ExperimentAgentConfig[],
  nextPresetId: TerrainPresetId,
  grid?: SimulationGridData
): ExperimentAgentConfig[] {
  return agents.map((a) => {
    const placement = getPresetUnitPlacement(nextPresetId, a.id);
    const isCustomBase = isCustomBaseOrigin(a.baseOrigin);
    let startPosition = placement ? { ...placement.position } : { ...a.startPosition };
    let basePosition = isCustomBase
      ? { ...a.basePosition }
      : placement
        ? { ...placement.basePosition }
        : { ...a.basePosition };

    let baseSector = isCustomBase
      ? a.baseSector
      : placement
        ? placement.baseSector
        : a.baseSector;
    let baseOrigin = isCustomBase
      ? 'custom' as const
      : placement
        ? 'preset' as const
        : a.baseOrigin ?? ('legacy_unknown' as const);
    let baseStationId = isCustomBase
      ? null
      : placement
        ? placement.baseStationId
        : a.baseOrigin === 'preset'
          ? a.baseStationId ?? null
          : null;

    if (grid) {
      const resolved = findNearestValidReachableBase(
        grid,
        a.type,
        startPosition,
        nextPresetId,
        basePosition,
        baseSector,
        { origin: baseOrigin, stationId: baseStationId }
      );
      if (resolved) {
        basePosition = resolved.position;
        baseSector = resolved.sector;
        baseOrigin = resolved.baseOrigin;
        baseStationId = resolved.stationId;
      }
    }

    return {
      ...a,
      startPosition,
      basePosition,
      baseSector,
      baseOrigin,
      baseStationId,
    };
  });
}

export function buildDefaultExperimentConfig(overrides?: Partial<ExperimentConfig>): ExperimentConfig {
  const presetId = overrides?.presetId ?? 'cedar_ridge';
  const baseSim = createInitialSimulationState({ presetId, seed: overrides?.seed });
  return {
    name: overrides?.name ?? `${PRESET_META[presetId].name} Controlled Benchmark`,
    presetId,
    initialIgnition: overrides?.initialIgnition
      ? { ...overrides.initialIgnition }
      : { ...baseSim.grid.initialIgnition },
    params: clampEnvironmentalParams(overrides?.params ?? baseSim.params),
    durationSteps: overrides?.durationSteps ?? 30, // 5 hours
    seed: normalizeSeed(overrides?.seed ?? baseSim.seed),
    refillThresholdPct: overrides?.refillThresholdPct ?? 18,
    refillRatePerStep: overrides?.refillRatePerStep ?? 35,
    minTargetSpacing: overrides?.minTargetSpacing ?? 4,
    reassignmentThresholdPct: clampReassignmentThresholdPct(overrides?.reassignmentThresholdPct, 20),
    agents: overrides?.agents
      ? overrides.agents.map((a) => ({
          ...a,
          startPosition: { ...a.startPosition },
          basePosition: { ...a.basePosition },
        }))
      : buildDefaultExperimentAgents(undefined, presetId, baseSim.grid),
  };
}

function cloneGrid(grid: SimulationGridData): SimulationGridData {
  return {
    ...grid,
    states: grid.states.slice(),
    burnTimer: grid.burnTimer.slice(),
    elevation: grid.elevation.slice(),
    vegetation: grid.vegetation.slice(),
    fuelLoad: grid.fuelLoad.slice(),
    moisture: grid.moisture.slice(),
    lastIgnitionProb: grid.lastIgnitionProb.slice(),
    initialIgnition: { ...grid.initialIgnition },
  };
}

function cloneSimSnapshot(snap: SimulationStateSnapshot): SimulationStateSnapshot {
  return {
    ...snap,
    params: { ...snap.params },
    grid: cloneGrid(snap.grid),
    history: snap.history.map((h) => ({ ...h })),
  };
}

function instantiateAgents(configs: ExperimentAgentConfig[], grid: SimulationGridData): FirefightingAgent[] {
  const raw: FirefightingAgent[] = configs
    .filter((c) => c.enabled)
    .map((c) => {
      const defaults = UNIT_TYPE_DEFAULTS[c.type];
      return {
        id: c.id,
        callsign: c.callsign,
        type: c.type,
        position: { x: c.startPosition.x, y: c.startPosition.y },
        basePosition: { x: c.basePosition.x, y: c.basePosition.y },
        movementSpeed: Math.max(1, c.movementSpeed),
        waterCapacity: Math.max(0, c.waterCapacity),
        remainingResources: Math.max(0, c.waterCapacity),
        resourceCostPerIntervention: Math.max(0, c.resourceCostPerIntervention),
        operationalRange: Math.max(1, c.operationalRange),
        suppressionPower: Math.max(0, Math.min(1, c.suppressionPower)),
        status: 'idle' as const,
        cooldownDuration: Math.max(0, Math.round(c.cooldownDuration)),
        cooldownRemaining: 0,
        assignedTarget: null,
        path: [],
        manualOverride: false,
        crewCount: defaults.crewCount,
        baseSector:
          c.baseSector ??
          getPresetUnitPlacement(grid.presetId, c.id)?.baseSector ??
          defaults.baseSector,
        baseOrigin: c.baseOrigin ?? 'legacy_unknown',
        baseStationId: c.baseOrigin === 'preset' ? c.baseStationId ?? null : null,
        assignedIncidentId: null,
        totalDistanceCells: 0,
        totalResourcesConsumed: 0,
        totalResourcesRefilled: 0,
        interventionsCount: 0,
        suppressionsCount: 0,
        responseTimeTicks: 0,
        responsesCompleted: 0,
      };
    });

  return resolveFleetBasesForGrid(raw, grid, {
    presetId: grid.presetId,
    repositionUnits: false,
  });
}

function gridChecksum(grid: SimulationGridData): number {
  let hash = 2166136261;
  for (let i = 0; i < grid.states.length; i++) {
    hash ^= grid.states[i] & 0xff;
    hash = Math.imul(hash, 16777619);
    hash ^= Math.round(grid.burnTimer[i] * 10) & 0xff;
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function countGridStates(grid: SimulationGridData) {
  let burning = 0;
  let burned = 0;
  let firebreak = 0;
  for (let i = 0; i < grid.states.length; i++) {
    const st = grid.states[i];
    if (st === CellState.Burning) burning++;
    else if (st === CellState.Burned) burned++;
    else if (st === CellState.Firebreak) firebreak++;
  }
  return { burning, burned, firebreak, totalAffected: burning + burned };
}

function runSingleStrategy(options: {
  strategy: AllocationStrategy;
  initialSim: SimulationStateSnapshot;
  config: ExperimentConfig;
  historicalGrid: number[] | null;
  trainedModel: TrainedRandomForestModel | null;
}): StrategyRunResult {
  const { strategy, initialSim, config, historicalGrid, trainedModel } = options;
  const seed = normalizeSeed(config.seed);
  const coordConfig: AgentCoordinationConfig = {
    autonomousEnabled: true,
    seed,
    minTargetSpacing: config.minTargetSpacing,
    refillThresholdPct: config.refillThresholdPct,
    refillRatePerStep: config.refillRatePerStep,
    reassignmentThresholdPct: clampReassignmentThresholdPct(config.reassignmentThresholdPct, 20),
  };

  let sim = cloneSimSnapshot(initialSim);
  let agents = instantiateAgents(config.agents, sim.grid);
  const timeSeries: StrategyStepPoint[] = [];

  let containmentTick: number | null = null;
  let totalDuplicateAssignments = 0;
  let totalUnattendedThreats = 0;
  let activeThreatSteps = 0;
  let suppressionAttempts = 0;
  let extinguishingInterventions = 0;
  let lastDuplicateAssignments = 0;
  let lastUnattendedThreats = 0;

  const c0 = countGridStates(sim.grid);
  const initM = computeCoordinationMetrics(agents, []);
  timeSeries.push({
    tick: 0,
    elapsedMinutes: 0,
    burningCells: c0.burning,
    burnedCells: c0.burned,
    totalAffectedHa: c0.totalAffected,
    firebreakCells: c0.firebreak,
    cumulativeWaterConsumed: 0,
    cumulativeTravelDistanceKm: 0,
    cumulativeSuppressions: 0,
    cumulativeInterventions: 0,
    remainingResources: initM.totalRemainingResources,
    remainingResourcePct: initM.remainingResourcePct,
    unassignedHighPriorityTargets: 0,
  });

  if (c0.burning === 0) containmentTick = 0;

  let finalTick = 0;
  for (let step = 1; step <= config.durationSteps; step++) {
    // 1. Advance pure probabilistic cellular automaton (zero passive suppression)
    const stepped = advanceSimulationState(sim);
    const states = stepped.grid.states.slice();
    const burnTimer = stepped.grid.burnTimer.slice();
    const workingGrid: SimulationGridData = { ...stepped.grid, states, burnTimer };

    // 2. Compute live predictive features & risk summary strictly when required by
    // the optimised strategy. Both helpers are pure (no grid/param mutation, no RNG
    // consumption), and allocateBaselineNearest uses neither vectors nor prediction.
    const needsPredictiveFeatures = strategy !== 'baseline_nearest';
    const predictiveBundle = needsPredictiveFeatures
      ? (() => {
          const { vectors } = extractGridFeatures(workingGrid, stepped.params, historicalGrid);
          const prediction = predictGridRisk(workingGrid, vectors, trainedModel);
          return { vectors, prediction };
        })()
      : null;

    // 3. Deterministic suppression RNG identical across strategies for same (seed, tick)
    const rng = createSeededRng(seed + stepped.tick * 6271 + 313);

    // 4. Update cooldowns & autonomous refill checks (identical for both strategies)
    for (const agent of agents) {
      if (agent.status === 'offline') continue;

      if (agent.cooldownRemaining > 0) {
        agent.cooldownRemaining = Math.max(0, agent.cooldownRemaining - 1);
        if (agent.cooldownRemaining === 0 && agent.status === 'cooldown') {
          agent.status = 'idle';
          agent.assignedTarget = null;
          agent.path = [];
        }
      }

      if (
        agent.waterCapacity > 0 &&
        agent.status !== 'refilling' &&
        ((agent.remainingResources / agent.waterCapacity) * 100 < coordConfig.refillThresholdPct ||
          agent.remainingResources < agent.resourceCostPerIntervention)
      ) {
        agent.status = 'refilling';
        agent.assignedTarget = null;
        const resolved = findNearestValidReachableBase(
          workingGrid,
          agent.type,
          agent.position,
          workingGrid.presetId,
          agent.basePosition,
          agent.baseSector,
          { origin: agent.baseOrigin, stationId: agent.baseStationId }
        );
        if (resolved) {
          agent.basePosition = resolved.position;
          agent.baseSector = resolved.sector;
          agent.baseOrigin = resolved.baseOrigin;
          agent.baseStationId = resolved.stationId;
          agent.path = resolved.path;
        } else {
          agent.path = [];
        }
      }
    }

    // 5. Strategy-specific target allocation (ONLY difference between baseline & optimised)
    const allocated =
      strategy === 'baseline_nearest'
        ? allocateBaselineNearest(workingGrid, agents, stepped.tick)
        : allocateOptimizedHungarian(
            workingGrid,
            agents,
            predictiveBundle!.prediction,
            predictiveBundle!.vectors,
            coordConfig,
            stepped.tick,
            stepped.params
          );

    agents = allocated.agents;
    const targets = allocated.targets;

    const tickSnap = evaluateTickCoordinationSnapshot(workingGrid, agents);
    if (tickSnap.burningPerimeterCells > 0) {
      activeThreatSteps++;
      totalDuplicateAssignments += tickSnap.duplicateAssignments;
      totalUnattendedThreats += tickSnap.unattendedThreats;
    }
    lastDuplicateAssignments = tickSnap.duplicateAssignments;
    lastUnattendedThreats = tickSnap.unattendedThreats;

    // 6. Execute identical A* movement, refill, and single-pass suppression rules
    const actedAgentIds = new Set<string>();
    const targetedCellsThisTick = new Set<number>();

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
          const prevRes = agent.remainingResources;
          const nextRes =
            Math.round(
              Math.min(
                agent.waterCapacity,
                prevRes + coordConfig.refillRatePerStep
              ) * 10
            ) / 10;
          const added = Math.max(0, Math.round((nextRes - prevRes) * 10) / 10);
          agent.remainingResources = nextRes;
          agent.totalResourcesRefilled =
            Math.round(((agent.totalResourcesRefilled ?? 0) + added) * 10) / 10;
          if (agent.remainingResources >= agent.waterCapacity) {
            agent.status = agent.cooldownRemaining > 0 ? 'cooldown' : 'idle';
          }
        } else {
          const resolved = findNearestValidReachableBase(
            workingGrid,
            agent.type,
            agent.position,
            workingGrid.presetId,
            agent.basePosition,
            agent.baseSector,
            { origin: agent.baseOrigin, stationId: agent.baseStationId }
          );
          if (resolved) {
            agent.basePosition = resolved.position;
            agent.baseSector = resolved.sector;
            agent.baseOrigin = resolved.baseOrigin;
            agent.baseStationId = resolved.stationId;
            agent.path = resolved.path;
          } else {
            agent.path = [];
          }
        }
        continue;
      }

      if (agent.status === 'en_route') {
        if (agent.path.length > 0 && !isPathStillTraversable(workingGrid, agent) && agent.assignedTarget) {
          const rerouted = findPathAStar(workingGrid, agent.type, agent.position, {
            x: agent.assignedTarget.x,
            y: agent.assignedTarget.y,
          });
          if (rerouted.length > 0) {
            agent.path = rerouted;
          } else {
            const dTgt = Math.hypot(
              agent.position.x - agent.assignedTarget.x,
              agent.position.y - agent.assignedTarget.y
            );
            if (dTgt <= Math.max(1.2, agent.operationalRange * 0.75)) {
              agent.path = [];
            } else {
              agent.assignedTarget = null;
              agent.path = [];
              agent.manualOverride = false;
              agent.status = 'idle';
              continue;
            }
          }
        }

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

        const tgt = agent.assignedTarget;
        const distToTarget = tgt ? Math.hypot(agent.position.x - tgt.x, agent.position.y - tgt.y) : Infinity;
        if (agent.path.length === 0 || (tgt && distToTarget <= Math.max(1.2, agent.operationalRange * 0.75))) {
          agent.path = [];
          if (tgt) {
            agent.status = 'suppressing';
            agent.responseTimeTicks += Math.max(1, stepped.tick - (tgt.initialDispatchTick ?? tgt.assignedAtTick));
            agent.responsesCompleted++;
          } else {
            agent.status = 'idle';
          }
        }
      }

      if (agent.status === 'suppressing') {
        actedAgentIds.add(agent.id);
        const { event } = executeAgentIntervention({
          agent,
          grid: workingGrid,
          states,
          burnTimer,
          params: stepped.params,
          tick: stepped.tick,
          rng,
          alreadyTargetedCells: targetedCellsThisTick,
        });
        if (
          agent.type !== 'recon_drone' &&
          event.outcome !== 'insufficient_resources' &&
          event.outcome !== 'scouted'
        ) {
          suppressionAttempts++;
          if (event.cellsExtinguished > 0) {
            extinguishingInterventions++;
          }
        }
        if (event.outcome === 'insufficient_resources') {
          agent.assignedTarget = null;
          const resolved = findNearestValidReachableBase(
            workingGrid,
            agent.type,
            agent.position,
            workingGrid.presetId,
            agent.basePosition,
            agent.baseSector,
            { origin: agent.baseOrigin, stationId: agent.baseStationId }
          );
          if (resolved) {
            agent.basePosition = resolved.position;
            agent.baseSector = resolved.sector;
            agent.baseOrigin = resolved.baseOrigin;
            agent.baseStationId = resolved.stationId;
            agent.path = resolved.path;
          } else {
            agent.path = [];
          }
        }
      }
    }

    sim = { ...stepped, grid: workingGrid };
    finalTick = stepped.tick;

    const counts = countGridStates(workingGrid);
    const cm = computeCoordinationMetrics(agents, targets, {
      duplicateAssignments: lastDuplicateAssignments,
      unattendedThreats: lastUnattendedThreats,
      suppressionAttempts,
      extinguishingInterventions,
    });

    if (containmentTick === null && counts.burning === 0) {
      containmentTick = stepped.tick;
    } else if (containmentTick !== null && counts.burning > 0) {
      containmentTick = null;
    }

    timeSeries.push({
      tick: stepped.tick,
      elapsedMinutes: stepped.tick * MINUTES_PER_STEP,
      burningCells: counts.burning,
      burnedCells: counts.burned,
      totalAffectedHa: counts.totalAffected,
      firebreakCells: counts.firebreak,
      cumulativeWaterConsumed: cm.totalResourceConsumption,
      cumulativeTravelDistanceKm: cm.totalTravelDistanceKm,
      cumulativeSuppressions: cm.successfulSuppressions,
      cumulativeInterventions: cm.interventionsCount,
      remainingResources: cm.totalRemainingResources,
      remainingResourcePct: cm.remainingResourcePct,
      unassignedHighPriorityTargets: cm.unassignedHighPriorityTargets,
    });

    // Stop simulation early only if fire is fully extinguished and remains at zero
    if (counts.burning === 0) {
      // Pad flat final series? No, accurately record the exact tick containment occurred.
      break;
    }
  }

  const finalCounts = countGridStates(sim.grid);
  const finalCoord = computeCoordinationMetrics(agents, [], {
    duplicateAssignments: totalDuplicateAssignments,
    unattendedThreats: activeThreatSteps > 0 ? totalUnattendedThreats / activeThreatSteps : 0,
    suppressionAttempts,
    extinguishingInterventions,
  });

  const metrics: StrategyMetricsSummary = {
    totalBurnedAreaHa: finalCounts.totalAffected,
    finalBurnedAreaHa: finalCounts.burned,
    timeToContainmentMin: containmentTick !== null ? containmentTick * MINUTES_PER_STEP : null,
    contained: finalCounts.burning === 0,
    totalWaterConsumed: finalCoord.totalResourceConsumption,
    totalWaterRefilled: finalCoord.totalWaterRefilled,
    totalAvailableCapacity: finalCoord.totalAvailableCapacity,
    resourceUtilizationPct: finalCoord.resourceUtilizationPct,
    tankTurnoverRatio: finalCoord.tankTurnoverRatio,
    totalTravelDistanceKm: finalCoord.totalTravelDistanceKm,
    totalTravelDistanceCells: finalCoord.totalTravelDistanceCells,
    successfulSuppressions: finalCoord.successfulSuppressions,
    successfulSuppressionRatePct: finalCoord.successfulSuppressionRatePct,
    interventionsCount: finalCoord.interventionsCount,
    duplicateAssignments: totalDuplicateAssignments,
    meanUnattendedThreats: activeThreatSteps > 0 ? totalUnattendedThreats / activeThreatSteps : 0,
    agentWorkloadBalancePct: finalCoord.agentWorkloadBalancePct,
    resourceAllocationEfficiency: finalCoord.resourceAllocationEfficiency,
    remainingResources: finalCoord.totalRemainingResources,
    totalWaterCapacity: finalCoord.totalCapacity,
    remainingResourcePct: finalCoord.remainingResourcePct,
    uncontainedActiveFires: finalCounts.burning,
    averageResponseTimeMin: finalCoord.averageResponseTimeMin,
  };

  return {
    strategy,
    label: getStrategyLabel(strategy),
    seed,
    durationSteps: config.durationSteps,
    finalTick,
    metrics,
    timeSeries,
    finalGridSnapshotChecksum: gridChecksum(sim.grid),
  };
}

function buildComparisonRow(
  key: MetricComparison['key'],
  label: string,
  unit: string,
  baselineValue: number | null,
  optimizedValue: number | null,
  higherIsBetter: boolean
): MetricComparison {
  if (baselineValue === null || optimizedValue === null) {
    return {
      key,
      label,
      unit,
      baselineValue,
      optimizedValue,
      delta: null,
      relativeImprovementPct: null,
      higherIsBetter,
      interpretation: 'not_comparable',
    };
  }

  const delta = Math.round((optimizedValue - baselineValue) * 100) / 100;
  let relativeImprovementPct: number | null = null;

  if (baselineValue !== 0) {
    const rawPct = higherIsBetter
      ? ((optimizedValue - baselineValue) / Math.abs(baselineValue)) * 100
      : ((baselineValue - optimizedValue) / Math.abs(baselineValue)) * 100;
    relativeImprovementPct = Math.round(rawPct * 10) / 10;
  }

  let interpretation: MetricComparison['interpretation'] = 'tied';
  if (Math.abs(delta) > 1e-6) {
    const improved = higherIsBetter ? delta > 0 : delta < 0;
    interpretation = improved ? 'improved' : 'worsened';
  }

  return {
    key,
    label,
    unit,
    baselineValue,
    optimizedValue,
    delta,
    relativeImprovementPct,
    higherIsBetter,
    interpretation,
  };
}

export function compareStrategyResults(
  baseline: StrategyRunResult,
  optimized: StrategyRunResult,
  controlledConditionsVerified: boolean
): ExperimentComparisonSummary {
  const bm = baseline.metrics;
  const om = optimized.metrics;

  const comparisons: MetricComparison[] = [
    buildComparisonRow('totalBurnedAreaHa', 'Total Burned Area', 'ha', bm.totalBurnedAreaHa, om.totalBurnedAreaHa, false),
    buildComparisonRow('finalBurnedAreaHa', 'Final Burned Area', 'ha', bm.finalBurnedAreaHa, om.finalBurnedAreaHa, false),
    buildComparisonRow(
      'timeToContainmentMin',
      'Time to Containment',
      'min',
      bm.timeToContainmentMin,
      om.timeToContainmentMin,
      false
    ),
    buildComparisonRow('averageResponseTimeMin', 'Average Response Time', 'min', bm.averageResponseTimeMin, om.averageResponseTimeMin, false),
    buildComparisonRow('totalWaterConsumed', 'Total Water Consumed', 'units', bm.totalWaterConsumed, om.totalWaterConsumed, false),
    buildComparisonRow('resourceUtilizationPct', 'Resource Utilisation (Incl. Refills)', '%', bm.resourceUtilizationPct, om.resourceUtilizationPct, false),
    buildComparisonRow('tankTurnoverRatio', 'Tank Turnover Ratio', 'tanks', bm.tankTurnoverRatio ?? null, om.tankTurnoverRatio ?? null, false),
    buildComparisonRow('totalTravelDistanceKm', 'Total Travel Distance', 'km', bm.totalTravelDistanceKm, om.totalTravelDistanceKm, false),
    buildComparisonRow('successfulSuppressions', 'Successful Suppressions', 'cells', bm.successfulSuppressions, om.successfulSuppressions, true),
    buildComparisonRow('successfulSuppressionRatePct', 'Suppression Success Rate', '%', bm.successfulSuppressionRatePct, om.successfulSuppressionRatePct, true),
    buildComparisonRow('duplicateAssignments', 'Duplicate Assignments', 'events', bm.duplicateAssignments, om.duplicateAssignments, false),
    buildComparisonRow('meanUnattendedThreats', 'Mean Unattended Threats', 'cells/step', bm.meanUnattendedThreats, om.meanUnattendedThreats, false),
    buildComparisonRow('agentWorkloadBalancePct', 'Workload Balance (Jain, Trade-off)', '%', bm.agentWorkloadBalancePct, om.agentWorkloadBalancePct, true),
    buildComparisonRow('resourceAllocationEfficiency', 'Allocation Efficiency', 'cells/100u', bm.resourceAllocationEfficiency, om.resourceAllocationEfficiency, true),
    buildComparisonRow('remainingResources', 'Remaining Resources', 'units', bm.remainingResources, om.remainingResources, true),
    buildComparisonRow('uncontainedActiveFires', 'Uncontained Active Fires', 'cells', bm.uncontainedActiveFires, om.uncontainedActiveFires, false),
  ];

  // Primary objective evaluation based strictly on actual outcomes (zero spin)
  const areaDiff = om.totalBurnedAreaHa - bm.totalBurnedAreaHa;
  const activeDiff = om.uncontainedActiveFires - bm.uncontainedActiveFires;
  const waterDiff = om.totalWaterConsumed - bm.totalWaterConsumed;
  const distDiff = om.totalTravelDistanceKm - bm.totalTravelDistanceKm;

  let overallVerdict: ExperimentComparisonSummary['overallVerdict'] = 'equivalent';
  let verdictExplanation = '';

  const optWinsPrimary =
    (om.contained && !bm.contained) ||
    (areaDiff < 0 && activeDiff <= 0) ||
    (areaDiff === 0 && activeDiff < 0);
  const baseWinsPrimary =
    (bm.contained && !om.contained) ||
    (areaDiff > 0 && activeDiff >= 0) ||
    (areaDiff === 0 && activeDiff > 0);

  if (areaDiff === 0 && activeDiff === 0 && waterDiff === 0 && distDiff === 0) {
    overallVerdict = 'equivalent';
    verdictExplanation =
      'Both strategies produced identical burned area, containment state, water usage, and travel distance under this scenario configuration.';
  } else if (optWinsPrimary && waterDiff <= 0 && distDiff <= 0) {
    overallVerdict = 'optimized_better';
    verdictExplanation = `Hungarian risk-aware allocation reduced burned area (${bm.totalBurnedAreaHa} → ${om.totalBurnedAreaHa} ha) while maintaining or lowering water usage and travel distance.`;
  } else if (optWinsPrimary) {
    overallVerdict = 'mixed_tradeoffs';
    verdictExplanation = `Hungarian risk-aware allocation achieved lower burned area or better containment (${bm.totalBurnedAreaHa} → ${om.totalBurnedAreaHa} ha, active ${bm.uncontainedActiveFires} → ${om.uncontainedActiveFires}) with different resource/travel trade-offs.`;
  } else if (baseWinsPrimary && waterDiff >= 0 && distDiff >= 0) {
    overallVerdict = 'baseline_better';
    verdictExplanation = `In this specific seed and terrain configuration, baseline nearest-fire dispatch burned less area (${bm.totalBurnedAreaHa} vs ${om.totalBurnedAreaHa} ha) with equal or lower resource/travel cost.`;
  } else if (baseWinsPrimary) {
    overallVerdict = 'mixed_tradeoffs';
    verdictExplanation = `Baseline nearest-fire dispatch achieved lower burned area (${bm.totalBurnedAreaHa} vs ${om.totalBurnedAreaHa} ha), while optimised allocation showed different resource or travel trade-offs.`;
  } else {
    overallVerdict = 'mixed_tradeoffs';
    verdictExplanation =
      'Outcomes reflect measurable trade-offs across burned area, active fires, water usage, and travel distance; inspect individual metrics below.';
  }

  return {
    comparisons,
    overallVerdict,
    verdictExplanation,
    controlledConditionsVerified,
  };
}

/**
 * Executes a completely isolated, reproducible controlled experiment comparing
 * Baseline (Nearest Active Fire) vs. Optimised (Hungarian Risk-Aware).
 */
export function runControlledExperiment(
  rawConfig: ExperimentConfig,
  options?: {
    historicalGrid?: number[] | null;
    trainedModel?: TrainedRandomForestModel | null;
  }
): ExperimentRecord {
  const startMs = Date.now();
  const config: ExperimentConfig = {
    ...rawConfig,
    name: (rawConfig.name || 'Controlled Scenario').trim().slice(0, 120),
    durationSteps: Math.max(1, Math.min(120, Math.round(rawConfig.durationSteps))),
    seed: normalizeSeed(rawConfig.seed),
    reassignmentThresholdPct: clampReassignmentThresholdPct(rawConfig.reassignmentThresholdPct, 20),
    initialIgnition: {
      x: Math.max(0, Math.min(63, Math.round(rawConfig.initialIgnition.x))),
      y: Math.max(0, Math.min(63, Math.round(rawConfig.initialIgnition.y))),
    },
    params: clampEnvironmentalParams(rawConfig.params),
    agents: rawConfig.agents.map((a) => ({
      ...a,
      startPosition: {
        x: Math.max(0, Math.min(63, Math.round(a.startPosition.x))),
        y: Math.max(0, Math.min(63, Math.round(a.startPosition.y))),
      },
      basePosition: {
        x: Math.max(0, Math.min(63, Math.round(a.basePosition.x))),
        y: Math.max(0, Math.min(63, Math.round(a.basePosition.y))),
      },
    })),
  };

  // Construct immutable base snapshot ONCE and deep-clone for each strategy
  const baseInitial = createInitialSimulationState({
    presetId: config.presetId,
    seed: config.seed,
    params: config.params,
    initialIgnition: config.initialIgnition,
  });

  const baselineInput = cloneSimSnapshot(baseInitial);
  const optimizedInput = cloneSimSnapshot(baseInitial);

  const preChecksumA = gridChecksum(baselineInput.grid);
  const preChecksumB = gridChecksum(optimizedInput.grid);

  const baseline = runSingleStrategy({
    strategy: 'baseline_nearest',
    initialSim: baselineInput,
    config,
    historicalGrid: options?.historicalGrid ?? null,
    trainedModel: options?.trainedModel ?? null,
  });

  // Verify optimizedInput was completely untouched by the baseline run
  const postBaselineOptimizedInputChecksum = gridChecksum(optimizedInput.grid);
  const controlledConditionsVerified =
    preChecksumA === preChecksumB && preChecksumB === postBaselineOptimizedInputChecksum;

  const optimized = runSingleStrategy({
    strategy: 'optimized_hungarian',
    initialSim: optimizedInput,
    config,
    historicalGrid: options?.historicalGrid ?? null,
    trainedModel: options?.trainedModel ?? null,
  });

  const comparison = compareStrategyResults(baseline, optimized, controlledConditionsVerified);
  const runtimeMs = Math.max(1, Date.now() - startMs);

  return {
    id: `EXP-${Date.now().toString(36).toUpperCase()}-${config.seed % 10000}`,
    createdAt: new Date().toISOString(),
    runtimeMs,
    config,
    baseline,
    optimized,
    comparison,
    dataOrigin: 'controlled_simulation',
  };
}

export {
  aggregateMultiSeedResults,
  buildMultiSeedExperimentConfig,
  computeContainmentContingency,
  computeDistributionSummary,
  computeMeanPairedConfidenceInterval,
  computeMedianBootstrapConfidenceInterval,
  computePairedMetricSummary,
  computePairedOutcomeCounts,
  computeWilcoxonSignedRankTest,
  deriveBatchSeeds,
  extractMultiSeedPairSummary,
  validateMultiSeedPairCount,
} from './multiSeedStats.ts';

