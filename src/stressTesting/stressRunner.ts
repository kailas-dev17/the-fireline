import {
  clampReassignmentThresholdPct,
  computeCoordinationMetrics,
  evaluateTickCoordinationSnapshot,
} from '../agents/agentEngine.ts';
import {
  findNearestValidReachableBase,
  isTerrainValidForBase,
  resolveFleetBasesForGrid,
} from '../agents/baseStations.ts';
import { UNIT_TYPE_DEFAULTS } from '../agents/fleetModel.ts';
import { findPathAStar } from '../agents/pathfinding.ts';
import { executeAgentIntervention } from '../agents/suppression.ts';
import { isPathStillTraversable } from '../agents/targetAllocation.ts';
import type { AgentCoordinationConfig, FirefightingAgent } from '../agents/types.ts';
import { clampEnvironmentalParams } from '../engine/envParams.ts';
import {
  PRESET_ECOLOGICAL_RESERVE_POSITIONS,
  VEGETATION_META,
  getMonitoredAssetsForPreset,
  idx,
  inBounds,
} from '../engine/gridInit.ts';
import { createSeededRng, normalizeSeed } from '../engine/random.ts';
import {
  advanceSimulationState,
  createInitialSimulationState,
  type SimulationStateSnapshot,
} from '../engine/simulationState.ts';
import {
  compareStrategyResults,
} from '../optimization/experimentRunner.ts';
import {
  computeContainmentContingency,
  computePairedMetricSummary,
  deriveBatchSeeds,
} from '../optimization/multiSeedStats.ts';
import {
  allocateBaselineNearest,
  allocateOptimizedHungarian,
  getStrategyLabel,
} from '../optimization/strategies.ts';
import type {
  AllocationStrategy,
  ExperimentAgentConfig,
  ExperimentComparisonSummary,
  MultiSeedPairStrategySnapshot,
  MultiSeedPairSummary,
  StrategyMetricsSummary,
  StrategyRunResult,
} from '../optimization/types.ts';
import { extractGridFeatures } from '../predictive/featureEngineering.ts';
import { predictGridRisk } from '../predictive/riskPredictor.ts';
import type { TrainedRandomForestModel } from '../predictive/types.ts';
import {
  CellState,
  GRID_SIZE,
  MINUTES_PER_STEP,
  TOTAL_CELLS,
  type EnvironmentalParams,
  type GridPoint,
  type SimulationGridData,
} from '../types/fireline.ts';
import { buildFleetForPreset, detectClampedParams } from './scenarios.ts';
import type {
  AgentWorkloadSummary,
  FailureWarning,
  PredictiveEvalMetrics,
  StrategyStressSnapshot,
  StressPairSummary,
  StressScenarioDef,
  StressScenarioRunRecord,
  StressTestBatchRecord,
  WindScheduleEntry,
} from './types.ts';

const UNCALIBRATED_WARNING =
  'Model risk scores are uncalibrated 0–100 outputs (not calibrated probabilities). Evaluation compares t=0 risk classes against synthetic cellular-automaton spread — not real-world wildfire observations.';

const MULTIPLE_COMPARISONS_CAVEAT =
  'Multiple-comparisons caveat: Wilcoxon signed-rank p-values are unadjusted two-sided tests per metric and scenario. Synthetic paired seeds do not represent independent real-world wildfire incidents; interpret p-values with Holm-Bonferroni/FDR caution.';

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

function cloneSim(snap: SimulationStateSnapshot): SimulationStateSnapshot {
  return {
    ...snap,
    params: { ...snap.params },
    grid: cloneGrid(snap.grid),
    history: snap.history.map((h) => ({ ...h })),
  };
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
  let boundaryBurned = 0;
  let ecoBurned = 0;
  let settlementBurned = 0;

  const ecoPos = PRESET_ECOLOGICAL_RESERVE_POSITIONS[grid.presetId];
  const wui = getMonitoredAssetsForPreset(grid.presetId).find((a) => a.id === 'asset-wui')?.gridCell;

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, y);
      const st = grid.states[i];
      if (st === CellState.Burning || st === CellState.Burned) {
        if (st === CellState.Burning) burning++;
        else burned++;
        if (x === 0 || y === 0 || x === GRID_SIZE - 1 || y === GRID_SIZE - 1) {
          boundaryBurned++;
        }
        if (ecoPos && Math.hypot(x - ecoPos.x, y - ecoPos.y) <= 4) {
          ecoBurned++;
        }
        if (wui && Math.hypot(x - wui.x, y - wui.y) <= 4) {
          settlementBurned++;
        }
      }
    }
  }
  return { burning, burned, totalAffected: burning + burned, boundaryBurned, ecoBurned, settlementBurned };
}

function applyExtraIgnitions(grid: SimulationGridData, extraIgnitions?: GridPoint[]): GridPoint[] {
  const applied: GridPoint[] = [];
  if (!extraIgnitions || extraIgnitions.length === 0) return applied;

  for (const rawPt of extraIgnitions) {
    const cx = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(rawPt.x)));
    const cy = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(rawPt.y)));
    let chosen: GridPoint | null = null;

    const isIgnitable = (x: number, y: number) => {
      if (!inBounds(x, y)) return false;
      const i = idx(x, y);
      return grid.states[i] === CellState.Unburned && VEGETATION_META[grid.vegetation[i]].flammability > 0.01;
    };

    if (isIgnitable(cx, cy)) {
      chosen = { x: cx, y: cy };
    } else {
      for (let r = 1; r <= 6 && !chosen; r++) {
        for (let dy = -r; dy <= r && !chosen; dy++) {
          for (let dx = -r; dx <= r && !chosen; dx++) {
            if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) continue;
            if (isIgnitable(cx + dx, cy + dy)) chosen = { x: cx + dx, y: cy + dy };
          }
        }
      }
    }

    if (chosen) {
      const pi = idx(chosen.x, chosen.y);
      grid.states[pi] = CellState.Burning;
      grid.burnTimer[pi] = VEGETATION_META[grid.vegetation[pi]].burnSteps;
      grid.lastIgnitionProb[pi] = 1;
      applied.push(chosen);
    }
  }
  return applied;
}

function applyWindSchedule(
  baseParams: EnvironmentalParams,
  schedule: WindScheduleEntry[] | undefined,
  step: number
): EnvironmentalParams {
  if (!schedule || schedule.length === 0) return baseParams;
  let active: WindScheduleEntry | null = null;
  for (const entry of schedule) {
    if (entry.fromStep <= step && (!active || entry.fromStep >= active.fromStep)) {
      active = entry;
    }
  }
  if (!active) return baseParams;
  return clampEnvironmentalParams({
    ...baseParams,
    windDirectionDeg: active.windDirectionDeg,
    windSpeedKmh: active.windSpeedKmh ?? baseParams.windSpeedKmh,
  });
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
        baseSector: c.baseSector ?? defaults.baseSector,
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

function checkUnreachableAssets(
  grid: SimulationGridData,
  agents: ExperimentAgentConfig[]
): Array<{ id: string; name: string; category: string; gridCell: GridPoint }> {
  const groundStarts = agents.filter(
    (a) => a.enabled && (a.type === 'engine' || a.type === 'hotshot_crew')
  );
  if (groundStarts.length === 0) return [];

  const assets = getMonitoredAssetsForPreset(grid.presetId);
  const unreachable: Array<{ id: string; name: string; category: string; gridCell: GridPoint }> = [];

  for (const asset of assets) {
    const canReach = groundStarts.some((a) => {
      if (Math.hypot(a.startPosition.x - asset.gridCell.x, a.startPosition.y - asset.gridCell.y) <= 1.5) {
        return true;
      }
      const path = findPathAStar(grid, a.type, a.startPosition, asset.gridCell);
      return path.length > 0;
    });
    if (!canReach) {
      unreachable.push({
        id: asset.id,
        name: asset.name,
        category: asset.category ?? 'infrastructure',
        gridCell: { ...asset.gridCell },
      });
    }
  }
  return unreachable;
}

function runStressStrategyPairSide(options: {
  strategy: AllocationStrategy;
  initialSim: SimulationStateSnapshot;
  agentConfigs: ExperimentAgentConfig[];
  durationSteps: number;
  seed: number;
  windSchedule?: WindScheduleEntry[];
  historicalGrid: number[] | null;
  trainedModel: TrainedRandomForestModel | null;
}): StrategyStressSnapshot {
  const {
    strategy,
    initialSim,
    agentConfigs,
    durationSteps,
    seed,
    windSchedule,
    historicalGrid,
    trainedModel,
  } = options;

  const coordConfig: AgentCoordinationConfig = {
    autonomousEnabled: true,
    seed,
    minTargetSpacing: 4,
    refillThresholdPct: 18,
    refillRatePerStep: 35,
    reassignmentThresholdPct: clampReassignmentThresholdPct(20, 20),
  };

  let sim = cloneSim(initialSim);
  let agents = instantiateAgents(agentConfigs, sim.grid);
  const perAgentUnreachable = new Map<string, number>();
  const perAgentReassign = new Map<string, number>();

  let containmentTick: number | null = null;
  let totalDuplicateAssignments = 0;
  let totalUnattendedThreats = 0;
  let activeThreatSteps = 0;
  let suppressionAttempts = 0;
  let extinguishingInterventions = 0;
  let totalUnreachableEvents = 0;
  let totalReassignmentEvents = 0;

  const c0 = countGridStates(sim.grid);
  if (c0.burning === 0) containmentTick = 0;

  let finalTick = 0;
  for (let step = 1; step <= durationSteps; step++) {
    const stepParams = applyWindSchedule(initialSim.params, windSchedule, step);
    const simForStep = stepParams === sim.params ? sim : { ...sim, params: stepParams };
    const stepped = advanceSimulationState(simForStep);
    const states = stepped.grid.states.slice();
    const burnTimer = stepped.grid.burnTimer.slice();
    const workingGrid: SimulationGridData = { ...stepped.grid, states, burnTimer };

    // Strategy fairness: compute predictive inputs ONLY for optimized strategy (pure, zero RNG consumed)
    const predictiveBundle =
      strategy !== 'baseline_nearest'
        ? (() => {
            const { vectors } = extractGridFeatures(workingGrid, stepped.params, historicalGrid);
            const prediction = predictGridRisk(workingGrid, vectors, trainedModel);
            return { vectors, prediction };
          })()
        : null;

    const rng = createSeededRng(seed + stepped.tick * 6271 + 313);

    // Identical cooldown & refill checks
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
          totalUnreachableEvents++;
          perAgentUnreachable.set(agent.id, (perAgentUnreachable.get(agent.id) ?? 0) + 1);
        }
      }
    }

    const prevTargets = new Map<string, string>();
    for (const a of agents) {
      if (a.assignedTarget) prevTargets.set(a.id, `${a.assignedTarget.x},${a.assignedTarget.y}`);
    }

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

    for (const a of agents) {
      const prev = prevTargets.get(a.id);
      if (prev && a.assignedTarget && `${a.assignedTarget.x},${a.assignedTarget.y}` !== prev) {
        totalReassignmentEvents++;
        perAgentReassign.set(a.id, (perAgentReassign.get(a.id) ?? 0) + 1);
      }
    }

    const tickSnap = evaluateTickCoordinationSnapshot(workingGrid, agents);
    if (tickSnap.burningPerimeterCells > 0) {
      activeThreatSteps++;
      totalDuplicateAssignments += tickSnap.duplicateAssignments;
      totalUnattendedThreats += tickSnap.unattendedThreats;
    }

    // Identical movement, path-recovery, refill & suppression loop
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
            Math.round(Math.min(agent.waterCapacity, prevRes + coordConfig.refillRatePerStep) * 10) / 10;
          const added = Math.max(0, Math.round((nextRes - prevRes) * 10) / 10);
          agent.remainingResources = nextRes;
          agent.totalResourcesRefilled = Math.round(((agent.totalResourcesRefilled ?? 0) + added) * 10) / 10;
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
            totalUnreachableEvents++;
            perAgentUnreachable.set(agent.id, (perAgentUnreachable.get(agent.id) ?? 0) + 1);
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
              totalUnreachableEvents++;
              perAgentUnreachable.set(agent.id, (perAgentUnreachable.get(agent.id) ?? 0) + 1);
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
          if (event.cellsExtinguished > 0) extinguishingInterventions++;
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
            totalUnreachableEvents++;
            perAgentUnreachable.set(agent.id, (perAgentUnreachable.get(agent.id) ?? 0) + 1);
          }
        }
      }
    }

    sim = { ...stepped, grid: workingGrid };
    finalTick = stepped.tick;

    const counts = countGridStates(workingGrid);
    if (containmentTick === null && counts.burning === 0) containmentTick = stepped.tick;
    else if (containmentTick !== null && counts.burning > 0) containmentTick = null;

    if (counts.burning === 0) break;
  }

  const finalCounts = countGridStates(sim.grid);
  const finalCoord = computeCoordinationMetrics(agents, [], {
    duplicateAssignments: totalDuplicateAssignments,
    unattendedThreats: activeThreatSteps > 0 ? totalUnattendedThreats / activeThreatSteps : 0,
    suppressionAttempts,
    extinguishingInterventions,
  });

  const perAgentWorkload: AgentWorkloadSummary[] = agents.map((a) => ({
    id: a.id,
    callsign: a.callsign,
    type: a.type,
    distanceKm: Math.round(a.totalDistanceCells * 0.1 * 100) / 100,
    waterConsumed: a.totalResourcesConsumed,
    waterRefilled: a.totalResourcesRefilled ?? 0,
    suppressions: a.suppressionsCount,
    interventions: a.interventionsCount,
    reassignments: perAgentReassign.get(a.id) ?? 0,
    unreachableEvents: perAgentUnreachable.get(a.id) ?? 0,
  }));

  return {
    strategy,
    seed,
    finalTick,
    totalBurnedAreaHa: finalCounts.totalAffected,
    finalBurnedAreaHa: finalCounts.burned,
    contained: finalCounts.burning === 0,
    timeToContainmentMin: containmentTick !== null ? containmentTick * MINUTES_PER_STEP : null,
    uncontainedActiveFires: finalCounts.burning,
    totalWaterConsumed: finalCoord.totalResourceConsumption,
    totalWaterRefilled: finalCoord.totalWaterRefilled ?? 0,
    totalAvailableCapacity: finalCoord.totalAvailableCapacity ?? 0,
    resourceUtilizationPct: finalCoord.resourceUtilizationPct,
    tankTurnoverRatio: finalCoord.tankTurnoverRatio ?? 0,
    totalTravelDistanceKm: finalCoord.totalTravelDistanceKm,
    successfulSuppressions: finalCoord.successfulSuppressions,
    successfulSuppressionRatePct: finalCoord.successfulSuppressionRatePct,
    duplicateAssignments: totalDuplicateAssignments,
    meanUnattendedThreats: activeThreatSteps > 0 ? totalUnattendedThreats / activeThreatSteps : 0,
    agentWorkloadBalancePct: finalCoord.agentWorkloadBalancePct,
    resourceAllocationEfficiency: finalCoord.resourceAllocationEfficiency,
    averageResponseTimeMin: finalCoord.averageResponseTimeMin,
    unreachableTargetEvents: totalUnreachableEvents,
    reassignmentEvents: totalReassignmentEvents,
    boundaryCellsBurned: finalCounts.boundaryBurned,
    ecologicalCellsBurned: finalCounts.ecoBurned,
    settlementCellsBurned: finalCounts.settlementBurned,
    finalGridSnapshotChecksum: gridChecksum(sim.grid),
    perAgentWorkload,
  };
}

function toStrategyRunResult(snap: StrategyStressSnapshot, durationSteps: number): StrategyRunResult {
  const metrics: StrategyMetricsSummary = {
    totalBurnedAreaHa: snap.totalBurnedAreaHa,
    finalBurnedAreaHa: snap.finalBurnedAreaHa,
    timeToContainmentMin: snap.timeToContainmentMin,
    contained: snap.contained,
    totalWaterConsumed: snap.totalWaterConsumed,
    totalWaterRefilled: snap.totalWaterRefilled,
    totalAvailableCapacity: snap.totalAvailableCapacity,
    resourceUtilizationPct: snap.resourceUtilizationPct,
    tankTurnoverRatio: snap.tankTurnoverRatio,
    totalTravelDistanceKm: snap.totalTravelDistanceKm,
    totalTravelDistanceCells: Math.round(snap.totalTravelDistanceKm * 10),
    successfulSuppressions: snap.successfulSuppressions,
    successfulSuppressionRatePct: snap.successfulSuppressionRatePct,
    interventionsCount: snap.perAgentWorkload.reduce((acc, a) => acc + a.interventions, 0),
    duplicateAssignments: snap.duplicateAssignments,
    meanUnattendedThreats: snap.meanUnattendedThreats,
    agentWorkloadBalancePct: snap.agentWorkloadBalancePct,
    resourceAllocationEfficiency: snap.resourceAllocationEfficiency,
    remainingResources: Math.max(0, snap.totalAvailableCapacity - snap.totalWaterConsumed),
    totalWaterCapacity: snap.totalAvailableCapacity,
    remainingResourcePct:
      snap.totalAvailableCapacity > 0
        ? Math.max(0, Math.min(100, 100 - snap.resourceUtilizationPct))
        : 0,
    uncontainedActiveFires: snap.uncontainedActiveFires,
    averageResponseTimeMin: snap.averageResponseTimeMin,
  };
  return {
    strategy: snap.strategy,
    label: getStrategyLabel(snap.strategy),
    seed: snap.seed,
    durationSteps,
    finalTick: snap.finalTick,
    metrics,
    timeSeries: [],
    finalGridSnapshotChecksum: snap.finalGridSnapshotChecksum,
  };
}

function toPairSnapshot(s: StrategyStressSnapshot): MultiSeedPairStrategySnapshot {
  return {
    totalBurnedAreaHa: s.totalBurnedAreaHa,
    finalBurnedAreaHa: s.finalBurnedAreaHa,
    contained: s.contained,
    timeToContainmentMin: s.timeToContainmentMin,
    totalWaterConsumed: s.totalWaterConsumed,
    totalTravelDistanceKm: s.totalTravelDistanceKm,
    successfulSuppressions: s.successfulSuppressions,
    uncontainedActiveFires: s.uncontainedActiveFires,
    finalTick: s.finalTick,
    averageResponseTimeMin: s.averageResponseTimeMin,
    totalWaterRefilled: s.totalWaterRefilled,
    totalAvailableCapacity: s.totalAvailableCapacity,
    resourceUtilizationPct: s.resourceUtilizationPct,
    tankTurnoverRatio: s.tankTurnoverRatio,
    successfulSuppressionRatePct: s.successfulSuppressionRatePct,
    duplicateAssignments: s.duplicateAssignments,
    meanUnattendedThreats: s.meanUnattendedThreats,
    agentWorkloadBalancePct: s.agentWorkloadBalancePct,
    resourceAllocationEfficiency: s.resourceAllocationEfficiency,
  };
}

/**
 * Evaluates t=0 predictive risk classifications (HIGH/CRITICAL = positive)
 * against uncontrolled synthetic cellular-automaton spread over horizonSteps.
 */
export function evaluatePredictiveAgainstSimulation(options: {
  initialSim: SimulationStateSnapshot;
  horizonSteps?: number;
  windSchedule?: WindScheduleEntry[];
  historicalGrid?: number[] | null;
  trainedModel?: TrainedRandomForestModel | null;
}): PredictiveEvalMetrics {
  const { initialSim, windSchedule, historicalGrid = null, trainedModel = null } = options;
  const horizonSteps = Math.max(1, Math.min(36, Math.round(options.horizonSteps ?? 12)));

  const { vectors } = extractGridFeatures(initialSim.grid, initialSim.params, historicalGrid);
  const pred = predictGridRisk(initialSim.grid, vectors, trainedModel);

  let rollout = cloneSim(initialSim);
  for (let s = 1; s <= horizonSteps; s++) {
    const p = applyWindSchedule(initialSim.params, windSchedule, s);
    rollout = advanceSimulationState(p === rollout.params ? rollout : { ...rollout, params: p });
    if (rollout.lifecycle === 'completed') break;
  }

  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;

  for (let i = 0; i < TOTAL_CELLS; i++) {
    // Evaluate strictly on initially unburned land cells
    if (initialSim.grid.states[i] !== CellState.Unburned) continue;
    const predictedPositive = pred.riskClassGrid[i] >= 2; // HIGH (2) or CRITICAL (3)
    const actualPositive =
      rollout.grid.states[i] === CellState.Burning || rollout.grid.states[i] === CellState.Burned;

    if (predictedPositive && actualPositive) tp++;
    else if (predictedPositive && !actualPositive) fp++;
    else if (!predictedPositive && !actualPositive) tn++;
    else fn++;
  }

  const precision = tp + fp > 0 ? Math.round((tp / (tp + fp)) * 1000) / 1000 : null;
  const recall = tp + fn > 0 ? Math.round((tp / (tp + fn)) * 1000) / 1000 : null;
  const specificity = tn + fp > 0 ? Math.round((tn / (tn + fp)) * 1000) / 1000 : null;
  const f1 =
    precision !== null && recall !== null && precision + recall > 0
      ? Math.round(((2 * precision * recall) / (precision + recall)) * 1000) / 1000
      : null;
  const total = tp + fp + tn + fn;
  const accuracy = total > 0 ? Math.round(((tp + tn) / total) * 1000) / 1000 : null;

  return {
    horizonSteps,
    horizonMinutes: horizonSteps * MINUTES_PER_STEP,
    modelOrigin: pred.modelOrigin,
    isSyntheticOutcomeEval: true,
    evaluatedUnburnedCells: total,
    tp,
    fp,
    tn,
    fn,
    predictedHighRiskCount: tp + fp,
    actualBurnedCount: tp + fn,
    highRiskUnburnedCount: fp,
    unpredictedSpreadCount: fn,
    precision,
    recall,
    specificity,
    f1,
    accuracy,
    uncalibratedScoreWarning: UNCALIBRATED_WARNING,
  };
}

export function detectStressFailures(input: {
  clampedParamKeys: string[];
  unreachableAssets: Array<{ id: string; name: string }>;
  pairs: StressPairSummary[];
  burnMetricSummary: { validPairCount: number; wilcoxonTest: { zeroDifferencesExcluded: number; effectiveSampleSize: number } } | undefined;
  predictiveEval: PredictiveEvalMetrics | null;
}): FailureWarning[] {
  const warnings: FailureWarning[] = [];
  const { clampedParamKeys, unreachableAssets, pairs, burnMetricSummary, predictiveEval } = input;

  if (clampedParamKeys.length > 0) {
    warnings.push({
      code: 'clamped_scenario_input',
      severity: 'warning',
      message: `Scenario inputs exceeded ENV_PARAM_BOUNDS and were clamped: ${clampedParamKeys.join(', ')}.`,
    });
  }

  if (unreachableAssets.length > 0) {
    warnings.push({
      code: 'unreachable_asset',
      severity: 'warning',
      message: `${unreachableAssets.length} monitored asset(s) unreachable by ground A* from staged fleet.`,
      detail: unreachableAssets.map((a) => a.name).join(', '),
    });
  }

  if (pairs.length === 0) {
    warnings.push({
      code: 'insufficient_sample_size',
      severity: 'critical',
      message: 'Zero completed paired runs — cannot compute robustness statistics.',
    });
    return warnings;
  }

  if (pairs.length < 5) {
    warnings.push({
      code: 'insufficient_sample_size',
      severity: 'info',
      message: `Small paired sample (n=${pairs.length}). Statistical power is low; treat comparisons as descriptive.`,
    });
  }

  const baseUnreach = pairs.reduce((a, p) => a + p.baseline.unreachableTargetEvents, 0);
  const optUnreach = pairs.reduce((a, p) => a + p.optimized.unreachableTargetEvents, 0);
  if (baseUnreach > 0 || optUnreach > 0) {
    warnings.push({
      code: 'unreachable_target',
      severity: 'warning',
      message: `Agents encountered unreachable targets (baseline: ${baseUnreach}, optimised: ${optUnreach} events).`,
    });
  }

  const baseReassign = pairs.reduce((a, p) => a + p.baseline.reassignmentEvents, 0);
  const optReassign = pairs.reduce((a, p) => a + p.optimized.reassignmentEvents, 0);
  if (Math.max(baseReassign, optReassign) >= pairs.length * 10) {
    warnings.push({
      code: 'repeated_reassignment',
      severity: 'warning',
      message: `Elevated target reassignment detected (baseline: ${baseReassign}, optimised: ${optReassign} across ${pairs.length} pairs).`,
    });
  }

  const maxUnattended = Math.max(
    ...pairs.flatMap((p) => [p.baseline.meanUnattendedThreats, p.optimized.meanUnattendedThreats])
  );
  if (maxUnattended >= 8) {
    warnings.push({
      code: 'unattended_threats',
      severity: 'warning',
      message: `High unattended active perimeter threat (peak ${maxUnattended.toFixed(1)} uncovered cells/step).`,
    });
  }

  const maxUtil = Math.max(
    ...pairs.flatMap((p) => [p.baseline.resourceUtilizationPct, p.optimized.resourceUtilizationPct])
  );
  const maxTurnover = Math.max(
    ...pairs.flatMap((p) => [p.baseline.tankTurnoverRatio, p.optimized.tankTurnoverRatio])
  );
  if (maxTurnover >= 1.5 || maxUtil >= 95) {
    warnings.push({
      code: 'excessive_resource_consumption',
      severity: 'warning',
      message: `Heavy water/retardant demand (peak util ${maxUtil.toFixed(1)}%, peak turnover ${maxTurnover.toFixed(2)}× tanks).`,
    });
  }

  const maxBoundary = Math.max(
    ...pairs.flatMap((p) => [p.baseline.boundaryCellsBurned, p.optimized.boundaryCellsBurned])
  );
  if (maxBoundary > 0) {
    warnings.push({
      code: 'early_boundary_contact',
      severity: 'info',
      message: `Fire reached domain boundary (up to ${maxBoundary} edge cells burned); spread beyond 64×64 domain is truncated.`,
    });
  }

  if (
    burnMetricSummary &&
    burnMetricSummary.validPairCount >= 2 &&
    burnMetricSummary.wilcoxonTest.effectiveSampleSize === 0
  ) {
    warnings.push({
      code: 'degenerate_statistical_comparison',
      severity: 'info',
      message: 'All paired burned-area differences were zero (degenerate comparison; Wilcoxon p-value undefined).',
    });
  }

  if (predictiveEval) {
    if (predictiveEval.recall !== null && predictiveEval.recall < 0.5 && predictiveEval.actualBurnedCount >= 5) {
      warnings.push({
        code: 'predictive_high_false_negatives',
        severity: 'warning',
        message: `Low recall against synthetic spread (${(predictiveEval.recall * 100).toFixed(1)}%; ${predictiveEval.fn} unpredicted spread cells).`,
      });
    }
    if (predictiveEval.precision !== null && predictiveEval.precision < 0.25 && predictiveEval.predictedHighRiskCount >= 20) {
      warnings.push({
        code: 'predictive_high_false_positives',
        severity: 'info',
        message: `Low precision (${(predictiveEval.precision * 100).toFixed(1)}%; ${predictiveEval.fp} HIGH/CRITICAL cells remained unburned by T+${predictiveEval.horizonMinutes}m).`,
      });
    }
  }

  return warnings;
}

export function runStressScenario(
  def: StressScenarioDef,
  options?: {
    pairCountOverride?: number;
    durationStepsOverride?: number;
    baseSeedOverride?: number;
    historicalGrid?: number[] | null;
    trainedModel?: TrainedRandomForestModel | null;
  }
): StressScenarioRunRecord {
  const startMs = Date.now();
  const baseSeed = normalizeSeed(options?.baseSeedOverride ?? def.baseSeed);
  const pairCount = Math.max(1, Math.min(10, Math.round(options?.pairCountOverride ?? def.pairCount)));
  const durationSteps = Math.max(1, Math.min(60, Math.round(options?.durationStepsOverride ?? def.durationSteps)));

  const { clamped: envParams, clampedKeys } = detectClampedParams(def.params);
  const derivedSeeds = deriveBatchSeeds(baseSeed, pairCount);

  // Use pair 0 initial grid for asset reachability & fleet metadata
  const templateSim = createInitialSimulationState({
    presetId: def.presetId,
    seed: derivedSeeds[0],
    params: envParams,
    initialIgnition: def.initialIgnition,
  });
  const appliedExtras = applyExtraIgnitions(templateSim.grid, def.extraIgnitions);
  const { agents: fleetConfigs, summary: fleetSummary } = buildFleetForPreset(
    def.presetId,
    templateSim.grid,
    def.fleetPreset
  );
  const unreachableAssets = checkUnreachableAssets(templateSim.grid, fleetConfigs);

  const pairs: StressPairSummary[] = [];
  const msPairs: MultiSeedPairSummary[] = [];
  const verdictCounts: Record<ExperimentComparisonSummary['overallVerdict'], number> = {
    optimized_better: 0,
    baseline_better: 0,
    mixed_tradeoffs: 0,
    equivalent: 0,
  };
  let allControlledConditionsVerified = true;

  for (let i = 0; i < derivedSeeds.length; i++) {
    const seed = derivedSeeds[i];
    const baseInitial = createInitialSimulationState({
      presetId: def.presetId,
      seed,
      params: envParams,
      initialIgnition: def.initialIgnition,
    });
    applyExtraIgnitions(baseInitial.grid, def.extraIgnitions);

    const baselineInput = cloneSim(baseInitial);
    const optimizedInput = cloneSim(baseInitial);
    const preA = gridChecksum(baselineInput.grid);
    const preB = gridChecksum(optimizedInput.grid);

    const baseline = runStressStrategyPairSide({
      strategy: 'baseline_nearest',
      initialSim: baselineInput,
      agentConfigs: fleetConfigs,
      durationSteps,
      seed,
      windSchedule: def.windSchedule,
      historicalGrid: options?.historicalGrid ?? null,
      trainedModel: options?.trainedModel ?? null,
    });

    const postB = gridChecksum(optimizedInput.grid);
    const verified = preA === preB && preB === postB;
    if (!verified) allControlledConditionsVerified = false;

    const optimized = runStressStrategyPairSide({
      strategy: 'optimized_hungarian',
      initialSim: optimizedInput,
      agentConfigs: fleetConfigs,
      durationSteps,
      seed,
      windSchedule: def.windSchedule,
      historicalGrid: options?.historicalGrid ?? null,
      trainedModel: options?.trainedModel ?? null,
    });

    const comp = compareStrategyResults(
      toStrategyRunResult(baseline, durationSteps),
      toStrategyRunResult(optimized, durationSteps),
      verified
    );
    verdictCounts[comp.overallVerdict]++;

    pairs.push({
      pairIndex: i,
      seed,
      controlledConditionsVerified: verified,
      overallVerdict: comp.overallVerdict,
      baseline,
      optimized,
    });
    msPairs.push({
      pairIndex: i,
      seed,
      controlledConditionsVerified: verified,
      overallVerdict: comp.overallVerdict,
      baseline: toPairSnapshot(baseline),
      optimized: toPairSnapshot(optimized),
    });
  }

  const bootstrapResamples = 500;
  const metricSpecs: Array<{
    key: keyof MultiSeedPairStrategySnapshot;
    label: string;
    unit: string;
    higherIsBetter: boolean;
  }> = [
    { key: 'totalBurnedAreaHa', label: 'Total Burned Area', unit: 'ha', higherIsBetter: false },
    { key: 'totalWaterConsumed', label: 'Total Water Consumed', unit: 'units', higherIsBetter: false },
    { key: 'totalTravelDistanceKm', label: 'Total Travel Distance', unit: 'km', higherIsBetter: false },
    { key: 'successfulSuppressions', label: 'Successful Suppressions', unit: 'cells', higherIsBetter: true },
    { key: 'uncontainedActiveFires', label: 'Uncontained Active Fires', unit: 'cells', higherIsBetter: false },
  ];
  const coordSpecs: Array<{
    key: keyof MultiSeedPairStrategySnapshot;
    label: string;
    unit: string;
    higherIsBetter: boolean;
    isTradeOffMetric?: boolean;
  }> = [
    { key: 'averageResponseTimeMin', label: 'Avg Response Time', unit: 'min', higherIsBetter: false },
    { key: 'resourceUtilizationPct', label: 'Resource Utilisation (Incl. Refills)', unit: '%', higherIsBetter: false },
    { key: 'duplicateAssignments', label: 'Duplicate Assignments', unit: 'events', higherIsBetter: false },
    { key: 'meanUnattendedThreats', label: 'Mean Unattended Threats', unit: 'cells/step', higherIsBetter: false },
    { key: 'agentWorkloadBalancePct', label: 'Workload Balance (Jain, Trade-off)', unit: '%', higherIsBetter: true, isTradeOffMetric: true },
  ];

  const metricSummaries = metricSpecs.map((spec, sIdx) =>
    computePairedMetricSummary({
      key: spec.key,
      label: spec.label,
      unit: spec.unit,
      higherIsBetter: spec.higherIsBetter,
      baselineValues: msPairs.map((p) => p.baseline[spec.key] as number),
      optimizedValues: msPairs.map((p) => p.optimized[spec.key] as number),
      baseSeed,
      bootstrapResamples,
      streamSalt: sIdx + 1,
    })
  );
  const coordinationMetricSummaries = coordSpecs.map((spec, sIdx) =>
    computePairedMetricSummary({
      key: spec.key,
      label: spec.label,
      unit: spec.unit,
      higherIsBetter: spec.higherIsBetter,
      baselineValues: msPairs.map((p) => {
        const v = p.baseline[spec.key];
        return typeof v === 'number' && Number.isFinite(v) ? v : null;
      }),
      optimizedValues: msPairs.map((p) => {
        const v = p.optimized[spec.key];
        return typeof v === 'number' && Number.isFinite(v) ? v : null;
      }),
      baseSeed,
      bootstrapResamples,
      streamSalt: 100 + sIdx,
      isTradeOffMetric: spec.isTradeOffMetric,
    })
  );
  const containmentContingency = computeContainmentContingency(msPairs, baseSeed, bootstrapResamples);

  const predictiveEval = evaluatePredictiveAgainstSimulation({
    initialSim: templateSim,
    horizonSteps: Math.min(12, durationSteps),
    windSchedule: def.windSchedule,
    historicalGrid: options?.historicalGrid ?? null,
    trainedModel: options?.trainedModel ?? null,
  });

  const warnings = detectStressFailures({
    clampedParamKeys: clampedKeys,
    unreachableAssets,
    pairs,
    burnMetricSummary: metricSummaries[0],
    predictiveEval,
  });

  const hasCritical = warnings.some((w) => w.severity === 'critical');
  const hasWarn = warnings.some((w) => w.severity === 'warning');
  const status: StressScenarioRunRecord['status'] = hasCritical
    ? 'failed'
    : hasWarn
      ? 'warning'
      : 'completed';

  return {
    id: `STR-${def.id}-${baseSeed}`,
    scenarioId: def.id,
    scenarioName: def.name,
    category: def.category,
    description: def.description,
    presetId: def.presetId,
    datasetProvenance: {
      origin: 'synthetic_stress_scenario',
      isRealWorldData: false,
      note: 'Synthetic stress-test scenario constrained to ENV_PARAM_BOUNDS — not observed wildfire or weather-station data.',
    },
    envParams,
    clampedParamKeys: clampedKeys,
    windScheduleApplied: def.windSchedule ? [...def.windSchedule] : [],
    ignitionConfig: {
      primary: { ...templateSim.grid.initialIgnition },
      extraIgnitions: appliedExtras,
      totalIgnitionPoints: 1 + appliedExtras.length,
    },
    fleetSummary,
    durationSteps,
    baseSeed,
    derivedSeeds,
    completedPairs: pairs.length,
    allControlledConditionsVerified,
    status,
    verdictCounts,
    containmentContingency,
    metricSummaries,
    coordinationMetricSummaries,
    unreachableAssets,
    baselineUnreachableTargetTotal: pairs.reduce((a, p) => a + p.baseline.unreachableTargetEvents, 0),
    optimizedUnreachableTargetTotal: pairs.reduce((a, p) => a + p.optimized.unreachableTargetEvents, 0),
    baselineReassignmentTotal: pairs.reduce((a, p) => a + p.baseline.reassignmentEvents, 0),
    optimizedReassignmentTotal: pairs.reduce((a, p) => a + p.optimized.reassignmentEvents, 0),
    baselineBoundaryBurnedMax: Math.max(...pairs.map((p) => p.baseline.boundaryCellsBurned)),
    optimizedBoundaryBurnedMax: Math.max(...pairs.map((p) => p.optimized.boundaryCellsBurned)),
    baselineEcologicalBurnedMax: Math.max(...pairs.map((p) => p.baseline.ecologicalCellsBurned)),
    optimizedEcologicalBurnedMax: Math.max(...pairs.map((p) => p.optimized.ecologicalCellsBurned)),
    baselineSettlementBurnedMax: Math.max(...pairs.map((p) => p.baseline.settlementCellsBurned)),
    optimizedSettlementBurnedMax: Math.max(...pairs.map((p) => p.optimized.settlementCellsBurned)),
    predictiveEval,
    warnings,
    runtimeMs: Math.max(1, Date.now() - startMs),
    createdAt: new Date().toISOString(),
  };
}

export function runStressSuite(options: {
  name: string;
  suiteType: StressTestBatchRecord['suiteType'];
  scenarios: StressScenarioDef[];
  pairCountOverride?: number;
  durationStepsOverride?: number;
  historicalGrid?: number[] | null;
  trainedModel?: TrainedRandomForestModel | null;
}): StressTestBatchRecord {
  const startMs = Date.now();
  const runs = options.scenarios.map((def) =>
    runStressScenario(def, {
      pairCountOverride: options.pairCountOverride,
      durationStepsOverride: options.durationStepsOverride,
      historicalGrid: options.historicalGrid ?? null,
      trainedModel: options.trainedModel ?? null,
    })
  );

  const warningCount = runs.reduce((acc, r) => acc + r.warnings.length, 0);
  const criticalWarningCount = runs.reduce(
    (acc, r) => acc + r.warnings.filter((w) => w.severity === 'critical').length,
    0
  );

  return {
    id: `STBATCH-${Date.now().toString(36).toUpperCase()}-${runs.length}`,
    name: options.name,
    suiteType: options.suiteType,
    createdAt: new Date().toISOString(),
    runtimeMs: Math.max(1, Date.now() - startMs),
    dataOrigin: 'synthetic_stress_evaluation',
    totalScenarios: options.scenarios.length,
    completedScenarios: runs.filter((r) => r.status !== 'failed').length,
    warningCount,
    criticalWarningCount,
    multipleComparisonsCaveat: MULTIPLE_COMPARISONS_CAVEAT,
    runs,
  };
}
