import assert from 'node:assert/strict';
import { DEFAULT_ENV_PARAMS } from '../engine/simulationEngine.ts';
import { getMonitoredAssetsForPreset, idx } from '../engine/gridInit.ts';
import { extractGridFeatures } from '../predictive/featureEngineering.ts';
import { predictGridRisk } from '../predictive/riskPredictor.ts';
import {
  computeReachabilityMap,
  evaluateTargetReachability,
} from '../agents/pathfinding.ts';
import {
  createThreatEvaluationContext,
  evaluateBurningCellThreat,
} from '../agents/threatScoring.ts';
import {
  allocateTargetsToAgents,
  identifyPriorityTargets,
  isPathStillTraversable,
} from '../agents/targetAllocation.ts';
import {
  computeCoordinationMetrics,
  createDefaultFleet,
  createInitialAgentSystemState,
  assignAgentManualTarget,
  evaluateTickCoordinationSnapshot,
  stepAgentCoordination,
} from '../agents/agentEngine.ts';
import {
  allocateBaselineNearest,
  allocateOptimizedHungarian,
  computeAssignmentCost,
} from './strategies.ts';
import {
  buildDefaultExperimentConfig,
  runControlledExperiment,
} from './experimentRunner.ts';
import {
  aggregateMultiSeedResults,
  buildMultiSeedExperimentConfig,
  computeWilcoxonSignedRankTest,
  deriveBatchSeeds,
  extractMultiSeedPairSummary,
} from './multiSeedStats.ts';
import { validateCompletedMultiSeedRecord } from '../../server/multiSeedRoutes.ts';
import { serializeMultiSeedToCsv } from './exportUtils.ts';
import { CellState, GRID_SIZE, TOTAL_CELLS, type SimulationGridData } from '../types/fireline.ts';

function createCleanGrassGrid(seed = 104729): SimulationGridData {
  return {
    size: GRID_SIZE,
    seed,
    presetId: 'cedar_ridge',
    initialIgnition: { x: 20, y: 20 },
    states: new Array<number>(TOTAL_CELLS).fill(CellState.Unburned),
    burnTimer: new Array<number>(TOTAL_CELLS).fill(0),
    elevation: new Array<number>(TOTAL_CELLS).fill(400),
    vegetation: new Array(TOTAL_CELLS).fill('grassland'),
    fuelLoad: new Array<number>(TOTAL_CELLS).fill(0.8),
    moisture: new Array<number>(TOTAL_CELLS).fill(0.15),
    lastIgnitionProb: new Array<number>(TOTAL_CELLS).fill(0),
  };
}

function buildTestPred(grid: SimulationGridData) {
  const { vectors } = extractGridFeatures(grid, DEFAULT_ENV_PARAMS);
  const summary = predictGridRisk(grid, vectors, null);
  return { featureVectors: vectors, summary };
}

const DEFAULT_COORDINATION_CONFIG_FOR_TEST = {
  autonomousEnabled: true,
  seed: 104729,
  minTargetSpacing: 4,
  refillThresholdPct: 18,
  refillRatePerStep: 35,
  reassignmentThresholdPct: 20,
};

let passed = 0;

function test(name: string, fn: () => void) {
  fn();
  passed++;
  console.log(`PASS: ${name}`);
}

test('1. Ecological & wildlife zones exist across presets and boost fire threat priority', () => {
  for (const presetId of ['cedar_ridge', 'mesa_canyon', 'delta_basin'] as const) {
    const assets = getMonitoredAssetsForPreset(presetId);
    const eco = assets.find((a) => a.id === 'asset-ecology-reserve');
    const wildlife = assets.find((a) => a.id === 'asset-wildlife-corridor');
    assert.ok(eco, `Expected Ecological Reserve asset in ${presetId}`);
    assert.ok(wildlife, `Expected Wildlife Corridor asset in ${presetId}`);
  }

  const grid = createCleanGrassGrid();
  const ecoAsset = getMonitoredAssetsForPreset('cedar_ridge').find(
    (a) => a.id === 'asset-ecology-reserve'
  )!;
  const nearEcoX = Math.max(0, Math.min(GRID_SIZE - 1, ecoAsset.gridCell.x + 1));
  const nearEcoY = ecoAsset.gridCell.y;
  const farX = 60;
  const farY = 4;

  grid.states[idx(nearEcoX, nearEcoY)] = CellState.Burning;
  grid.burnTimer[idx(nearEcoX, nearEcoY)] = 5;
  grid.states[idx(farX, farY)] = CellState.Burning;
  grid.burnTimer[idx(farX, farY)] = 5;

  const pred = buildTestPred(grid);
  const ctx = createThreatEvaluationContext(
    grid,
    pred.featureVectors,
    pred.summary,
    DEFAULT_ENV_PARAMS
  );
  const ecoThreat = evaluateBurningCellThreat(nearEcoX, nearEcoY, ctx);
  const remoteThreat = evaluateBurningCellThreat(farX, farY, ctx);

  assert.ok(
    ecoThreat.ecologicalThreatBonus > 0,
    'Expected positive ecological threat bonus near ecological reserve'
  );
  assert.ok(
    ecoThreat.ecologicalThreatBonus > remoteThreat.ecologicalThreatBonus,
    'Fire near ecological reserve must have higher ecological threat bonus than remote fire'
  );
  assert.ok(
    ecoThreat.rawThreatScore > remoteThreat.rawThreatScore,
    'Fire burning adjacent to ecological reserve should outrank identical remote fire'
  );
});

test('2. Live coordination enforces water-barrier reachability, hysteresis, and recon isolation', () => {
  const grid = createCleanGrassGrid();
  // Create a full north-south water barrier across x = 30
  for (let y = 0; y < GRID_SIZE; y++) {
    grid.states[idx(30, y)] = CellState.Water;
  }
  // Single fire on the east side (isolated from west-side ground units)
  grid.states[idx(42, 30)] = CellState.Burning;
  grid.burnTimer[idx(42, 30)] = 6;

  const pred = buildTestPred(grid);
  const agentState = createInitialAgentSystemState(104729, { autonomousEnabled: true });
  const engine = agentState.agents.find((a) => a.type === 'engine')!;
  const heli = agentState.agents.find((a) => a.type === 'helicopter')!;
  const recon = agentState.agents.find((a) => a.type === 'recon_drone')!;

  engine.position = { x: 10, y: 30 };
  heli.position = { x: 12, y: 30 };
  recon.position = { x: 14, y: 30 };

  const targets = identifyPriorityTargets(
    grid,
    pred.summary,
    pred.featureVectors,
    18,
    DEFAULT_ENV_PARAMS
  );
  const { agents } = allocateTargetsToAgents(
    grid,
    [engine, heli, recon],
    targets,
    { ...agentState.config, reassignmentThresholdPct: 40 },
    1
  );

  const allocEngine = agents.find((a) => a.id === engine.id)!;
  const allocHeli = agents.find((a) => a.id === heli.id)!;
  const allocRecon = agents.find((a) => a.id === recon.id)!;

  assert.equal(
    allocEngine.assignedTarget,
    null,
    'Ground engine blocked by continuous water barrier must not be dispatched to unreachable east fire'
  );
  assert.ok(
    allocHeli.assignedTarget && allocHeli.assignedTarget.x === 42 && allocHeli.assignedTarget.y === 30,
    'Helicopter must traverse water barrier and claim the east fire'
  );
  assert.equal(
    allocRecon.type,
    'recon_drone',
    'Recon drone remains tracked separately from suppression claims'
  );

  // Hysteresis check: with threshold 100%, an already en-route engine targeting a still-burning
  // reachable fire does not ping-pong to a marginally closer cell
  const openGrid = createCleanGrassGrid();
  openGrid.states[idx(25, 25)] = CellState.Burning;
  openGrid.burnTimer[idx(25, 25)] = 6;
  openGrid.states[idx(21, 21)] = CellState.Burning;
  openGrid.burnTimer[idx(21, 21)] = 6;

  const openPred = buildTestPred(openGrid);
  const openTargets = identifyPriorityTargets(
    openGrid,
    openPred.summary,
    openPred.featureVectors,
    18,
    DEFAULT_ENV_PARAMS
  );
  const movingEngine = {
    ...createDefaultFleet()[0],
    position: { x: 20, y: 21 },
    status: 'en_route' as const,
    assignedTarget: {
      x: 25,
      y: 25,
      priorityScore: 80,
      riskClass: 'HIGH' as const,
      reason: 'Active head fire',
      assignedAtTick: 1,
    },
    path: [
      { x: 21, y: 22 },
      { x: 22, y: 23 },
      { x: 23, y: 24 },
      { x: 24, y: 25 },
      { x: 25, y: 25 },
    ],
  };
  const { agents: keptAgents } = allocateTargetsToAgents(
    openGrid,
    [movingEngine],
    openTargets,
    { ...agentState.config, reassignmentThresholdPct: 100 },
    2
  );
  assert.deepEqual(
    { x: keptAgents[0].assignedTarget?.x, y: keptAgents[0].assignedTarget?.y },
    { x: 25, y: 25 },
    '100% reassignmentThresholdPct must preserve existing reachable burning target'
  );
});

test('3. En-route ground unit dynamically reroutes via A* when fire blocks its active path (including manual override)', () => {
  const grid = createCleanGrassGrid();
  grid.states[idx(20, 20)] = CellState.Burning;
  grid.burnTimer[idx(20, 20)] = 6;

  const pred = buildTestPred(grid);
  let state = createInitialAgentSystemState(104729, { autonomousEnabled: false });
  const engineId = state.agents.find((a) => a.type === 'engine')!.id;
  state = {
    ...state,
    agents: state.agents.map((a) =>
      a.id === engineId ? { ...a, position: { x: 10, y: 20 } } : a
    ),
  };

  state = assignAgentManualTarget(state, grid, engineId, { x: 20, y: 20 }, 1);
  const beforeEngine = state.agents.find((a) => a.id === engineId)!;
  assert.ok(beforeEngine.path.length > 0);
  const midPt = beforeEngine.path[Math.floor(beforeEngine.path.length / 2)];

  // Ignite a cell directly on the middle of the planned path
  grid.states[idx(midPt.x, midPt.y)] = CellState.Burning;
  grid.burnTimer[idx(midPt.x, midPt.y)] = 6;
  assert.equal(
    isPathStillTraversable(grid, beforeEngine),
    false,
    'Planned path intersecting newly burning cell must fail traversability check'
  );

  const stepped = stepAgentCoordination({
    agentState: state,
    grid,
    params: DEFAULT_ENV_PARAMS,
    prediction: pred.summary,
    featureVectors: pred.featureVectors,
    tick: 2,
  });

  const afterEngine = stepped.nextAgentState.agents.find((a) => a.id === engineId)!;
  assert.ok(
    afterEngine.assignedTarget &&
      afterEngine.assignedTarget.x === 20 &&
      afterEngine.assignedTarget.y === 20,
    'Engine should stay committed to manual target after rerouting'
  );
  for (const pt of afterEngine.path) {
    assert.notDeepEqual(pt, midPt, 'Rerouted A* path must avoid the obstructing burning cell');
  }
});

test('4. Optimized Hungarian limits redundant stacking on isolated 1-cell ignition and scores barriers Infinite', () => {
  const grid = createCleanGrassGrid();
  grid.states[idx(25, 25)] = CellState.Burning;
  grid.burnTimer[idx(25, 25)] = 6;

  const pred = buildTestPred(grid);
  const fleet = createDefaultFleet().map((a, i) => ({
    ...a,
    position: { x: 20 + i, y: 20 },
  }));

  const res = allocateOptimizedHungarian(
    grid,
    fleet,
    pred.summary,
    pred.featureVectors,
    DEFAULT_COORDINATION_CONFIG_FOR_TEST,
    1,
    DEFAULT_ENV_PARAMS
  );

  const suppressingOrEnRouteCount = res.agents.filter(
    (a) => a.type !== 'recon_drone' && a.assignedTarget !== null
  ).length;

  assert.equal(
    suppressingOrEnRouteCount,
    1,
    'Single isolated burning cell must claim exactly 1 suppression unit rather than stacking the entire fleet'
  );

  // Verify computeAssignmentCost returns Infinity for non-finite pathCost across a barrier
  for (let y = 0; y < GRID_SIZE; y++) {
    grid.states[idx(23, y)] = CellState.Water;
  }
  const groundUnit = fleet.find((a) => a.type === 'engine')!;
  const reachMap = computeReachabilityMap(grid, groundUnit.type, { x: 10, y: 25 });
  const reach = evaluateTargetReachability(
    reachMap,
    { x: 25, y: 25 },
    groundUnit.operationalRange
  );
  assert.equal(reach.reachable, false);
  const cost = computeAssignmentCost({
    agent: groundUnit,
    target: {
      x: 25,
      y: 25,
      priorityScore: 90,
      riskClass: 'CRITICAL',
      isBurning: true,
      distanceToFireM: 0,
      assetThreatBonus: 10,
      reason: 'Barrier test',
      assignedAgentId: null,
    },
    grid,
    featureVectors: pred.featureVectors,
    claimedPoints: [],
    minTargetSpacing: 4,
    pathCost: reach.pathCost,
  });
  assert.equal(cost, Infinity);
});

test('5. Coordination metrics snapshot, multi-seed aggregation, CSV export & legacy schema compatibility', () => {
  const grid = createCleanGrassGrid();
  // Cluster 1 around (15, 15) covered by two engines -> 1 duplicate assignment
  grid.states[idx(15, 15)] = CellState.Burning;
  // Unattended distant fire at (45, 45)
  grid.states[idx(45, 45)] = CellState.Burning;

  const fleet = createDefaultFleet();
  fleet[0].status = 'en_route';
  fleet[0].assignedTarget = {
    x: 15,
    y: 15,
    priorityScore: 80,
    riskClass: 'HIGH',
    reason: 'Cluster 1',
    assignedAtTick: 1,
  };
  fleet[1].status = 'en_route';
  fleet[1].assignedTarget = {
    x: 15,
    y: 15,
    priorityScore: 80,
    riskClass: 'HIGH',
    reason: 'Duplicate cluster 1',
    assignedAtTick: 1,
  };

  const snap = evaluateTickCoordinationSnapshot(grid, fleet);
  assert.equal(snap.burningPerimeterCells, 2);
  assert.equal(snap.unattendedThreats, 1);
  assert.equal(snap.duplicateAssignments, 1);

  // Run controlled single-seed experiment and verify all 10+ metrics and fairness
  const cfg = buildDefaultExperimentConfig({
    presetId: 'cedar_ridge',
    seed: 104729,
    durationSteps: 8,
  });
  const exp = runControlledExperiment(cfg);
  assert.equal(exp.comparison.controlledConditionsVerified, true);
  assert.ok(exp.comparison.comparisons.length >= 10);
  for (const key of [
    'resourceUtilizationPct',
    'successfulSuppressionRatePct',
    'duplicateAssignments',
    'meanUnattendedThreats',
    'agentWorkloadBalancePct',
    'resourceAllocationEfficiency',
  ]) {
    assert.ok(
      exp.comparison.comparisons.some((c) => c.key === key),
      `Expected comparison metric ${key}`
    );
  }

  // Multi-seed aggregation keeps metricSummaries === 6 and places coordination metrics in coordinationMetricSummaries
  const msCfg = buildMultiSeedExperimentConfig(cfg, {
    name: 'F1/F2 Verification Batch',
    baseSeed: 104729,
    pairCount: 2,
    bootstrapResamples: 300,
  });
  const seeds = deriveBatchSeeds(104729, 2);
  const exp0 = runControlledExperiment({ ...cfg, seed: seeds[0] });
  const pair0 = extractMultiSeedPairSummary(exp0, 0);
  const exp1 = runControlledExperiment({ ...cfg, seed: seeds[1] });
  const pair1 = extractMultiSeedPairSummary(exp1, 1);
  const agg = aggregateMultiSeedResults({
    config: msCfg,
    derivedSeeds: seeds,
    pairSummaries: [pair0, pair1],
    runtimeMs: 42,
  });

  assert.equal(agg.metricSummaries.length, 6);
  assert.equal(agg.coordinationMetricSummaries?.length, 8);
  const validatedNew = validateCompletedMultiSeedRecord(agg);
  assert.equal(validatedNew.ok, true);

  const csv = serializeMultiSeedToCsv(agg);
  assert.ok(csv.includes('Resource Utilisation (Incl. Refills)'));
  assert.ok(csv.includes('Tank Turnover Ratio'));
  assert.ok(csv.includes('Agent Workload Balance (Jain, Trade-off)'));
  assert.ok(csv.includes('BASE_UTIL_PCT'));
  assert.ok(csv.includes('BASE_TANK_TURNOVER'));

  // Backward compatibility: strip optional new snapshot fields + coordinationMetricSummaries
  const legacyPair0 = {
    ...pair0,
    baseline: {
      totalBurnedAreaHa: pair0.baseline.totalBurnedAreaHa,
      finalBurnedAreaHa: pair0.baseline.finalBurnedAreaHa,
      contained: pair0.baseline.contained,
      timeToContainmentMin: pair0.baseline.timeToContainmentMin,
      totalWaterConsumed: pair0.baseline.totalWaterConsumed,
      totalTravelDistanceKm: pair0.baseline.totalTravelDistanceKm,
      successfulSuppressions: pair0.baseline.successfulSuppressions,
      uncontainedActiveFires: pair0.baseline.uncontainedActiveFires,
      finalTick: pair0.baseline.finalTick,
    },
    optimized: {
      totalBurnedAreaHa: pair0.optimized.totalBurnedAreaHa,
      finalBurnedAreaHa: pair0.optimized.finalBurnedAreaHa,
      contained: pair0.optimized.contained,
      timeToContainmentMin: pair0.optimized.timeToContainmentMin,
      totalWaterConsumed: pair0.optimized.totalWaterConsumed,
      totalTravelDistanceKm: pair0.optimized.totalTravelDistanceKm,
      successfulSuppressions: pair0.optimized.successfulSuppressions,
      uncontainedActiveFires: pair0.optimized.uncontainedActiveFires,
      finalTick: pair0.optimized.finalTick,
    },
  };
  const legacyAgg = {
    ...agg,
    pairSummaries: [legacyPair0, { ...legacyPair0, pairIndex: 1, seed: seeds[1] }],
  };
  delete (legacyAgg as { coordinationMetricSummaries?: unknown }).coordinationMetricSummaries;

  const validatedLegacy = validateCompletedMultiSeedRecord(legacyAgg);
  assert.equal(validatedLegacy.ok, true, 'Legacy 9-field multi-seed records must remain valid');

  const legacyCsv = serializeMultiSeedToCsv(legacyAgg);
  assert.ok(legacyCsv.includes('PAIR_INDEX'));
});

test('6. Baseline recon_drone fairness & deterministic seeded reproducibility', () => {
  const cfgWithRecon = buildDefaultExperimentConfig({
    presetId: 'mesa_canyon',
    seed: 104729,
    durationSteps: 10,
  });
  const cfgWithoutRecon = {
    ...cfgWithRecon,
    agents: cfgWithRecon.agents.map((a) =>
      a.type === 'recon_drone' ? { ...a, enabled: false } : a
    ),
  };

  const runA = runControlledExperiment(cfgWithRecon);
  const runARepeat = runControlledExperiment(cfgWithRecon);
  const runWithoutRecon = runControlledExperiment(cfgWithoutRecon);

  assert.equal(
    runA.baseline.metrics.totalBurnedAreaHa,
    runARepeat.baseline.metrics.totalBurnedAreaHa,
    'Seeded experiment must be strictly deterministic'
  );
  assert.equal(
    runA.optimized.metrics.totalBurnedAreaHa,
    runARepeat.optimized.metrics.totalBurnedAreaHa
  );
  assert.equal(
    runA.baseline.metrics.totalBurnedAreaHa,
    runWithoutRecon.baseline.metrics.totalBurnedAreaHa,
    'Baseline suppression performance must remain unaffected by enabling recon_drone'
  );
});

test('7. Baseline strategy shares blocked-path rerouting and sets initialDispatchTick', () => {
  const grid = createCleanGrassGrid();
  grid.states[idx(22, 20)] = CellState.Burning;
  grid.burnTimer[idx(22, 20)] = 6;
  const fleet = createDefaultFleet().map((a) => ({ ...a, position: { x: 10, y: 20 } }));
  const baselineRes = allocateBaselineNearest(grid, fleet, 3);
  const dispatched = baselineRes.agents.find((a) => a.type !== 'recon_drone' && a.assignedTarget !== null);
  assert.ok(dispatched, 'Baseline must dispatch an eligible suppression unit');
  assert.equal(dispatched!.assignedTarget?.assignedAtTick, 3);
  assert.equal(
    dispatched!.assignedTarget?.initialDispatchTick,
    3,
    'Fresh baseline dispatch must record initialDispatchTick'
  );

  // Run controlled experiment across a full 30-step mesa_canyon seed to confirm shared rerouting
  // completes cleanly and bounded utilization stays within [0, 100]%
  const cfg = buildDefaultExperimentConfig({
    presetId: 'mesa_canyon',
    seed: 104729,
    durationSteps: 30,
  });
  const exp = runControlledExperiment(cfg);
  assert.equal(exp.comparison.controlledConditionsVerified, true);
  assert.ok(exp.baseline.metrics.resourceUtilizationPct >= 0 && exp.baseline.metrics.resourceUtilizationPct <= 100);
  assert.ok(exp.optimized.metrics.resourceUtilizationPct >= 0 && exp.optimized.metrics.resourceUtilizationPct <= 100);
  assert.ok(
    exp.baseline.metrics.tankTurnoverRatio !== undefined && exp.baseline.metrics.tankTurnoverRatio > 0,
    'Experiment metrics must emit tankTurnoverRatio'
  );
  assert.ok(
    exp.baseline.metrics.totalAvailableCapacity ===
      exp.baseline.metrics.totalWaterCapacity + (exp.baseline.metrics.totalWaterRefilled ?? 0),
    'totalAvailableCapacity must equal initial capacity + cumulative refills'
  );
});

test('8. Reassignment preserves initialDispatchTick so response time tracks original dispatch', () => {
  const grid = createCleanGrassGrid();
  grid.states[idx(20, 20)] = CellState.Burning;
  grid.burnTimer[idx(20, 20)] = 6;
  grid.states[idx(26, 20)] = CellState.Burning;
  grid.burnTimer[idx(26, 20)] = 10;

  const pred = buildTestPred(grid);
  const targets = identifyPriorityTargets(
    grid,
    pred.summary,
    pred.featureVectors,
    18,
    DEFAULT_ENV_PARAMS
  );
  const engine = {
    ...createDefaultFleet()[0],
    position: { x: 25, y: 20 },
    status: 'en_route' as const,
    assignedTarget: {
      x: 20,
      y: 20,
      priorityScore: 50,
      riskClass: 'HIGH' as const,
      reason: 'Original target',
      assignedAtTick: 1,
      initialDispatchTick: 1,
    },
    path: [
      { x: 24, y: 20 },
      { x: 23, y: 20 },
      { x: 22, y: 20 },
      { x: 21, y: 20 },
      { x: 20, y: 20 },
    ],
  };

  // Use reassignmentThresholdPct = 0 so en-route unit can switch to the closer fire at tick 5
  const { agents } = allocateTargetsToAgents(
    grid,
    [engine],
    targets,
    { ...DEFAULT_COORDINATION_CONFIG_FOR_TEST, reassignmentThresholdPct: 0 },
    5
  );
  const updated = agents[0];
  assert.ok(updated.assignedTarget, 'Engine should keep or reassign a target');
  assert.equal(
    updated.assignedTarget!.initialDispatchTick,
    1,
    'initialDispatchTick must stay at tick 1 even after reassignment at tick 5'
  );

  // Verify live engine arrival computes responseTimeTicks from initialDispatchTick (6 - 1 = 5), not assignedAtTick
  let state = createInitialAgentSystemState(104729, { autonomousEnabled: false });
  state = {
    ...state,
    agents: state.agents.map((a) =>
      a.id === engine.id
        ? {
            ...a,
            position: { x: 25, y: 20 },
            status: 'en_route' as const,
            assignedTarget: {
              x: 26,
              y: 20,
              priorityScore: 80,
              riskClass: 'HIGH' as const,
              reason: 'Reassigned target',
              assignedAtTick: 5,
              initialDispatchTick: 1,
              reassignmentCount: 1,
            },
            path: [{ x: 26, y: 20 }],
          }
        : a
    ),
  };
  const stepRes = stepAgentCoordination({
    agentState: state,
    grid,
    params: DEFAULT_ENV_PARAMS,
    prediction: pred.summary,
    featureVectors: pred.featureVectors,
    tick: 6,
  });
  const arrived = stepRes.nextAgentState.agents.find((a) => a.id === engine.id)!;
  assert.equal(arrived.responsesCompleted, 1);
  assert.equal(
    arrived.responseTimeTicks,
    5,
    'Response time ticks must equal arrival (6) - initialDispatchTick (1) = 5, not 6 - 5 = 1'
  );
});

test('9. Bounded utilization with refills, unrounded statistical precision, trade-off flag, and multiple-comparisons caveat', () => {
  const fleet = createDefaultFleet().map((a) => ({ ...a }));
  // Force cumulative consumption > single-tank capacity while backed by base refills
  const engine = fleet.find((a) => a.type === 'engine')!;
  engine.totalResourcesConsumed = 180;
  engine.totalResourcesRefilled = 100; // available = 100 + 100 = 200
  engine.remainingResources = 20;

  const coord = computeCoordinationMetrics(fleet, []);
  assert.ok(coord.resourceUtilizationPct > 0 && coord.resourceUtilizationPct <= 100);
  assert.ok(
    coord.tankTurnoverRatio !== undefined && coord.tankTurnoverRatio > 0,
    'tankTurnoverRatio must be reported independently of bounded utilization'
  );
  // Verify precision is not truncated to 1 decimal place
  const exactExpectedUtil = (180 / (coord.totalCapacity + 100)) * 100;
  assert.ok(
    Math.abs(coord.resourceUtilizationPct - exactExpectedUtil) < 1e-9,
    'resourceUtilizationPct must preserve floating-point precision for statistical tests'
  );
  // Verify single-unit tank turnover > 1.0 when isolated
  const singleCoord = computeCoordinationMetrics([engine], []);
  assert.equal(singleCoord.tankTurnoverRatio, 1.8);
  assert.equal(singleCoord.resourceUtilizationPct, 90);

  // Verify small unrounded differences aren't collapsed into ties inside Wilcoxon test
  const wRes = computeWilcoxonSignedRankTest([0.04, 0.01, -0.02, 0.03, 0.05]);
  assert.equal(wRes.zeroDifferencesExcluded, 0);
  assert.equal(wRes.tiesPresent, false);

  // Verify multipleComparisonsWarning and trade-off metadata on aggregateMultiSeedResults
  const cfg = buildDefaultExperimentConfig({
    presetId: 'cedar_ridge',
    seed: 104729,
    durationSteps: 4,
  });
  const msCfg = buildMultiSeedExperimentConfig(cfg, {
    name: 'Audit Fix Check',
    baseSeed: 104729,
    pairCount: 2,
    bootstrapResamples: 200,
  });
  const seeds = deriveBatchSeeds(104729, 2);
  const p0 = extractMultiSeedPairSummary(runControlledExperiment({ ...cfg, seed: seeds[0] }), 0);
  const p1 = extractMultiSeedPairSummary(runControlledExperiment({ ...cfg, seed: seeds[1] }), 1);
  const agg = aggregateMultiSeedResults({
    config: msCfg,
    derivedSeeds: seeds,
    pairSummaries: [p0, p1],
    runtimeMs: 10,
  });
  assert.ok(
    agg.methodology.multipleComparisonsWarning &&
      agg.methodology.multipleComparisonsWarning.includes('Holm-Bonferroni'),
    'Aggregate record must include multiple-comparisons caveat'
  );
  const workloadMetric = agg.coordinationMetricSummaries?.find(
    (m) => m.key === 'agentWorkloadBalancePct'
  );
  assert.equal(
    workloadMetric?.isTradeOffMetric,
    true,
    'agentWorkloadBalancePct must be marked as a descriptive trade-off metric'
  );
  const utilMetric = agg.coordinationMetricSummaries?.find(
    (m) => m.key === 'resourceUtilizationPct'
  );
  assert.ok(
    utilMetric && utilMetric.baselineStats.max !== null && utilMetric.baselineStats.max <= 100
  );
});

console.log(`\nPassed ${passed} Stage F1/F2 coordination & resource optimisation tests.`);
