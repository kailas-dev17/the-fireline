import assert from 'node:assert/strict';
import {
  DEFAULT_ENV_PARAMS,
  ENV_PARAM_BOUNDS,
  VEGETATION_META,
  advanceSimulationState,
  applyInitialIgnition,
  clampEnvironmentalParams,
  computeCellIgnitionProbability,
  computeSimulationMetrics,
  computeSpreadEdgeProbability,
  createInitialSimulationState,
  idx,
  initializeGrid,
  probabilisticCAAdapter,
  resetSimulationState,
} from './simulationEngine.ts';
import { createSeededRng } from './random.ts';
import {
  createDefaultFleet,
  createInitialAgentSystemState,
  reinitializeAgentSystemForRun,
} from '../agents/agentEngine.ts';
import {
  computeReachabilityMap,
  evaluateTargetReachability,
  findPathAStar,
} from '../agents/pathfinding.ts';
import { allocateBaselineNearest } from '../optimization/strategies.ts';
import {
  buildDefaultExperimentConfig,
  runControlledExperiment,
} from '../optimization/experimentRunner.ts';
import { CellState, GRID_SIZE, TOTAL_CELLS, type SimulationGridData } from '../types/fireline.ts';

function createCleanGrassGrid(seed = 104729): SimulationGridData {
  const states = new Array<number>(TOTAL_CELLS).fill(CellState.Unburned);
  const burnTimer = new Array<number>(TOTAL_CELLS).fill(0);
  const elevation = new Array<number>(TOTAL_CELLS).fill(400);
  const vegetation = new Array(TOTAL_CELLS).fill('grassland');
  const fuelLoad = new Array<number>(TOTAL_CELLS).fill(0.8);
  const moisture = new Array<number>(TOTAL_CELLS).fill(0.15);
  const lastIgnitionProb = new Array<number>(TOTAL_CELLS).fill(0);

  return {
    size: GRID_SIZE,
    seed,
    presetId: 'cedar_ridge',
    initialIgnition: { x: 20, y: 20 },
    states,
    burnTimer,
    elevation,
    vegetation,
    fuelLoad,
    moisture,
    lastIgnitionProb,
  };
}

let passed = 0;
function test(name: string, fn: () => void) {
  fn();
  passed++;
  console.log(`PASS: ${name}`);
}

// 1. Baseline recon_drone allocation tests
test('1a. allocateBaselineNearest: recon_drone does not claim burning cell or block suppression unit', () => {
  const grid = createCleanGrassGrid();
  grid.states[idx(30, 30)] = CellState.Burning;
  grid.burnTimer[idx(30, 30)] = 4;

  const baseFleet = createDefaultFleet('cedar_ridge', grid);
  const drone = {
    ...baseFleet.find((u) => u.type === 'recon_drone')!,
    position: { x: 30, y: 29 }, // right next to fire (distance 1)
    status: 'idle' as const,
  };
  const engine = {
    ...baseFleet.find((u) => u.type === 'engine')!,
    position: { x: 20, y: 30 }, // further away (distance 10)
    status: 'idle' as const,
  };

  // Run with drone placed BEFORE engine in the array (worst-case order before E4.2 fix)
  const result = allocateBaselineNearest(grid, [drone, engine], 1);
  const outDrone = result.agents.find((a) => a.id === drone.id)!;
  const outEngine = result.agents.find((a) => a.id === engine.id)!;

  assert.ok(outDrone.assignedTarget, 'Recon drone should receive a scouting assignment');
  assert.equal(
    grid.states[idx(outDrone.assignedTarget.x, outDrone.assignedTarget.y)],
    CellState.Unburned,
    'Recon drone should scout an unburned perimeter cell when available'
  );
  assert.ok(outEngine.assignedTarget, 'Engine must still receive the active burning cell');
  assert.equal(outEngine.assignedTarget.x, 30);
  assert.equal(outEngine.assignedTarget.y, 30);
});

test('1b. Controlled experiment: enabling recon_drone does not block baseline suppression assignments', () => {
  const cfgWithDrone = buildDefaultExperimentConfig({
    presetId: 'cedar_ridge',
    seed: 104729,
    durationSteps: 12,
  });
  const cfgWithoutDrone = {
    ...cfgWithDrone,
    agents: cfgWithDrone.agents.map((a) =>
      a.type === 'recon_drone' ? { ...a, enabled: false } : { ...a }
    ),
  };

  const withDrone = runControlledExperiment(cfgWithDrone);
  const withoutDrone = runControlledExperiment(cfgWithoutDrone);

  assert.equal(
    withDrone.baseline.metrics.successfulSuppressions,
    withoutDrone.baseline.metrics.successfulSuppressions,
    'Baseline suppression outcomes must be identical regardless of whether recon_drone is enabled'
  );
  assert.equal(
    withDrone.baseline.metrics.totalWaterConsumed,
    withoutDrone.baseline.metrics.totalWaterConsumed
  );
  assert.equal(
    withDrone.baseline.metrics.totalBurnedAreaHa,
    withoutDrone.baseline.metrics.totalBurnedAreaHa
  );
});

// 2. Geometric perimeter protection metric tests
test('2a. Geometric perimeter metric: unsuppressed advancing fire with burned interior stays 0%', () => {
  const grid = createCleanGrassGrid();
  // Burned interior at (20,20) surrounded by active burning ring
  grid.states[idx(20, 20)] = CellState.Burned;
  grid.states[idx(21, 20)] = CellState.Burning;
  grid.states[idx(20, 21)] = CellState.Burning;

  const m = computeSimulationMetrics(grid, DEFAULT_ENV_PARAMS, 5, 2);
  assert.equal(m.containmentEstimatePct, 0, 'Burned interior must not inflate perimeter protection');
});

test('2b. Geometric perimeter metric: perimeter enclosed solely by Water/Firebreak is 100%', () => {
  const grid = createCleanGrassGrid();
  const cx = 25;
  const cy = 25;
  grid.states[idx(cx, cy)] = CellState.Burning;
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      if (dx === 0 && dy === 0) continue;
      grid.states[idx(cx + dx, cy + dy)] =
        dx === -1 ? CellState.Water : CellState.Firebreak;
    }
  }
  const m = computeSimulationMetrics(grid, DEFAULT_ENV_PARAMS, 2, 1);
  assert.equal(m.containmentEstimatePct, 100);
});

test('2c. Geometric perimeter metric: mixed Water/Firebreak and exposed combustible edges', () => {
  const grid = createCleanGrassGrid();
  const cx = 25;
  const cy = 25;
  grid.states[idx(cx, cy)] = CellState.Burning;
  // 8 neighbors: 2 Water, 1 Firebreak, 2 Burned (ignored), 3 Unburned combustible -> 3 / (3 + 3) = 50%
  grid.states[idx(cx - 1, cy)] = CellState.Water;
  grid.states[idx(cx - 1, cy - 1)] = CellState.Water;
  grid.states[idx(cx, cy - 1)] = CellState.Firebreak;
  grid.states[idx(cx + 1, cy - 1)] = CellState.Burned;
  grid.states[idx(cx + 1, cy)] = CellState.Burned;

  const m = computeSimulationMetrics(grid, DEFAULT_ENV_PARAMS, 3, 2);
  assert.equal(m.containmentEstimatePct, 50);
});

test('2d. Geometric perimeter metric: map corners/boundaries exclude out-of-bounds edges', () => {
  const grid = createCleanGrassGrid();
  grid.states[idx(0, 0)] = CellState.Burning;
  // Corner (0,0) has 3 in-bounds neighbors: (1,0), (0,1), (1,1). Protect 1 of 3 -> 33%
  grid.states[idx(1, 0)] = CellState.Firebreak;
  const m = computeSimulationMetrics(grid, DEFAULT_ENV_PARAMS, 1, 1);
  assert.equal(m.containmentEstimatePct, 33);
});

test('2e. Geometric perimeter metric: zero active burning cells returns 100%', () => {
  const grid = createCleanGrassGrid();
  grid.states[idx(20, 20)] = CellState.Burned;
  const m = computeSimulationMetrics(grid, DEFAULT_ENV_PARAMS, 4, 1);
  assert.equal(m.burningCells, 0);
  assert.equal(m.containmentEstimatePct, 100);
});

// 3. Diagonal corner-crossing prevention tests
test('3a. Fire propagation: diagonal spread blocked across diagonal Water or Firebreak walls', () => {
  const gridWater = createCleanGrassGrid();
  gridWater.states[idx(10, 10)] = CellState.Burning;
  // Diagonal water wall separating (10,10) from (11,11): (11,10)=Water and (10,11)=Water
  gridWater.states[idx(11, 10)] = CellState.Water;
  gridWater.states[idx(10, 11)] = CellState.Water;

  const edgePWater = computeSpreadEdgeProbability({
    grid: gridWater,
    params: { ...DEFAULT_ENV_PARAMS, windSpeedKmh: 80, windDirectionDeg: 315 },
    windVec: { dx: Math.SQRT1_2, dy: Math.SQRT1_2 },
    fromX: 10,
    fromY: 10,
    toX: 11,
    toY: 11,
    stepDist: Math.SQRT2,
  });
  assert.equal(edgePWater, 0, 'Diagonal spread across two Water orthogonal corners must be 0');

  const cellPWater = computeCellIgnitionProbability(gridWater, DEFAULT_ENV_PARAMS, 11, 11);
  assert.equal(cellPWater.probability, 0);
  assert.equal(cellPWater.hasBurningNeighbor, false);

  // Diagonal Firebreak wall
  const gridBreak = createCleanGrassGrid();
  gridBreak.states[idx(10, 10)] = CellState.Burning;
  gridBreak.states[idx(11, 10)] = CellState.Firebreak;
  gridBreak.states[idx(10, 11)] = CellState.Firebreak;
  const cellPBreak = computeCellIgnitionProbability(gridBreak, DEFAULT_ENV_PARAMS, 11, 11);
  assert.equal(cellPBreak.probability, 0);
  assert.equal(cellPBreak.hasBurningNeighbor, false);
});

test('3b. Fire propagation: diagonal spread preserved when at least one orthogonal route is open', () => {
  const grid = createCleanGrassGrid();
  grid.states[idx(10, 10)] = CellState.Burning;
  grid.states[idx(11, 10)] = CellState.Water; // only one orthogonal blocked; (10,11) remains Unburned

  const cellP = computeCellIgnitionProbability(grid, DEFAULT_ENV_PARAMS, 11, 11);
  assert.equal(cellP.hasBurningNeighbor, true);
  assert.ok(cellP.probability > 0, 'Diagonal spread must remain open when one orthogonal cell is unblocked');
});

test('3c. Fire propagation: full diagonal river prevents fire tunneling over 20 steps', () => {
  const grid = createCleanGrassGrid();
  // Diagonal 1-cell-stepped water wall across x + y = 30
  for (let y = 0; y < GRID_SIZE; y++) {
    const x1 = 30 - y;
    const x2 = 31 - y;
    if (x1 >= 0 && x1 < GRID_SIZE) grid.states[idx(x1, y)] = CellState.Water;
    if (x2 >= 0 && x2 < GRID_SIZE) grid.states[idx(x2, y)] = CellState.Water;
  }
  grid.states[idx(10, 10)] = CellState.Burning;
  grid.burnTimer[idx(10, 10)] = 20;

  let cur = grid;
  const maxParams = clampEnvironmentalParams({
    windDirectionDeg: 315,
    windSpeedKmh: 80,
    humidityPct: 5,
    temperatureC: 50,
    vegetationDensity: 1.5,
    vegetationMoisturePct: 5,
    terrainSlopeFactor: 2.5,
  });
  for (let step = 1; step <= 25; step++) {
    const out = probabilisticCAAdapter.step(cur, maxParams, createSeededRng(104729 + step * 7919));
    cur = { ...cur, states: out.nextStates, burnTimer: out.nextBurnTimer, lastIgnitionProb: out.lastIgnitionProb };
  }

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      if (x + y > 31) {
        assert.equal(
          cur.states[idx(x, y)],
          CellState.Unburned,
          `Fire must not tunnel diagonally across river to (${x},${y})`
        );
      }
    }
  }
});

test('3d. Ground A* & Dijkstra reachability: prevent diagonal corner-cutting when either orthogonal cell is blocked', () => {
  const grid = createCleanGrassGrid();
  // Place single Water obstacle at (11, 10). Moving (10,10) -> (11,11) cuts corner of Water at (11,10).
  grid.states[idx(11, 10)] = CellState.Water;

  const enginePath = findPathAStar(grid, 'engine', { x: 10, y: 10 }, { x: 11, y: 11 });
  assert.ok(enginePath.length >= 2, 'Ground unit must detour cardinally around Water corner instead of 1-step diagonal cut');
  assert.deepEqual(enginePath[0], { x: 10, y: 11 });
  assert.deepEqual(enginePath[1], { x: 11, y: 11 });

  // Complete 1-cell diagonal river separating left and right sides:
  // If ground unit cannot cut ANY diagonal where either corner is Water, a solid diagonal line of Water blocks ground crossing.
  const riverGrid = createCleanGrassGrid();
  for (let k = 0; k < GRID_SIZE; k++) {
    riverGrid.states[idx(k, k)] = CellState.Water;
  }
  const crossPath = findPathAStar(
    riverGrid,
    'engine',
    { x: 10, y: 11 },
    { x: 11, y: 10 },
    { allowGoalFallback: false }
  );
  assert.equal(crossPath.length, 0, 'Ground unit must not cross a diagonal Water line by corner-cutting');

  const reachMap = computeReachabilityMap(riverGrid, 'engine', { x: 10, y: 11 });
  const reachRes = evaluateTargetReachability(reachMap, { x: 11, y: 10 }, 1.0);
  assert.equal(reachRes.reachable, false, 'Reachability map must agree that diagonal river is impassable');

  // Aerial unit still flies directly across
  const heliPath = findPathAStar(riverGrid, 'helicopter', { x: 10, y: 11 }, { x: 11, y: 10 });
  assert.deepEqual(heliPath, [{ x: 11, y: 10 }]);

  // Open diagonal ground movement still works in 1 diagonal step
  const openGrid = createCleanGrassGrid();
  const openPath = findPathAStar(openGrid, 'engine', { x: 10, y: 10 }, { x: 11, y: 11 });
  assert.deepEqual(openPath, [{ x: 11, y: 11 }]);
});

// 4. Bare-rock combustibility tests
test('4. bare_rock is non-combustible even next to Burning cells under maximum inputs', () => {
  assert.equal(VEGETATION_META.bare_rock.flammability, 0);
  assert.equal(VEGETATION_META.pine_forest.flammability, 0.88);
  assert.equal(VEGETATION_META.chaparral.flammability, 0.96);
  assert.equal(VEGETATION_META.grassland.flammability, 0.84);
  assert.equal(VEGETATION_META.alpine_meadow.flammability, 0.54);
  assert.equal(VEGETATION_META.urban_edge.flammability, 0.68);
  assert.equal(VEGETATION_META.water.flammability, 0);

  const grid = createCleanGrassGrid();
  grid.vegetation[idx(21, 20)] = 'bare_rock';
  grid.fuelLoad[idx(21, 20)] = 0;
  grid.elevation[idx(20, 20)] = 200;
  grid.elevation[idx(21, 20)] = 1000; // extreme uphill slope
  grid.states[idx(20, 20)] = CellState.Burning;
  grid.burnTimer[idx(20, 20)] = 15;

  const maxParams = clampEnvironmentalParams({
    windDirectionDeg: 270, // blowing East directly onto bare_rock
    windSpeedKmh: 80,
    humidityPct: 5,
    temperatureC: 50,
    vegetationDensity: 1.5,
    vegetationMoisturePct: 5,
    terrainElevationOffsetM: -200,
    terrainSlopeFactor: 2.5,
  });

  const cellP = computeCellIgnitionProbability(grid, maxParams, 21, 20);
  assert.equal(cellP.probability, 0);
  assert.equal(cellP.hasBurningNeighbor, false);

  const edgeP = computeSpreadEdgeProbability({
    grid,
    params: maxParams,
    windVec: { dx: 1, dy: 0 },
    fromX: 20,
    fromY: 20,
    toX: 21,
    toY: 20,
    stepDist: 1,
  });
  assert.equal(edgeP, 0);

  let cur = grid;
  for (let step = 1; step <= 10; step++) {
    const out = probabilisticCAAdapter.step(cur, maxParams, createSeededRng(104729 + step * 7919));
    cur = { ...cur, states: out.nextStates, burnTimer: out.nextBurnTimer, lastIgnitionProb: out.lastIgnitionProb };
  }
  assert.equal(cur.states[idx(21, 20)], CellState.Unburned, 'bare_rock must never ignite over multi-step spread');
});

// 5. Agent coordination settings preserved across resets/reinitialisations
test('5. reinitializeAgentSystemForRun preserves all custom coordination settings across reset, preset, seed, ignition, and restart', () => {
  const initialSim = createInitialSimulationState({ presetId: 'cedar_ridge', seed: 104729 });
  const baseAgentState = createInitialAgentSystemState(
    initialSim.seed,
    {
      autonomousEnabled: false,
      minTargetSpacing: 7,
      refillThresholdPct: 32,
      refillRatePerStep: 48,
      reassignmentThresholdPct: 45,
    },
    createDefaultFleet(initialSim.presetId, initialSim.grid)
  );

  // Simulate run progress
  baseAgentState.recentEvents.push({
    id: 'INT-1',
    tick: 1,
    elapsedMinutes: 10,
    agentId: baseAgentState.agents[0].id,
    agentCallsign: baseAgentState.agents[0].callsign,
    x: 18,
    y: 22,
    cellsTargeted: 1,
    cellsExtinguished: 1,
    intensityReduced: 0,
    resourcesSpent: 20,
    outcome: 'suppressed',
  });

  // Reset
  const resetSim = resetSimulationState(initialSim);
  const afterReset = reinitializeAgentSystemForRun(baseAgentState, {
    seed: resetSim.seed,
    presetId: resetSim.presetId,
    previousPresetId: initialSim.presetId,
    grid: resetSim.grid,
  });

  // Preset change
  const presetSim = resetSimulationState(resetSim, { presetId: 'mesa_canyon' });
  const afterPreset = reinitializeAgentSystemForRun(afterReset, {
    seed: presetSim.seed,
    presetId: presetSim.presetId,
    previousPresetId: resetSim.presetId,
    grid: presetSim.grid,
  });

  // Seed change
  const seedSim = resetSimulationState(presetSim, { seed: 777333 });
  const afterSeed = reinitializeAgentSystemForRun(afterPreset, {
    seed: seedSim.seed,
    presetId: seedSim.presetId,
    previousPresetId: presetSim.presetId,
    grid: seedSim.grid,
  });

  // Ignition change
  const ignSim = applyInitialIgnition(seedSim, { x: 25, y: 25 });
  const afterIgn = reinitializeAgentSystemForRun(afterSeed, {
    seed: ignSim.seed,
    presetId: ignSim.presetId,
    previousPresetId: seedSim.presetId,
    grid: ignSim.grid,
  });

  for (const state of [afterReset, afterPreset, afterSeed, afterIgn]) {
    assert.equal(state.config.autonomousEnabled, false);
    assert.equal(state.config.minTargetSpacing, 7);
    assert.equal(state.config.refillThresholdPct, 32);
    assert.equal(state.config.refillRatePerStep, 48);
    assert.equal(state.config.reassignmentThresholdPct, 45);
    assert.equal(state.recentEvents.length, 0);
    assert.equal(state.priorityTargets.length, 0);
  }
  assert.equal(afterSeed.config.seed, 777333);
  assert.equal(afterIgn.config.seed, 777333);
});

// 6. UI bounds synchronization & clamp check
test('6. Evaluation bounds match ENV_PARAM_BOUNDS', () => {
  assert.equal(ENV_PARAM_BOUNDS.windSpeedKmh.max, 80);
  assert.equal(ENV_PARAM_BOUNDS.windDirectionDeg.max, 355);
  assert.equal(ENV_PARAM_BOUNDS.temperatureC.min, 10);
  assert.equal(ENV_PARAM_BOUNDS.temperatureC.max, 50);

  const clamped = clampEnvironmentalParams({
    windSpeedKmh: 90,
    windDirectionDeg: 359,
    temperatureC: 55,
  });
  assert.equal(clamped.windSpeedKmh, 80);
  assert.equal(clamped.windDirectionDeg, 355);
  assert.equal(clamped.temperatureC, 50);
});

// 7. Cedar Ridge 10-step seed-104729 baseline regression & perimeter metric progression
test('7. Baseline Cedar Ridge 10-step seed-104729 regression & burned-interior metric stability', () => {
  let s = createInitialSimulationState({ presetId: 'cedar_ridge', seed: 104729 });
  const pctSeries: number[] = [];

  for (let step = 1; step <= 10; step++) {
    s = advanceSimulationState(s);
    const stepMetrics = computeSimulationMetrics(s.grid, s.params, s.tick, s.prevAffectedHa);
    pctSeries.push(stepMetrics.containmentEstimatePct);
  }

  const finalMetrics = computeSimulationMetrics(s.grid, s.params, s.tick, s.prevAffectedHa);
  console.log('AFTER E4.2 Cedar Ridge 10 steps seed 104729:', JSON.stringify(finalMetrics));
  console.log('Cedar Ridge steps 1-10 containmentEstimatePct:', JSON.stringify(pctSeries));

  assert.equal(finalMetrics.unburnedCells, 3928);
  assert.equal(finalMetrics.burningCells, 35);
  assert.equal(finalMetrics.burnedCells, 7);
  assert.equal(finalMetrics.firebreakCells, 0);
  assert.equal(finalMetrics.totalAffectedHa, 42);
  assert.equal(finalMetrics.activePerimeterCells, 24);
  assert.equal(finalMetrics.spreadRateHaPerHr, 48);
  assert.equal(finalMetrics.meanIgnitionRisk, 55.7);
  assert.equal(finalMetrics.highRiskCellsCount, 200);
  assert.deepEqual(finalMetrics.maxRiskCell, { x: 20, y: 27, risk: 83 });
  assert.equal(
    finalMetrics.containmentEstimatePct,
    0,
    'Unsuppressed Cedar Ridge with 0 firebreaks and 7 burned cells must report 0% barrier protection (not 31%)'
  );
  assert.ok(pctSeries.every((v) => v === 0));
});

console.log(`\nAll ${passed} Stage E4.2 verification tests passed.`);
