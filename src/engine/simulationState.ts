import {
  CellState,
  MINUTES_PER_STEP,
  type EnvironmentalParams,
  type GridPoint,
  type SimulationGridData,
  type SimulationHistoryPoint,
  type SimulationLifecycleStatus,
  type TerrainPresetId,
} from '../types/fireline.ts';
import { DEFAULT_ENV_PARAMS, clampEnvironmentalParams } from './envParams.ts';
import { initializeGrid, resetGridWithIgnition } from './gridInit.ts';
import { computeSimulationMetrics } from './metrics.ts';
import { probabilisticCAAdapter } from './propagation.ts';
import { createSeededRng, normalizeSeed } from './random.ts';

/**
 * Pure simulation state container decoupled from React so it can execute
 * headlessly in Node (for verification, batch sweeps, or backend workers)
 * and drive any frontend renderer with reproducible results.
 */
export interface SimulationStateSnapshot {
  presetId: TerrainPresetId;
  seed: number;
  lifecycle: SimulationLifecycleStatus;
  tick: number;
  prevAffectedHa: number;
  params: EnvironmentalParams;
  grid: SimulationGridData;
  history: SimulationHistoryPoint[];
}

export function createHistoryPoint(
  grid: SimulationGridData,
  params: EnvironmentalParams,
  tick: number,
  prevAffectedHa: number
): SimulationHistoryPoint {
  const m = computeSimulationMetrics(grid, params, tick, prevAffectedHa);
  return {
    tick,
    elapsedMinutes: tick * MINUTES_PER_STEP,
    activeCells: m.burningCells,
    burnedCells: m.burnedCells,
    unburnedCells: m.unburnedCells,
    firebreakCells: m.firebreakCells,
    totalAffectedHa: m.totalAffectedHa,
    spreadRateHaPerHr: m.spreadRateHaPerHr,
  };
}

export function createInitialSimulationState(options?: {
  presetId?: TerrainPresetId;
  seed?: number;
  params?: Partial<EnvironmentalParams>;
  initialIgnition?: GridPoint;
}): SimulationStateSnapshot {
  const presetId = options?.presetId ?? 'cedar_ridge';
  const params = clampEnvironmentalParams(options?.params ?? DEFAULT_ENV_PARAMS);
  const grid = initializeGrid(presetId, options?.seed, options?.initialIgnition);
  const seed = grid.seed;

  return {
    presetId,
    seed,
    lifecycle: 'idle',
    tick: 0,
    prevAffectedHa: 0,
    params,
    grid,
    history: [createHistoryPoint(grid, params, 0, 0)],
  };
}

/**
 * Advances the simulation by exactly one 10-minute step using a deterministic
 * RNG stream seeded by (state.seed, state.tick). Identical seeds and initial
 * conditions therefore always produce identical step-by-step output.
 */
export function advanceSimulationState(
  state: SimulationStateSnapshot
): SimulationStateSnapshot {
  const prevAffected = state.grid.states.filter(
    (s) => s === CellState.Burning || s === CellState.Burned
  ).length;

  // Step-indexed deterministic PRNG guarantees reproducibility even after pause/resume
  const stepRng = createSeededRng(normalizeSeed(state.seed) + (state.tick + 1) * 7919);
  const result = probabilisticCAAdapter.step(state.grid, state.params, stepRng);

  const nextGrid: SimulationGridData = {
    ...state.grid,
    states: result.nextStates,
    burnTimer: result.nextBurnTimer,
    lastIgnitionProb: result.lastIgnitionProb,
  };

  const nextTick = state.tick + 1;
  const nextPoint = createHistoryPoint(nextGrid, state.params, nextTick, prevAffected);
  const nextHistory = [...state.history, nextPoint];
  const cappedHistory = nextHistory.length > 90 ? nextHistory.slice(nextHistory.length - 90) : nextHistory;

  const lifecycle: SimulationLifecycleStatus =
    nextPoint.activeCells === 0 ? 'completed' : state.lifecycle;

  return {
    ...state,
    tick: nextTick,
    prevAffectedHa: prevAffected,
    grid: nextGrid,
    lifecycle,
    history: cappedHistory,
  };
}

export function resetSimulationState(
  state: SimulationStateSnapshot,
  overrides?: { presetId?: TerrainPresetId; seed?: number; initialIgnition?: GridPoint }
): SimulationStateSnapshot {
  const presetId = overrides?.presetId ?? state.presetId;
  const seed = normalizeSeed(overrides?.seed ?? state.seed);
  const ignition =
    overrides?.initialIgnition ??
    (overrides?.presetId && overrides.presetId !== state.presetId ? undefined : state.grid.initialIgnition);

  const freshGrid = initializeGrid(presetId, seed, ignition);
  return {
    presetId,
    seed: freshGrid.seed,
    lifecycle: 'idle',
    tick: 0,
    prevAffectedHa: 0,
    params: state.params,
    grid: freshGrid,
    history: [createHistoryPoint(freshGrid, state.params, 0, 0)],
  };
}

export function applyInitialIgnition(
  state: SimulationStateSnapshot,
  ignition: GridPoint
): SimulationStateSnapshot {
  const nextGrid = resetGridWithIgnition(state.grid, ignition);
  return {
    ...state,
    lifecycle: 'idle',
    tick: 0,
    prevAffectedHa: 0,
    grid: nextGrid,
    history: [createHistoryPoint(nextGrid, state.params, 0, 0)],
  };
}
