/**
 * Barrel module unifying the modular wildfire simulation engine subsystems:
 * - random.ts           Deterministic seeded PRNG (Mulberry32) & noise
 * - envParams.ts        Atmospheric/fuel parameter bounds & derived modifiers
 * - gridInit.ts         64×64 spatial grid initialization & TerrainDataProvider
 * - propagation.ts      Probabilistic CA propagation & mathematical spec
 * - metrics.ts          Live cellular metrics (10 min/step, 1 ha/cell, 40.96 km²)
 * - simulationState.ts  Pure headless state lifecycle manager
 */

import {
  CELL_METERS,
  CellState,
  TOTAL_CELLS,
  type EnvironmentalParams,
  type GridPoint,
  type PredictiveReport,
  type ProjectionEnvelopeSummary,
  type SimulationGridData,
} from '../types/fireline.ts';
import { createSeededRng, normalizeSeed } from './random.ts';
import { GRID_SIZE } from '../types/fireline.ts';
import { getMonitoredAssetsForPreset, idx } from './gridInit.ts';
import { computeIgnitionRiskField, computeSectorRiskSummaries } from './metrics.ts';
import { probabilisticCAAdapter } from './propagation.ts';

export * from './random.ts';
export * from './envParams.ts';
export * from './gridInit.ts';
export * from './propagation.ts';
export * from './metrics.ts';
export * from './simulationState.ts';

const PROJECTION_SEED_SALT = 0x517cc1b7;
const PROJECTION_TICK_PRIME = 1000003;
const PROJECTION_STEP_PRIME = 7919;

/**
 * Derives a deterministic, normalized 32-bit PRNG seed for a projected lookahead step.
 * Incorporates (seed, currentTick, projectionStep) with independent multipliers and a
 * dedicated salt so projections from different ticks produce distinct streams and stay
 * separated from the live simulation RNG stream (normalizeSeed(seed) + (tick + 1) * 7919).
 */
export function deriveProjectionStepSeed(
  seed: number,
  currentTick: number,
  projectionStep: number
): number {
  const baseSeed = normalizeSeed(seed);
  const safeTick = Math.max(0, Math.floor(Number.isFinite(currentTick) ? currentTick : 0));
  const safeStep = Math.max(1, Math.floor(Number.isFinite(projectionStep) ? projectionStep : 1));
  const mixed =
    (baseSeed +
      PROJECTION_SEED_SALT +
      Math.imul(safeTick, PROJECTION_TICK_PRIME) +
      Math.imul(safeStep, PROJECTION_STEP_PRIME)) >>>
    0;
  return normalizeSeed(mixed);
}

/**
 * Runs deterministic non-mutating lookahead simulations to generate illustrative spread envelopes.
 * Default horizons correspond to 10-minute discrete simulation steps:
 *   +1 hr = 6 steps, +3 hr = 18 steps, +6 hr = 36 steps.
 */
export function computeProjectedEnvelopes(
  grid: SimulationGridData,
  params: EnvironmentalParams,
  horizons: { label: string; steps: number }[] = [
    { label: '+1 hr (6 steps)', steps: 6 },
    { label: '+3 hr (18 steps)', steps: 18 },
    { label: '+6 hr (36 steps)', steps: 36 },
  ],
  currentTick = 0
): { envelopeGrid: Uint8Array; summaries: ProjectionEnvelopeSummary[] } {
  const envelopeGrid = new Uint8Array(TOTAL_CELLS);
  const simClone: SimulationGridData = {
    ...grid,
    states: grid.states.slice(),
    burnTimer: grid.burnTimer.slice(),
    lastIgnitionProb: grid.lastIgnitionProb.slice(),
  };

  const baselineAffected = grid.states.filter(
    (s) => s === CellState.Burning || s === CellState.Burned
  ).length;

  const maxSteps = Math.max(...horizons.map((h) => h.steps));
  const summaries: ProjectionEnvelopeSummary[] = [];

  for (let step = 1; step <= maxSteps; step++) {
    const rng = createSeededRng(deriveProjectionStepSeed(grid.seed, currentTick, step));
    const res = probabilisticCAAdapter.step(simClone, params, rng);
    simClone.states = res.nextStates;
    simClone.burnTimer = res.nextBurnTimer;
    simClone.lastIgnitionProb = res.lastIgnitionProb;

    const matchingIdx = horizons.findIndex((h) => h.steps === step);
    if (matchingIdx !== -1) {
      let affected = 0;
      let active = 0;
      for (let i = 0; i < TOTAL_CELLS; i++) {
        const s = simClone.states[i];
        if (s === CellState.Burning || s === CellState.Burned) {
          affected++;
          if (s === CellState.Burning) active++;
          if (envelopeGrid[i] === 0 && grid.states[i] === CellState.Unburned) {
            envelopeGrid[i] = matchingIdx + 1;
          }
        }
      }
      summaries.push({
        horizonLabel: horizons[matchingIdx].label,
        stepsAhead: step,
        projectedBurnedHa: affected,
        projectedActiveCells: active,
        deltaHa: Math.max(0, affected - baselineAffected),
        confidenceNote:
          step <= 6
            ? 'Deterministic CA lookahead (10 min/step, static weather, unsuppressed spread).'
            : 'Illustrative unsuppressed envelope; assumes constant wind, humidity & fuel moisture.',
        modelOrigin: 'heuristic_cellular_automaton',
      });
    }
  }

  return { envelopeGrid, summaries };
}

export function buildPredictiveReport(
  grid: SimulationGridData,
  params: EnvironmentalParams,
  currentTick = 0
): PredictiveReport {
  const riskField = computeIgnitionRiskField(grid, params);
  const sectors = computeSectorRiskSummaries(grid, riskField);
  const { summaries: envelopes } = computeProjectedEnvelopes(grid, params, undefined, currentTick);

  let sum = 0;
  let count = 0;
  let highRiskCells = 0;
  let criticalCells = 0;
  const activePts: GridPoint[] = [];

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, y);
      if (grid.states[i] === CellState.Burning) activePts.push({ x, y });
      if (grid.states[i] === CellState.Unburned) {
        const r = riskField[i];
        sum += r;
        count++;
        if (r >= 68) highRiskCells++;
        if (r >= 82) criticalCells++;
      }
    }
  }

  const vulnerableAssets = getMonitoredAssetsForPreset(grid.presetId).map((asset) => {
    const ai = idx(asset.gridCell.x, asset.gridCell.y);
    let minCells = Infinity;
    for (const bp of activePts) {
      const d = Math.hypot(asset.gridCell.x - bp.x, asset.gridCell.y - bp.y);
      if (d < minCells) minCells = d;
    }
    const distanceMeters = Number.isFinite(minCells) ? Math.round(minCells * CELL_METERS) : 0;
    return {
      ...asset,
      riskScore: Math.round(riskField[ai]),
      distanceMeters,
      originLabel: 'Illustrative asset coordinate · Probabilistic CA risk index',
    };
  }).sort((a, b) => b.riskScore - a.riskScore);

  return {
    generatedAt: new Date().toISOString(),
    modelName: probabilisticCAAdapter.name,
    dataOrigin: 'heuristic_cellular_automaton',
    disclaimer:
      'Risk scores and spread envelopes are produced by a simplified probabilistic cellular automaton (10 min/step, 100 m × 100 m cells, 40.96 km² domain). Not calibrated for operational wildfire dispatch.',
    meanIgnitionRisk: count > 0 ? Math.round((sum / count) * 10) / 10 : 0,
    highRiskCells,
    criticalCells,
    sectors,
    envelopes,
    vulnerableAssets,
  };
}
