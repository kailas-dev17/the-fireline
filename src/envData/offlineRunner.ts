import {
  DEFAULT_ENV_PARAMS,
  clampEnvironmentalParams,
} from '../engine/envParams.ts';
import { idx, inBounds } from '../engine/gridInit.ts';
import { computeSimulationMetrics } from '../engine/metrics.ts';
import { normalizeSeed } from '../engine/random.ts';
import {
  advanceSimulationState,
  createInitialSimulationState,
} from '../engine/simulationState.ts';
import { CellState, type SimulationGridData } from '../types/fireline.ts';
import type {
  EnvResolvedScenarioInputs,
  OfflineScenarioConfig,
  OfflineScenarioRunResult,
} from './types.ts';

function computeGridChecksum(grid: SimulationGridData): number {
  let hash = 2166136261 >>> 0;
  for (let i = 0; i < grid.states.length; i++) {
    hash ^= grid.states[i] & 0xff;
    hash = Math.imul(hash, 16777619) >>> 0;
  }
  for (let i = 0; i < grid.burnTimer.length; i++) {
    hash ^= grid.burnTimer[i] & 0xff;
    hash = Math.imul(hash, 16777619) >>> 0;
  }
  return hash >>> 0;
}

/**
 * Pure, deterministic offline wildfire scenario execution engine.
 * - Zero dependency on Gemini, Adaption AI, or external network connectivity.
 * - Reuses the existing 64×64 probabilistic cellular automaton equations unchanged.
 * - Applies validated environmental parameters, optional spatial overrides (when gridX/gridY exist),
 *   and optional step-by-step temporal weather playback for multi-timestamp datasets.
 */
export function runOfflineScenarioSimulation(options: {
  config: OfflineScenarioConfig;
  resolvedInputs?: EnvResolvedScenarioInputs | null;
}): OfflineScenarioRunResult {
  const startMs = Date.now();
  const { config, resolvedInputs } = options;
  const seed = normalizeSeed(config.seed);
  const durationSteps = Math.max(1, Math.min(90, Math.round(config.durationSteps)));
  const paramsUsed = clampEnvironmentalParams(
    resolvedInputs?.params ?? config.resolvedParams ?? config.baseParams ?? DEFAULT_ENV_PARAMS
  );

  let state = createInitialSimulationState({
    presetId: config.presetId,
    seed,
    params: paramsUsed,
    initialIgnition: config.initialIgnition,
  });

  // Apply explicit spatial overrides onto the cloned initial grid without altering CA equations
  let spatialOverridesApplied = 0;
  const spatialOverrides = resolvedInputs?.spatialOverrides ?? [];
  if (spatialOverrides.length > 0) {
    const nextElevation = state.grid.elevation.slice();
    const nextFuelLoad = state.grid.fuelLoad.slice();
    const nextVegetation = state.grid.vegetation.slice();
    const nextMoisture = state.grid.moisture.slice();
    const nextStates = state.grid.states.slice();

    for (const ov of spatialOverrides) {
      if (!inBounds(ov.x, ov.y)) continue;
      const cellIdx = idx(ov.x, ov.y);
      if (ov.elevationM !== undefined) nextElevation[cellIdx] = ov.elevationM;
      if (ov.fuelLoad !== undefined) nextFuelLoad[cellIdx] = ov.fuelLoad;
      if (ov.moistureFrac !== undefined) nextMoisture[cellIdx] = ov.moistureFrac;
      if (ov.landCover !== undefined && nextStates[cellIdx] !== CellState.Burning) {
        nextVegetation[cellIdx] = ov.landCover;
        if (ov.landCover === 'water') {
          nextStates[cellIdx] = CellState.Water;
          nextFuelLoad[cellIdx] = 0;
          nextMoisture[cellIdx] = 1;
        }
      }
      spatialOverridesApplied++;
    }

    if (spatialOverridesApplied > 0) {
      state = {
        ...state,
        grid: {
          ...state.grid,
          elevation: nextElevation,
          fuelLoad: nextFuelLoad,
          vegetation: nextVegetation,
          moisture: nextMoisture,
          states: nextStates,
          sourceProvider: {
            id: config.datasetAssetId ?? 'env_data_override',
            name: config.datasetName ?? 'Imported Environmental Dataset',
            isRealDataset: config.originClassification === 'observed',
          },
        },
      };
    }
  }

  const temporalSeq = resolvedInputs?.temporalSequence ?? [];
  const useTemporalSequence =
    config.temporalMode === 'step_sequence' && temporalSeq.length >= 2;

  for (let step = 0; step < durationSteps; step++) {
    if (useTemporalSequence) {
      const seqItem = temporalSeq[Math.min(step, temporalSeq.length - 1)];
      state = {
        ...state,
        params: clampEnvironmentalParams(seqItem.params),
      };
    }
    state = advanceSimulationState(state);
    if (state.lifecycle === 'completed') break;
  }

  const finalMetrics = computeSimulationMetrics(
    state.grid,
    state.params,
    state.tick,
    state.prevAffectedHa
  );

  const runtimeMs = Math.max(1, Date.now() - startMs);
  const limitations = [
    ...(resolvedInputs?.limitations ?? []),
    'Executed strictly offline using the built-in heuristic cellular automaton (zero external AI or network calls).',
  ];

  return {
    scenarioId: config.id,
    runAt: new Date().toISOString(),
    runtimeMs,
    presetId: config.presetId,
    seed,
    durationSteps,
    finalTick: state.tick,
    offlineVerified: true,
    externalAiUsed: false,
    temporalModeUsed: useTemporalSequence ? 'step_sequence' : 'static_aggregated',
    scenarioClassification: config.scenarioClassification,
    paramsUsed,
    finalMetrics,
    history: state.history,
    finalGridSnapshotChecksum: computeGridChecksum(state.grid),
    paramSources: resolvedInputs?.paramSources ?? config.paramSources,
    spatialOverridesApplied,
    limitations: Array.from(new Set(limitations)),
  };
}
