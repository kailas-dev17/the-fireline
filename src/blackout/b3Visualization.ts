import { idx, inBounds } from '../engine/gridInit.ts';
import { BLACKOUT_GRID_SIZE, BLACKOUT_TOTAL_CELLS } from './types.ts';
import type {
  B3CheckpointComparison,
  B3VisualizationPayload,
  ReconstructedCellState,
  ReconstructedCheckpointBundle,
} from './b3Types.ts';

const CARDINAL_4 = [
  { dx: -1, dy: 0 },
  { dx: 1, dy: 0 },
  { dx: 0, dy: -1 },
  { dx: 0, dy: 1 },
];

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

/**
 * Produces a clean, dashboard-ready visualization data payload from a Stage B3
 * reconstructed checkpoint bundle without modifying or coupling to UI components.
 */
export function buildB3VisualizationPayload(
  bundle: ReconstructedCheckpointBundle
): B3VisualizationPayload {
  const burnValues = new Array<number>(BLACKOUT_TOTAL_CELLS);
  const affValues = new Array<number>(BLACKOUT_TOTAL_CELLS);
  const uncValues = new Array<number>(BLACKOUT_TOTAL_CELLS);
  const obsCodes = new Array<number>(BLACKOUT_TOTAL_CELLS);

  const isBurning = new Uint8Array(BLACKOUT_TOTAL_CELLS);
  const isAffected = new Uint8Array(BLACKOUT_TOTAL_CELLS);

  const stateCounts: Record<ReconstructedCellState, number> = {
    active_burning: 0,
    previously_affected: 0,
    unaffected: 0,
    unknown_insufficient_evidence: 0,
  };

  let burnMin = 1,
    burnMax = 0;
  let affMin = 1,
    affMax = 0;
  let uncMin = 1,
    uncMax = 0;
  let observedCount = 0;
  let inferredCount = 0;

  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    const c = bundle.cells[i];
    burnValues[i] = c.burningProbability;
    affValues[i] = c.affectedProbability;
    uncValues[i] = c.uncertainty;

    if (c.burningProbability < burnMin) burnMin = c.burningProbability;
    if (c.burningProbability > burnMax) burnMax = c.burningProbability;
    if (c.affectedProbability < affMin) affMin = c.affectedProbability;
    if (c.affectedProbability > affMax) affMax = c.affectedProbability;
    if (c.uncertainty < uncMin) uncMin = c.uncertainty;
    if (c.uncertainty > uncMax) uncMax = c.uncertainty;

    stateCounts[c.stateClassification]++;

    if (c.observationStatus === 'directly_observed') {
      observedCount++;
      obsCodes[i] = c.confidence >= 0.45 ? 2 : 1;
    } else {
      inferredCount++;
      obsCodes[i] = 0;
    }

    if (c.stateClassification === 'active_burning') {
      isBurning[i] = 1;
      isAffected[i] = 1;
    } else if (c.stateClassification === 'previously_affected') {
      isAffected[i] = 1;
    }
  }

  // Extract 4-connected exterior perimeter cells for both active burning and cumulative affected footprints
  const activeBurningPerimeterCellIds: string[] = [];
  const activeBurningPerimeterIndices: number[] = [];
  const affectedPerimeterCellIds: string[] = [];
  const affectedPerimeterIndices: number[] = [];

  for (let y = 0; y < BLACKOUT_GRID_SIZE; y++) {
    for (let x = 0; x < BLACKOUT_GRID_SIZE; x++) {
      const i = idx(x, y);
      if (isBurning[i] === 1) {
        let onEdge = false;
        for (const d of CARDINAL_4) {
          const nx = x + d.dx;
          const ny = y + d.dy;
          if (!inBounds(nx, ny) || isBurning[idx(nx, ny)] === 0) {
            onEdge = true;
            break;
          }
        }
        if (onEdge) {
          activeBurningPerimeterIndices.push(i);
          activeBurningPerimeterCellIds.push(bundle.cells[i].cellId);
        }
      }

      if (isAffected[i] === 1) {
        let onEdge = false;
        for (const d of CARDINAL_4) {
          const nx = x + d.dx;
          const ny = y + d.dy;
          if (!inBounds(nx, ny) || isAffected[idx(nx, ny)] === 0) {
            onEdge = true;
            break;
          }
        }
        if (onEdge) {
          affectedPerimeterIndices.push(i);
          affectedPerimeterCellIds.push(bundle.cells[i].cellId);
        }
      }
    }
  }

  return {
    scenarioId: bundle.scenarioId,
    cutoffStep: bundle.cutoffStep,
    cutoffMinute: bundle.cutoffMinute,
    burningProbabilityHeatmap: {
      width: BLACKOUT_GRID_SIZE,
      height: BLACKOUT_GRID_SIZE,
      values: burnValues,
      min: round4(burnMin),
      max: round4(burnMax),
      label: 'Reconstructed Active Burning Probability',
      unit: 'probability',
    },
    affectedProbabilityHeatmap: {
      width: BLACKOUT_GRID_SIZE,
      height: BLACKOUT_GRID_SIZE,
      values: affValues,
      min: round4(affMin),
      max: round4(affMax),
      label: 'Reconstructed Cumulative Affected Probability',
      unit: 'probability',
    },
    uncertaintyHeatmap: {
      width: BLACKOUT_GRID_SIZE,
      height: BLACKOUT_GRID_SIZE,
      values: uncValues,
      min: round4(uncMin),
      max: round4(uncMax),
      label: 'State Reconstruction Uncertainty',
      unit: 'uncertainty [0-1]',
    },
    observedVsInferredMap: {
      width: BLACKOUT_GRID_SIZE,
      height: BLACKOUT_GRID_SIZE,
      codes: obsCodes,
      observedCount,
      inferredCount,
      legend: {
        0: 'Spatially inferred (unobserved)',
        1: 'Directly observed (stale or low confidence)',
        2: 'Directly observed (reliable)',
      },
    },
    perimeter: {
      activeBurningPerimeterCellIds,
      activeBurningPerimeterIndices,
      affectedPerimeterCellIds,
      affectedPerimeterIndices,
      activeBurningCellCount: stateCounts.active_burning,
      affectedCellCount: stateCounts.active_burning + stateCounts.previously_affected,
    },
    stateCounts,
  };
}

/**
 * Compares two reconstructed checkpoints from the same scenario to quantify
 * front expansion, burnout transitions, and uncertainty evolution.
 */
export function compareReconstructedCheckpoints(
  fromBundle: ReconstructedCheckpointBundle,
  toBundle: ReconstructedCheckpointBundle
): B3CheckpointComparison {
  if (fromBundle.scenarioId !== toBundle.scenarioId) {
    throw new Error(
      `Cannot compare checkpoints across different scenarios (${fromBundle.scenarioId} vs ${toBundle.scenarioId}).`
    );
  }

  const burningProbDeltaGrid = new Array<number>(BLACKOUT_TOTAL_CELLS);
  const affectedProbDeltaGrid = new Array<number>(BLACKOUT_TOTAL_CELLS);
  const uncertaintyDeltaGrid = new Array<number>(BLACKOUT_TOTAL_CELLS);

  let newlyClassifiedBurningCount = 0;
  let newlyClassifiedAffectedCount = 0;
  let newlyBurnedOutCount = 0;
  let sumUncDelta = 0;

  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    const a = fromBundle.cells[i];
    const b = toBundle.cells[i];

    burningProbDeltaGrid[i] = round4(b.burningProbability - a.burningProbability);
    affectedProbDeltaGrid[i] = round4(b.affectedProbability - a.affectedProbability);
    const uDelta = b.uncertainty - a.uncertainty;
    uncertaintyDeltaGrid[i] = round4(uDelta);
    sumUncDelta += uDelta;

    const aAff =
      a.stateClassification === 'active_burning' ||
      a.stateClassification === 'previously_affected';
    const bAff =
      b.stateClassification === 'active_burning' ||
      b.stateClassification === 'previously_affected';

    if (a.stateClassification !== 'active_burning' && b.stateClassification === 'active_burning') {
      newlyClassifiedBurningCount++;
    }
    if (!aAff && bAff) {
      newlyClassifiedAffectedCount++;
    }
    if (
      a.stateClassification === 'active_burning' &&
      b.stateClassification === 'previously_affected'
    ) {
      newlyBurnedOutCount++;
    }
  }

  return {
    scenarioId: fromBundle.scenarioId,
    fromCutoffStep: fromBundle.cutoffStep,
    toCutoffStep: toBundle.cutoffStep,
    burningProbDeltaGrid,
    affectedProbDeltaGrid,
    uncertaintyDeltaGrid,
    newlyClassifiedBurningCount,
    newlyClassifiedAffectedCount,
    newlyBurnedOutCount,
    meanUncertaintyChange: round4(sumUncDelta / BLACKOUT_TOTAL_CELLS),
  };
}
