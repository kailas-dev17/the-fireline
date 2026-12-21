import { idx, inBounds } from '../engine/gridInit.ts';
import { BLACKOUT_GRID_SIZE, BLACKOUT_TOTAL_CELLS } from './types.ts';
import type { B3HeatmapLayer } from './b3Types.ts';
import type {
  B4CalibratedParameters,
  B4CurrentVsForecastComparison,
  B4PerimeterLayer,
  B4VisualizationPayload,
  ForecastCheckpointBundle,
  ForecastHorizonMinutes,
} from './b4Types.ts';

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function makeHeatmap(values: number[], label: string, unit: string): B3HeatmapLayer {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (values[i] < min) min = values[i];
    if (values[i] > max) max = values[i];
  }
  return {
    width: BLACKOUT_GRID_SIZE,
    height: BLACKOUT_GRID_SIZE,
    values,
    min: Number.isFinite(min) ? round4(min) : 0,
    max: Number.isFinite(max) ? round4(max) : 0,
    label,
    unit,
  };
}

function isBoundaryCell(mask: Uint8Array, x: number, y: number): boolean {
  if (mask[idx(x, y)] === 0) return false;
  const dirs = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ];
  for (const [dx, dy] of dirs) {
    const nx = x + dx;
    const ny = y + dy;
    if (!inBounds(nx, ny) || mask[idx(nx, ny)] === 0) return true;
  }
  return false;
}

function buildPerimeterLayer(
  bundle: ForecastCheckpointBundle,
  horizonMinutes: ForecastHorizonMinutes,
  parameters: B4CalibratedParameters
): B4PerimeterLayer {
  const burnMask = new Uint8Array(BLACKOUT_TOTAL_CELLS);
  const affMask = new Uint8Array(BLACKOUT_TOTAL_CELLS);
  const newlyAffectedZoneCellIds: string[] = [];
  const newlyAffectedZoneIndices: number[] = [];

  const burnThreshold =
    horizonMinutes === 30 ? parameters.burning30Threshold : parameters.burning60Threshold;
  const newThreshold =
    horizonMinutes === 30
      ? parameters.newAffected30Threshold
      : parameters.newAffected60Threshold;
  const affThreshold = 0.5;

  let predictedBurningCellCount = 0;
  let predictedAffectedCellCount = 0;

  for (let i = 0; i < bundle.cells.length; i++) {
    const c = bundle.cells[i];
    const pb = horizonMinutes === 30 ? c.burningProbability30m : c.burningProbability60m;
    const pa =
      horizonMinutes === 30 ? c.expectedAffectedProbability30m : c.expectedAffectedProbability60m;
    const pn =
      horizonMinutes === 30 ? c.newlyAffectedProbability30m : c.newlyAffectedProbability60m;

    if (pb >= burnThreshold) {
      burnMask[i] = 1;
      predictedBurningCellCount++;
    }
    if (pa >= affThreshold) {
      affMask[i] = 1;
      predictedAffectedCellCount++;
    }
    if (pn >= newThreshold) {
      newlyAffectedZoneCellIds.push(c.cellId);
      newlyAffectedZoneIndices.push(c.cellIndex);
    }
  }

  const predictedBurningPerimeterCellIds: string[] = [];
  const predictedBurningPerimeterIndices: number[] = [];
  const predictedAffectedPerimeterCellIds: string[] = [];
  const predictedAffectedPerimeterIndices: number[] = [];

  for (let y = 0; y < BLACKOUT_GRID_SIZE; y++) {
    for (let x = 0; x < BLACKOUT_GRID_SIZE; x++) {
      const ci = idx(x, y);
      if (isBoundaryCell(burnMask, x, y)) {
        predictedBurningPerimeterCellIds.push(bundle.cells[ci].cellId);
        predictedBurningPerimeterIndices.push(ci);
      }
      if (isBoundaryCell(affMask, x, y)) {
        predictedAffectedPerimeterCellIds.push(bundle.cells[ci].cellId);
        predictedAffectedPerimeterIndices.push(ci);
      }
    }
  }

  return {
    horizonMinutes,
    predictedBurningPerimeterCellIds,
    predictedBurningPerimeterIndices,
    predictedAffectedPerimeterCellIds,
    predictedAffectedPerimeterIndices,
    newlyAffectedZoneCellIds,
    newlyAffectedZoneIndices,
    predictedBurningCellCount,
    predictedAffectedCellCount,
    newlyAffectedCellCount: newlyAffectedZoneIndices.length,
  };
}

/**
 * Builds clean dashboard-ready visualization payloads for Stage B4 forecasts
 * without coupling to or modifying any existing UI components.
 */
export function buildB4VisualizationPayload(
  bundle: ForecastCheckpointBundle,
  parameters: B4CalibratedParameters
): B4VisualizationPayload {
  const n = bundle.cells.length;
  const burn30 = new Array<number>(n);
  const burn60 = new Array<number>(n);
  const new30 = new Array<number>(n);
  const new60 = new Array<number>(n);
  const aff30 = new Array<number>(n);
  const aff60 = new Array<number>(n);
  const unc30 = new Array<number>(n);
  const unc60 = new Array<number>(n);

  const burningDelta30mGrid = new Array<number>(n);
  const burningDelta60mGrid = new Array<number>(n);
  const affectedDelta30mGrid = new Array<number>(n);
  const affectedDelta60mGrid = new Array<number>(n);
  const uncertaintyDelta30mGrid = new Array<number>(n);
  const uncertaintyDelta60mGrid = new Array<number>(n);

  let expectedExpansionCells30m = 0;
  let expectedExpansionCells60m = 0;
  let expectedBurnoutCells30m = 0;
  let expectedBurnoutCells60m = 0;

  for (let i = 0; i < n; i++) {
    const c = bundle.cells[i];
    burn30[i] = c.burningProbability30m;
    burn60[i] = c.burningProbability60m;
    new30[i] = c.newlyAffectedProbability30m;
    new60[i] = c.newlyAffectedProbability60m;
    aff30[i] = c.expectedAffectedProbability30m;
    aff60[i] = c.expectedAffectedProbability60m;
    unc30[i] = c.uncertainty30m;
    unc60[i] = c.uncertainty60m;

    const dBurn30 = round4(c.burningProbability30m - c.currentBurningProbability);
    const dBurn60 = round4(c.burningProbability60m - c.currentBurningProbability);
    const dAff30 = round4(c.expectedAffectedProbability30m - c.currentAffectedProbability);
    const dAff60 = round4(c.expectedAffectedProbability60m - c.currentAffectedProbability);
    const dUnc30 = round4(c.uncertainty30m - c.contributingEvidence.currentUncertainty);
    const dUnc60 = round4(c.uncertainty60m - c.contributingEvidence.currentUncertainty);

    burningDelta30mGrid[i] = dBurn30;
    burningDelta60mGrid[i] = dBurn60;
    affectedDelta30mGrid[i] = dAff30;
    affectedDelta60mGrid[i] = dAff60;
    uncertaintyDelta30mGrid[i] = dUnc30;
    uncertaintyDelta60mGrid[i] = dUnc60;

    expectedExpansionCells30m += c.newlyAffectedProbability30m;
    expectedExpansionCells60m += c.newlyAffectedProbability60m;
    if (dBurn30 < 0) expectedBurnoutCells30m += -dBurn30;
    if (dBurn60 < 0) expectedBurnoutCells60m += -dBurn60;
  }

  const currentVsForecastComparison: B4CurrentVsForecastComparison = {
    scenarioId: bundle.scenarioId,
    cutoffStep: bundle.cutoffStep,
    targetStep30m: bundle.targetStep30m,
    targetStep60m: bundle.targetStep60m,
    burningDelta30mGrid,
    burningDelta60mGrid,
    affectedDelta30mGrid,
    affectedDelta60mGrid,
    uncertaintyDelta30mGrid,
    uncertaintyDelta60mGrid,
    expectedExpansionCells30m: round4(expectedExpansionCells30m),
    expectedExpansionCells60m: round4(expectedExpansionCells60m),
    expectedBurnoutCells30m: round4(expectedBurnoutCells30m),
    expectedBurnoutCells60m: round4(expectedBurnoutCells60m),
    dominantSpreadBearingDeg: bundle.summary.dominantSpreadBearingDeg,
  };

  return {
    scenarioId: bundle.scenarioId,
    cutoffStep: bundle.cutoffStep,
    cutoffMinute: bundle.cutoffMinute,
    targetStep30m: bundle.targetStep30m,
    targetStep60m: bundle.targetStep60m,
    burning30mHeatmap: makeHeatmap(burn30, 'Predicted Active Burning Probability (30 min)', 'probability'),
    burning60mHeatmap: makeHeatmap(burn60, 'Predicted Active Burning Probability (60 min)', 'probability'),
    newlyAffected30mHeatmap: makeHeatmap(new30, 'Newly Affected Area Probability (30 min)', 'probability'),
    newlyAffected60mHeatmap: makeHeatmap(new60, 'Newly Affected Area Probability (60 min)', 'probability'),
    expectedAffected30mHeatmap: makeHeatmap(aff30, 'Expected Cumulative Affected Probability (30 min)', 'probability'),
    expectedAffected60mHeatmap: makeHeatmap(aff60, 'Expected Cumulative Affected Probability (60 min)', 'probability'),
    uncertainty30mHeatmap: makeHeatmap(unc30, 'Forecast Uncertainty (30 min)', 'uncertainty'),
    uncertainty60mHeatmap: makeHeatmap(unc60, 'Forecast Uncertainty (60 min)', 'uncertainty'),
    predictedPerimeter30m: buildPerimeterLayer(bundle, 30, parameters),
    predictedPerimeter60m: buildPerimeterLayer(bundle, 60, parameters),
    currentVsForecastComparison,
  };
}
