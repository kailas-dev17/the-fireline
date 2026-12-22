/**
 * Stage III Tests — Dedicated North-Up Cartesian BlackoutGridCanvas
 *
 * Verifies:
 * 1. North-up coordinate conversion (canvasRow = 63 - y) and all four corners (NW, NE, SW, SE).
 * 2. Cell index conversion (index = y * 64 + x) and invalid coordinate/index guards.
 * 3. Click-to-cell screen conversion across corners, interior cells, inner edges, and CSS scaling.
 * 4. Out-of-bounds clicks (ruler gutters, negative offsets, >= mapSize, NaN) safely return null.
 * 5. Missing/non-finite values and unknown_insufficient_evidence rendering (never zero-coerced).
 * 6. All required layers (A–G) map actual Stage I/II fields to exact North-up raster pixels.
 * 7. Perimeter overlays (B3 current, B4 30m, B4 60m) resolve to exact North-up coordinates.
 * 8. Wind vector orientation across N/E/S/W + null guard when weather direction is unavailable.
 * 9. Responsive layout sizing across container widths and explicit width/height bounds.
 * 10. React SSR output renders one <canvas> (no 4,096 DOM cells), accessible ARIA, and legends.
 */

import assert from 'node:assert/strict';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import {
  BLACKOUT_STATE_CLASSIFICATION_CODES,
  BLACKOUT_STATE_CLASSIFICATION_LEGEND,
  type BlackoutIntelligenceCheckpointPayload,
} from '../blackout/b34ViewTypes.ts';
import {
  BLACKOUT_CANVAS_GRID_SIZE,
  BLACKOUT_CANVAS_TOTAL_CELLS,
  BlackoutGridCanvas,
  buildBlackoutRasterBuffer,
  canvasRowToGridY,
  cellIndexToGrid,
  computeBlackoutCanvasLayout,
  formatCellLayerReadout,
  getBlackoutLayerMetadata,
  getCartesianQuadrant,
  gridToCanvasPixelRect,
  gridToCellIndex,
  gridYToCanvasRow,
  resolveBlackoutWindVector,
  resolvePerimeterOverlays,
  screenPointToBlackoutCell,
  type BlackoutGridLayer,
} from './BlackoutGridCanvas.tsx';

function makeHeatmap(label: string, fillValue = 0) {
  return {
    width: 64,
    height: 64,
    values: new Array<number>(BLACKOUT_CANVAS_TOTAL_CELLS).fill(fillValue),
    min: fillValue,
    max: fillValue,
    label,
    unit: 'probability',
  };
}

function makeWeatherVar(
  variable: 'temp_c' | 'humidity_pct' | 'wind_speed_ms' | 'wind_from_deg',
  unit: 'C' | 'pct' | 'm/s' | 'deg',
  fusedValue: number | null
) {
  return {
    variable,
    unit,
    fusedValue,
    evidenceState: fusedValue === null ? ('insufficient_evidence' as const) : ('fused' as const),
    observationCount: fusedValue === null ? 0 : 4,
    uniqueStationCount: fusedValue === null ? 0 : 2,
    rejectedCount: 0,
    missingCount: fusedValue === null ? 2 : 0,
    duplicateCount: 0,
    anomalyCandidateCount: 0,
    confidence: fusedValue === null ? 0.1 : 0.86,
    uncertainty: fusedValue === null ? 0.9 : 0.14,
    spread: null,
    circularResultantLength: null,
    freshness: {
      latestEventStep: fusedValue === null ? null : 42,
      earliestEventStep: fusedValue === null ? null : 40,
      minAgeSteps: fusedValue === null ? null : 0,
      weightedMeanAgeSteps: fusedValue === null ? null : 1,
      meanLatencySteps: fusedValue === null ? null : 0.5,
      freshnessScore: fusedValue === null ? 0 : 0.9,
    },
    anomalyPacketIds: [],
    contributingStationIds: fusedValue === null ? [] : ['WX1'],
    rejectedPackets: [],
  };
}

function makeCheckpointFixture(options?: {
  windFromDeg?: number | null;
  windSpeedMs?: number | null;
  dominantWindBlowVectorCartesian?: { dx: number; dy: number } | null;
}): BlackoutIntelligenceCheckpointPayload {
  const windFromDeg = options?.windFromDeg === undefined ? 270 : options.windFromDeg;
  const windSpeedMs = options?.windSpeedMs === undefined ? 8.2 : options.windSpeedMs;

  const stateGrid = new Array<number>(BLACKOUT_CANVAS_TOTAL_CELLS).fill(
    BLACKOUT_STATE_CLASSIFICATION_CODES.unaffected
  );
  const obsCodes = new Array<number>(BLACKOUT_CANVAS_TOTAL_CELLS).fill(0);

  // Place distinct sentinel cells at all four corners & interior
  const nwIdx = gridToCellIndex(0, 63); // 4032
  const neIdx = gridToCellIndex(63, 63); // 4095
  const swIdx = gridToCellIndex(0, 0); // 0
  const seIdx = gridToCellIndex(63, 0); // 63
  const centerIdx = gridToCellIndex(31, 31); // 2015

  stateGrid[nwIdx] = BLACKOUT_STATE_CLASSIFICATION_CODES.active_burning;
  stateGrid[neIdx] = BLACKOUT_STATE_CLASSIFICATION_CODES.previously_affected;
  stateGrid[swIdx] = BLACKOUT_STATE_CLASSIFICATION_CODES.unknown_insufficient_evidence;
  stateGrid[seIdx] = BLACKOUT_STATE_CLASSIFICATION_CODES.unaffected;
  stateGrid[centerIdx] = BLACKOUT_STATE_CLASSIFICATION_CODES.active_burning;

  obsCodes[nwIdx] = 2; // directly observed reliable
  obsCodes[neIdx] = 1; // directly observed stale/low conf
  obsCodes[swIdx] = 0; // spatially inferred + unknown_insufficient_evidence state
  obsCodes[seIdx] = 0; // spatially inferred

  const burnB3 = makeHeatmap('B3 Burning', 0.02);
  burnB3.values[nwIdx] = 0.95;
  burnB3.values[seIdx] = 0.0;

  const affB3 = makeHeatmap('B3 Affected', 0.05);
  affB3.values[neIdx] = 0.88;

  const prevAffB3 = makeHeatmap('B3 Previously Affected', 0.03);
  prevAffB3.values[neIdx] = 0.72;

  const uncB3 = makeHeatmap('B3 Uncertainty', 0.15);
  uncB3.values[swIdx] = 0.84;

  const new30 = makeHeatmap('B4 New 30m', 0.01);
  new30.values[centerIdx] = 0.65;

  const new60 = makeHeatmap('B4 New 60m', 0.02);
  new60.values[centerIdx] = 0.89;

  const aff30 = makeHeatmap('B4 Affected 30m', 0.04);
  aff30.values[centerIdx] = 0.76;

  const aff60 = makeHeatmap('B4 Affected 60m', 0.06);
  aff60.values[centerIdx] = 0.92;

  const burn30 = makeHeatmap('B4 Burning 30m', 0.02);
  burn30.values[centerIdx] = 0.58;

  const burn60 = makeHeatmap('B4 Burning 60m', 0.02);
  burn60.values[centerIdx] = 0.44;

  const unc30 = makeHeatmap('B4 Uncertainty 30m', 0.2);
  unc30.values[centerIdx] = 0.41;

  const unc60 = makeHeatmap('B4 Uncertainty 60m', 0.25);
  unc60.values[centerIdx] = 0.53;

  return {
    scenarioId: 'BLIND01',
    split: 'blind',
    isBlindScenario: true,
    cutoffStep: 42,
    cutoffMinute: 420,
    horizon30mSteps: 3,
    horizon60mSteps: 6,
    targetStep30m: 45,
    targetStep60m: 48,
    initialIgnitionCell: 'C2015',
    coordinateConvention: {
      gridSize: 64,
      totalCells: 4096,
      indexFormula: 'y * 64 + x',
      xAxis: 'east_increasing',
      yAxis: 'north_increasing',
    },
    weatherAtCutoff: {
      scenarioId: 'BLIND01',
      cutoffStep: 42,
      temperature: makeWeatherVar('temp_c', 'C', 31.5),
      humidity: makeWeatherVar('humidity_pct', 'pct', 21.0),
      windSpeed: makeWeatherVar('wind_speed_ms', 'm/s', windSpeedMs),
      windDirection: makeWeatherVar('wind_from_deg', 'deg', windFromDeg),
      totalEligiblePackets: 40,
      uniquePackets: 40,
      duplicatePackets: 0,
      overallConfidence: 0.82,
      overallUncertainty: 0.18,
      notes: [],
    },
    b3: {
      summary: {
        totalCells: 4096,
        directlyObservedCells: 2,
        spatiallyInferredCells: 4094,
        activeBurningCells: 2,
        previouslyAffectedCells: 1,
        unaffectedCells: 4092,
        unknownInsufficientEvidenceCells: 1,
        expectedBurningAreaCells: 2.0,
        expectedAffectedAreaCells: 3.0,
        meanConfidence: 0.85,
        meanUncertainty: 0.15,
        meanUncertaintyObserved: 0.1,
        meanUncertaintyInferred: 0.16,
      },
      visualization: {
        scenarioId: 'BLIND01',
        cutoffStep: 42,
        cutoffMinute: 420,
        burningProbabilityHeatmap: burnB3,
        affectedProbabilityHeatmap: affB3,
        uncertaintyHeatmap: uncB3,
        observedVsInferredMap: {
          width: 64,
          height: 64,
          codes: obsCodes,
          observedCount: 2,
          inferredCount: 4094,
          legend: {
            0: 'Spatially inferred (unobserved)',
            1: 'Directly observed (stale or low confidence)',
            2: 'Directly observed (reliable)',
          },
        },
        perimeter: {
          activeBurningPerimeterCellIds: ['C4032', 'C2015'],
          activeBurningPerimeterIndices: [nwIdx, centerIdx],
          affectedPerimeterCellIds: ['C4032', 'C4095'],
          affectedPerimeterIndices: [nwIdx, neIdx],
          activeBurningCellCount: 2,
          affectedCellCount: 3,
        },
        stateCounts: {
          unaffected: 4092,
          active_burning: 2,
          previously_affected: 1,
          unknown_insufficient_evidence: 1,
        },
      },
      previouslyAffectedHeatmap: prevAffB3,
      stateClassificationGrid: stateGrid,
      stateClassificationLegend: { ...BLACKOUT_STATE_CLASSIFICATION_LEGEND },
    },
    b4: {
      summary: {
        totalCells: 4096,
        directlyObservedCells: 2,
        spatiallyInferredCells: 4094,
        expectedCurrentBurningAreaCells: 2,
        expectedCurrentAffectedAreaCells: 3,
        expectedBurningArea30mCells: 2.5,
        expectedBurningArea60mCells: 3.1,
        expectedNewlyAffectedArea30mCells: 1.5,
        expectedNewlyAffectedArea60mCells: 3.2,
        expectedAffectedArea30mCells: 4.5,
        expectedAffectedArea60mCells: 6.2,
        predictedBurningCells30m: 2,
        predictedBurningCells60m: 3,
        predictedNewlyAffectedCells30m: 2,
        predictedNewlyAffectedCells60m: 4,
        meanConfidence30m: 0.8,
        meanUncertainty30m: 0.2,
        meanConfidence60m: 0.75,
        meanUncertainty60m: 0.25,
        dominantWindBlowVectorCartesian:
          options?.dominantWindBlowVectorCartesian !== undefined
            ? options.dominantWindBlowVectorCartesian
            : null,
        dominantSpreadBearingDeg: windFromDeg !== null ? (windFromDeg + 180) % 360 : null,
      },
      visualization: {
        scenarioId: 'BLIND01',
        cutoffStep: 42,
        cutoffMinute: 420,
        targetStep30m: 45,
        targetStep60m: 48,
        burning30mHeatmap: burn30,
        burning60mHeatmap: burn60,
        newlyAffected30mHeatmap: new30,
        newlyAffected60mHeatmap: new60,
        expectedAffected30mHeatmap: aff30,
        expectedAffected60mHeatmap: aff60,
        uncertainty30mHeatmap: unc30,
        uncertainty60mHeatmap: unc60,
        predictedPerimeter30m: {
          horizonMinutes: 30,
          predictedBurningPerimeterCellIds: ['C2015'],
          predictedBurningPerimeterIndices: [centerIdx],
          predictedAffectedPerimeterCellIds: ['C0'],
          predictedAffectedPerimeterIndices: [swIdx],
          newlyAffectedZoneCellIds: ['C2015'],
          newlyAffectedZoneIndices: [centerIdx],
          predictedBurningCellCount: 1,
          predictedAffectedCellCount: 1,
          newlyAffectedCellCount: 1,
        },
        predictedPerimeter60m: {
          horizonMinutes: 60,
          predictedBurningPerimeterCellIds: ['C63'],
          predictedBurningPerimeterIndices: [seIdx],
          predictedAffectedPerimeterCellIds: ['C63'],
          predictedAffectedPerimeterIndices: [seIdx],
          newlyAffectedZoneCellIds: ['C63'],
          newlyAffectedZoneIndices: [seIdx],
          predictedBurningCellCount: 1,
          predictedAffectedCellCount: 1,
          newlyAffectedCellCount: 1,
        },
        currentVsForecastComparison: {
          scenarioId: 'BLIND01',
          cutoffStep: 42,
          targetStep30m: 45,
          targetStep60m: 48,
          burningDelta30mGrid: new Array<number>(BLACKOUT_CANVAS_TOTAL_CELLS).fill(0),
          burningDelta60mGrid: new Array<number>(BLACKOUT_CANVAS_TOTAL_CELLS).fill(0),
          affectedDelta30mGrid: new Array<number>(BLACKOUT_CANVAS_TOTAL_CELLS).fill(0),
          affectedDelta60mGrid: new Array<number>(BLACKOUT_CANVAS_TOTAL_CELLS).fill(0),
          uncertaintyDelta30mGrid: new Array<number>(BLACKOUT_CANVAS_TOTAL_CELLS).fill(0),
          uncertaintyDelta60mGrid: new Array<number>(BLACKOUT_CANVAS_TOTAL_CELLS).fill(0),
          expectedExpansionCells30m: 1.5,
          expectedExpansionCells60m: 3.2,
          expectedBurnoutCells30m: 0.4,
          expectedBurnoutCells60m: 0.8,
          dominantSpreadBearingDeg: windFromDeg !== null ? (windFromDeg + 180) % 360 : null,
        },
      },
      vulnerableZones: [],
      quadrantSummaries: [],
      highUncertaintyPerimeterZones: [],
    },
    temporalIntegrity: {
      enforcedRule: 'available_step <= cutoff_step',
      excludedLateThermalCount: 100,
      excludedLateWeatherCount: 10,
      maxIncludedAvailableStep: 42,
      verifiedNoLeakage: true,
    },
    provenance: {
      datasetName: 'THE BLACKOUT',
      dataOrigin: 'supplied_local_csv',
      sourceDirectory: null,
      offlineCapable: true,
      calibrationScenario: 'CAL01',
      b3ModelVersion: 'b3_phys_obs_logistic_v1',
      b4ModelVersion: 'b4_phys_cohort_logistic_v1',
      blindGroundTruthAccessed: false,
      assetRegistryAvailable: false,
      terrainRasterAvailable: false,
      b3CalibrationCaveat: 'Calibrated on CAL01 only.',
      b4CalibrationCaveat: 'Calibrated on CAL01 only.',
    },
    cache: {
      hit: false,
      cacheSize: 1,
      maxCacheEntries: 6,
      cacheHits: 0,
      cacheMisses: 1,
      cacheEvictions: 0,
    },
  };
}

let passed = 0;
let failed = 0;

function runTest(name: string, fn: () => void): void {
  try {
    fn();
    passed++;
    console.log(`PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`FAIL  ${name}`);
    console.error(err);
  }
}

// 1. North-up coordinate conversion & all four corners
runTest('1. North-up coordinate conversion & all four corners (NW, NE, SW, SE)', () => {
  const layout = computeBlackoutCanvasLayout({ width: 512, showRulers: false });
  assert.equal(layout.mapSize, 512);
  assert.equal(layout.cellPx, 8);

  // NW = (0, 63) -> top-left of canvas (col=0, canvasRow=0)
  assert.equal(gridYToCanvasRow(63), 0);
  assert.equal(canvasRowToGridY(0), 63);
  const nw = gridToCanvasPixelRect(0, 63, layout);
  assert.equal(nw.canvasRow, 0);
  assert.equal(nw.left, 0);
  assert.equal(nw.top, 0);
  assert.equal(getCartesianQuadrant(0, 63), 'NW');

  // NE = (63, 63) -> top-right of canvas (col=63, canvasRow=0)
  const ne = gridToCanvasPixelRect(63, 63, layout);
  assert.equal(ne.canvasRow, 0);
  assert.equal(ne.left, 63 * 8);
  assert.equal(ne.top, 0);
  assert.equal(getCartesianQuadrant(63, 63), 'NE');

  // SW = (0, 0) -> bottom-left of canvas (col=0, canvasRow=63)
  assert.equal(gridYToCanvasRow(0), 63);
  assert.equal(canvasRowToGridY(63), 0);
  const sw = gridToCanvasPixelRect(0, 0, layout);
  assert.equal(sw.canvasRow, 63);
  assert.equal(sw.left, 0);
  assert.equal(sw.top, 63 * 8);
  assert.equal(getCartesianQuadrant(0, 0), 'SW');

  // SE = (63, 0) -> bottom-right of canvas (col=63, canvasRow=63)
  const se = gridToCanvasPixelRect(63, 0, layout);
  assert.equal(se.canvasRow, 63);
  assert.equal(se.left, 63 * 8);
  assert.equal(se.top, 63 * 8);
  assert.equal(getCartesianQuadrant(63, 0), 'SE');
});

// 2. Cell index conversion (index = y * 64 + x)
runTest('2. Cell index conversion (index = y * 64 + x) and invalid bounds rejection', () => {
  assert.equal(gridToCellIndex(0, 0), 0); // SW
  assert.equal(gridToCellIndex(63, 0), 63); // SE
  assert.equal(gridToCellIndex(0, 63), 4032); // NW
  assert.equal(gridToCellIndex(63, 63), 4095); // NE
  assert.equal(gridToCellIndex(31, 31), 2015);
  assert.equal(gridToCellIndex(12, 47), 47 * 64 + 12);

  assert.deepEqual(cellIndexToGrid(0), { x: 0, y: 0, index: 0 });
  assert.deepEqual(cellIndexToGrid(63), { x: 63, y: 0, index: 63 });
  assert.deepEqual(cellIndexToGrid(4032), { x: 0, y: 63, index: 4032 });
  assert.deepEqual(cellIndexToGrid(4095), { x: 63, y: 63, index: 4095 });
  assert.deepEqual(cellIndexToGrid(2015), { x: 31, y: 31, index: 2015 });

  assert.equal(cellIndexToGrid(-1), null);
  assert.equal(cellIndexToGrid(4096), null);
  assert.equal(cellIndexToGrid(12.5), null);
  assert.throws(() => gridToCellIndex(-1, 0), RangeError);
  assert.throws(() => gridToCellIndex(0, 64), RangeError);
});

// 3. Click-to-cell conversion across corners, interior cells, edges, and CSS scaling
runTest('3. Click-to-cell screen conversion maps all four corners and scaled canvas accurately', () => {
  const layout = computeBlackoutCanvasLayout({ width: 564, showRulers: true });
  const rect = { left: 100, top: 50, width: layout.canvasWidth, height: layout.canvasHeight };

  // NW corner: top-left inside map
  const nwClick = screenPointToBlackoutCell(
    rect.left + layout.mapOriginX + 0.5,
    rect.top + layout.mapOriginY + 0.5,
    rect,
    layout
  );
  assert.deepEqual(nwClick, { x: 0, y: 63, index: 4032 });

  // NE corner: top-right inside map
  const neClick = screenPointToBlackoutCell(
    rect.left + layout.mapOriginX + layout.mapSize - 0.5,
    rect.top + layout.mapOriginY + 0.5,
    rect,
    layout
  );
  assert.deepEqual(neClick, { x: 63, y: 63, index: 4095 });

  // SW corner: bottom-left inside map
  const swClick = screenPointToBlackoutCell(
    rect.left + layout.mapOriginX + 0.5,
    rect.top + layout.mapOriginY + layout.mapSize - 0.5,
    rect,
    layout
  );
  assert.deepEqual(swClick, { x: 0, y: 0, index: 0 });

  // SE corner: bottom-right inside map
  const seClick = screenPointToBlackoutCell(
    rect.left + layout.mapOriginX + layout.mapSize - 0.5,
    rect.top + layout.mapOriginY + layout.mapSize - 0.5,
    rect,
    layout
  );
  assert.deepEqual(seClick, { x: 63, y: 0, index: 63 });

  // Exact round-trip on arbitrary interior cell (17, 41)
  const targetRect = gridToCanvasPixelRect(17, 41, layout);
  const interiorClick = screenPointToBlackoutCell(
    rect.left + targetRect.centerX,
    rect.top + targetRect.centerY,
    rect,
    layout
  );
  assert.deepEqual(interiorClick, { x: 17, y: 41, index: 41 * 64 + 17 });

  // CSS-scaled (0.5x) canvas rect still selects exact same cell
  const scaledRect = {
    left: 20,
    top: 30,
    width: layout.canvasWidth * 0.5,
    height: layout.canvasHeight * 0.5,
  };
  const scaledClick = screenPointToBlackoutCell(
    scaledRect.left + targetRect.centerX * 0.5,
    scaledRect.top + targetRect.centerY * 0.5,
    scaledRect,
    layout
  );
  assert.deepEqual(scaledClick, { x: 17, y: 41, index: 41 * 64 + 17 });
});

// 4. Out-of-bounds clicks safely return null
runTest('4. Out-of-bounds and gutter clicks return null and never select outside [0, 63]', () => {
  const layout = computeBlackoutCanvasLayout({ width: 564, showRulers: true });
  const rect = { left: 100, top: 50, width: layout.canvasWidth, height: layout.canvasHeight };

  // Left ruler gutter
  assert.equal(screenPointToBlackoutCell(rect.left + 5, rect.top + layout.mapOriginY + 20, rect, layout), null);
  // Top compass gutter
  assert.equal(screenPointToBlackoutCell(rect.left + layout.mapOriginX + 20, rect.top + 4, rect, layout), null);
  // Bottom ruler gutter (exact bottom edge >= mapSize)
  assert.equal(
    screenPointToBlackoutCell(
      rect.left + layout.mapOriginX + 20,
      rect.top + layout.mapOriginY + layout.mapSize,
      rect,
      layout
    ),
    null
  );
  // Right edge (>= mapSize)
  assert.equal(
    screenPointToBlackoutCell(
      rect.left + layout.mapOriginX + layout.mapSize,
      rect.top + layout.mapOriginY + 20,
      rect,
      layout
    ),
    null
  );
  // Outside canvas completely
  assert.equal(screenPointToBlackoutCell(rect.left - 10, rect.top - 10, rect, layout), null);
  // Non-finite or zero-size rect
  assert.equal(screenPointToBlackoutCell(Number.NaN, 100, rect, layout), null);
  assert.equal(screenPointToBlackoutCell(150, 150, { left: 0, top: 0, width: 0, height: 0 }, layout), null);
});

// 5. Missing/non-finite and unknown_insufficient_evidence rendering
runTest('5. Unknown/insufficient-evidence and missing/NaN cells are clearly distinguished and never zero-coerced', () => {
  const cp = makeCheckpointFixture();
  const swIdx = gridToCellIndex(0, 0); // unknown_insufficient_evidence (code 3)
  const missingIdx = gridToCellIndex(5, 10);
  cp.b3.visualization.burningProbabilityHeatmap.values[missingIdx] = Number.NaN;

  // Continuous layer: NaN becomes missingMask=1 with missing slate RGB, never included in min/max
  const burnRaster = buildBlackoutRasterBuffer(cp, 'b3_burning');
  assert.equal(burnRaster.missingCount, 1);
  assert.equal(burnRaster.missingMask[missingIdx], 1);
  assert.equal(burnRaster.unknownCount, 1);
  assert.equal(burnRaster.unknownMask[swIdx], 1);

  const missingPixelOffset = (gridYToCanvasRow(10) * BLACKOUT_CANVAS_GRID_SIZE + 5) * 4;
  assert.deepEqual(
    [
      burnRaster.rgba[missingPixelOffset],
      burnRaster.rgba[missingPixelOffset + 1],
      burnRaster.rgba[missingPixelOffset + 2],
    ],
    [46, 52, 64]
  );
  assert.equal(
    formatCellLayerReadout(cp, 'b3_burning', { x: 5, y: 10, index: missingIdx }),
    'No data'
  );

  // State classification & observation status both give unknown_insufficient_evidence distinct slate-violet
  const stateRaster = buildBlackoutRasterBuffer(cp, 'state_classification');
  const obsRaster = buildBlackoutRasterBuffer(cp, 'observation_status');
  const swPixelOffset = (gridYToCanvasRow(0) * BLACKOUT_CANVAS_GRID_SIZE + 0) * 4; // row 63, col 0
  assert.deepEqual(
    [stateRaster.rgba[swPixelOffset], stateRaster.rgba[swPixelOffset + 1], stateRaster.rgba[swPixelOffset + 2]],
    [107, 91, 149]
  );
  assert.deepEqual(
    [obsRaster.rgba[swPixelOffset], obsRaster.rgba[swPixelOffset + 1], obsRaster.rgba[swPixelOffset + 2]],
    [107, 91, 149]
  );
  assert.equal(
    formatCellLayerReadout(cp, 'observation_status', { x: 0, y: 0, index: swIdx }),
    'Insufficient evidence'
  );
});

// 6. Layer selection, value mapping & non-inverted raster placement across all layers
runTest('6. All required layers (A–G) map Stage I/II fields to exact North-up raster positions', () => {
  const cp = makeCheckpointFixture();
  const allLayers: BlackoutGridLayer[] = [
    'b3_burning',
    'b3_affected',
    'b3_previously_affected',
    'b4_new_30m',
    'b4_new_60m',
    'b4_affected_30m',
    'b4_affected_60m',
    'b4_burning_30m',
    'b4_burning_60m',
    'b3_uncertainty',
    'b4_uncertainty_30m',
    'b4_uncertainty_60m',
    'state_classification',
    'observation_status',
  ];

  for (const layer of allLayers) {
    const meta = getBlackoutLayerMetadata(layer);
    assert.equal(meta.id, layer);
    assert.ok(meta.title.length > 0);
    const raster = buildBlackoutRasterBuffer(cp, layer);
    assert.equal(raster.rgba.length, BLACKOUT_CANVAS_TOTAL_CELLS * 4);
  }

  // Verify NW cell (0,63) with burning=0.95 lands at raster row 0, col 0 (NOT row 63!)
  const burnRaster = buildBlackoutRasterBuffer(cp, 'b3_burning');
  const topLeftOffset = (0 * 64 + 0) * 4; // NW (0,63)
  const bottomLeftOffset = (63 * 64 + 0) * 4; // SW (0,0)
  assert.ok(
    burnRaster.rgba[topLeftOffset] > 230,
    `Expected bright ember red at NW top-left pixel, got R=${burnRaster.rgba[topLeftOffset]}`
  );
  assert.ok(
    burnRaster.rgba[bottomLeftOffset] < 40,
    `Expected dark unaffected pixel at SW bottom-left, got R=${burnRaster.rgba[bottomLeftOffset]}`
  );

  // Verify observation status distinguishes reliable (NW), stale/low-conf (NE), inferred (SE), insufficient (SW)
  const obsRaster = buildBlackoutRasterBuffer(cp, 'observation_status');
  const nwOff = (0 * 64 + 0) * 4;
  const neOff = (0 * 64 + 63) * 4;
  const seOff = (63 * 64 + 63) * 4;
  assert.deepEqual([obsRaster.rgba[nwOff], obsRaster.rgba[nwOff + 1], obsRaster.rgba[nwOff + 2]], [45, 158, 104]);
  assert.deepEqual([obsRaster.rgba[neOff], obsRaster.rgba[neOff + 1], obsRaster.rgba[neOff + 2]], [56, 134, 152]);
  assert.deepEqual([obsRaster.rgba[seOff], obsRaster.rgba[seOff + 1], obsRaster.rgba[seOff + 2]], [30, 48, 60]);
});

// 7. Perimeter overlay coordinates
runTest('7. Perimeter overlays resolve B3 current and B4 30m/60m indices to North-up coordinates', () => {
  const cp = makeCheckpointFixture();
  const layout = computeBlackoutCanvasLayout({ width: 512, showRulers: false });

  const allOn = resolvePerimeterOverlays(cp, true);
  assert.deepEqual(
    allOn.b3CurrentBurning.map((c) => [c.x, c.y]),
    [
      [0, 63],
      [31, 31],
    ]
  );
  assert.deepEqual(
    allOn.b4Predicted30m.map((c) => [c.x, c.y]),
    [[0, 0]]
  );
  assert.deepEqual(
    allOn.b4Predicted60m.map((c) => [c.x, c.y]),
    [[63, 0]]
  );

  // Verify NW perimeter cell draws at top row (canvasRow=0) and SE 60m perimeter cell at bottom-right (canvasRow=63)
  assert.equal(gridToCanvasPixelRect(allOn.b3CurrentBurning[0].x, allOn.b3CurrentBurning[0].y, layout).canvasRow, 0);
  assert.equal(gridToCanvasPixelRect(allOn.b4Predicted60m[0].x, allOn.b4Predicted60m[0].y, layout).canvasRow, 63);

  const only60m = resolvePerimeterOverlays(cp, { b4Predicted60m: true });
  assert.equal(only60m.b3CurrentBurning.length, 0);
  assert.equal(only60m.b4Predicted30m.length, 0);
  assert.equal(only60m.b4Predicted60m.length, 1);

  const allOff = resolvePerimeterOverlays(cp, false);
  assert.equal(allOff.b3CurrentBurning.length, 0);
  assert.equal(allOff.b4Predicted30m.length, 0);
  assert.equal(allOff.b4Predicted60m.length, 0);
});

// 8. Wind direction orientation & missing-weather guard
runTest('8. Wind direction converts meteorological wind_from_deg to North-up screen vectors and returns null when missing', () => {
  // From North (0°) -> blows South -> cartesian (0, -1) -> North-up screen (0, +1 down)
  const fromN = resolveBlackoutWindVector(makeCheckpointFixture({ windFromDeg: 0 }));
  assert.ok(fromN);
  assert.ok(Math.abs(fromN.cartesianDx - 0) < 1e-6);
  assert.ok(Math.abs(fromN.cartesianDy - -1) < 1e-6);
  assert.ok(Math.abs(fromN.screenDx - 0) < 1e-6);
  assert.ok(Math.abs(fromN.screenDy - 1) < 1e-6);

  // From South (180°) -> blows North -> cartesian (0, +1) -> North-up screen (0, -1 up)
  const fromS = resolveBlackoutWindVector(makeCheckpointFixture({ windFromDeg: 180 }));
  assert.ok(fromS);
  assert.ok(Math.abs(fromS.cartesianDy - 1) < 1e-6);
  assert.ok(Math.abs(fromS.screenDy - -1) < 1e-6);

  // From West (270°) -> blows East -> cartesian (+1, 0) -> North-up screen (+1, 0 right)
  const fromW = resolveBlackoutWindVector(makeCheckpointFixture({ windFromDeg: 270 }));
  assert.ok(fromW);
  assert.ok(Math.abs(fromW.cartesianDx - 1) < 1e-6);
  assert.ok(Math.abs(fromW.screenDx - 1) < 1e-6);
  assert.ok(Math.abs(fromW.screenDy - 0) < 1e-6);

  // From East (90°) -> blows West -> cartesian (-1, 0) -> North-up screen (-1, 0 left)
  const fromE = resolveBlackoutWindVector(makeCheckpointFixture({ windFromDeg: 90 }));
  assert.ok(fromE);
  assert.ok(Math.abs(fromE.cartesianDx - -1) < 1e-6);
  assert.ok(Math.abs(fromE.screenDx - -1) < 1e-6);

  // Missing wind direction -> MUST return null, never fabricate a vector
  const missingWind = resolveBlackoutWindVector(
    makeCheckpointFixture({
      windFromDeg: null,
      dominantWindBlowVectorCartesian: { dx: 1, dy: 0 }, // even if summary had a fallback, unfused direction returns null
    })
  );
  assert.equal(missingWind, null);
});

// 9. Responsive sizing
runTest('9. Responsive canvas layout adapts cleanly to narrow/wide containers and explicit width/height bounds', () => {
  const narrow = computeBlackoutCanvasLayout({ containerWidth: 320, showRulers: true });
  assert.equal(narrow.canvasWidth, 320);
  assert.equal(narrow.mapSize, 320 - narrow.rulerLeft - narrow.rulerRight);
  assert.ok(narrow.cellPx > 0);

  const wide = computeBlackoutCanvasLayout({ containerWidth: 1400, showRulers: true });
  assert.equal(wide.canvasWidth, 680); // capped cleanly so map stays well-proportioned

  const constrainedHeight = computeBlackoutCanvasLayout({
    width: 600,
    height: 360,
    showRulers: true,
  });
  assert.equal(constrainedHeight.canvasHeight, 360);
  assert.equal(
    constrainedHeight.mapSize,
    360 - constrainedHeight.rulerTop - constrainedHeight.rulerBottom
  );
});

// 10. Component SSR render: single <canvas>, accessible ARIA, legend, and honest missing-wind readout
runTest('10. Component renders single accessible <canvas>, compact legend, and honest wind/missing readouts', () => {
  const cp = makeCheckpointFixture({ windFromDeg: null });
  const htmlContinuous = renderToStaticMarkup(
    React.createElement(BlackoutGridCanvas, {
      width: 520,
      layer: 'b4_new_60m',
      checkpoint: cp,
      selectedCell: { x: 31, y: 31, index: 2015 },
      showPerimeter: true,
      showWind: true,
      showGridLines: true,
    })
  );

  // Exactly 1 <canvas> element (no 4,096 individual cell DOM nodes)
  const canvasMatches = htmlContinuous.match(/<canvas\b/g) ?? [];
  assert.equal(canvasMatches.length, 1);
  assert.ok(htmlContinuous.includes('role="img"'));
  assert.ok(htmlContinuous.includes('tabindex="0"'));
  assert.ok(htmlContinuous.includes('aria-live="polite"'));
  assert.ok(htmlContinuous.includes('B4 Newly Affected Probability (+60 min)'));
  assert.ok(htmlContinuous.includes('Wind vector unavailable'));
  assert.ok(htmlContinuous.includes('Cell C2015'));
  assert.ok(htmlContinuous.includes('(31, 31)'));
  assert.ok(htmlContinuous.includes('B3 current perimeter'));
  assert.ok(htmlContinuous.includes('B4 +60m perimeter'));

  const htmlCategorical = renderToStaticMarkup(
    React.createElement(BlackoutGridCanvas, {
      width: 520,
      layer: 'state_classification',
      checkpoint: cp,
      showPerimeter: false,
      showWind: false,
    })
  );
  assert.ok(htmlCategorical.includes('Active burning'));
  assert.ok(htmlCategorical.includes('Previously affected'));
  assert.ok(htmlCategorical.includes('Unknown / insufficient evidence'));
});

console.log(`\nStage III BlackoutGridCanvas tests: ${passed} passed, ${failed} failed.`);
if (failed > 0) {
  process.exit(1);
}
