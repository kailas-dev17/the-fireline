import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BLACKOUT_STATE_CLASSIFICATION_CODES,
  type B3HeatmapLayer,
  type BlackoutIntelligenceCheckpointPayload,
  type CartesianQuadrantId,
  type ReconstructedCellState,
} from '../blackout/b34ViewTypes.ts';

export const BLACKOUT_CANVAS_GRID_SIZE = 64;
export const BLACKOUT_CANVAS_TOTAL_CELLS = 4096;
export const BLACKOUT_CANVAS_CELL_METERS = 100;

export type BlackoutGridLayer =
  | 'b3_burning'
  | 'b3_affected'
  | 'b3_previously_affected'
  | 'b4_new_30m'
  | 'b4_new_60m'
  | 'b4_affected_30m'
  | 'b4_affected_60m'
  | 'b4_burning_30m'
  | 'b4_burning_60m'
  | 'b3_uncertainty'
  | 'b4_uncertainty_30m'
  | 'b4_uncertainty_60m'
  | 'state_classification'
  | 'observation_status';

export interface BlackoutSelectedCell {
  x: number;
  y: number;
  index: number;
}

export interface BlackoutPerimeterOverlayOptions {
  b3Current?: boolean;
  b4Predicted30m?: boolean;
  b4Predicted60m?: boolean;
}

export interface BlackoutGridCanvasProps {
  width?: number;
  height?: number;
  layer: BlackoutGridLayer;
  checkpoint: BlackoutIntelligenceCheckpointPayload | null;
  selectedCell?: { x: number; y: number; index?: number } | null;
  onCellSelect?: (cell: BlackoutSelectedCell) => void;
  showPerimeter?: boolean | BlackoutPerimeterOverlayOptions;
  showWind?: boolean;
  showGridLines?: boolean;
  showRulers?: boolean;
  className?: string;
  ariaLabel?: string;
}

export interface BlackoutCanvasLayout {
  canvasWidth: number;
  canvasHeight: number;
  mapOriginX: number;
  mapOriginY: number;
  mapSize: number;
  cellPx: number;
  rulerLeft: number;
  rulerBottom: number;
  rulerTop: number;
  rulerRight: number;
}

export interface BlackoutResolvedWindVector {
  windFromDeg: number;
  blowTowardDeg: number;
  windSpeedMs: number | null;
  /** Unit blow-toward vector in BLACKOUT Cartesian coordinates (+x East, +y North). */
  cartesianDx: number;
  cartesianDy: number;
  /** Unit blow-toward vector in North-up HTML Canvas coordinates (+x East, +y South). */
  screenDx: number;
  screenDy: number;
  confidence: number;
}

export interface BlackoutLayerLegendEntry {
  label: string;
  color: string;
  swatchClass: string;
  hatched?: boolean;
}

export interface BlackoutLayerMetadata {
  id: BlackoutGridLayer;
  title: string;
  subtitle: string;
  kind: 'continuous' | 'categorical';
  gradientClass?: string;
  minLabel?: string;
  midLabel?: string;
  maxLabel?: string;
  entries?: BlackoutLayerLegendEntry[];
}

export interface BlackoutRasterBuffer {
  rgba: Uint8ClampedArray;
  unknownMask: Uint8Array;
  missingMask: Uint8Array;
  unknownCount: number;
  missingCount: number;
  observedMin: number | null;
  observedMax: number | null;
}

export interface BlackoutResolvedPerimeters {
  b3CurrentBurning: BlackoutSelectedCell[];
  b3CurrentAffected: BlackoutSelectedCell[];
  b4Predicted30m: BlackoutSelectedCell[];
  b4Predicted60m: BlackoutSelectedCell[];
}

// ---------------------------------------------------------------------------
// North-Up Cartesian Coordinate Math (+x East, +y North, index = y * 64 + x)
// ---------------------------------------------------------------------------

export function isValidBlackoutGridCoord(x: number, y: number): boolean {
  return (
    Number.isInteger(x) &&
    Number.isInteger(y) &&
    x >= 0 &&
    x < BLACKOUT_CANVAS_GRID_SIZE &&
    y >= 0 &&
    y < BLACKOUT_CANVAS_GRID_SIZE
  );
}

export function gridToCellIndex(x: number, y: number): number {
  if (!isValidBlackoutGridCoord(x, y)) {
    throw new RangeError(
      `Invalid BLACKOUT grid coordinates (x=${x}, y=${y}). Expected integers in [0, 63].`
    );
  }
  return y * BLACKOUT_CANVAS_GRID_SIZE + x;
}

export function cellIndexToGrid(index: number): BlackoutSelectedCell | null {
  if (!Number.isInteger(index) || index < 0 || index >= BLACKOUT_CANVAS_TOTAL_CELLS) {
    return null;
  }
  const y = Math.floor(index / BLACKOUT_CANVAS_GRID_SIZE);
  const x = index % BLACKOUT_CANVAS_GRID_SIZE;
  return { x, y, index };
}

/** Critical North-Up mapping: y=63 (North) -> canvasRow=0 (top); y=0 (South) -> canvasRow=63 (bottom). */
export function gridYToCanvasRow(y: number): number {
  return BLACKOUT_CANVAS_GRID_SIZE - 1 - y;
}

export function canvasRowToGridY(canvasRow: number): number {
  return BLACKOUT_CANVAS_GRID_SIZE - 1 - canvasRow;
}

export function getCartesianQuadrant(x: number, y: number): CartesianQuadrantId {
  const isNorth = y >= 32;
  const isEast = x >= 32;
  if (isNorth && !isEast) return 'NW';
  if (isNorth && isEast) return 'NE';
  if (!isNorth && !isEast) return 'SW';
  return 'SE';
}

export function computeBlackoutCanvasLayout(options: {
  containerWidth?: number;
  width?: number;
  height?: number;
  showRulers: boolean;
}): BlackoutCanvasLayout {
  const rulerLeft = options.showRulers ? 34 : 0;
  const rulerBottom = options.showRulers ? 28 : 0;
  const rulerTop = options.showRulers ? 18 : 0;
  const rulerRight = options.showRulers ? 18 : 0;

  const fallbackW =
    typeof options.containerWidth === 'number' && options.containerWidth > 0
      ? Math.max(240, Math.min(options.containerWidth, 680))
      : 540;

  const targetW =
    typeof options.width === 'number' && Number.isFinite(options.width) && options.width > 0
      ? Math.max(200, Math.floor(options.width))
      : Math.floor(fallbackW);

  const availW = Math.max(128, targetW - rulerLeft - rulerRight);

  let mapSize = availW;
  if (typeof options.height === 'number' && Number.isFinite(options.height) && options.height > 0) {
    const targetH = Math.max(200, Math.floor(options.height));
    const availH = Math.max(128, targetH - rulerTop - rulerBottom);
    mapSize = Math.min(availW, availH);
  }

  const canvasWidth = mapSize + rulerLeft + rulerRight;
  const canvasHeight = mapSize + rulerTop + rulerBottom;

  return {
    canvasWidth,
    canvasHeight,
    mapOriginX: rulerLeft,
    mapOriginY: rulerTop,
    mapSize,
    cellPx: mapSize / BLACKOUT_CANVAS_GRID_SIZE,
    rulerLeft,
    rulerBottom,
    rulerTop,
    rulerRight,
  };
}

export function gridToCanvasPixelRect(
  x: number,
  y: number,
  layout: BlackoutCanvasLayout
): {
  left: number;
  top: number;
  size: number;
  centerX: number;
  centerY: number;
  canvasRow: number;
} {
  const canvasRow = gridYToCanvasRow(y);
  const left = layout.mapOriginX + x * layout.cellPx;
  const top = layout.mapOriginY + canvasRow * layout.cellPx;
  return {
    left,
    top,
    size: layout.cellPx,
    centerX: left + layout.cellPx * 0.5,
    centerY: top + layout.cellPx * 0.5,
    canvasRow,
  };
}

export function screenPointToBlackoutCell(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number },
  layout: BlackoutCanvasLayout
): BlackoutSelectedCell | null {
  if (
    !Number.isFinite(clientX) ||
    !Number.isFinite(clientY) ||
    rect.width <= 0 ||
    rect.height <= 0 ||
    layout.mapSize <= 0
  ) {
    return null;
  }

  const scaleX = layout.canvasWidth / rect.width;
  const scaleY = layout.canvasHeight / rect.height;
  const canvasX = (clientX - rect.left) * scaleX;
  const canvasY = (clientY - rect.top) * scaleY;

  const relX = canvasX - layout.mapOriginX;
  const relY = canvasY - layout.mapOriginY;

  if (relX < 0 || relY < 0 || relX >= layout.mapSize || relY >= layout.mapSize) {
    return null;
  }

  const col = Math.min(
    BLACKOUT_CANVAS_GRID_SIZE - 1,
    Math.floor((relX / layout.mapSize) * BLACKOUT_CANVAS_GRID_SIZE)
  );
  const canvasRow = Math.min(
    BLACKOUT_CANVAS_GRID_SIZE - 1,
    Math.floor((relY / layout.mapSize) * BLACKOUT_CANVAS_GRID_SIZE)
  );

  const x = col;
  const y = canvasRowToGridY(canvasRow);
  return {
    x,
    y,
    index: y * BLACKOUT_CANVAS_GRID_SIZE + x,
  };
}

// ---------------------------------------------------------------------------
// Layer Metadata & Color Scales (Scientific / Color-Blind Aware)
// ---------------------------------------------------------------------------

type RGB = [number, number, number];

const MISSING_CELL_RGB: RGB = [46, 52, 64];
const UNKNOWN_STATE_RGB: RGB = [107, 91, 149];

const STATE_CLASS_PALETTE: Record<number, RGB> = {
  0: [19, 33, 27], // unaffected
  1: [230, 78, 54], // active_burning
  2: [118, 96, 76], // previously_affected
  3: UNKNOWN_STATE_RGB, // unknown_insufficient_evidence
};

const OBS_STATUS_PALETTE: Record<'reliable' | 'low_conf' | 'inferred' | 'insufficient', RGB> = {
  reliable: [45, 158, 104], // directly observed (reliable)
  low_conf: [56, 134, 152], // directly observed (stale / low confidence)
  inferred: [30, 48, 60], // spatially inferred (unobserved)
  insufficient: UNKNOWN_STATE_RGB, // insufficient evidence
};

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function sampleStops(tRaw: number, stops: ReadonlyArray<[number, RGB]>): RGB {
  const t = Math.max(0, Math.min(1, tRaw));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (t <= t1 || i === stops.length - 2) {
      const span = t1 - t0 || 1;
      const k = Math.max(0, Math.min(1, (t - t0) / span));
      return [
        Math.round(lerp(c0[0], c1[0], k)),
        Math.round(lerp(c0[1], c1[1], k)),
        Math.round(lerp(c0[2], c1[2], k)),
      ];
    }
  }
  return stops[stops.length - 1][1];
}

const BURNING_STOPS: ReadonlyArray<[number, RGB]> = [
  [0.0, [14, 22, 19]],
  [0.2, [84, 34, 26]],
  [0.55, [214, 72, 48]],
  [0.85, [242, 146, 54]],
  [1.0, [254, 220, 118]],
];

const AFFECTED_STOPS: ReadonlyArray<[number, RGB]> = [
  [0.0, [14, 22, 19]],
  [0.25, [76, 46, 36]],
  [0.6, [178, 92, 52]],
  [1.0, [238, 174, 82]],
];

const NEW_AFFECTED_STOPS: ReadonlyArray<[number, RGB]> = [
  [0.0, [13, 22, 24]],
  [0.25, [24, 78, 108]],
  [0.6, [18, 162, 214]],
  [0.88, [120, 222, 196]],
  [1.0, [250, 214, 88]],
];

const UNCERTAINTY_STOPS: ReadonlyArray<[number, RGB]> = [
  [0.0, [14, 24, 22]],
  [0.3, [46, 56, 98]],
  [0.65, [128, 86, 192]],
  [1.0, [235, 184, 84]],
];

const BURNING_GRADIENT_CLASS =
  'bg-[linear-gradient(90deg,#0e1613_0%,#54221a_20%,#d64830_55%,#f29236_85%,#fedc76_100%)]';
const AFFECTED_GRADIENT_CLASS =
  'bg-[linear-gradient(90deg,#0e1613_0%,#4c2e24_25%,#b25c34_60%,#eeae52_100%)]';
const NEW_AFFECTED_GRADIENT_CLASS =
  'bg-[linear-gradient(90deg,#0d1618_0%,#184e6c_25%,#12a2d6_60%,#78dec4_88%,#fad658_100%)]';
const UNCERTAINTY_GRADIENT_CLASS =
  'bg-[linear-gradient(90deg,#0e1816_0%,#2e3862_30%,#8056c0_65%,#ebb854_100%)]';

export function getBlackoutLayerMetadata(layer: BlackoutGridLayer): BlackoutLayerMetadata {
  switch (layer) {
    case 'b3_burning':
      return {
        id: layer,
        title: 'B3 Active Burning Probability',
        subtitle: 'CAL01-calibrated current active fire probability at cutoff',
        kind: 'continuous',
        gradientClass: BURNING_GRADIENT_CLASS,
        minLabel: '0%',
        midLabel: '50%',
        maxLabel: '100%',
      };
    case 'b3_affected':
      return {
        id: layer,
        title: 'B3 Cumulative Affected Probability',
        subtitle: 'CAL01-calibrated probability cell is burning or burned at cutoff',
        kind: 'continuous',
        gradientClass: AFFECTED_GRADIENT_CLASS,
        minLabel: '0%',
        midLabel: '50%',
        maxLabel: '100%',
      };
    case 'b3_previously_affected':
      return {
        id: layer,
        title: 'B3 Previously Affected Probability',
        subtitle: 'Reconstructed burned-out interior probability (affected minus burning)',
        kind: 'continuous',
        gradientClass: AFFECTED_GRADIENT_CLASS,
        minLabel: '0%',
        midLabel: '50%',
        maxLabel: '100%',
      };
    case 'b4_new_30m':
      return {
        id: layer,
        title: 'B4 Newly Affected Probability (+30 min)',
        subtitle: 'Probability currently unaffected cell ignites within 30 minutes',
        kind: 'continuous',
        gradientClass: NEW_AFFECTED_GRADIENT_CLASS,
        minLabel: '0%',
        midLabel: '50%',
        maxLabel: '100%',
      };
    case 'b4_new_60m':
      return {
        id: layer,
        title: 'B4 Newly Affected Probability (+60 min)',
        subtitle: 'Probability currently unaffected cell ignites within 60 minutes',
        kind: 'continuous',
        gradientClass: NEW_AFFECTED_GRADIENT_CLASS,
        minLabel: '0%',
        midLabel: '50%',
        maxLabel: '100%',
      };
    case 'b4_affected_30m':
      return {
        id: layer,
        title: 'B4 Expected Cumulative Affected (+30 min)',
        subtitle: 'Forecast probability cell is affected by cutoff + 30 minutes',
        kind: 'continuous',
        gradientClass: AFFECTED_GRADIENT_CLASS,
        minLabel: '0%',
        midLabel: '50%',
        maxLabel: '100%',
      };
    case 'b4_affected_60m':
      return {
        id: layer,
        title: 'B4 Expected Cumulative Affected (+60 min)',
        subtitle: 'Forecast probability cell is affected by cutoff + 60 minutes',
        kind: 'continuous',
        gradientClass: AFFECTED_GRADIENT_CLASS,
        minLabel: '0%',
        midLabel: '50%',
        maxLabel: '100%',
      };
    case 'b4_burning_30m':
      return {
        id: layer,
        title: 'B4 Predicted Active Burning (+30 min)',
        subtitle: 'Forecast probability cell is actively burning at cutoff + 30 minutes',
        kind: 'continuous',
        gradientClass: BURNING_GRADIENT_CLASS,
        minLabel: '0%',
        midLabel: '50%',
        maxLabel: '100%',
      };
    case 'b4_burning_60m':
      return {
        id: layer,
        title: 'B4 Predicted Active Burning (+60 min)',
        subtitle: 'Forecast probability cell is actively burning at cutoff + 60 minutes',
        kind: 'continuous',
        gradientClass: BURNING_GRADIENT_CLASS,
        minLabel: '0%',
        midLabel: '50%',
        maxLabel: '100%',
      };
    case 'b3_uncertainty':
      return {
        id: layer,
        title: 'B3 Reconstruction Uncertainty',
        subtitle: 'Current-state epistemic and observation uncertainty at cutoff',
        kind: 'continuous',
        gradientClass: UNCERTAINTY_GRADIENT_CLASS,
        minLabel: '0.00',
        midLabel: '0.50',
        maxLabel: '1.00',
      };
    case 'b4_uncertainty_30m':
      return {
        id: layer,
        title: 'B4 Forecast Uncertainty (+30 min)',
        subtitle: 'Spread forecast uncertainty at 30-minute horizon',
        kind: 'continuous',
        gradientClass: UNCERTAINTY_GRADIENT_CLASS,
        minLabel: '0.00',
        midLabel: '0.50',
        maxLabel: '1.00',
      };
    case 'b4_uncertainty_60m':
      return {
        id: layer,
        title: 'B4 Forecast Uncertainty (+60 min)',
        subtitle: 'Spread forecast uncertainty at 60-minute horizon',
        kind: 'continuous',
        gradientClass: UNCERTAINTY_GRADIENT_CLASS,
        minLabel: '0.00',
        midLabel: '0.50',
        maxLabel: '1.00',
      };
    case 'state_classification':
      return {
        id: layer,
        title: 'B3 Reconstructed Fire State',
        subtitle: 'Discrete cell classification from B3 calibrated thresholds',
        kind: 'categorical',
        entries: [
          { label: 'Active burning', color: '#e64e36', swatchClass: 'bg-[#e64e36]' },
          { label: 'Previously affected', color: '#76604c', swatchClass: 'bg-[#76604c]' },
          { label: 'Unaffected', color: '#13211b', swatchClass: 'bg-[#13211b]' },
          {
            label: 'Unknown / insufficient evidence',
            color: '#6b5b95',
            swatchClass: 'bg-[#6b5b95]',
            hatched: true,
          },
        ],
      };
    case 'observation_status':
      return {
        id: layer,
        title: 'Observation Coverage & Evidence',
        subtitle: 'Direct sensor coverage vs spatial inference and insufficient evidence',
        kind: 'categorical',
        entries: [
          { label: 'Directly observed (reliable)', color: '#2d9e68', swatchClass: 'bg-[#2d9e68]' },
          {
            label: 'Directly observed (stale / low conf)',
            color: '#388698',
            swatchClass: 'bg-[#388698]',
          },
          { label: 'Spatially inferred', color: '#1e303c', swatchClass: 'bg-[#1e303c]' },
          {
            label: 'Insufficient evidence',
            color: '#6b5b95',
            swatchClass: 'bg-[#6b5b95]',
            hatched: true,
          },
        ],
      };
  }
}

export function getContinuousHeatmapForLayer(
  checkpoint: BlackoutIntelligenceCheckpointPayload,
  layer: BlackoutGridLayer
): B3HeatmapLayer | null {
  switch (layer) {
    case 'b3_burning':
      return checkpoint.b3.visualization.burningProbabilityHeatmap;
    case 'b3_affected':
      return checkpoint.b3.visualization.affectedProbabilityHeatmap;
    case 'b3_previously_affected':
      return checkpoint.b3.previouslyAffectedHeatmap;
    case 'b4_new_30m':
      return checkpoint.b4.visualization.newlyAffected30mHeatmap;
    case 'b4_new_60m':
      return checkpoint.b4.visualization.newlyAffected60mHeatmap;
    case 'b4_affected_30m':
      return checkpoint.b4.visualization.expectedAffected30mHeatmap;
    case 'b4_affected_60m':
      return checkpoint.b4.visualization.expectedAffected60mHeatmap;
    case 'b4_burning_30m':
      return checkpoint.b4.visualization.burning30mHeatmap;
    case 'b4_burning_60m':
      return checkpoint.b4.visualization.burning60mHeatmap;
    case 'b3_uncertainty':
      return checkpoint.b3.visualization.uncertaintyHeatmap;
    case 'b4_uncertainty_30m':
      return checkpoint.b4.visualization.uncertainty30mHeatmap;
    case 'b4_uncertainty_60m':
      return checkpoint.b4.visualization.uncertainty60mHeatmap;
    case 'state_classification':
    case 'observation_status':
      return null;
  }
}

export function mapContinuousLayerValueToRgb(layer: BlackoutGridLayer, value: number): RGB {
  if (!Number.isFinite(value)) return MISSING_CELL_RGB;
  switch (layer) {
    case 'b3_burning':
    case 'b4_burning_30m':
    case 'b4_burning_60m':
      return sampleStops(value, BURNING_STOPS);
    case 'b3_affected':
    case 'b3_previously_affected':
    case 'b4_affected_30m':
    case 'b4_affected_60m':
      return sampleStops(value, AFFECTED_STOPS);
    case 'b4_new_30m':
    case 'b4_new_60m':
      return sampleStops(value, NEW_AFFECTED_STOPS);
    case 'b3_uncertainty':
    case 'b4_uncertainty_30m':
    case 'b4_uncertainty_60m':
      return sampleStops(value, UNCERTAINTY_STOPS);
    default:
      return MISSING_CELL_RGB;
  }
}

/**
 * Builds the 64x64 RGBA pixel buffer already oriented NORTH-UP:
 *   cell (x, y) with index = y * 64 + x is written to raster row (63 - y), column x.
 *
 * Unknown/insufficient-evidence cells and missing/non-finite values are tracked explicitly
 * so missing data is never silently coerced to zero.
 */
export function buildBlackoutRasterBuffer(
  checkpoint: BlackoutIntelligenceCheckpointPayload,
  layer: BlackoutGridLayer
): BlackoutRasterBuffer {
  const rgba = new Uint8ClampedArray(BLACKOUT_CANVAS_TOTAL_CELLS * 4);
  const unknownMask = new Uint8Array(BLACKOUT_CANVAS_TOTAL_CELLS);
  const missingMask = new Uint8Array(BLACKOUT_CANVAS_TOTAL_CELLS);

  const stateGrid = checkpoint.b3.stateClassificationGrid;
  const obsCodes = checkpoint.b3.visualization.observedVsInferredMap.codes;
  const unknownCode = BLACKOUT_STATE_CLASSIFICATION_CODES.unknown_insufficient_evidence;
  const heatmap = getContinuousHeatmapForLayer(checkpoint, layer);

  let unknownCount = 0;
  let missingCount = 0;
  let observedMin = Infinity;
  let observedMax = -Infinity;

  for (let y = 0; y < BLACKOUT_CANVAS_GRID_SIZE; y++) {
    const canvasRow = gridYToCanvasRow(y);
    for (let x = 0; x < BLACKOUT_CANVAS_GRID_SIZE; x++) {
      const cellIndex = y * BLACKOUT_CANVAS_GRID_SIZE + x;
      const stateCode = stateGrid[cellIndex];
      const isUnknownState = stateCode === unknownCode;

      let rgb: RGB = MISSING_CELL_RGB;
      let isMissing = false;

      if (layer === 'state_classification') {
        if (typeof stateCode === 'number' && stateCode in STATE_CLASS_PALETTE) {
          rgb = STATE_CLASS_PALETTE[stateCode];
        } else {
          isMissing = true;
          rgb = MISSING_CELL_RGB;
        }
      } else if (layer === 'observation_status') {
        const obsCode = obsCodes[cellIndex];
        if (isUnknownState) {
          rgb = OBS_STATUS_PALETTE.insufficient;
        } else if (obsCode === 2) {
          rgb = OBS_STATUS_PALETTE.reliable;
        } else if (obsCode === 1) {
          rgb = OBS_STATUS_PALETTE.low_conf;
        } else if (obsCode === 0) {
          rgb = OBS_STATUS_PALETTE.inferred;
        } else {
          isMissing = true;
          rgb = MISSING_CELL_RGB;
        }
      } else {
        const rawVal = heatmap?.values[cellIndex];
        if (typeof rawVal === 'number' && Number.isFinite(rawVal)) {
          if (rawVal < observedMin) observedMin = rawVal;
          if (rawVal > observedMax) observedMax = rawVal;
          rgb = mapContinuousLayerValueToRgb(layer, rawVal);
        } else {
          isMissing = true;
          rgb = MISSING_CELL_RGB;
        }
      }

      if (isUnknownState) {
        unknownMask[cellIndex] = 1;
        unknownCount++;
      }
      if (isMissing) {
        missingMask[cellIndex] = 1;
        missingCount++;
      }

      const pixelOffset = (canvasRow * BLACKOUT_CANVAS_GRID_SIZE + x) * 4;
      rgba[pixelOffset] = rgb[0];
      rgba[pixelOffset + 1] = rgb[1];
      rgba[pixelOffset + 2] = rgb[2];
      rgba[pixelOffset + 3] = 255;
    }
  }

  return {
    rgba,
    unknownMask,
    missingMask,
    unknownCount,
    missingCount,
    observedMin: Number.isFinite(observedMin) ? observedMin : null,
    observedMax: Number.isFinite(observedMax) ? observedMax : null,
  };
}

// ---------------------------------------------------------------------------
// Overlays: Perimeter Resolution & Cartesian Wind Vector Conversion
// ---------------------------------------------------------------------------

export function normalizePerimeterOptions(
  showPerimeter: boolean | BlackoutPerimeterOverlayOptions | undefined
): Required<BlackoutPerimeterOverlayOptions> {
  if (typeof showPerimeter === 'boolean') {
    return {
      b3Current: showPerimeter,
      b4Predicted30m: showPerimeter,
      b4Predicted60m: showPerimeter,
    };
  }
  if (showPerimeter && typeof showPerimeter === 'object') {
    return {
      b3Current: Boolean(showPerimeter.b3Current),
      b4Predicted30m: Boolean(showPerimeter.b4Predicted30m),
      b4Predicted60m: Boolean(showPerimeter.b4Predicted60m),
    };
  }
  return {
    b3Current: false,
    b4Predicted30m: false,
    b4Predicted60m: false,
  };
}

function indicesToCells(indices: readonly number[] | undefined): BlackoutSelectedCell[] {
  if (!indices || indices.length === 0) return [];
  const out: BlackoutSelectedCell[] = [];
  for (let i = 0; i < indices.length; i++) {
    const pt = cellIndexToGrid(indices[i]);
    if (pt) out.push(pt);
  }
  return out;
}

export function resolvePerimeterOverlays(
  checkpoint: BlackoutIntelligenceCheckpointPayload,
  showPerimeter: boolean | BlackoutPerimeterOverlayOptions | undefined
): BlackoutResolvedPerimeters {
  const opts = normalizePerimeterOptions(showPerimeter);
  return {
    b3CurrentBurning: opts.b3Current
      ? indicesToCells(checkpoint.b3.visualization.perimeter.activeBurningPerimeterIndices)
      : [],
    b3CurrentAffected: opts.b3Current
      ? indicesToCells(checkpoint.b3.visualization.perimeter.affectedPerimeterIndices)
      : [],
    b4Predicted30m: opts.b4Predicted30m
      ? indicesToCells(
          checkpoint.b4.visualization.predictedPerimeter30m.predictedAffectedPerimeterIndices
        )
      : [],
    b4Predicted60m: opts.b4Predicted60m
      ? indicesToCells(
          checkpoint.b4.visualization.predictedPerimeter60m.predictedAffectedPerimeterIndices
        )
      : [],
  };
}

/**
 * Resolves the meteorological wind blow-toward vector strictly from actual fused
 * weather evidence at the checkpoint.
 *
 * Returns null whenever wind direction is missing or not fused — never fabricates a vector.
 *
 * BLACKOUT Cartesian convention:
 *   windFromDeg = 0° (from N) -> blows South -> cartesian (0, -1) -> North-up screen (0, +1)
 *   windFromDeg = 90° (from E) -> blows West -> cartesian (-1, 0) -> North-up screen (-1, 0)
 *   windFromDeg = 180° (from S) -> blows North -> cartesian (0, +1) -> North-up screen (0, -1)
 *   windFromDeg = 270° (from W) -> blows East -> cartesian (+1, 0) -> North-up screen (+1, 0)
 */
export function resolveBlackoutWindVector(
  checkpoint: BlackoutIntelligenceCheckpointPayload
): BlackoutResolvedWindVector | null {
  const windDir = checkpoint.weatherAtCutoff?.windDirection;
  if (!windDir || windDir.evidenceState !== 'fused' || windDir.fusedValue === null) {
    return null;
  }
  if (!Number.isFinite(windDir.fusedValue)) {
    return null;
  }

  const windFromDeg = ((windDir.fusedValue % 360) + 360) % 360;
  const blowTowardDeg = (windFromDeg + 180) % 360;

  let cartesianDx: number;
  let cartesianDy: number;

  const summaryVec = checkpoint.b4.summary.dominantWindBlowVectorCartesian;
  if (
    summaryVec &&
    Number.isFinite(summaryVec.dx) &&
    Number.isFinite(summaryVec.dy) &&
    Math.hypot(summaryVec.dx, summaryVec.dy) > 1e-6
  ) {
    const mag = Math.hypot(summaryVec.dx, summaryVec.dy);
    cartesianDx = summaryVec.dx / mag;
    cartesianDy = summaryVec.dy / mag;
  } else {
    const toRad = (blowTowardDeg * Math.PI) / 180;
    cartesianDx = Math.sin(toRad);
    cartesianDy = Math.cos(toRad);
  }

  const windSpd = checkpoint.weatherAtCutoff?.windSpeed;
  const windSpeedMs =
    windSpd &&
    windSpd.evidenceState === 'fused' &&
    windSpd.fusedValue !== null &&
    Number.isFinite(windSpd.fusedValue)
      ? windSpd.fusedValue
      : null;

  return {
    windFromDeg,
    blowTowardDeg,
    windSpeedMs,
    cartesianDx,
    cartesianDy,
    screenDx: cartesianDx,
    screenDy: -cartesianDy, // Canvas Y increases southward; BLACKOUT Y increases northward
    confidence: windDir.confidence,
  };
}

export function formatCompassCardinal(deg: number): string {
  const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  const normalized = ((deg % 360) + 360) % 360;
  return dirs[Math.round(normalized / 45) % 8];
}

export function formatCellLayerReadout(
  checkpoint: BlackoutIntelligenceCheckpointPayload,
  layer: BlackoutGridLayer,
  cell: BlackoutSelectedCell
): string {
  const stateCode = checkpoint.b3.stateClassificationGrid[cell.index];
  const stateName: ReconstructedCellState | undefined =
    checkpoint.b3.stateClassificationLegend[stateCode];

  if (layer === 'state_classification') {
    if (!stateName) return 'No data';
    return stateName.replace(/_/g, ' ');
  }

  if (layer === 'observation_status') {
    if (stateCode === BLACKOUT_STATE_CLASSIFICATION_CODES.unknown_insufficient_evidence) {
      return 'Insufficient evidence';
    }
    const obsCode = checkpoint.b3.visualization.observedVsInferredMap.codes[cell.index];
    if (obsCode === 2) return 'Directly observed (reliable)';
    if (obsCode === 1) return 'Directly observed (stale / low conf)';
    if (obsCode === 0) return 'Spatially inferred';
    return 'No data';
  }

  const heatmap = getContinuousHeatmapForLayer(checkpoint, layer);
  const val = heatmap?.values[cell.index];
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    return 'No data';
  }
  const suffix =
    stateCode === BLACKOUT_STATE_CLASSIFICATION_CODES.unknown_insufficient_evidence
      ? ' (insufficient evidence)'
      : '';
  if (layer === 'b3_uncertainty' || layer === 'b4_uncertainty_30m' || layer === 'b4_uncertainty_60m') {
    return `${val.toFixed(3)}${suffix}`;
  }
  return `${(val * 100).toFixed(1)}%${suffix}`;
}

// ---------------------------------------------------------------------------
// Component Implementation
// ---------------------------------------------------------------------------

export function BlackoutGridCanvas({
  width,
  height,
  layer,
  checkpoint,
  selectedCell = null,
  onCellSelect,
  showPerimeter = true,
  showWind = true,
  showGridLines = true,
  showRulers = true,
  className = '',
  ariaLabel,
}: BlackoutGridCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const [measuredWidth, setMeasuredWidth] = useState<number>(540);
  const [hoverCell, setHoverCell] = useState<BlackoutSelectedCell | null>(null);

  // Responsive container observation when explicit width is not fixed
  useEffect(() => {
    if (typeof width === 'number' && width > 0) return;
    const node = containerRef.current;
    if (!node) return;

    const updateSize = () => {
      const next = Math.floor(node.clientWidth);
      if (next > 0) setMeasuredWidth(next);
    };
    updateSize();

    if (typeof ResizeObserver !== 'undefined') {
      const observer = new ResizeObserver(() => updateSize());
      observer.observe(node);
      return () => observer.disconnect();
    }
    window.addEventListener('resize', updateSize);
    return () => window.removeEventListener('resize', updateSize);
  }, [width]);

  const layout = useMemo(
    () =>
      computeBlackoutCanvasLayout({
        containerWidth: measuredWidth,
        width,
        height,
        showRulers,
      }),
    [measuredWidth, width, height, showRulers]
  );

  const layerMeta = useMemo(() => getBlackoutLayerMetadata(layer), [layer]);

  const raster = useMemo(() => {
    if (!checkpoint) return null;
    return buildBlackoutRasterBuffer(checkpoint, layer);
  }, [checkpoint, layer]);

  const perimeters = useMemo(() => {
    if (!checkpoint) return null;
    return resolvePerimeterOverlays(checkpoint, showPerimeter);
  }, [checkpoint, showPerimeter]);

  const windVector = useMemo(() => {
    if (!checkpoint || !showWind) return null;
    return resolveBlackoutWindVector(checkpoint);
  }, [checkpoint, showWind]);

  const normalizedSelectedCell = useMemo<BlackoutSelectedCell | null>(() => {
    if (!selectedCell || !isValidBlackoutGridCoord(selectedCell.x, selectedCell.y)) {
      return null;
    }
    return {
      x: selectedCell.x,
      y: selectedCell.y,
      index: gridToCellIndex(selectedCell.x, selectedCell.y),
    };
  }, [selectedCell]);

  // Step 1: Write crisp 64×64 North-up raster to offscreen buffer only when checkpoint/layer changes
  useEffect(() => {
    if (!raster) return;
    if (!offscreenRef.current) {
      const off = document.createElement('canvas');
      off.width = BLACKOUT_CANVAS_GRID_SIZE;
      off.height = BLACKOUT_CANVAS_GRID_SIZE;
      offscreenRef.current = off;
    }
    const offCtx = offscreenRef.current.getContext('2d');
    if (!offCtx) return;

    const imgData = offCtx.createImageData(BLACKOUT_CANVAS_GRID_SIZE, BLACKOUT_CANVAS_GRID_SIZE);
    imgData.data.set(raster.rgba);
    offCtx.putImageData(imgData, 0, 0);
  }, [raster]);

  // Step 2: Composite main canvas (raster + hatch + grid lines + perimeters + wind + selection + rulers)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(layout.canvasWidth * dpr);
    canvas.height = Math.round(layout.canvasHeight * dpr);
    canvas.style.width = `${layout.canvasWidth}px`;
    canvas.style.height = `${layout.canvasHeight}px`;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#090e0c';
    ctx.fillRect(0, 0, layout.canvasWidth, layout.canvasHeight);

    const { mapOriginX: ox, mapOriginY: oy, mapSize, cellPx } = layout;

    ctx.save();
    ctx.beginPath();
    ctx.rect(ox, oy, mapSize, mapSize);
    ctx.clip();

    if (checkpoint && raster && offscreenRef.current) {
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(offscreenRef.current, ox, oy, mapSize, mapSize);

      // Diagonal hatch overlay on unknown/insufficient-evidence and missing cells (non-hue-only cue)
      if (raster.unknownCount > 0 || raster.missingCount > 0) {
        ctx.save();
        ctx.strokeStyle = 'rgba(230, 236, 232, 0.36)';
        ctx.lineWidth = Math.max(0.75, cellPx * 0.12);
        ctx.beginPath();
        for (let i = 0; i < BLACKOUT_CANVAS_TOTAL_CELLS; i++) {
          if (raster.unknownMask[i] === 0 && raster.missingMask[i] === 0) continue;
          const x = i % BLACKOUT_CANVAS_GRID_SIZE;
          const y = Math.floor(i / BLACKOUT_CANVAS_GRID_SIZE);
          const r = gridToCanvasPixelRect(x, y, layout);
          ctx.moveTo(r.left + 0.5, r.top + r.size - 0.5);
          ctx.lineTo(r.left + r.size - 0.5, r.top + 0.5);
        }
        ctx.stroke();
        ctx.restore();
      }
    } else {
      ctx.fillStyle = '#0f1613';
      ctx.fillRect(ox, oy, mapSize, mapSize);
      ctx.fillStyle = '#687c71';
      ctx.font = '500 12px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('No checkpoint data loaded', ox + mapSize / 2, oy + mapSize / 2);
    }

    // Optional sector grid lines (8-cell intervals + Cartesian quadrant dividers at 32)
    if (showGridLines) {
      ctx.save();
      for (let k = 8; k < BLACKOUT_CANVAS_GRID_SIZE; k += 8) {
        const isQuadrantDivider = k === 32;
        ctx.strokeStyle = isQuadrantDivider
          ? 'rgba(230, 236, 232, 0.24)'
          : 'rgba(230, 236, 232, 0.11)';
        ctx.lineWidth = isQuadrantDivider ? 1 : 0.75;

        const px = ox + k * cellPx;
        ctx.beginPath();
        ctx.moveTo(px, oy);
        ctx.lineTo(px, oy + mapSize);
        ctx.stroke();

        const py = oy + k * cellPx;
        ctx.beginPath();
        ctx.moveTo(ox, py);
        ctx.lineTo(ox + mapSize, py);
        ctx.stroke();
      }
      ctx.restore();
    }

    // Optional perimeter overlays (drawn in exact North-up Cartesian coordinates)
    if (perimeters) {
      const strokePerimeterCells = (
        cells: BlackoutSelectedCell[],
        strokeStyle: string,
        lineWidth: number,
        inset: number
      ) => {
        if (cells.length === 0) return;
        ctx.save();
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = lineWidth;
        for (let i = 0; i < cells.length; i++) {
          const r = gridToCanvasPixelRect(cells[i].x, cells[i].y, layout);
          ctx.strokeRect(
            r.left + inset,
            r.top + inset,
            Math.max(1, r.size - inset * 2),
            Math.max(1, r.size - inset * 2)
          );
        }
        ctx.restore();
      };

      // Draw 60m first, then 30m, then current B3 perimeter on top for crisp visual hierarchy
      strokePerimeterCells(perimeters.b4Predicted60m, 'rgba(56, 189, 248, 0.85)', 1.25, 0.5);
      strokePerimeterCells(perimeters.b4Predicted30m, 'rgba(245, 158, 11, 0.88)', 1.25, 0.75);
      strokePerimeterCells(perimeters.b3CurrentAffected, 'rgba(230, 165, 92, 0.55)', 1.0, 0.5);
      strokePerimeterCells(perimeters.b3CurrentBurning, 'rgba(255, 228, 148, 0.96)', 1.4, 0.5);
    }

    // Optional wind vector field (strictly when real fused weather direction exists)
    if (showWind && windVector) {
      const speedRef = windVector.windSpeedMs ?? 5;
      const len = Math.max(9, Math.min(20, 7 + speedRef * 0.9));
      const headLen = 4.5;
      const angle = Math.atan2(windVector.screenDy, windVector.screenDx);

      ctx.save();
      ctx.strokeStyle = 'rgba(230, 236, 232, 0.48)';
      ctx.fillStyle = 'rgba(230, 236, 232, 0.48)';
      ctx.lineWidth = 1.2;

      const step = 12;
      for (let gy = 6; gy < BLACKOUT_CANVAS_GRID_SIZE; gy += step) {
        for (let gx = 6; gx < BLACKOUT_CANVAS_GRID_SIZE; gx += step) {
          const r = gridToCanvasPixelRect(gx, gy, layout);
          const sx = r.centerX - windVector.screenDx * (len * 0.45);
          const sy = r.centerY - windVector.screenDy * (len * 0.45);
          const ex = r.centerX + windVector.screenDx * (len * 0.55);
          const ey = r.centerY + windVector.screenDy * (len * 0.55);

          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(ex, ey);
          ctx.stroke();

          ctx.beginPath();
          ctx.moveTo(ex, ey);
          ctx.lineTo(
            ex - Math.cos(angle - 0.55) * headLen,
            ey - Math.sin(angle - 0.55) * headLen
          );
          ctx.lineTo(
            ex - Math.cos(angle + 0.55) * headLen,
            ey - Math.sin(angle + 0.55) * headLen
          );
          ctx.closePath();
          ctx.fill();
        }
      }
      ctx.restore();
    }

    // Hover outline
    if (hoverCell) {
      const hr = gridToCanvasPixelRect(hoverCell.x, hoverCell.y, layout);
      ctx.save();
      ctx.strokeStyle = 'rgba(230, 236, 232, 0.65)';
      ctx.lineWidth = 1;
      ctx.strokeRect(hr.left + 0.5, hr.top + 0.5, Math.max(1, hr.size - 1), Math.max(1, hr.size - 1));
      ctx.restore();
    }

    // Selected cell highlight (high-contrast double frame)
    if (normalizedSelectedCell) {
      const sr = gridToCanvasPixelRect(normalizedSelectedCell.x, normalizedSelectedCell.y, layout);
      ctx.save();
      ctx.strokeStyle = '#090e0c';
      ctx.lineWidth = 3;
      ctx.strokeRect(sr.left - 0.5, sr.top - 0.5, sr.size + 1, sr.size + 1);
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(sr.left, sr.top, sr.size, sr.size);
      ctx.restore();
    }

    ctx.restore();

    // Crisp outer map border
    ctx.strokeStyle = '#2e4238';
    ctx.lineWidth = 1;
    ctx.strokeRect(ox + 0.5, oy + 0.5, mapSize - 1, mapSize - 1);

    // North-up metric rulers and cardinal labels
    if (showRulers) {
      ctx.save();
      ctx.fillStyle = '#687c71';
      ctx.font = '500 9.5px "IBM Plex Mono", monospace';

      // Bottom X-axis ruler (West 0.0 km -> East 6.4 km)
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (let gx = 0; gx <= BLACKOUT_CANVAS_GRID_SIZE; gx += 16) {
        const px = ox + gx * cellPx;
        ctx.fillText(`${(gx * 0.1).toFixed(1)}`, px, oy + mapSize + 6);
      }

      // Left Y-axis ruler (South 0.0 km at bottom -> North 6.4 km at top)
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let gy = 0; gy <= BLACKOUT_CANVAS_GRID_SIZE; gy += 16) {
        const py = oy + (BLACKOUT_CANVAS_GRID_SIZE - gy) * cellPx;
        ctx.fillText(`${(gy * 0.1).toFixed(1)}`, ox - 6, py);
      }

      // Cardinal direction labels
      ctx.fillStyle = '#98aba0';
      ctx.font = '600 9.5px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('N', ox + mapSize / 2, oy / 2);
      ctx.fillText('S', ox + mapSize / 2, oy + mapSize + layout.rulerBottom - 6);
      ctx.fillText('E', ox + mapSize + layout.rulerRight / 2, oy + mapSize / 2);
      ctx.fillText('W', 8, oy + mapSize / 2);

      ctx.restore();
    }
  }, [
    checkpoint,
    raster,
    perimeters,
    windVector,
    showWind,
    showGridLines,
    showRulers,
    hoverCell,
    normalizedSelectedCell,
    layout,
  ]);

  const handlePointerToCell = (e: React.MouseEvent<HTMLCanvasElement>): BlackoutSelectedCell | null => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    return screenPointToBlackoutCell(e.clientX, e.clientY, rect, layout);
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!checkpoint) return;
    const cell = handlePointerToCell(e);
    if (!cell) return;
    onCellSelect?.(cell);
  };

  const handleCanvasMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!checkpoint) return;
    const cell = handlePointerToCell(e);
    setHoverCell((prev) => {
      if (prev?.index === cell?.index) return prev;
      return cell;
    });
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLCanvasElement>) => {
    if (!checkpoint || !onCellSelect) return;
    const cur = normalizedSelectedCell ?? { x: 31, y: 31, index: gridToCellIndex(31, 31) };
    let nextX = cur.x;
    let nextY = cur.y;

    switch (e.key) {
      case 'ArrowUp':
        nextY = Math.min(BLACKOUT_CANVAS_GRID_SIZE - 1, cur.y + 1); // North (+y)
        break;
      case 'ArrowDown':
        nextY = Math.max(0, cur.y - 1); // South (-y)
        break;
      case 'ArrowRight':
        nextX = Math.min(BLACKOUT_CANVAS_GRID_SIZE - 1, cur.x + 1); // East (+x)
        break;
      case 'ArrowLeft':
        nextX = Math.max(0, cur.x - 1); // West (-x)
        break;
      case 'Home':
        nextX = 0;
        break;
      case 'End':
        nextX = BLACKOUT_CANVAS_GRID_SIZE - 1;
        break;
      default:
        return;
    }

    e.preventDefault();
    onCellSelect({
      x: nextX,
      y: nextY,
      index: gridToCellIndex(nextX, nextY),
    });
  };

  const activeInspectCell = hoverCell ?? normalizedSelectedCell;
  const perimeterOpts = normalizePerimeterOptions(showPerimeter);
  const anyPerimeterEnabled =
    perimeterOpts.b3Current || perimeterOpts.b4Predicted30m || perimeterOpts.b4Predicted60m;

  const computedAriaLabel =
    ariaLabel ??
    `BLACKOUT North-up 64 by 64 Cartesian wildfire grid showing ${layerMeta.title}${
      checkpoint ? ` for ${checkpoint.scenarioId} at step ${checkpoint.cutoffStep}` : ''
    }. Use click or arrow keys to select a cell.`;

  return (
    <div ref={containerRef} className={`w-full ${className}`.trim()}>
      {/* Compact Layer Header */}
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
        <div className="min-w-0">
          <div className="text-xs font-semibold text-[#e6ece8]">{layerMeta.title}</div>
          <div className="text-[11px] text-[#98aba0]">{layerMeta.subtitle}</div>
        </div>
        <div className="flex items-center gap-2 font-mono text-[10px] text-[#98aba0] tabular-nums">
          <span>North-Up (+x E, +y N)</span>
          <span aria-hidden="true">·</span>
          <span>64×64 (6.4 km)</span>
        </div>
      </div>

      {/* Main Canvas Stage */}
      <div className="flex justify-center border border-[#213029] bg-[#090e0c] p-2">
        <canvas
          ref={canvasRef}
          role="img"
          tabIndex={0}
          aria-label={computedAriaLabel}
          className="block cursor-crosshair focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#42b87e]"
          onClick={handleCanvasClick}
          onMouseMove={handleCanvasMove}
          onMouseLeave={() => setHoverCell(null)}
          onKeyDown={handleKeyDown}
        />
      </div>

      {/* Compact Layer Legend & Overlay Key */}
      <div className="mt-2 border border-[#213029] bg-[#0f1613] px-3 py-2">
        {layerMeta.kind === 'continuous' ? (
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex min-w-[180px] flex-1 items-center gap-2">
              <span className="font-mono text-[10px] text-[#98aba0] tabular-nums">
                {layerMeta.minLabel}
              </span>
              <div
                className={`h-2.5 flex-1 border border-[#213029] ${layerMeta.gradientClass ?? ''}`}
                aria-hidden="true"
              />
              <span className="font-mono text-[10px] text-[#98aba0] tabular-nums">
                {layerMeta.maxLabel}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-3 font-mono text-[10px] text-[#98aba0] tabular-nums">
              {raster && raster.observedMin !== null && raster.observedMax !== null && (
                <span>
                  Range {raster.observedMin.toFixed(2)}–{raster.observedMax.toFixed(2)}
                </span>
              )}
              {raster && raster.unknownCount > 0 && (
                <span className="inline-flex items-center gap-1.5">
                  <svg
                    className="h-2.5 w-2.5 shrink-0 border border-[#e6ece8]/40 bg-[#6b5b95]"
                    viewBox="0 0 10 10"
                    aria-hidden="true"
                  >
                    <path d="M0 10L10 0M-2 4L4 -2M6 12L12 6" stroke="rgba(230,236,232,0.65)" strokeWidth="1.2" />
                  </svg>
                  <span>Insufficient evidence ({raster.unknownCount})</span>
                </span>
              )}
              {raster && raster.missingCount > 0 && (
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="inline-block h-2.5 w-2.5 border border-[#e6ece8]/40 bg-[#2e3440]"
                    aria-hidden="true"
                  />
                  <span>No data ({raster.missingCount})</span>
                </span>
              )}
            </div>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11px] text-[#e6ece8]">
            {(layerMeta.entries ?? []).map((entry) => (
              <span key={entry.label} className="inline-flex items-center gap-1.5">
                {entry.hatched ? (
                  <svg
                    className={`h-2.5 w-2.5 shrink-0 border border-[#e6ece8]/35 ${entry.swatchClass}`}
                    viewBox="0 0 10 10"
                    aria-hidden="true"
                  >
                    <path d="M0 10L10 0M-2 4L4 -2M6 12L12 6" stroke="rgba(230,236,232,0.65)" strokeWidth="1.2" />
                  </svg>
                ) : (
                  <span
                    className={`inline-block h-2.5 w-2.5 shrink-0 border border-[#e6ece8]/30 ${entry.swatchClass}`}
                    aria-hidden="true"
                  />
                )}
                <span className="text-[#c8d4cd]">{entry.label}</span>
              </span>
            ))}
          </div>
        )}

        {/* Active Overlays & Wind Status */}
        {(anyPerimeterEnabled || showWind) && (
          <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-[#1c2822] pt-1.5 font-mono text-[10px] text-[#98aba0] tabular-nums">
            {perimeterOpts.b3Current && (
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2 w-2 border border-[#ffe494]" aria-hidden="true" />
                <span>B3 current perimeter</span>
              </span>
            )}
            {perimeterOpts.b4Predicted30m && (
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2 w-2 border border-[#f59e0b]" aria-hidden="true" />
                <span>B4 +30m perimeter</span>
              </span>
            )}
            {perimeterOpts.b4Predicted60m && (
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2 w-2 border border-[#38bdf8]" aria-hidden="true" />
                <span>B4 +60m perimeter</span>
              </span>
            )}
            {showWind && (
              <span>
                {windVector
                  ? `Wind: ${
                      windVector.windSpeedMs !== null
                        ? `${windVector.windSpeedMs.toFixed(1)} m/s `
                        : ''
                    }from ${Math.round(windVector.windFromDeg)}° → ${formatCompassCardinal(
                      windVector.blowTowardDeg
                    )}`
                  : 'Wind vector unavailable (no fused direction at cutoff)'}
              </span>
            )}
          </div>
        )}
      </div>

      {/* Live Hover / Selected Cell Coordinate Readout */}
      <div
        aria-live="polite"
        className="mt-1.5 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#98aba0] tabular-nums"
      >
        {checkpoint && activeInspectCell ? (
          <>
            <span>
              Cell C{activeInspectCell.index} · ({activeInspectCell.x}, {activeInspectCell.y}) ·{' '}
              {getCartesianQuadrant(activeInspectCell.x, activeInspectCell.y)} ·{' '}
              {(activeInspectCell.x * 0.1).toFixed(1)}E, {(activeInspectCell.y * 0.1).toFixed(1)}N km
            </span>
            <span className="text-[#e6ece8]">
              {formatCellLayerReadout(checkpoint, layer, activeInspectCell)}
            </span>
          </>
        ) : (
          <>
            <span>Click or focus and use arrow keys to inspect any cell</span>
            <span>index = y × 64 + x</span>
          </>
        )}
      </div>
    </div>
  );
}
