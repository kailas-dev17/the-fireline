import {
  CELL_METERS,
  CellState,
  GRID_SIZE,
  TOTAL_CELLS,
  type EnvironmentalParams,
  type GridPoint,
  type SimulationGridData,
} from '../types/fireline.ts';
import { getWindBlowVector } from '../engine/envParams.ts';
import { getCellSlopeDeg, idx, inBounds } from '../engine/gridInit.ts';
import { NEIGHBORS_8 } from '../engine/propagation.ts';
import { hasUsableHistoricalGrid } from '../engine/provenance.ts';
import type { FeatureVector } from './types.ts';

export interface EngineeredGridFeatures {
  vectors: FeatureVector[]; // length 4,096
  distanceGridM: Float32Array;
  burningNeighborGrid: Uint8Array;
  hasActiveFire: boolean;
  /** True only when a non-empty finite historicalGrid was supplied; false means 0 values are missing-data fallbacks. */
  historicalDataPresent: boolean;
  /** Count of grid cells lacking a finite numeric value in historicalGrid (equals TOTAL_CELLS when absent). */
  historicalMissingOrInvalidCells: number;
}

/**
 * Computes all 11 engineered features for every cell in the 64 × 64 grid (4,096 cells):
 * temperature, humidity, wind speed, wind alignment, vegetation density,
 * vegetation moisture, terrain elevation, terrain slope, distance from active fire,
 * neighbouring burning cells, and optional historical fire occurrence.
 */
export function extractGridFeatures(
  grid: SimulationGridData,
  params: EnvironmentalParams,
  historicalGrid?: number[] | null
): EngineeredGridFeatures {
  const vectors = new Array<FeatureVector>(TOTAL_CELLS);
  const distanceGridM = new Float32Array(TOTAL_CELLS);
  const burningNeighborGrid = new Uint8Array(TOTAL_CELLS);

  const windVec = getWindBlowVector(params.windDirectionDeg);

  // Collect all active burning cell coordinates for exact nearest-fire distance
  const burningPts: GridPoint[] = [];
  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      if (grid.states[idx(x, y)] === CellState.Burning) {
        burningPts.push({ x, y });
      }
    }
  }
  const hasActiveFire = burningPts.length > 0;
  const historicalDataPresent = hasUsableHistoricalGrid(historicalGrid);
  let historicalMissingOrInvalidCells = 0;
  const maxDomainDistM = Math.round(Math.hypot(GRID_SIZE, GRID_SIZE) * CELL_METERS);

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, y);

      // Count active burning cells in 8-neighbor Moore window
      let neighborsBurning = 0;
      for (const n of NEIGHBORS_8) {
        const nx = x + n.dx;
        const ny = y + n.dy;
        if (inBounds(nx, ny) && grid.states[idx(nx, ny)] === CellState.Burning) {
          neighborsBurning++;
        }
      }
      burningNeighborGrid[i] = neighborsBurning;

      // Nearest active fire distance & cosine alignment with wind push vector
      let minDistM = maxDomainDistM;
      let windAlign = 0;
      if (grid.states[i] === CellState.Burning) {
        minDistM = 0;
        windAlign = 1;
      } else if (hasActiveFire) {
        let bestCells = Infinity;
        let bestDot = 0;
        for (const bp of burningPts) {
          const dx = x - bp.x;
          const dy = y - bp.y;
          const d = Math.hypot(dx, dy);
          if (d < bestCells) {
            bestCells = d;
            bestDot = d > 0 ? (dx / d) * windVec.dx + (dy / d) * windVec.dy : 0;
          }
        }
        minDistM = Math.round(bestCells * CELL_METERS);
        windAlign = Math.round(bestDot * 1000) / 1000;
      } else {
        // Without an active fire, orient cells subtly along wind push toward SE corner
        const cx = x - GRID_SIZE / 2;
        const cy = y - GRID_SIZE / 2;
        const len = Math.hypot(cx, cy) || 1;
        windAlign = Math.round(((cx / len) * windVec.dx + (cy / len) * windVec.dy) * 1000) / 1000;
      }
      distanceGridM[i] = minDistM;

      const elevationM = Math.max(0, grid.elevation[i] + params.terrainElevationOffsetM);
      const localTempC = Math.round((params.temperatureC - (elevationM - 400) * 0.0065) * 10) / 10;
      const slopeDeg = getCellSlopeDeg(grid.elevation, x, y) * Math.min(2.5, Math.max(0, params.terrainSlopeFactor));
      const vegDensity = Math.round(grid.fuelLoad[i] * params.vegetationDensity * 1000) / 1000;
      const vegMoisturePct = Math.round(
        (params.vegetationMoisturePct * 0.72 + grid.moisture[i] * 100 * 0.28) * 10
      ) / 10;
      const rawHistoricalOcc = historicalDataPresent ? historicalGrid[i] : undefined;
      const hasFiniteHistoricalCell =
        typeof rawHistoricalOcc === 'number' && Number.isFinite(rawHistoricalOcc);
      if (!hasFiniteHistoricalCell) {
        historicalMissingOrInvalidCells++;
      }
      const historicalOcc = hasFiniteHistoricalCell ? rawHistoricalOcc : 0;

      vectors[i] = {
        temperatureC: localTempC,
        humidityPct: params.humidityPct,
        windSpeedKmh: params.windSpeedKmh,
        windDirectionAlignment: windAlign,
        vegetationDensity: vegDensity,
        vegetationMoisturePct: vegMoisturePct,
        elevationM,
        slopeDeg: Math.round(slopeDeg * 10) / 10,
        distanceToFireM: minDistM,
        neighborBurningCount: neighborsBurning,
        historicalFireOccurrence: Math.round(historicalOcc * 1000) / 1000,
      };
    }
  }

  return {
    vectors,
    distanceGridM,
    burningNeighborGrid,
    hasActiveFire,
    historicalDataPresent,
    historicalMissingOrInvalidCells,
  };
}
