import {
  CELL_METERS,
  CellState,
  GRID_SIZE,
  TOTAL_CELLS,
  type GridPoint,
  type SimulationGridData,
  type TerrainPresetId,
  type VegetationType,
} from '../types/fireline.ts';
import { fbm, hash2D, normalizeSeed } from './random.ts';

/**
 * Pluggable interface for future ingestion of real DEM / GeoTIFF elevation,
 * satellite fuel-type rasters, and external terrain datasets.
 */
export interface TerrainDataProvider {
  id: string;
  name: string;
  isRealDataset: boolean;
  loadGrid(presetId: TerrainPresetId, seed?: number): SimulationGridData;
}

export const VEGETATION_META: Record<
  VegetationType,
  {
    label: string;
    flammability: number;
    baseFuel: number;
    burnSteps: number; // steps at 10 min/step
    color: string;
  }
> = {
  pine_forest: {
    label: 'Dense Pine Forest',
    flammability: 0.88,
    baseFuel: 0.92,
    burnSteps: 10, // ~100 min active burn duration
    color: '#1b3d2b',
  },
  chaparral: {
    label: 'Dry Chaparral Scrub',
    flammability: 0.96,
    baseFuel: 0.74,
    burnSteps: 7, // ~70 min active burn duration
    color: '#344726',
  },
  grassland: {
    label: 'Highland Grassland',
    flammability: 0.84,
    baseFuel: 0.48,
    burnSteps: 4, // ~40 min active burn duration
    color: '#4a572c',
  },
  alpine_meadow: {
    label: 'Alpine Meadow',
    flammability: 0.54,
    baseFuel: 0.36,
    burnSteps: 5,
    color: '#2d5239',
  },
  urban_edge: {
    label: 'WUI Settlement Edge',
    flammability: 0.68,
    baseFuel: 0.64,
    burnSteps: 12,
    color: '#4f4a45',
  },
  bare_rock: {
    label: 'Exposed Ridge Rock',
    flammability: 0,
    baseFuel: 0,
    burnSteps: 0,
    color: '#363c39',
  },
  water: {
    label: 'River / Reservoir',
    flammability: 0,
    baseFuel: 0,
    burnSteps: 0,
    color: '#183f4d',
  },
};

export const PRESET_META: Record<
  TerrainPresetId,
  { name: string; description: string; defaultSeed: number; defaultIgnition: GridPoint }
> = {
  cedar_ridge: {
    name: 'Cedar Ridge Watershed',
    description: 'Elevated pine ridges, winding creek barrier, and southeast WUI edge.',
    defaultSeed: 104729,
    defaultIgnition: { x: 18, y: 22 },
  },
  mesa_canyon: {
    name: 'Redrock Mesa Canyon',
    description: 'Steep chaparral canyon channels with exposed alpine rock corridors.',
    defaultSeed: 228941,
    defaultIgnition: { x: 15, y: 38 },
  },
  delta_basin: {
    name: 'Timberline River Basin',
    description: 'Broad grassland valley bisected by twin braided river channels.',
    defaultSeed: 391873,
    defaultIgnition: { x: 24, y: 18 },
  },
};

/**
 * Single source of truth for each terrain preset's primary hybrid operations station.
 * Shared between PRESET_STATIONS (fleet staging/refill) and monitored asset coordinates
 * so asset-station can never drift onto invalid terrain when presets change.
 */
export const PRESET_PRIMARY_STATIONS: Record<
  TerrainPresetId,
  { id: string; name: string; sector: string; position: GridPoint; kind: 'hybrid' }
> = {
  cedar_ridge: {
    id: 'cr_west_ops',
    name: 'Ranger Station 04',
    sector: 'Ranger Station 04',
    position: { x: 27, y: 44 },
    kind: 'hybrid',
  },
  mesa_canyon: {
    id: 'mc_west_ops',
    name: 'Canyon Ranger Station 04',
    sector: 'Ranger Station 04',
    position: { x: 26, y: 43 },
    kind: 'hybrid',
  },
  delta_basin: {
    id: 'db_west_station',
    name: 'West Basin Station',
    sector: 'West Basin Staging',
    position: { x: 22, y: 45 },
    kind: 'hybrid',
  },
};

export interface MonitoredAsset {
  id: string;
  name: string;
  gridCell: GridPoint;
  assetType: string;
  category?: 'settlement' | 'infrastructure' | 'operations' | 'ecological' | 'wildlife';
}

export const PRESET_ECOLOGICAL_RESERVE_POSITIONS: Record<TerrainPresetId, GridPoint> = {
  cedar_ridge: { x: 30, y: 36 },
  mesa_canyon: { x: 22, y: 12 },
  delta_basin: { x: 26, y: 18 },
};

export const MONITORED_ASSETS: MonitoredAsset[] = [
  { id: 'asset-relay', name: 'North Pine Communications Relay', gridCell: { x: 34, y: 14 }, assetType: 'Communications', category: 'infrastructure' },
  { id: 'asset-wui', name: 'Oak Creek WUI Perimeter', gridCell: { x: 49, y: 46 }, assetType: 'Settlement Edge', category: 'settlement' },
  { id: 'asset-substation', name: 'East Basin Power Substation', gridCell: { x: 52, y: 29 }, assetType: 'Grid Infrastructure', category: 'infrastructure' },
  { id: 'asset-station', name: 'Ranger Outpost Station 04', gridCell: { ...PRESET_PRIMARY_STATIONS.cedar_ridge.position }, assetType: 'Operations Base', category: 'operations' },
  { id: 'asset-intake', name: 'Watershed Filtration Intake', gridCell: { x: 40, y: 54 }, assetType: 'Water Utility', category: 'infrastructure' },
  { id: 'asset-ecology-reserve', name: 'Old-Growth Ecological Reserve', gridCell: { ...PRESET_ECOLOGICAL_RESERVE_POSITIONS.cedar_ridge }, assetType: 'Ecological Reserve', category: 'ecological' },
  { id: 'asset-wildlife-corridor', name: 'Sensitive Wildlife Habitat Corridor', gridCell: { x: 19, y: 46 }, assetType: 'Wildlife Habitat', category: 'wildlife' },
];

/**
 * Returns monitored assets with the operations base (`asset-station`) and scenario
 * ecological reserve (`asset-ecology-reserve`) resolved to terrain-valid preset
 * coordinates. All other asset coordinates and IDs are preserved unchanged.
 */
export function getMonitoredAssetsForPreset(
  presetId: TerrainPresetId = 'cedar_ridge'
): MonitoredAsset[] {
  const primary = PRESET_PRIMARY_STATIONS[presetId] ?? PRESET_PRIMARY_STATIONS.cedar_ridge;
  const reservePos =
    PRESET_ECOLOGICAL_RESERVE_POSITIONS[presetId] ?? PRESET_ECOLOGICAL_RESERVE_POSITIONS.cedar_ridge;
  return MONITORED_ASSETS.map((asset) =>
    asset.id === 'asset-station'
      ? {
          ...asset,
          name: presetId === 'cedar_ridge' ? asset.name : primary.name,
          gridCell: { ...primary.position },
        }
      : asset.id === 'asset-ecology-reserve'
        ? {
            ...asset,
            gridCell: { ...reservePos },
          }
        : {
            ...asset,
            gridCell: { ...asset.gridCell },
          }
  );
}

export function idx(x: number, y: number): number {
  return y * GRID_SIZE + x;
}

export function inBounds(x: number, y: number): boolean {
  return x >= 0 && y >= 0 && x < GRID_SIZE && y < GRID_SIZE;
}

function clampGridPoint(pt: GridPoint): GridPoint {
  return {
    x: Math.max(0, Math.min(GRID_SIZE - 1, Math.round(pt.x))),
    y: Math.max(0, Math.min(GRID_SIZE - 1, Math.round(pt.y))),
  };
}

/**
 * Resolves a deterministic in-bounds, non-water (Unburned) ignition cell starting at
 * `requested`. Searches outward by Chebyshev ring across the entire grid when the
 * requested coordinate lands on water, preserving the row-major scan order.
 * Returns null if the grid contains no valid land cell.
 */
function resolveValidIgnitionCell(
  states: number[],
  vegetation: VegetationType[],
  requested: GridPoint
): GridPoint | null {
  const isIgnitableCell = (x: number, y: number): boolean => {
    const i = idx(x, y);
    return states[i] === CellState.Unburned && VEGETATION_META[vegetation[i]].flammability > 0.01;
  };

  const clamped = clampGridPoint(requested);
  if (isIgnitableCell(clamped.x, clamped.y)) {
    return clamped;
  }

  for (let r = 1; r < GRID_SIZE; r++) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) continue;
        const nx = clamped.x + dx;
        const ny = clamped.y + dy;
        if (inBounds(nx, ny) && isIgnitableCell(nx, ny)) {
          return { x: nx, y: ny };
        }
      }
    }
  }

  return null;
}

/**
 * Applies a consistent ignition policy for both initialization and reset:
 * - Resolves `requested` to a deterministic in-bounds, combustible land cell (throws if none exists).
 * - Preserves the default 2-cell horizontal ignition cluster unless `ignitionCluster === false`.
 * - Never duplicates coordinates or ignites water / non-combustible bare-rock cells.
 */
function applyIgnitionPoints(
  states: number[],
  burnTimer: number[],
  lastIgnitionProb: number[],
  vegetation: VegetationType[],
  requested: GridPoint,
  options?: { ignitionCluster?: boolean }
): GridPoint {
  const actualIgn = resolveValidIgnitionCell(states, vegetation, requested);
  if (!actualIgn) {
    throw new Error('Cannot place ignition: grid contains no valid combustible land cells.');
  }

  const ignPoints: GridPoint[] = [actualIgn];
  if (options?.ignitionCluster !== false) {
    const eastX = actualIgn.x + 1;
    if (
      inBounds(eastX, actualIgn.y) &&
      states[idx(eastX, actualIgn.y)] === CellState.Unburned &&
      VEGETATION_META[vegetation[idx(eastX, actualIgn.y)]].flammability > 0.01
    ) {
      ignPoints.push({ x: eastX, y: actualIgn.y });
    }
  }

  for (const pt of ignPoints) {
    const pi = idx(pt.x, pt.y);
    states[pi] = CellState.Burning;
    burnTimer[pi] = VEGETATION_META[vegetation[pi]].burnSteps;
    lastIgnitionProb[pi] = 1;
  }

  return actualIgn;
}

/**
 * Computes terrain slope magnitude (degrees) at a cell via central finite differences
 * over the 100m × 100m cell spacing.
 */
export function getCellSlopeDeg(elevation: number[], x: number, y: number): number {
  const xm = Math.max(0, x - 1);
  const xp = Math.min(GRID_SIZE - 1, x + 1);
  const ym = Math.max(0, y - 1);
  const yp = Math.min(GRID_SIZE - 1, y + 1);

  const dzdx = (elevation[idx(xp, y)] - elevation[idx(xm, y)]) / ((xp - xm || 1) * CELL_METERS);
  const dzdy = (elevation[idx(x, yp)] - elevation[idx(x, ym)]) / ((yp - ym || 1) * CELL_METERS);
  const rad = Math.atan(Math.hypot(dzdx, dzdy));
  return Math.round((rad * 180) / Math.PI * 10) / 10;
}

/**
 * Creates a clean 64×64 spatial grid (4,096 cells, 40.96 km²) with deterministic terrain,
 * fuel biomes, and a single configurable initial ignition point (plus optional cluster).
 * No arbitrary pre-burned scar is injected so reset starts cleanly at T+0 min.
 */
export function initializeGrid(
  presetId: TerrainPresetId = 'cedar_ridge',
  seedOverride?: number,
  ignitionOverride?: GridPoint,
  options?: { ignitionCluster?: boolean }
): SimulationGridData {
  const preset = PRESET_META[presetId];
  const seed = normalizeSeed(seedOverride ?? preset.defaultSeed);
  const ignition = clampGridPoint({
    x: ignitionOverride?.x ?? preset.defaultIgnition.x,
    y: ignitionOverride?.y ?? preset.defaultIgnition.y,
  });

  const states = new Array<number>(TOTAL_CELLS).fill(CellState.Unburned);
  const burnTimer = new Array<number>(TOTAL_CELLS).fill(0);
  const elevation = new Array<number>(TOTAL_CELLS).fill(350);
  const vegetation = new Array<VegetationType>(TOTAL_CELLS).fill('pine_forest');
  const fuelLoad = new Array<number>(TOTAL_CELLS).fill(0.75);
  const moisture = new Array<number>(TOTAL_CELLS).fill(0.28);
  const lastIgnitionProb = new Array<number>(TOTAL_CELLS).fill(0);

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, y);
      const nx = x / GRID_SIZE;
      const ny = y / GRID_SIZE;

      const base = fbm(nx * 3.8, ny * 3.8, seed, 4);
      const detail = fbm(nx * 10.5, ny * 10.5, seed + 511, 2);

      let ridge = 0;
      if (presetId === 'cedar_ridge') {
        ridge = Math.sin(nx * Math.PI * 1.4 - 0.3) * 0.25 + (1 - ny) * 0.15;
      } else if (presetId === 'mesa_canyon') {
        const canyon = Math.abs(ny - 0.5 + Math.sin(nx * 5) * 0.1);
        ridge = Math.min(0.45, canyon * 1.2);
      } else {
        ridge = Math.abs(nx - 0.5) * 0.42;
      }

      const hNorm = Math.max(0, Math.min(1, base * 0.72 + ridge + detail * 0.12 - 0.12));
      const elevMeters = Math.round(180 + hNorm * 1060);
      elevation[i] = elevMeters;

      // Synthetic river/reservoir firebreak geometry (not real hydrological data)
      let isWater = false;
      if (presetId === 'cedar_ridge') {
        const riverX = 41 + Math.sin(y * 0.14) * 5.2 + Math.cos(y * 0.06) * 2.5;
        if (Math.abs(x - riverX) < 1.15 && y > 4 && y < 60) {
          isWater = true;
        }
      } else if (presetId === 'mesa_canyon') {
        const distLake = Math.hypot((x - 42) * 0.9, (y - 24) * 1.3);
        if (distLake < 5.2) isWater = true;
      } else {
        const river1 = 30 + Math.sin(y * 0.11) * 4.5;
        const river2 = 44 - Math.sin(y * 0.09) * 3.8;
        if (Math.abs(x - river1) < 1.05 || Math.abs(x - river2) < 0.95) {
          isWater = true;
        }
      }

      if (isWater) {
        states[i] = CellState.Water;
        vegetation[i] = 'water';
        fuelLoad[i] = 0;
        moisture[i] = 1;
        elevation[i] = Math.min(elevMeters, 240);
        continue;
      }

      // Synthetic WUI settlement-edge geometry in SE quadrant (not real parcel/building data)
      const isWui = x >= 46 && x <= 57 && y >= 43 && y <= 55 && hash2D(x, y, seed + 99) > 0.32;
      if (isWui) {
        vegetation[i] = 'urban_edge';
        fuelLoad[i] = 0.62 + detail * 0.18;
        moisture[i] = 0.25;
        continue;
      }

      // Synthetic vegetation distribution and baseline fuel moisture (not real NDVI/fuel observations)
      const vegNoise = fbm(nx * 5.2, ny * 5.2, seed + 1301, 3);
      let vegType: VegetationType = 'pine_forest';
      if (hNorm > 0.81 && vegNoise > 0.44) {
        vegType = 'bare_rock';
      } else if (hNorm > 0.68) {
        vegType = vegNoise > 0.52 ? 'alpine_meadow' : 'pine_forest';
      } else if (vegNoise > 0.58) {
        vegType = 'pine_forest';
      } else if (vegNoise > 0.38) {
        vegType = 'chaparral';
      } else {
        vegType = 'grassland';
      }

      const meta = VEGETATION_META[vegType];
      vegetation[i] = vegType;
      fuelLoad[i] =
        meta.flammability <= 0.01
          ? 0
          : Math.max(0.05, Math.min(1, meta.baseFuel * (0.78 + detail * 0.44)));
      moisture[i] = Math.max(
        0.08,
        Math.min(
          0.85,
          0.18 +
            (vegType === 'alpine_meadow' ? 0.24 : 0) +
            (vegType === 'pine_forest' ? 0.08 : 0) +
            (1 - hNorm) * 0.08
        )
      );
    }
  }

  // Ensure initial ignition lands on valid non-water land using the shared ignition policy
  const actualIgn = applyIgnitionPoints(
    states,
    burnTimer,
    lastIgnitionProb,
    vegetation,
    ignition,
    options
  );

  return {
    size: GRID_SIZE,
    seed,
    presetId,
    initialIgnition: actualIgn,
    states,
    burnTimer,
    elevation,
    vegetation,
    fuelLoad,
    moisture,
    lastIgnitionProb,
    sourceProvider: {
      id: syntheticTerrainProvider.id,
      name: syntheticTerrainProvider.name,
      isRealDataset: syntheticTerrainProvider.isRealDataset,
    },
  };
}

/**
 * Sets a new initial ignition location on a grid (preserving terrain/elevation/vegetation),
 * clearing any prior burn states back to UNBURNED.
 */
export function resetGridWithIgnition(
  grid: SimulationGridData,
  ignition: GridPoint,
  options?: { ignitionCluster?: boolean }
): SimulationGridData {
  const states: number[] = grid.states.map((s) => (s === CellState.Water ? CellState.Water : CellState.Unburned));
  const burnTimer = new Array<number>(TOTAL_CELLS).fill(0);
  const lastIgnitionProb = new Array<number>(TOTAL_CELLS).fill(0);

  const actualIgn = applyIgnitionPoints(
    states,
    burnTimer,
    lastIgnitionProb,
    grid.vegetation,
    ignition,
    options
  );

  return {
    ...grid,
    initialIgnition: actualIgn,
    states,
    burnTimer,
    lastIgnitionProb,
  };
}

export const syntheticTerrainProvider: TerrainDataProvider = {
  id: 'synthetic_fbm_v1',
  name: 'Procedural Watershed Terrain (Synthetic)',
  isRealDataset: false,
  loadGrid: (presetId, seed) => initializeGrid(presetId, seed),
};

export function generateTerrainGrid(
  presetId: TerrainPresetId = 'cedar_ridge',
  seedOverride?: number
): SimulationGridData {
  return initializeGrid(presetId, seedOverride);
}
