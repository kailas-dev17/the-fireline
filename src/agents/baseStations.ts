import {
  CellState,
  GRID_SIZE,
  type BaseOrigin,
  type FirefightingUnit,
  type GridPoint,
  type SimulationGridData,
  type TerrainPresetId,
  type UnitType,
} from '../types/fireline.ts';
import { PRESET_PRIMARY_STATIONS, getCellSlopeDeg, idx, inBounds } from '../engine/gridInit.ts';
import { findPathAStar, getCellTraversalCost, isAerialUnit } from './pathfinding.ts';

export type StationKind = 'ground' | 'aerial' | 'hybrid';

export interface BaseStation {
  id: string;
  name: string;
  sector: string;
  position: GridPoint;
  kind: StationKind;
}

export interface PresetUnitPlacement {
  position: GridPoint;
  baseStationId: string;
}

/**
 * Curated staging and refill stations per terrain preset.
 * Ground/hybrid coordinates sit on dry, unburned, passable terrain with full
 * road/crew clearance (slope <= 20° on default seeds).
 * Aerial staging pads sit on gentle dry terrain suitable for rotary/fixed-wing ops.
 */
export const PRESET_STATIONS: Record<TerrainPresetId, BaseStation[]> = {
  cedar_ridge: [
    { ...PRESET_PRIMARY_STATIONS.cedar_ridge, position: { ...PRESET_PRIMARY_STATIONS.cedar_ridge.position } },
    {
      id: 'cr_east_wui',
      name: 'SE Creek WUI Station',
      sector: 'SE Creek WUI Edge',
      position: { x: 48, y: 47 },
      kind: 'ground',
    },
    {
      id: 'cr_ne_airstrip',
      name: 'NE Ridge Airstrip',
      sector: 'NE Ridge Watershed',
      position: { x: 51, y: 13 },
      kind: 'aerial',
    },
  ],
  mesa_canyon: [
    { ...PRESET_PRIMARY_STATIONS.mesa_canyon, position: { ...PRESET_PRIMARY_STATIONS.mesa_canyon.position } },
    {
      id: 'mc_east_wui',
      name: 'SE Mesa Outpost',
      sector: 'SE Creek WUI Edge',
      position: { x: 48, y: 47 },
      kind: 'ground',
    },
    {
      id: 'mc_ne_airstrip',
      name: 'NE Meadow Helipad',
      sector: 'NE Ridge Watershed',
      position: { x: 50, y: 12 },
      kind: 'aerial',
    },
  ],
  delta_basin: [
    { ...PRESET_PRIMARY_STATIONS.delta_basin, position: { ...PRESET_PRIMARY_STATIONS.delta_basin.position } },
    {
      id: 'db_center_outpost',
      name: 'Mid-River Outpost',
      sector: 'Central Island Outpost',
      position: { x: 35, y: 38 },
      kind: 'ground',
    },
    {
      id: 'db_east_wui',
      name: 'East WUI Station',
      sector: 'East Basin WUI Edge',
      position: { x: 51, y: 49 },
      kind: 'ground',
    },
    {
      id: 'db_ne_airstrip',
      name: 'NE Basin Airstrip',
      sector: 'NE Basin Airfield',
      position: { x: 50, y: 12 },
      kind: 'aerial',
    },
  ],
};

/**
 * Default unit start coordinates and assigned station IDs per terrain preset.
 * In delta_basin, twin braided rivers partition the grid into three disconnected
 * islands (West, Center, East); every ground unit deploys and stages on its own
 * reachable land island.
 */
export const PRESET_UNIT_PLACEMENTS: Record<TerrainPresetId, Record<string, PresetUnitPlacement>> = {
  cedar_ridge: {
    'UNIT-E12': { position: { x: 26, y: 40 }, baseStationId: 'cr_west_ops' },
    'UNIT-HS04': { position: { x: 14, y: 31 }, baseStationId: 'cr_west_ops' },
    'UNIT-HT07': { position: { x: 30, y: 42 }, baseStationId: 'cr_west_ops' },
    'UNIT-AT02': { position: { x: 51, y: 13 }, baseStationId: 'cr_ne_airstrip' },
    'UNIT-E19': { position: { x: 48, y: 47 }, baseStationId: 'cr_east_wui' },
    'UNIT-DR01': { position: { x: 25, y: 18 }, baseStationId: 'cr_west_ops' },
    'UNIT-HS09': { position: { x: 44, y: 38 }, baseStationId: 'cr_east_wui' },
    'UNIT-E05': { position: { x: 26, y: 45 }, baseStationId: 'cr_west_ops' },
  },
  mesa_canyon: {
    'UNIT-E12': { position: { x: 26, y: 40 }, baseStationId: 'mc_west_ops' },
    'UNIT-HS04': { position: { x: 14, y: 31 }, baseStationId: 'mc_west_ops' },
    'UNIT-HT07': { position: { x: 30, y: 42 }, baseStationId: 'mc_west_ops' },
    'UNIT-AT02': { position: { x: 50, y: 12 }, baseStationId: 'mc_ne_airstrip' },
    'UNIT-E19': { position: { x: 48, y: 47 }, baseStationId: 'mc_east_wui' },
    'UNIT-DR01': { position: { x: 25, y: 18 }, baseStationId: 'mc_west_ops' },
    'UNIT-HS09': { position: { x: 35, y: 38 }, baseStationId: 'mc_east_wui' },
    'UNIT-E05': { position: { x: 26, y: 45 }, baseStationId: 'mc_west_ops' },
  },
  delta_basin: {
    'UNIT-E12': { position: { x: 20, y: 40 }, baseStationId: 'db_west_station' },
    'UNIT-HS04': { position: { x: 14, y: 31 }, baseStationId: 'db_west_station' },
    'UNIT-HT07': { position: { x: 24, y: 41 }, baseStationId: 'db_west_station' },
    'UNIT-AT02': { position: { x: 50, y: 12 }, baseStationId: 'db_ne_airstrip' },
    'UNIT-E19': { position: { x: 51, y: 49 }, baseStationId: 'db_east_wui' },
    'UNIT-DR01': { position: { x: 20, y: 20 }, baseStationId: 'db_west_station' },
    'UNIT-HS09': { position: { x: 35, y: 38 }, baseStationId: 'db_center_outpost' },
    'UNIT-E05': { position: { x: 21, y: 44 }, baseStationId: 'db_west_station' },
  },
};

const DIRS_8: [number, number][] = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
  [1, 1],
  [1, -1],
  [-1, 1],
  [-1, -1],
];

const MAX_AERIAL_STAGING_SLOPE_DEG = 25;

export function getPresetStationById(presetId: TerrainPresetId, stationId: string): BaseStation | undefined {
  return PRESET_STATIONS[presetId].find((s) => s.id === stationId);
}

export function getPresetUnitDefaultBase(presetId: TerrainPresetId, unitId: string): BaseStation | null {
  const placement = PRESET_UNIT_PLACEMENTS[presetId]?.[unitId];
  if (!placement) return null;
  return getPresetStationById(presetId, placement.baseStationId) ?? null;
}

export function getPresetUnitPlacement(
  presetId: TerrainPresetId,
  unitId: string
): { position: GridPoint; basePosition: GridPoint; baseSector: string; baseStationId: string } | null {
  const placement = PRESET_UNIT_PLACEMENTS[presetId]?.[unitId];
  if (!placement) return null;
  const station = getPresetStationById(presetId, placement.baseStationId);
  if (!station) return null;
  return {
    position: { ...placement.position },
    basePosition: { ...station.position },
    baseSector: station.sector,
    baseStationId: station.id,
  };
}

function samePoint(a: GridPoint, b: GridPoint): boolean {
  return Math.round(a.x) === Math.round(b.x) && Math.round(a.y) === Math.round(b.y);
}

/**
 * Returns true only when explicit unit metadata identifies the base as operator-created.
 * Never infers base ownership from coordinates alone.
 */
export function isCustomBaseOrigin(origin?: BaseOrigin): boolean {
  return origin === 'custom';
}

/**
 * Explicitly assigns an operator-created custom base to a unit, clearing any
 * preset station link so preset switches preserve it while valid and reachable.
 */
export function assignUnitCustomBase(
  unit: FirefightingUnit,
  position: GridPoint,
  sector: string
): FirefightingUnit {
  const cleanSector = sector.trim().slice(0, 60) || 'Custom Operator Base';
  return {
    ...unit,
    basePosition: {
      x: Math.max(0, Math.min(GRID_SIZE - 1, Math.round(position.x))),
      y: Math.max(0, Math.min(GRID_SIZE - 1, Math.round(position.y))),
    },
    baseSector: cleanSector,
    baseOrigin: 'custom',
    baseStationId: null,
  };
}

/**
 * @deprecated Coordinate-only lookup cannot distinguish operator custom bases from
 * predefined stations. Kept for external reference only; internal logic uses `baseOrigin`.
 */
export function isPresetDefaultBaseCoordinate(unitId: string, pos: GridPoint): boolean {
  const presets = Object.keys(PRESET_STATIONS) as TerrainPresetId[];
  for (const preset of presets) {
    const def = getPresetUnitDefaultBase(preset, unitId);
    if (def && samePoint(def.position, pos)) return true;
    for (const s of PRESET_STATIONS[preset]) {
      if (samePoint(s.position, pos)) return true;
    }
  }
  // Historical pre-preset-aware default bases
  if (samePoint(pos, { x: 27, y: 44 }) || samePoint(pos, { x: 48, y: 47 }) || samePoint(pos, { x: 50, y: 12 })) {
    return true;
  }
  return false;
}

export function isStationCompatibleWithUnit(station: BaseStation, unitType: UnitType): boolean {
  if (isAerialUnit(unitType)) {
    return station.kind === 'aerial' || station.kind === 'hybrid';
  }
  return station.kind === 'ground' || station.kind === 'hybrid';
}

/**
 * Strictly validates whether a grid cell is a legal staging/refill base for `unitType`.
 * Never bypasses terrain constraints:
 * - Water and active burning cells are invalid for ALL unit types.
 * - Ground units must satisfy their exact `getCellTraversalCost` rules
 *   (engines: not bare_rock and slope <= 34°; hotshots: slope <= 48°).
 * - Aerial staging pads additionally reject extreme cliff slopes (> 25°) when
 *   `strictAerialSlope` is enabled (used when selecting stations/fallbacks).
 */
export function isTerrainValidForBase(
  grid: SimulationGridData,
  unitType: UnitType,
  point: GridPoint,
  options?: { strictAerialSlope?: boolean }
): boolean {
  const x = Math.round(point.x);
  const y = Math.round(point.y);
  if (!inBounds(x, y)) return false;

  const i = idx(x, y);
  const st = grid.states[i];
  if (st === CellState.Water || st === CellState.Burning) {
    return false;
  }

  if (isAerialUnit(unitType)) {
    if (options?.strictAerialSlope) {
      const slopeDeg = getCellSlopeDeg(grid.elevation, x, y);
      if (grid.vegetation[i] === 'bare_rock' || slopeDeg > MAX_AERIAL_STAGING_SLOPE_DEG) {
        return false;
      }
    }
    return true;
  }

  return Number.isFinite(getCellTraversalCost(grid, unitType, x, y, false, { x, y }));
}

export interface ReachabilityResult {
  reachable: boolean;
  path: GridPoint[];
  atBase: boolean;
  reason?: 'invalid_terrain' | 'unreachable_path';
}

/**
 * Checks strict terrain validity of `basePos` AND real A* reachability from `fromPos`.
 * Does NOT allow A* goal fallback snapping to mask an invalid/water/steep base.
 */
export function checkBaseReachability(
  grid: SimulationGridData,
  unitType: UnitType,
  fromPos: GridPoint,
  basePos: GridPoint,
  options?: { strictAerialSlope?: boolean }
): ReachabilityResult {
  if (!isTerrainValidForBase(grid, unitType, basePos, options)) {
    return { reachable: false, path: [], atBase: false, reason: 'invalid_terrain' };
  }

  const dist = Math.hypot(fromPos.x - basePos.x, fromPos.y - basePos.y);
  if (samePoint(fromPos, basePos) || (isAerialUnit(unitType) && dist <= 2.0)) {
    return { reachable: true, path: [], atBase: true };
  }

  // Ground unit adjacent to a valid base: verify it is actually adjacent without jumping water
  if (dist <= 2.0 && !isAerialUnit(unitType)) {
    const stepPath = findPathAStar(grid, unitType, fromPos, basePos, { allowGoalFallback: false });
    if (stepPath.length > 0) {
      return { reachable: true, path: stepPath, atBase: true };
    }
    // Unit sitting at base cell already returned above; if fromPos itself is passable and
    // dist <= sqrt(2), treat as adjacent staging arrival.
    const fromValid = Number.isFinite(
      getCellTraversalCost(grid, unitType, Math.round(fromPos.x), Math.round(fromPos.y), false, fromPos)
    );
    if (fromValid && dist <= Math.SQRT2 + 0.05) {
      return { reachable: true, path: [], atBase: true };
    }
  }

  const path = findPathAStar(grid, unitType, fromPos, basePos, { allowGoalFallback: false });
  if (path.length === 0) {
    return { reachable: false, path: [], atBase: false, reason: 'unreachable_path' };
  }
  return { reachable: true, path, atBase: false };
}

/**
 * Flood-fills from `fromPos` respecting exact movement constraints to locate the
 * closest dry, unburned, terrain-valid emergency staging cell in the same connected component.
 */
function findNearestConnectedStagingCell(
  grid: SimulationGridData,
  unitType: UnitType,
  fromPos: GridPoint
): GridPoint | null {
  const sx = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(fromPos.x)));
  const sy = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(fromPos.y)));

  const aerial = isAerialUnit(unitType);
  const visited = new Uint8Array(GRID_SIZE * GRID_SIZE);
  const queue: number[] = [idx(sx, sy)];
  visited[idx(sx, sy)] = 1;

  let head = 0;
  let fallbackValid: GridPoint | null = null;

  while (head < queue.length) {
    const cur = queue[head++];
    const cx = cur % GRID_SIZE;
    const cy = Math.floor(cur / GRID_SIZE);
    const pt = { x: cx, y: cy };

    if (isTerrainValidForBase(grid, unitType, pt, { strictAerialSlope: aerial })) {
      const slopeDeg = getCellSlopeDeg(grid.elevation, cx, cy);
      if (!fallbackValid) fallbackValid = pt;
      // Prefer gentler staging slopes (<= 22°) when scanning connected component
      if (slopeDeg <= 22 && grid.vegetation[cur] !== 'bare_rock') {
        return pt;
      }
    }

    for (const [dx, dy] of DIRS_8) {
      const nx = cx + dx;
      const ny = cy + dy;
      if (!inBounds(nx, ny)) continue;
      const ni = idx(nx, ny);
      if (visited[ni]) continue;

      if (!aerial) {
        const mult = getCellTraversalCost(grid, unitType, nx, ny, false, { x: -1, y: -1 });
        if (!Number.isFinite(mult)) continue;
      }
      visited[ni] = 1;
      queue.push(ni);
    }
  }

  return fallbackValid;
}

export interface ResolvedBaseResult {
  position: GridPoint;
  sector: string;
  path: GridPoint[];
  source: 'preferred' | 'preset_station' | 'emergency_connected';
  baseOrigin: BaseOrigin;
  stationId: string | null;
}

/**
 * Resolves a terrain-valid, A*-reachable refill/staging base for a unit.
 * Order of preference:
 *  1. `preferredBase` (if provided, terrain-valid, and reachable from `fromPos`)
 *  2. Compatible curated stations in `PRESET_STATIONS[presetId]`, ordered by distance
 *  3. Any terrain-valid station in `PRESET_STATIONS[presetId]` (fallback for aerial/hybrid)
 *  4. Nearest dry, unburned, connected emergency staging cell via BFS
 * Returns null only if no valid reachable staging location exists at all.
 */
export function findNearestValidReachableBase(
  grid: SimulationGridData,
  unitType: UnitType,
  fromPos: GridPoint,
  presetId: TerrainPresetId = grid.presetId,
  preferredBase?: GridPoint,
  preferredSector?: string,
  preferredMeta?: { origin?: BaseOrigin; stationId?: string | null }
): ResolvedBaseResult | null {
  const strictAerial = isAerialUnit(unitType);

  if (preferredBase) {
    const check = checkBaseReachability(grid, unitType, fromPos, preferredBase, {
      strictAerialSlope: false,
    });
    if (check.reachable) {
      const origin: BaseOrigin =
        preferredMeta?.origin === 'preset' && !preferredMeta.stationId
          ? 'legacy_unknown'
          : preferredMeta?.origin ?? 'legacy_unknown';
      return {
        position: { x: Math.round(preferredBase.x), y: Math.round(preferredBase.y) },
        sector: preferredSector ?? 'Configured Base',
        path: check.path,
        source: 'preferred',
        baseOrigin: origin,
        stationId: origin === 'preset' ? preferredMeta?.stationId ?? null : null,
      };
    }
  }

  const stations = PRESET_STATIONS[presetId] ?? [];
  const compatible = stations
    .filter((s) => isStationCompatibleWithUnit(s, unitType))
    .slice()
    .sort(
      (a, b) =>
        Math.hypot(a.position.x - fromPos.x, a.position.y - fromPos.y) -
        Math.hypot(b.position.x - fromPos.x, b.position.y - fromPos.y)
    );

  for (const st of compatible) {
    const check = checkBaseReachability(grid, unitType, fromPos, st.position, {
      strictAerialSlope: strictAerial,
    });
    if (check.reachable) {
      return {
        position: { ...st.position },
        sector: st.sector,
        path: check.path,
        source: 'preset_station',
        baseOrigin: 'preset',
        stationId: st.id,
      };
    }
  }

  // If no compatible curated station passed strict aerial slope on a custom seed, relax slope once
  if (strictAerial) {
    for (const st of stations) {
      const check = checkBaseReachability(grid, unitType, fromPos, st.position, {
        strictAerialSlope: false,
      });
      if (check.reachable) {
        return {
          position: { ...st.position },
          sector: st.sector,
          path: check.path,
          source: 'preset_station',
          baseOrigin: 'preset',
          stationId: st.id,
        };
      }
    }
  }

  // Last resort: check any remaining preset station for ground units (e.g. if an aerial pad is flat & on their island)
  if (!strictAerial) {
    const remaining = stations
      .filter((s) => !isStationCompatibleWithUnit(s, unitType))
      .slice()
      .sort(
        (a, b) =>
          Math.hypot(a.position.x - fromPos.x, a.position.y - fromPos.y) -
          Math.hypot(b.position.x - fromPos.x, b.position.y - fromPos.y)
      );
    for (const st of remaining) {
      const check = checkBaseReachability(grid, unitType, fromPos, st.position);
      if (check.reachable) {
        return {
          position: { ...st.position },
          sector: st.sector,
          path: check.path,
          source: 'preset_station',
          baseOrigin: 'preset',
          stationId: st.id,
        };
      }
    }
  }

  // Emergency fallback: nearest connected passable dry cell (never violates terrain constraints)
  const emergencyCell = findNearestConnectedStagingCell(grid, unitType, fromPos);
  if (emergencyCell) {
    const check = checkBaseReachability(grid, unitType, fromPos, emergencyCell, {
      strictAerialSlope: false,
    });
    if (check.reachable) {
      return {
        position: emergencyCell,
        sector: 'Emergency Field Staging',
        path: check.path,
        source: 'emergency_connected',
        baseOrigin: 'emergency_fallback',
        stationId: null,
      };
    }
  }

  return null;
}

/**
 * Ensures a deployment/start coordinate is passable for the given unit type.
 * If already valid, returns it unchanged; otherwise selects the nearest valid cell.
 */
export function resolveValidStartPosition(
  grid: SimulationGridData,
  unitType: UnitType,
  preferred: GridPoint
): GridPoint {
  const px = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(preferred.x)));
  const py = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(preferred.y)));
  if (isTerrainValidForBase(grid, unitType, { x: px, y: py })) {
    return { x: px, y: py };
  }
  const nearest = findNearestConnectedStagingCell(grid, unitType, { x: px, y: py });
  if (nearest) return nearest;

  for (let r = 1; r <= 10; r++) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        const nx = px + dx;
        const ny = py + dy;
        if (inBounds(nx, ny) && isTerrainValidForBase(grid, unitType, { x: nx, y: ny })) {
          return { x: nx, y: ny };
        }
      }
    }
  }
  return { x: px, y: py };
}

/**
 * Reconciles every unit's basePosition (and optionally start position on reset/preset change)
 * against a live terrain grid.
 * - Preserves operator-configured custom base positions when they remain terrain-valid and
 *   A*-reachable from the unit's position.
 * - Updates default preset bases whenever `presetId` changes.
 * - Never mutates terrain or bypasses movement restrictions.
 */
export function resolveFleetBasesForGrid(
  fleet: FirefightingUnit[],
  grid: SimulationGridData,
  options?: {
    presetId?: TerrainPresetId;
    previousPresetId?: TerrainPresetId;
    repositionUnits?: boolean;
  }
): FirefightingUnit[] {
  const targetPreset = options?.presetId ?? grid.presetId;
  const presetChanged = Boolean(options?.previousPresetId && options.previousPresetId !== targetPreset);
  const repositionUnits = Boolean(options?.repositionUnits);

  return fleet.map((u) => {
    const presetPlacement = getPresetUnitPlacement(targetPreset, u.id);
    const isCustomBase = isCustomBaseOrigin(u.baseOrigin);
    const foreignPresetStation =
      u.baseOrigin === 'preset' &&
      Boolean(u.baseStationId) &&
      !getPresetStationById(targetPreset, u.baseStationId!);

    let nextPosition = { ...u.position };
    if (repositionUnits && presetPlacement) {
      nextPosition = resolveValidStartPosition(grid, u.type, presetPlacement.position);
    } else if (repositionUnits) {
      nextPosition = resolveValidStartPosition(grid, u.type, u.basePosition);
    } else if (!isAerialUnit(u.type) && !isTerrainValidForBase(grid, u.type, u.position)) {
      // Only relocate live position if a ground unit somehow sits on water/impassable terrain
      nextPosition = resolveValidStartPosition(grid, u.type, u.position);
    }

    // Decide preferred base using explicit metadata (never coordinates alone):
    // - Operator-created custom bases (`baseOrigin === 'custom'`) are always tried first and
    //   preserved with their custom sector name whenever valid & reachable on `grid`.
    // - Canonical preset bases, emergency fallbacks, and unknown legacy bases resolve to the
    //   target preset's canonical station on preset switch/reposition (or if referencing a
    //   station ID from a different preset).
    // - On same-preset reconciliation, unknown legacy bases remain conservatively intact with
    //   `baseOrigin: 'legacy_unknown'` unless invalid or unreachable.
    let preferredBase: GridPoint | undefined;
    let preferredSector: string | undefined;
    let preferredOrigin: BaseOrigin;
    let preferredStationId: string | null;

    if (isCustomBase) {
      preferredBase = u.basePosition;
      preferredSector = u.baseSector;
      preferredOrigin = 'custom';
      preferredStationId = null;
    } else if ((presetChanged || repositionUnits || foreignPresetStation) && presetPlacement) {
      preferredBase = presetPlacement.basePosition;
      preferredSector = presetPlacement.baseSector;
      preferredOrigin = 'preset';
      preferredStationId = presetPlacement.baseStationId;
    } else {
      preferredBase = u.basePosition;
      preferredSector = u.baseSector;
      preferredOrigin = u.baseOrigin ?? 'legacy_unknown';
      preferredStationId = preferredOrigin === 'preset' ? u.baseStationId ?? null : null;
    }

    const resolved = findNearestValidReachableBase(
      grid,
      u.type,
      nextPosition,
      targetPreset,
      preferredBase,
      preferredSector,
      { origin: preferredOrigin, stationId: preferredStationId }
    );

    if (resolved) {
      const baseChanged = !samePoint(resolved.position, u.basePosition);
      return {
        ...u,
        position: nextPosition,
        basePosition: resolved.position,
        baseSector: resolved.sector,
        baseOrigin: resolved.baseOrigin,
        baseStationId: resolved.stationId,
        path: baseChanged && u.status === 'refilling' ? resolved.path : u.path,
      };
    }

    // No valid reachable base could be found in this unit's connected terrain
    return {
      ...u,
      position: nextPosition,
    };
  });
}
