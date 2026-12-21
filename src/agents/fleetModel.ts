import {
  GRID_SIZE,
  type AssignedTarget,
  type BaseOrigin,
  type FirefightingUnit,
  type GridPoint,
  type RiskClassLabel,
  type SimulationGridData,
  type TerrainPresetId,
  type UnitStatus,
  type UnitType,
} from '../types/fireline.ts';
import {
  getPresetUnitPlacement,
  isCustomBaseOrigin,
  resolveFleetBasesForGrid,
} from './baseStations.ts';

const VALID_TYPES: ReadonlySet<UnitType> = new Set([
  'engine',
  'hotshot_crew',
  'helicopter',
  'air_tanker',
  'recon_drone',
]);

const VALID_STATUSES: ReadonlySet<UnitStatus> = new Set([
  'idle',
  'en_route',
  'suppressing',
  'cooldown',
  'refilling',
  'offline',
]);

const VALID_RISK_CLASSES: ReadonlySet<RiskClassLabel> = new Set([
  'LOW',
  'MODERATE',
  'HIGH',
  'CRITICAL',
]);

const VALID_BASE_ORIGINS: ReadonlySet<BaseOrigin> = new Set([
  'preset',
  'custom',
  'emergency_fallback',
  'legacy_unknown',
]);

export const UNIT_TYPE_DEFAULTS: Record<
  UnitType,
  {
    movementSpeed: number;
    waterCapacity: number;
    resourceCostPerIntervention: number;
    operationalRange: number;
    suppressionPower: number;
    cooldownDuration: number;
    crewCount: number;
    basePosition: GridPoint;
    baseSector: string;
  }
> = {
  engine: {
    movementSpeed: 5,
    waterCapacity: 100,
    resourceCostPerIntervention: 20,
    operationalRange: 2.4,
    suppressionPower: 0.68,
    cooldownDuration: 1,
    crewCount: 4,
    basePosition: { x: 27, y: 44 },
    baseSector: 'Ranger Station 04',
  },
  hotshot_crew: {
    movementSpeed: 3,
    waterCapacity: 60,
    resourceCostPerIntervention: 12,
    operationalRange: 1.9,
    suppressionPower: 0.74,
    cooldownDuration: 1,
    crewCount: 20,
    basePosition: { x: 27, y: 44 },
    baseSector: 'Ranger Station 04',
  },
  helicopter: {
    movementSpeed: 10,
    waterCapacity: 120,
    resourceCostPerIntervention: 25,
    operationalRange: 3.1,
    suppressionPower: 0.84,
    cooldownDuration: 1,
    crewCount: 5,
    basePosition: { x: 27, y: 44 },
    baseSector: 'Ranger Station 04',
  },
  air_tanker: {
    movementSpeed: 14,
    waterCapacity: 200,
    resourceCostPerIntervention: 40,
    operationalRange: 4.0,
    suppressionPower: 0.9,
    cooldownDuration: 2,
    crewCount: 2,
    basePosition: { x: 50, y: 12 },
    baseSector: 'NE Ridge Watershed',
  },
  recon_drone: {
    movementSpeed: 12,
    waterCapacity: 0,
    resourceCostPerIntervention: 0,
    operationalRange: 2.5,
    suppressionPower: 0,
    cooldownDuration: 1,
    crewCount: 0,
    basePosition: { x: 27, y: 44 },
    baseSector: 'Ranger Station 04',
  },
};

function clampCoord(val: unknown, fallback: number): number {
  const num = Number(val);
  if (!Number.isFinite(num)) return fallback;
  return Math.max(0, Math.min(GRID_SIZE - 1, Math.round(num)));
}

function clampFinite(val: unknown, min: number, max: number, fallback: number): number {
  const num = Number(val);
  if (!Number.isFinite(num)) return fallback;
  return Math.max(min, Math.min(max, num));
}

function sanitizePoint(raw: unknown, fallback: GridPoint): GridPoint {
  if (raw && typeof raw === 'object') {
    const obj = raw as { x?: unknown; y?: unknown };
    return {
      x: clampCoord(obj.x, fallback.x),
      y: clampCoord(obj.y, fallback.y),
    };
  }
  return { x: fallback.x, y: fallback.y };
}

/**
 * Normalizes legacy AG-* IDs and UNIT-* IDs onto one canonical UNIT-* identifier
 * while preserving custom operator-created IDs unchanged.
 */
export function canonicalizeUnitId(rawId: string): string {
  const trimmed = rawId.trim();
  if (trimmed.startsWith('AG-')) {
    return `UNIT-${trimmed.slice(3)}`;
  }
  return trimmed;
}

export function unitIdsMatch(a: string, b: string): boolean {
  return a === b || canonicalizeUnitId(a) === canonicalizeUnitId(b);
}

/**
 * Maps legacy resource statuses ('available', 'deployed', 'maintenance') onto
 * canonical UnitStatus values.
 */
export function normalizeUnitStatus(rawStatus: unknown, remainingResources: number, cost: number, type: UnitType): UnitStatus {
  if (typeof rawStatus === 'string') {
    if (rawStatus === 'available') return 'idle';
    if (rawStatus === 'deployed') {
      if (type !== 'recon_drone' && remainingResources < cost) return 'refilling';
      return 'suppressing';
    }
    if (rawStatus === 'maintenance') return 'offline';
    if (VALID_STATUSES.has(rawStatus as UnitStatus)) {
      const s = rawStatus as UnitStatus;
      if (s === 'suppressing' && type !== 'recon_drone' && remainingResources < cost) {
        return 'refilling';
      }
      return s;
    }
  }
  return 'idle';
}

/**
 * Single derived percentage helper so water percentage never drifts out of sync
 * with remainingResources / waterCapacity.
 */
export function getUnitWaterPct(unit: Pick<FirefightingUnit, 'waterCapacity' | 'remainingResources'>): number {
  if (unit.waterCapacity <= 0) return 0;
  return Math.max(0, Math.min(100, Math.round((unit.remainingResources / unit.waterCapacity) * 100)));
}

export function canUnitSuppress(unit: Pick<FirefightingUnit, 'type' | 'status' | 'waterCapacity' | 'remainingResources' | 'resourceCostPerIntervention'>): boolean {
  if (unit.type === 'recon_drone' || unit.status === 'offline') return false;
  if (unit.waterCapacity <= 0 || unit.remainingResources <= 0) return false;
  return unit.remainingResources >= unit.resourceCostPerIntervention;
}

/**
 * Canonical 8-unit fleet shared across every view and persisted in the backend.
 * Unifies the historical 5 AG-* autonomous profiles and 8 UNIT-* persisted records
 * under one clean fleet with finite water/retardant, A* speeds, and base positions.
 */
export function createDefaultFleet(
  presetId: TerrainPresetId = 'cedar_ridge',
  grid?: SimulationGridData
): FirefightingUnit[] {
  const baseFleet: FirefightingUnit[] = [
    {
      id: 'UNIT-E12',
      callsign: 'Engine 12',
      type: 'engine',
      position: { x: 26, y: 40 },
      basePosition: { x: 27, y: 44 },
      movementSpeed: 5,
      waterCapacity: 100,
      remainingResources: 100,
      resourceCostPerIntervention: 20,
      operationalRange: 2.4,
      suppressionPower: 0.68,
      status: 'idle',
      cooldownDuration: 1,
      cooldownRemaining: 0,
      assignedTarget: null,
      path: [],
      manualOverride: false,
      crewCount: 4,
      baseSector: 'SW Lower Canyon',
      assignedIncidentId: null,
      totalDistanceCells: 0,
      totalResourcesConsumed: 0,
      interventionsCount: 0,
      suppressionsCount: 0,
      responseTimeTicks: 0,
      responsesCompleted: 0,
    },
    {
      id: 'UNIT-HS04',
      callsign: 'Timberline Hotshots 04',
      type: 'hotshot_crew',
      position: { x: 14, y: 31 },
      basePosition: { x: 27, y: 44 },
      movementSpeed: 3,
      waterCapacity: 60,
      remainingResources: 60,
      resourceCostPerIntervention: 12,
      operationalRange: 1.9,
      suppressionPower: 0.74,
      status: 'idle',
      cooldownDuration: 1,
      cooldownRemaining: 0,
      assignedTarget: null,
      path: [],
      manualOverride: false,
      crewCount: 20,
      baseSector: 'NW Highland Timber',
      assignedIncidentId: null,
      totalDistanceCells: 0,
      totalResourcesConsumed: 0,
      interventionsCount: 0,
      suppressionsCount: 0,
      responseTimeTicks: 0,
      responsesCompleted: 0,
    },
    {
      id: 'UNIT-HT07',
      callsign: 'Helitack 07',
      type: 'helicopter',
      position: { x: 30, y: 42 },
      basePosition: { x: 27, y: 44 },
      movementSpeed: 10,
      waterCapacity: 120,
      remainingResources: 120,
      resourceCostPerIntervention: 25,
      operationalRange: 3.1,
      suppressionPower: 0.84,
      status: 'idle',
      cooldownDuration: 1,
      cooldownRemaining: 0,
      assignedTarget: null,
      path: [],
      manualOverride: false,
      crewCount: 5,
      baseSector: 'Ranger Station 04',
      assignedIncidentId: null,
      totalDistanceCells: 0,
      totalResourcesConsumed: 0,
      interventionsCount: 0,
      suppressionsCount: 0,
      responseTimeTicks: 0,
      responsesCompleted: 0,
    },
    {
      id: 'UNIT-AT02',
      callsign: 'Air Tanker 02',
      type: 'air_tanker',
      position: { x: 50, y: 12 },
      basePosition: { x: 50, y: 12 },
      movementSpeed: 14,
      waterCapacity: 200,
      remainingResources: 200,
      resourceCostPerIntervention: 40,
      operationalRange: 4.0,
      suppressionPower: 0.9,
      status: 'idle',
      cooldownDuration: 2,
      cooldownRemaining: 0,
      assignedTarget: null,
      path: [],
      manualOverride: false,
      crewCount: 2,
      baseSector: 'NE Ridge Watershed',
      assignedIncidentId: null,
      totalDistanceCells: 0,
      totalResourcesConsumed: 0,
      interventionsCount: 0,
      suppressionsCount: 0,
      responseTimeTicks: 0,
      responsesCompleted: 0,
    },
    {
      id: 'UNIT-E19',
      callsign: 'Engine 19',
      type: 'engine',
      position: { x: 48, y: 47 },
      basePosition: { x: 48, y: 47 },
      movementSpeed: 5,
      waterCapacity: 100,
      remainingResources: 96,
      resourceCostPerIntervention: 20,
      operationalRange: 2.4,
      suppressionPower: 0.68,
      status: 'idle',
      cooldownDuration: 1,
      cooldownRemaining: 0,
      assignedTarget: null,
      path: [],
      manualOverride: false,
      crewCount: 4,
      baseSector: 'SE Creek WUI Edge',
      assignedIncidentId: null,
      totalDistanceCells: 0,
      totalResourcesConsumed: 0,
      interventionsCount: 0,
      suppressionsCount: 0,
      responseTimeTicks: 0,
      responsesCompleted: 0,
    },
    {
      id: 'UNIT-DR01',
      callsign: 'Scout Drone 01',
      type: 'recon_drone',
      position: { x: 25, y: 18 },
      basePosition: { x: 27, y: 44 },
      movementSpeed: 12,
      waterCapacity: 0,
      remainingResources: 0,
      resourceCostPerIntervention: 0,
      operationalRange: 2.5,
      suppressionPower: 0,
      status: 'idle',
      cooldownDuration: 1,
      cooldownRemaining: 0,
      assignedTarget: null,
      path: [],
      manualOverride: false,
      crewCount: 0,
      baseSector: 'Ranger Station 04',
      assignedIncidentId: null,
      totalDistanceCells: 0,
      totalResourcesConsumed: 0,
      interventionsCount: 0,
      suppressionsCount: 0,
      responseTimeTicks: 0,
      responsesCompleted: 0,
    },
    {
      id: 'UNIT-HS09',
      callsign: 'Cascade Crew 09',
      type: 'hotshot_crew',
      position: { x: 35, y: 38 },
      basePosition: { x: 48, y: 47 },
      movementSpeed: 3,
      waterCapacity: 60,
      remainingResources: 60,
      resourceCostPerIntervention: 12,
      operationalRange: 1.9,
      suppressionPower: 0.74,
      status: 'idle',
      cooldownDuration: 1,
      cooldownRemaining: 0,
      assignedTarget: null,
      path: [],
      manualOverride: false,
      crewCount: 18,
      baseSector: 'SE Creek WUI Edge',
      assignedIncidentId: null,
      totalDistanceCells: 0,
      totalResourcesConsumed: 0,
      interventionsCount: 0,
      suppressionsCount: 0,
      responseTimeTicks: 0,
      responsesCompleted: 0,
    },
    {
      id: 'UNIT-E05',
      callsign: 'Engine 05',
      type: 'engine',
      position: { x: 26, y: 45 },
      basePosition: { x: 27, y: 44 },
      movementSpeed: 5,
      waterCapacity: 100,
      remainingResources: 45,
      resourceCostPerIntervention: 20,
      operationalRange: 2.4,
      suppressionPower: 0.65,
      status: 'offline',
      cooldownDuration: 1,
      cooldownRemaining: 0,
      assignedTarget: null,
      path: [],
      manualOverride: false,
      crewCount: 3,
      baseSector: 'Ranger Station 04',
      assignedIncidentId: null,
      totalDistanceCells: 0,
      totalResourcesConsumed: 0,
      interventionsCount: 0,
      suppressionsCount: 0,
      responseTimeTicks: 0,
      responsesCompleted: 0,
    },
  ];

  const withPreset = baseFleet.map((u) => {
    const placement = getPresetUnitPlacement(presetId, u.id);
    if (!placement) return u;
    return {
      ...u,
      position: { ...placement.position },
      basePosition: { ...placement.basePosition },
      baseSector: placement.baseSector,
      baseOrigin: 'preset' as const,
      baseStationId: placement.baseStationId,
    };
  });

  if (grid) {
    return resolveFleetBasesForGrid(withPreset, grid, {
      presetId,
      repositionUnits: true,
    });
  }
  return withPreset;
}

/**
 * Safely migrates a legacy UNIT-* record, legacy AG-* record, or partial client
 * payload into a fully validated canonical FirefightingUnit.
 */
export function migrateUnitRecord(raw: unknown): FirefightingUnit | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  if (typeof obj.id !== 'string' || obj.id.trim().length === 0) return null;

  const id = canonicalizeUnitId(obj.id);
  const rawType = typeof obj.type === 'string' && VALID_TYPES.has(obj.type as UnitType)
    ? (obj.type as UnitType)
    : 'engine';
  const defaults = UNIT_TYPE_DEFAULTS[rawType];

  const waterCapacity = rawType === 'recon_drone'
    ? 0
    : Math.round(clampFinite(obj.waterCapacity, 0, 500, defaults.waterCapacity));

  let remainingResources: number;
  if (rawType === 'recon_drone') {
    remainingResources = 0;
  } else if (typeof obj.remainingResources === 'number' && Number.isFinite(obj.remainingResources)) {
    remainingResources = Math.round(clampFinite(obj.remainingResources, 0, waterCapacity, waterCapacity) * 10) / 10;
  } else if (typeof obj.waterCapacityPct === 'number' && Number.isFinite(obj.waterCapacityPct)) {
    const pct = clampFinite(obj.waterCapacityPct, 0, 100, 100);
    remainingResources = Math.round(((pct / 100) * waterCapacity) * 10) / 10;
  } else {
    remainingResources = waterCapacity;
  }

  const resourceCostPerIntervention = rawType === 'recon_drone'
    ? 0
    : clampFinite(obj.resourceCostPerIntervention, 1, Math.max(1, waterCapacity || defaults.resourceCostPerIntervention), defaults.resourceCostPerIntervention);

  const position = sanitizePoint(obj.position, defaults.basePosition);
  const basePosition = sanitizePoint(obj.basePosition, position);

  const rawOpRange = obj.operationalRange ?? obj.suppressionRadius;
  const operationalRange = clampFinite(rawOpRange, 1, 8, defaults.operationalRange);

  const suppressionPower = rawType === 'recon_drone'
    ? 0
    : clampFinite(obj.suppressionPower, 0, 1, defaults.suppressionPower);

  const movementSpeed = Math.round(clampFinite(obj.movementSpeed, 1, 30, defaults.movementSpeed));
  const cooldownDuration = Math.round(clampFinite(obj.cooldownDuration, 0, 6, defaults.cooldownDuration));
  const cooldownRemaining = Math.round(clampFinite(obj.cooldownRemaining, 0, 6, 0));

  let assignedTarget: AssignedTarget | null = null;
  if (obj.assignedTarget && typeof obj.assignedTarget === 'object') {
    const t = obj.assignedTarget as Record<string, unknown>;
    const prevT =
      t.previousTarget && typeof t.previousTarget === 'object'
        ? sanitizePoint(t.previousTarget, position)
        : null;
    const rawReassignCount =
      typeof t.reassignmentCount === 'number' && Number.isFinite(t.reassignmentCount)
        ? Math.max(0, Math.round(t.reassignmentCount))
        : 0;
    assignedTarget = {
      x: clampCoord(t.x, position.x),
      y: clampCoord(t.y, position.y),
      priorityScore: clampFinite(t.priorityScore, 0, 100, 50),
      riskClass:
        typeof t.riskClass === 'string' && VALID_RISK_CLASSES.has(t.riskClass as RiskClassLabel)
          ? (t.riskClass as RiskClassLabel)
          : 'HIGH',
      reason: typeof t.reason === 'string' ? t.reason.slice(0, 160) : 'Assigned target',
      assignedAtTick: Math.max(0, Math.round(clampFinite(t.assignedAtTick, 0, 100000, 0))),
      ...(typeof t.initialDispatchTick === 'number' && Number.isFinite(t.initialDispatchTick)
        ? { initialDispatchTick: Math.max(0, Math.round(clampFinite(t.initialDispatchTick, 0, 100000, 0))) }
        : {}),
      ...(rawReassignCount > 0 ? { reassignmentCount: rawReassignCount } : {}),
      ...(prevT ? { previousTarget: prevT } : {}),
    };
  } else if (obj.targetPosition && typeof obj.targetPosition === 'object') {
    // Migrate legacy UNIT-* targetPosition field
    const tp = obj.targetPosition as Record<string, unknown>;
    assignedTarget = {
      x: clampCoord(tp.x, position.x),
      y: clampCoord(tp.y, position.y),
      priorityScore: 70,
      riskClass: 'HIGH',
      reason: 'Migrated assigned target',
      assignedAtTick: 0,
    };
  }

  const path: GridPoint[] = Array.isArray(obj.path)
    ? obj.path
        .slice(0, 256)
        .filter((p): p is { x: unknown; y: unknown } => Boolean(p && typeof p === 'object'))
        .map((p) => sanitizePoint(p, position))
    : [];

  const status = normalizeUnitStatus(obj.status, remainingResources, resourceCostPerIntervention, rawType);

  const rawOrigin =
    typeof obj.baseOrigin === 'string' && VALID_BASE_ORIGINS.has(obj.baseOrigin as BaseOrigin)
      ? (obj.baseOrigin as BaseOrigin)
      : null;
  const rawStationId =
    typeof obj.baseStationId === 'string' && obj.baseStationId.trim().length > 0
      ? obj.baseStationId.trim().slice(0, 60)
      : null;
  // Never promote unknown legacy records to 'custom' or orphaned 'preset'
  const baseOrigin: BaseOrigin =
    rawOrigin === 'preset' && !rawStationId ? 'legacy_unknown' : rawOrigin ?? 'legacy_unknown';
  const baseStationId = baseOrigin === 'preset' ? rawStationId : null;

  return {
    id,
    callsign:
      typeof obj.callsign === 'string' && obj.callsign.trim().length > 0
        ? obj.callsign.trim().slice(0, 60)
        : id,
    type: rawType,
    position,
    basePosition,
    baseOrigin,
    baseStationId,
    movementSpeed,
    waterCapacity,
    remainingResources,
    resourceCostPerIntervention,
    operationalRange,
    suppressionPower,
    status,
    cooldownDuration,
    cooldownRemaining,
    assignedTarget,
    path,
    manualOverride: Boolean(obj.manualOverride),
    crewCount: Math.round(clampFinite(obj.crewCount, 0, 50, defaults.crewCount)),
    baseSector:
      typeof obj.baseSector === 'string' && obj.baseSector.trim().length > 0
        ? obj.baseSector.trim().slice(0, 60)
        : defaults.baseSector,
    assignedIncidentId:
      typeof obj.assignedIncidentId === 'string' && obj.assignedIncidentId.trim().length > 0
        ? obj.assignedIncidentId.trim().slice(0, 40)
        : null,
    totalDistanceCells: Math.max(0, Math.round(clampFinite(obj.totalDistanceCells, 0, 1e6, 0) * 10) / 10),
    totalResourcesConsumed: Math.max(0, Math.round(clampFinite(obj.totalResourcesConsumed, 0, 1e7, 0) * 10) / 10),
    ...(typeof obj.totalResourcesRefilled === 'number' && Number.isFinite(obj.totalResourcesRefilled)
      ? { totalResourcesRefilled: Math.max(0, Math.round(clampFinite(obj.totalResourcesRefilled, 0, 1e7, 0) * 10) / 10) }
      : {}),
    interventionsCount: Math.max(0, Math.round(clampFinite(obj.interventionsCount, 0, 1e6, 0))),
    suppressionsCount: Math.max(0, Math.round(clampFinite(obj.suppressionsCount, 0, 1e6, 0))),
    responseTimeTicks: Math.max(0, Math.round(clampFinite(obj.responseTimeTicks, 0, 1e6, 0))),
    responsesCompleted: Math.max(0, Math.round(clampFinite(obj.responsesCompleted, 0, 1e6, 0))),
  };
}

/**
 * Deduplicates and migrates any mix of legacy UNIT-*, legacy AG-*, or canonical
 * FirefightingUnit arrays into one canonical fleet. When both UNIT-X and AG-X
 * appear, the first canonical entry wins unless a later entry explicitly carries
 * canonical agent runtime fields.
 */
export function migrateToCanonicalFleet(rawList: unknown[]): {
  fleet: FirefightingUnit[];
  migrated: boolean;
} {
  const byId = new Map<string, FirefightingUnit>();
  let migrated = false;

  for (const raw of rawList) {
    if (!raw || typeof raw !== 'object') {
      migrated = true;
      continue;
    }
    const obj = raw as Record<string, unknown>;
    const rawId = typeof obj.id === 'string' ? obj.id : '';
    const isLegacyShape =
      rawId.startsWith('AG-') ||
      typeof obj.waterCapacity !== 'number' ||
      typeof obj.remainingResources !== 'number' ||
      !Array.isArray(obj.path) ||
      obj.status === 'available' ||
      obj.status === 'deployed' ||
      obj.status === 'maintenance' ||
      !VALID_BASE_ORIGINS.has(obj.baseOrigin as BaseOrigin) ||
      'waterCapacityPct' in obj ||
      'targetPosition' in obj ||
      'suppressionRadius' in obj;

    if (isLegacyShape) migrated = true;

    const unit = migrateUnitRecord(raw);
    if (!unit) {
      migrated = true;
      continue;
    }

    if (byId.has(unit.id)) {
      migrated = true;
      // Prefer an already-canonical runtime entry if the incoming item is legacy
      if (isLegacyShape) continue;
    }
    byId.set(unit.id, unit);
  }

  const fleet = Array.from(byId.values());
  if (fleet.length === 0) {
    return { fleet: createDefaultFleet(), migrated: true };
  }
  return { fleet, migrated };
}

/**
 * Resets runtime simulation progress (positions, water, paths, targets, counters)
 * back to fleet baseline while preserving operator-tuned unit configuration
 * (speed, capacity, range, cooldown, offline status).
 */
export function resetFleetForNewRun(
  currentFleet: FirefightingUnit[],
  options?: {
    presetId?: TerrainPresetId;
    previousPresetId?: TerrainPresetId;
    grid?: SimulationGridData;
  }
): FirefightingUnit[] {
  const targetPreset = options?.presetId ?? options?.grid?.presetId ?? 'cedar_ridge';
  const presetChanged = Boolean(options?.previousPresetId && options.previousPresetId !== targetPreset);
  const defaults = createDefaultFleet(targetPreset);
  const defaultById = new Map(defaults.map((u) => [u.id, u]));

  const reset: FirefightingUnit[] = currentFleet.map((u): FirefightingUnit => {
    const def = defaultById.get(u.id);
    const isCustomBase = isCustomBaseOrigin(u.baseOrigin);
    const shouldSwitchToPreset =
      !isCustomBase && Boolean(presetChanged || options?.presetId || options?.grid);
    const startPos = def ? { ...def.position } : { ...u.basePosition };
    const nextBase = isCustomBase
      ? { ...u.basePosition }
      : shouldSwitchToPreset && def
        ? { ...def.basePosition }
        : { ...u.basePosition };
    const nextSector = isCustomBase
      ? u.baseSector
      : shouldSwitchToPreset && def
        ? def.baseSector
        : u.baseSector;
    const nextOrigin: BaseOrigin = isCustomBase
      ? 'custom'
      : shouldSwitchToPreset && def
        ? def.baseOrigin ?? 'preset'
        : u.baseOrigin ?? 'legacy_unknown';
    const nextStationId = isCustomBase
      ? null
      : shouldSwitchToPreset && def
        ? def.baseStationId ?? null
        : u.baseStationId ?? null;

    const startWater = u.type === 'recon_drone'
      ? 0
      : def && u.waterCapacity === def.waterCapacity
        ? def.remainingResources
        : u.waterCapacity;

    return {
      ...u,
      position: startPos,
      basePosition: nextBase,
      baseSector: nextSector,
      baseOrigin: nextOrigin,
      baseStationId: nextStationId,
      remainingResources: Math.min(u.waterCapacity, startWater),
      status: u.status === 'offline' ? 'offline' : 'idle',
      cooldownRemaining: 0,
      assignedTarget: null,
      path: [],
      manualOverride: false,
      assignedIncidentId: null,
      totalDistanceCells: 0,
      totalResourcesConsumed: 0,
      totalResourcesRefilled: 0,
      interventionsCount: 0,
      suppressionsCount: 0,
      responseTimeTicks: 0,
      responsesCompleted: 0,
    };
  });

  if (options?.grid) {
    return resolveFleetBasesForGrid(reset, options.grid, {
      presetId: targetPreset,
      previousPresetId: options.previousPresetId,
      repositionUnits: true,
    });
  }
  return reset;
}

/**
 * Returns true when persisted fleet/coordination records carry runtime state
 * from a prior simulation run (tick > 0, cumulative counters, active travel/refill
 * states, post-tick-0 targets, or logged events) that must not be mixed into a
 * freshly initialized tick-0 simulation grid.
 */
export function hasPersistedRunProgress(
  fleet: FirefightingUnit[],
  persistedTick: number,
  recentEventsCount = 0
): boolean {
  if (persistedTick > 0 || recentEventsCount > 0) return true;
  return fleet.some(
    (u) =>
      u.totalDistanceCells > 0 ||
      u.totalResourcesConsumed > 0 ||
      u.interventionsCount > 0 ||
      u.suppressionsCount > 0 ||
      u.responseTimeTicks > 0 ||
      u.responsesCompleted > 0 ||
      u.cooldownRemaining > 0 ||
      (u.assignedTarget !== null && u.assignedTarget.assignedAtTick > 0) ||
      u.status === 'en_route' ||
      u.status === 'suppressing' ||
      u.status === 'refilling' ||
      u.status === 'cooldown'
  );
}
