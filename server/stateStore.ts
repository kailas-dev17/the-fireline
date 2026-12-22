import fs from 'fs';
import path from 'path';
import { resolveFleetBasesForGrid } from '../src/agents/baseStations.ts';
import {
  createDefaultFleet,
  migrateToCanonicalFleet,
} from '../src/agents/fleetModel.ts';
import {
  DEFAULT_ENV_PARAMS,
  clampEnvironmentalParams,
  computeIgnitionRiskField,
  computeSimulationMetrics,
  generateTerrainGrid,
} from '../src/engine/simulationEngine.ts';
import type {
  AIAnalysisEntry,
  EnvironmentalParams,
  FirefightingUnit,
  PersistedAgentCoordinationSummary,
  PersistedAppState,
  SimulationMetrics,
  TerrainPresetId,
  WildfireIncident,
} from '../src/types/fireline.ts';

const DATA_DIR = path.resolve(process.cwd(), '.data');
const STATE_FILE = path.join(DATA_DIR, 'fireline-state.json');

/** Documented maximum persisted incident records; oldest entries evict when exceeded. */
export const MAX_STORED_INCIDENTS = 50;
export const MAX_INCIDENT_NAME_LENGTH = 80;
export const MAX_INCIDENT_SECTOR_LENGTH = 80;
export const MAX_INCIDENT_NOTES_LENGTH = 400;

function createSeedIncidents(metrics: SimulationMetrics): WildfireIncident[] {
  return [
    {
      id: 'INC-2401',
      name: 'Cedar Ridge Complex',
      sector: 'NW Highland Timber',
      status: 'active',
      severity: 'critical',
      ignitionCell: { x: 18, y: 22 },
      areaHa: metrics.totalAffectedHa,
      containmentPct: metrics.containmentEstimatePct,
      detectedAt: '2026-12-19T08:14:00Z',
      notes: 'Primary active simulation front advancing along prevailing NW-to-SE wind corridor.',
      dataOrigin: 'simulation_live',
    },
    {
      id: 'INC-2402',
      name: 'Dry Gulch Spot Watch',
      sector: 'SW Lower Canyon',
      status: 'monitoring',
      severity: 'moderate',
      ignitionCell: { x: 14, y: 46 },
      areaHa: 4,
      containmentPct: 68,
      detectedAt: '2026-12-19T06:40:00Z',
      notes: 'Illustrative secondary watch zone retained for multi-incident command triage testing.',
      dataOrigin: 'illustrative_scenario',
    },
    {
      id: 'INC-2403',
      name: 'Alder Fork Containment',
      sector: 'NE Ridge Watershed',
      status: 'contained',
      severity: 'low',
      ignitionCell: { x: 46, y: 15 },
      areaHa: 11,
      containmentPct: 95,
      detectedAt: '2026-12-18T19:22:00Z',
      notes: 'Illustrative mop-up incident east of the creek firebreak.',
      dataOrigin: 'illustrative_scenario',
    },
  ];
}

function createInitialState(): PersistedAppState {
  const initialPreset: TerrainPresetId = 'cedar_ridge';
  const grid = generateTerrainGrid(initialPreset);
  const risk = computeIgnitionRiskField(grid, DEFAULT_ENV_PARAMS);
  const metrics = computeSimulationMetrics(grid, DEFAULT_ENV_PARAMS, 0, 0, risk);
  return {
    schemaVersion: 2,
    presetId: initialPreset,
    params: { ...DEFAULT_ENV_PARAMS },
    incidents: createSeedIncidents(metrics),
    resources: createDefaultFleet(initialPreset, grid),
    aiHistory: [],
    lastSimulationMetrics: metrics,
    lastUpdatedAt: new Date().toISOString(),
  };
}

export class FirelineStateStore {
  private state: PersistedAppState;
  private readonly filePath: string;

  constructor(filePath: string = STATE_FILE) {
    this.filePath = path.resolve(filePath);
    this.state = this.load();
  }

  private load(): PersistedAppState {
    try {
      if (fs.existsSync(this.filePath)) {
        const raw = fs.readFileSync(this.filePath, 'utf-8');
        const parsed = JSON.parse(raw) as PersistedAppState;
        if (parsed && parsed.incidents && Array.isArray(parsed.resources) && parsed.params) {
          parsed.params = clampEnvironmentalParams(parsed.params);
          const { fleet, migrated } = migrateToCanonicalFleet(parsed.resources);
          const presetId = parsed.presetId ?? 'cedar_ridge';
          const grid = generateTerrainGrid(presetId);
          const validatedFleet = resolveFleetBasesForGrid(fleet, grid, {
            presetId,
            repositionUnits: false,
          });
          const baseChanged = validatedFleet.some(
            (u, i) =>
              u.basePosition.x !== fleet[i]?.basePosition.x ||
              u.basePosition.y !== fleet[i]?.basePosition.y ||
              u.position.x !== fleet[i]?.position.x ||
              u.position.y !== fleet[i]?.position.y
          );
          parsed.resources = validatedFleet;
          if (migrated || baseChanged || parsed.schemaVersion !== 2) {
            parsed.schemaVersion = 2;
            this.state = parsed;
            this.persist();
          }
          return parsed;
        }
      }
    } catch {
      // Fallback to fresh default seed state if unreadable
    }
    return createInitialState();
  }

  private persist(): void {
    this.state.lastUpdatedAt = new Date().toISOString();
    try {
      const dir = path.dirname(this.filePath);
      if (!fs.existsSync(dir)) {
        fs.mkdirSync(dir, { recursive: true });
      }
      fs.writeFileSync(this.filePath, JSON.stringify(this.state, null, 2), 'utf-8');
    } catch {
      // Keep running in memory if filesystem is read-only
    }
  }

  getState(): PersistedAppState {
    return this.state;
  }

  updateSimulationSync(payload: {
    presetId?: TerrainPresetId;
    params?: EnvironmentalParams;
    metrics?: SimulationMetrics;
    resources?: FirefightingUnit[];
    agentCoordination?: PersistedAgentCoordinationSummary;
  }): PersistedAppState {
    const previousPresetId = this.state.presetId;
    if (payload.presetId) {
      this.state.presetId = payload.presetId;
    }
    if (payload.params) {
      this.state.params = clampEnvironmentalParams(payload.params);
    }
    if (Array.isArray(payload.resources) && payload.resources.length > 0) {
      const { fleet } = migrateToCanonicalFleet(payload.resources);
      const grid = generateTerrainGrid(this.state.presetId);
      this.state.resources = resolveFleetBasesForGrid(fleet, grid, {
        presetId: this.state.presetId,
        previousPresetId,
        repositionUnits: false,
      });
    } else if (payload.presetId && payload.presetId !== previousPresetId) {
      const grid = generateTerrainGrid(this.state.presetId);
      this.state.resources = resolveFleetBasesForGrid(this.state.resources, grid, {
        presetId: this.state.presetId,
        previousPresetId,
        repositionUnits: false,
      });
    }
    if (payload.agentCoordination) {
      this.state.agentCoordination = payload.agentCoordination;
    }
    if (payload.metrics) {
      this.state.lastSimulationMetrics = payload.metrics;
      const primary = this.state.incidents.find((i) => i.dataOrigin === 'simulation_live');
      if (primary) {
        primary.areaHa = payload.metrics.totalAffectedHa;
        primary.containmentPct = payload.metrics.containmentEstimatePct;
        primary.status = payload.metrics.burningCells === 0 ? 'contained' : 'active';
        primary.severity =
          payload.metrics.burningCells > 60
            ? 'critical'
            : payload.metrics.burningCells > 20
              ? 'high'
              : payload.metrics.burningCells > 0
                ? 'moderate'
                : 'low';
      }
    }
    this.persist();
    return this.state;
  }

  addIncident(incident: WildfireIncident): WildfireIncident {
    const sanitized: WildfireIncident = {
      ...incident,
      name: String(incident.name ?? '').trim().slice(0, MAX_INCIDENT_NAME_LENGTH),
      sector: String(incident.sector ?? '').trim().slice(0, MAX_INCIDENT_SECTOR_LENGTH),
      notes: String(incident.notes ?? '').trim().slice(0, MAX_INCIDENT_NOTES_LENGTH),
    };
    this.state.incidents.unshift(sanitized);
    if (this.state.incidents.length > MAX_STORED_INCIDENTS) {
      this.state.incidents = this.state.incidents.slice(0, MAX_STORED_INCIDENTS);
    }
    this.persist();
    return sanitized;
  }

  updateIncident(id: string, patch: Partial<WildfireIncident>): WildfireIncident | null {
    const target = this.state.incidents.find((i) => i.id === id);
    if (!target) return null;
    const sanitizedPatch: Partial<WildfireIncident> = { ...patch };
    if (typeof sanitizedPatch.name === 'string') {
      sanitizedPatch.name = sanitizedPatch.name.trim().slice(0, MAX_INCIDENT_NAME_LENGTH);
    }
    if (typeof sanitizedPatch.sector === 'string') {
      sanitizedPatch.sector = sanitizedPatch.sector.trim().slice(0, MAX_INCIDENT_SECTOR_LENGTH);
    }
    if (typeof sanitizedPatch.notes === 'string') {
      sanitizedPatch.notes = sanitizedPatch.notes.slice(0, MAX_INCIDENT_NOTES_LENGTH);
    }
    Object.assign(target, sanitizedPatch);
    this.persist();
    return target;
  }

  deployUnit(
    id: string,
    payload: { targetX: number; targetY: number; incidentId?: string | null }
  ): FirefightingUnit | null {
    const unit = this.state.resources.find((u) => u.id === id);
    if (!unit || unit.status === 'offline') return null;
    if (
      unit.type !== 'recon_drone' &&
      (unit.waterCapacity <= 0 || unit.remainingResources < unit.resourceCostPerIntervention)
    ) {
      unit.status = 'refilling';
      unit.manualOverride = false;
      unit.assignedTarget = null;
      unit.assignedIncidentId = null;
      this.persist();
      return unit;
    }
    const tx = Math.max(0, Math.min(63, Math.round(payload.targetX)));
    const ty = Math.max(0, Math.min(63, Math.round(payload.targetY)));
    const dist = Math.hypot(unit.position.x - tx, unit.position.y - ty);
    unit.assignedTarget = {
      x: tx,
      y: ty,
      priorityScore: 100,
      riskClass: 'CRITICAL',
      reason: 'Manual operator deployment',
      assignedAtTick: this.state.lastSimulationMetrics.tick ?? 0,
    };
    unit.manualOverride = true;
    unit.assignedIncidentId = payload.incidentId ?? 'INC-2401';
    unit.status = dist <= Math.max(1.2, unit.operationalRange) ? 'suppressing' : 'en_route';
    this.persist();
    return unit;
  }

  recallUnit(id: string): FirefightingUnit | null {
    const unit = this.state.resources.find((u) => u.id === id);
    if (!unit || unit.status === 'offline') return null;
    unit.manualOverride = false;
    unit.assignedTarget = null;
    unit.assignedIncidentId = null;
    unit.path = [];
    unit.status = unit.type === 'recon_drone' || unit.waterCapacity <= 0 ? 'idle' : 'refilling';
    this.persist();
    return unit;
  }

  addAIAnalysis(entry: AIAnalysisEntry): AIAnalysisEntry {
    this.state.aiHistory.unshift(entry);
    if (this.state.aiHistory.length > 20) {
      this.state.aiHistory = this.state.aiHistory.slice(0, 20);
    }
    this.persist();
    return entry;
  }

  resetDemoState(): PersistedAppState {
    this.state = createInitialState();
    this.persist();
    return this.state;
  }
}

export const stateStore = new FirelineStateStore();
