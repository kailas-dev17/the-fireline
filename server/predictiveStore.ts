import fs from 'fs';
import path from 'path';
import type {
  DatasetQualityReport,
  PersistedPredictiveState,
  PreparedRecord,
  TrainedRandomForestModel,
} from '../src/predictive/types.ts';
import { TOTAL_CELLS } from '../src/types/fireline.ts';

const DATA_DIR = path.resolve(process.cwd(), '.data');
const PREDICTIVE_FILE = path.join(DATA_DIR, 'predictive-state.json');

export const EXPECTED_ACTIVE_MODEL_ID = 'CAL01-RF-P3-202612';
export const EXPECTED_LEGACY_MODEL_ID = 'CAL01-RF-202612';
export const EXPECTED_PHASE3_PIPELINE_VERSION = 'phase3_leakage_free_nested_v1';

export interface PredictiveModelLoadDiagnostics {
  fileExists: boolean;
  parseSucceeded: boolean;
  loadError: string | null;
}

export interface PredictiveModelIntegrityPublicSummary {
  status: 'verified' | 'degraded' | 'invalid';
  activeModelId: string | null;
  activeModelValid: boolean;
  legacyModelId: string | null;
  legacyModelValid: boolean;
}

export interface PredictiveModelIntegrityReport {
  status: 'verified' | 'degraded' | 'invalid';
  fileExists: boolean;
  jsonValid: boolean;
  loadError: string | null;
  expectedActiveModelId: string;
  actualActiveModelId: string | null;
  activeModelValid: boolean;
  activeTreeCount: number;
  activePipelineVersion: string | null;
  expectedLegacyModelId: string;
  actualLegacyModelId: string | null;
  legacyModelValid: boolean;
  legacyTreeCount: number;
  issues: string[];
  publicSummary: PredictiveModelIntegrityPublicSummary;
}

function isStructurallyValidRandomForestModel(
  model: TrainedRandomForestModel | null | undefined,
  options?: { requirePhase3Report?: boolean }
): { valid: boolean; issues: string[] } {
  const issues: string[] = [];
  if (!model || typeof model !== 'object') {
    issues.push('Model object is missing.');
    return { valid: false, issues };
  }
  if (typeof model.id !== 'string' || model.id.trim().length === 0) {
    issues.push('Model id is missing or empty.');
  }
  if (!Array.isArray(model.trees) || model.trees.length === 0) {
    issues.push('Model trees array is missing or empty.');
  }
  if (!Array.isArray(model.featureNames) || model.featureNames.length === 0) {
    issues.push('Model featureNames array is missing or empty.');
  }
  if (!model.normalizationStats || typeof model.normalizationStats !== 'object') {
    issues.push('Model normalizationStats map is missing.');
  } else if (Array.isArray(model.featureNames)) {
    for (const f of model.featureNames) {
      if (!model.normalizationStats[f]) {
        issues.push(`Model normalizationStats missing entry for feature "${f}".`);
        break;
      }
    }
  }
  if (options?.requirePhase3Report) {
    const rep = model.cal01Report;
    if (!rep || typeof rep !== 'object') {
      issues.push('Active Phase 3 model is missing cal01Report metadata.');
    } else {
      if (rep.validationPipelineVersion !== EXPECTED_PHASE3_PIPELINE_VERSION) {
        issues.push(
          `Unexpected validationPipelineVersion "${String(rep.validationPipelineVersion)}" (expected "${EXPECTED_PHASE3_PIPELINE_VERSION}").`
        );
      }
      if (rep.upstreamIsolation?.blindGroundTruthAccessed !== false) {
        issues.push('Phase 3 upstream isolation flag blindGroundTruthAccessed is not verified false.');
      }
    }
  }
  return { valid: issues.length === 0, issues };
}

function createEmptyState(): PersistedPredictiveState {
  return {
    model: null,
    legacyPhase2Model: null,
    datasetReport: null,
    preparedRecords: [],
    historicalGrid: null,
    lastUpdatedAt: new Date().toISOString(),
  };
}

function buildHistoricalGridFromRecords(records: PreparedRecord[]): number[] | null {
  const withCoords = records.filter(
    (r) =>
      r.status !== 'rejected' &&
      typeof r.x === 'number' &&
      typeof r.y === 'number' &&
      r.features.historicalFireOccurrence > 0
  );
  if (withCoords.length === 0) return null;

  const grid = new Array<number>(TOTAL_CELLS).fill(0);
  for (const r of withCoords) {
    const idx = (r.y ?? 0) * 64 + (r.x ?? 0);
    if (idx >= 0 && idx < TOTAL_CELLS) {
      grid[idx] = Math.max(grid[idx], Math.min(1, r.features.historicalFireOccurrence));
    }
  }
  return grid;
}

export class PredictiveStateStore {
  private state: PersistedPredictiveState;
  private readonly filePath: string;
  private loadDiagnostics: PredictiveModelLoadDiagnostics = {
    fileExists: false,
    parseSucceeded: false,
    loadError: null,
  };

  constructor(filePath: string = PREDICTIVE_FILE) {
    this.filePath = path.resolve(filePath);
    this.state = this.load();
  }

  private load(): PersistedPredictiveState {
    if (!fs.existsSync(this.filePath)) {
      this.loadDiagnostics = {
        fileExists: false,
        parseSucceeded: false,
        loadError: 'Persisted predictive state file not found.',
      };
      return createEmptyState();
    }

    try {
      const raw = fs.readFileSync(this.filePath, 'utf-8');
      const parsed = JSON.parse(raw) as PersistedPredictiveState;
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
        this.loadDiagnostics = {
          fileExists: true,
          parseSucceeded: true,
          loadError: null,
        };
        return {
          model: parsed.model ?? null,
          legacyPhase2Model: parsed.legacyPhase2Model ?? null,
          datasetReport: parsed.datasetReport ?? null,
          preparedRecords: Array.isArray(parsed.preparedRecords) ? parsed.preparedRecords : [],
          historicalGrid: Array.isArray(parsed.historicalGrid) ? parsed.historicalGrid : null,
          lastUpdatedAt: parsed.lastUpdatedAt ?? new Date().toISOString(),
        };
      }
      this.loadDiagnostics = {
        fileExists: true,
        parseSucceeded: false,
        loadError: 'Persisted predictive state JSON root is not an object.',
      };
    } catch (err) {
      this.loadDiagnostics = {
        fileExists: true,
        parseSucceeded: false,
        loadError:
          err instanceof Error
            ? `Failed to read or parse persisted predictive state: ${err.name}`
            : 'Failed to read or parse persisted predictive state.',
      };
    }
    return createEmptyState();
  }

  private persist(): void {
    this.state.lastUpdatedAt = new Date().toISOString();
    try {
      const dir = path.dirname(this.filePath);
      if (!fs.existsSync(dir)) {
        fs.mkdirSync(dir, { recursive: true });
      }
      fs.writeFileSync(this.filePath, JSON.stringify(this.state), 'utf-8');
    } catch {
      // Keep running in memory if read-only
    }
  }

  getLoadDiagnostics(): PredictiveModelLoadDiagnostics {
    return { ...this.loadDiagnostics };
  }

  verifyStartupIntegrity(options?: {
    expectedActiveModelId?: string;
    expectedLegacyModelId?: string;
  }): PredictiveModelIntegrityReport {
    const expectedActiveModelId = options?.expectedActiveModelId ?? EXPECTED_ACTIVE_MODEL_ID;
    const expectedLegacyModelId = options?.expectedLegacyModelId ?? EXPECTED_LEGACY_MODEL_ID;
    const issues: string[] = [];

    if (!this.loadDiagnostics.fileExists) {
      issues.push('Persisted predictive state file is missing.');
    } else if (!this.loadDiagnostics.parseSucceeded) {
      issues.push(this.loadDiagnostics.loadError ?? 'Persisted predictive state JSON is malformed.');
    }

    const active = this.state.model;
    const activeStruct = isStructurallyValidRandomForestModel(active, {
      requirePhase3Report: true,
    });
    const actualActiveModelId = active?.id ?? null;
    if (actualActiveModelId !== expectedActiveModelId) {
      issues.push(
        `Active model ID mismatch: expected "${expectedActiveModelId}", found "${String(actualActiveModelId)}".`
      );
    }
    if (!activeStruct.valid) {
      for (const msg of activeStruct.issues) {
        issues.push(`Active model invalid: ${msg}`);
      }
    }
    const activeModelValid =
      this.loadDiagnostics.fileExists &&
      this.loadDiagnostics.parseSucceeded &&
      actualActiveModelId === expectedActiveModelId &&
      activeStruct.valid;

    const legacy = this.state.legacyPhase2Model ?? null;
    const legacyStruct = isStructurallyValidRandomForestModel(legacy, {
      requirePhase3Report: false,
    });
    const actualLegacyModelId = legacy?.id ?? null;
    if (actualLegacyModelId !== expectedLegacyModelId) {
      issues.push(
        `Legacy model ID mismatch: expected "${expectedLegacyModelId}", found "${String(actualLegacyModelId)}".`
      );
    }
    if (!legacyStruct.valid) {
      for (const msg of legacyStruct.issues) {
        issues.push(`Legacy model invalid: ${msg}`);
      }
    }
    const legacyModelValid =
      this.loadDiagnostics.fileExists &&
      this.loadDiagnostics.parseSucceeded &&
      actualLegacyModelId === expectedLegacyModelId &&
      legacyStruct.valid;

    const status: PredictiveModelIntegrityReport['status'] =
      activeModelValid && legacyModelValid
        ? 'verified'
        : activeModelValid
          ? 'degraded'
          : 'invalid';

    return {
      status,
      fileExists: this.loadDiagnostics.fileExists,
      jsonValid: this.loadDiagnostics.parseSucceeded,
      loadError: this.loadDiagnostics.loadError,
      expectedActiveModelId,
      actualActiveModelId,
      activeModelValid,
      activeTreeCount: Array.isArray(active?.trees) ? active.trees.length : 0,
      activePipelineVersion: active?.cal01Report?.validationPipelineVersion ?? null,
      expectedLegacyModelId,
      actualLegacyModelId,
      legacyModelValid,
      legacyTreeCount: Array.isArray(legacy?.trees) ? legacy.trees.length : 0,
      issues,
      publicSummary: {
        status,
        activeModelId: actualActiveModelId,
        activeModelValid,
        legacyModelId: actualLegacyModelId,
        legacyModelValid,
      },
    };
  }

  getState(): PersistedPredictiveState {
    return this.state;
  }

  saveDataset(report: DatasetQualityReport, records: PreparedRecord[]): PersistedPredictiveState {
    this.state.datasetReport = report;
    // Cap stored rows at 5,000 for clean JSON persistence
    this.state.preparedRecords = records.slice(0, 5000);
    this.state.historicalGrid = buildHistoricalGridFromRecords(records);
    this.persist();
    return this.state;
  }

  saveModel(model: TrainedRandomForestModel): PersistedPredictiveState {
    this.state.model = model;
    this.persist();
    return this.state;
  }

  saveCal01Model(
    model: TrainedRandomForestModel,
    datasetReport: DatasetQualityReport
  ): PersistedPredictiveState {
    this.state.model = model;
    this.state.datasetReport = datasetReport;
    // Intentionally avoid persisting all 12,520 raw CAL01 training rows into JSON
    this.state.preparedRecords = [];
    this.state.historicalGrid = null;
    this.persist();
    return this.state;
  }

  saveCal01Phase3Model(
    model: TrainedRandomForestModel,
    datasetReport: DatasetQualityReport
  ): PersistedPredictiveState {
    const current = this.state.model;
    const isCurrentLegacyPhase2 =
      current !== null &&
      current.datasetClassification === 'blackout_cal01_calibration' &&
      current.cal01Report?.validationPipelineVersion !== 'phase3_leakage_free_nested_v1';

    if (!this.state.legacyPhase2Model && isCurrentLegacyPhase2) {
      this.state.legacyPhase2Model = current;
    }

    this.state.model = model;
    this.state.datasetReport = datasetReport;
    // Intentionally avoid persisting all 12,520 raw CAL01 training rows into JSON
    this.state.preparedRecords = [];
    this.state.historicalGrid = null;
    this.persist();
    return this.state;
  }

  clearModel(): PersistedPredictiveState {
    this.state.model = null;
    this.persist();
    return this.state;
  }

  clearDatasetAndModel(): PersistedPredictiveState {
    this.state = createEmptyState();
    this.persist();
    return this.state;
  }
}

export const predictiveStore = new PredictiveStateStore();
