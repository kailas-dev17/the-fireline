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

function createEmptyState(): PersistedPredictiveState {
  return {
    model: null,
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

class PredictiveStateStore {
  private state: PersistedPredictiveState;

  constructor() {
    this.state = this.load();
  }

  private load(): PersistedPredictiveState {
    try {
      if (fs.existsSync(PREDICTIVE_FILE)) {
        const raw = fs.readFileSync(PREDICTIVE_FILE, 'utf-8');
        const parsed = JSON.parse(raw) as PersistedPredictiveState;
        if (parsed && typeof parsed === 'object') {
          return {
            model: parsed.model ?? null,
            datasetReport: parsed.datasetReport ?? null,
            preparedRecords: Array.isArray(parsed.preparedRecords) ? parsed.preparedRecords : [],
            historicalGrid: Array.isArray(parsed.historicalGrid) ? parsed.historicalGrid : null,
            lastUpdatedAt: parsed.lastUpdatedAt ?? new Date().toISOString(),
          };
        }
      }
    } catch {
      // Fall back safely to empty untrained state
    }
    return createEmptyState();
  }

  private persist(): void {
    this.state.lastUpdatedAt = new Date().toISOString();
    try {
      if (!fs.existsSync(DATA_DIR)) {
        fs.mkdirSync(DATA_DIR, { recursive: true });
      }
      fs.writeFileSync(PREDICTIVE_FILE, JSON.stringify(this.state), 'utf-8');
    } catch {
      // Keep running in memory if read-only
    }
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
