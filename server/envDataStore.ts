import fs from 'fs';
import path from 'path';
import type {
  EnvDatasetAsset,
  OfflineScenarioAsset,
  PersistedEnvDataState,
} from '../src/envData/types.ts';

const DATA_DIR = path.resolve(process.cwd(), '.data');
const ENV_DATA_FILE = path.join(DATA_DIR, 'env-data-store.json');
const MAX_STORED_DATASETS = 20;
const MAX_STORED_SCENARIOS = 30;
const SCHEMA_VERSION = 1;

export class EnvDataStore {
  private state: PersistedEnvDataState;
  private readonly filePath: string;

  constructor(filePath: string = ENV_DATA_FILE) {
    this.filePath = path.resolve(filePath);
    this.state = this.load();
  }

  private load(): PersistedEnvDataState {
    try {
      if (fs.existsSync(this.filePath)) {
        const raw = fs.readFileSync(this.filePath, 'utf-8');
        const parsed = JSON.parse(raw) as Partial<PersistedEnvDataState>;
        return {
          schemaVersion:
            typeof parsed.schemaVersion === 'number' ? parsed.schemaVersion : SCHEMA_VERSION,
          datasets: Array.isArray(parsed.datasets) ? parsed.datasets : [],
          scenarios: Array.isArray(parsed.scenarios) ? parsed.scenarios : [],
          lastUpdatedAt:
            typeof parsed.lastUpdatedAt === 'string'
              ? parsed.lastUpdatedAt
              : new Date().toISOString(),
        };
      }
    } catch {
      // Recover cleanly with empty store if JSON is corrupted
    }
    return {
      schemaVersion: SCHEMA_VERSION,
      datasets: [],
      scenarios: [],
      lastUpdatedAt: new Date().toISOString(),
    };
  }

  private save() {
    try {
      const dir = path.dirname(this.filePath);
      if (!fs.existsSync(dir)) {
        fs.mkdirSync(dir, { recursive: true });
      }
      this.state.lastUpdatedAt = new Date().toISOString();
      const tmpPath = `${this.filePath}.tmp-${process.pid}`;
      fs.writeFileSync(tmpPath, JSON.stringify(this.state, null, 2), 'utf-8');
      fs.renameSync(tmpPath, this.filePath);
    } catch (err) {
      console.error('Failed to persist environmental data store:', err);
    }
  }

  list(): PersistedEnvDataState {
    return this.state;
  }

  getDataset(id: string): EnvDatasetAsset | null {
    return this.state.datasets.find((d) => d.id === id) ?? null;
  }

  upsertDataset(asset: EnvDatasetAsset): PersistedEnvDataState {
    const filtered = this.state.datasets.filter((d) => d.id !== asset.id);
    this.state.datasets = [asset, ...filtered].slice(0, MAX_STORED_DATASETS);
    this.save();
    return this.state;
  }

  removeDataset(id: string): { deleted: boolean; state: PersistedEnvDataState } {
    const prev = this.state.datasets.length;
    this.state.datasets = this.state.datasets.filter((d) => d.id !== id);
    const deleted = this.state.datasets.length !== prev;
    if (deleted) this.save();
    return { deleted, state: this.state };
  }

  getScenario(id: string): OfflineScenarioAsset | null {
    return this.state.scenarios.find((s) => s.config.id === id) ?? null;
  }

  upsertScenario(asset: OfflineScenarioAsset): PersistedEnvDataState {
    const filtered = this.state.scenarios.filter((s) => s.config.id !== asset.config.id);
    this.state.scenarios = [asset, ...filtered].slice(0, MAX_STORED_SCENARIOS);
    this.save();
    return this.state;
  }

  removeScenario(id: string): { deleted: boolean; state: PersistedEnvDataState } {
    const prev = this.state.scenarios.length;
    this.state.scenarios = this.state.scenarios.filter((s) => s.config.id !== id);
    const deleted = this.state.scenarios.length !== prev;
    if (deleted) this.save();
    return { deleted, state: this.state };
  }
}

export const envDataStore = new EnvDataStore();
