import fs from 'fs';
import path from 'path';
import type {
  ExperimentRecord,
  MultiSeedExperimentRecord,
} from '../src/optimization/types.ts';

interface PersistedExperimentsState {
  experiments: ExperimentRecord[];
  multiSeedExperiments: MultiSeedExperimentRecord[];
  lastUpdatedAt: string;
}

const DATA_DIR = path.resolve(process.cwd(), '.data');
const EXPERIMENTS_FILE = path.join(DATA_DIR, 'experiments-store.json');
const MAX_STORED_EXPERIMENTS = 40;
const MAX_STORED_MULTI_SEED = 25;

export class ExperimentStore {
  private state: PersistedExperimentsState;
  private readonly filePath: string;

  constructor(filePath: string = EXPERIMENTS_FILE) {
    this.filePath = path.resolve(filePath);
    this.state = this.load();
  }

  private load(): PersistedExperimentsState {
    try {
      if (fs.existsSync(this.filePath)) {
        const raw = fs.readFileSync(this.filePath, 'utf-8');
        const parsed = JSON.parse(raw) as Partial<PersistedExperimentsState>;
        return {
          experiments: Array.isArray(parsed.experiments) ? parsed.experiments : [],
          multiSeedExperiments: Array.isArray(parsed.multiSeedExperiments)
            ? parsed.multiSeedExperiments
            : [],
          lastUpdatedAt:
            typeof parsed.lastUpdatedAt === 'string'
              ? parsed.lastUpdatedAt
              : new Date().toISOString(),
        };
      }
    } catch {
      // Recover with empty history if store file is malformed
    }
    return {
      experiments: [],
      multiSeedExperiments: [],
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
      console.error('Failed to persist experiment history:', err);
    }
  }

  list(): PersistedExperimentsState {
    return this.state;
  }

  add(record: ExperimentRecord): PersistedExperimentsState {
    const filtered = this.state.experiments.filter((e) => e.id !== record.id);
    this.state.experiments = [record, ...filtered].slice(0, MAX_STORED_EXPERIMENTS);
    this.save();
    return this.state;
  }

  remove(id: string): { deleted: boolean; state: PersistedExperimentsState } {
    const prevLen = this.state.experiments.length;
    this.state.experiments = this.state.experiments.filter((e) => e.id !== id);
    const deleted = this.state.experiments.length !== prevLen;
    if (deleted) this.save();
    return { deleted, state: this.state };
  }

  clear(): PersistedExperimentsState {
    this.state.experiments = [];
    this.save();
    return this.state;
  }

  listMultiSeed(): {
    multiSeedExperiments: MultiSeedExperimentRecord[];
    lastUpdatedAt: string;
  } {
    return {
      multiSeedExperiments: this.state.multiSeedExperiments,
      lastUpdatedAt: this.state.lastUpdatedAt,
    };
  }

  addMultiSeed(record: MultiSeedExperimentRecord): {
    multiSeedExperiments: MultiSeedExperimentRecord[];
    lastUpdatedAt: string;
  } {
    const filtered = this.state.multiSeedExperiments.filter((e) => e.id !== record.id);
    this.state.multiSeedExperiments = [record, ...filtered].slice(0, MAX_STORED_MULTI_SEED);
    this.save();
    return this.listMultiSeed();
  }

  removeMultiSeed(id: string): {
    deleted: boolean;
    multiSeedExperiments: MultiSeedExperimentRecord[];
    lastUpdatedAt: string;
  } {
    const prevLen = this.state.multiSeedExperiments.length;
    this.state.multiSeedExperiments = this.state.multiSeedExperiments.filter((e) => e.id !== id);
    const deleted = this.state.multiSeedExperiments.length !== prevLen;
    if (deleted) this.save();
    return { deleted, ...this.listMultiSeed() };
  }

  clearMultiSeed(): {
    multiSeedExperiments: MultiSeedExperimentRecord[];
    lastUpdatedAt: string;
  } {
    this.state.multiSeedExperiments = [];
    this.save();
    return this.listMultiSeed();
  }
}

export const experimentStore = new ExperimentStore();

