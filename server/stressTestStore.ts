import fs from 'fs';
import path from 'path';
import type { StressTestBatchRecord } from '../src/stressTesting/types.ts';

const DATA_DIR = path.resolve(process.cwd(), '.data');
const STRESS_TESTS_FILE = path.join(DATA_DIR, 'stress-tests-store.json');
const MAX_STORED_BATCHES = 20;

export interface PersistedStressTestState {
  schemaVersion: number;
  batches: StressTestBatchRecord[];
  lastUpdatedAt: string;
}

export class StressTestStore {
  private state: PersistedStressTestState;
  private readonly filePath: string;

  constructor(filePath: string = STRESS_TESTS_FILE) {
    this.filePath = path.resolve(filePath);
    this.state = this.load();
  }

  private load(): PersistedStressTestState {
    try {
      if (fs.existsSync(this.filePath)) {
        const raw = fs.readFileSync(this.filePath, 'utf-8');
        const parsed = JSON.parse(raw) as Partial<PersistedStressTestState>;
        return {
          schemaVersion: typeof parsed.schemaVersion === 'number' ? parsed.schemaVersion : 1,
          batches: Array.isArray(parsed.batches) ? parsed.batches : [],
          lastUpdatedAt:
            typeof parsed.lastUpdatedAt === 'string'
              ? parsed.lastUpdatedAt
              : new Date().toISOString(),
        };
      }
    } catch {
      // Recover cleanly with empty store if file is unreadable
    }
    return {
      schemaVersion: 1,
      batches: [],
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
      console.error('Failed to persist stress-test store:', err);
    }
  }

  list(): PersistedStressTestState {
    return this.state;
  }

  add(batch: StressTestBatchRecord): PersistedStressTestState {
    const filtered = this.state.batches.filter((b) => b.id !== batch.id);
    this.state.batches = [batch, ...filtered].slice(0, MAX_STORED_BATCHES);
    this.save();
    return this.state;
  }

  remove(id: string): { deleted: boolean; state: PersistedStressTestState } {
    const prev = this.state.batches.length;
    this.state.batches = this.state.batches.filter((b) => b.id !== id);
    const deleted = this.state.batches.length !== prev;
    if (deleted) this.save();
    return { deleted, state: this.state };
  }
}

export const stressTestStore = new StressTestStore();
