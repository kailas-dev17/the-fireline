import fs from 'fs';
import path from 'path';
import type { AdaptionRequestLogEntry } from '../src/types/adaption.ts';

interface PersistedAdaptionLogs {
  logs: AdaptionRequestLogEntry[];
  lastUpdatedAt: string;
}

const DATA_DIR = path.resolve(process.cwd(), '.data');
const LOGS_FILE = path.join(DATA_DIR, 'adaption-log.json');
const MAX_LOGS = 40;

class AdaptionLogStore {
  private state: PersistedAdaptionLogs;

  constructor() {
    this.state = this.load();
  }

  private load(): PersistedAdaptionLogs {
    try {
      if (fs.existsSync(LOGS_FILE)) {
        const raw = fs.readFileSync(LOGS_FILE, 'utf-8');
        const parsed = JSON.parse(raw) as Partial<PersistedAdaptionLogs>;
        return {
          logs: Array.isArray(parsed.logs) ? parsed.logs : [],
          lastUpdatedAt:
            typeof parsed.lastUpdatedAt === 'string'
              ? parsed.lastUpdatedAt
              : new Date().toISOString(),
        };
      }
    } catch {
      // Recover cleanly with empty audit log
    }
    return { logs: [], lastUpdatedAt: new Date().toISOString() };
  }

  private save() {
    try {
      if (!fs.existsSync(DATA_DIR)) {
        fs.mkdirSync(DATA_DIR, { recursive: true });
      }
      this.state.lastUpdatedAt = new Date().toISOString();
      fs.writeFileSync(LOGS_FILE, JSON.stringify(this.state, null, 2), 'utf-8');
    } catch (err) {
      console.error('Failed to persist Adaption AI audit log:', err);
    }
  }

  list(): PersistedAdaptionLogs {
    return this.state;
  }

  add(entry: AdaptionRequestLogEntry): PersistedAdaptionLogs {
    this.state.logs = [entry, ...this.state.logs].slice(0, MAX_LOGS);
    this.save();
    return this.state;
  }

  clear(): PersistedAdaptionLogs {
    this.state.logs = [];
    this.save();
    return this.state;
  }
}

export const adaptionLogStore = new AdaptionLogStore();
