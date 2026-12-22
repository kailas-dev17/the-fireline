import { parentPort, workerData } from 'node:worker_threads';
import { loadBlackoutDatasetFromDir } from '../src/blackout/datasetService.ts';
import { createBlackoutEvaluationService } from '../src/blackout/b5EvaluationService.ts';
import type {
  B5EvaluationExportSummary,
  B5UnifiedEvaluationBundle,
} from '../src/blackout/b5Types.ts';

export interface BlackoutB5WorkerInput {
  datasetDir: string;
  generatedAtIso: string;
}

export type BlackoutB5WorkerOutput =
  | {
      ok: true;
      bundle: B5UnifiedEvaluationBundle;
      summary: B5EvaluationExportSummary | null;
      durationMs: number;
    }
  | {
      ok: false;
      error: string;
    };

/**
 * Off-main-thread read-only worker for THE BLACKOUT Stage B5 unified evaluation.
 * Executes the exact unmodified B1–B5.4 pipeline without blocking Express's HTTP event loop.
 */
if (parentPort) {
  const { datasetDir, generatedAtIso } = workerData as BlackoutB5WorkerInput;
  const startedAt = Date.now();
  try {
    const ds = loadBlackoutDatasetFromDir(datasetDir);
    const svc = createBlackoutEvaluationService({ datasetService: ds });
    const bundle = svc.runEvaluation({
      forceRecompute: true,
      generatedAtIso,
    });
    const summary =
      bundle.status === 'completed' ? svc.buildExportSummary(generatedAtIso) : null;
    const output: BlackoutB5WorkerOutput = {
      ok: true,
      bundle,
      summary,
      durationMs: Math.max(0, Date.now() - startedAt),
    };
    parentPort.postMessage(output);
  } catch (err) {
    const output: BlackoutB5WorkerOutput = {
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
    parentPort.postMessage(output);
  }
}
