import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Worker } from 'node:worker_threads';
import { Router } from 'express';
import { DEFAULT_BLACKOUT_DIR } from '../src/blackout/datasetService.ts';
import type { BlackoutEvaluationService } from '../src/blackout/b5EvaluationService.ts';
import type {
  B5EvaluationExportSummary,
  B5ExecutionStatus,
  B5UnifiedEvaluationBundle,
} from '../src/blackout/b5Types.ts';
import type { BlackoutB5WorkerInput, BlackoutB5WorkerOutput } from './blackoutB5Worker.ts';

export interface BlackoutB5RouterOptions {
  datasetDir?: string;
  existingService?: BlackoutEvaluationService;
  /** Maximum concurrent HTTP requests allowed to queue while a cold B5 worker is running. */
  maxConcurrentWaiters?: number;
  /** Safety timeout (ms) for a single B5 evaluation worker execution. */
  workerTimeoutMs?: number;
}

export interface BlackoutB5RouterHandle {
  router: Router;
  dispose: () => Promise<void>;
  getDiagnostics: () => {
    activeWorker: boolean;
    activeWaiters: number;
    maxConcurrentWaiters: number;
    status: B5ExecutionStatus;
    hasCachedResult: boolean;
  };
}

class B5BusyError extends Error {
  readonly statusCode = 503;
  readonly code = 'B5_EVALUATION_BUSY';
  readonly retryAfterSeconds = 15;

  constructor(message: string) {
    super(message);
    this.name = 'B5BusyError';
  }
}

interface WorkerEvaluationResult {
  bundle: B5UnifiedEvaluationBundle;
  summary: B5EvaluationExportSummary | null;
  durationMs: number;
}

export function resolveB5WorkerScriptUrl(): URL {
  const relativeUrl = new URL('./blackoutB5Worker.ts', import.meta.url);
  try {
    if (fs.existsSync(fileURLToPath(relativeUrl))) {
      return relativeUrl;
    }
  } catch {
    // Fall through to cwd-based lookup for bundled serverless deployments
  }
  const cwdCandidate = path.resolve(process.cwd(), 'server', 'blackoutB5Worker.ts');
  if (fs.existsSync(cwdCandidate)) {
    return pathToFileURL(cwdCandidate);
  }
  return relativeUrl;
}

const WORKER_SCRIPT_URL = resolveB5WorkerScriptUrl();
const DEFAULT_MAX_CONCURRENT_WAITERS = 20;
const DEFAULT_B5_WORKER_TIMEOUT_MS = 240_000;

function runEvaluationInWorker(
  datasetDir: string,
  generatedAtIso: string,
  workerTimeoutMs: number,
  onWorkerCreated?: (worker: Worker) => void,
  onWorkerSettled?: (worker: Worker) => void
): Promise<WorkerEvaluationResult> {
  return new Promise((resolve, reject) => {
    const workerData: BlackoutB5WorkerInput = { datasetDir, generatedAtIso };
    const worker = new Worker(WORKER_SCRIPT_URL, { workerData });
    onWorkerCreated?.(worker);
    let settled = false;

    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        onWorkerSettled?.(worker);
        void worker.terminate();
        reject(new Error(`Stage B5 evaluation worker timed out after ${workerTimeoutMs} ms.`));
      }
    }, workerTimeoutMs);

    const finish = (): void => {
      clearTimeout(timer);
      onWorkerSettled?.(worker);
    };

    worker.on('message', (msg: BlackoutB5WorkerOutput) => {
      if (settled) return;
      settled = true;
      finish();
      if (msg.ok) {
        resolve({
          bundle: msg.bundle,
          summary: msg.summary,
          durationMs: msg.durationMs,
        });
      } else {
        reject(new Error(msg.error));
      }
    });

    worker.on('error', (err) => {
      if (!settled) {
        settled = true;
        finish();
        reject(err);
      }
    });

    worker.on('exit', (code) => {
      if (!settled) {
        settled = true;
        finish();
        reject(new Error(`Stage B5 evaluation worker exited unexpectedly with code ${code}.`));
      }
    });
  });
}

function classifyErrorStatus(msg: string): number {
  return msg.includes('not found') || msg.includes('Missing required') ? 503 : 500;
}

/**
 * Strictly read-only Express router for THE BLACKOUT Stage B5.4 Unified Evaluation.
 * - Loads datasets/blackout/ offline without mutating any CSV files or .data/ stores.
 * - Runs heavy cold/recompute evaluations off the Express event loop via worker_threads
 *   so /status remains immediately responsive and concurrent requests share a single run.
 * - Caches the completed evaluation bundle and summary in memory for fast reuse.
 */
export function createBlackoutB5Controller(
  options?: BlackoutB5RouterOptions
): BlackoutB5RouterHandle {
  const router = Router();
  const datasetDir = options?.datasetDir ?? DEFAULT_BLACKOUT_DIR;
  const injectedService = options?.existingService ?? null;
  const maxConcurrentWaiters = Math.max(
    1,
    Math.floor(options?.maxConcurrentWaiters ?? DEFAULT_MAX_CONCURRENT_WAITERS)
  );
  const workerTimeoutMs = Math.max(
    5_000,
    Math.floor(options?.workerTimeoutMs ?? DEFAULT_B5_WORKER_TIMEOUT_MS)
  );

  let status: B5ExecutionStatus = injectedService ? injectedService.getStatus().status : 'idle';
  let cachedBundle: B5UnifiedEvaluationBundle | null = injectedService
    ? injectedService.getCachedEvaluation()
    : null;
  let cachedSummary: B5EvaluationExportSummary | null =
    injectedService && cachedBundle && cachedBundle.status === 'completed'
      ? injectedService.buildExportSummary()
      : null;
  let initError: string | null = null;
  let lastRunAtIso: string | null = injectedService
    ? injectedService.getStatus().lastRunAtIso
    : null;
  let lastDurationMs: number | null = injectedService
    ? injectedService.getStatus().durationMs
    : null;
  let inFlight: Promise<B5UnifiedEvaluationBundle> | null = null;
  let activeWorker: Worker | null = null;
  let activeWaiters = 0;

  const executeOrJoin = async (forceRecompute = false): Promise<B5UnifiedEvaluationBundle> => {
    if (!forceRecompute && cachedBundle && cachedBundle.status === 'completed') {
      return cachedBundle;
    }
    if (inFlight) {
      if (activeWaiters >= maxConcurrentWaiters) {
        throw new B5BusyError(
          'Stage B5 evaluation is currently computing for other concurrent requests. Please retry shortly.'
        );
      }
      activeWaiters++;
      try {
        return await inFlight;
      } finally {
        activeWaiters = Math.max(0, activeWaiters - 1);
      }
    }

    if (injectedService) {
      const generatedAtIso = new Date().toISOString();
      status = 'running';
      initError = null;
      const runPromise = Promise.resolve().then(() => {
        const startedAt = Date.now();
        const bundle = injectedService.runEvaluation({
          forceRecompute,
          generatedAtIso,
        });
        cachedBundle = bundle;
        cachedSummary =
          bundle.status === 'completed'
            ? injectedService.buildExportSummary(generatedAtIso)
            : null;
        status = bundle.status;
        initError = bundle.errorMessage;
        lastRunAtIso = generatedAtIso;
        lastDurationMs = Math.max(0, Date.now() - startedAt);
        return bundle;
      });
      inFlight = runPromise;
      try {
        return await runPromise;
      } finally {
        if (inFlight === runPromise) {
          inFlight = null;
        }
      }
    }

    if (!fs.existsSync(datasetDir)) {
      const msg = `BLACKOUT dataset directory not found: ${datasetDir}`;
      status = 'failed';
      initError = msg;
      throw new Error(msg);
    }

    const generatedAtIso = new Date().toISOString();
    status = 'running';
    initError = null;

    const runPromise = runEvaluationInWorker(
      datasetDir,
      generatedAtIso,
      workerTimeoutMs,
      (w) => {
        activeWorker = w;
      },
      (w) => {
        if (activeWorker === w) {
          activeWorker = null;
        }
      }
    )
      .then((result) => {
        cachedBundle = result.bundle;
        cachedSummary = result.summary;
        status = result.bundle.status;
        initError = result.bundle.errorMessage;
        lastRunAtIso = generatedAtIso;
        lastDurationMs = result.durationMs;
        return result.bundle;
      })
      .catch((err) => {
        const msg = err instanceof Error ? err.message : String(err);
        status = 'failed';
        initError = msg;
        throw err;
      });

    inFlight = runPromise;
    activeWaiters++;
    try {
      return await runPromise;
    } finally {
      activeWaiters = Math.max(0, activeWaiters - 1);
      if (inFlight === runPromise) {
        inFlight = null;
      }
    }
  };

  const sendRouteError = (
    res: import('express').Response,
    err: unknown,
    fallbackMsg: string
  ): void => {
    if (res.headersSent || res.writableEnded) return;
    if (err instanceof B5BusyError) {
      res.setHeader('Retry-After', String(err.retryAfterSeconds));
      res.status(err.statusCode).json({
        ok: false,
        code: err.code,
        error: err.message,
      });
      return;
    }
    const msg = err instanceof Error ? err.message : fallbackMsg;
    res.status(classifyErrorStatus(msg)).json({
      ok: false,
      error: msg,
    });
  };

  router.get('/status', (_req, res) => {
    const datasetPresent = fs.existsSync(datasetDir);
    if (injectedService && !inFlight) {
      res.json({
        ok: true,
        datasetPresent,
        ...injectedService.getStatus(),
      });
      return;
    }
    res.json({
      ok: true,
      datasetPresent,
      status,
      runId: cachedBundle?.metadata.runId ?? null,
      errorMessage: initError,
      lastRunAtIso,
      durationMs: lastDurationMs,
      hasCachedResult: cachedBundle !== null && cachedBundle.status === 'completed',
    });
  });

  router.get('/evaluation', async (_req, res) => {
    try {
      const evaluation = await executeOrJoin(false);
      if (res.headersSent || res.writableEnded) return;
      if (evaluation.status === 'failed') {
        res.status(500).json({
          ok: false,
          error: evaluation.errorMessage ?? 'Stage B5 evaluation failed.',
          evaluation,
        });
        return;
      }
      res.json({
        ok: true,
        evaluation,
      });
    } catch (err) {
      sendRouteError(res, err, 'Unable to execute Stage B5 evaluation.');
    }
  });

  router.post('/run', async (_req, res) => {
    try {
      const evaluation = await executeOrJoin(true);
      if (res.headersSent || res.writableEnded) return;
      if (evaluation.status === 'failed') {
        res.status(500).json({
          ok: false,
          error: evaluation.errorMessage ?? 'Stage B5 evaluation failed.',
          evaluation,
        });
        return;
      }
      res.json({
        ok: true,
        evaluation,
      });
    } catch (err) {
      sendRouteError(res, err, 'Unable to run Stage B5 evaluation.');
    }
  });

  router.get('/export.json', async (_req, res) => {
    try {
      const evaluation = await executeOrJoin(false);
      if (res.headersSent || res.writableEnded) return;
      if (evaluation.status !== 'completed' || !evaluation.report) {
        res.status(500).json({
          ok: false,
          error: evaluation.errorMessage ?? 'Evaluation report unavailable for export.',
        });
        return;
      }
      const payload = {
        schemaVersion: evaluation.metadata.evaluationVersion,
        exportedAtIso: new Date().toISOString(),
        metadata: evaluation.metadata,
        executiveSummary: evaluation.executiveSummary,
        report: evaluation.report,
        visualizationPayload: evaluation.visualizationPayload,
      };
      const jsonText = JSON.stringify(payload, null, 2);
      const filename = `blackout_b5_evaluation_${evaluation.metadata.runId}.json`;
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
      res.send(jsonText);
    } catch (err) {
      sendRouteError(res, err, 'Failed to export evaluation JSON.');
    }
  });

  router.get('/summary.json', async (_req, res) => {
    try {
      const evaluation = await executeOrJoin(false);
      if (res.headersSent || res.writableEnded) return;
      if (evaluation.status !== 'completed' || !cachedSummary) {
        res.status(500).json({
          ok: false,
          error: evaluation.errorMessage ?? 'Evaluation summary unavailable for export.',
        });
        return;
      }
      const summaryPayload: B5EvaluationExportSummary = {
        ...cachedSummary,
        exportedAtIso: new Date().toISOString(),
      };
      const jsonText = JSON.stringify(summaryPayload, null, 2);
      const filename = `blackout_b5_summary_${evaluation.metadata.runId}.json`;
      res.setHeader('Content-Type', 'application/json; charset=utf-8');
      res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
      res.send(jsonText);
    } catch (err) {
      sendRouteError(res, err, 'Failed to export evaluation summary.');
    }
  });

  const dispose = async (): Promise<void> => {
    const worker = activeWorker;
    activeWorker = null;
    if (worker) {
      await worker.terminate();
    }
  };

  return {
    router,
    dispose,
    getDiagnostics: () => ({
      activeWorker: activeWorker !== null,
      activeWaiters,
      maxConcurrentWaiters,
      status,
      hasCachedResult: cachedBundle !== null && cachedBundle.status === 'completed',
    }),
  };
}

export function createBlackoutB5Router(options?: BlackoutB5RouterOptions): Router {
  return createBlackoutB5Controller(options).router;
}
