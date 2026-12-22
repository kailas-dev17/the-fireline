import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Worker } from 'node:worker_threads';
import { Router } from 'express';
import { DEFAULT_BLACKOUT_DIR } from '../src/blackout/datasetService.ts';
import { BLACKOUT_GRID_SIZE } from '../src/blackout/types.ts';
import type {
  BlackoutIntelligenceCatalogPayload,
  BlackoutIntelligenceCellPayload,
  BlackoutIntelligenceCheckpointPayload,
  BlackoutIntelligenceWorkerConfig,
  BlackoutIntelligenceWorkerErrorCode,
  BlackoutIntelligenceWorkerRequest,
  BlackoutIntelligenceWorkerResponse,
} from './blackoutIntelligenceWorker.ts';

export interface BlackoutIntelligenceRouterOptions {
  datasetDir?: string;
  maxCacheEntries?: number;
  maxPendingRpcs?: number;
  workerScriptUrl?: URL | string;
}

export interface BlackoutIntelligenceRouterHandle {
  router: Router;
  dispose: () => Promise<void>;
  getDiagnostics: () => {
    workerActive: boolean;
    workerSpawnCount: number;
    inFlightCount: number;
    pendingRpcCount: number;
    maxPendingRpcs: number;
    lastWorkerError: string | null;
    maxCacheEntries: number;
  };
}

export function resolveIntelligenceWorkerScriptUrl(): URL {
  const relativeUrl = new URL('./blackoutIntelligenceWorker.ts', import.meta.url);
  try {
    if (fs.existsSync(fileURLToPath(relativeUrl))) {
      return relativeUrl;
    }
  } catch {
    // Fall through to cwd-based lookup for bundled serverless deployments
  }
  const cwdCandidate = path.resolve(process.cwd(), 'server', 'blackoutIntelligenceWorker.ts');
  if (fs.existsSync(cwdCandidate)) {
    return pathToFileURL(cwdCandidate);
  }
  return relativeUrl;
}

const DEFAULT_WORKER_URL = resolveIntelligenceWorkerScriptUrl();
const DEFAULT_MAX_CACHE_ENTRIES = 6;
const DEFAULT_MAX_PENDING_RPCS = 32;

class IntelligenceRouteError extends Error {
  readonly statusCode: number;
  readonly code: BlackoutIntelligenceWorkerErrorCode | 'WORKER_ERROR' | 'INTELLIGENCE_WORKER_BUSY';

  constructor(
    statusCode: number,
    code: BlackoutIntelligenceWorkerErrorCode | 'WORKER_ERROR' | 'INTELLIGENCE_WORKER_BUSY',
    message: string
  ) {
    super(message);
    this.statusCode = statusCode;
    this.code = code;
  }
}

function mapWorkerCodeToHttpStatus(code: BlackoutIntelligenceWorkerErrorCode): number {
  switch (code) {
    case 'INVALID_PARAMETER':
      return 400;
    case 'NOT_FOUND':
      return 404;
    case 'DATASET_UNAVAILABLE':
      return 503;
    case 'BLIND_ISOLATION_VIOLATION':
    case 'TEMPORAL_CAUSALITY_VIOLATION':
    case 'INTERNAL_ERROR':
    default:
      return 500;
  }
}

function parseRequiredStringParam(raw: unknown, name: string): string {
  if (typeof raw !== 'string') {
    throw new IntelligenceRouteError(
      400,
      'INVALID_PARAMETER',
      `Query parameter "${name}" is required and must be a single string.`
    );
  }
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new IntelligenceRouteError(
      400,
      'INVALID_PARAMETER',
      `Query parameter "${name}" cannot be empty.`
    );
  }
  return trimmed;
}

function parseStrictIntParam(
  raw: unknown,
  name: string,
  bounds?: { min: number; max: number }
): number {
  const s = parseRequiredStringParam(raw, name);
  if (!/^-?\d+$/.test(s)) {
    throw new IntelligenceRouteError(
      400,
      'INVALID_PARAMETER',
      `Query parameter "${name}" must be an integer (received "${s}").`
    );
  }
  const n = Number(s);
  if (!Number.isSafeInteger(n)) {
    throw new IntelligenceRouteError(
      400,
      'INVALID_PARAMETER',
      `Query parameter "${name}" is not a valid integer (received "${s}").`
    );
  }
  if (bounds && (n < bounds.min || n > bounds.max)) {
    throw new IntelligenceRouteError(
      400,
      'INVALID_PARAMETER',
      `Query parameter "${name}" must be between ${bounds.min} and ${bounds.max} (received ${n}).`
    );
  }
  return n;
}

/**
 * Strictly read-only Express router & persistent worker lifecycle manager for Stage I
 * BLACKOUT Predictive Intelligence (B3 current fire state + B4 30m/60m spread forecast).
 *
 * Guarantees:
 * - Lazy worker_threads initialization (zero work at Express startup).
 * - Persistent worker reuse with bounded LRU checkpoint cache.
 * - Concurrent identical HTTP requests share one in-flight worker RPC.
 * - Safe failure recovery: worker errors or unexpected exits reject all pending requests
 *   immediately and clear state so subsequent requests respawn a clean worker.
 * - Zero mutations to datasets/blackout/, .data/ stores, or existing FIRELINE state.
 */
export function createBlackoutIntelligenceController(
  options?: BlackoutIntelligenceRouterOptions
): BlackoutIntelligenceRouterHandle {
  const router = Router();
  const datasetDir = options?.datasetDir ?? DEFAULT_BLACKOUT_DIR;
  const maxCacheEntries = Math.max(
    1,
    Math.min(15, Math.floor(options?.maxCacheEntries ?? DEFAULT_MAX_CACHE_ENTRIES))
  );
  const maxPendingRpcs = Math.max(
    1,
    Math.floor(options?.maxPendingRpcs ?? DEFAULT_MAX_PENDING_RPCS)
  );
  const workerScriptUrl = options?.workerScriptUrl ?? DEFAULT_WORKER_URL;

  let worker: Worker | null = null;
  let workerSpawnCount = 0;
  let lastWorkerError: string | null = null;
  let nextRequestId = 1;

  const pendingRpc = new Map<
    number,
    {
      resolve: (res: BlackoutIntelligenceWorkerResponse) => void;
      reject: (err: Error) => void;
    }
  >();

  // Deduplicates concurrent identical requests across HTTP clients
  const inFlightRequests = new Map<string, Promise<unknown>>();

  const rejectAllPending = (err: Error): void => {
    for (const [id, entry] of pendingRpc.entries()) {
      pendingRpc.delete(id);
      entry.reject(err);
    }
    inFlightRequests.clear();
  };

  const ensureWorker = (): Worker => {
    if (worker) return worker;

    if (!fs.existsSync(datasetDir)) {
      throw new IntelligenceRouteError(
        503,
        'DATASET_UNAVAILABLE',
        `BLACKOUT dataset directory not found: ${datasetDir}`
      );
    }

    const workerData: BlackoutIntelligenceWorkerConfig = {
      datasetDir,
      maxCacheEntries,
    };

    const instance = new Worker(workerScriptUrl, { workerData });
    worker = instance;
    workerSpawnCount++;
    lastWorkerError = null;

    instance.on('message', (msg: BlackoutIntelligenceWorkerResponse) => {
      const pending = pendingRpc.get(msg.requestId);
      if (!pending) return;
      pendingRpc.delete(msg.requestId);
      pending.resolve(msg);
    });

    instance.on('error', (err) => {
      const msg = err instanceof Error ? err.message : String(err);
      lastWorkerError = msg;
      if (worker === instance) {
        worker = null;
      }
      rejectAllPending(
        new IntelligenceRouteError(
          500,
          'WORKER_ERROR',
          `BLACKOUT intelligence worker error: ${msg}`
        )
      );
    });

    instance.on('exit', (code) => {
      if (worker === instance) {
        worker = null;
      }
      if (pendingRpc.size > 0) {
        const msg = `BLACKOUT intelligence worker exited unexpectedly with code ${code}.`;
        lastWorkerError = msg;
        rejectAllPending(new IntelligenceRouteError(500, 'WORKER_ERROR', msg));
      }
    });

    return instance;
  };

  const sendWorkerRpc = (
    requestWithoutId:
      | { kind: 'catalog' }
      | { kind: 'checkpoint'; scenarioId: string; cutoffStep: number }
      | { kind: 'cell'; scenarioId: string; cutoffStep: number; x: number; y: number }
  ): Promise<BlackoutIntelligenceWorkerResponse> => {
    if (pendingRpc.size >= maxPendingRpcs) {
      return Promise.reject(
        new IntelligenceRouteError(
          503,
          'INTELLIGENCE_WORKER_BUSY',
          'BLACKOUT intelligence worker queue is at capacity. Please retry shortly.'
        )
      );
    }
    const activeWorker = ensureWorker();
    const requestId = nextRequestId++;
    const fullRequest: BlackoutIntelligenceWorkerRequest = {
      ...requestWithoutId,
      requestId,
    } as BlackoutIntelligenceWorkerRequest;

    return new Promise((resolve, reject) => {
      pendingRpc.set(requestId, { resolve, reject });
      try {
        activeWorker.postMessage(fullRequest);
      } catch (err) {
        pendingRpc.delete(requestId);
        reject(
          new IntelligenceRouteError(
            500,
            'WORKER_ERROR',
            err instanceof Error ? err.message : String(err)
          )
        );
      }
    });
  };

  const dispatchDeduplicated = <T>(
    dedupKey: string,
    fn: () => Promise<T>
  ): Promise<T> => {
    const existing = inFlightRequests.get(dedupKey);
    if (existing) {
      return existing as Promise<T>;
    }
    const promise = fn().finally(() => {
      if (inFlightRequests.get(dedupKey) === promise) {
        inFlightRequests.delete(dedupKey);
      }
    });
    inFlightRequests.set(dedupKey, promise);
    return promise;
  };

  const unwrapResponse = <T>(
    res: BlackoutIntelligenceWorkerResponse,
    expectedKind: 'catalog' | 'checkpoint' | 'cell'
  ): T => {
    if (!res.ok) {
      throw new IntelligenceRouteError(
        mapWorkerCodeToHttpStatus(res.code),
        res.code,
        res.error
      );
    }
    if (res.kind !== expectedKind) {
      throw new IntelligenceRouteError(
        500,
        'INTERNAL_ERROR',
        `Unexpected worker response kind "${res.kind}" (expected "${expectedKind}").`
      );
    }
    return res.payload as unknown as T;
  };

  const handleError = (res: import('express').Response, err: unknown): void => {
    if (res.headersSent || res.writableEnded) return;
    if (err instanceof IntelligenceRouteError) {
      if (err.code === 'INTELLIGENCE_WORKER_BUSY') {
        res.setHeader('Retry-After', '5');
      }
      res.status(err.statusCode).json({
        ok: false,
        code: err.code,
        error: err.message,
      });
      return;
    }
    res.status(500).json({
      ok: false,
      code: 'INTERNAL_ERROR',
      error: err instanceof Error ? err.message : 'Unexpected BLACKOUT intelligence error.',
    });
  };

  router.get('/catalog', async (_req, res) => {
    try {
      const payload = await dispatchDeduplicated<BlackoutIntelligenceCatalogPayload>(
        'catalog',
        async () => {
          const workerRes = await sendWorkerRpc({ kind: 'catalog' });
          return unwrapResponse<BlackoutIntelligenceCatalogPayload>(workerRes, 'catalog');
        }
      );
      if (res.headersSent || res.writableEnded) return;
      res.json({
        ok: true,
        ...payload,
      });
    } catch (err) {
      handleError(res, err);
    }
  });

  router.get('/checkpoint', async (req, res) => {
    try {
      const scenarioId = parseRequiredStringParam(req.query.scenarioId, 'scenarioId');
      const cutoffStep = parseStrictIntParam(req.query.cutoffStep, 'cutoffStep', {
        min: 0,
        max: 10000,
      });
      const dedupKey = `checkpoint::${scenarioId}::${cutoffStep}`;
      const payload = await dispatchDeduplicated<BlackoutIntelligenceCheckpointPayload>(
        dedupKey,
        async () => {
          const workerRes = await sendWorkerRpc({
            kind: 'checkpoint',
            scenarioId,
            cutoffStep,
          });
          return unwrapResponse<BlackoutIntelligenceCheckpointPayload>(
            workerRes,
            'checkpoint'
          );
        }
      );
      if (res.headersSent || res.writableEnded) return;
      res.json({
        ok: true,
        ...payload,
      });
    } catch (err) {
      handleError(res, err);
    }
  });

  router.get('/cell', async (req, res) => {
    try {
      const scenarioId = parseRequiredStringParam(req.query.scenarioId, 'scenarioId');
      const cutoffStep = parseStrictIntParam(req.query.cutoffStep, 'cutoffStep', {
        min: 0,
        max: 10000,
      });
      const x = parseStrictIntParam(req.query.x, 'x', {
        min: 0,
        max: BLACKOUT_GRID_SIZE - 1,
      });
      const y = parseStrictIntParam(req.query.y, 'y', {
        min: 0,
        max: BLACKOUT_GRID_SIZE - 1,
      });
      const dedupKey = `cell::${scenarioId}::${cutoffStep}::${x}::${y}`;
      const payload = await dispatchDeduplicated<BlackoutIntelligenceCellPayload>(
        dedupKey,
        async () => {
          const workerRes = await sendWorkerRpc({
            kind: 'cell',
            scenarioId,
            cutoffStep,
            x,
            y,
          });
          return unwrapResponse<BlackoutIntelligenceCellPayload>(workerRes, 'cell');
        }
      );
      if (res.headersSent || res.writableEnded) return;
      res.json({
        ok: true,
        ...payload,
      });
    } catch (err) {
      handleError(res, err);
    }
  });

  const dispose = async (): Promise<void> => {
    const active = worker;
    worker = null;
    if (pendingRpc.size > 0) {
      rejectAllPending(
        new IntelligenceRouteError(
          500,
          'WORKER_ERROR',
          'BLACKOUT intelligence worker disposed while requests were pending.'
        )
      );
    }
    if (active) {
      await active.terminate();
    }
  };

  return {
    router,
    dispose,
    getDiagnostics: () => ({
      workerActive: worker !== null,
      workerSpawnCount,
      inFlightCount: inFlightRequests.size,
      pendingRpcCount: pendingRpc.size,
      maxPendingRpcs,
      lastWorkerError,
      maxCacheEntries,
    }),
  };
}

export function createBlackoutIntelligenceRouter(
  options?: BlackoutIntelligenceRouterOptions
): Router {
  return createBlackoutIntelligenceController(options).router;
}
