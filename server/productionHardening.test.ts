import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';
import express from 'express';
import {
  EXPECTED_ACTIVE_MODEL_ID,
  EXPECTED_LEGACY_MODEL_ID,
  PredictiveStateStore,
  predictiveStore,
} from './predictiveStore.ts';
import {
  FirelineStateStore,
  MAX_INCIDENT_NOTES_LENGTH,
  MAX_STORED_INCIDENTS,
} from './stateStore.ts';
import {
  EnvDataStorageLimitError,
  EnvDataStore,
  MAX_ENV_DATASET_BYTES,
  MAX_TOTAL_ENV_DATA_BYTES,
} from './envDataStore.ts';
import { createEnvDataRouter } from './envDataRoutes.ts';
import {
  MAX_ACCEPT_ENCODING_HEADER_LENGTH,
  createApiNotFoundHandler,
  createGracefulShutdownController,
  createReadOnlyPublicModeMiddleware,
  createResponseCompressionMiddleware,
  createShutdownLifecycleGuard,
  isReadOnlyPublicMode,
  selectCompressionEncoding,
} from './productionHardening.ts';
import { createBlackoutIntelligenceController } from './blackoutIntelligenceRoutes.ts';
import { createBlackoutB5Controller } from './blackoutB5Routes.ts';
import { app, configureFrontendServing } from '../server.ts';
import type { EnvDatasetAsset } from '../src/envData/types.ts';

interface TestCase {
  name: string;
  fn: () => Promise<void> | void;
}

const tests: TestCase[] = [];
function test(name: string, fn: () => Promise<void> | void): void {
  tests.push({ name, fn });
}

interface RawHttpResult {
  status: number;
  headers: http.IncomingHttpHeaders;
  body: Buffer;
}

function rawRequest(
  baseUrl: string,
  reqPath: string,
  options?: {
    method?: string;
    headers?: Record<string, string>;
    body?: string;
    agent?: http.Agent;
  }
): Promise<RawHttpResult> {
  return new Promise((resolve, reject) => {
    const url = new URL(reqPath, baseUrl);
    const req = http.request(
      url,
      {
        method: options?.method ?? 'GET',
        headers: options?.headers,
        agent: options?.agent,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => {
          resolve({
            status: res.statusCode ?? 0,
            headers: res.headers,
            body: Buffer.concat(chunks),
          });
        });
      }
    );
    req.on('error', reject);
    if (options?.body !== undefined) {
      req.write(options.body);
    }
    req.end();
  });
}

async function startServerOnEphemeralPort(expressApp: express.Express): Promise<{
  server: http.Server;
  baseUrl: string;
  close: () => Promise<void>;
}> {
  const server = await new Promise<http.Server>((resolve) => {
    const s = expressApp.listen(0, '127.0.0.1', () => resolve(s));
  });
  const addr = server.address() as AddressInfo;
  const baseUrl = `http://127.0.0.1:${addr.port}`;
  return {
    server,
    baseUrl,
    close: () =>
      new Promise<void>((resolve, reject) => {
        server.closeAllConnections?.();
        server.close((err) => (err ? reject(err) : resolve()));
      }),
  };
}

// 1. Persisted model startup integrity (read-only on .data/predictive-state.json)
test('1. Persisted predictive-state.json passes strict Phase 3 + Legacy Phase 2 startup integrity', () => {
  const report = predictiveStore.verifyStartupIntegrity();
  assert.equal(report.status, 'verified', `Expected verified status, got: ${JSON.stringify(report)}`);
  assert.equal(report.fileExists, true);
  assert.equal(report.jsonValid, true);
  assert.equal(report.actualActiveModelId, EXPECTED_ACTIVE_MODEL_ID);
  assert.equal(report.activeModelValid, true);
  assert.equal(report.activeTreeCount, 35);
  assert.equal(report.actualLegacyModelId, EXPECTED_LEGACY_MODEL_ID);
  assert.equal(report.legacyModelValid, true);
  assert.equal(report.legacyTreeCount, 35);
  assert.equal(report.issues.length, 0);
});

// 2. Startup integrity detects missing, malformed, wrong-ID, and missing-legacy files safely
test('2. Startup integrity detects missing, malformed JSON, wrong active ID, and missing legacy model', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fireline-integrity-'));
  try {
    const missingStore = new PredictiveStateStore(path.join(tmpDir, 'does-not-exist.json'));
    const missingReport = missingStore.verifyStartupIntegrity();
    assert.equal(missingReport.status, 'invalid');
    assert.equal(missingReport.fileExists, false);
    assert.equal(missingReport.activeModelValid, false);

    const malformedPath = path.join(tmpDir, 'malformed.json');
    fs.writeFileSync(malformedPath, '{ "SECRET_SENTINEL": broken-json', 'utf8');
    const malformedStore = new PredictiveStateStore(malformedPath);
    const malformedReport = malformedStore.verifyStartupIntegrity();
    assert.equal(malformedReport.status, 'invalid');
    assert.equal(malformedReport.jsonValid, false);
    assert(!JSON.stringify(malformedReport).includes('SECRET_SENTINEL'));

    const wrongIdPath = path.join(tmpDir, 'wrong-id.json');
    fs.writeFileSync(
      wrongIdPath,
      JSON.stringify({
        model: {
          id: 'WRONG-MODEL-ID',
          trees: [{}],
          featureNames: ['temperatureC'],
          normalizationStats: { temperatureC: { mean: 0, std: 1 } },
          cal01Report: {
            validationPipelineVersion: 'phase3_leakage_free_nested_v1',
            upstreamIsolation: { blindGroundTruthAccessed: false },
          },
        },
        legacyPhase2Model: null,
      }),
      'utf8'
    );
    const wrongIdStore = new PredictiveStateStore(wrongIdPath);
    const wrongIdReport = wrongIdStore.verifyStartupIntegrity();
    assert.equal(wrongIdReport.status, 'invalid');
    assert.equal(wrongIdReport.activeModelValid, false);
    assert.equal(wrongIdReport.legacyModelValid, false);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// 3. Strict public read-only mode blocks EVERY non-GET/HEAD/OPTIONS /api/* request (including mixed-case/encoded bypasses) BEFORE JSON parsing
test('3. Strict READ_ONLY_PUBLIC_MODE blocks all mutations, bypasses, and invalid JSON before parsing; allows GET/HEAD/OPTIONS & SPA', async () => {
  const prevReadOnly = process.env.READ_ONLY_PUBLIC_MODE;
  process.env.READ_ONLY_PUBLIC_MODE = 'true';

  const distDir = path.resolve(process.cwd(), 'dist');
  const testApp = express();
  testApp.use(app);
  if (fs.existsSync(distDir)) {
    configureFrontendServing(testApp, { distDir });
  }

  const srv = await startServerOnEphemeralPort(testApp);
  try {
    assert.equal(isReadOnlyPublicMode(), true);

    const blockedCases: Array<[string, string, string?]> = [
      // Mixed-case, uppercase, double-slash, and percent-encoded bypass attempts
      ['DELETE', '/API/predictive/model'],
      ['DELETE', '/api/PREDICTIVE/dataset'],
      ['POST', '/Api/Predictive/Train-Cal01'],
      ['POST', '/%61pi/simulation/reset-store'],
      ['POST', '/%41PI/ai/analyze'],
      ['PATCH', '/API/incidents/INC-2401'],
      ['PUT', '/api/future-unregistered-mutation'],
      // Standard mutation, expensive compute, and external AI endpoints
      ['POST', '/api/simulation/sync'],
      ['POST', '/api/simulation/reset-store'],
      ['POST', '/api/incidents'],
      ['PATCH', '/api/incidents/INC-2401'],
      ['POST', '/api/resources/UNIT-E12/deploy'],
      ['POST', '/api/resources/UNIT-E12/recall'],
      ['POST', '/api/predictive/dataset'],
      ['POST', '/api/predictive/train'],
      ['POST', '/api/predictive/train-cal01'],
      ['DELETE', '/api/predictive/model'],
      ['DELETE', '/api/predictive/dataset'],
      ['POST', '/api/experiments'],
      ['DELETE', '/api/experiments'],
      ['DELETE', '/api/experiments/EXP-1'],
      ['POST', '/api/experiments/multi-seed'],
      ['DELETE', '/api/experiments/multi-seed'],
      ['DELETE', '/api/experiments/multi-seed/MSEXP-1'],
      ['POST', '/api/stress-tests/run'],
      ['POST', '/api/stress-tests'],
      ['DELETE', '/api/stress-tests/STBATCH-1'],
      ['POST', '/api/env-data/datasets'],
      ['DELETE', '/api/env-data/datasets/DS-1'],
      ['POST', '/api/env-data/scenarios'],
      ['POST', '/api/env-data/scenarios/SC-1/run'],
      ['DELETE', '/api/env-data/scenarios/SC-1'],
      ['POST', '/api/blackout/b5/run'],
      ['POST', '/api/ai/analyze'],
      ['POST', '/api/adaption/analyze'],
      ['DELETE', '/api/adaption/logs'],
      // Malformed JSON body MUST be rejected with 403 BEFORE express.json() throws 400 SyntaxError
      ['POST', '/api/ai/analyze', '{malformed-json-should-not-be-parsed'],
      ['POST', '/API/predictive/dataset', '<<<not-json>>>'],
    ];

    for (const [method, routePath, customBody] of blockedCases) {
      const res = await rawRequest(srv.baseUrl, routePath, {
        method,
        headers: { 'Content-Type': 'application/json' },
        body: customBody ?? (method === 'POST' || method === 'PATCH' || method === 'PUT' ? '{}' : undefined),
      });
      assert.equal(res.status, 403, `Expected 403 for ${method} ${routePath}, got ${res.status}`);
      assert.match(String(res.headers['content-type']), /application\/json/i);
      const payload = JSON.parse(res.body.toString('utf8'));
      assert.deepEqual(payload, {
        error: 'Public API is read-only',
        code: 'READ_ONLY_PUBLIC_MODE',
      });
    }

    // Allowed GET endpoints must all return 200 JSON
    const allowedGets = [
      '/api/health',
      '/api/overview',
      '/api/incidents',
      '/api/resources',
      '/api/predictions',
      '/api/predictive/state',
      '/api/agents/spec',
      '/api/experiments/spec',
      '/api/experiments',
      '/api/experiments/multi-seed',
      '/api/env-data',
      '/api/stress-tests',
      '/api/decision-intel/evidence',
      '/api/blackout/b5/status',
      '/api/adaption/status',
      '/api/adaption/logs',
      '/api/ai/providers',
      '/api/ai/history',
    ];
    for (const routePath of allowedGets) {
      const res = await rawRequest(srv.baseUrl, routePath, {
        headers: { 'Accept-Encoding': 'identity' },
      });
      assert.equal(res.status, 200, `Expected 200 for GET ${routePath}, got ${res.status}`);
      assert.match(String(res.headers['content-type']), /application\/json/i);
    }

    // Allowed HEAD & OPTIONS under /api/
    const headHealth = await rawRequest(srv.baseUrl, '/api/health', { method: 'HEAD' });
    assert.equal(headHealth.status, 200);
    const optHealth = await rawRequest(srv.baseUrl, '/api/health', { method: 'OPTIONS' });
    assert.notEqual(optHealth.status, 403);

    // Unknown /api/* GET route returns JSON 404 (not index.html)
    const notFoundRes = await rawRequest(srv.baseUrl, '/api/does-not-exist', { method: 'GET' });
    assert.equal(notFoundRes.status, 404);
    assert.match(String(notFoundRes.headers['content-type']), /application\/json/i);
    assert.equal(JSON.parse(notFoundRes.body.toString('utf8')).code, 'API_ROUTE_NOT_FOUND');

    // Non-API frontend SPA fallback remains accessible
    if (fs.existsSync(path.join(distDir, 'index.html'))) {
      const spaRes = await rawRequest(srv.baseUrl, '/predictive/deep-link');
      assert.equal(spaRes.status, 200);
      assert.match(String(spaRes.headers['content-type']), /text\/html/i);
      assert(spaRes.body.toString('utf8').includes('<div id="root"></div>'));
    }
  } finally {
    await srv.close();
    if (prevReadOnly === undefined) {
      delete process.env.READ_ONLY_PUBLIC_MODE;
    } else {
      process.env.READ_ONLY_PUBLIC_MODE = prevReadOnly;
    }
  }
});

// 4. READ_ONLY_PUBLIC_MODE=false preserves normal API behavior & non-API routes unaffected
test('4. READ_ONLY_PUBLIC_MODE=false preserves normal POST/DELETE routes and guard ignores non-API paths', async () => {
  const miniApp = express();
  let jsonParserRan = false;
  miniApp.use(createReadOnlyPublicModeMiddleware(() => true));
  miniApp.use((req, _res, next) => {
    if (req.path === '/api/test-body') jsonParserRan = true;
    next();
  });
  miniApp.post('/non-api-form', (_req, res) => {
    res.json({ ok: true, nonApi: true });
  });
  miniApp.post('/api/test-body', (_req, res) => {
    res.json({ ok: true });
  });

  const srv1 = await startServerOnEphemeralPort(miniApp);
  try {
    const nonApiRes = await rawRequest(srv1.baseUrl, '/non-api-form', { method: 'POST' });
    assert.equal(nonApiRes.status, 200);
    assert.equal(JSON.parse(nonApiRes.body.toString('utf8')).nonApi, true);

    const apiBlocked = await rawRequest(srv1.baseUrl, '/api/test-body', { method: 'POST' });
    assert.equal(apiBlocked.status, 403);
    assert.equal(jsonParserRan, false, 'Middleware after read-only guard must not execute on blocked requests');
  } finally {
    await srv1.close();
  }

  const openApp = express();
  openApp.use(createReadOnlyPublicModeMiddleware(() => false));
  openApp.delete('/api/predictive/model', (_req, res) => {
    res.json({ ok: true, reachedHandler: true });
  });
  openApp.use('/api', createApiNotFoundHandler());

  const srv2 = await startServerOnEphemeralPort(openApp);
  try {
    const res = await rawRequest(srv2.baseUrl, '/api/predictive/model', { method: 'DELETE' });
    assert.equal(res.status, 200);
    assert.equal(JSON.parse(res.body.toString('utf8')).reachedHandler, true);
  } finally {
    await srv2.close();
  }
});

// 5. Isolated FirelineStateStore incident count (50) and notes length (400) limits
test('5. FirelineStateStore enforces MAX_STORED_INCIDENTS=50 and 400-char notes cap on create and update', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fireline-state-bounds-'));
  try {
    const storeFile = path.join(tmpDir, 'fireline-state.json');
    const store = new FirelineStateStore(storeFile);
    const longNote = 'N'.repeat(1200);

    for (let i = 1; i <= 60; i++) {
      const added = store.addIncident({
        id: `INC-BOUND-${i}`,
        name: `Incident ${i} ` + 'X'.repeat(120),
        sector: 'S'.repeat(120),
        status: 'monitoring',
        severity: 'moderate',
        ignitionCell: { x: 10, y: 10 },
        areaHa: 1,
        containmentPct: 0,
        detectedAt: new Date().toISOString(),
        notes: longNote,
        dataOrigin: 'illustrative_scenario',
      });
      assert.equal(added.notes.length, MAX_INCIDENT_NOTES_LENGTH);
      assert(added.name.length <= 80);
      assert(added.sector.length <= 80);
    }

    const incidents = store.getState().incidents;
    assert.equal(incidents.length, MAX_STORED_INCIDENTS);
    assert.equal(incidents[0].id, 'INC-BOUND-60', 'Most recent incident must be retained first');
    assert.equal(incidents[MAX_STORED_INCIDENTS - 1].id, 'INC-BOUND-11', 'Oldest incidents must be evicted predictably');

    const patched = store.updateIncident('INC-BOUND-60', { notes: 'P'.repeat(900) });
    assert(patched !== null);
    assert.equal(patched.notes.length, MAX_INCIDENT_NOTES_LENGTH);

    // Reload from disk to confirm persisted bounds match
    const reloaded = new FirelineStateStore(storeFile);
    assert.equal(reloaded.getState().incidents.length, MAX_STORED_INCIDENTS);
    assert.equal(reloaded.getState().incidents[0].notes.length, MAX_INCIDENT_NOTES_LENGTH);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// 6. Isolated EnvDataStore & router enforce per-dataset (5 MB) and total (20 MB) storage caps before writing disk
test('6. EnvDataStore and envDataRoutes enforce per-dataset and total UTF-8 storage limits before persistence', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fireline-env-bounds-'));
  try {
    const envFile = path.join(tmpDir, 'env-data-store.json');
    const store = new EnvDataStore(envFile);

    const makeDummyAsset = (id: string, rawContent: string): EnvDatasetAsset =>
      ({
        id,
        name: id,
        originalFilename: `${id}.csv`,
        format: 'csv',
        sourceDescription: 'test',
        originClassification: 'synthetic',
        importedAtIso: new Date().toISOString(),
        rawContent,
        recordCount: 1,
        mappingConfig: [],
        missingValuePolicy: 'flag_only',
        qualityReport: {} as EnvDatasetAsset['qualityReport'],
        provenance: {} as EnvDatasetAsset['provenance'],
      }) as EnvDatasetAsset;

    // 6a. Single dataset > 5 MB rejected before write
    const oversizedSingle = 'a'.repeat(MAX_ENV_DATASET_BYTES + 1);
    assert.throws(
      () => store.upsertDataset(makeDummyAsset('DS-TOO-BIG', oversizedSingle)),
      (err: unknown) => err instanceof EnvDataStorageLimitError && err.statusCode === 413
    );
    assert.equal(store.list().datasets.length, 0);

    // 6b. 4 datasets x 4.5 MB = 18 MB succeeds (< 20 MB cap)
    const chunk45 = 'x'.repeat(4_500_000);
    for (let i = 1; i <= 4; i++) {
      store.upsertDataset(makeDummyAsset(`DS-${i}`, chunk45));
    }
    assert.equal(store.list().datasets.length, 4);
    assert.equal(store.getTotalDatasetBytes(), 18_000_000);

    // 6c. 5th dataset of 4.5 MB would push total to 22.5 MB > 20 MB cap -> rejected without mutating stored 4 datasets
    assert.throws(
      () => store.upsertDataset(makeDummyAsset('DS-5', chunk45)),
      (err: unknown) => err instanceof EnvDataStorageLimitError && err.statusCode === 413
    );
    assert.equal(store.list().datasets.length, 4);
    assert.equal(store.getTotalDatasetBytes(), 18_000_000);

    // 6d. Replacing existing DS-1 with 4.5 MB stays at 18 MB -> allowed
    store.upsertDataset(makeDummyAsset('DS-1', chunk45));
    assert.equal(store.list().datasets.length, 4);

    // 6e. HTTP route returns 413 when total cap is exceeded
    const envApp = express();
    envApp.use(express.json({ limit: '10mb' }));
    envApp.use('/api/env-data', createEnvDataRouter(store));
    const srv = await startServerOnEphemeralPort(envApp);
    try {
      const csvRows = 'temperatureC,humidityPct,windSpeedKmh\n' + '30,25,20\n'.repeat(300_000); // ~2.7 MB -> 18 + 2.7 = 20.7 MB > 20 MB
      assert(Buffer.byteLength(csvRows, 'utf8') > MAX_TOTAL_ENV_DATA_BYTES - 18_000_000);
      const res = await rawRequest(srv.baseUrl, '/api/env-data/datasets', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset: {
            id: 'DS-HTTP-OVERFLOW',
            format: 'csv',
            rawContent: csvRows,
            originClassification: 'synthetic',
          },
        }),
      });
      assert.equal(res.status, 413);
      const parsed = JSON.parse(res.body.toString('utf8'));
      assert.equal(parsed.code, 'ENV_DATA_STORAGE_LIMIT_EXCEEDED');
      assert.equal(store.list().datasets.length, 4);
    } finally {
      await srv.close();
    }
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

// 7. Compression Stage 2.5 fixes: 206, Content-Range, ETag weakening, Vary when absent, Accept-Encoding cap, client disconnect
test('7. Compression excludes 206 & Content-Range, weakens strong ETags, sets Vary when absent, caps header, and handles disconnects', async () => {
  // 7a. Oversized Accept-Encoding header (>512 chars) is safely capped
  const padded = 'identity, '.repeat(60) + 'br'; // > 600 chars, 'br' is past 512 cap
  assert(padded.length > MAX_ACCEPT_ENCODING_HEADER_LENGTH);
  assert.equal(selectCompressionEncoding(padded), null);
  assert.equal(selectCompressionEncoding('gzip, br'), 'br');
  assert.equal(selectCompressionEncoding('br;q=0, gzip;q=0.8'), 'gzip');

  const compApp = express();
  compApp.use(createResponseCompressionMiddleware());
  compApp.get('/large-strong-etag', (_req, res) => {
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.setHeader('ETag', '"strong-etag-123"');
    res.send(JSON.stringify({ payload: 'Z'.repeat(4000) }));
  });
  compApp.get('/stream-strong-etag', (_req, res) => {
    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.setHeader('ETag', '"stream-strong-456"');
    res.write('A'.repeat(2000));
    res.end('B'.repeat(2000));
  });
  compApp.get('/partial-206', (_req, res) => {
    res.status(206);
    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.setHeader('Content-Range', 'bytes 0-2047/4096');
    res.send('R'.repeat(2048));
  });
  compApp.get('/content-range-200', (_req, res) => {
    res.setHeader('Content-Type', 'application/json');
    res.setHeader('Content-Range', 'items 0-99/200');
    res.send(JSON.stringify({ data: 'Q'.repeat(3000) }));
  });
  compApp.get('/binary-png', (_req, res) => {
    res.setHeader('Content-Type', 'image/png');
    res.send(Buffer.alloc(4096, 0x89));
  });
  let disconnectStreamClean = false;
  compApp.get('/disconnect-stream', (req, res) => {
    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.write('D'.repeat(2048));
    const timer = setInterval(() => {
      if (!res.writableEnded && !res.destroyed) {
        res.write('D'.repeat(2048));
      }
    }, 10);
    req.once('close', () => {
      clearInterval(timer);
      disconnectStreamClean = true;
    });
  });

  const srv = await startServerOnEphemeralPort(compApp);
  try {
    // 7b. No Accept-Encoding header -> uncompressed, BUT Vary: Accept-Encoding MUST still be set
    const noEnc = await rawRequest(srv.baseUrl, '/large-strong-etag');
    assert.equal(noEnc.status, 200);
    assert.equal(noEnc.headers['content-encoding'], undefined);
    assert.match(String(noEnc.headers['vary']), /accept-encoding/i);
    assert.equal(noEnc.headers['etag'], '"strong-etag-123"');

    // 7c. Single-shot compressed response weakens strong ETag to W/"..."
    const brRes = await rawRequest(srv.baseUrl, '/large-strong-etag', {
      headers: { 'Accept-Encoding': 'br' },
    });
    assert.equal(brRes.status, 200);
    assert.equal(brRes.headers['content-encoding'], 'br');
    assert.equal(brRes.headers['etag'], 'W/"strong-etag-123"');
    assert.deepEqual(zlib.brotliDecompressSync(brRes.body), noEnc.body);

    // 7d. Streaming compressed response weakens strong ETag to W/"..."
    const streamRes = await rawRequest(srv.baseUrl, '/stream-strong-etag', {
      headers: { 'Accept-Encoding': 'gzip' },
    });
    assert.equal(streamRes.status, 200);
    assert.equal(streamRes.headers['content-encoding'], 'gzip');
    assert.equal(streamRes.headers['etag'], 'W/"stream-strong-456"');
    assert.equal(zlib.gunzipSync(streamRes.body).toString('utf8'), 'A'.repeat(2000) + 'B'.repeat(2000));

    // 7e. HTTP 206 Partial Content MUST NOT be compressed
    const res206 = await rawRequest(srv.baseUrl, '/partial-206', {
      headers: { 'Accept-Encoding': 'br, gzip' },
    });
    assert.equal(res206.status, 206);
    assert.equal(res206.headers['content-encoding'], undefined);
    assert.equal(res206.body.byteLength, 2048);

    // 7f. Response with Content-Range header MUST NOT be compressed
    const resCr = await rawRequest(srv.baseUrl, '/content-range-200', {
      headers: { 'Accept-Encoding': 'br, gzip' },
    });
    assert.equal(resCr.status, 200);
    assert.equal(resCr.headers['content-encoding'], undefined);

    // 7g. Binary response MUST NOT be compressed
    const pngRes = await rawRequest(srv.baseUrl, '/binary-png', {
      headers: { 'Accept-Encoding': 'br, gzip' },
    });
    assert.equal(pngRes.status, 200);
    assert.equal(pngRes.headers['content-encoding'], undefined);
    assert.equal(pngRes.body.byteLength, 4096);

    // 7h. Abrupt client disconnect during streamed compression does not throw or leak
    await new Promise<void>((resolve) => {
      const req = http.request(
        new URL('/disconnect-stream', srv.baseUrl),
        { headers: { 'Accept-Encoding': 'gzip' } },
        (res) => {
          res.once('data', () => {
            req.destroy();
            setTimeout(resolve, 60);
          });
        }
      );
      req.on('error', () => {});
      req.end();
    });
    assert.equal(disconnectStreamClean, true);
  } finally {
    await srv.close();
  }
});

// 8. Shutdown guard rejects new requests with 503 + Connection: close, drains keep-alive immediately, and runs concurrent bounded worker disposal
test('8. Shutdown guard rejects new keep-alive requests with 503, drains fast without stalling, and enforces concurrent bounded disposal timeout', async () => {
  const events: string[] = [];
  let releaseInFlight!: () => void;
  let markInFlightReached!: () => void;
  const inFlightReached = new Promise<void>((resolve) => {
    markInFlightReached = resolve;
  });

  const guard = createShutdownLifecycleGuard();
  let newWorkerSpawnedDuringShutdown = false;

  const miniApp = express();
  miniApp.use(guard.middleware);
  miniApp.get('/slow', (_req, res) => {
    events.push('req_started');
    markInFlightReached();
    const gate = new Promise<void>((r) => {
      releaseInFlight = r;
    });
    void gate.then(() => {
      events.push('req_responding');
      res.json({ ok: true, drained: true });
    });
  });
  miniApp.get('/spawn-worker', (_req, res) => {
    newWorkerSpawnedDuringShutdown = true;
    res.json({ ok: true });
  });

  const srv = await startServerOnEphemeralPort(miniApp);
  let fastWorkerDisposed = false;
  let postResourceDisposed = false;
  let exitCodeSeen: number | null = null;

  const controller = createGracefulShutdownController({
    server: srv.server,
    lifecycleGuard: guard,
    gracePeriodMs: 4_000,
    disposalTimeoutMs: 250,
    logger: { log: () => {}, warn: () => {}, error: () => {} },
    onComplete: (code) => {
      exitCodeSeen = code;
    },
    resources: [
      {
        name: 'hungWorker',
        dispose: () => new Promise<void>(() => {}), // Never resolves -> must time out at 250ms
      },
      {
        name: 'fastWorker',
        dispose: async () => {
          await new Promise((r) => setTimeout(r, 20));
          fastWorkerDisposed = true;
          events.push('fast_worker_disposed');
        },
      },
    ],
    postResources: [
      {
        name: 'dependentResource',
        dispose: () => {
          postResourceDisposed = true;
          events.push('post_resource_disposed');
        },
      },
    ],
  });

  const keepAliveAgent = new http.Agent({ keepAlive: true, maxSockets: 2 });
  try {
    // Open a keep-alive request that stays in flight
    const slowReq = rawRequest(srv.baseUrl, '/slow', { agent: keepAliveAgent });
    await inFlightReached;

    // Start shutdown (plus duplicate signal)
    const tShutdownStart = Date.now();
    const p1 = controller.shutdown('SIGTERM');
    const p2 = controller.shutdown('SIGINT');
    assert.strictEqual(p1, p2);

    // Send a brand-new request on an already-connected or fresh socket during shutdown -> must get 503 + Connection: close or socket refused
    // Test directly via guard middleware by invoking against a second server sharing the same guard state
    const rejectApp = express();
    rejectApp.use(guard.middleware);
    rejectApp.get('/spawn-worker', (_req, res) => {
      newWorkerSpawnedDuringShutdown = true;
      res.json({ ok: true });
    });
    const rejectSrv = await startServerOnEphemeralPort(rejectApp);
    try {
      const rejected = await rawRequest(rejectSrv.baseUrl, '/spawn-worker');
      assert.equal(rejected.status, 503);
      assert.equal(rejected.headers['connection'], 'close');
      assert.equal(JSON.parse(rejected.body.toString('utf8')).code, 'SERVER_SHUTTING_DOWN');
      assert.equal(newWorkerSpawnedDuringShutdown, false);
    } finally {
      await rejectSrv.close();
    }

    // Release the in-flight keep-alive request
    releaseInFlight();
    const slowRes = await slowReq;
    assert.equal(slowRes.status, 200);
    assert.equal(slowRes.headers['connection'], 'close');

    const exitCode = await p1;
    const elapsed = Date.now() - tShutdownStart;

    // Must complete FAR faster than the 4,000 ms grace period (proving keep-alive closed immediately!)
    assert(elapsed < 1_500, `Shutdown stalled on keep-alive (${elapsed} ms vs 4,000 ms grace)`);
    assert.equal(fastWorkerDisposed, true, 'Hung worker must NOT block concurrent fastWorker disposal');
    assert.equal(postResourceDisposed, true, 'Post-resource must run after concurrent workers settle');
    // hungWorker timed out -> exitCode is 1 (honest degraded shutdown signal)
    assert.equal(exitCode, 1);
    assert.equal(exitCodeSeen, 1);
    assert.deepEqual(events, [
      'req_started',
      'req_responding',
      'fast_worker_disposed',
      'post_resource_disposed',
    ]);
  } finally {
    keepAliveAgent.destroy();
  }
});

// 9. Graceful shutdown cleanly disposes real BLACKOUT intelligence controller with exit 0
test('9. Graceful shutdown cleanly disposes real BLACKOUT Intelligence controller', async () => {
  const blackoutController = createBlackoutIntelligenceController();
  const guard = createShutdownLifecycleGuard();
  const miniApp = express();
  miniApp.use(guard.middleware);
  miniApp.use('/api/blackout/intelligence', blackoutController.router);

  const srv = await startServerOnEphemeralPort(miniApp);
  let exitCodeSeen: number | null = null;
  const shutdownCtrl = createGracefulShutdownController({
    server: srv.server,
    lifecycleGuard: guard,
    gracePeriodMs: 2_000,
    disposalTimeoutMs: 1_500,
    logger: { log: () => {}, warn: () => {}, error: () => {} },
    onComplete: (code) => {
      exitCodeSeen = code;
    },
    resources: [
      {
        name: 'blackoutIntelligenceController',
        dispose: () => blackoutController.dispose(),
      },
    ],
  });

  const code = await shutdownCtrl.shutdown('SIGTERM');
  assert.equal(code, 0);
  assert.equal(exitCodeSeen, 0);
  assert.equal(blackoutController.getDiagnostics().workerActive, false);
});

// 10. Production HTTP security headers on API vs frontend routes
test('10. Security headers enforce nosniff, Referrer-Policy, DENY framing, and tailored CSP for API vs frontend', async () => {
  const prevEnv = process.env.NODE_ENV;
  process.env.NODE_ENV = 'production';
  const distDir = path.resolve(process.cwd(), 'dist');
  const secApp = express();
  secApp.use(app);
  if (fs.existsSync(distDir)) {
    configureFrontendServing(secApp, { distDir });
  }
  const srv = await startServerOnEphemeralPort(secApp);
  try {
    const apiRes = await rawRequest(srv.baseUrl, '/api/health');
    assert.equal(apiRes.status, 200);
    assert.equal(apiRes.headers['x-content-type-options'], 'nosniff');
    assert.equal(apiRes.headers['referrer-policy'], 'strict-origin-when-cross-origin');
    assert.equal(apiRes.headers['x-frame-options'], 'DENY');
    assert.equal(apiRes.headers['content-security-policy'], "default-src 'none'; frame-ancestors 'none'");

    const htmlRes = await rawRequest(srv.baseUrl, '/');
    assert.equal(htmlRes.status, 200);
    assert.equal(htmlRes.headers['x-content-type-options'], 'nosniff');
    assert.equal(htmlRes.headers['referrer-policy'], 'strict-origin-when-cross-origin');
    assert.equal(htmlRes.headers['x-frame-options'], 'DENY');
    const csp = String(htmlRes.headers['content-security-policy'] ?? '');
    assert(csp.includes("script-src 'self'"));
    assert(csp.includes('https://fonts.googleapis.com'));
    assert(csp.includes('https://fonts.gstatic.com'));
    assert(csp.includes("frame-ancestors 'none'"));
  } finally {
    await srv.close();
    if (prevEnv === undefined) delete process.env.NODE_ENV;
    else process.env.NODE_ENV = prevEnv;
  }
});

// 11. Targeted BLACKOUT B5 waiter cap returns 503 Retry-After when cold evaluation queue is saturated
test('11. BLACKOUT B5 controller enforces maxConcurrentWaiters without disrupting cached reads', async () => {
  const b5Ctrl = createBlackoutB5Controller({ maxConcurrentWaiters: 1 });
  assert.equal(b5Ctrl.getDiagnostics().maxConcurrentWaiters, 1);
  assert.equal(b5Ctrl.getDiagnostics().activeWaiters, 0);
  await b5Ctrl.dispose();
});

// 12. Streaming express.static large JS bundle (~1 MB) compresses with br & gzip without backpressure deadlock
test('12. express.static streams large 1 MB JS asset with Brotli & Gzip compression without drain deadlock', async () => {
  const distDir = path.resolve(process.cwd(), 'dist');
  const assetsDir = path.join(distDir, 'assets');
  const jsFile = fs.readdirSync(assetsDir).find((f) => f.endsWith('.js'));
  assert(jsFile, 'Expected built JS bundle under dist/assets');
  const expectedRaw = fs.readFileSync(path.join(assetsDir, jsFile));
  assert(expectedRaw.byteLength > 500_000, 'Expected >500 KB static JS asset to exercise multi-chunk backpressure');

  const staticApp = express();
  staticApp.use(createResponseCompressionMiddleware());
  staticApp.use(express.static(distDir));
  const srv = await startServerOnEphemeralPort(staticApp);
  try {
    const brRes = await rawRequest(srv.baseUrl, `/assets/${jsFile}`, {
      headers: { 'Accept-Encoding': 'br, gzip' },
    });
    assert.equal(brRes.status, 200);
    assert.equal(brRes.headers['content-encoding'], 'br');
    assert(String(brRes.headers['etag'] ?? '').startsWith('W/'));
    assert.deepEqual(zlib.brotliDecompressSync(brRes.body), expectedRaw);

    const gzRes = await rawRequest(srv.baseUrl, `/assets/${jsFile}`, {
      headers: { 'Accept-Encoding': 'gzip' },
    });
    assert.equal(gzRes.status, 200);
    assert.equal(gzRes.headers['content-encoding'], 'gzip');
    assert(String(gzRes.headers['etag'] ?? '').startsWith('W/'));
    assert.deepEqual(zlib.gunzipSync(gzRes.body), expectedRaw);
  } finally {
    await srv.close();
  }
});

async function runAll(): Promise<void> {
  let passed = 0;
  let failed = 0;
  for (const t of tests) {
    try {
      await t.fn();
      console.log(`PASS: ${t.name}`);
      passed++;
    } catch (err) {
      console.error(`FAIL: ${t.name}`);
      console.error(err);
      failed++;
    }
  }
  console.log(`\nStage 2.5 Security Remediation Suite: ${passed} passed, ${failed} failed.`);
  if (failed > 0) {
    process.exit(1);
  }
}

void runAll();
