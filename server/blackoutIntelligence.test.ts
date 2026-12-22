import assert from 'node:assert/strict';
import fs from 'node:fs';
import type { Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import express from 'express';
import { DEFAULT_BLACKOUT_DIR, loadBlackoutDatasetFromDir } from '../src/blackout/datasetService.ts';
import { createBlackoutFusionService } from '../src/blackout/fusionService.ts';
import { createBlackoutReconstructionService } from '../src/blackout/b3ReconstructionService.ts';
import { createBlackoutForecastService } from '../src/blackout/b4ForecastService.ts';
import {
  createBlackoutIntelligenceController,
  type BlackoutIntelligenceRouterHandle,
  type BlackoutIntelligenceRouterOptions,
} from './blackoutIntelligenceRoutes.ts';

interface TestCase {
  name: string;
  fn: () => Promise<void>;
}

const tests: TestCase[] = [];
function test(name: string, fn: () => Promise<void>): void {
  tests.push({ name, fn });
}

interface StartedServer {
  baseUrl: string;
  server: Server;
  controller: BlackoutIntelligenceRouterHandle;
  close: () => Promise<void>;
}

async function startTestServer(
  options?: BlackoutIntelligenceRouterOptions
): Promise<StartedServer> {
  const app = express();
  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', ts: Date.now() });
  });
  const controller = createBlackoutIntelligenceController(options);
  app.use('/api/blackout/intelligence', controller.router);

  const server = await new Promise<Server>((resolve) => {
    const s = app.listen(0, '127.0.0.1', () => resolve(s));
    s.keepAliveTimeout = 60_000;
  });
  const addr = server.address() as AddressInfo;
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  return {
    baseUrl,
    server,
    controller,
    close: async () => {
      await controller.dispose();
      await new Promise<void>((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      });
    },
  };
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// Shared real-dataset server with maxCacheEntries=2 so tests exercise real B1-B4 services
// while verifying lazy spawn, concurrency, caching, LRU eviction, causality, and blind isolation.
let sharedSrv: StartedServer | null = null;

test('1. Lazy worker initialization, concurrent /catalog deduplication & main event-loop responsiveness', async () => {
  sharedSrv = await startTestServer({
    datasetDir: DEFAULT_BLACKOUT_DIR,
    maxCacheEntries: 2,
  });

  // Before any request, worker must NOT be spawned (lazy init)
  const diagBefore = sharedSrv.controller.getDiagnostics();
  assert.equal(diagBefore.workerActive, false);
  assert.equal(diagBefore.workerSpawnCount, 0);

  // Fire 2 concurrent cold /catalog requests while polling /api/health every 100ms
  const healthLatencies: number[] = [];
  let done = false;
  const healthPoller = (async () => {
    while (!done) {
      const t0 = Date.now();
      const res: Response = await fetch(`${sharedSrv!.baseUrl}/api/health`);
      assert.equal(res.status, 200);
      healthLatencies.push(Date.now() - t0);
      await sleep(100);
    }
  })();

  const [r1, r2] = await Promise.all([
    fetch(`${sharedSrv.baseUrl}/api/blackout/intelligence/catalog`).then(async (r) => ({
      status: r.status,
      body: (await r.json()) as any,
    })),
    fetch(`${sharedSrv.baseUrl}/api/blackout/intelligence/catalog`).then(async (r) => ({
      status: r.status,
      body: (await r.json()) as any,
    })),
  ]);
  done = true;
  await healthPoller;

  assert.equal(r1.status, 200);
  assert.equal(r2.status, 200);
  assert.equal(r1.body.ok, true);
  assert.equal(JSON.stringify(r1.body), JSON.stringify(r2.body));

  // Express event loop remained responsive throughout cold B1->B4 calibration
  assert.ok(healthLatencies.length >= 5, `Expected multiple health polls during init, got ${healthLatencies.length}`);
  const maxHealthLatencyMs = Math.max(...healthLatencies);
  assert.ok(
    maxHealthLatencyMs < 500,
    `Main Express event loop was blocked (max /api/health latency=${maxHealthLatencyMs}ms)`
  );

  // Persistent worker spawned exactly once
  const diagAfter = sharedSrv.controller.getDiagnostics();
  assert.equal(diagAfter.workerActive, true);
  assert.equal(diagAfter.workerSpawnCount, 1);
  assert.equal(diagAfter.inFlightCount, 0);
  assert.equal(diagAfter.pendingRpcCount, 0);

  // Catalog schema & CAL01-only / blind-isolation assertions
  const cat = r1.body;
  assert.equal(cat.datasetAvailable, true);
  assert.equal(cat.coordinateConvention.gridSize, 64);
  assert.equal(cat.coordinateConvention.totalCells, 4096);
  assert.equal(cat.coordinateConvention.indexFormula, 'y * 64 + x');
  assert.equal(cat.coordinateConvention.yAxis, 'north_increasing');
  assert.deepEqual(
    cat.scenarios.map((s: any) => s.scenarioId),
    ['CAL01', 'BLIND01', 'BLIND02']
  );
  assert.equal(cat.scenarios[0].isCalibrationScenario, true);
  assert.equal(cat.scenarios[0].isBlindScenario, false);
  assert.equal(cat.scenarios[1].isBlindScenario, true);
  assert.equal(cat.scenarios[2].isBlindScenario, true);
  for (const sc of cat.scenarios) {
    assert.equal(sc.checkpoints.length, 5);
    assert.equal(sc.groundTruthAccessible, false);
  }
  assert.equal(cat.models.b3.calibrationScenario, 'CAL01');
  assert.equal(cat.models.b4.calibrationScenario, 'CAL01');
  assert.equal(cat.cal01ValidationSummary.calibrationScenario, 'CAL01');
  assert.equal(cat.cal01ValidationSummary.b4.directActiveBurningTruthAt30m60m, false);
  assert.equal(cat.provenance.blindGroundTruthAccessed, false);
  assert.deepEqual(cat.provenance.blindScenariosIsolated, ['BLIND01', 'BLIND02']);
  assert.equal(cat.provenance.assetRegistryAvailable, false);
  assert.equal(cat.provenance.terrainRasterAvailable, false);
  assert.equal(cat.workerMetadata.initializedInWorker, true);
});

test('2. Concurrent identical /checkpoint deduplication & full B3/B4 schema verification', async () => {
  assert.ok(sharedSrv);
  const url = `${sharedSrv.baseUrl}/api/blackout/intelligence/checkpoint?scenarioId=CAL01&cutoffStep=18`;

  const [a, b, c] = await Promise.all([
    fetch(url).then(async (r) => ({ status: r.status, body: (await r.json()) as any })),
    fetch(url).then(async (r) => ({ status: r.status, body: (await r.json()) as any })),
    fetch(url).then(async (r) => ({ status: r.status, body: (await r.json()) as any })),
  ]);

  assert.equal(a.status, 200);
  assert.equal(b.status, 200);
  assert.equal(c.status, 200);
  assert.equal(JSON.stringify(a.body), JSON.stringify(b.body));
  assert.equal(JSON.stringify(b.body), JSON.stringify(c.body));

  // Deduplication guarantee: 3 concurrent identical requests triggered only ONE cache miss
  assert.equal(a.body.cache.hit, false);
  assert.equal(a.body.cache.cacheMisses, 1);
  assert.equal(a.body.cache.cacheSize, 1);

  // Full schema & serialization verification
  const cp = JSON.parse(JSON.stringify(a.body));
  assert.equal(cp.ok, true);
  assert.equal(cp.scenarioId, 'CAL01');
  assert.equal(cp.isBlindScenario, false);
  assert.equal(cp.cutoffStep, 18);
  assert.equal(cp.targetStep30m, 21);
  assert.equal(cp.targetStep60m, 24);
  assert.equal(cp.b3.visualization.burningProbabilityHeatmap.values.length, 4096);
  assert.equal(cp.b3.visualization.uncertaintyHeatmap.values.length, 4096);
  assert.equal(cp.b3.previouslyAffectedHeatmap.values.length, 4096);
  assert.equal(cp.b3.stateClassificationGrid.length, 4096);
  assert.ok(
    cp.b3.stateClassificationGrid.every((v: number) => v === 0 || v === 1 || v === 2 || v === 3)
  );
  assert.equal(cp.b4.visualization.newlyAffected30mHeatmap.values.length, 4096);
  assert.equal(cp.b4.visualization.newlyAffected60mHeatmap.values.length, 4096);
  assert.equal(cp.b4.visualization.expectedAffected60mHeatmap.values.length, 4096);
  assert.equal(cp.b4.visualization.uncertainty60mHeatmap.values.length, 4096);
  assert.ok(Array.isArray(cp.b4.vulnerableZones) && cp.b4.vulnerableZones.length > 0);
  assert.equal(cp.b4.quadrantSummaries.length, 4);
  const totalQuadCells = cp.b4.quadrantSummaries.reduce((acc: number, q: any) => acc + q.cellCount, 0);
  assert.equal(totalQuadCells, 4096);
  assert.ok(Array.isArray(cp.b4.highUncertaintyPerimeterZones));
  assert.equal(cp.temporalIntegrity.enforcedRule, 'available_step <= cutoff_step');
  assert.equal(cp.temporalIntegrity.verifiedNoLeakage, true);
  assert.ok(cp.temporalIntegrity.maxIncludedAvailableStep <= 18);
  assert.ok(cp.temporalIntegrity.excludedLateThermalCount > 0);
  assert.equal(cp.provenance.blindGroundTruthAccessed, false);
  assert.equal(cp.provenance.assetRegistryAvailable, false);
});

test('3. Bounded LRU checkpoint cache reuse and eviction (maxCacheEntries=2)', async () => {
  assert.ok(sharedSrv);
  // Currently cached: [CAL01::18]
  const hit18 = await fetch(
    `${sharedSrv.baseUrl}/api/blackout/intelligence/checkpoint?scenarioId=CAL01&cutoffStep=18`
  ).then((r) => r.json() as Promise<any>);
  assert.equal(hit18.cache.hit, true);
  assert.equal(hit18.cache.cacheSize, 1);
  assert.equal(hit18.cache.cacheHits, 1);

  // Insert CAL01::30 -> cache = [CAL01::18, CAL01::30]
  const miss30 = await fetch(
    `${sharedSrv.baseUrl}/api/blackout/intelligence/checkpoint?scenarioId=CAL01&cutoffStep=30`
  ).then((r) => r.json() as Promise<any>);
  assert.equal(miss30.cache.hit, false);
  assert.equal(miss30.cache.cacheSize, 2);
  assert.equal(miss30.cache.cacheEvictions, 0);

  // Insert CAL01::42 -> evicts LRU (CAL01::18), cache = [CAL01::30, CAL01::42]
  const miss42 = await fetch(
    `${sharedSrv.baseUrl}/api/blackout/intelligence/checkpoint?scenarioId=CAL01&cutoffStep=42`
  ).then((r) => r.json() as Promise<any>);
  assert.equal(miss42.cache.hit, false);
  assert.equal(miss42.cache.cacheSize, 2);
  assert.equal(miss42.cache.maxCacheEntries, 2);
  assert.equal(miss42.cache.cacheEvictions, 1);

  // CAL01::30 must still be a cache hit (refreshes recency -> [CAL01::42, CAL01::30])
  const hit30 = await fetch(
    `${sharedSrv.baseUrl}/api/blackout/intelligence/checkpoint?scenarioId=CAL01&cutoffStep=30`
  ).then((r) => r.json() as Promise<any>);
  assert.equal(hit30.cache.hit, true);
  assert.equal(hit30.cache.cacheSize, 2);

  // CAL01::18 was evicted earlier -> must be a cache miss and evict CAL01::42
  const miss18Again = await fetch(
    `${sharedSrv.baseUrl}/api/blackout/intelligence/checkpoint?scenarioId=CAL01&cutoffStep=18`
  ).then((r) => r.json() as Promise<any>);
  assert.equal(miss18Again.cache.hit, false);
  assert.equal(miss18Again.cache.cacheSize, 2);
  assert.equal(miss18Again.cache.cacheEvictions, 2);

  // Persistent worker was never respawned
  assert.equal(sharedSrv.controller.getDiagnostics().workerSpawnCount, 1);
});

test('4. /cell endpoint indexing (index = y * 64 + x), Cartesian quadrants & exact B3/B4 output parity', async () => {
  assert.ok(sharedSrv);
  const coords: Array<{ x: number; y: number; index: number; cellId: string; quadrant: string }> = [
    { x: 0, y: 0, index: 0, cellId: 'C0000', quadrant: 'SW' },
    { x: 63, y: 0, index: 63, cellId: 'C0063', quadrant: 'SE' },
    { x: 0, y: 63, index: 4032, cellId: 'C4032', quadrant: 'NW' },
    { x: 63, y: 63, index: 4095, cellId: 'C4095', quadrant: 'NE' },
    { x: 31, y: 31, index: 2015, cellId: 'C2015', quadrant: 'SW' },
  ];

  // Fetch all 5 cells via HTTP first before running synchronous in-process parity reference
  const responses = [];
  for (const pt of coords) {
    const res: Response = await fetch(
      `${sharedSrv.baseUrl}/api/blackout/intelligence/cell?scenarioId=CAL01&cutoffStep=18&x=${pt.x}&y=${pt.y}`
    );
    assert.equal(res.status, 200);
    const body = (await res.json()) as any;
    responses.push({ pt, body });
  }

  // Cross-check exact numerical parity against direct unmodified B3/B4 services
  const ds = loadBlackoutDatasetFromDir(DEFAULT_BLACKOUT_DIR);
  const fusion = createBlackoutFusionService(ds);
  const recon = createBlackoutReconstructionService(ds, fusion);
  const forecast = createBlackoutForecastService(ds, fusion, recon);
  const directB3 = recon.reconstructCheckpoint('CAL01', 18);
  const directB4 = forecast.forecastCheckpoint('CAL01', 18);

  for (const { pt, body } of responses) {
    assert.equal(body.ok, true);
    assert.equal(body.coordinate.x, pt.x);
    assert.equal(body.coordinate.y, pt.y);
    assert.equal(body.coordinate.index, pt.index);
    assert.equal(body.coordinate.cellId, pt.cellId);
    assert.equal(body.coordinate.quadrant, pt.quadrant);
    assert.equal(body.coordinate.indexFormula, 'y * 64 + x');
    assert.deepEqual(body.currentState, directB3.cells[pt.index]);
    assert.deepEqual(body.spreadForecast, directB4.cells[pt.index]);
  }
});

test('5. Blind scenarios (BLIND01 & BLIND02) enforce temporal causality and never access blind ground truth', async () => {
  assert.ok(sharedSrv);
  for (const scenarioId of ['BLIND01', 'BLIND02']) {
    const cpRes: Response = await fetch(
      `${sharedSrv.baseUrl}/api/blackout/intelligence/checkpoint?scenarioId=${scenarioId}&cutoffStep=30`
    );
    assert.equal(cpRes.status, 200);
    const cp = (await cpRes.json()) as any;
    assert.equal(cp.ok, true);
    assert.equal(cp.scenarioId, scenarioId);
    assert.equal(cp.isBlindScenario, true);
    assert.equal(cp.temporalIntegrity.enforcedRule, 'available_step <= cutoff_step');
    assert.equal(cp.temporalIntegrity.verifiedNoLeakage, true);
    assert.ok(
      cp.temporalIntegrity.maxIncludedAvailableStep === null ||
        cp.temporalIntegrity.maxIncludedAvailableStep <= 30
    );
    assert.ok(cp.temporalIntegrity.excludedLateThermalCount > 0);
    assert.ok(cp.temporalIntegrity.excludedLateWeatherCount > 0);
    assert.equal(cp.provenance.blindGroundTruthAccessed, false);
    assert.equal(cp.provenance.calibrationScenario, 'CAL01');

    const cellRes: Response = await fetch(
      `${sharedSrv.baseUrl}/api/blackout/intelligence/cell?scenarioId=${scenarioId}&cutoffStep=30&x=31&y=31`
    );
    assert.equal(cellRes.status, 200);
    const cell = (await cellRes.json()) as any;
    assert.equal(cell.isBlindScenario, true);
    assert.equal(cell.provenance.blindGroundTruthAccessed, false);
    assert.equal(cell.temporalIntegrity.verifiedNoLeakage, true);
  }
});

test('6. Invalid scenario, checkpoint, coordinate, and missing-dataset inputs return proper 4xx / 503 errors', async () => {
  assert.ok(sharedSrv);
  const cases: Array<{ path: string; expectedStatus: number; expectedCode: string }> = [
    { path: '/api/blackout/intelligence/checkpoint?cutoffStep=18', expectedStatus: 400, expectedCode: 'INVALID_PARAMETER' },
    { path: '/api/blackout/intelligence/checkpoint?scenarioId=&cutoffStep=18', expectedStatus: 400, expectedCode: 'INVALID_PARAMETER' },
    { path: '/api/blackout/intelligence/checkpoint?scenarioId=CAL01&cutoffStep=bad', expectedStatus: 400, expectedCode: 'INVALID_PARAMETER' },
    { path: '/api/blackout/intelligence/checkpoint?scenarioId=CAL01&cutoffStep=-5', expectedStatus: 400, expectedCode: 'INVALID_PARAMETER' },
    { path: '/api/blackout/intelligence/checkpoint?scenarioId=NO_SUCH_SCENARIO&cutoffStep=18', expectedStatus: 404, expectedCode: 'NOT_FOUND' },
    { path: '/api/blackout/intelligence/checkpoint?scenarioId=CAL01&cutoffStep=99', expectedStatus: 404, expectedCode: 'NOT_FOUND' },
    { path: '/api/blackout/intelligence/cell?scenarioId=CAL01&cutoffStep=18&x=-1&y=0', expectedStatus: 400, expectedCode: 'INVALID_PARAMETER' },
    { path: '/api/blackout/intelligence/cell?scenarioId=CAL01&cutoffStep=18&x=64&y=0', expectedStatus: 400, expectedCode: 'INVALID_PARAMETER' },
    { path: '/api/blackout/intelligence/cell?scenarioId=CAL01&cutoffStep=18&x=0&y=64', expectedStatus: 400, expectedCode: 'INVALID_PARAMETER' },
    { path: '/api/blackout/intelligence/cell?scenarioId=CAL01&cutoffStep=18&x=1.5&y=10', expectedStatus: 400, expectedCode: 'INVALID_PARAMETER' },
    { path: '/api/blackout/intelligence/cell?scenarioId=CAL01&cutoffStep=18&x=10', expectedStatus: 400, expectedCode: 'INVALID_PARAMETER' },
    { path: '/api/blackout/intelligence/cell?scenarioId=UNKNOWN&cutoffStep=18&x=10&y=10', expectedStatus: 404, expectedCode: 'NOT_FOUND' },
  ];

  for (const tc of cases) {
    const res: Response = await fetch(`${sharedSrv.baseUrl}${tc.path}`);
    assert.equal(res.status, tc.expectedStatus, `Expected ${tc.expectedStatus} for ${tc.path}, got ${res.status}`);
    const body = (await res.json()) as any;
    assert.equal(body.ok, false);
    assert.equal(body.code, tc.expectedCode);
    assert.ok(typeof body.error === 'string' && body.error.length > 0);
  }

  // Missing dataset directory -> 503 DATASET_UNAVAILABLE without hanging
  const missingSrv = await startTestServer({
    datasetDir: '/tmp/nonexistent-blackout-stage-i-test',
  });
  try {
    const res = await fetch(`${missingSrv.baseUrl}/api/blackout/intelligence/catalog`);
    assert.equal(res.status, 503);
    const body = (await res.json()) as any;
    assert.equal(body.ok, false);
    assert.equal(body.code, 'DATASET_UNAVAILABLE');
    assert.equal(missingSrv.controller.getDiagnostics().workerActive, false);
  } finally {
    await missingSrv.close();
  }
});

test('7. Worker crash / unexpected exit rejects pending requests immediately and recovers on next request', async () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'blackout-worker-crash-'));
  const markerPath = path.join(tmpDir, 'crashed_once.flag');
  const crashWorkerPath = path.join(tmpDir, 'crash_then_recover_worker.mjs');

  fs.writeFileSync(
    crashWorkerPath,
    `
import fs from 'node:fs';
import { parentPort } from 'node:worker_threads';

const marker = ${JSON.stringify(markerPath)};
parentPort.on('message', (req) => {
  if (!fs.existsSync(marker)) {
    fs.writeFileSync(marker, '1');
    process.exit(1);
  }
  parentPort.postMessage({
    requestId: req.requestId,
    ok: true,
    kind: 'catalog',
    payload: {
      datasetAvailable: true,
      recovered: true,
    },
  });
});
`,
    'utf8'
  );

  const srv = await startTestServer({
    datasetDir: DEFAULT_BLACKOUT_DIR,
    workerScriptUrl: crashWorkerPath,
  });

  try {
    // Request 1 crashes the worker unexpectedly -> must reject cleanly (HTTP 500), never hang
    const r1 = await fetch(`${srv.baseUrl}/api/blackout/intelligence/catalog`);
    assert.equal(r1.status, 500);
    const b1 = (await r1.json()) as any;
    assert.equal(b1.ok, false);
    assert.equal(b1.code, 'WORKER_ERROR');
    assert.equal(srv.controller.getDiagnostics().workerActive, false);
    assert.equal(srv.controller.getDiagnostics().pendingRpcCount, 0);
    assert.equal(srv.controller.getDiagnostics().inFlightCount, 0);

    // Request 2 automatically respawns a fresh worker and succeeds
    const r2 = await fetch(`${srv.baseUrl}/api/blackout/intelligence/catalog`);
    assert.equal(r2.status, 200);
    const b2 = (await r2.json()) as any;
    assert.equal(b2.ok, true);
    assert.equal(b2.recovered, true);
    assert.equal(srv.controller.getDiagnostics().workerSpawnCount, 2);
    assert.equal(srv.controller.getDiagnostics().workerActive, true);
  } finally {
    await srv.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

async function main() {
  let passed = 0;
  let failed = 0;
  try {
    for (const tc of tests) {
      try {
        await tc.fn();
        passed++;
        console.log(`PASS  ${tc.name}`);
      } catch (err) {
        failed++;
        console.error(`FAIL  ${tc.name}`);
        console.error(err);
      }
    }
  } finally {
    if (sharedSrv) {
      await sharedSrv.close();
    }
  }

  console.log(`\nStage I BLACKOUT intelligence integration tests: ${passed} passed, ${failed} failed.`);
  if (failed > 0) process.exit(1);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
