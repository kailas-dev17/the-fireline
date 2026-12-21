import assert from 'node:assert/strict';
import express from 'express';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {
  aggregateMultiSeedResults,
  buildDefaultExperimentConfig,
  buildMultiSeedExperimentConfig,
  computeContainmentContingency,
  deriveBatchSeeds,
  runControlledExperiment,
} from './experimentRunner.ts';
import { runMultiSeedExperimentIncremental } from './multiSeedRunner.ts';
import {
  serializeMultiSeedToCsv,
  serializeMultiSeedToJson,
} from './exportUtils.ts';
import { ExperimentStore } from '../../server/experimentStore.ts';
import { createMultiSeedRouter } from '../../server/multiSeedRoutes.ts';
import type {
  ExperimentRecord,
  MultiSeedExecutionProgress,
  MultiSeedExperimentRecord,
  MultiSeedPairSummary,
} from './types.ts';

let passed = 0;
async function test(name: string, fn: () => Promise<void> | void) {
  await fn();
  passed++;
  console.log(`PASS: ${name}`);
}

function makeSyntheticPairSummary(
  pairIndex: number,
  seed: number,
  baselineContained: boolean,
  baselineTimeMin: number | null,
  optimizedContained: boolean,
  optimizedTimeMin: number | null
): MultiSeedPairSummary {
  return {
    pairIndex,
    seed,
    controlledConditionsVerified: true,
    overallVerdict: 'optimized_better',
    baseline: {
      totalBurnedAreaHa: 45,
      finalBurnedAreaHa: 35,
      contained: baselineContained,
      timeToContainmentMin: baselineTimeMin,
      totalWaterConsumed: 120,
      totalTravelDistanceKm: 14,
      successfulSuppressions: 4,
      uncontainedActiveFires: baselineContained ? 0 : 8,
      finalTick: 30,
    },
    optimized: {
      totalBurnedAreaHa: 30,
      finalBurnedAreaHa: 24,
      contained: optimizedContained,
      timeToContainmentMin: optimizedTimeMin,
      totalWaterConsumed: 95,
      totalTravelDistanceKm: 11,
      successfulSuppressions: 6,
      uncontainedActiveFires: optimizedContained ? 0 : 4,
      finalTick: 30,
    },
  };
}

function makeTempDir(prefix: string): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

async function runAll() {
  await test('1. Incremental execution emits accurate live progress and generates non-colliding batch IDs', async () => {
    const baseCfgA = buildDefaultExperimentConfig({
      presetId: 'cedar_ridge',
      seed: 104729,
      durationSteps: 8,
    });
    const msCfgA = buildMultiSeedExperimentConfig(baseCfgA, {
      name: 'Stage E4.4b Batch A',
      baseSeed: 104729,
      pairCount: 3,
      bootstrapResamples: 300,
    });

    const snapshots: MultiSeedExecutionProgress[] = [];
    const expectedSeeds = deriveBatchSeeds(104729, 3);

    const resA = await runMultiSeedExperimentIncremental({
      config: msCfgA,
      yieldBetweenPairs: async () => {
        await Promise.resolve();
      },
      onProgress: (p) => snapshots.push(p),
    });

    assert.equal(resA.status, 'completed');
    assert.ok(resA.record !== null);
    assert.equal(resA.progress.status, 'completed');
    assert.equal(resA.progress.totalPairs, 3);
    assert.equal(resA.progress.completedPairs, 3);
    assert.equal(resA.progress.progressPct, 100);
    assert.equal(resA.progress.currentSeed, null);
    assert.deepEqual(resA.record.derivedSeeds, expectedSeeds);
    assert.equal(resA.record.completedPairs, 3);
    assert.equal(resA.record.allControlledConditionsVerified, true);
    assert.ok(resA.record.methodology.syntheticSeedWarning?.includes('Synthetic paired CA seeds'));

    assert.ok(snapshots.some((s) => s.completedPairs === 0 && s.currentPairNumber === 1 && s.currentSeed === expectedSeeds[0]));
    assert.ok(snapshots.some((s) => s.completedPairs === 1 && s.progressPct === 33));
    assert.ok(snapshots.some((s) => s.completedPairs === 2 && s.progressPct === 67));
    assert.equal(snapshots[snapshots.length - 1].status, 'completed');

    // Second batch with identical baseSeed and pairCount (different config) must receive a distinct ID
    const baseCfgB = buildDefaultExperimentConfig({
      presetId: 'mesa_canyon',
      seed: 104729,
      durationSteps: 6,
    });
    const msCfgB = buildMultiSeedExperimentConfig(baseCfgB, {
      name: 'Stage E4.4b Batch B',
      baseSeed: 104729,
      pairCount: 3,
      bootstrapResamples: 300,
    });
    const resB = await runMultiSeedExperimentIncremental({
      config: msCfgB,
      yieldBetweenPairs: async () => {},
    });
    assert.ok(resB.record !== null);
    assert.notEqual(
      resA.record.id,
      resB.record.id,
      'Separate completed batches sharing baseSeed and pairCount must not collide on default ID'
    );

    // Explicit options.id override remains preserved
    const explicitOverride = aggregateMultiSeedResults({
      config: msCfgA,
      derivedSeeds: resA.record.derivedSeeds,
      pairSummaries: resA.record.pairSummaries,
      id: 'CUSTOM-BATCH-ID-01',
    });
    assert.equal(explicitOverride.id, 'CUSTOM-BATCH-ID-01');
  });

  await test('2. Cancellation preserves completed partial summaries with exact seeds/metrics and creates no record', async () => {
    const baseCfg = buildDefaultExperimentConfig({
      presetId: 'cedar_ridge',
      seed: 222333,
      durationSteps: 6,
    });
    const msCfg = buildMultiSeedExperimentConfig(baseCfg, {
      baseSeed: 222333,
      pairCount: 5,
      bootstrapResamples: 300,
    });
    const expectedSeeds = deriveBatchSeeds(222333, 5);

    const controller = new AbortController();
    const res = await runMultiSeedExperimentIncremental({
      config: msCfg,
      signal: controller.signal,
      yieldBetweenPairs: async () => {
        await Promise.resolve();
      },
      onProgress: (p) => {
        if (p.completedPairs >= 2) {
          controller.abort();
        }
      },
    });

    assert.equal(res.status, 'cancelled');
    assert.equal(res.record, null);
    assert.equal(res.progress.status, 'cancelled');
    assert.equal(res.progress.completedPairs, 2);
    assert.equal(res.progress.totalPairs, 5);
    assert.equal(res.progress.progressPct, 40);
    assert.equal(res.progress.currentSeed, expectedSeeds[2]);

    assert.equal(res.progress.partialSummaries.length, 2);
    assert.equal(res.progress.partialSummaries[0].seed, expectedSeeds[0]);
    assert.equal(res.progress.partialSummaries[1].seed, expectedSeeds[1]);
    for (const ps of res.progress.partialSummaries) {
      assert.equal(ps.controlledConditionsVerified, true);
      assert.ok(Number.isFinite(ps.baseline.totalBurnedAreaHa) && ps.baseline.totalBurnedAreaHa >= 0);
      assert.ok(Number.isFinite(ps.optimized.totalBurnedAreaHa) && ps.optimized.totalBurnedAreaHa >= 0);
      assert.ok(ps.baseline.finalTick >= 1 && ps.optimized.finalTick >= 1);
    }
  });

  await test('3. Mid-batch pair failure stops execution fail-fast, preserves prior summaries without fabricating metrics, and propagates error', async () => {
    const baseCfg = buildDefaultExperimentConfig({
      presetId: 'cedar_ridge',
      seed: 314159,
      durationSteps: 6,
    });
    const msCfg = buildMultiSeedExperimentConfig(baseCfg, {
      baseSeed: 314159,
      pairCount: 5,
      bootstrapResamples: 300,
    });
    const expectedSeeds = deriveBatchSeeds(314159, 5);

    const executedSeeds: number[] = [];
    const snapshots: MultiSeedExecutionProgress[] = [];

    await assert.rejects(
      () =>
        runMultiSeedExperimentIncremental({
          config: msCfg,
          yieldBetweenPairs: async () => {
            await Promise.resolve();
          },
          onProgress: (p) => snapshots.push(p),
          runSinglePair: (pairCfg, opts) => {
            executedSeeds.push(pairCfg.seed);
            if (pairCfg.seed === expectedSeeds[2]) {
              throw new Error('Injected pair #3 failure');
            }
            return runControlledExperiment(pairCfg, opts);
          },
        }),
      /Injected pair #3 failure/
    );

    assert.deepEqual(
      executedSeeds,
      expectedSeeds.slice(0, 3),
      'Subsequent pairs (#4 and #5) must not run after fail-fast error'
    );

    const lastProgress = snapshots[snapshots.length - 1];
    assert.ok(lastProgress);
    assert.equal(lastProgress.status, 'error');
    assert.equal(lastProgress.errorMessage, 'Injected pair #3 failure');
    assert.equal(lastProgress.completedPairs, 2);
    assert.equal(lastProgress.currentPairNumber, 3);
    assert.equal(lastProgress.currentSeed, expectedSeeds[2]);
    assert.equal(lastProgress.partialSummaries.length, 2);
    assert.deepEqual(
      lastProgress.partialSummaries.map((s) => s.seed),
      expectedSeeds.slice(0, 2)
    );
    assert.equal(
      lastProgress.partialSummaries.some((s) => s.seed === expectedSeeds[2]),
      false,
      'Failed pair must not receive fabricated metrics'
    );
  });

  await test('4. computeContainmentContingency requires BOTH contained flags true even if numeric times exist', () => {
    const roguePairs: MultiSeedPairSummary[] = [
      // baseline.contained === false despite numeric time
      makeSyntheticPairSummary(0, 1001, false, 120, true, 90),
      // optimized.contained === false despite numeric time
      makeSyntheticPairSummary(1, 1002, true, 150, false, 110),
      // neither contained despite numeric times
      makeSyntheticPairSummary(2, 1003, false, 100, false, 80),
    ];

    const excludedAll = computeContainmentContingency(roguePairs, 104729, 300);
    assert.equal(excludedAll.bothContained, 0);
    assert.equal(excludedAll.commonContainedTimeMetric.validPairCount, 0);
    assert.equal(excludedAll.commonContainedTimeMetric.excludedPairsCount, 3);
    assert.equal(excludedAll.commonContainedTimeMetric.insufficientData, true);
    assert.equal(excludedAll.commonContainedTimeMetric.meanDiff, null);

    // Add one genuinely mutually contained pair (180 vs 130 -> diff = +50)
    const mixedWithValid = [
      ...roguePairs,
      makeSyntheticPairSummary(3, 1004, true, 180, true, 130),
    ];
    const res = computeContainmentContingency(mixedWithValid, 104729, 300);
    assert.equal(res.bothContained, 1);
    assert.equal(res.optimizedOnlyContained, 1);
    assert.equal(res.baselineOnlyContained, 1);
    assert.equal(res.neitherContained, 1);
    assert.equal(res.commonContainedTimeMetric.validPairCount, 1);
    assert.equal(res.commonContainedTimeMetric.excludedPairsCount, 3);
    assert.equal(res.commonContainedTimeMetric.meanDiff, 50);
  });

  await test('5. CSV and JSON preserve null containment times as null / N/A and never coerce to zero', () => {
    const baseCfg = buildDefaultExperimentConfig({
      presetId: 'cedar_ridge',
      seed: 104729,
      durationSteps: 6,
    });
    const msCfg = buildMultiSeedExperimentConfig(baseCfg, {
      name: 'Null Time Serialization Batch',
      baseSeed: 104729,
      pairCount: 2,
      bootstrapResamples: 300,
    });
    const seeds = deriveBatchSeeds(msCfg.baseSeed, msCfg.pairCount);
    const pairSummaries: MultiSeedPairSummary[] = [
      makeSyntheticPairSummary(0, seeds[0], false, null, true, 40),
      makeSyntheticPairSummary(1, seeds[1], false, null, false, null),
    ];
    const rec = aggregateMultiSeedResults({
      config: msCfg,
      derivedSeeds: seeds,
      pairSummaries,
      runtimeMs: 42,
    });

    const parsed = JSON.parse(serializeMultiSeedToJson(rec)) as MultiSeedExperimentRecord;
    assert.equal(parsed.pairSummaries[0].baseline.timeToContainmentMin, null);
    assert.equal(parsed.pairSummaries[0].optimized.timeToContainmentMin, 40);
    assert.equal(parsed.pairSummaries[1].baseline.timeToContainmentMin, null);
    assert.equal(parsed.pairSummaries[1].optimized.timeToContainmentMin, null);
    assert.equal(parsed.containmentContingency.commonContainedTimeMetric.meanDiff, null);

    const csv = serializeMultiSeedToCsv(rec);
    assert.ok(csv.includes('META,batch_id,'));
    assert.ok(csv.includes('Time to Containment (Mutually Contained Pairs Only),min,0,2,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,0,0,0,N/A,insufficient_data,0,N/A,N/A'));
    assert.ok(csv.includes(`1,${seeds[0]},true,optimized_better,45,30,false,true,N/A,40,`));
    assert.ok(csv.includes(`2,${seeds[1]},true,optimized_better,45,30,false,false,N/A,N/A,`));
  });

  await test('6. POST /api/experiments/multi-seed validates completeness, nested structures, presetId, and verdict counts strictly', async () => {
    const tmpDir = makeTempDir('fireline-e44b-api-');
    const storeFile = path.join(tmpDir, 'experiments-store.json');
    const tmpStore = new ExperimentStore(storeFile);

    const app = express();
    app.use(express.json());
    app.use('/api/experiments/multi-seed', createMultiSeedRouter(tmpStore));

    const server = await new Promise<http.Server>((resolve) => {
      const s = app.listen(0, '127.0.0.1', () => resolve(s));
    });

    try {
      const addr = server.address();
      assert.ok(addr && typeof addr === 'object');
      const baseUrl = `http://127.0.0.1:${addr.port}/api/experiments/multi-seed`;

      const baseCfg = buildDefaultExperimentConfig({
        presetId: 'cedar_ridge',
        seed: 777888,
        durationSteps: 6,
      });
      const msCfg = buildMultiSeedExperimentConfig(baseCfg, {
        name: 'API Validation Batch',
        baseSeed: 777888,
        pairCount: 2,
        bootstrapResamples: 300,
      });
      const out = await runMultiSeedExperimentIncremental({
        config: msCfg,
        yieldBetweenPairs: async () => {},
      });
      assert.ok(out.record);
      const validRec = out.record;

      const post = async (payload: unknown) => {
        const resp = await fetch(baseUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        return { status: resp.status, body: (await resp.json()) as Record<string, unknown> };
      };

      // 1) Valid record accepted (201)
      const okRes = await post({ record: validRec });
      assert.equal(okRes.status, 201);

      const getRes = await fetch(baseUrl);
      assert.equal(getRes.status, 200);
      const listBody = (await getRes.json()) as { multiSeedExperiments: MultiSeedExperimentRecord[] };
      assert.equal(listBody.multiSeedExperiments.length, 1);
      assert.equal(listBody.multiSeedExperiments[0].id, validRec.id);

      // 2) Incomplete completedPairs rejected (400)
      const incompletePairs = { ...validRec, completedPairs: 1 };
      assert.equal((await post({ record: incompletePairs })).status, 400);

      // 3) Spoofed completedPairs === pairCount with truncated pairSummaries rejected (400)
      const truncatedSummaries = {
        ...validRec,
        completedPairs: 2,
        pairSummaries: validRec.pairSummaries.slice(0, 1),
      };
      assert.equal((await post({ record: truncatedSummaries })).status, 400);

      // 4) Spoofed derivedSeeds length mismatch rejected (400)
      const badDerivedSeeds = {
        ...validRec,
        derivedSeeds: validRec.derivedSeeds.slice(0, 1),
      };
      assert.equal((await post({ record: badDerivedSeeds })).status, 400);

      // 5) Invalid presetId rejected (400)
      const badPreset = {
        ...validRec,
        config: {
          ...validRec.config,
          baseConfig: {
            ...validRec.config.baseConfig,
            presetId: 'nonexistent_terrain_preset',
          },
        },
      };
      assert.equal((await post({ record: badPreset })).status, 400);

      // 6) Missing or invalid nested overallVerdictCounts rejected (400)
      const badVerdictsNeg = {
        ...validRec,
        overallVerdictCounts: {
          ...validRec.overallVerdictCounts,
          optimized_better: -1,
        },
      };
      assert.equal((await post({ record: badVerdictsNeg })).status, 400);

      const missingVerdicts = { ...validRec } as Record<string, unknown>;
      delete missingVerdicts.overallVerdictCounts;
      assert.equal((await post({ record: missingVerdicts })).status, 400);

      // 7) Invalid pairCount out of range or missing metricSummaries rejected (400)
      const badPairCount = {
        ...validRec,
        config: { ...validRec.config, pairCount: 31 },
      };
      assert.equal((await post({ record: badPairCount })).status, 400);

      const emptyMetrics = { ...validRec, metricSummaries: [] };
      assert.equal((await post({ record: emptyMetrics })).status, 400);

      // 8) DELETE/:id works and second delete returns 404
      const delRes = await fetch(`${baseUrl}/${encodeURIComponent(validRec.id)}`, {
        method: 'DELETE',
      });
      assert.equal(delRes.status, 200);
      const delMissing = await fetch(`${baseUrl}/${encodeURIComponent(validRec.id)}`, {
        method: 'DELETE',
      });
      assert.equal(delMissing.status, 404);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  await test('7. Isolated ExperimentStore preserves legacy files, enforces 25-batch cap, isolates single-seed records, and supports deletion', async () => {
    const tmpDir = makeTempDir('fireline-e44b-store-');
    const storeFile = path.join(tmpDir, 'legacy-store.json');

    try {
      // Legacy file without `multiSeedExperiments` property
      const legacySingleRecord = { id: 'LEGACY-EXP-1' } as unknown as ExperimentRecord;
      fs.writeFileSync(
        storeFile,
        JSON.stringify({
          experiments: [legacySingleRecord],
          lastUpdatedAt: '2025-01-01T00:00:00.000Z',
        }),
        'utf-8'
      );

      const store = new ExperimentStore(storeFile);
      assert.equal(store.list().experiments.length, 1);
      assert.equal(store.list().experiments[0].id, 'LEGACY-EXP-1');
      assert.deepEqual(store.listMultiSeed().multiSeedExperiments, []);

      const baseCfg = buildDefaultExperimentConfig({
        presetId: 'cedar_ridge',
        seed: 555777,
        durationSteps: 6,
      });
      const msCfg = buildMultiSeedExperimentConfig(baseCfg, {
        name: 'Isolated Store Batch',
        baseSeed: 555777,
        pairCount: 2,
        bootstrapResamples: 300,
      });
      const out = await runMultiSeedExperimentIncremental({
        config: msCfg,
        yieldBetweenPairs: async () => {},
      });
      assert.ok(out.record);
      const template = out.record;

      // Verify adding 27 unique batches enforces MAX_STORED_MULTI_SEED = 25 without touching legacy single-seed
      for (let i = 0; i < 27; i++) {
        store.addMultiSeed({
          ...template,
          id: `MSEXP-CAP-${i}`,
        });
      }
      const listed = store.listMultiSeed().multiSeedExperiments;
      assert.equal(listed.length, 25);
      assert.equal(listed[0].id, 'MSEXP-CAP-26');
      assert.equal(listed[24].id, 'MSEXP-CAP-2');
      assert.equal(listed.some((e) => e.id === 'MSEXP-CAP-0' || e.id === 'MSEXP-CAP-1'), false);
      assert.equal(store.list().experiments.length, 1);

      // Re-load from disk to verify persistence integrity
      const reloaded = new ExperimentStore(storeFile);
      assert.equal(reloaded.listMultiSeed().multiSeedExperiments.length, 25);
      assert.equal(reloaded.list().experiments[0].id, 'LEGACY-EXP-1');

      // Deletion & clearMultiSeed leave single-seed intact
      const removed = reloaded.removeMultiSeed('MSEXP-CAP-26');
      assert.equal(removed.deleted, true);
      assert.equal(removed.multiSeedExperiments.length, 24);
      assert.equal(reloaded.list().experiments.length, 1);

      const cleared = reloaded.clearMultiSeed();
      assert.equal(cleared.multiSeedExperiments.length, 0);
      assert.equal(reloaded.list().experiments.length, 1);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  console.log(`\nAll ${passed} Stage E4.4b tests passed.`);
}

runAll().catch((err) => {
  console.error(err);
  process.exit(1);
});
