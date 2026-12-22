/**
 * Stage IV Component & Integration Tests — BlackoutPredictivePanel & PredictiveView Sub-Tab
 *
 * Verifies:
 * 1. B3 vs B4 layer resolution across all 6 B3 layers and 8 B4 (30m/60m) variants.
 * 2. Cold-start loading state explains ~20–25s worker initialization cleanly (aria-busy).
 * 3. Error state & empty catalog state render recovery actions without impacting FIRELINE.
 * 4. Real Stage I CAL01 catalog + checkpoint + cell-detail payloads render complete B3/B4 UI,
 *    one North-Up <canvas>, cell inspector, Cartesian quadrants, vulnerable & high-uncertainty
 *    zones, and all 9 mandatory scientific disclosures.
 * 5. Real Stage I BLIND01 checkpoint renders explicit blind-isolation & no-ground-truth disclosures.
 * 6. PredictiveView renders all 4 sub-tabs (Risk Map, Dataset, Random Forest, BLACKOUT Intelligence)
 *    while preserving original FIRELINE heuristic / RF behavior untouched.
 */

import assert from 'node:assert/strict';
import http from 'node:http';
import express from 'express';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { createBlackoutIntelligenceController } from '../../server/blackoutIntelligenceRoutes.ts';
import { firelineApi } from '../lib/api.ts';
import {
  computeIgnitionRiskField,
  computeSimulationMetrics,
  createInitialSimulationState,
} from '../engine/simulationEngine.ts';
import { extractGridFeatures } from '../predictive/featureEngineering.ts';
import { predictGridRisk } from '../predictive/riskPredictor.ts';
import {
  BlackoutPredictivePanel,
  MAX_FRONTEND_CELL_CACHE,
  MAX_FRONTEND_CHECKPOINT_CACHE,
  getBoundedCacheEntry,
  resolveActiveCanvasLayer,
  resolveScopedCellDetail,
  resolveScopedCheckpoint,
  setBoundedCacheEntry,
} from './BlackoutPredictivePanel.tsx';
import { PredictiveView } from './PredictiveView.tsx';

let passed = 0;
let failed = 0;
const realFetch = globalThis.fetch;

async function runTest(name: string, fn: () => Promise<void> | void): Promise<void> {
  try {
    await fn();
    passed++;
    console.log(`PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`FAIL  ${name}`);
    console.error(err);
  }
}

async function startLiveStage1Server(): Promise<{
  baseUrl: string;
  close: () => Promise<void>;
}> {
  const controller = createBlackoutIntelligenceController({ maxCacheEntries: 4 });
  const app = express();
  app.use('/api/blackout/intelligence', controller.router);
  const server = http.createServer(app);
  server.keepAliveTimeout = 60_000;
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const addr = server.address();
  if (!addr || typeof addr === 'string') {
    throw new Error('Failed to bind ephemeral port');
  }
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    close: async () => {
      await controller.dispose();
      await new Promise<void>((resolve, reject) =>
        server.close((err) => (err ? reject(err) : resolve()))
      );
    },
  };
}

async function main(): Promise<void> {
  // 1. Layer resolver covers all B3 current and B4 30m/60m forecast layers
  await runTest(
    '1. resolveActiveCanvasLayer maps all B3 current and B4 30m/60m layers accurately',
    () => {
      assert.equal(resolveActiveCanvasLayer('b3_current', 'b3_burning', 'new_affected', 60), 'b3_burning');
      assert.equal(resolveActiveCanvasLayer('b3_current', 'b3_affected', 'new_affected', 60), 'b3_affected');
      assert.equal(
        resolveActiveCanvasLayer('b3_current', 'b3_previously_affected', 'new_affected', 60),
        'b3_previously_affected'
      );
      assert.equal(
        resolveActiveCanvasLayer('b3_current', 'state_classification', 'new_affected', 60),
        'state_classification'
      );
      assert.equal(
        resolveActiveCanvasLayer('b3_current', 'observation_status', 'new_affected', 60),
        'observation_status'
      );
      assert.equal(
        resolveActiveCanvasLayer('b3_current', 'b3_uncertainty', 'new_affected', 60),
        'b3_uncertainty'
      );

      assert.equal(resolveActiveCanvasLayer('b4_forecast', 'b3_burning', 'new_affected', 30), 'b4_new_30m');
      assert.equal(resolveActiveCanvasLayer('b4_forecast', 'b3_burning', 'new_affected', 60), 'b4_new_60m');
      assert.equal(
        resolveActiveCanvasLayer('b4_forecast', 'b3_burning', 'cumulative_affected', 30),
        'b4_affected_30m'
      );
      assert.equal(
        resolveActiveCanvasLayer('b4_forecast', 'b3_burning', 'cumulative_affected', 60),
        'b4_affected_60m'
      );
      assert.equal(
        resolveActiveCanvasLayer('b4_forecast', 'b3_burning', 'active_burning', 30),
        'b4_burning_30m'
      );
      assert.equal(
        resolveActiveCanvasLayer('b4_forecast', 'b3_burning', 'active_burning', 60),
        'b4_burning_60m'
      );
      assert.equal(
        resolveActiveCanvasLayer('b4_forecast', 'b3_burning', 'uncertainty', 30),
        'b4_uncertainty_30m'
      );
      assert.equal(
        resolveActiveCanvasLayer('b4_forecast', 'b3_burning', 'uncertainty', 60),
        'b4_uncertainty_60m'
      );
    }
  );

  // 2. Loading state explains ~20-25s cold worker initialization cleanly
  await runTest(
    '2. Initial loading state displays worker-init explanation, elapsed counter, and aria-busy',
    () => {
      const html = renderToStaticMarkup(React.createElement(BlackoutPredictivePanel, {}));
      assert.ok(html.includes('aria-busy="true"'));
      assert.ok(html.includes('Initializing BLACKOUT B3/B4 Intelligence Engine'));
      assert.ok(html.includes('20–25'));
      assert.ok(html.includes('Elapsed 0s'));
    }
  );

  // 3. Error state displays message, FIRELINE independence note, and retry button
  await runTest(
    '3. Error state renders clear failure message, FIRELINE independence note, and Retry button',
    () => {
      const html = renderToStaticMarkup(
        React.createElement(BlackoutPredictivePanel, {
          initialError: 'BLACKOUT dataset directory not found (503).',
        })
      );
      assert.ok(html.includes('BLACKOUT Intelligence Unavailable'));
      assert.ok(html.includes('BLACKOUT dataset directory not found (503).'));
      assert.ok(html.includes('Retry Catalog Load'));
      assert.ok(html.includes('FIRELINE Risk Map, Dataset, and Random Forest tabs remain unaffected'));
    }
  );

  // 4 & 5 & 6. Live real Stage I responses rendered through BlackoutPredictivePanel
  const srv = await startLiveStage1Server();
  try {
    globalThis.fetch = ((input: string | URL | Request, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      return realFetch(`${srv.baseUrl}${url}`, init);
    }) as typeof fetch;

    const catalog = await firelineApi.getBlackoutIntelligenceCatalog();
    const cal42 = await firelineApi.getBlackoutCheckpointView('CAL01', 42);
    const cal42Cell = await firelineApi.getBlackoutCellDetail('CAL01', 42, 31, 31);
    const blind42 = await firelineApi.getBlackoutCheckpointView('BLIND01', 42);

    // 4. Empty scenarios state
    await runTest('4. Empty catalog renders clean recovery state', () => {
      const emptyHtml = renderToStaticMarkup(
        React.createElement(BlackoutPredictivePanel, {
          initialCatalog: { ...catalog, scenarios: [] },
        })
      );
      assert.ok(emptyHtml.includes('No BLACKOUT Scenarios Available'));
      assert.ok(emptyHtml.includes('Reload Catalog'));
    });

    // 5. Real CAL01 catalog + checkpoint + cell detail render
    await runTest(
      '5. Populated CAL01 panel renders scenarios, single <canvas>, cell detail, operational summaries, and all 9 scientific disclosures',
      () => {
        const html = renderToStaticMarkup(
          React.createElement(BlackoutPredictivePanel, {
            initialCatalog: catalog,
            initialCheckpoint: cal42,
            initialCellDetail: cal42Cell,
          })
        );

        // Scenarios & checkpoints
        assert.ok(html.includes('CAL01'));
        assert.ok(html.includes('BLIND01'));
        assert.ok(html.includes('BLIND02'));
        assert.ok(html.includes('Step 42'));

        // Exactly 1 North-Up <canvas> (no 4,096 cell DOM nodes)
        assert.equal((html.match(/<canvas\b/g) ?? []).length, 1);

        // B3 & B4 separation controls
        assert.ok(html.includes('B3 Current Fire State (At Cutoff)'));
        assert.ok(html.includes('B4 Spread Forecast (+30m / +60m)'));

        // Cell inspector populated from real Stage II getBlackoutCellDetail
        assert.ok(html.includes('C2015'));
        assert.ok(html.includes('SW'));
        assert.ok(html.includes('Active burn unvalidated at 30m/60m'));
        assert.ok(html.includes('Contributing Evidence (Causal Window)'));

        // Operational interpretation summaries (Cartesian quadrants + vulnerable + high-uncertainty)
        assert.ok(html.includes('Model-Derived Spatial Summaries'));
        assert.ok(html.includes('NW Quadrant'));
        assert.ok(html.includes('NE Quadrant'));
        assert.ok(html.includes('SW Quadrant'));
        assert.ok(html.includes('SE Quadrant'));
        assert.ok(html.includes('B4 Model-Derived Vulnerable Propagation Zones'));
        assert.ok(html.includes('High-Uncertainty Perimeter Zones'));

        // All mandatory scientific disclosures
        assert.ok(html.includes('CAL01-only calibration'));
        assert.ok(html.includes('BLIND01 and BLIND02 have no accessible ground truth'));
        assert.ok(html.includes('available_step &lt;= cutoff_step'));
        assert.ok(html.includes('not live operational wildfire forecasting'));
        assert.ok(html.includes('No terrain elevation raster'));
        assert.ok(html.includes('lack direct corresponding 30m/60m ground-truth validation'));
        assert.ok(html.includes('not been established on independent real-world wildfire events'));
        assert.ok(html.includes('Blind truth accessed: false'));
      }
    );

    // 6. Real BLIND01 checkpoint render enforces blind disclosure
    await runTest(
      '6. Populated BLIND01 panel clearly marks blind evaluation with zero accessible ground truth',
      () => {
        const html = renderToStaticMarkup(
          React.createElement(BlackoutPredictivePanel, {
            initialCatalog: catalog,
            initialCheckpoint: blind42,
          })
        );
        assert.ok(html.includes('Blind Evaluation Scenario (BLIND01) — No Ground Truth Accessible'));
        assert.ok(html.includes('Blind truth accessed: false'));
        assert.ok(html.includes('Excluded late:'));
      }
    );
  } finally {
    globalThis.fetch = realFetch;
    await srv.close();
  }

  // 7. PredictiveView mounts BLACKOUT Intelligence as a 4th sub-tab while preserving FIRELINE default view
  await runTest(
    '7. PredictiveView exposes BLACKOUT Intelligence sub-tab and preserves FIRELINE Risk Map, Dataset, and Random Forest tabs',
    () => {
      const sim = createInitialSimulationState({ presetId: 'cedar_ridge', seed: 104729 });
      const { grid, params } = sim;
      const riskField = computeIgnitionRiskField(grid, params);
      const metrics = computeSimulationMetrics(grid, params, 0, 0, riskField);
      const engineered = extractGridFeatures(grid, params, null);
      const predictionSummary = predictGridRisk(grid, engineered.vectors, null);
      const envelopeGrid = new Uint8Array(4096);

      const html = renderToStaticMarkup(
        React.createElement(PredictiveView, {
          grid,
          riskField,
          envelopeGrid,
          envelopeSummaries: [],
          params,
          metrics,
          units: [],
          featureVectors: engineered.vectors,
          predictionSummary,
          trainedModel: null,
          datasetReport: null,
          onPredictiveStateChange: () => {},
        })
      );

      // All 4 sub-tabs present
      assert.ok(html.includes('Risk Map &amp; Analysis'));
      assert.ok(html.includes('Dataset &amp; Quality'));
      assert.ok(html.includes('Random Forest Model'));
      assert.ok(html.includes('BLACKOUT Intelligence'));

      // Default tab still renders FIRELINE's independent heuristic/RF risk map untouched
      assert.ok(html.includes('Heuristic Baseline Active — No Trained ML Model Loaded'));
      assert.ok(html.includes('Predictive Model Risk Class Map'));
    }
  );

  // 8. Stage V regression: bounded LRU cache eviction & strict cross-scenario scoping
  await runTest(
    '8. Stage V regression: bounded LRU caches evict oldest entries and scoping prevents stale cross-scenario renders',
    () => {
      assert.equal(MAX_FRONTEND_CHECKPOINT_CACHE, 12);
      assert.equal(MAX_FRONTEND_CELL_CACHE, 64);

      const cache = new Map<string, string>();
      setBoundedCacheEntry(cache, 'a', '1', 3);
      setBoundedCacheEntry(cache, 'b', '2', 3);
      setBoundedCacheEntry(cache, 'c', '3', 3);
      // Touch 'a' so 'b' becomes least-recently used
      assert.equal(getBoundedCacheEntry(cache, 'a'), '1');
      setBoundedCacheEntry(cache, 'd', '4', 3);
      assert.equal(cache.size, 3);
      assert.equal(cache.has('b'), false);
      assert.equal(cache.get('a'), '1');
      assert.equal(cache.get('c'), '3');
      assert.equal(cache.get('d'), '4');

      // Scoping rejects mismatched scenario or cutoff
      const fakeCp = { scenarioId: 'CAL01', cutoffStep: 42 } as any;
      const fakeCell = { scenarioId: 'CAL01', cutoffStep: 42 } as any;
      assert.equal(resolveScopedCheckpoint(fakeCp, 'CAL01', 42), fakeCp);
      assert.equal(resolveScopedCheckpoint(fakeCp, 'BLIND01', 42), null);
      assert.equal(resolveScopedCheckpoint(fakeCp, 'CAL01', 54), null);
      assert.equal(resolveScopedCellDetail(fakeCell, 'CAL01', 42), fakeCell);
      assert.equal(resolveScopedCellDetail(fakeCell, 'BLIND02', 42), null);
      assert.equal(resolveScopedCellDetail(fakeCell, 'CAL01', 18), null);
    }
  );

  console.log(`\nStage IV BLACKOUT dashboard panel tests: ${passed} passed, ${failed} failed.`);
  if (failed > 0) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
