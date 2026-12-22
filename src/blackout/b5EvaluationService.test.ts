import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import {
  DEFAULT_BLACKOUT_DIR,
  loadBlackoutDatasetFromContents,
  loadBlackoutDatasetFromDir,
  type BlackoutDatasetService,
} from './datasetService.ts';
import { formatCellIdFromCoords } from './cellMapping.ts';
import {
  B5_UNIFIED_EVALUATION_VERSION,
  createBlackoutEvaluationService,
} from './b5EvaluationService.ts';
import { BlackoutEvaluationView } from '../components/BlackoutEvaluationView.tsx';
import type { BlackoutRawFileMap } from './types.ts';
import type { B5RobustnessExperimentConfig } from './b5Types.ts';

interface TestCase {
  name: string;
  fn: () => void;
}

const tests: TestCase[] = [];
function test(name: string, fn: () => void): void {
  tests.push({ name, fn });
}

function buildCompactSyntheticDataset(): BlackoutRawFileMap {
  const sensorSources = [
    'source_id,sensor_type,thermal_units,description',
    'DRONE_A,drone,pct,High reliability drone',
    'DRONE_B,drone,pct,Medium reliability drone',
    'SAT_A,satellite,fraction_or_pct,Coarse satellite',
    'GROUND_A,ground,pct,Ground sensor',
  ].join('\n');

  const scenarioCatalog = [
    'scenario_id,split,initial_step,last_truth_step,initial_ignition_cell',
    'CAL01,calibration,0,36,C2015',
    'BLIND01,blind,0,36,C2015',
    'BLIND02,blind,0,36,C2015',
  ].join('\n');

  const checkpoints = [
    'scenario_id,cutoff_step,cutoff_minute,forecast_horizon_steps_1,forecast_horizon_steps_2',
    'CAL01,12,120,3,6',
    'CAL01,24,240,3,6',
    'BLIND01,12,120,3,6',
    'BLIND01,24,240,3,6',
    'BLIND02,12,120,3,6',
    'BLIND02,24,240,3,6',
  ].join('\n');

  const wxRows = [
    'scenario_id,packet_id,station_id,event_step,available_step,x_m,y_m,wind_speed,speed_unit,wind_from_deg,temp_c,humidity_pct',
  ];
  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    for (let step = 6; step <= 30; step += 2) {
      const avail = step === 12 ? 16 : step + 1;
      wxRows.push(`${sc},W_${sc}_${step}_A,WX_1,${step},${avail},2500,2500,8.5,m/s,270,30,38`);
      wxRows.push(`${sc},W_${sc}_${step}_B,WX_2,${step},${step},3200,3200,9.0,m/s,268,31,36`);
    }
  }

  const thRows = [
    'scenario_id,packet_id,source_id,cell_id,event_step,available_step,thermal_value,thermal_unit,quality_hint',
  ];
  let pid = 1;
  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    for (const cutoff of [12, 24]) {
      const rNow = cutoff === 12 ? 3 : 6;
      for (let dy = -rNow - 2; dy <= rNow + 2; dy++) {
        for (let dx = -rNow - 2; dx <= rNow + 2; dx++) {
          const x = 31 + dx;
          const y = 31 + dy;
          const dist = Math.hypot(dx, dy);
          const cid = formatCellIdFromCoords(x, y);
          const burning = dist <= rNow && dist >= rNow - 2.2;
          thRows.push(
            `${sc},T${pid++},DRONE_A,${cid},${cutoff - 1},${cutoff},${burning ? 78 : 6},pct,0.92`
          );
          if ((dx + dy) % 2 === 0) {
            thRows.push(
              `${sc},T${pid++},DRONE_B,${cid},${cutoff - 1},${cutoff},${burning ? 72 : 8},pct,0.82`
            );
          }
          if ((dx - dy) % 2 === 0) {
            thRows.push(
              `${sc},T${pid++},SAT_A,${cid},${cutoff - 2},${cutoff},${burning ? 0.68 : 0.08},fraction,0.75`
            );
          }
        }
      }
    }
  }

  const truthRows = [
    'scenario_id,cutoff_step,cell_id,burning_now,affected_now,new_affected_3,new_affected_6,burnable',
  ];
  for (const cutoff of [12, 24]) {
    const rNow = cutoff === 12 ? 3 : 6;
    const r3 = rNow + 1.4;
    const r6 = rNow + 2.8;
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const dx = x - 31;
        const dy = y - 31;
        const effDist = dx > 0 ? Math.hypot(dx * 0.8, dy) : Math.hypot(dx, dy);
        const affNow = effDist <= rNow ? 1 : 0;
        const burnNow = affNow === 1 && effDist >= rNow - 2.2 ? 1 : 0;
        const new3 = affNow === 0 && effDist <= r3 ? 1 : 0;
        const new6 = affNow === 0 && effDist <= r6 ? 1 : 0;
        truthRows.push(
          `CAL01,${cutoff},${formatCellIdFromCoords(x, y)},${burnNow},${affNow},${new3},${new6},1`
        );
      }
    }
  }

  return {
    sensorSources,
    scenarioCatalog,
    checkpoints,
    thermalPackets: thRows.join('\n'),
    weatherPackets: wxRows.join('\n'),
    calibrationTruth: truthRows.join('\n'),
  };
}

function hashBundle(ds: BlackoutDatasetService): string {
  const h = crypto.createHash('sha256');
  h.update(JSON.stringify(ds.dataset.thermalPackets));
  h.update(JSON.stringify(ds.dataset.weatherPackets));
  h.update(JSON.stringify(ds.dataset.calibrationTruth));
  return h.digest('hex');
}

const COMPACT_EXPERIMENTS: B5RobustnessExperimentConfig[] = [
  {
    experimentId: 'compact_drop_drone_a',
    perturbationType: 'source_blackout',
    label: 'Source Dropout: DRONE_A',
    description: 'Removes DRONE_A on CAL01',
    seed: 7001,
    severityLevel: 0.35,
    targetScenario: 'CAL01',
    cutoffSteps: [12, 24],
    params: { droppedSources: 'DRONE_A' },
  },
  {
    experimentId: 'compact_wind_spikes',
    perturbationType: 'weather_speed_spike_injection',
    label: 'Extreme Wind Spikes',
    description: 'Injects 110 m/s wind anomalies on CAL01',
    seed: 7002,
    severityLevel: 0.4,
    targetScenario: 'CAL01',
    cutoffSteps: [12, 24],
    params: { spikeRate: 0.4, minSpikeMs: 100, maxSpikeMs: 120 },
  },
  {
    experimentId: 'compact_blind01_dropout',
    perturbationType: 'source_blackout',
    label: 'Blind Stability: BLIND01 DRONE_A',
    description: 'Unsupervised BLIND01 check',
    seed: 7003,
    severityLevel: 0.35,
    targetScenario: 'BLIND01',
    cutoffSteps: [12, 24],
    params: { droppedSources: 'DRONE_A' },
  },
];

const syntheticDs = loadBlackoutDatasetFromContents(buildCompactSyntheticDataset());

test('1. Unified service populates all B5 sections, caches cleanly, and avoids duplicate work', () => {
  const svc = createBlackoutEvaluationService({
    datasetService: syntheticDs,
    experiments: COMPACT_EXPERIMENTS,
    sensitivityCutoffStep: 12,
  });

  assert.equal(svc.getStatus().status, 'idle');
  assert.equal(svc.getCachedEvaluation(), null);

  const first = svc.runEvaluation();
  assert.equal(first.status, 'completed');
  assert.equal(first.errorMessage, null);
  assert.equal(first.metadata.evaluationVersion, B5_UNIFIED_EVALUATION_VERSION);
  assert.equal(first.metadata.generatedOffline, true);
  assert.equal(first.metadata.deterministic, true);
  assert.ok(first.metadata.runId.startsWith('b54-'));

  assert.ok(first.executiveSummary !== null);
  assert.ok(first.report !== null);
  assert.ok(first.visualizationPayload !== null);

  assert.ok(first.report!.baselineComparison.pooledComparisons.length >= 4);
  assert.equal(first.report!.robustnessResults.length, COMPACT_EXPERIMENTS.length);
  assert.equal(first.report!.uncertaintyAnalysis.errorCalibrationByTarget.length, 2);
  assert.equal(first.report!.sensitivityResults.length, 5);
  assert.ok(first.report!.limitations.length >= 6);

  // Subsequent call without forceRecompute returns exact cached object reference
  const second = svc.runEvaluation();
  assert.strictEqual(second, first);
  assert.equal(svc.getStatus().status, 'completed');
  assert.equal(svc.getStatus().hasCachedResult, true);
});

test('2. Deterministic outputs & JSON export round-trip with provenance and seeds', () => {
  const svcA = createBlackoutEvaluationService({
    datasetService: syntheticDs,
    experiments: COMPACT_EXPERIMENTS,
    sensitivityCutoffStep: 12,
  });
  const svcB = createBlackoutEvaluationService({
    datasetService: syntheticDs,
    experiments: COMPACT_EXPERIMENTS,
    sensitivityCutoffStep: 12,
  });

  const outA = svcA.runEvaluation();
  const outB = svcB.runEvaluation();

  assert.equal(outA.metadata.runId, outB.metadata.runId);
  assert.equal(JSON.stringify(outA.report), JSON.stringify(outB.report));
  assert.equal(
    JSON.stringify(outA.visualizationPayload),
    JSON.stringify(outB.visualizationPayload)
  );
  assert.equal(JSON.stringify(outA.executiveSummary), JSON.stringify(outB.executiveSummary));

  const fixedTs = '2026-12-21T09:30:00.000Z';
  const fullJson = svcA.exportReportJson({ exportedAtIso: fixedTs });
  const parsedFull = JSON.parse(fullJson) as {
    schemaVersion: string;
    exportedAtIso: string;
    metadata: { runId: string; seedsUsed: number[] };
    report: { isolationAudit: { blindGroundTruthAccessed: boolean } };
  };
  assert.equal(parsedFull.schemaVersion, B5_UNIFIED_EVALUATION_VERSION);
  assert.equal(parsedFull.exportedAtIso, fixedTs);
  assert.equal(parsedFull.metadata.runId, outA.metadata.runId);
  assert.ok(parsedFull.metadata.seedsUsed.length > 0);
  assert.equal(parsedFull.report.isolationAudit.blindGroundTruthAccessed, false);

  const summaryJson = svcA.exportSummaryJson({ exportedAtIso: fixedTs });
  const parsedSummary = JSON.parse(summaryJson) as {
    baselineComparisonTable: unknown[];
    robustnessSeries: unknown[];
    sensitivitySummary: unknown[];
    limitations: string[];
  };
  assert.ok(parsedSummary.baselineComparisonTable.length >= 12);
  assert.equal(parsedSummary.robustnessSeries.length, COMPACT_EXPERIMENTS.length);
  assert.equal(parsedSummary.sensitivitySummary.length, 5);
  assert.ok(parsedSummary.limitations.length >= 6);
});

test('3. Blind scenario isolation, null blind accuracy fields, and original dataset immutability', () => {
  const beforeHash = hashBundle(syntheticDs);

  const guardedDs: BlackoutDatasetService = {
    ...syntheticDs,
    getCalibrationTruth: (scenarioId?: string, cutoffStep?: number) => {
      if (scenarioId !== 'CAL01') {
        throw new Error(`FORBIDDEN blind truth read for "${String(scenarioId)}"`);
      }
      return syntheticDs.getCalibrationTruth(scenarioId, cutoffStep);
    },
  };

  const svc = createBlackoutEvaluationService({
    datasetService: guardedDs,
    experiments: COMPACT_EXPERIMENTS,
    sensitivityCutoffStep: 12,
  });
  const out = svc.runEvaluation();

  const afterHash = hashBundle(syntheticDs);
  assert.equal(beforeHash, afterHash, 'Dataset was mutated during Stage B5.4 evaluation!');
  assert.equal(out.status, 'completed');
  assert.equal(out.report!.isolationAudit.blindGroundTruthAccessed, false);
  assert.equal(out.report!.isolationAudit.originalDatasetMutated, false);
  assert.deepEqual(out.report!.isolationAudit.evaluatedTruthScenarios, ['CAL01']);

  const blindRob = out.report!.robustnessResults.find(
    (r) => r.config.targetScenario === 'BLIND01'
  )!;
  assert.deepEqual(blindRob.cal01TargetDegradation, {});
  assert.equal(
    out.visualizationPayload!.robustnessSeries.find(
      (s) => s.experimentId === blindRob.config.experimentId
    )?.cal01New60BrierDelta,
    null
  );

  const blindSweep = out.report!.sensitivityResults.find((s) => s.scenarioId === 'BLIND01')!;
  for (const pt of blindSweep.points) {
    assert.equal(pt.cal01New30Brier, null);
    assert.equal(pt.cal01New60Brier, null);
    assert.equal(pt.cal01New30F1, null);
    assert.equal(pt.cal01New60F1, null);
  }
});

test('4. Error state handling captures failures explicitly without unhandled crashes', () => {
  const brokenDs: BlackoutDatasetService = {
    ...syntheticDs,
    getCalibrationTruth: () => [],
  };

  const svc = createBlackoutEvaluationService({ datasetService: brokenDs });
  const out = svc.runEvaluation();

  assert.equal(out.status, 'failed');
  assert.ok(typeof out.errorMessage === 'string' && out.errorMessage.length > 0);
  assert.equal(out.report, null);
  assert.equal(out.visualizationPayload, null);
  assert.equal(svc.getStatus().status, 'failed');
  assert.equal(svc.getStatus().hasCachedResult, false);
  assert.throws(() => svc.exportReportJson(), /Cannot export Stage B5 evaluation report/);
});

test('5. Judge-facing dashboard renders populated, loading, and error states cleanly', () => {
  // Error state render
  const errHtml = renderToStaticMarkup(
    React.createElement(BlackoutEvaluationView, {
      initialError: 'Simulated missing CSV error',
    })
  );
  assert.ok(errHtml.includes('Stage B5 Evaluation Unavailable'));
  assert.ok(errHtml.includes('Simulated missing CSV error'));
  assert.ok(errHtml.includes('Retry Evaluation'));

  // Loading state render (neither initialEvaluation nor initialError provided)
  const loadHtml = renderToStaticMarkup(React.createElement(BlackoutEvaluationView, {}));
  assert.ok(loadHtml.includes('Running offline Stage B5 scientific evaluation'));

  // Full populated dashboard render with all 7 required sections A–G
  const svc = createBlackoutEvaluationService({
    datasetService: syntheticDs,
    experiments: COMPACT_EXPERIMENTS,
    sensitivityCutoffStep: 12,
  });
  const bundle = svc.runEvaluation();
  const fullHtml = renderToStaticMarkup(
    React.createElement(BlackoutEvaluationView, { initialEvaluation: bundle })
  );

  assert.ok(fullHtml.includes('A. Executive Summary'));
  assert.ok(fullHtml.includes('B. Baseline Comparison'));
  assert.ok(fullHtml.includes('C. Probability Calibration'));
  assert.ok(fullHtml.includes('D. Robustness Analysis'));
  assert.ok(fullHtml.includes('E. Uncertainty Quality'));
  assert.ok(fullHtml.includes('F. Environmental Sensitivity'));
  assert.ok(fullHtml.includes('G. Scientific Limitations'));
  assert.ok(fullHtml.includes('Export Full JSON'));
  assert.ok(fullHtml.includes('Download Summary JSON'));
  assert.ok(fullHtml.includes(bundle.metadata.runId));
  assert.ok(fullHtml.includes('Persistence'));
  assert.ok(fullHtml.includes('Physics-Only'));
  assert.ok(fullHtml.includes('Full Stage B4'));
});

if (fs.existsSync(DEFAULT_BLACKOUT_DIR)) {
  test('6. Real THE BLACKOUT dataset end-to-end Stage B5.4 service, JSON export & dashboard render', () => {
    const realDs = loadBlackoutDatasetFromDir(DEFAULT_BLACKOUT_DIR);
    const beforeThermalLen = realDs.dataset.thermalPackets.length;
    const beforeWeatherLen = realDs.dataset.weatherPackets.length;
    const beforeSample = JSON.stringify(realDs.dataset.thermalPackets[0]);

    const svc = createBlackoutEvaluationService({ datasetService: realDs });
    const bundle = svc.runEvaluation();

    assert.equal(bundle.status, 'completed');
    assert.equal(realDs.dataset.thermalPackets.length, beforeThermalLen);
    assert.equal(realDs.dataset.weatherPackets.length, beforeWeatherLen);
    assert.equal(JSON.stringify(realDs.dataset.thermalPackets[0]), beforeSample);

    assert.deepEqual(bundle.executiveSummary!.datasetSummary.cal01CheckpointsEvaluated, [
      18, 30, 42, 54, 66,
    ]);
    assert.equal(bundle.report!.baselineComparison.pooledComparisons.length, 5);
    assert.equal(bundle.report!.robustnessResults.length, 11);
    assert.equal(bundle.report!.uncertaintyAnalysis.blindUncertaintySnapshots.length, 10);
    assert.equal(bundle.report!.sensitivityResults.length, 5);
    assert.equal(bundle.report!.isolationAudit.blindGroundTruthAccessed, false);
    assert.equal(bundle.report!.isolationAudit.originalDatasetMutated, false);
    assert.equal(bundle.report!.isolationAudit.verifiedIsolated, true);

    const parsedExport = JSON.parse(svc.exportReportJson({ pretty: false })) as {
      metadata: { runId: string };
      report: { isolationAudit: { blindGroundTruthAccessed: boolean } };
    };
    assert.equal(parsedExport.metadata.runId, bundle.metadata.runId);
    assert.equal(parsedExport.report.isolationAudit.blindGroundTruthAccessed, false);

    // Render dashboard with real THE BLACKOUT bundle
    const html = renderToStaticMarkup(
      React.createElement(BlackoutEvaluationView, { initialEvaluation: bundle })
    );
    assert.ok(html.includes('THE BLACKOUT'));
    assert.ok(html.includes('60,533 thermal'));
    assert.ok(html.includes('4,087 weather'));
    assert.ok(html.includes('20,480 rows'));
    assert.ok(html.includes('A. Executive Summary'));
    assert.ok(html.includes('G. Scientific Limitations'));
  });
}

let passed = 0;
let failed = 0;
for (const tc of tests) {
  try {
    tc.fn();
    passed++;
    console.log(`PASS  ${tc.name}`);
  } catch (err) {
    failed++;
    console.error(`FAIL  ${tc.name}`);
    console.error(err);
  }
}

console.log(`\nB5.4 unified service & dashboard tests: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
