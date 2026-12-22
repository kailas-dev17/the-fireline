import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { loadBlackoutDatasetFromDir } from '../blackout/datasetService.ts';
import { generateTerrainGrid } from '../engine/gridInit.ts';
import { DEFAULT_ENV_PARAMS } from '../engine/envParams.ts';
import { CellState } from '../types/fireline.ts';
import { buildCal01CalibrationDataset } from './blackoutCalibrationBuilder.ts';
import {
  isCal01SixFeatureModel,
  trainCal01RandomForestModel,
} from './blackoutCalibrationTrainer.ts';
import { extractGridFeatures } from './featureEngineering.ts';
import { buildCsvSchemaTemplate, parseRawDataset, preprocessDataset } from './preprocessing.ts';
import { trainRandomForestModel } from './randomForest.ts';
import { inspectCellPrediction, predictGridRisk } from './riskPredictor.ts';
import {
  CAL01_CAUSAL_FEATURE_NAMES,
  ENGINEERED_FEATURE_NAMES,
  type TrainedRandomForestModel,
} from './types.ts';

async function runTests() {
  let passed = 0;
  async function test(name: string, fn: () => void | Promise<void>) {
    await fn();
    passed++;
    console.log(`PASS: ${name}`);
  }

  // Build shared CAL01 dataset once for fast deterministic verification
  const dataset = buildCal01CalibrationDataset();

  await test('Exact CAL01 cohort size (12,520) and exact 3-class ground-truth counts', () => {
    assert.equal(dataset.scenarioId, 'CAL01');
    assert.deepEqual(dataset.checkpoints, [18, 30, 42, 54, 66]);
    assert.equal(dataset.records.length, 12520);
    assert.deepEqual(dataset.classDistribution, {
      LOW: 10827,
      MODERATE: 796,
      HIGH: 897,
      CRITICAL: 0,
    });
    assert.deepEqual(dataset.checkpointCounts, {
      18: 3720,
      30: 3321,
      42: 2679,
      54: 1830,
      66: 970,
    });
  });

  await test('Exact 6-feature causal schema with zero non-causal/terrain features', () => {
    assert.deepEqual(dataset.featureNames, [...CAL01_CAUSAL_FEATURE_NAMES]);
    assert.equal(dataset.featureNames.length, 6);
    const forbidden = [
      'vegetationDensity',
      'vegetationMoisturePct',
      'elevationM',
      'slopeDeg',
      'historicalFireOccurrence',
      'burning_now',
      'affected_now',
      'new_affected_3',
      'new_affected_6',
    ];
    for (const r of dataset.records.slice(0, 50)) {
      const keys = Object.keys(r.rawFeatures);
      assert.equal(keys.length, 6);
      for (const f of forbidden) {
        assert.equal(keys.includes(f), false, `Forbidden key leaked into rawFeatures: ${f}`);
      }
    }
  });

  await test('Strict CAL01 isolation and temporal causality (available_step <= cutoff_step)', () => {
    assert.equal(dataset.temporalIntegrityVerified, true);
    assert.equal(dataset.blindGroundTruthAccessed, false);
    assert.ok(dataset.excludedLateThermalTotal > 0, 'Expected late thermal packets to be excluded');
    assert.ok(dataset.excludedLateWeatherTotal > 0, 'Expected late weather packets to be excluded');
  });

  await test('Zero target leakage: features come from B3 reconstruction, not truth burning_now', () => {
    const svc = loadBlackoutDatasetFromDir();
    const truth18 = svc.getCalibrationTruth('CAL01', 18);
    const truthByCell = new Map(truth18.map((t) => [t.cell_id, t]));
    // Verify dataset includes cells matching unburned burnable truth cohort ONLY
    const cp18 = dataset.records.filter((r) => r.checkpointStep === 18);
    assert.equal(cp18.length, 3720);
    for (const rec of cp18) {
      const t = truthByCell.get(rec.cellId);
      assert.ok(t);
      assert.equal(t.affected_now, 0);
      assert.equal(t.burnable, 1);
    }
    // Check that B3 distance can differ from exact truth burning_now distance (proves B3 source, not truth copy)
    const truthBurn: Array<{ x: number; y: number }> = [];
    for (const t of truth18) {
      if (t.burning_now === 1 && t.cellCoord) {
        truthBurn.push({ x: t.cellCoord.x, y: t.cellCoord.y });
      }
    }
    let diffs = 0;
    for (const rec of cp18) {
      let best = Infinity;
      for (const bp of truthBurn) {
        best = Math.min(best, Math.hypot(rec.x - bp.x, rec.y - bp.y));
      }
      const truthDistM = Math.round(best * 100);
      if (rec.rawFeatures.distanceToFireM !== truthDistM) diffs++;
    }
    assert.ok(diffs > 0, 'Expected B3-reconstructed distanceToFireM to differ from hidden truth distance');
  });

  // Train model twice to verify determinism and full LOCO / forward-temporal reporting
  const modelA = trainCal01RandomForestModel({
    dataset,
    config: { numTrees: 15, maxDepth: 6, minSamplesSplit: 20, maxFeatures: 3, seed: 202612 },
  });
  const modelB = trainCal01RandomForestModel({
    dataset,
    config: { numTrees: 15, maxDepth: 6, minSamplesSplit: 20, maxFeatures: 3, seed: 202612 },
  });

  await test('Deterministic training and exact LOCO fold separation', () => {
    assert.equal(isCal01SixFeatureModel(modelA), true);
    assert.deepEqual(modelA.featureNames, [...CAL01_CAUSAL_FEATURE_NAMES]);
    assert.deepEqual(modelA.trees, modelB.trees);
    assert.deepEqual(modelA.normalizationStats, modelB.normalizationStats);
    assert.deepEqual(modelA.cal01Report!.loco.pooledOof, modelB.cal01Report!.loco.pooledOof);

    const folds = modelA.cal01Report!.loco.perCheckpointFolds;
    assert.equal(folds.length, 5);
    let totalTest = 0;
    for (const f of folds) {
      assert.equal(f.trainingCutoffs.includes(f.heldOutCutoffStep), false);
      assert.equal(f.trainCount + f.testCount, 12520);
      totalTest += f.testCount;
    }
    assert.equal(totalTest, 12520);

    // Forward-only temporal separation: train [18,30,42], test [54,66]
    const fwd = modelA.cal01Report!.forwardTemporal;
    assert.deepEqual(fwd.trainCheckpoints, [18, 30, 42]);
    assert.deepEqual(fwd.testCheckpoints, [54, 66]);
    assert.equal(fwd.trainCount, 3720 + 3321 + 2679);
    assert.equal(fwd.testCount, 1830 + 970);
  });

  await test('Train-only preprocessing stats & complete baseline comparisons (incl. B4)', () => {
    assert.equal(modelA.preprocessingScope, 'train_only');
    assert.equal(Object.keys(modelA.normalizationStats).length, 6);
    assert.equal(modelA.trainedClasses?.length, 3);
    assert.deepEqual(modelA.trainedClasses, ['LOW', 'MODERATE', 'HIGH']);
    assert.deepEqual(modelA.cal01Report!.omittedClasses, ['CRITICAL']);
    assert.equal(modelA.discreteDecisionRule, 'balanced_prior_adjusted');

    const locoIds = modelA.cal01Report!.loco.baselines.map((b) => b.modelId);
    assert.deepEqual(locoIds, [
      'random_forest_cal01',
      'majority_class',
      'distance_only',
      'heuristic_baseline',
      'b4_forecast',
    ]);
    const fwdIds = modelA.cal01Report!.forwardTemporal.baselines.map((b) => b.modelId);
    assert.deepEqual(fwdIds, locoIds);

    // Heuristic baseline must NOT claim calibrated multiclass probabilities
    const heur = modelA.cal01Report!.loco.baselines.find((b) => b.modelId === 'heuristic_baseline')!;
    assert.equal(heur.metrics.multiclassBrierScore, null);
    assert.equal(heur.metrics.multiclassLogLoss, null);

    // Majority baseline floor check: 10,827 / 12,520 = 0.865
    assert.equal(modelA.cal01Report!.loco.pooledOof.majorityBaselineAccuracy, 0.865);
    assert.ok(modelA.cal01Report!.loco.pooledOof.nearFront.sampleCount > 0);
  });

  await test('6-feature model JSON persistence round-trip & inference compatibility', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fireline-cal01-test-'));
    try {
      const file = path.join(tmpDir, 'model.json');
      fs.writeFileSync(file, JSON.stringify(modelA), 'utf8');
      const reloaded = JSON.parse(fs.readFileSync(file, 'utf8')) as TrainedRandomForestModel;

      const grid = generateTerrainGrid('cedar_ridge');
      // Place one active burning cell and verify CRITICAL deterministic rule holds
      grid.states[20 * 64 + 20] = CellState.Burning;
      const engineered = extractGridFeatures(grid, DEFAULT_ENV_PARAMS, null);
      const summary = predictGridRisk(grid, engineered.vectors, reloaded);

      assert.equal(summary.modelOrigin, 'trained_random_forest');
      assert.equal(summary.riskClassGrid[20 * 64 + 20], 3); // Burning -> CRITICAL
      assert.equal(summary.topContributingFactors.length, 6);

      const inspectedUnburned = inspectCellPrediction(21, 20, grid, engineered.vectors, reloaded);
      assert.equal(inspectedUnburned.modelOrigin, 'trained_random_forest');
      assert.equal(inspectedUnburned.topFactors.length, 6);
      // Verify no missing terrain/fuel feature appears in 6-feature attribution
      for (const factor of inspectedUnburned.topFactors) {
        assert.ok(
          (CAL01_CAUSAL_FEATURE_NAMES as readonly string[]).includes(factor.feature),
          `Non-causal feature attributed by 6-feature RF: ${factor.feature}`
        );
      }

      // Heuristic baseline remains cleanly callable with all 11 features
      const heurSummary = predictGridRisk(grid, engineered.vectors, null);
      assert.equal(heurSummary.modelOrigin, 'heuristic_baseline');
      assert.equal(heurSummary.topContributingFactors.length, 11);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  await test('Existing 11-feature uploaded-dataset RF workflow remains 100% compatible', () => {
    const template = buildCsvSchemaTemplate();
    // Repeat template rows with slight variation to reach >= 20 rows
    const lines = template.trim().split('\n');
    const header = lines[0];
    const body: string[] = [];
    for (let rep = 0; rep < 6; rep++) {
      for (let i = 1; i < lines.length; i++) {
        const cols = lines[i].split(',');
        cols[2] = String(Number(cols[2]) + rep * 0.3);
        body.push(cols.join(','));
      }
    }
    const rawRows = parseRawDataset([header, ...body].join('\n'), 'csv');
    const pre = preprocessDataset({
      rawRows,
      sourceName: 'compat_test_11feat.csv',
      format: 'csv',
      dataClassification: 'synthetic_template_demo',
    });
    const m11 = trainRandomForestModel({
      records: pre.records,
      datasetSourceName: pre.report.sourceName,
      datasetClassification: 'synthetic_template_demo',
      config: { numTrees: 10, maxDepth: 4, seed: 42 },
    });

    assert.equal(m11.featureNames.length, 11);
    assert.deepEqual(m11.featureNames, [...ENGINEERED_FEATURE_NAMES]);
    assert.equal(m11.featureSchemaVersion, 'fireline_11_v1');
    assert.equal(m11.evaluation.validationMethod, 'row_level_random_stratified');

    const grid = generateTerrainGrid('cedar_ridge');
    const engineered = extractGridFeatures(grid, DEFAULT_ENV_PARAMS, null);
    const pred11 = predictGridRisk(grid, engineered.vectors, m11);
    assert.equal(pred11.modelOrigin, 'trained_random_forest');
    assert.equal(pred11.topContributingFactors.length, 11);
  });

  console.log(`\nALL ${passed} CAL01 TRAINING & COMPATIBILITY TESTS PASSED`);
}

runTests().catch((err) => {
  console.error('TEST FAILED:', err);
  process.exit(1);
});
