import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createInitialSimulationState } from '../engine/simulationState.ts';
import { StressTestStore } from '../../server/stressTestStore.ts';
import {
  ALL_FLEET_PRESETS,
  buildEnvironmentalStressScenarios,
  buildFleetForPreset,
  buildIgnitionRobustnessScenarios,
  buildResourceFleetScenarios,
  detectClampedParams,
} from './scenarios.ts';
import {
  detectStressFailures,
  evaluatePredictiveAgainstSimulation,
  runStressScenario,
  runStressSuite,
} from './stressRunner.ts';
import {
  serializeStressBatchToCsv,
  serializeStressBatchToJson,
} from './exportUtils.ts';

let passed = 0;

function test(name: string, fn: () => void) {
  fn();
  passed++;
  console.log(`PASS: ${name}`);
}

test('1. Environmental stress suite includes all 7 bounded synthetic scenarios and extreme > mild burned area', () => {
  const envScenarios = buildEnvironmentalStressScenarios();
  assert.equal(envScenarios.length, 7);
  for (const sc of envScenarios) {
    assert.equal(sc.originClassification, 'synthetic_stress');
    const { clampedKeys } = detectClampedParams(sc.params);
    assert.equal(clampedKeys.length, 0, `Built-in scenario ${sc.id} exceeded ENV_PARAM_BOUNDS: ${clampedKeys}`);
  }

  const extreme = envScenarios.find((s) => s.id === 'env_combined_extreme')!;
  const mild = envScenarios.find((s) => s.id === 'env_mild_conditions')!;
  const shifting = envScenarios.find((s) => s.id === 'env_shifting_wind')!;
  assert.ok(shifting.windSchedule && shifting.windSchedule.length >= 3, 'Shifting wind must carry windSchedule');

  const rExtreme = runStressScenario(extreme, { pairCountOverride: 2, durationStepsOverride: 16 });
  const rMild = runStressScenario(mild, { pairCountOverride: 2, durationStepsOverride: 16 });

  const extBurn = rExtreme.metricSummaries.find((m) => m.key === 'totalBurnedAreaHa')!.baselineStats.mean!;
  const mildBurn = rMild.metricSummaries.find((m) => m.key === 'totalBurnedAreaHa')!.baselineStats.mean!;
  assert.ok(extBurn > mildBurn, `Expected combined extreme (${extBurn} ha) > mild (${mildBurn} ha)`);
  assert.equal(rExtreme.datasetProvenance.isRealWorldData, false);
});

test('2. All 6 fleet configurations build valid fleets and severe scarcity differs from full fleet', () => {
  const sim = createInitialSimulationState({ presetId: 'cedar_ridge', seed: 104729 });
  assert.equal(ALL_FLEET_PRESETS.length, 6);

  const full = buildFleetForPreset('cedar_ridge', sim.grid, 'full');
  const half = buildFleetForPreset('cedar_ridge', sim.grid, 'half');
  const scarce = buildFleetForPreset('cedar_ridge', sim.grid, 'severe_scarcity');
  const groundOnly = buildFleetForPreset('cedar_ridge', sim.grid, 'ground_only');
  const aerialHeavy = buildFleetForPreset('cedar_ridge', sim.grid, 'aerial_heavy');
  const mixed = buildFleetForPreset('cedar_ridge', sim.grid, 'mixed_balanced');

  assert.equal(full.summary.suppressionUnits, 7);
  assert.equal(half.summary.suppressionUnits, 3);
  assert.equal(scarce.summary.suppressionUnits, 1);
  assert.equal(groundOnly.summary.aerialUnits, 0);
  assert.equal(groundOnly.summary.reconUnits, 0);
  assert.ok(aerialHeavy.summary.aerialUnits >= 3);
  assert.equal(aerialHeavy.summary.isSyntheticVariant, true);
  assert.ok(mixed.summary.groundUnits >= 1 && mixed.summary.aerialUnits >= 1);

  const fleetScenarios = buildResourceFleetScenarios();
  const rFull = runStressScenario(fleetScenarios.find((s) => s.fleetPreset === 'full')!, {
    pairCountOverride: 2,
    durationStepsOverride: 16,
  });
  const rScarce = runStressScenario(fleetScenarios.find((s) => s.fleetPreset === 'severe_scarcity')!, {
    pairCountOverride: 2,
    durationStepsOverride: 16,
  });

  assert.ok(rFull.fleetSummary.totalWaterCapacity > rScarce.fleetSummary.totalWaterCapacity);
  assert.equal(rFull.allControlledConditionsVerified, true);
  assert.equal(rScarce.allControlledConditionsVerified, true);
});

test('3. Multiple ignition scenario seeds >= 2 distinct ignition points cleanly', () => {
  const ignScenarios = buildIgnitionRobustnessScenarios();
  assert.equal(ignScenarios.length, 7);
  const multi = ignScenarios.find((s) => s.id === 'ign_multi_two_front')!;
  const res = runStressScenario(multi, { pairCountOverride: 1, durationStepsOverride: 10 });
  assert.equal(res.ignitionConfig.totalIgnitionPoints, 2);
  assert.equal(res.ignitionConfig.extraIgnitions.length, 1);
  assert.equal(res.allControlledConditionsVerified, true);
});

test('4. Strategy fairness and deterministic reproducibility verified across repeated runs', () => {
  const sc = buildEnvironmentalStressScenarios().find((s) => s.id === 'env_shifting_wind')!;
  const runA = runStressScenario(sc, { pairCountOverride: 2, durationStepsOverride: 14 });
  const runB = runStressScenario(sc, { pairCountOverride: 2, durationStepsOverride: 14 });

  assert.equal(runA.allControlledConditionsVerified, true);
  assert.deepEqual(runA.derivedSeeds, runB.derivedSeeds);
  assert.deepEqual(
    runA.metricSummaries.map((m) => m.medianDiff),
    runB.metricSummaries.map((m) => m.medianDiff)
  );
  assert.deepEqual(runA.verdictCounts, runB.verdictCounts);
  assert.deepEqual(runA.predictiveEval, runB.predictiveEval);
});

test('5. Predictive evaluation produces coherent confusion matrix and honest synthetic disclosure', () => {
  const sim = createInitialSimulationState({
    presetId: 'cedar_ridge',
    seed: 104729,
    params: { windSpeedKmh: 38, humidityPct: 18 },
  });
  const ev = evaluatePredictiveAgainstSimulation({
    initialSim: sim,
    horizonSteps: 10,
  });

  assert.equal(ev.isSyntheticOutcomeEval, true);
  assert.equal(ev.tp + ev.fp + ev.tn + ev.fn, ev.evaluatedUnburnedCells);
  assert.ok(ev.evaluatedUnburnedCells > 3500);
  assert.equal(ev.predictedHighRiskCount, ev.tp + ev.fp);
  assert.equal(ev.actualBurnedCount, ev.tp + ev.fn);
  assert.ok(ev.uncalibratedScoreWarning.toLowerCase().includes('uncalibrated'));
  assert.ok(ev.precision === null || (ev.precision >= 0 && ev.precision <= 1));
  assert.ok(ev.recall === null || (ev.recall >= 0 && ev.recall <= 1));
});

test('6. Failure detection emits warnings for clamped inputs, unreachable assets, empty/degenerate samples', () => {
  const { clampedKeys } = detectClampedParams({ windSpeedKmh: 999, humidityPct: -5 });
  assert.equal(clampedKeys.length, 2);

  const emptyWarnings = detectStressFailures({
    clampedParamKeys: clampedKeys,
    unreachableAssets: [{ id: 'a1', name: 'Isolated Relay' }],
    pairs: [],
    burnMetricSummary: undefined,
    predictiveEval: null,
  });

  const codes = new Set(emptyWarnings.map((w) => w.code));
  assert.ok(codes.has('clamped_scenario_input'));
  assert.ok(codes.has('unreachable_asset'));
  assert.ok(codes.has('insufficient_sample_size'));
  assert.ok(emptyWarnings.some((w) => w.severity === 'critical'));

  const degenerateWarnings = detectStressFailures({
    clampedParamKeys: [],
    unreachableAssets: [],
    pairs: [
      {
        pairIndex: 0,
        seed: 1,
        controlledConditionsVerified: true,
        overallVerdict: 'equivalent',
        baseline: {
          strategy: 'baseline_nearest',
          seed: 1,
          finalTick: 10,
          totalBurnedAreaHa: 10,
          finalBurnedAreaHa: 10,
          contained: true,
          timeToContainmentMin: 100,
          uncontainedActiveFires: 0,
          totalWaterConsumed: 20,
          totalWaterRefilled: 0,
          totalAvailableCapacity: 100,
          resourceUtilizationPct: 20,
          tankTurnoverRatio: 0.2,
          totalTravelDistanceKm: 1,
          successfulSuppressions: 2,
          successfulSuppressionRatePct: 100,
          duplicateAssignments: 0,
          meanUnattendedThreats: 0,
          agentWorkloadBalancePct: 100,
          resourceAllocationEfficiency: 10,
          averageResponseTimeMin: 10,
          unreachableTargetEvents: 1,
          reassignmentEvents: 12,
          boundaryCellsBurned: 2,
          ecologicalCellsBurned: 0,
          settlementCellsBurned: 0,
          finalGridSnapshotChecksum: 123,
          perAgentWorkload: [],
        },
        optimized: {
          strategy: 'optimized_hungarian',
          seed: 1,
          finalTick: 10,
          totalBurnedAreaHa: 10,
          finalBurnedAreaHa: 10,
          contained: true,
          timeToContainmentMin: 100,
          uncontainedActiveFires: 0,
          totalWaterConsumed: 20,
          totalWaterRefilled: 0,
          totalAvailableCapacity: 100,
          resourceUtilizationPct: 20,
          tankTurnoverRatio: 0.2,
          totalTravelDistanceKm: 1,
          successfulSuppressions: 2,
          successfulSuppressionRatePct: 100,
          duplicateAssignments: 0,
          meanUnattendedThreats: 0,
          agentWorkloadBalancePct: 100,
          resourceAllocationEfficiency: 10,
          averageResponseTimeMin: 10,
          unreachableTargetEvents: 0,
          reassignmentEvents: 0,
          boundaryCellsBurned: 0,
          ecologicalCellsBurned: 0,
          settlementCellsBurned: 0,
          finalGridSnapshotChecksum: 123,
          perAgentWorkload: [],
        },
      },
      {
        pairIndex: 1,
        seed: 2,
        controlledConditionsVerified: true,
        overallVerdict: 'equivalent',
        baseline: {
          strategy: 'baseline_nearest',
          seed: 2,
          finalTick: 10,
          totalBurnedAreaHa: 10,
          finalBurnedAreaHa: 10,
          contained: true,
          timeToContainmentMin: 100,
          uncontainedActiveFires: 0,
          totalWaterConsumed: 20,
          totalWaterRefilled: 0,
          totalAvailableCapacity: 100,
          resourceUtilizationPct: 20,
          tankTurnoverRatio: 0.2,
          totalTravelDistanceKm: 1,
          successfulSuppressions: 2,
          successfulSuppressionRatePct: 100,
          duplicateAssignments: 0,
          meanUnattendedThreats: 0,
          agentWorkloadBalancePct: 100,
          resourceAllocationEfficiency: 10,
          averageResponseTimeMin: 10,
          unreachableTargetEvents: 0,
          reassignmentEvents: 10,
          boundaryCellsBurned: 0,
          ecologicalCellsBurned: 0,
          settlementCellsBurned: 0,
          finalGridSnapshotChecksum: 123,
          perAgentWorkload: [],
        },
        optimized: {
          strategy: 'optimized_hungarian',
          seed: 2,
          finalTick: 10,
          totalBurnedAreaHa: 10,
          finalBurnedAreaHa: 10,
          contained: true,
          timeToContainmentMin: 100,
          uncontainedActiveFires: 0,
          totalWaterConsumed: 20,
          totalWaterRefilled: 0,
          totalAvailableCapacity: 100,
          resourceUtilizationPct: 20,
          tankTurnoverRatio: 0.2,
          totalTravelDistanceKm: 1,
          successfulSuppressions: 2,
          successfulSuppressionRatePct: 100,
          duplicateAssignments: 0,
          meanUnattendedThreats: 0,
          agentWorkloadBalancePct: 100,
          resourceAllocationEfficiency: 10,
          averageResponseTimeMin: 10,
          unreachableTargetEvents: 0,
          reassignmentEvents: 0,
          boundaryCellsBurned: 0,
          ecologicalCellsBurned: 0,
          settlementCellsBurned: 0,
          finalGridSnapshotChecksum: 123,
          perAgentWorkload: [],
        },
      },
    ],
    burnMetricSummary: {
      validPairCount: 2,
      wilcoxonTest: { zeroDifferencesExcluded: 2, effectiveSampleSize: 0 },
    },
    predictiveEval: null,
  });
  const dCodes = new Set(degenerateWarnings.map((w) => w.code));
  assert.ok(dCodes.has('unreachable_target'));
  assert.ok(dCodes.has('repeated_reassignment'));
  assert.ok(dCodes.has('early_boundary_contact'));
  assert.ok(dCodes.has('degenerate_statistical_comparison'));
});

test('7. Isolated StressTestStore persists, reloads, exports CSV/JSON safely, and deletes cleanly', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fireline-f5-'));
  const storePath = path.join(tmpDir, 'stress-tests-store.json');
  try {
    const store = new StressTestStore(storePath);
    const batch = runStressSuite({
      name: '=HYPERLINK("bad") Smoke Suite',
      suiteType: 'custom',
      scenarios: [buildEnvironmentalStressScenarios()[0]],
      pairCountOverride: 2,
      durationStepsOverride: 10,
    });

    store.add(batch);
    const reloaded = new StressTestStore(storePath);
    assert.equal(reloaded.list().batches.length, 1);
    assert.equal(reloaded.list().batches[0].id, batch.id);

    const csv = serializeStressBatchToCsv(batch);
    assert.ok(csv.includes("'=HYPERLINK"), 'CSV export must neutralize formula injection');
    assert.ok(csv.includes('synthetic_stress_scenario'));

    const json = JSON.parse(serializeStressBatchToJson(batch)) as { schema: string; runs: unknown[] };
    assert.equal(json.schema, 'the_fireline_f5_stress_batch_v1');
    assert.equal(json.runs.length, 1);

    const del = reloaded.remove(batch.id);
    assert.equal(del.deleted, true);
    assert.equal(reloaded.list().batches.length, 0);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

console.log(`\nAll ${passed} Stage F5 stress-testing & robustness tests passed.`);
