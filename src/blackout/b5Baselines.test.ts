import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  DEFAULT_BLACKOUT_DIR,
  loadBlackoutDatasetFromContents,
  loadBlackoutDatasetFromDir,
} from './datasetService.ts';
import { formatCellIdFromCoords } from './cellMapping.ts';
import { createBlackoutFusionService } from './fusionService.ts';
import { createBlackoutReconstructionService } from './b3ReconstructionService.ts';
import { createBlackoutForecastService } from './b4ForecastService.ts';
import {
  buildFullB4BaselineForecast,
  buildPersistenceBaselineForecast,
  buildPhysicsOnlyBaselineForecast,
  runB5BaselineAndCalibrationAnalysis,
} from './b5Baselines.ts';
import type { BlackoutRawFileMap } from './types.ts';
import type { ReconstructedCheckpointBundle } from './b3Types.ts';

interface TestCase {
  name: string;
  fn: () => void;
}

const tests: TestCase[] = [];
function test(name: string, fn: () => void): void {
  tests.push({ name, fn });
}

function buildCompactSyntheticDataset(options?: {
  perturbBlindScenarios?: boolean;
}): BlackoutRawFileMap {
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
  let wxSeq = 1;
  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    for (let step = 0; step <= 24; step += 2) {
      const spd = sc !== 'CAL01' && options?.perturbBlindScenarios ? 22.0 : 10.5;
      const deg = sc !== 'CAL01' && options?.perturbBlindScenarios ? 270 : 180;
      wxRows.push(`${sc},WX_${wxSeq++},ST_1,${step},${step},3200,3200,${spd},m/s,${deg},29,32`);
    }
  }

  const isAffAt = (x: number, y: number, step: number): boolean => {
    const dx = x - 31;
    const dy = y - 31 - step * 0.08;
    return Math.hypot(dx, dy) <= step * 0.28 + 1.1;
  };

  const truthRows = [
    'scenario_id,cutoff_step,cell_id,burning_now,affected_now,new_affected_3,new_affected_6,burnable',
  ];
  for (const cutoff of [12, 24]) {
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const cid = formatCellIdFromCoords(x, y);
        const affNow = isAffAt(x, y, cutoff);
        const affPrev = isAffAt(x, y, Math.max(0, cutoff - 5));
        const burnNow = affNow && !affPrev;
        const aff3 = isAffAt(x, y, cutoff + 3);
        const aff6 = isAffAt(x, y, cutoff + 6);
        truthRows.push(
          `CAL01,${cutoff},${cid},${burnNow ? 1 : 0},${affNow ? 1 : 0},${!affNow && aff3 ? 1 : 0},${!affNow && aff6 ? 1 : 0},1`
        );
      }
    }
  }

  const thRows = [
    'scenario_id,packet_id,source_id,cell_id,event_step,available_step,thermal_value,thermal_unit,quality_hint',
  ];
  let pSeq = 1;
  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    for (let step = 4; step <= 24; step += 4) {
      for (let y = 20; y <= 46; y += 2) {
        for (let x = 20; x <= 44; x += 2) {
          const cid = formatCellIdFromCoords(x, y);
          const aff = isAffAt(x, y, step);
          const prev = isAffAt(x, y, Math.max(0, step - 5));
          const burning = aff && !prev;
          let val = burning ? 84 : aff ? 34 : 8;
          if (sc !== 'CAL01' && options?.perturbBlindScenarios) {
            val = 96;
          }
          thRows.push(`${sc},P_${pSeq++},DRONE_A,${cid},${step},${step},${val},pct,0.9`);
        }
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

const synDsClean = loadBlackoutDatasetFromContents(buildCompactSyntheticDataset());
const synFusionClean = createBlackoutFusionService(synDsClean);
const synReconClean = createBlackoutReconstructionService(synDsClean, synFusionClean);
const synB3At24 = synReconClean.reconstructCheckpoint('CAL01', 24);

test('1. Persistence baseline holds current reconstructed state fixed with zero predicted expansion', () => {
  const pers = buildPersistenceBaselineForecast(synB3At24);
  assert.equal(pers.baselineId, 'persistence');
  assert.equal(pers.predictions.length, 4096);
  assert.equal(pers.targetStep30m, 27);
  assert.equal(pers.targetStep60m, 30);
  assert.equal(pers.temporalAudit.verifiedNoLeakage, true);

  for (let i = 0; i < 4096; i++) {
    const p = pers.predictions[i];
    const c = synB3At24.cells[i];
    assert.equal(p.newlyAffectedProbability30m, 0);
    assert.equal(p.newlyAffectedProbability60m, 0);
    assert.equal(p.expectedAffectedProbability30m, c.affectedProbability);
    assert.equal(p.expectedAffectedProbability60m, c.affectedProbability);
    assert.equal(p.burningProbability30m, c.burningProbability);
    assert.equal(p.burningProbability60m, c.burningProbability);
  }
});

test('2. Physics-only baseline predicts forward spread with probability bounds and 30m <= 60m monotonicity without CAL01 tuning', () => {
  const phys = buildPhysicsOnlyBaselineForecast(synB3At24);
  assert.equal(phys.baselineId, 'physics_only');
  assert.equal(phys.predictions.length, 4096);
  assert.equal(phys.temporalAudit.verifiedNoLeakage, true);

  let sumNew30 = 0;
  let sumNew60 = 0;
  for (let i = 0; i < 4096; i++) {
    const p = phys.predictions[i];
    const curAff = synB3At24.cells[i].affectedProbability;
    assert.ok(p.newlyAffectedProbability30m >= 0 && p.newlyAffectedProbability30m <= 1);
    assert.ok(p.newlyAffectedProbability60m >= p.newlyAffectedProbability30m - 1e-6);
    assert.ok(p.newlyAffectedProbability60m <= 1 - curAff + 1e-3);
    assert.ok(p.expectedAffectedProbability60m >= p.expectedAffectedProbability30m - 1e-6);
    assert.ok(p.burningProbability30m <= p.expectedAffectedProbability30m + 1e-6);
    assert.ok(p.burningProbability60m <= p.expectedAffectedProbability60m + 1e-6);
    sumNew30 += p.newlyAffectedProbability30m;
    sumNew60 += p.newlyAffectedProbability60m;
  }
  assert.ok(sumNew30 > 0, 'Physics-only baseline must predict positive 30m expansion on active fire');
  assert.ok(sumNew60 > sumNew30, 'Physics-only 60m expansion must exceed 30m expansion');
});

test('3. Full B4 baseline wrapper matches B4 forecast service predictions and enforces causal audit', () => {
  const fcSvc = createBlackoutForecastService(synDsClean, synFusionClean, synReconClean);
  const b4Wrapped = buildFullB4BaselineForecast(synB3At24, fcSvc.getCalibratedParameters());
  const b4Direct = fcSvc.forecastCheckpoint('CAL01', 24);

  assert.equal(b4Wrapped.baselineId, 'full_b4');
  assert.equal(b4Wrapped.predictions.length, 4096);
  for (let i = 0; i < 4096; i++) {
    assert.equal(
      b4Wrapped.predictions[i].newlyAffectedProbability60m,
      b4Direct.cells[i].newlyAffectedProbability60m
    );
    assert.equal(
      b4Wrapped.predictions[i].burningProbability60m,
      b4Direct.cells[i].burningProbability60m
    );
  }
});

test('4. Baseline builders reject leaky checkpoint bundles immediately', () => {
  const leakyBundle: ReconstructedCheckpointBundle = {
    ...synB3At24,
    temporalIntegrity: {
      ...synB3At24.temporalIntegrity,
      verifiedNoLeakage: false,
    },
  };
  assert.throws(() => buildPersistenceBaselineForecast(leakyBundle), /temporal causality/i);
  assert.throws(() => buildPhysicsOnlyBaselineForecast(leakyBundle), /temporal causality/i);

  const futureMaxBundle: ReconstructedCheckpointBundle = {
    ...synB3At24,
    temporalIntegrity: {
      ...synB3At24.temporalIntegrity,
      maxIncludedAvailableStep: synB3At24.cutoffStep + 2,
      verifiedNoLeakage: true,
    },
  };
  assert.throws(() => buildPersistenceBaselineForecast(futureMaxBundle), /exceeds cutoffStep/i);
});

test('5. B5.2 CAL01 evaluation is strictly isolated from BLIND01/BLIND02 and 100% deterministic', () => {
  const resClean1 = runB5BaselineAndCalibrationAnalysis({
    datasetService: synDsClean,
    fusionService: synFusionClean,
    reconstructionService: synReconClean,
  });
  const resClean2 = runB5BaselineAndCalibrationAnalysis({
    datasetService: synDsClean,
    fusionService: synFusionClean,
    reconstructionService: synReconClean,
  });

  const synDsPerturbed = loadBlackoutDatasetFromContents(
    buildCompactSyntheticDataset({ perturbBlindScenarios: true })
  );
  const resPerturbed = runB5BaselineAndCalibrationAnalysis({
    datasetService: synDsPerturbed,
  });

  assert.equal(resClean1.blindGroundTruthAccessed, false);
  assert.equal(resClean1.activeBurning30m60mTruthAvailable, false);
  assert.deepEqual(resClean1.report, resClean2.report);
  assert.deepEqual(resClean1.baselineComparisonTable, resPerturbed.baselineComparisonTable);
  assert.deepEqual(resClean1.report.pooledComparisons, resPerturbed.report.pooledComparisons);
});

if (fs.existsSync(DEFAULT_BLACKOUT_DIR)) {
  test('6. Real BLACKOUT CAL01 LOCO-CV compares Persistence, Physics-Only, and Full B4 with calibration diagnostics', () => {
    const realDs = loadBlackoutDatasetFromDir(DEFAULT_BLACKOUT_DIR);
    const out = runB5BaselineAndCalibrationAnalysis({ datasetService: realDs });

    assert.equal(out.report.calibrationScenario, 'CAL01');
    assert.deepEqual(out.report.checkpointsEvaluated, [18, 30, 42, 54, 66]);
    assert.equal(out.report.perCheckpointComparisons.length, 5);
    assert.equal(out.temporalAudits.length, 5);
    assert.ok(out.temporalAudits.every((a) => a.verifiedNoLeakage));
    assert.equal(out.blindGroundTruthAccessed, false);
    assert.equal(out.activeBurning30m60mTruthAvailable, false);
    assert.ok(out.limitations.length >= 4);

    // Pooled comparisons cover all 5 ground-truth targets
    const targets = out.report.pooledComparisons.map((c) => c.target);
    assert.deepEqual(targets, [
      'new_affected_30m',
      'new_affected_60m',
      'cumulative_affected_30m',
      'cumulative_affected_60m',
      'active_burning_120m_causal',
    ]);

    const byTarget = new Map(out.report.pooledComparisons.map((c) => [c.target, c]));

    // Full B4 outperforms both Persistence and Physics-Only on 30m and 60m newly affected
    for (const key of ['new_affected_30m', 'new_affected_60m'] as const) {
      const tc = byTarget.get(key)!;
      assert.equal(tc.baselineMetrics.full_b4.overall.sampleCount, 20480);
      assert.equal(tc.baselineMetrics.persistence.overall.f1Score, 0);
      assert.equal(tc.fullB4VsPersistence.improvedBrier, true);
      assert.equal(tc.fullB4VsPersistence.improvedLogLoss, true);
      assert.equal(tc.fullB4VsPersistence.improvedF1, true);
      assert.equal(tc.fullB4VsPhysicsOnly.improvedBrier, true);
      assert.equal(tc.fullB4VsPhysicsOnly.improvedLogLoss, true);
      assert.equal(tc.fullB4VsPhysicsOnly.improvedF1, true);
      assert.ok(
        tc.fullB4VsPhysicsOnly.eceDelta < 0,
        `Full B4 must improve ECE over uncalibrated physics-only on ${key}`
      );
      assert.equal(tc.baselineMetrics.full_b4.calibration.reliabilityBins.length, 10);
    }

    // Full B4 outperforms both Persistence and Physics-Only on 30m and 60m cumulative affected
    for (const key of ['cumulative_affected_30m', 'cumulative_affected_60m'] as const) {
      const tc = byTarget.get(key)!;
      assert.equal(tc.fullB4VsPersistence.improvedBrier, true);
      assert.equal(tc.fullB4VsPersistence.improvedF1, true);
      assert.equal(tc.fullB4VsPhysicsOnly.improvedBrier, true);
      assert.equal(tc.fullB4VsPhysicsOnly.improvedF1, true);
    }

    // 120m causal active-burning evaluation covers 4 checkpoint transitions (16,384 cells)
    const burn120 = byTarget.get('active_burning_120m_causal')!;
    assert.equal(burn120.baselineMetrics.full_b4.overall.sampleCount, 16384);
    assert.equal(burn120.fullB4VsPersistence.improvedF1, true);

    // Table & reliability series completeness + JSON machine-readability
    assert.equal(out.baselineComparisonTable.length, 15); // 5 targets × 3 baselines
    assert.equal(out.reliabilityDiagrams.length, 15);
    const parsed = JSON.parse(JSON.stringify(out));
    assert.equal(parsed.baselineComparisonTable.length, 15);
    assert.equal(parsed.blindGroundTruthAccessed, false);
  });
}

let passed = 0;
let failed = 0;
for (const tc of tests) {
  try {
    tc.fn();
    console.log(`PASS: ${tc.name}`);
    passed++;
  } catch (err) {
    console.error(`FAIL: ${tc.name}`);
    console.error(err);
    failed++;
  }
}

console.log(`\nStage B5.2 tests summary: ${passed} passed, ${failed} failed.`);
if (failed > 0) {
  process.exit(1);
}
