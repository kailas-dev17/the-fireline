import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import {
  DEFAULT_BLACKOUT_DIR,
  loadBlackoutDatasetFromContents,
  loadBlackoutDatasetFromDir,
  type BlackoutDatasetService,
} from './datasetService.ts';
import { formatCellIdFromCoords } from './cellMapping.ts';
import { createBlackoutFusionService } from './fusionService.ts';
import { createBlackoutReconstructionService } from './b3ReconstructionService.ts';
import { createBlackoutForecastService } from './b4ForecastService.ts';
import {
  DEFAULT_B5_ROBUSTNESS_EXPERIMENTS,
  createPerturbedDatasetBundle,
  runB5EnvironmentalSensitivityAnalysis,
  runB5RobustnessExperiments,
  runB5Stage3Experiments,
  runB5UncertaintyQualityAnalysis,
} from './b5Experiments.ts';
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
      // Include a late-arriving packet at step 12 (available at 16) to test temporal causality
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
          const valA = burning ? 78 : 6;
          const valB = burning ? 72 : 8;
          const valSat = burning ? 0.68 : 0.08;
          thRows.push(
            `${sc},T${pid++},DRONE_A,${cid},${cutoff - 1},${cutoff},${valA},pct,0.92`
          );
          if ((dx + dy) % 2 === 0) {
            thRows.push(
              `${sc},T${pid++},DRONE_B,${cid},${cutoff - 1},${cutoff},${valB},pct,0.82`
            );
          }
          if ((dx - dy) % 2 === 0) {
            thRows.push(
              `${sc},T${pid++},SAT_A,${cid},${cutoff - 2},${cutoff},${valSat},fraction,0.75`
            );
          }
          // Strictly late-arriving packet (event_step <= cutoff, available_step > cutoff)
          if (dx === 0 && dy === 0) {
            thRows.push(
              `${sc},T_LATE_${pid++},DRONE_A,${cid},${cutoff},${cutoff + 4},99,pct,0.99`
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
        const dist = Math.hypot(dx, dy);
        // Eastward wind-driven spread bias
        const effDist = dx > 0 ? Math.hypot(dx * 0.8, dy) : dist;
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

function hashBundleObservations(service: BlackoutDatasetService): string {
  const h = crypto.createHash('sha256');
  h.update(JSON.stringify(service.dataset.thermalPackets));
  h.update(JSON.stringify(service.dataset.weatherPackets));
  h.update(JSON.stringify(service.dataset.calibrationTruth));
  return h.digest('hex');
}

const syntheticService = loadBlackoutDatasetFromContents(buildCompactSyntheticDataset());
const syntheticFusion = createBlackoutFusionService(syntheticService);
const syntheticRecon = createBlackoutReconstructionService(syntheticService, syntheticFusion);
const syntheticForecast = createBlackoutForecastService(
  syntheticService,
  syntheticFusion,
  syntheticRecon
);

test('1. Deterministic reproducibility: identical seeds produce byte-identical Stage B5.3 outputs', () => {
  const customExps: B5RobustnessExperimentConfig[] = [
    {
      experimentId: 'det_dropout_drone_a',
      perturbationType: 'source_blackout',
      label: 'Drop DRONE_A',
      description: 'Deterministic DRONE_A dropout',
      seed: 9001,
      severityLevel: 0.4,
      targetScenario: 'CAL01',
      cutoffSteps: [12, 24],
      params: { droppedSources: 'DRONE_A' },
    },
    {
      experimentId: 'det_missing_thermal',
      perturbationType: 'sensor_dropout',
      label: 'Missing thermal 50%',
      description: 'Deterministic thermal missingness',
      seed: 9002,
      severityLevel: 0.5,
      targetScenario: 'CAL01',
      cutoffSteps: [12, 24],
      params: { missingRate: 0.5 },
    },
  ];

  const run1 = runB5Stage3Experiments({
    datasetService: syntheticService,
    fusionService: syntheticFusion,
    reconstructionService: syntheticRecon,
    forecastService: syntheticForecast,
    experiments: customExps,
    sensitivityCutoffStep: 12,
  });
  const run2 = runB5Stage3Experiments({
    datasetService: syntheticService,
    fusionService: syntheticFusion,
    reconstructionService: syntheticRecon,
    forecastService: syntheticForecast,
    experiments: customExps,
    sensitivityCutoffStep: 12,
  });

  assert.equal(JSON.stringify(run1), JSON.stringify(run2));
});

test('2. Source dropout (single and combined) removes only targeted sources while preserving provenance and invariants', () => {
  const singleCfg: B5RobustnessExperimentConfig = {
    experimentId: 'test_drop_drone_a',
    perturbationType: 'source_blackout',
    label: 'Drop DRONE_A',
    description: 'Single source dropout',
    seed: 101,
    severityLevel: 0.35,
    targetScenario: 'CAL01',
    cutoffSteps: [12, 24],
    params: { droppedSources: 'DRONE_A' },
  };
  const comboCfg: B5RobustnessExperimentConfig = {
    experimentId: 'test_drop_drones',
    perturbationType: 'source_blackout',
    label: 'Drop DRONE_A + DRONE_B',
    description: 'Combined source dropout',
    seed: 102,
    severityLevel: 0.75,
    targetScenario: 'CAL01',
    cutoffSteps: [12, 24],
    params: { droppedSources: 'DRONE_A,DRONE_B' },
  };

  const singlePert = createPerturbedDatasetBundle(syntheticService.dataset, singleCfg);
  assert.ok(singlePert.affectedThermalPacketCount > 0);
  assert.equal(
    singlePert.bundle.thermalPackets.filter(
      (p) => p.scenario_id === 'CAL01' && p.source_id === 'DRONE_A'
    ).length,
    0
  );
  // BLIND01 DRONE_A packets must remain untouched (scenario isolation)
  assert.ok(
    singlePert.bundle.thermalPackets.filter(
      (p) => p.scenario_id === 'BLIND01' && p.source_id === 'DRONE_A'
    ).length > 0
  );

  const out = runB5RobustnessExperiments({
    datasetService: syntheticService,
    fusionService: syntheticFusion,
    reconstructionService: syntheticRecon,
    forecastService: syntheticForecast,
    experiments: [singleCfg, comboCfg],
  });

  assert.equal(out.results.length, 2);
  for (const r of out.results) {
    assert.equal(r.status, 'completed');
    assert.equal(r.originalDatasetMutated, false);
    assert.equal(r.blindGroundTruthAccessed, false);
    assert.equal(r.temporalCausalityPreserved, true);
    assert.equal(r.provenancePreserved, true);
    assert.equal(r.invariants.allInvariantsPreserved, true);
    assert.ok(r.cal01TargetDegradation.new_affected_60m?.metricDelta !== null);
  }
  assert.ok(
    (out.results[1].affectedThermalPacketCount ?? 0) >
      (out.results[0].affectedThermalPacketCount ?? 0)
  );
});

test('3. Observation delays strictly enforce available_step <= cutoff_step and keep event_step & provenance intact', () => {
  const delayCfg: B5RobustnessExperimentConfig = {
    experimentId: 'test_delay',
    perturbationType: 'packet_delay_inflation',
    label: 'Delay +3..+6 steps',
    description: 'Inflate available_step',
    seed: 201,
    severityLevel: 0.7,
    targetScenario: 'CAL01',
    cutoffSteps: [12, 24],
    params: { minExtraDelaySteps: 3, maxExtraDelaySteps: 6, affectedFraction: 1.0 },
  };

  const pert = createPerturbedDatasetBundle(syntheticService.dataset, delayCfg);
  assert.ok(pert.affectedThermalPacketCount > 0);
  assert.ok(pert.affectedWeatherPacketCount > 0);

  // Verify event_step and packet_id are unchanged while available_step increased
  const origFirst = syntheticService.dataset.thermalPackets.find(
    (p) => p.scenario_id === 'CAL01' && p.available_step !== null && p.event_step !== null
  )!;
  const pertFirst = pert.bundle.thermalPackets.find(
    (p) => p.packet_id === origFirst.packet_id
  )!;
  assert.equal(pertFirst.event_step, origFirst.event_step);
  assert.equal(pertFirst.source_id, origFirst.source_id);
  assert.ok(pertFirst.available_step! >= origFirst.available_step! + 3);

  const out = runB5RobustnessExperiments({
    datasetService: syntheticService,
    fusionService: syntheticFusion,
    reconstructionService: syntheticRecon,
    forecastService: syntheticForecast,
    experiments: [delayCfg],
  });

  assert.equal(out.results[0].status, 'completed');
  assert.equal(out.results[0].temporalCausalityPreserved, true);
  assert.equal(out.results[0].invariants.allInvariantsPreserved, true);
  assert.ok(out.temporalAudits.every((a) => a.verifiedNoLeakage && a.excludedLateThermalCount > 0));
});

test('4. Missing thermal & weather observations use explicit null (never zero-coerced) and preserve provenance', () => {
  const missThermalCfg: B5RobustnessExperimentConfig = {
    experimentId: 'test_miss_thermal',
    perturbationType: 'sensor_dropout',
    label: 'Missing thermal 60%',
    description: 'Null thermal readings',
    seed: 301,
    severityLevel: 0.6,
    targetScenario: 'CAL01',
    cutoffSteps: [12, 24],
    params: { missingRate: 0.6 },
  };
  const missWeatherCfg: B5RobustnessExperimentConfig = {
    experimentId: 'test_miss_weather',
    perturbationType: 'missing_weather_observations',
    label: 'Missing weather 80%',
    description: 'Null weather readings',
    seed: 302,
    severityLevel: 0.8,
    targetScenario: 'CAL01',
    cutoffSteps: [12, 24],
    params: { missingRate: 0.8 },
  };

  const pertT = createPerturbedDatasetBundle(syntheticService.dataset, missThermalCfg);
  const missingT = pertT.bundle.thermalPackets.filter(
    (p) => p.scenario_id === 'CAL01' && p.isMissingMeasurement
  );
  assert.ok(missingT.length > 0);
  for (const p of missingT) {
    assert.equal(p.thermal_value, null);
    assert.equal(p.normalizedThermalPct, null);
    assert.ok(p.packet_id.length > 0);
  }

  const pertW = createPerturbedDatasetBundle(syntheticService.dataset, missWeatherCfg);
  const missingW = pertW.bundle.weatherPackets.filter(
    (p) => p.scenario_id === 'CAL01' && p.isMissingMeasurement
  );
  assert.ok(missingW.length > 0);
  for (const w of missingW) {
    assert.equal(w.wind_speed, null);
    assert.equal(w.normalizedWindSpeedMs, null);
    assert.equal(w.humidity_pct, null);
    assert.equal(w.temp_c, null);
    assert.ok(w.packet_id.length > 0);
  }

  const out = runB5RobustnessExperiments({
    datasetService: syntheticService,
    fusionService: syntheticFusion,
    reconstructionService: syntheticRecon,
    forecastService: syntheticForecast,
    experiments: [missThermalCfg, missWeatherCfg],
  });

  assert.equal(out.results.length, 2);
  assert.ok(out.results.every((r) => r.status === 'completed' && r.invariants.allInvariantsPreserved));
});

test('5. Sensor disagreement, extreme wind anomalies, reduced quality, and explicit failure capture', () => {
  const exps: B5RobustnessExperimentConfig[] = [
    {
      experimentId: 'test_disagree',
      perturbationType: 'sensor_disagreement',
      label: 'Disagreement ±35%',
      description: 'Opposing sensor bias',
      seed: 401,
      severityLevel: 0.7,
      targetScenario: 'CAL01',
      cutoffSteps: [12, 24],
      params: { biasMagnitudePct: 35, affectedFraction: 0.8 },
    },
    {
      experimentId: 'test_wind_spikes',
      perturbationType: 'weather_speed_spike_injection',
      label: 'Extreme Wind 110 m/s',
      description: 'Anomalous wind spikes',
      seed: 402,
      severityLevel: 0.5,
      targetScenario: 'CAL01',
      cutoffSteps: [12, 24],
      params: { spikeRate: 0.4, minSpikeMs: 100, maxSpikeMs: 130 },
    },
    {
      experimentId: 'test_reduced_quality',
      perturbationType: 'reduced_sensor_quality',
      label: 'Reduced quality + jitter',
      description: 'Degraded hints and thermal jitter',
      seed: 403,
      severityLevel: 0.6,
      targetScenario: 'CAL01',
      cutoffSteps: [12, 24],
      params: { qualityScale: 0.2, thermalJitterPct: 16, affectedFraction: 0.9 },
    },
    {
      // Intentionally invalid configuration (empty droppedSources) to verify failed experiments are NEVER silently discarded
      experimentId: 'test_expected_failure',
      perturbationType: 'source_blackout',
      label: 'Invalid empty blackout',
      description: 'Triggers explicit failure capture',
      seed: 404,
      severityLevel: 0.5,
      targetScenario: 'CAL01',
      cutoffSteps: [12, 24],
      params: { droppedSources: '' },
    },
  ];

  const out = runB5RobustnessExperiments({
    datasetService: syntheticService,
    fusionService: syntheticFusion,
    reconstructionService: syntheticRecon,
    forecastService: syntheticForecast,
    experiments: exps,
  });

  assert.equal(out.results.length, 4);
  for (let i = 0; i < 3; i++) {
    const r = out.results[i];
    assert.equal(r.status, 'completed');
    assert.equal(r.invariants.allInvariantsPreserved, true);
    assert.equal(r.temporalCausalityPreserved, true);
  }
  // Extreme wind spikes must be resisted cleanly without NaN or probability explosion
  assert.ok(out.results[1].stabilitySummary.meanProbShift60m < 0.25);

  // Failed experiment must be preserved explicitly with status: 'failed' & errorMessage
  const failed = out.results[3];
  assert.equal(failed.status, 'failed');
  assert.ok(typeof failed.errorMessage === 'string' && failed.errorMessage.length > 0);
});

test('6. Uncertainty quality analysis separates 30m/60m, quartiles with ECE, observed vs inferred, and blind snapshots', () => {
  const { report, temporalAudits } = runB5UncertaintyQualityAnalysis({
    datasetService: syntheticService,
    fusionService: syntheticFusion,
    reconstructionService: syntheticRecon,
    forecastService: syntheticForecast,
  });

  assert.equal(report.calibrationScenario, 'CAL01');
  assert.equal(report.errorCalibrationByTarget.length, 2);
  assert.deepEqual(
    report.errorCalibrationByTarget.map((e) => e.target),
    ['new_affected_30m', 'new_affected_60m']
  );

  for (const corr of report.errorCalibrationByTarget) {
    assert.equal(corr.quartiles.length, 4);
    assert.ok(typeof corr.highConfidenceDisproportionatelyWrong === 'boolean');
    assert.ok(typeof corr.overallErrorRate === 'number');
    for (const q of corr.quartiles) {
      assert.ok(typeof q.expectedCalibrationError === 'number');
      assert.ok(typeof q.meanPredictedProbability === 'number');
      assert.ok(typeof q.empiricalRate === 'number');
    }
  }

  assert.ok(report.observedVsInferred30m !== undefined);
  assert.ok(report.observedVsInferred30m!.directlyObserved.cellCount > 0);
  assert.ok(report.observedVsInferred30m!.spatiallyInferred.cellCount > 0);
  assert.ok(report.observedVsInferred60m.directlyObserved.cellCount > 0);
  assert.ok(report.observedVsInferred60m.spatiallyInferred.cellCount > 0);
  assert.ok(report.horizonUncertaintyGrowth.meanGrowthDelta >= 0);
  assert.ok(report.horizonUncertaintyGrowth.monotonicGrowthFraction >= 0.99);

  // Blind snapshots cover BLIND01 and BLIND02 without ground truth
  assert.ok(report.blindUncertaintySnapshots.some((s) => s.scenarioId === 'BLIND01'));
  assert.ok(report.blindUncertaintySnapshots.some((s) => s.scenarioId === 'BLIND02'));
  assert.ok(temporalAudits.every((a) => a.verifiedNoLeakage));
});

test('7. Environmental sensitivity sweeps all 4 factors, separates physics/calibrated/accuracy, and enforces blind isolation', () => {
  const { sweeps, temporalAudits } = runB5EnvironmentalSensitivityAnalysis({
    datasetService: syntheticService,
    fusionService: syntheticFusion,
    reconstructionService: syntheticRecon,
    forecastService: syntheticForecast,
    cutoffStep: 12,
  });

  const calSweeps = sweeps.filter((s) => s.scenarioId === 'CAL01');
  assert.deepEqual(
    calSweeps.map((s) => s.factor),
    [
      'wind_direction_offset_deg',
      'wind_speed_multiplier',
      'humidity_offset_pct',
      'missing_weather_variables',
    ]
  );

  for (const sw of calSweeps) {
    assert.equal(sw.originalDatasetMutated, false);
    assert.equal(sw.blindGroundTruthAccessed, false);
    assert.equal(sw.physicallyConsistentResponse, true, `Expected physically consistent response for ${sw.factor}`);
    assert.ok(typeof sw.accuracyCaveat === 'string' && sw.accuracyCaveat.length > 0);
    for (const pt of sw.points) {
      assert.ok(typeof pt.physicsExpectedNew60mCells === 'number');
      assert.ok(typeof pt.expectedNewlyAffected60mCells === 'number');
      assert.ok(typeof pt.cal01New60Brier === 'number');
      assert.ok(typeof pt.cal01New60F1 === 'number');
    }
  }

  const blindSweep = sweeps.find((s) => s.scenarioId === 'BLIND01');
  assert.ok(blindSweep !== undefined);
  assert.equal(blindSweep!.blindGroundTruthAccessed, false);
  for (const pt of blindSweep!.points) {
    assert.equal(pt.cal01New30Brier, null);
    assert.equal(pt.cal01New60Brier, null);
    assert.equal(pt.cal01New60F1, null);
  }
  assert.ok(temporalAudits.every((a) => a.verifiedNoLeakage));
});

test('8. Blind scenario isolation & original dataset immutability hold under full Stage B5.3 execution', () => {
  const beforeHash = hashBundleObservations(syntheticService);

  // Guard getCalibrationTruth so any attempt to read BLIND01/BLIND02 truth throws immediately
  const guardedService: BlackoutDatasetService = {
    ...syntheticService,
    getCalibrationTruth: (scenarioId?: string, cutoffStep?: number) => {
      if (scenarioId !== 'CAL01') {
        throw new Error(`FORBIDDEN blind truth read attempted for "${String(scenarioId)}"`);
      }
      return syntheticService.getCalibrationTruth(scenarioId, cutoffStep);
    },
  };

  const out = runB5Stage3Experiments({
    datasetService: guardedService,
    fusionService: syntheticFusion,
    reconstructionService: syntheticRecon,
    forecastService: syntheticForecast,
    experiments: DEFAULT_B5_ROBUSTNESS_EXPERIMENTS.slice(0, 3).map((e) => ({
      ...e,
      cutoffSteps: [12, 24],
    })),
    sensitivityCutoffStep: 12,
  });

  const afterHash = hashBundleObservations(syntheticService);
  assert.equal(beforeHash, afterHash, 'Original dataset bundle was mutated!');
  assert.equal(out.isolationAudit.blindGroundTruthAccessed, false);
  assert.equal(out.isolationAudit.originalDatasetMutated, false);
  assert.equal(out.isolationAudit.verifiedIsolated, true);
  assert.deepEqual(out.isolationAudit.evaluatedTruthScenarios, ['CAL01']);
  assert.ok(out.limitations.length >= 4);
});

if (fs.existsSync(DEFAULT_BLACKOUT_DIR)) {
  test('9. Real THE BLACKOUT dataset end-to-end Stage B5.3 execution, immutability, causality & isolation', () => {
    const realDataset = loadBlackoutDatasetFromDir(DEFAULT_BLACKOUT_DIR);
    const beforeThermalCount = realDataset.dataset.thermalPackets.length;
    const beforeWeatherCount = realDataset.dataset.weatherPackets.length;
    const beforeSamplePacket = JSON.stringify(realDataset.dataset.thermalPackets[0]);

    const realFusion = createBlackoutFusionService(realDataset);
    const realRecon = createBlackoutReconstructionService(realDataset, realFusion);
    const realForecast = createBlackoutForecastService(realDataset, realFusion, realRecon);

    const report = runB5Stage3Experiments({
      datasetService: realDataset,
      fusionService: realFusion,
      reconstructionService: realRecon,
      forecastService: realForecast,
    });

    // Immutability check
    assert.equal(realDataset.dataset.thermalPackets.length, beforeThermalCount);
    assert.equal(realDataset.dataset.weatherPackets.length, beforeWeatherCount);
    assert.equal(JSON.stringify(realDataset.dataset.thermalPackets[0]), beforeSamplePacket);

    // All 11 default robustness experiments completed cleanly with zero invariant violations
    assert.equal(report.robustnessResults.length, DEFAULT_B5_ROBUSTNESS_EXPERIMENTS.length);
    for (const r of report.robustnessResults) {
      assert.equal(r.status, 'completed', `Experiment ${r.config.experimentId} failed: ${r.errorMessage}`);
      assert.equal(r.invariants.allInvariantsPreserved, true);
      assert.equal(r.temporalCausalityPreserved, true);
      assert.equal(r.provenancePreserved, true);
      assert.equal(r.blindGroundTruthAccessed, false);
      assert.equal(r.originalDatasetMutated, false);
    }

    // Uncertainty quality on CAL01 (30m & 60m) + 10 blind snapshots (5 BLIND01 + 5 BLIND02)
    assert.equal(report.uncertaintyAnalysis.errorCalibrationByTarget.length, 2);
    assert.equal(report.uncertaintyAnalysis.blindUncertaintySnapshots.length, 10);
    assert.ok(
      report.uncertaintyAnalysis.blindUncertaintySnapshots.every(
        (s) => s.observedMeanUncertainty60m > 0 && s.inferredMeanUncertainty60m > 0
      )
    );
    assert.ok(report.uncertaintyAnalysis.horizonUncertaintyGrowth.meanGrowthDelta > 0);

    // All 4 CAL01 environmental sensitivity sweeps physically consistent + 1 BLIND01 sweep
    const calSweeps = report.sensitivityResults.filter((s) => s.scenarioId === 'CAL01');
    assert.equal(calSweeps.length, 4);
    for (const sw of calSweeps) {
      assert.equal(
        sw.physicallyConsistentResponse,
        true,
        `Expected physically consistent response for ${sw.sweepId}`
      );
    }
    const blindSweep = report.sensitivityResults.find((s) => s.scenarioId === 'BLIND01');
    assert.ok(blindSweep !== undefined);
    assert.ok(blindSweep!.points.every((p) => p.cal01New60Brier === null));

    // Temporal & blind isolation audits
    assert.equal(report.isolationAudit.blindGroundTruthAccessed, false);
    assert.equal(report.isolationAudit.originalDatasetMutated, false);
    assert.equal(report.isolationAudit.verifiedIsolated, true);
    assert.ok(report.temporalAudits.every((a) => a.verifiedNoLeakage));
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

console.log(`\nB5.3 experiments tests: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
