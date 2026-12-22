import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  DEFAULT_BLACKOUT_DIR,
  loadBlackoutDatasetFromDir,
} from './datasetService.ts';
import { createBlackoutForecastService } from './b4ForecastService.ts';
import {
  B5_BASELINE_DESCRIPTORS,
  B5_EVALUATION_VERSION,
  assertCal01OnlyValidation,
  assertTemporalCausality,
  computeB5BinaryMetrics,
  computeB5CalibrationDiagnostics,
  computeB5MetricDelta,
  computeB5StratifiedMetrics,
  computeUncertaintyErrorAnalysis,
  verifyForecastProbabilityInvariants,
} from './b5Metrics.ts';
import type { CellForecastEstimate } from './b4Types.ts';
import type { B5TemporalCausalityAudit } from './b5Types.ts';

interface TestCase {
  name: string;
  fn: () => void;
}

const tests: TestCase[] = [];
function test(name: string, fn: () => void): void {
  tests.push({ name, fn });
}

function makeMinimalCellForecast(overrides?: Partial<CellForecastEstimate>): CellForecastEstimate {
  return {
    cellId: 'C2015',
    cellIndex: 2015,
    x: 31,
    y: 31,
    currentState: 'unaffected',
    currentBurningProbability: 0.02,
    currentAffectedProbability: 0.1,
    currentObservationStatus: 'directly_observed',
    burningProbability30m: 0.25,
    burningProbability60m: 0.35,
    newlyAffectedProbability30m: 0.22,
    newlyAffectedProbability60m: 0.42,
    expectedAffectedProbability30m: 0.32,
    expectedAffectedProbability60m: 0.52,
    confidence30m: 0.72,
    uncertainty30m: 0.28,
    confidence60m: 0.62,
    uncertainty60m: 0.38,
    confidence: 0.665,
    uncertainty: 0.335,
    predictedSpreadDirection: {
      blowVectorCartesian: { dx: 1, dy: 0 },
      dominantSpreadBearingDeg: 90,
      localFrontAdvanceVector: { dx: 1, dy: 0 },
      windAlignmentScore: 1,
    },
    contributingEvidence: {
      currentBurningProbability: 0.02,
      currentAffectedProbability: 0.1,
      currentObservationStatus: 'directly_observed',
      currentUncertainty: 0.18,
      directFusedThermalPct: 14,
      windSpeedMs: 9,
      windFromDeg: 270,
      temperatureC: 27,
      humidityPct: 40,
      atmosphericSpreadIndex: 1.0,
      fuelMoistureProxyPct: 18,
      physicsNewAffected30Prior: 0.2,
      physicsNewAffected60Prior: 0.4,
      physicsBurning30Prior: 0.22,
      physicsBurning60Prior: 0.32,
      upwindActiveFireExposure30: 0.3,
      upwindActiveFireExposure60: 0.5,
      distanceToActiveFrontCells: 2,
      contributingObservationIds: ['P1'],
    },
    lowConfidenceReasons: [],
    forecastMethod: 'test_fixture',
    ...overrides,
  };
}

test('1. CAL01-only validation guard accepts CAL01 and rejects BLIND01, BLIND02, and unknown scenarios', () => {
  assert.equal(assertCal01OnlyValidation('CAL01'), 'CAL01');
  assert.throws(() => assertCal01OnlyValidation('BLIND01'), /isolation violation/i);
  assert.throws(() => assertCal01OnlyValidation('BLIND02'), /isolation violation/i);
  assert.throws(() => assertCal01OnlyValidation('OTHER'), /isolation violation/i);
});

test('2. Temporal causality guard enforces available_step <= cutoff_step and verifiedNoLeakage', () => {
  const validAudit: B5TemporalCausalityAudit = {
    enforcedRule: 'available_step <= cutoff_step',
    scenarioId: 'BLIND01',
    cutoffStep: 42,
    excludedLateThermalCount: 15,
    excludedLateWeatherCount: 3,
    maxIncludedAvailableStep: 42,
    verifiedNoLeakage: true,
  };
  assert.doesNotThrow(() => assertTemporalCausality(validAudit));

  assert.throws(
    () => assertTemporalCausality({ ...validAudit, maxIncludedAvailableStep: 43 }),
    /exceeds cutoffStep/i
  );
  assert.throws(
    () => assertTemporalCausality({ ...validAudit, verifiedNoLeakage: false }),
    /leakage flag/i
  );
});

test('3. Baseline descriptors define persistence, physics_only, and full_b4 with strict causal contracts', () => {
  assert.equal(B5_EVALUATION_VERSION, 'b5_eval_contracts_v1');
  assert.equal(B5_BASELINE_DESCRIPTORS.persistence.usesPhysicsPropagation, false);
  assert.equal(B5_BASELINE_DESCRIPTORS.persistence.usesCal01Calibration, false);
  assert.equal(B5_BASELINE_DESCRIPTORS.persistence.causalOnly, true);

  assert.equal(B5_BASELINE_DESCRIPTORS.physics_only.usesPhysicsPropagation, true);
  assert.equal(B5_BASELINE_DESCRIPTORS.physics_only.usesCal01Calibration, false);
  assert.equal(B5_BASELINE_DESCRIPTORS.physics_only.causalOnly, true);

  assert.equal(B5_BASELINE_DESCRIPTORS.full_b4.usesPhysicsPropagation, true);
  assert.equal(B5_BASELINE_DESCRIPTORS.full_b4.usesCal01Calibration, true);
  assert.equal(B5_BASELINE_DESCRIPTORS.full_b4.causalOnly, true);
});

test('4. Binary forecast metrics compute exact confusion matrix, F1, IoU, Brier, BSS, and handle empty/mismatch inputs', () => {
  const probs = [0.9, 0.8, 0.2, 0.1];
  const labels = [1, 0, 1, 0];
  const m = computeB5BinaryMetrics(probs, labels, 0.5);

  assert.equal(m.sampleCount, 4);
  assert.equal(m.tp, 1);
  assert.equal(m.fp, 1);
  assert.equal(m.tn, 1);
  assert.equal(m.fn, 1);
  assert.equal(m.precision, 0.5);
  assert.equal(m.recall, 0.5);
  assert.equal(m.specificity, 0.5);
  assert.equal(m.accuracy, 0.5);
  assert.equal(m.f1Score, 0.5);
  assert.equal(m.iou, 0.3333);

  // Climatology baseline: constant prediction equal to baseRate => BSS = 0
  const clim = computeB5BinaryMetrics([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0], 0.5);
  assert.equal(clim.brierScore, 0.25);
  assert.equal(clim.brierSkillScore, 0);

  // Skilled prediction => positive BSS
  const skilled = computeB5BinaryMetrics([0.9, 0.9, 0.1, 0.1], [1, 1, 0, 0], 0.5);
  assert.equal(skilled.brierScore, 0.01);
  assert.equal(skilled.brierSkillScore, 0.96);

  // Empty array returns clean zero metrics; length mismatch throws
  assert.equal(computeB5BinaryMetrics([], []).sampleCount, 0);
  assert.throws(() => computeB5BinaryMetrics([0.5], [1, 0]), /length mismatch/i);
});

test('5. Calibration diagnostics satisfy Murphy Brier decomposition (Brier = Reliability - Resolution + Uncertainty)', () => {
  // Perfectly calibrated two-level forecast: 0.25 (1/4 positive) and 0.75 (3/4 positive)
  const probs = [0.25, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75];
  const labels = [1, 0, 0, 0, 1, 1, 1, 0];
  const cal = computeB5CalibrationDiagnostics(probs, labels, 10);

  assert.equal(cal.expectedCalibrationError, 0);
  assert.equal(cal.maxCalibrationError, 0);
  assert.equal(cal.brierDecomposition.reliability, 0);
  assert.equal(cal.calibrationSlope, 1);
  assert.equal(cal.calibrationIntercept, 0);

  const recon =
    cal.brierDecomposition.reliability -
    cal.brierDecomposition.resolution +
    cal.brierDecomposition.uncertainty;
  assert.ok(
    Math.abs(recon - cal.brierDecomposition.brierScore) < 1e-3,
    `Murphy decomposition mismatch: ${recon} vs ${cal.brierDecomposition.brierScore}`
  );
});

test('6. Stratified metrics and metric deltas separate observed vs inferred slices and flag improvements', () => {
  const obsMask = [1, 1, 1, 1, 0, 0, 0, 0];
  const labels = [1, 1, 0, 0, 1, 0, 0, 0];
  const goodProbs = [0.85, 0.8, 0.15, 0.1, 0.7, 0.2, 0.15, 0.1];
  const poorProbs = [0.55, 0.5, 0.45, 0.4, 0.4, 0.5, 0.45, 0.4];

  const good = computeB5StratifiedMetrics(goodProbs, labels, obsMask, 0.5);
  const poor = computeB5StratifiedMetrics(poorProbs, labels, obsMask, 0.5);

  assert.equal(good.directlyObserved.sampleCount, 4);
  assert.equal(good.spatiallyInferred.sampleCount, 4);
  assert.equal(good.overall.sampleCount, 8);

  const delta = computeB5MetricDelta(good.overall, poor.overall);
  assert.equal(delta.improvedBrier, true);
  assert.equal(delta.improvedLogLoss, true);
  assert.equal(delta.improvedF1, true);
  assert.ok(delta.brierDelta < 0);
  assert.ok(delta.f1Delta > 0);
});

test('7. Uncertainty-error analysis distinguishes informative vs inverted uncertainty rankings', () => {
  const labels = [0, 0, 1, 1, 0, 0, 1, 1];
  const probs = [0.05, 0.05, 0.95, 0.95, 0.45, 0.55, 0.55, 0.45];
  // Informative uncertainties: low on confident accurate cells, high on ambiguous higher-error cells
  const goodUnc = [0.1, 0.12, 0.15, 0.18, 0.75, 0.8, 0.85, 0.9];
  const goodAnalysis = computeUncertaintyErrorAnalysis('new_affected_60m', goodUnc, probs, labels);

  assert.equal(goodAnalysis.quartiles.length, 4);
  assert.equal(goodAnalysis.uncertaintyDiscriminatesErrors, true);
  assert.ok(goodAnalysis.pearsonUncertaintyVsAbsError > 0.8);
  assert.ok(goodAnalysis.spearmanUncertaintyVsAbsError > 0.7);
  assert.ok(goodAnalysis.highUncertaintyQuartileError > goodAnalysis.lowUncertaintyQuartileError);

  // Inverted uncertainties
  const badUnc = [0.9, 0.85, 0.8, 0.75, 0.18, 0.15, 0.12, 0.1];
  const badAnalysis = computeUncertaintyErrorAnalysis('new_affected_60m', badUnc, probs, labels);
  assert.equal(badAnalysis.uncertaintyDiscriminatesErrors, false);
  assert.ok(badAnalysis.spearmanUncertaintyVsAbsError < 0);
});

test('8. Probability invariant checker passes valid forecasts and detects every structural violation', () => {
  const valid = makeMinimalCellForecast();
  assert.equal(verifyForecastProbabilityInvariants([valid]).allInvariantsPreserved, true);

  const badMonotonic = makeMinimalCellForecast({
    newlyAffectedProbability30m: 0.45,
    newlyAffectedProbability60m: 0.25,
  });
  const resMono = verifyForecastProbabilityInvariants([badMonotonic]);
  assert.equal(resMono.monotonicNewAffectedPreserved, false);
  assert.equal(resMono.allInvariantsPreserved, false);

  const badCap = makeMinimalCellForecast({
    currentAffectedProbability: 0.9,
    newlyAffectedProbability30m: 0.08,
    newlyAffectedProbability60m: 0.25,
    expectedAffectedProbability30m: 0.98,
    expectedAffectedProbability60m: 1.0,
  });
  assert.equal(verifyForecastProbabilityInvariants([badCap]).alreadyAffectedCapPreserved, false);

  const badBurn = makeMinimalCellForecast({
    burningProbability30m: 0.6,
    expectedAffectedProbability30m: 0.32,
  });
  assert.equal(verifyForecastProbabilityInvariants([badBurn]).burningWithinAffectedPreserved, false);

  const badUnc = makeMinimalCellForecast({
    uncertainty30m: 0.55,
    uncertainty60m: 0.35,
  });
  assert.equal(
    verifyForecastProbabilityInvariants([badUnc]).horizonUncertaintyMonotonicPreserved,
    false
  );
});

if (fs.existsSync(DEFAULT_BLACKOUT_DIR)) {
  test('9. Real BLACKOUT CAL01 B4 forecast integrates cleanly with B5.1 metrics, guards, and JSON serialization', () => {
    const ds = loadBlackoutDatasetFromDir(DEFAULT_BLACKOUT_DIR);
    const forecastSvc = createBlackoutForecastService(ds);
    const calScenario = assertCal01OnlyValidation('CAL01');
    const bundle = forecastSvc.forecastCheckpoint(calScenario, 42);

    assertTemporalCausality({
      enforcedRule: bundle.temporalIntegrity.enforcedRule,
      scenarioId: bundle.scenarioId,
      cutoffStep: bundle.cutoffStep,
      excludedLateThermalCount: bundle.temporalIntegrity.excludedLateThermalCount,
      excludedLateWeatherCount: bundle.temporalIntegrity.excludedLateWeatherCount,
      maxIncludedAvailableStep: bundle.temporalIntegrity.maxIncludedAvailableStep,
      verifiedNoLeakage: bundle.temporalIntegrity.verifiedNoLeakage,
    });

    const inv = verifyForecastProbabilityInvariants(bundle.cells);
    assert.equal(inv.totalCellsChecked, 4096);
    assert.equal(inv.allInvariantsPreserved, true);

    const truth = ds.getCalibrationTruth(calScenario, 42);
    const new60Labels = new Array<number>(4096).fill(0);
    for (const tr of truth) {
      if (tr.valid && tr.cellCoord) {
        new60Labels[tr.cellCoord.index] = tr.new_affected_6 === 1 ? 1 : 0;
      }
    }

    const probs = bundle.cells.map((c) => c.newlyAffectedProbability60m);
    const obsMask = bundle.cells.map((c) =>
      c.currentObservationStatus === 'directly_observed' ? 1 : 0
    );
    const uncs = bundle.cells.map((c) => c.uncertainty60m);

    const stratified = computeB5StratifiedMetrics(probs, new60Labels, obsMask, 0.16);
    const uncAnalysis = computeUncertaintyErrorAnalysis('new_affected_60m', uncs, probs, new60Labels, 0.16);

    assert.equal(stratified.overall.sampleCount, 4096);
    assert.equal(stratified.calibration.reliabilityBins.length, 10);
    assert.equal(uncAnalysis.quartiles.length, 4);

    // Machine-readable JSON round-trip check
    const serialized = JSON.stringify({ inv, stratified, uncAnalysis });
    const parsed = JSON.parse(serialized);
    assert.equal(parsed.inv.allInvariantsPreserved, true);
    assert.equal(parsed.stratified.overall.sampleCount, 4096);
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

console.log(`\nStage B5.1 tests summary: ${passed} passed, ${failed} failed.`);
if (failed > 0) {
  process.exit(1);
}
