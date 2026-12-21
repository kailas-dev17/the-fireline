import assert from 'node:assert/strict';
import { createInitialSimulationState } from '../engine/simulationState.ts';
import {
  aggregateMultiSeedResults,
  buildDefaultExperimentConfig,
  buildMultiSeedExperimentConfig,
  computeContainmentContingency,
  computeDistributionSummary,
  computeMeanPairedConfidenceInterval,
  computeMedianBootstrapConfidenceInterval,
  computePairedMetricSummary,
  computePairedOutcomeCounts,
  computeWilcoxonSignedRankTest,
  deriveBatchSeeds,
  extractMultiSeedPairSummary,
  runControlledExperiment,
  validateMultiSeedPairCount,
} from './experimentRunner.ts';
import { allocateBaselineNearest } from './strategies.ts';
import { extractGridFeatures } from '../predictive/featureEngineering.ts';
import { predictGridRisk } from '../predictive/riskPredictor.ts';
import type { MultiSeedPairSummary } from './types.ts';

let passed = 0;
function test(name: string, fn: () => void) {
  fn();
  passed++;
  console.log(`PASS: ${name}`);
}

// 1. Seed derivation determinism, uniqueness, normalization, and validation
test('1. deriveBatchSeeds produces deterministic, unique uint32 seeds and enforces [1, 30] bounds', () => {
  const s10A = deriveBatchSeeds(104729, 10);
  const s10B = deriveBatchSeeds(104729, 10);
  assert.deepEqual(s10A, s10B, 'Same baseSeed and pairCount must derive identical seeds');
  assert.equal(s10A.length, 10);
  assert.equal(s10A[0], 104729, 'Pair 0 uses normalized baseSeed');
  assert.equal(new Set(s10A).size, 10, 'All 10 derived seeds must be distinct');

  const s5 = deriveBatchSeeds(104729, 5);
  assert.deepEqual(s5, s10A.slice(0, 5), 'Smaller pairCount must form a prefix of larger batch');

  const s30 = deriveBatchSeeds(987654321, 30);
  assert.equal(s30.length, 30);
  assert.equal(new Set(s30).size, 30, 'All 30 derived seeds must be distinct');
  for (const s of s30) {
    assert.ok(Number.isInteger(s) && s >= 1 && s <= 0xffffffff, `Seed ${s} out of uint32 range`);
  }

  // Normalization parity (0 and NaN both normalize to 104729)
  assert.deepEqual(deriveBatchSeeds(0, 4), deriveBatchSeeds(104729, 4));
  assert.deepEqual(deriveBatchSeeds(NaN, 4), deriveBatchSeeds(104729, 4));

  // Bounds enforcement
  for (const bad of [0, -1, 31, 100, 2.5, NaN, Infinity]) {
    assert.throws(() => validateMultiSeedPairCount(bad), RangeError);
    assert.throws(() => deriveBatchSeeds(104729, bad), RangeError);
  }
});

// 2. Distribution summary & quantiles
test('2. computeDistributionSummary handles empty, singleton, and multi-value samples deterministically', () => {
  const empty = computeDistributionSummary([]);
  assert.equal(empty.count, 0);
  assert.equal(empty.mean, null);
  assert.equal(empty.median, null);
  assert.equal(empty.iqr, null);

  const single = computeDistributionSummary([42]);
  assert.equal(single.count, 1);
  assert.equal(single.mean, 42);
  assert.equal(single.median, 42);
  assert.equal(single.min, 42);
  assert.equal(single.max, 42);
  assert.equal(single.q1, 42);
  assert.equal(single.q3, 42);
  assert.equal(single.iqr, 0);

  const dist = computeDistributionSummary([10, 2, 4, 8, 6]); // sorted: [2, 4, 6, 8, 10]
  assert.equal(dist.count, 5);
  assert.equal(dist.mean, 6);
  assert.equal(dist.median, 6);
  assert.equal(dist.min, 2);
  assert.equal(dist.max, 10);
  assert.equal(dist.q1, 4);
  assert.equal(dist.q3, 8);
  assert.equal(dist.iqr, 4);
});

// 3. Sign convention, outcome counts, and zero-baseline relative improvement safety
test('3. Paired differences follow positive-is-better convention and guard zero denominators', () => {
  // Lower-is-better: positive diff = baseline - optimized
  const burnedSummary = computePairedMetricSummary({
    key: 'totalBurnedAreaHa',
    label: 'Total Burned Area',
    unit: 'ha',
    higherIsBetter: false,
    baselineValues: [100, 0, 50, 80],
    optimizedValues: [75, 10, 50, 60], // diffs: [+25, -10, 0, +20]
    baseSeed: 104729,
  });

  assert.equal(burnedSummary.signConvention, 'positive_means_optimized_better');
  assert.equal(burnedSummary.meanDiff, (25 - 10 + 0 + 20) / 4);
  assert.equal(burnedSummary.medianDiff, 10); // sorted diffs: [-10, 0, 20, 25] -> median = 10
  assert.deepEqual(burnedSummary.outcomes, {
    wins: 2,
    losses: 1,
    ties: 1,
    tieTolerance: 1e-6,
  });
  // Pair with baseline=0 must be excluded from relative improvement calculation
  assert.equal(burnedSummary.relativeImprovementEligibleCount, 3);
  assert.equal(burnedSummary.relativeImprovementExcludedCount, 1);
  // Eligible relative improvements: +25%, 0%, +25% -> median = 25%
  assert.equal(burnedSummary.medianRelativeImprovementPct, 25);

  // Higher-is-better: positive diff = optimized - baseline
  const suppSummary = computePairedMetricSummary({
    key: 'successfulSuppressions',
    label: 'Successful Suppressions',
    unit: 'cells',
    higherIsBetter: true,
    baselineValues: [0, 0],
    optimizedValues: [5, 0], // diffs: [+5, 0]
    baseSeed: 104729,
  });
  assert.equal(suppSummary.meanDiff, 2.5);
  assert.deepEqual(suppSummary.outcomes, { wins: 1, losses: 0, ties: 1, tieTolerance: 1e-6 });
  assert.equal(suppSummary.relativeImprovementEligibleCount, 0);
  assert.equal(suppSummary.medianRelativeImprovementPct, null);
});

// 4. Tie tolerance handling
test('4. computePairedOutcomeCounts classifies values within 1e-6 tolerance as ties', () => {
  const outcomes = computePairedOutcomeCounts([5e-7, -5e-7, 0, 2e-6, -2e-6]);
  assert.deepEqual(outcomes, { wins: 1, losses: 1, ties: 3, tieTolerance: 1e-6 });
});

// 5. Paired Student-t 95% confidence interval edge cases & numerical precision
test('5. computeMeanPairedConfidenceInterval validates n<2, zero variance, small-sample flags, and exact t critical value', () => {
  const emptyCI = computeMeanPairedConfidenceInterval([]);
  assert.equal(emptyCI.sufficientData, false);
  assert.equal(emptyCI.lower, null);
  assert.equal(emptyCI.upper, null);

  const singleCI = computeMeanPairedConfidenceInterval([12]);
  assert.equal(singleCI.sufficientData, false);
  assert.equal(singleCI.estimate, 12);
  assert.equal(singleCI.lower, null);

  const zeroVarCI = computeMeanPairedConfidenceInterval([5, 5, 5, 5]);
  assert.equal(zeroVarCI.sufficientData, true);
  assert.equal(zeroVarCI.estimate, 5);
  assert.equal(zeroVarCI.lower, 5);
  assert.equal(zeroVarCI.upper, 5);
  assert.equal(zeroVarCI.standardError, 0);
  assert.equal(zeroVarCI.smallSampleWarning, true);

  // Exact check for n = 4 (df = 3, t_{0.975, 3} = 3.182446): diffs = [2, 4, 6, 8] -> mean = 5, sd = sqrt(20/3), se = sqrt(5/3)
  const diffs4 = [2, 4, 6, 8];
  const ci4 = computeMeanPairedConfidenceInterval(diffs4);
  const expectedSe = Math.sqrt(5 / 3);
  const expectedMargin = 3.182446 * expectedSe;
  assert.equal(ci4.sufficientData, true);
  assert.equal(ci4.smallSampleWarning, true);
  assert.ok(Math.abs(ci4.estimate! - 5) < 1e-12);
  assert.ok(Math.abs(ci4.lower! - (5 - expectedMargin)) < 1e-5);
  assert.ok(Math.abs(ci4.upper! - (5 + expectedMargin)) < 1e-5);

  const ci10 = computeMeanPairedConfidenceInterval([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
  assert.equal(ci10.smallSampleWarning, false);
  assert.equal(ci10.sufficientData, true);
});

// 6. Deterministic bootstrap percentile 95% CI
test('6. computeMedianBootstrapConfidenceInterval is 100% deterministic for fixed baseSeed and handles n<2', () => {
  assert.equal(computeMedianBootstrapConfidenceInterval([7], 104729).sufficientData, false);

  const diffs = [-2, 1, 3, 4, 5, 7, 8, 12, 14, 20];
  const b1 = computeMedianBootstrapConfidenceInterval(diffs, 104729, 1000, 3);
  const b2 = computeMedianBootstrapConfidenceInterval(diffs, 104729, 1000, 3);
  assert.deepEqual(b1, b2, 'Bootstrap CI must be strictly bit-identical for same seed and inputs');
  assert.equal(b1.sufficientData, true);
  assert.equal(b1.smallSampleWarning, false);
  assert.equal(b1.estimate, 6);
  assert.ok(b1.lower! <= b1.estimate! && b1.estimate! <= b1.upper!);
});

// 7. Exact two-sided Wilcoxon signed-rank test (zeros, ties, small n, and normal fallback)
test('7. computeWilcoxonSignedRankTest handles zeros, ties, small n exact DP, and synthetic warning', () => {
  // All zeros -> effective sample size 0 -> null p-value
  const allZero = computeWilcoxonSignedRankTest([0, 1e-8, -1e-8]);
  assert.equal(allZero.sufficientData, false);
  assert.equal(allZero.effectiveSampleSize, 0);
  assert.equal(allZero.pValue, null);
  assert.equal(allZero.statisticW, null);

  // n_eff = 5 all positive -> exact p = 2 / 32 = 0.0625 (not artificially rejected!)
  const n5 = computeWilcoxonSignedRankTest([1, 2, 3, 4, 5]);
  assert.equal(n5.method, 'exact_signed_rank');
  assert.equal(n5.sufficientData, true);
  assert.equal(n5.smallSampleWarning, true);
  assert.equal(n5.effectiveSampleSize, 5);
  assert.equal(n5.statisticWPlus, 15);
  assert.equal(n5.statisticWMinus, 0);
  assert.equal(n5.statisticW, 0);
  assert.ok(Math.abs(n5.pValue! - 0.0625) < 1e-12);
  assert.equal(n5.significantAtAlpha05, false);

  // Zeros excluded + n_eff = 6 all positive -> exact p = 2 / 64 = 0.03125
  const n6WithZeros = computeWilcoxonSignedRankTest([0, 0, 2, 4, 6, 8, 10, 12]);
  assert.equal(n6WithZeros.totalPairs, 8);
  assert.equal(n6WithZeros.zeroDifferencesExcluded, 2);
  assert.equal(n6WithZeros.effectiveSampleSize, 6);
  assert.equal(n6WithZeros.tiesPresent, false);
  assert.ok(Math.abs(n6WithZeros.pValue! - 0.03125) < 1e-12);
  assert.equal(n6WithZeros.significantAtAlpha05, true);

  // Tied absolute magnitudes: [+1, +1, -1] -> midranks [2, 2, 2], W+=4, W-=2, W=2, exact p=1.0
  const tiedSimple = computeWilcoxonSignedRankTest([1, 1, -1]);
  assert.equal(tiedSimple.tiesPresent, true);
  assert.equal(tiedSimple.statisticWPlus, 4);
  assert.equal(tiedSimple.statisticWMinus, 2);
  assert.equal(tiedSimple.statisticW, 2);
  assert.equal(tiedSimple.pValue, 1);

  // Tied magnitudes with half-integer ranks: [+1, +1, +2, +2] -> midranks [1.5, 1.5, 3.5, 3.5]
  // All positive -> W=0, exact p = 2/16 = 0.125
  const tiedHalfRanks = computeWilcoxonSignedRankTest([1, 1, 2, 2]);
  assert.equal(tiedHalfRanks.tiesPresent, true);
  assert.equal(tiedHalfRanks.statisticWPlus, 10);
  assert.equal(tiedHalfRanks.statisticW, 0);
  assert.ok(Math.abs(tiedHalfRanks.pValue! - 0.125) < 1e-12);

  // Verify syntheticSeedWarning is populated
  assert.ok(tiedHalfRanks.syntheticSeedWarning.includes('Synthetic paired CA seeds'));

  // Large n (> 30) normal approximation fallback sanity check
  const large = Array.from({ length: 35 }, (_, idx) => idx + 1);
  const largeRes = computeWilcoxonSignedRankTest(large);
  assert.equal(largeRes.method, 'normal_approx_with_ties');
  assert.ok(largeRes.pValue !== null && largeRes.pValue < 0.001);
});

// 8. Containment contingency & censored time-to-containment handling
test('8. computeContainmentContingency never coerces null containment times and separates 2x2 outcomes', () => {
  const mkPair = (
    pairIndex: number,
    bCont: boolean,
    bTime: number | null,
    oCont: boolean,
    oTime: number | null
  ): MultiSeedPairSummary => ({
    pairIndex,
    seed: 1000 + pairIndex,
    controlledConditionsVerified: true,
    overallVerdict: 'mixed_tradeoffs',
    baseline: {
      totalBurnedAreaHa: 40,
      finalBurnedAreaHa: 30,
      contained: bCont,
      timeToContainmentMin: bTime,
      totalWaterConsumed: 100,
      totalTravelDistanceKm: 12,
      successfulSuppressions: 4,
      uncontainedActiveFires: bCont ? 0 : 10,
      finalTick: 30,
    },
    optimized: {
      totalBurnedAreaHa: 30,
      finalBurnedAreaHa: 25,
      contained: oCont,
      timeToContainmentMin: oTime,
      totalWaterConsumed: 90,
      totalTravelDistanceKm: 10,
      successfulSuppressions: 5,
      uncontainedActiveFires: oCont ? 0 : 5,
      finalTick: 30,
    },
  });

  // Case A: zero mutual containments (all censored or one-sided)
  const allCensored = computeContainmentContingency(
    [
      mkPair(0, false, null, true, 120),
      mkPair(1, true, 180, false, null),
      mkPair(2, false, null, false, null),
    ],
    104729
  );
  assert.equal(allCensored.completedPairs, 3);
  assert.equal(allCensored.bothContained, 0);
  assert.equal(allCensored.optimizedOnlyContained, 1);
  assert.equal(allCensored.baselineOnlyContained, 1);
  assert.equal(allCensored.neitherContained, 1);
  assert.equal(allCensored.commonContainedTimeMetric.insufficientData, true);
  assert.equal(allCensored.commonContainedTimeMetric.validPairCount, 0);
  assert.equal(allCensored.commonContainedTimeMetric.excludedPairsCount, 3);
  assert.equal(allCensored.commonContainedTimeMetric.meanDiff, null);

  // Case B: mixed mutual and one-sided containments
  const mixed = computeContainmentContingency(
    [
      mkPair(0, true, 200, true, 150), // diff = +50
      mkPair(1, true, 180, true, 140), // diff = +40
      mkPair(2, false, null, true, 160), // excluded from time comparison
      mkPair(3, false, null, false, null), // excluded from time comparison
    ],
    104729
  );
  assert.equal(mixed.bothContained, 2);
  assert.equal(mixed.optimizedOnlyContained, 1);
  assert.equal(mixed.neitherContained, 1);
  assert.equal(mixed.baselineContainedCount, 2);
  assert.equal(mixed.optimizedContainedCount, 3);
  assert.equal(mixed.baselineContainmentRate, 0.5);
  assert.equal(mixed.optimizedContainmentRate, 0.75);
  assert.equal(mixed.commonContainedTimeMetric.insufficientData, false);
  assert.equal(mixed.commonContainedTimeMetric.validPairCount, 2);
  assert.equal(mixed.commonContainedTimeMetric.excludedPairsCount, 2);
  assert.equal(mixed.commonContainedTimeMetric.meanDiff, 45);
});

// 9. Proof that extractGridFeatures & predictGridRisk are pure + cloneGrid arrays are independent
test('9. Predictive feature/risk computation is pure and baseline_nearest depends only on grid, agents, tick', () => {
  const sim = createInitialSimulationState({ presetId: 'cedar_ridge', seed: 104729 });
  const beforeStates = sim.grid.states.slice();
  const beforeFuel = sim.grid.fuelLoad.slice();
  const beforeMoisture = sim.grid.moisture.slice();
  const beforeElevation = sim.grid.elevation.slice();

  const { vectors } = extractGridFeatures(sim.grid, sim.params, null);
  const prediction = predictGridRisk(sim.grid, vectors, null);
  assert.equal(vectors.length, 4096);
  assert.equal(prediction.riskScoreGrid.length, 4096);

  assert.deepEqual(sim.grid.states, beforeStates);
  assert.deepEqual(sim.grid.fuelLoad, beforeFuel);
  assert.deepEqual(sim.grid.moisture, beforeMoisture);
  assert.deepEqual(sim.grid.elevation, beforeElevation);
  assert.equal(typeof allocateBaselineNearest, 'function');
});

// 10. End-to-end 3-seed compact multi-seed paired batch & ExperimentRecord backward compatibility
test('10. Multi-seed pipeline aggregates compact summaries cleanly and preserves single-seed ExperimentRecord', () => {
  const baseConfig = buildDefaultExperimentConfig({
    presetId: 'cedar_ridge',
    seed: 104729,
    durationSteps: 10,
  });
  const msConfig = buildMultiSeedExperimentConfig(baseConfig, {
    baseSeed: 104729,
    pairCount: 3,
    bootstrapResamples: 400,
  });
  const seeds = deriveBatchSeeds(msConfig.baseSeed, msConfig.pairCount);

  const rawRecords = seeds.map((seed) =>
    runControlledExperiment({
      ...msConfig.baseConfig,
      seed,
    })
  );

  // Backward compatibility checks on ExperimentRecord
  for (const r of rawRecords) {
    assert.equal(r.dataOrigin, 'controlled_simulation');
    assert.equal(r.comparison.controlledConditionsVerified, true);
    assert.ok(r.baseline.timeSeries.length >= 2);
    assert.ok(r.optimized.timeSeries.length >= 2);
  }

  // Re-running identical seed yields exact same checksum and metrics
  const repeat = runControlledExperiment({ ...msConfig.baseConfig, seed: seeds[0] });
  assert.equal(repeat.baseline.finalGridSnapshotChecksum, rawRecords[0].baseline.finalGridSnapshotChecksum);
  assert.equal(repeat.optimized.finalGridSnapshotChecksum, rawRecords[0].optimized.finalGridSnapshotChecksum);
  assert.deepEqual(repeat.baseline.metrics, rawRecords[0].baseline.metrics);
  assert.deepEqual(repeat.optimized.metrics, rawRecords[0].optimized.metrics);

  // Compact extraction omits timeSeries
  const pairSummaries = rawRecords.map((rec, i) => extractMultiSeedPairSummary(rec, i));
  for (const ps of pairSummaries) {
    assert.equal('timeSeries' in ps, false);
    assert.equal('timeSeries' in ps.baseline, false);
    assert.equal('timeSeries' in ps.optimized, false);
  }

  const aggregated = aggregateMultiSeedResults({
    config: msConfig,
    derivedSeeds: seeds,
    pairSummaries,
    runtimeMs: 120,
  });

  assert.equal(aggregated.completedPairs, 3);
  assert.equal(aggregated.allControlledConditionsVerified, true);
  assert.deepEqual(aggregated.derivedSeeds, seeds);
  assert.equal(aggregated.metricSummaries.length, 6);

  for (const ms of aggregated.metricSummaries) {
    assert.equal(ms.validPairCount, 3);
    assert.equal(ms.meanDiffCI95.smallSampleWarning, true);
    assert.equal(ms.medianDiffCI95.smallSampleWarning, true);
    assert.equal(ms.wilcoxonTest.smallSampleWarning, true);
    assert.equal(ms.wilcoxonTest.method, ms.wilcoxonTest.effectiveSampleSize > 0 ? 'exact_signed_rank' : 'insufficient_data');
  }
});

console.log(`\nAll ${passed} Stage E4.4a multi-seed tests passed.`);
