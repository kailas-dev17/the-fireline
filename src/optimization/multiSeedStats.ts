import { createSeededRng, normalizeSeed } from '../engine/random.ts';
import {
  MULTI_SEED_BATCH_LIMITS,
  OPTIMIZATION_METHODOLOGY_SPEC,
  type ConfidenceIntervalSummary,
  type ContainmentContingencySummary,
  type DistributionSummary,
  type ExperimentComparisonSummary,
  type ExperimentConfig,
  type ExperimentRecord,
  type MultiSeedExperimentConfig,
  type MultiSeedExperimentRecord,
  type MultiSeedMetricSummary,
  type MultiSeedPairStrategySnapshot,
  type MultiSeedPairSummary,
  type PairedOutcomeCounts,
  type StatisticalTestResult,
} from './types.ts';

/**
 * Exact two-sided Student's t 97.5th-percentile critical values (alpha = 0.05)
 * for degrees of freedom df = 1..30.
 */
const T_CRIT_95_TABLE: Record<number, number> = {
  1: 12.706205,
  2: 4.302653,
  3: 3.182446,
  4: 2.776445,
  5: 2.570582,
  6: 2.446912,
  7: 2.364624,
  8: 2.306004,
  9: 2.262157,
  10: 2.228139,
  11: 2.200985,
  12: 2.178813,
  13: 2.160369,
  14: 2.144787,
  15: 2.131450,
  16: 2.119905,
  17: 2.109816,
  18: 2.100922,
  19: 2.093024,
  20: 2.085963,
  21: 2.079614,
  22: 2.073873,
  23: 2.068658,
  24: 2.063899,
  25: 2.059539,
  26: 2.055529,
  27: 2.051831,
  28: 2.048407,
  29: 2.045230,
  30: 2.042272,
};

const SYNTHETIC_SEED_WARNING =
  'Synthetic paired CA seeds share fixed terrain, agent, and weather configurations; p-values reflect Monte Carlo RNG variation across synthetic runs rather than independent real-world wildfire events.';

let multiSeedIdCounter = 0;

function getTwoSidedTCrit95(df: number): number {
  if (df <= 30 && T_CRIT_95_TABLE[df] !== undefined) {
    return T_CRIT_95_TABLE[df];
  }
  // Cornish-Fisher expansion around z_0.975 for df > 30
  const z = 1.959963984540054;
  const z3 = z * z * z;
  const z5 = z3 * z * z;
  const z7 = z5 * z * z;
  return (
    z +
    (z3 + z) / (4 * df) +
    (5 * z5 + 16 * z3 + 3 * z) / (96 * df * df) +
    (3 * z7 + 19 * z5 + 17 * z3 - 15 * z) / (384 * df * df * df)
  );
}

/** Complementary error function approximation (Abramowitz & Stegun 7.1.26, max err ~1.5e-7). */
function erfcApprox(x: number): number {
  const absX = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * absX);
  const poly =
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
    Math.exp(-absX * absX);
  return x >= 0 ? poly : 2 - poly;
}

/** Deterministic 32-bit unsigned integer avalanche mixer (MurmurHash3 fmix32). */
function mixUint32(x: number): number {
  let h = x >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

function hashString32(input: string): number {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < input.length; i++) {
    h ^= input.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

/**
 * Validates multi-seed pair count against supported batch bounds [1, 30].
 */
export function validateMultiSeedPairCount(pairCount: number): number {
  if (
    typeof pairCount !== 'number' ||
    !Number.isInteger(pairCount) ||
    pairCount < MULTI_SEED_BATCH_LIMITS.minPairs ||
    pairCount > MULTI_SEED_BATCH_LIMITS.maxPairs
  ) {
    throw new RangeError(
      `Invalid multi-seed pairCount (${String(pairCount)}). Expected an integer between ${MULTI_SEED_BATCH_LIMITS.minPairs} and ${MULTI_SEED_BATCH_LIMITS.maxPairs}.`
    );
  }
  return pairCount;
}

/**
 * Deterministically derives `pairCount` distinct positive 32-bit integer seeds from `baseSeed`.
 *
 * Derivation guarantees:
 * - Pair index 0 equals `normalizeSeed(baseSeed)` so single-pair and multi-pair batches share a common anchor.
 * - Indices 1..pairCount-1 mix `normalizeSeed(baseSeed)` with `(pairIndex, salt)` via a 32-bit Murmur3
 *   avalanche mixer normalized to `[1, 2^32 - 1]`.
 * - Collision resolution ensures all seeds in the returned sequence are strictly distinct.
 * - Zero `Math.random()` calls; smaller batches form a deterministic prefix of larger batches for the same `baseSeed`.
 */
export function deriveBatchSeeds(baseSeed: number, pairCount: number): number[] {
  const count = validateMultiSeedPairCount(pairCount);
  const rootSeed = normalizeSeed(baseSeed);
  const seeds: number[] = [];
  const seen = new Set<number>();

  for (let i = 0; i < count; i++) {
    let candidate: number;
    if (i === 0) {
      candidate = rootSeed;
    } else {
      let attempt = 0;
      do {
        const mixed = mixUint32(
          rootSeed ^
            Math.imul(i + 1, 0x9e3779b9) ^
            Math.imul(attempt + 1, 0x85ebca6b)
        );
        candidate = normalizeSeed(mixed);
        attempt++;
      } while (seen.has(candidate));
    }
    seen.add(candidate);
    seeds.push(candidate);
  }

  return seeds;
}

export function buildMultiSeedExperimentConfig(
  baseConfig: ExperimentConfig,
  overrides?: {
    name?: string;
    baseSeed?: number;
    pairCount?: number;
    bootstrapResamples?: number;
  }
): MultiSeedExperimentConfig {
  const pairCount = validateMultiSeedPairCount(
    overrides?.pairCount ?? MULTI_SEED_BATCH_LIMITS.defaultPairs
  );
  const baseSeed = normalizeSeed(overrides?.baseSeed ?? baseConfig.seed);
  const rawResamples =
    overrides?.bootstrapResamples ?? MULTI_SEED_BATCH_LIMITS.defaultBootstrapResamples;
  if (
    typeof rawResamples !== 'number' ||
    !Number.isInteger(rawResamples) ||
    rawResamples < MULTI_SEED_BATCH_LIMITS.minBootstrapResamples ||
    rawResamples > MULTI_SEED_BATCH_LIMITS.maxBootstrapResamples
  ) {
    throw new RangeError(
      `Invalid bootstrapResamples (${String(rawResamples)}). Expected an integer between ${MULTI_SEED_BATCH_LIMITS.minBootstrapResamples} and ${MULTI_SEED_BATCH_LIMITS.maxBootstrapResamples}.`
    );
  }

  return {
    name: (overrides?.name ?? `${baseConfig.name} (${pairCount}-Seed Paired Batch)`).trim().slice(0, 140),
    baseConfig: {
      ...baseConfig,
      seed: baseSeed,
      initialIgnition: { ...baseConfig.initialIgnition },
      params: { ...baseConfig.params },
      agents: baseConfig.agents.map((a) => ({
        ...a,
        startPosition: { ...a.startPosition },
        basePosition: { ...a.basePosition },
      })),
    },
    baseSeed,
    pairCount,
    bootstrapResamples: rawResamples,
  };
}

/**
 * Extracts a compact paired summary from a single controlled experiment run without
 * retaining per-step `timeSeries` arrays. Preserves `timeToContainmentMin: null` cleanly.
 */
export function extractMultiSeedPairSummary(
  record: ExperimentRecord,
  pairIndex: number
): MultiSeedPairSummary {
  const extractSide = (side: ExperimentRecord['baseline']): MultiSeedPairStrategySnapshot => ({
    totalBurnedAreaHa: side.metrics.totalBurnedAreaHa,
    finalBurnedAreaHa: side.metrics.finalBurnedAreaHa,
    contained: side.metrics.contained,
    timeToContainmentMin: side.metrics.timeToContainmentMin,
    totalWaterConsumed: side.metrics.totalWaterConsumed,
    totalTravelDistanceKm: side.metrics.totalTravelDistanceKm,
    successfulSuppressions: side.metrics.successfulSuppressions,
    uncontainedActiveFires: side.metrics.uncontainedActiveFires,
    finalTick: side.finalTick,
    averageResponseTimeMin: side.metrics.averageResponseTimeMin,
    ...(side.metrics.totalWaterRefilled !== undefined
      ? { totalWaterRefilled: side.metrics.totalWaterRefilled }
      : {}),
    ...(side.metrics.totalAvailableCapacity !== undefined
      ? { totalAvailableCapacity: side.metrics.totalAvailableCapacity }
      : {}),
    resourceUtilizationPct: side.metrics.resourceUtilizationPct,
    ...(side.metrics.tankTurnoverRatio !== undefined
      ? { tankTurnoverRatio: side.metrics.tankTurnoverRatio }
      : {}),
    successfulSuppressionRatePct: side.metrics.successfulSuppressionRatePct,
    duplicateAssignments: side.metrics.duplicateAssignments,
    meanUnattendedThreats: side.metrics.meanUnattendedThreats,
    agentWorkloadBalancePct: side.metrics.agentWorkloadBalancePct,
    resourceAllocationEfficiency: side.metrics.resourceAllocationEfficiency,
  });

  return {
    pairIndex,
    seed: record.config.seed,
    controlledConditionsVerified: record.comparison.controlledConditionsVerified,
    overallVerdict: record.comparison.overallVerdict,
    baseline: extractSide(record.baseline),
    optimized: extractSide(record.optimized),
  };
}

/** Linear-interpolated R-7 sample quantile for a pre-sorted ascending numeric array. */
function sortedQuantile(sorted: number[], p: number): number {
  const n = sorted.length;
  if (n === 1) return sorted[0];
  const pos = p * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  const frac = pos - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

export function computeDistributionSummary(values: number[]): DistributionSummary {
  const finite = values.filter((v) => typeof v === 'number' && Number.isFinite(v));
  const n = finite.length;
  if (n === 0) {
    return {
      count: 0,
      mean: null,
      median: null,
      min: null,
      max: null,
      q1: null,
      q3: null,
      iqr: null,
    };
  }

  const sorted = [...finite].sort((a, b) => a - b);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += sorted[i];

  const q1 = sortedQuantile(sorted, 0.25);
  const median = sortedQuantile(sorted, 0.5);
  const q3 = sortedQuantile(sorted, 0.75);

  return {
    count: n,
    mean: sum / n,
    median,
    min: sorted[0],
    max: sorted[n - 1],
    q1,
    q3,
    iqr: q3 - q1,
  };
}

/**
 * Counts wins/losses/ties using the canonical Stage E4.4a sign convention:
 * positive diff => optimized strategy performed better than baseline.
 */
export function computePairedOutcomeCounts(
  diffs: number[],
  tieTolerance: number = MULTI_SEED_BATCH_LIMITS.tieTolerance
): PairedOutcomeCounts {
  let wins = 0;
  let losses = 0;
  let ties = 0;

  for (const d of diffs) {
    if (!Number.isFinite(d)) continue;
    if (d > tieTolerance) wins++;
    else if (d < -tieTolerance) losses++;
    else ties++;
  }

  return { wins, losses, ties, tieTolerance };
}

/**
 * Two-sided 95% Student's t confidence interval for the mean paired difference.
 * Returns explicit insufficient-data metadata when fewer than 2 valid pairs exist,
 * and handles zero-variance samples gracefully without dividing by zero or returning NaN.
 */
export function computeMeanPairedConfidenceInterval(
  diffs: number[]
): ConfidenceIntervalSummary {
  const valid = diffs.filter((v) => typeof v === 'number' && Number.isFinite(v));
  const n = valid.length;
  const smallSampleWarning = n < 10;

  if (n === 0) {
    return {
      method: 'paired_t',
      estimateName: 'mean_diff',
      confidenceLevel: 0.95,
      sampleSize: 0,
      estimate: null,
      lower: null,
      upper: null,
      standardError: null,
      sufficientData: false,
      smallSampleWarning: true,
      note: 'No valid paired differences available to compute a 95% paired-t confidence interval.',
    };
  }

  let sum = 0;
  for (const d of valid) sum += d;
  const mean = sum / n;

  if (n < 2) {
    return {
      method: 'paired_t',
      estimateName: 'mean_diff',
      confidenceLevel: 0.95,
      sampleSize: n,
      estimate: mean,
      lower: null,
      upper: null,
      standardError: null,
      sufficientData: false,
      smallSampleWarning: true,
      note: 'At least 2 valid pairs are required to estimate paired variance and a 95% paired-t interval.',
    };
  }

  let ss = 0;
  for (const d of valid) {
    const dev = d - mean;
    ss += dev * dev;
  }
  const variance = ss / (n - 1);
  const se = Math.sqrt(variance / n);

  if (se <= 1e-12) {
    return {
      method: 'paired_t',
      estimateName: 'mean_diff',
      confidenceLevel: 0.95,
      sampleSize: n,
      estimate: mean,
      lower: mean,
      upper: mean,
      standardError: 0,
      sufficientData: true,
      smallSampleWarning,
      note:
        'Zero sample variance across paired differences; interval collapses to the point estimate.' +
        (smallSampleWarning ? ` Small sample size (n=${n} < 10); treat descriptively.` : ''),
    };
  }

  const tCrit = getTwoSidedTCrit95(n - 1);
  const margin = tCrit * se;

  return {
    method: 'paired_t',
    estimateName: 'mean_diff',
    confidenceLevel: 0.95,
    sampleSize: n,
    estimate: mean,
    lower: mean - margin,
    upper: mean + margin,
    standardError: se,
    sufficientData: true,
    smallSampleWarning,
    note: smallSampleWarning
      ? `Small sample size (n=${n} < 10); paired-t normality assumption is approximate.`
      : `Two-sided 95% paired Student-t interval (df=${n - 1}, t*=${tCrit.toFixed(3)}).`,
  };
}

/**
 * Deterministic 95% percentile bootstrap confidence interval for the median paired difference.
 * Uses `createSeededRng` with a seed derived strictly from `baseSeed` and `streamSalt` (never `Math.random()`).
 */
export function computeMedianBootstrapConfidenceInterval(
  diffs: number[],
  baseSeed: number,
  resamples: number = MULTI_SEED_BATCH_LIMITS.defaultBootstrapResamples,
  streamSalt: number = 0
): ConfidenceIntervalSummary {
  const valid = diffs.filter((v) => typeof v === 'number' && Number.isFinite(v));
  const n = valid.length;
  const smallSampleWarning = n < 10;

  const validatedResamples = Math.max(
    MULTI_SEED_BATCH_LIMITS.minBootstrapResamples,
    Math.min(MULTI_SEED_BATCH_LIMITS.maxBootstrapResamples, Math.round(resamples))
  );

  const bootstrapSeed = normalizeSeed(
    mixUint32(normalizeSeed(baseSeed) ^ 0x2c1b3c6d ^ Math.imul(streamSalt + 1, 0x9e3779b9))
  );

  if (n === 0) {
    return {
      method: 'bootstrap_percentile',
      estimateName: 'median_diff',
      confidenceLevel: 0.95,
      sampleSize: 0,
      estimate: null,
      lower: null,
      upper: null,
      bootstrapResamples: validatedResamples,
      bootstrapSeed,
      sufficientData: false,
      smallSampleWarning: true,
      note: 'No valid paired differences available for bootstrap median confidence interval.',
    };
  }

  const sortedOrig = [...valid].sort((a, b) => a - b);
  const pointMedian = sortedQuantile(sortedOrig, 0.5);

  if (n < 2) {
    return {
      method: 'bootstrap_percentile',
      estimateName: 'median_diff',
      confidenceLevel: 0.95,
      sampleSize: n,
      estimate: pointMedian,
      lower: null,
      upper: null,
      bootstrapResamples: validatedResamples,
      bootstrapSeed,
      sufficientData: false,
      smallSampleWarning: true,
      note: 'At least 2 valid pairs are required for percentile bootstrap resampling.',
    };
  }

  const rng = createSeededRng(bootstrapSeed);
  const bootMedians = new Array<number>(validatedResamples);
  const sampleBuf = new Array<number>(n);

  for (let b = 0; b < validatedResamples; b++) {
    for (let i = 0; i < n; i++) {
      sampleBuf[i] = valid[Math.floor(rng() * n)];
    }
    sampleBuf.sort((a, bVal) => a - bVal);
    bootMedians[b] = sortedQuantile(sampleBuf, 0.5);
  }

  bootMedians.sort((a, b) => a - b);
  const lower = sortedQuantile(bootMedians, 0.025);
  const upper = sortedQuantile(bootMedians, 0.975);

  return {
    method: 'bootstrap_percentile',
    estimateName: 'median_diff',
    confidenceLevel: 0.95,
    sampleSize: n,
    estimate: pointMedian,
    lower,
    upper,
    bootstrapResamples: validatedResamples,
    bootstrapSeed,
    sufficientData: true,
    smallSampleWarning,
    note: smallSampleWarning
      ? `Exploratory small-sample percentile bootstrap (${validatedResamples} resamples, n=${n} < 10); empirical quantiles are discrete.`
      : `Deterministic percentile bootstrap (${validatedResamples} resamples, seed=${bootstrapSeed}).`,
  };
}

/**
 * Exact two-sided Wilcoxon signed-rank test on paired differences.
 *
 * Conventions:
 * - Zero differences (`|diff| <= tieTolerance`) are excluded prior to ranking, yielding `effectiveSampleSize = n_eff`.
 * - Tied absolute magnitudes (`||d_a| - |d_b|| <= min(tieTolerance, 1e-9)`) receive average midranks.
 * - For `n_eff <= 30`, computes the exact two-sided permutation/signed-rank p-value via integer-doubled
 *   subset-sum dynamic programming (`2 * midrank` is always exact integer even under ties!).
 * - Never rejects `n_eff < 10` as invalid; returns the exact p-value and flags small sample sizes transparently.
 */
export function computeWilcoxonSignedRankTest(
  diffs: number[],
  tieTolerance: number = MULTI_SEED_BATCH_LIMITS.tieTolerance
): StatisticalTestResult {
  const finite = diffs.filter((v) => typeof v === 'number' && Number.isFinite(v));
  const nonZero = finite.filter((d) => Math.abs(d) > tieTolerance);
  const zeroDifferencesExcluded = finite.length - nonZero.length;
  const nEff = nonZero.length;

  if (nEff === 0) {
    return {
      test: 'wilcoxon_signed_rank',
      alternative: 'two_sided',
      method: 'insufficient_data',
      totalPairs: finite.length,
      effectiveSampleSize: 0,
      zeroDifferencesExcluded,
      tiesPresent: false,
      statisticWPlus: null,
      statisticWMinus: null,
      statisticW: null,
      pValue: null,
      significantAtAlpha05: null,
      sufficientData: false,
      smallSampleWarning: true,
      syntheticSeedWarning: SYNTHETIC_SEED_WARNING,
      note: 'All paired differences lie within the zero-tie tolerance; Wilcoxon signed-rank effective sample size is 0.',
    };
  }

  const absTieTol = Math.min(tieTolerance, 1e-9);
  const ranked = nonZero
    .map((d) => ({ diff: d, abs: Math.abs(d) }))
    .sort((a, b) => a.abs - b.abs);

  const midranks = new Array<number>(nEff);
  const tieGroupSizes: number[] = [];
  let tiesPresent = false;
  let i = 0;

  while (i < nEff) {
    let j = i + 1;
    while (j < nEff && Math.abs(ranked[j].abs - ranked[i].abs) <= absTieTol) {
      j++;
    }
    const groupSize = j - i;
    if (groupSize > 1) tiesPresent = true;
    tieGroupSizes.push(groupSize);
    // Average of 1-based ranks (i+1) .. j = (i + 1 + j) / 2
    const avgRank = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) {
      midranks[k] = avgRank;
    }
    i = j;
  }

  let wPlus = 0;
  let wMinus = 0;
  for (let k = 0; k < nEff; k++) {
    if (ranked[k].diff > 0) wPlus += midranks[k];
    else wMinus += midranks[k];
  }
  const wStat = Math.min(wPlus, wMinus);
  const smallSampleWarning = nEff < 10;

  let pValue: number;
  let method: StatisticalTestResult['method'];

  if (nEff <= 30) {
    method = 'exact_signed_rank';
    const doubledRanks = midranks.map((r) => Math.round(r * 2));
    let totalDoubled = 0;
    for (const r2 of doubledRanks) totalDoubled += r2;

    const target = Math.round(wStat * 2);
    if (target * 2 === totalDoubled) {
      pValue = 1;
    } else {
      const dp = new Float64Array(totalDoubled + 1);
      dp[0] = 1;
      let runningMax = 0;
      for (const r2 of doubledRanks) {
        runningMax += r2;
        for (let s = runningMax; s >= r2; s--) {
          dp[s] += dp[s - r2];
        }
      }
      let tailCount = 0;
      for (let s = 0; s <= target; s++) {
        tailCount += dp[s];
      }
      pValue = Math.min(1, (2 * tailCount) / Math.pow(2, nEff));
    }
  } else {
    method = 'normal_approx_with_ties';
    const meanW = (nEff * (nEff + 1)) / 4;
    let tieCorrection = 0;
    for (const t of tieGroupSizes) {
      if (t > 1) tieCorrection += t * t * t - t;
    }
    const varW = (nEff * (nEff + 1) * (2 * nEff + 1)) / 24 - tieCorrection / 48;
    if (varW <= 0) {
      pValue = 1;
    } else {
      const sdW = Math.sqrt(varW);
      const z = Math.max(0, Math.abs(wStat - meanW) - 0.5) / sdW;
      pValue = Math.min(1, erfcApprox(z / Math.SQRT2));
    }
  }

  const powerNote =
    nEff < 6
      ? ` Effective sample size n_eff=${nEff} < 6 cannot attain p < 0.05 in a two-sided exact signed-rank test (minimum possible p = ${(2 / Math.pow(2, nEff)).toFixed(4)}).`
      : smallSampleWarning
        ? ` Small effective sample size (n_eff=${nEff} < 10); interpret significance cautiously.`
        : '';

  return {
    test: 'wilcoxon_signed_rank',
    alternative: 'two_sided',
    method,
    totalPairs: finite.length,
    effectiveSampleSize: nEff,
    zeroDifferencesExcluded,
    tiesPresent,
    statisticWPlus: wPlus,
    statisticWMinus: wMinus,
    statisticW: wStat,
    pValue,
    significantAtAlpha05: pValue < 0.05,
    sufficientData: true,
    smallSampleWarning,
    syntheticSeedWarning: SYNTHETIC_SEED_WARNING,
    note:
      `${method === 'exact_signed_rank' ? 'Exact two-sided' : 'Normal-approximated'} Wilcoxon signed-rank test (` +
      `n_eff=${nEff}, excluded zeros=${zeroDifferencesExcluded}, W+=${wPlus}, W-=${wMinus}).` +
      powerNote,
  };
}

/**
 * Computes paired aggregate statistics for a single metric across aligned baseline & optimized arrays.
 * Positive `diff` always means the optimized strategy performed better:
 * - higherIsBetter = false: `diff = baseline - optimized`
 * - higherIsBetter = true:  `diff = optimized - baseline`
 */
export function computePairedMetricSummary(options: {
  key: MultiSeedMetricSummary['key'];
  label: string;
  unit: string;
  higherIsBetter: boolean;
  baselineValues: (number | null)[];
  optimizedValues: (number | null)[];
  baseSeed: number;
  bootstrapResamples?: number;
  streamSalt?: number;
  isTradeOffMetric?: boolean;
  note?: string;
}): MultiSeedMetricSummary {
  const {
    key,
    label,
    unit,
    higherIsBetter,
    baselineValues,
    optimizedValues,
    baseSeed,
    bootstrapResamples = MULTI_SEED_BATCH_LIMITS.defaultBootstrapResamples,
    streamSalt = hashString32(String(key)),
    isTradeOffMetric,
    note,
  } = options;

  const pairCount = Math.max(baselineValues.length, optimizedValues.length);
  const validBaseline: number[] = [];
  const validOptimized: number[] = [];
  const diffs: number[] = [];
  const relativeImprovements: number[] = [];

  for (let i = 0; i < pairCount; i++) {
    const b = baselineValues[i];
    const o = optimizedValues[i];
    if (
      typeof b === 'number' &&
      Number.isFinite(b) &&
      typeof o === 'number' &&
      Number.isFinite(o)
    ) {
      validBaseline.push(b);
      validOptimized.push(o);
      const diff = higherIsBetter ? o - b : b - o;
      diffs.push(diff);
      if (b > 0) {
        relativeImprovements.push((diff / b) * 100);
      }
    }
  }

  const validPairCount = diffs.length;
  const excludedPairsCount = pairCount - validPairCount;
  const baselineStats = computeDistributionSummary(validBaseline);
  const optimizedStats = computeDistributionSummary(validOptimized);
  const diffStats = computeDistributionSummary(diffs);
  const outcomes = computePairedOutcomeCounts(diffs);
  const relSummary = computeDistributionSummary(relativeImprovements);
  const meanDiffCI95 = computeMeanPairedConfidenceInterval(diffs);
  const medianDiffCI95 = computeMedianBootstrapConfidenceInterval(
    diffs,
    baseSeed,
    bootstrapResamples,
    streamSalt
  );
  const wilcoxonTest = computeWilcoxonSignedRankTest(diffs);

  return {
    key,
    label,
    unit,
    higherIsBetter,
    signConvention: 'positive_means_optimized_better',
    pairCount,
    validPairCount,
    excludedPairsCount,
    baselineStats,
    optimizedStats,
    diffStats,
    meanDiff: diffStats.mean,
    medianDiff: diffStats.median,
    diffIqr: diffStats.iqr,
    outcomes,
    medianRelativeImprovementPct: relSummary.median,
    relativeImprovementEligibleCount: relativeImprovements.length,
    relativeImprovementExcludedCount: validPairCount - relativeImprovements.length,
    meanDiffCI95,
    medianDiffCI95,
    wilcoxonTest,
    insufficientData: validPairCount === 0,
    ...(isTradeOffMetric ? { isTradeOffMetric: true } : {}),
    ...(note ? { note } : {}),
  };
}

/**
 * Summarizes 2×2 paired containment contingency and strictly restricts
 * numeric `timeToContainmentMin` comparisons to pairs where BOTH strategies
 * achieved containment (non-null containment time). Never coerces `null` to 0 or duration*10.
 */
export function computeContainmentContingency(
  pairSummaries: MultiSeedPairSummary[],
  baseSeed: number,
  bootstrapResamples: number = MULTI_SEED_BATCH_LIMITS.defaultBootstrapResamples
): ContainmentContingencySummary {
  let bothContained = 0;
  let optimizedOnlyContained = 0;
  let baselineOnlyContained = 0;
  let neitherContained = 0;

  const commonBaselineTimes: number[] = [];
  const commonOptimizedTimes: number[] = [];

  for (const p of pairSummaries) {
    const bCont = p.baseline.contained;
    const oCont = p.optimized.contained;
    if (bCont && oCont) bothContained++;
    else if (!bCont && oCont) optimizedOnlyContained++;
    else if (bCont && !oCont) baselineOnlyContained++;
    else neitherContained++;

    if (
      bCont === true &&
      oCont === true &&
      p.baseline.timeToContainmentMin !== null &&
      Number.isFinite(p.baseline.timeToContainmentMin) &&
      p.optimized.timeToContainmentMin !== null &&
      Number.isFinite(p.optimized.timeToContainmentMin)
    ) {
      commonBaselineTimes.push(p.baseline.timeToContainmentMin);
      commonOptimizedTimes.push(p.optimized.timeToContainmentMin);
    }
  }

  const completedPairs = pairSummaries.length;
  const baselineContainedCount = bothContained + baselineOnlyContained;
  const optimizedContainedCount = bothContained + optimizedOnlyContained;

  const rawCommonMetric = computePairedMetricSummary({
    key: 'timeToContainmentMin',
    label: 'Time to Containment (Mutually Contained Pairs Only)',
    unit: 'min',
    higherIsBetter: false,
    baselineValues: commonBaselineTimes,
    optimizedValues: commonOptimizedTimes,
    baseSeed,
    bootstrapResamples,
    note:
      commonBaselineTimes.length === 0
        ? `Insufficient data: 0 of ${completedPairs} pairs achieved containment under both strategies; censored (null) runs are never coerced to 0 or max horizon.`
        : `Computed strictly over ${commonBaselineTimes.length} of ${completedPairs} pairs where both strategies achieved containment (conditioning on mutual containment; ${completedPairs - commonBaselineTimes.length} censored/unmatched pairs excluded).`,
  });

  // Preserve total pairCount & excludedPairsCount against total completed pairs
  const commonContainedTimeMetric: MultiSeedMetricSummary = {
    ...rawCommonMetric,
    pairCount: completedPairs,
    excludedPairsCount: completedPairs - commonBaselineTimes.length,
    insufficientData: commonBaselineTimes.length === 0,
  };

  return {
    completedPairs,
    bothContained,
    optimizedOnlyContained,
    baselineOnlyContained,
    neitherContained,
    baselineContainedCount,
    optimizedContainedCount,
    baselineContainmentRate: completedPairs > 0 ? baselineContainedCount / completedPairs : null,
    optimizedContainmentRate: completedPairs > 0 ? optimizedContainedCount / completedPairs : null,
    bothContainedRate: completedPairs > 0 ? bothContained / completedPairs : null,
    commonContainedTimeMetric,
  };
}

const AGGREGATED_PAIRED_METRICS: ReadonlyArray<{
  key: keyof MultiSeedPairStrategySnapshot;
  label: string;
  unit: string;
  higherIsBetter: boolean;
}> = [
  { key: 'totalBurnedAreaHa', label: 'Total Burned Area', unit: 'ha', higherIsBetter: false },
  { key: 'finalBurnedAreaHa', label: 'Final Burned Area', unit: 'ha', higherIsBetter: false },
  { key: 'totalWaterConsumed', label: 'Total Water Consumed', unit: 'units', higherIsBetter: false },
  { key: 'totalTravelDistanceKm', label: 'Total Travel Distance', unit: 'km', higherIsBetter: false },
  { key: 'successfulSuppressions', label: 'Successful Suppressions', unit: 'cells', higherIsBetter: true },
  { key: 'uncontainedActiveFires', label: 'Uncontained Active Fires', unit: 'cells', higherIsBetter: false },
];

const MULTIPLE_COMPARISONS_WARNING =
  'Multiple-comparisons caveat: p-values are unadjusted exact two-sided Wilcoxon tests computed per metric and preset. When evaluating multiple metrics across multiple terrain presets (e.g., 3 presets × 14 metrics), apply Holm-Bonferroni or FDR control before claiming family-wise statistical significance.';

const COORDINATION_PAIRED_METRICS: ReadonlyArray<{
  key: keyof MultiSeedPairStrategySnapshot;
  label: string;
  unit: string;
  higherIsBetter: boolean;
  isTradeOffMetric?: boolean;
  note?: string;
}> = [
  {
    key: 'resourceUtilizationPct',
    label: 'Resource Utilisation (Incl. Refills)',
    unit: '%',
    higherIsBetter: false,
    note: 'Bounded [0, 100]% of total available water/retardant capacity (initial fleet tanks plus cumulative base refills).',
  },
  {
    key: 'tankTurnoverRatio',
    label: 'Tank Turnover Ratio',
    unit: 'tanks',
    higherIsBetter: false,
    note: 'Cumulative water consumed divided by initial single-tank fleet capacity (exceeds 1.0× when units refill during long fires).',
  },
  { key: 'averageResponseTimeMin', label: 'Average Response Time', unit: 'min', higherIsBetter: false },
  { key: 'successfulSuppressionRatePct', label: 'Suppression Success Rate', unit: '%', higherIsBetter: true },
  { key: 'duplicateAssignments', label: 'Duplicate / Redundant Assignments', unit: 'events', higherIsBetter: false },
  { key: 'meanUnattendedThreats', label: 'Mean Unattended Threats', unit: 'cells/step', higherIsBetter: false },
  {
    key: 'agentWorkloadBalancePct',
    label: 'Agent Workload Balance (Jain, Trade-off)',
    unit: '%',
    higherIsBetter: true,
    isTradeOffMetric: true,
    note: 'Descriptive operational trade-off for heterogeneous fleets: lower Jain balance can reflect intentional concentration of high-capacity or fast aerial assets rather than poor coordination.',
  },
  { key: 'resourceAllocationEfficiency', label: 'Resource Allocation Efficiency', unit: 'cells/100u', higherIsBetter: true },
];

export function aggregateMultiSeedResults(options: {
  config: MultiSeedExperimentConfig;
  derivedSeeds: number[];
  pairSummaries: MultiSeedPairSummary[];
  runtimeMs?: number;
  createdAt?: string;
  id?: string;
}): MultiSeedExperimentRecord {
  const { config, derivedSeeds, pairSummaries } = options;
  const baseSeed = normalizeSeed(config.baseSeed);
  const bootstrapResamples = config.bootstrapResamples;

  const metricSummaries = AGGREGATED_PAIRED_METRICS.map((spec, idx) =>
    computePairedMetricSummary({
      key: spec.key,
      label: spec.label,
      unit: spec.unit,
      higherIsBetter: spec.higherIsBetter,
      baselineValues: pairSummaries.map((p) => p.baseline[spec.key] as number),
      optimizedValues: pairSummaries.map((p) => p.optimized[spec.key] as number),
      baseSeed,
      bootstrapResamples,
      streamSalt: idx + 1,
    })
  );

  const coordinationMetricSummaries = COORDINATION_PAIRED_METRICS.map((spec, idx) =>
    computePairedMetricSummary({
      key: spec.key,
      label: spec.label,
      unit: spec.unit,
      higherIsBetter: spec.higherIsBetter,
      baselineValues: pairSummaries.map((p) => {
        const val = p.baseline[spec.key];
        return typeof val === 'number' && Number.isFinite(val) ? val : null;
      }),
      optimizedValues: pairSummaries.map((p) => {
        const val = p.optimized[spec.key];
        return typeof val === 'number' && Number.isFinite(val) ? val : null;
      }),
      baseSeed,
      bootstrapResamples,
      streamSalt: 100 + idx,
      isTradeOffMetric: spec.isTradeOffMetric,
      note: spec.note,
    })
  );

  const containmentContingency = computeContainmentContingency(
    pairSummaries,
    baseSeed,
    bootstrapResamples
  );

  const overallVerdictCounts: Record<ExperimentComparisonSummary['overallVerdict'], number> = {
    optimized_better: 0,
    baseline_better: 0,
    mixed_tradeoffs: 0,
    equivalent: 0,
  };
  let allControlledConditionsVerified = pairSummaries.length > 0;
  for (const p of pairSummaries) {
    overallVerdictCounts[p.overallVerdict]++;
    if (!p.controlledConditionsVerified) allControlledConditionsVerified = false;
  }

  const createdAt = options.createdAt ?? new Date().toISOString();
  const id =
    options.id ??
    `MSEXP-${Date.now().toString(36).toUpperCase()}-${normalizeSeed(baseSeed).toString(36).toUpperCase()}-${pairSummaries.length}-${(++multiSeedIdCounter).toString(36).toUpperCase()}`;

  return {
    id,
    createdAt,
    runtimeMs: Math.max(0, options.runtimeMs ?? 0),
    dataOrigin: 'controlled_simulation',
    config,
    derivedSeeds: [...derivedSeeds],
    completedPairs: pairSummaries.length,
    allControlledConditionsVerified,
    pairSummaries,
    metricSummaries,
    coordinationMetricSummaries,
    containmentContingency,
    overallVerdictCounts,
    methodology: {
      seedDerivation:
        'Pair 0 uses normalizeSeed(baseSeed); pairs 1..N-1 deterministically mix normalizeSeed(baseSeed) with pair index via a 32-bit Murmur3 avalanche mixer and collision guard (zero Math.random()).',
      signConvention:
        'Positive paired difference always favors Optimized (Hungarian): baseline - optimized for lower-is-better metrics (burned area, water, distance, active fires, time); optimized - baseline for higher-is-better metrics (successful suppressions).',
      statisticalTests:
        'Reports paired mean and median differences, IQR, two-sided 95% paired Student-t CI for mean difference, deterministic seeded percentile bootstrap 95% CI for median difference, and exact two-sided Wilcoxon signed-rank test (excluding zero differences within 1e-6 and averaging tied ranks).',
      censoringPolicy:
        'Uncontained runs retain timeToContainmentMin = null. Containment outcomes are summarized via a 2×2 contingency breakdown, and numeric containment-time statistics are restricted strictly to pairs where both strategies achieved containment.',
      syntheticSeedWarning: SYNTHETIC_SEED_WARNING,
      multipleComparisonsWarning: MULTIPLE_COMPARISONS_WARNING,
      limitations: [
        ...OPTIMIZATION_METHODOLOGY_SPEC.limitations,
        SYNTHETIC_SEED_WARNING,
        MULTIPLE_COMPARISONS_WARNING,
        'Time-to-containment averages condition on mutual containment and are biased toward simpler fires when uncontained pairs occur.',
      ],
    },
  };
}
