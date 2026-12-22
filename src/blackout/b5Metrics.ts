import type { CellForecastEstimate } from './b4Types.ts';
import type {
  B5BaselineDescriptor,
  B5BaselineId,
  B5BinaryForecastMetrics,
  B5BrierDecomposition,
  B5CalibrationDiagnostics,
  B5CalibrationScenario,
  B5EvaluationTargetKey,
  B5MetricDelta,
  B5ProbabilityInvariantCheck,
  B5ReliabilityBin,
  B5StratifiedMetricBundle,
  B5TemporalCausalityAudit,
  B5UncertaintyErrorCorrelation,
  B5UncertaintySliceMetrics,
} from './b5Types.ts';

export const B5_EVALUATION_VERSION = 'b5_eval_contracts_v1';
export const B5_ALLOWED_TRUTH_SCENARIO: B5CalibrationScenario = 'CAL01';
const LOG_LOSS_EPS = 1e-6;

export const B5_BASELINE_DESCRIPTORS: Record<B5BaselineId, B5BaselineDescriptor> = {
  persistence: {
    id: 'persistence',
    name: 'Persistence Baseline',
    description:
      'Static causal baseline holding B3 reconstructed current fire state constant with zero forward spread (P(new_30m)=0, P(new_60m)=0, cumulative affected unchanged).',
    usesSensorFusion: true,
    usesPhysicsPropagation: false,
    usesCal01Calibration: false,
    causalOnly: true,
  },
  physics_only: {
    id: 'physics_only',
    name: 'Physics-Only Propagation Baseline',
    description:
      'Uncalibrated causal anisotropic forward fire-spread propagation driven by FIRELINE atmospheric mechanics and cutoff weather without CAL01 logistic post-calibration.',
    usesSensorFusion: true,
    usesPhysicsPropagation: true,
    usesCal01Calibration: false,
    causalOnly: true,
  },
  full_b4: {
    id: 'full_b4',
    name: 'Full Stage B4 Calibrated Forecast',
    description:
      'Complete causal B1–B4 pipeline combining reliability-aware sensor fusion, B3 hidden state reconstruction, anisotropic cohort physics propagation, CAL01 logistic calibration, and empirical burnout survival.',
    usesSensorFusion: true,
    usesPhysicsPropagation: true,
    usesCal01Calibration: true,
    causalOnly: true,
  },
};

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

/**
 * Enforces strict CAL01-only ground-truth evaluation.
 * Throws immediately if any truth-based metric or calibration path attempts
 * to evaluate BLIND01, BLIND02, or any non-CAL01 scenario.
 */
export function assertCal01OnlyValidation(scenarioId: string): B5CalibrationScenario {
  if (scenarioId !== B5_ALLOWED_TRUTH_SCENARIO) {
    throw new Error(
      `Stage B5 isolation violation: ground-truth evaluation/calibration is strictly restricted to "${B5_ALLOWED_TRUTH_SCENARIO}", received "${scenarioId}".`
    );
  }
  return B5_ALLOWED_TRUTH_SCENARIO;
}

/**
 * Verifies strict temporal causality (available_step <= cutoff_step) on an audit record.
 * Throws immediately if any future leakage is detected.
 */
export function assertTemporalCausality(audit: B5TemporalCausalityAudit): void {
  if (audit.enforcedRule !== 'available_step <= cutoff_step') {
    throw new Error(
      `Stage B5 temporal causality violation: unexpected rule "${String(audit.enforcedRule)}".`
    );
  }
  if (!audit.verifiedNoLeakage) {
    throw new Error(
      `Stage B5 temporal causality violation: leakage flag detected for (${audit.scenarioId}, cutoff_step=${audit.cutoffStep}).`
    );
  }
  if (
    audit.maxIncludedAvailableStep !== null &&
    audit.maxIncludedAvailableStep > audit.cutoffStep
  ) {
    throw new Error(
      `Stage B5 temporal causality violation: maxIncludedAvailableStep (${audit.maxIncludedAvailableStep}) exceeds cutoffStep (${audit.cutoffStep}) for ${audit.scenarioId}.`
    );
  }
}

/**
 * Computes reliability bins, Murphy's 3-component Brier decomposition
 * (reliability, resolution, uncertainty), ECE, MCE, and linear calibration slope/intercept.
 */
export function computeB5CalibrationDiagnostics(
  probs: readonly number[],
  labels: readonly number[],
  numBins = 10
): B5CalibrationDiagnostics {
  const n = probs.length;
  if (n !== labels.length) {
    throw new Error(
      `computeB5CalibrationDiagnostics length mismatch: probs=${n}, labels=${labels.length}.`
    );
  }

  const binCount = Math.max(2, Math.floor(numBins));
  const acc = Array.from({ length: binCount }, (_, idx) => ({
    binIndex: idx,
    lower: round4(idx / binCount),
    upper: round4((idx + 1) / binCount),
    count: 0,
    sumPred: 0,
    sumLabel: 0,
  }));

  if (n === 0) {
    return {
      expectedCalibrationError: 0,
      maxCalibrationError: 0,
      brierDecomposition: {
        brierScore: 0,
        reliability: 0,
        resolution: 0,
        uncertainty: 0,
      },
      calibrationSlope: 0,
      calibrationIntercept: 0,
      reliabilityBins: acc.map((b) => ({
        binIndex: b.binIndex,
        lower: b.lower,
        upper: b.upper,
        count: 0,
        fraction: 0,
        meanPredicted: 0,
        empiricalRate: 0,
        absGap: 0,
        signedGap: 0,
      })),
    };
  }

  let sumP = 0;
  let sumY = 0;
  let brierSum = 0;

  for (let i = 0; i < n; i++) {
    const p = clamp(probs[i], 0, 1);
    const y = labels[i] > 0 ? 1 : 0;
    sumP += p;
    sumY += y;
    const diff = p - y;
    brierSum += diff * diff;

    const bi = Math.min(binCount - 1, Math.floor(clamp(p, 0, 0.999999) * binCount));
    acc[bi].count++;
    acc[bi].sumPred += p;
    acc[bi].sumLabel += y;
  }

  const meanP = sumP / n;
  const baseRate = sumY / n;
  const uncertainty = baseRate * (1 - baseRate);

  let ece = 0;
  let mce = 0;
  let reliability = 0;
  let resolution = 0;

  const reliabilityBins: B5ReliabilityBin[] = acc.map((b) => {
    if (b.count === 0) {
      return {
        binIndex: b.binIndex,
        lower: b.lower,
        upper: b.upper,
        count: 0,
        fraction: 0,
        meanPredicted: 0,
        empiricalRate: 0,
        absGap: 0,
        signedGap: 0,
      };
    }
    const frac = b.count / n;
    const binPred = b.sumPred / b.count;
    const binEmp = b.sumLabel / b.count;
    const signedGap = binPred - binEmp;
    const absGap = Math.abs(signedGap);

    ece += frac * absGap;
    if (absGap > mce) mce = absGap;
    reliability += frac * (binPred - binEmp) * (binPred - binEmp);
    resolution += frac * (binEmp - baseRate) * (binEmp - baseRate);

    return {
      binIndex: b.binIndex,
      lower: b.lower,
      upper: b.upper,
      count: b.count,
      fraction: round4(frac),
      meanPredicted: round4(binPred),
      empiricalRate: round4(binEmp),
      absGap: round4(absGap),
      signedGap: round4(signedGap),
    };
  });

  // Linear calibration slope & intercept: y ≈ intercept + slope * p
  let covPY = 0;
  let varP = 0;
  for (let i = 0; i < n; i++) {
    const dp = clamp(probs[i], 0, 1) - meanP;
    const dy = (labels[i] > 0 ? 1 : 0) - baseRate;
    covPY += dp * dy;
    varP += dp * dp;
  }
  const calibrationSlope = varP > 1e-12 ? covPY / varP : 0;
  const calibrationIntercept = baseRate - calibrationSlope * meanP;

  const brierDecomposition: B5BrierDecomposition = {
    brierScore: round4(brierSum / n),
    reliability: round4(reliability),
    resolution: round4(resolution),
    uncertainty: round4(uncertainty),
  };

  return {
    expectedCalibrationError: round4(ece),
    maxCalibrationError: round4(mce),
    brierDecomposition,
    calibrationSlope: round4(calibrationSlope),
    calibrationIntercept: round4(calibrationIntercept),
    reliabilityBins,
  };
}

/**
 * Computes comprehensive binary probabilistic forecast metrics.
 */
export function computeB5BinaryMetrics(
  probs: readonly number[],
  labels: readonly number[],
  threshold = 0.5,
  numBins = 10
): B5BinaryForecastMetrics {
  const n = probs.length;
  if (n !== labels.length) {
    throw new Error(
      `computeB5BinaryMetrics length mismatch: probs=${n}, labels=${labels.length}.`
    );
  }

  if (n === 0) {
    return {
      sampleCount: 0,
      positiveCount: 0,
      predictedPositiveCount: 0,
      threshold,
      baseRate: 0,
      meanPredictedProbability: 0,
      calibrationBias: 0,
      tp: 0,
      fp: 0,
      tn: 0,
      fn: 0,
      brierScore: 0,
      brierSkillScore: 0,
      logLoss: 0,
      precision: 0,
      recall: 0,
      specificity: 0,
      accuracy: 0,
      f1Score: 0,
      iou: 0,
      sharpness: 0,
      expectedCalibrationError: 0,
      maxCalibrationError: 0,
    };
  }

  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let posCount = 0;
  let predPosCount = 0;
  let sumP = 0;
  let brier = 0;
  let logLoss = 0;

  for (let i = 0; i < n; i++) {
    const pRaw = clamp(probs[i], 0, 1);
    const pSafe = clamp(pRaw, LOG_LOSS_EPS, 1 - LOG_LOSS_EPS);
    const y = labels[i] > 0 ? 1 : 0;
    const pred = pRaw >= threshold ? 1 : 0;

    if (y === 1) posCount++;
    if (pred === 1) predPosCount++;

    if (pred === 1 && y === 1) tp++;
    else if (pred === 1 && y === 0) fp++;
    else if (pred === 0 && y === 0) tn++;
    else fn++;

    sumP += pRaw;
    const d = pRaw - y;
    brier += d * d;
    logLoss += -(y * Math.log(pSafe) + (1 - y) * Math.log(1 - pSafe));
  }

  const meanP = sumP / n;
  const baseRate = posCount / n;
  let sharpnessSum = 0;
  for (let i = 0; i < n; i++) {
    const dp = clamp(probs[i], 0, 1) - meanP;
    sharpnessSum += dp * dp;
  }

  const brierScore = brier / n;
  const climBrier = baseRate * (1 - baseRate);
  const brierSkillScore = climBrier > 1e-12 ? 1 - brierScore / climBrier : 0;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const accuracy = (tp + tn) / n;
  const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const iou = tp + fp + fn > 0 ? tp / (tp + fp + fn) : 0;

  const cal = computeB5CalibrationDiagnostics(probs, labels, numBins);

  return {
    sampleCount: n,
    positiveCount: posCount,
    predictedPositiveCount: predPosCount,
    threshold: round4(threshold),
    baseRate: round4(baseRate),
    meanPredictedProbability: round4(meanP),
    calibrationBias: round4(meanP - baseRate),
    tp,
    fp,
    tn,
    fn,
    brierScore: round4(brierScore),
    brierSkillScore: round4(brierSkillScore),
    logLoss: round4(logLoss / n),
    precision: round4(precision),
    recall: round4(recall),
    specificity: round4(specificity),
    accuracy: round4(accuracy),
    f1Score: round4(f1Score),
    iou: round4(iou),
    sharpness: round4(sharpnessSum / n),
    expectedCalibrationError: cal.expectedCalibrationError,
    maxCalibrationError: cal.maxCalibrationError,
  };
}

/**
 * Computes stratified metrics across overall, directly observed, and spatially inferred cells
 * along with full calibration diagnostics.
 */
export function computeB5StratifiedMetrics(
  probs: readonly number[],
  labels: readonly number[],
  observedMask: readonly number[],
  threshold = 0.5,
  numBins = 10
): B5StratifiedMetricBundle {
  if (probs.length !== labels.length || probs.length !== observedMask.length) {
    throw new Error(
      `computeB5StratifiedMetrics length mismatch: probs=${probs.length}, labels=${labels.length}, observedMask=${observedMask.length}.`
    );
  }

  const obsProbs: number[] = [];
  const obsLabels: number[] = [];
  const infProbs: number[] = [];
  const infLabels: number[] = [];

  for (let i = 0; i < probs.length; i++) {
    if (observedMask[i] > 0) {
      obsProbs.push(probs[i]);
      obsLabels.push(labels[i]);
    } else {
      infProbs.push(probs[i]);
      infLabels.push(labels[i]);
    }
  }

  return {
    overall: computeB5BinaryMetrics(probs, labels, threshold, numBins),
    directlyObserved: computeB5BinaryMetrics(obsProbs, obsLabels, threshold, numBins),
    spatiallyInferred: computeB5BinaryMetrics(infProbs, infLabels, threshold, numBins),
    calibration: computeB5CalibrationDiagnostics(probs, labels, numBins),
  };
}

/**
 * Computes candidate-minus-reference metric deltas for baseline and robustness comparisons.
 */
export function computeB5MetricDelta(
  candidate: B5BinaryForecastMetrics,
  reference: B5BinaryForecastMetrics
): B5MetricDelta {
  const brierDelta = round4(candidate.brierScore - reference.brierScore);
  const logLossDelta = round4(candidate.logLoss - reference.logLoss);
  const f1Delta = round4(candidate.f1Score - reference.f1Score);
  const iouDelta = round4(candidate.iou - reference.iou);
  const eceDelta = round4(
    candidate.expectedCalibrationError - reference.expectedCalibrationError
  );
  const brierSkillDelta = round4(candidate.brierSkillScore - reference.brierSkillScore);

  return {
    brierDelta,
    logLossDelta,
    f1Delta,
    iouDelta,
    eceDelta,
    brierSkillDelta,
    improvedBrier: brierDelta < 0,
    improvedLogLoss: logLossDelta < 0,
    improvedF1: f1Delta > 0,
  };
}

function pearsonCorrelation(xs: readonly number[], ys: readonly number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= n;
  my /= n;

  let cov = 0;
  let vx = 0;
  let vy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    cov += dx * dy;
    vx += dx * dx;
    vy += dy * dy;
  }
  const denom = Math.sqrt(vx * vy);
  return denom > 1e-12 ? clamp(cov / denom, -1, 1) : 0;
}

function averageRanks(values: readonly number[]): number[] {
  const n = values.length;
  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => values[a] - values[b]);
  const ranks = new Array<number>(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && values[order[j + 1]] === values[order[i]]) j++;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[order[k]] = avgRank;
    i = j + 1;
  }
  return ranks;
}

/**
 * Evaluates whether predicted cell uncertainty meaningfully aligns with actual forecast errors.
 * Computes Pearson & Spearman correlations between uncertainty and |p - y| plus quartile error slices.
 */
export function computeUncertaintyErrorAnalysis(
  target: B5EvaluationTargetKey,
  uncertainties: readonly number[],
  probs: readonly number[],
  labels: readonly number[],
  threshold = 0.5
): B5UncertaintyErrorCorrelation {
  const n = uncertainties.length;
  if (n !== probs.length || n !== labels.length) {
    throw new Error(
      `computeUncertaintyErrorAnalysis length mismatch: unc=${n}, probs=${probs.length}, labels=${labels.length}.`
    );
  }

  if (n === 0) {
    return {
      target,
      sampleCount: 0,
      pearsonUncertaintyVsAbsError: 0,
      spearmanUncertaintyVsAbsError: 0,
      lowUncertaintyQuartileError: 0,
      highUncertaintyQuartileError: 0,
      uncertaintyDiscriminatesErrors: false,
      quartiles: [],
    };
  }

  const absErrors = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    const p = clamp(probs[i], 0, 1);
    const y = labels[i] > 0 ? 1 : 0;
    absErrors[i] = Math.abs(p - y);
  }

  const pearson = pearsonCorrelation(uncertainties, absErrors);
  const spearman = pearsonCorrelation(averageRanks(uncertainties), averageRanks(absErrors));

  // Deterministic sort by uncertainty (tie-break by cell index) into 4 quartiles
  const sortedIdx = Array.from({ length: n }, (_, i) => i).sort((a, b) => {
    const d = uncertainties[a] - uncertainties[b];
    return d !== 0 ? d : a - b;
  });

  const quartiles: B5UncertaintySliceMetrics[] = [];
  const names = ['Q1_lowest_uncertainty', 'Q2_low_mid', 'Q3_mid_high', 'Q4_highest_uncertainty'];
  let totalMisclass = 0;

  for (let q = 0; q < 4; q++) {
    const start = Math.floor((q * n) / 4);
    const end = Math.floor(((q + 1) * n) / 4);
    const count = end - start;
    if (count === 0) {
      quartiles.push({
        sliceName: names[q],
        cellCount: 0,
        meanUncertainty: 0,
        meanConfidence: 1,
        meanAbsError: 0,
        brierScore: 0,
        errorRate: 0,
        meanPredictedProbability: 0,
        empiricalRate: 0,
        expectedCalibrationError: 0,
      });
      continue;
    }

    let uSum = 0;
    let aeSum = 0;
    let brierSum = 0;
    let misclass = 0;
    const qProbs = new Array<number>(count);
    const qLabels = new Array<number>(count);
    let pSum = 0;
    let ySum = 0;

    for (let k = start; k < end; k++) {
      const idx = sortedIdx[k];
      const u = clamp(uncertainties[idx], 0, 1);
      const p = clamp(probs[idx], 0, 1);
      const y = labels[idx] > 0 ? 1 : 0;
      qProbs[k - start] = p;
      qLabels[k - start] = y;
      uSum += u;
      pSum += p;
      ySum += y;
      aeSum += Math.abs(p - y);
      brierSum += (p - y) * (p - y);
      if ((p >= threshold ? 1 : 0) !== y) {
        misclass++;
        totalMisclass++;
      }
    }
    const meanU = uSum / count;
    const qCal = computeB5CalibrationDiagnostics(qProbs, qLabels, 10);
    quartiles.push({
      sliceName: names[q],
      cellCount: count,
      meanUncertainty: round4(meanU),
      meanConfidence: round4(clamp(1 - meanU, 0, 1)),
      meanAbsError: round4(aeSum / count),
      brierScore: round4(brierSum / count),
      errorRate: round4(misclass / count),
      meanPredictedProbability: round4(pSum / count),
      empiricalRate: round4(ySum / count),
      expectedCalibrationError: qCal.expectedCalibrationError,
    });
  }

  const lowErr = quartiles[0]?.meanAbsError ?? 0;
  const highErr = quartiles[3]?.meanAbsError ?? 0;
  const overallErrorRate = round4(totalMisclass / n);
  const highConfCellCount = quartiles[0]?.cellCount ?? 0;
  const highConfErrorRate = quartiles[0]?.errorRate ?? 0;
  const highConfMeanAbsError = quartiles[0]?.meanAbsError ?? 0;
  const highConfidenceDisproportionatelyWrong =
    highConfCellCount > 0 && highConfErrorRate > overallErrorRate + 1e-4;

  return {
    target,
    sampleCount: n,
    pearsonUncertaintyVsAbsError: round4(pearson),
    spearmanUncertaintyVsAbsError: round4(spearman),
    lowUncertaintyQuartileError: lowErr,
    highUncertaintyQuartileError: highErr,
    uncertaintyDiscriminatesErrors: highErr > lowErr && spearman > 0,
    overallErrorRate,
    highConfidenceCellCount: highConfCellCount,
    highConfidenceErrorRate: highConfErrorRate,
    highConfidenceMeanAbsError: highConfMeanAbsError,
    highConfidenceDisproportionatelyWrong,
    quartiles,
  };
}

/**
 * Verifies all Stage B4/B5 probability bounds, monotonicity, and structural invariants
 * across a forecast cell array.
 */
export function verifyForecastProbabilityInvariants(
  cells: readonly CellForecastEstimate[]
): B5ProbabilityInvariantCheck {
  let boundsPreserved = true;
  let monotonicNewAffectedPreserved = true;
  let alreadyAffectedCapPreserved = true;
  let burningWithinAffectedPreserved = true;
  let horizonUncertaintyMonotonicPreserved = true;
  let violationCount = 0;
  const eps = 1e-3;

  for (let i = 0; i < cells.length; i++) {
    const c = cells[i];
    const probs = [
      c.currentBurningProbability,
      c.currentAffectedProbability,
      c.burningProbability30m,
      c.burningProbability60m,
      c.newlyAffectedProbability30m,
      c.newlyAffectedProbability60m,
      c.expectedAffectedProbability30m,
      c.expectedAffectedProbability60m,
      c.uncertainty30m,
      c.uncertainty60m,
      c.confidence30m,
      c.confidence60m,
    ];
    for (const v of probs) {
      if (!Number.isFinite(v) || v < -1e-6 || v > 1 + 1e-6) {
        boundsPreserved = false;
        violationCount++;
      }
    }
    if (c.newlyAffectedProbability30m > c.newlyAffectedProbability60m + 1e-6) {
      monotonicNewAffectedPreserved = false;
      violationCount++;
    }
    if (c.newlyAffectedProbability60m > 1 - c.currentAffectedProbability + eps) {
      alreadyAffectedCapPreserved = false;
      violationCount++;
    }
    if (
      c.burningProbability30m > c.expectedAffectedProbability30m + 1e-6 ||
      c.burningProbability60m > c.expectedAffectedProbability60m + 1e-6
    ) {
      burningWithinAffectedPreserved = false;
      violationCount++;
    }
    if (c.uncertainty60m < c.uncertainty30m - 1e-6) {
      horizonUncertaintyMonotonicPreserved = false;
      violationCount++;
    }
  }

  return {
    totalCellsChecked: cells.length,
    boundsPreserved,
    monotonicNewAffectedPreserved,
    alreadyAffectedCapPreserved,
    burningWithinAffectedPreserved,
    horizonUncertaintyMonotonicPreserved,
    allInvariantsPreserved:
      boundsPreserved &&
      monotonicNewAffectedPreserved &&
      alreadyAffectedCapPreserved &&
      burningWithinAffectedPreserved &&
      horizonUncertaintyMonotonicPreserved,
    violationCount,
  };
}
