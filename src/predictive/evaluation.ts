import { createSeededRng } from '../engine/random.ts';
import {
  RISK_CLASSES,
  type Cal01BinaryTargetMetrics,
  type Cal01ClassMetric,
  type Cal01EvaluationSummary,
  type ClassMetric,
  type DatasetClassification,
  type EvaluationWarning,
  type ModelEvaluationMetrics,
  type PreparedRecord,
  type RiskClass,
} from './types.ts';

/**
 * Performs a seeded stratified train/test split so minority risk classes remain
 * represented proportionally in both training and held-out test sets.
 */
export function stratifiedTrainTestSplit(
  records: PreparedRecord[],
  testSplitRatio: number,
  seed: number
): { train: PreparedRecord[]; test: PreparedRecord[] } {
  const usable = records.filter(
    (r) => r.status !== 'rejected' && !r.isDuplicate && r.labelIndex !== null
  );
  const ratio = Math.max(0.1, Math.min(0.4, testSplitRatio));
  const rng = createSeededRng(seed);

  const buckets: PreparedRecord[][] = [[], [], [], []];
  for (const rec of usable) {
    if (rec.labelIndex !== null) {
      buckets[rec.labelIndex].push(rec);
    }
  }

  const train: PreparedRecord[] = [];
  const test: PreparedRecord[] = [];

  for (const bucket of buckets) {
    if (bucket.length === 0) continue;
    // Fisher-Yates shuffle with deterministic seed
    const arr = bucket.slice();
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }

    if (arr.length === 1) {
      train.push(arr[0]);
      continue;
    }

    const testCount = Math.max(1, Math.min(arr.length - 1, Math.round(arr.length * ratio)));
    for (let i = 0; i < arr.length; i++) {
      if (i < testCount) test.push(arr[i]);
      else train.push(arr[i]);
    }
  }

  return { train, test };
}

function roundPct(value: number): number {
  return Math.round(value * 1000) / 1000;
}

/**
 * Derives non-blocking evaluation reliability warnings from existing evaluation
 * counts and dataset classification. Works both during training and as a fallback
 * for legacy persisted models that predate Stage E3.4 metadata.
 */
export function buildEvaluationWarnings(params: {
  testCount: number;
  perClass: ClassMetric[];
  datasetClassification?: DatasetClassification;
}): {
  evaluatedClassCount: number;
  missingTestClasses: RiskClass[];
  warnings: EvaluationWarning[];
} {
  const { testCount, perClass, datasetClassification } = params;
  const present = perClass.filter((c) => c.support > 0);
  const missingTestClasses = perClass.filter((c) => c.support === 0).map((c) => c.riskClass);
  const lowSupport = present.filter((c) => c.support < 3);
  const evaluatedClassCount = present.length;
  const warnings: EvaluationWarning[] = [];

  if (testCount < 30) {
    warnings.push({
      code: 'small_test_set',
      severity: 'warning',
      title: 'Small Held-Out Test Set',
      message: `Evaluated on only ${testCount} held-out test record${testCount === 1 ? '' : 's'} (recommended ≥ 30). Accuracy and macro metrics have high variance and can shift sharply from a few rows.`,
    });
  }

  if (lowSupport.length > 0) {
    const details = lowSupport.map((c) => `${c.riskClass} (${c.support})`).join(', ');
    warnings.push({
      code: 'low_class_support',
      severity: 'warning',
      title: 'Low Per-Class Test Support (< 3 Records)',
      message: `Classes with fewer than 3 test records: ${details}. Per-class precision, recall, and F1 are unstable at this sample count.`,
    });
  }

  if (missingTestClasses.length > 0) {
    warnings.push({
      code: 'missing_test_classes',
      severity: 'warning',
      title: 'Missing Test Classes Excluded From Macro Averages',
      message: `Absent from held-out test partition (0 test records): ${missingTestClasses.join(', ')}. Macro Precision, Macro Recall, and Macro F1 are computed across ${evaluatedClassCount} of 4 classes only and do not represent all four risk classes.`,
    });
  }

  if (datasetClassification === 'synthetic_template_demo') {
    warnings.push({
      code: 'synthetic_dataset',
      severity: 'warning',
      title: 'Synthetic / Template Dataset',
      message:
        'Evaluation ran on synthetic or template-derived records. Strong accuracy or Macro-F1 reflects synthetic pattern separability under a row-level split and does not establish real-world wildfire predictive validity.',
    });
  } else if (datasetClassification === 'blackout_cal01_calibration') {
    warnings.push({
      code: 'missing_test_classes',
      severity: 'info',
      title: 'CAL01 Single-Scenario Calibration (6 Causal Features)',
      message:
        'Trained strictly on BLACKOUT CAL01 unburned burnable cells using 6 causal weather and B3 fire-front features. Terrain, vegetation, moisture, and history inputs are unavailable in BLACKOUT. CRITICAL is reserved for active burning cells.',
    });
  } else if (!datasetClassification || datasetClassification === 'unknown') {
    warnings.push({
      code: 'unknown_dataset_source',
      severity: 'warning',
      title: 'Unknown Dataset Provenance',
      message:
        'Dataset origin could not be established (classified as unknown). Do not assume these records represent verified real-world wildfire observations.',
    });
  }

  return {
    evaluatedClassCount,
    missingTestClasses,
    warnings,
  };
}

/**
 * Evaluates discrete 4-class predictions against ground-truth labels on the
 * held-out test set. Returns exact confusion matrix, accuracy, precision, recall, F1,
 * and non-blocking reliability metadata/warnings.
 */
export function evaluatePredictions(
  yTrue: number[],
  yPred: number[],
  trainCount: number,
  testSplitRatio: number,
  options?: { datasetClassification?: DatasetClassification }
): ModelEvaluationMetrics {
  const n = yTrue.length;
  const cm: number[][] = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];

  let correct = 0;
  for (let i = 0; i < n; i++) {
    const t = yTrue[i];
    const p = yPred[i];
    if (t >= 0 && t < 4 && p >= 0 && p < 4) {
      cm[t][p]++;
      if (t === p) correct++;
    }
  }

  const perClass: ClassMetric[] = RISK_CLASSES.map((riskClass, c) => {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    let support = 0;
    for (let k = 0; k < 4; k++) {
      support += cm[c][k];
      if (k !== c) {
        fn += cm[c][k];
        fp += cm[k][c];
      }
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    return {
      riskClass,
      precision: roundPct(precision),
      recall: roundPct(recall),
      f1: roundPct(f1),
      support,
    };
  });

  // Macro averages computed across classes that have support in the test set
  const present = perClass.filter((c) => c.support > 0);
  const denom = Math.max(1, present.length);
  const macroPrecision = present.reduce((acc, c) => acc + c.precision, 0) / denom;
  const macroRecall = present.reduce((acc, c) => acc + c.recall, 0) / denom;
  const macroF1 = present.reduce((acc, c) => acc + c.f1, 0) / denom;

  const meta = buildEvaluationWarnings({
    testCount: n,
    perClass,
    datasetClassification: options?.datasetClassification,
  });

  return {
    accuracy: n > 0 ? roundPct(correct / n) : 0,
    macroPrecision: roundPct(macroPrecision),
    macroRecall: roundPct(macroRecall),
    macroF1: roundPct(macroF1),
    perClass,
    confusionMatrix: cm,
    trainCount,
    testCount: n,
    testSplitRatio,
    validationMethod: 'row_level_random_stratified',
    evaluatedClassCount: meta.evaluatedClassCount,
    missingTestClasses: meta.missingTestClasses,
    datasetClassification: options?.datasetClassification,
    warnings: meta.warnings,
  };
}

const LOG_LOSS_EPS = 1e-6;

export function computeBinaryBrierScore(yTrue: number[], probs: number[]): number {
  const n = yTrue.length;
  if (n === 0) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.max(0, Math.min(1, probs[i]));
    sum += (p - yTrue[i]) ** 2;
  }
  return roundPct(sum / n);
}

export function computeBinaryLogLoss(yTrue: number[], probs: number[]): number {
  const n = yTrue.length;
  if (n === 0) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.max(LOG_LOSS_EPS, Math.min(1 - LOG_LOSS_EPS, probs[i]));
    sum += yTrue[i] === 1 ? -Math.log(p) : -Math.log(1 - p);
  }
  return roundPct(sum / n);
}

/**
 * Computes exact trapezoidal/step Average Precision (PR-AUC) for binary labels.
 * Returns 0 when there are no positive examples.
 */
export function computePrAuc(yTrue: number[], scores: number[]): number {
  const n = yTrue.length;
  let totalPos = 0;
  for (let i = 0; i < n; i++) {
    if (yTrue[i] === 1) totalPos++;
  }
  if (totalPos === 0 || n === 0) return 0;

  const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => scores[b] - scores[a]);
  let tp = 0;
  let fp = 0;
  let prevRecall = 0;
  let area = 0;

  for (let k = 0; k < n; ) {
    const s = scores[order[k]];
    while (k < n && scores[order[k]] === s) {
      if (yTrue[order[k]] === 1) tp++;
      else fp++;
      k++;
    }
    const recall = tp / totalPos;
    const precision = tp / Math.max(1, tp + fp);
    area += (recall - prevRecall) * precision;
    prevRecall = recall;
  }
  return roundPct(area);
}

function computeBinaryTargetStats(
  yTrue: number[],
  yPred: number[],
  scores: number[]
): Cal01BinaryTargetMetrics {
  const n = yTrue.length;
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let pos = 0;
  for (let i = 0; i < n; i++) {
    if (yTrue[i] === 1) pos++;
    if (yTrue[i] === 1 && yPred[i] === 1) tp++;
    else if (yTrue[i] === 0 && yPred[i] === 1) fp++;
    else if (yTrue[i] === 1 && yPred[i] === 0) fn++;
  }
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  return {
    sampleCount: n,
    positiveCount: pos,
    prAuc: computePrAuc(yTrue, scores),
    brierScore: computeBinaryBrierScore(yTrue, scores),
    logLoss: computeBinaryLogLoss(yTrue, scores),
    precision: roundPct(precision),
    recall: roundPct(recall),
    f1: roundPct(f1),
  };
}

/**
 * Evaluates 3-class CAL01 predictions (LOW=0, MODERATE=1, HIGH=2; CRITICAL=3 omitted)
 * including confusion matrix, macro-F1 across present trained classes, HIGH one-vs-rest
 * PR-AUC/Brier/log-loss, multiclass Brier/log-loss, and near-front hard-negative metrics.
 */
export function computeCal01EvaluationSummary(params: {
  yTrue: number[];
  yPred: number[];
  probs: Array<[number, number, number, number]> | null; // null when model does not emit probabilities
  highScores?: number[]; // optional continuous ranking scores when probs is null
  anySpreadScores?: number[];
  distancesM: number[];
  nearFrontThresholdM?: number;
}): Cal01EvaluationSummary {
  const { yTrue, yPred, probs, distancesM } = params;
  const thresholdM = params.nearFrontThresholdM ?? 600;
  const n = yTrue.length;

  const cm: number[][] = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];
  let correct = 0;
  let lowCount = 0;
  const yHighTrue: number[] = [];
  const yHighPred: number[] = [];
  const yHighScore: number[] = [];

  for (let i = 0; i < n; i++) {
    const t = yTrue[i];
    const p = yPred[i];
    if (t >= 0 && t < 4 && p >= 0 && p < 4) {
      cm[t][p]++;
      if (t === p) correct++;
    }
    if (t === 0) lowCount++;
    yHighTrue.push(t === 2 ? 1 : 0);
    yHighPred.push(p === 2 ? 1 : 0);
    if (probs) {
      yHighScore.push(probs[i][2]);
    } else if (params.highScores) {
      yHighScore.push(params.highScores[i]);
    } else {
      yHighScore.push(p === 2 ? 1 : 0);
    }
  }

  const perClass: Cal01ClassMetric[] = RISK_CLASSES.map((riskClass, c) => {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    let support = 0;
    for (let k = 0; k < 4; k++) {
      support += cm[c][k];
      if (k !== c) {
        fn += cm[c][k];
        fp += cm[k][c];
      }
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return {
      riskClass,
      precision: roundPct(precision),
      recall: roundPct(recall),
      f1: roundPct(f1),
      support,
    };
  });

  // Compute macro metrics over the 3 trained classes that have support in the evaluation set
  const present = perClass.filter((c) => c.support > 0 && c.riskClass !== 'CRITICAL');
  const denom = Math.max(1, present.length);
  const macroPrecision = present.reduce((a, c) => a + c.precision, 0) / denom;
  const macroRecall = present.reduce((a, c) => a + c.recall, 0) / denom;
  const macroF1 = present.reduce((a, c) => a + c.f1, 0) / denom;

  const highBinary = computeBinaryTargetStats(yHighTrue, yHighPred, yHighScore);

  let multiclassBrierScore: number | null = null;
  let multiclassLogLoss: number | null = null;
  if (probs && n > 0) {
    let brierSum = 0;
    let llSum = 0;
    for (let i = 0; i < n; i++) {
      const t = yTrue[i];
      for (let c = 0; c < 3; c++) {
        const p = Math.max(0, Math.min(1, probs[i][c]));
        const target = c === t ? 1 : 0;
        brierSum += (p - target) ** 2;
      }
      const pt = Math.max(LOG_LOSS_EPS, Math.min(1 - LOG_LOSS_EPS, probs[i][t] ?? 0));
      llSum += -Math.log(pt);
    }
    multiclassBrierScore = roundPct(brierSum / n);
    multiclassLogLoss = roundPct(llSum / n);
  }

  // Near-front hard-negative subset (strictly causal distanceToFireM <= thresholdM)
  const nfTrue: number[] = [];
  const nfPred: number[] = [];
  const nfHighTrue: number[] = [];
  const nfHighPred: number[] = [];
  const nfHighScore: number[] = [];
  const nfAnyTrue: number[] = [];
  const nfAnyPred: number[] = [];
  const nfAnyScore: number[] = [];
  let nfCorrect = 0;
  let nfHardNeg = 0;
  let nfPosAny = 0;
  let nfPosHigh = 0;

  for (let i = 0; i < n; i++) {
    if (distancesM[i] > thresholdM) continue;
    const t = yTrue[i];
    const p = yPred[i];
    nfTrue.push(t);
    nfPred.push(p);
    if (t === p) nfCorrect++;
    if (t === 0) nfHardNeg++;
    if (t >= 1) nfPosAny++;
    if (t === 2) nfPosHigh++;

    nfHighTrue.push(t === 2 ? 1 : 0);
    nfHighPred.push(p === 2 ? 1 : 0);
    nfHighScore.push(yHighScore[i]);

    nfAnyTrue.push(t >= 1 ? 1 : 0);
    nfAnyPred.push(p >= 1 ? 1 : 0);
    if (probs) {
      nfAnyScore.push(Math.max(0, Math.min(1, probs[i][1] + probs[i][2])));
    } else if (params.anySpreadScores) {
      nfAnyScore.push(params.anySpreadScores[i]);
    } else {
      nfAnyScore.push(p >= 1 ? 1 : 0);
    }
  }

  const nfStatsHigh = computeBinaryTargetStats(nfHighTrue, nfHighPred, nfHighScore);
  const nfStatsAny = computeBinaryTargetStats(nfAnyTrue, nfAnyPred, nfAnyScore);

  const nfCm = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < nfTrue.length; i++) {
    if (nfTrue[i] >= 0 && nfTrue[i] < 3 && nfPred[i] >= 0 && nfPred[i] < 3) {
      nfCm[nfTrue[i]][nfPred[i]]++;
    }
  }
  let nfF1Sum = 0;
  let nfClassPresent = 0;
  for (let c = 0; c < 3; c++) {
    const tp = nfCm[c][c];
    let sup = 0;
    let fp = 0;
    let fn = 0;
    for (let k = 0; k < 3; k++) {
      sup += nfCm[c][k];
      if (k !== c) {
        fn += nfCm[c][k];
        fp += nfCm[k][c];
      }
    }
    if (sup > 0) {
      nfClassPresent++;
      const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
      const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
      nfF1Sum += prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    }
  }

  return {
    sampleCount: n,
    accuracy: n > 0 ? roundPct(correct / n) : 0,
    majorityBaselineAccuracy: n > 0 ? roundPct(lowCount / n) : 0,
    macroPrecision: roundPct(macroPrecision),
    macroRecall: roundPct(macroRecall),
    macroF1: roundPct(macroF1),
    evaluatedClassCount: present.length,
    perClass,
    confusionMatrix: cm,
    highBinary,
    multiclassBrierScore,
    multiclassLogLoss,
    nearFront: {
      distanceThresholdM: thresholdM,
      sampleCount: nfTrue.length,
      positiveAnyCount: nfPosAny,
      positiveHighCount: nfPosHigh,
      hardNegativeCount: nfHardNeg,
      accuracy: nfTrue.length > 0 ? roundPct(nfCorrect / nfTrue.length) : 0,
      macroF1: nfClassPresent > 0 ? roundPct(nfF1Sum / nfClassPresent) : 0,
      highPrAuc: nfStatsHigh.prAuc,
      highBrierScore: nfStatsHigh.brierScore,
      highF1: nfStatsHigh.f1,
      anySpreadPrAuc: nfStatsAny.prAuc,
      anySpreadBrierScore: nfStatsAny.brierScore,
      anySpreadF1: nfStatsAny.f1,
    },
  };
}
