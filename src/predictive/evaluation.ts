import { createSeededRng } from '../engine/random.ts';
import {
  RISK_CLASSES,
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
