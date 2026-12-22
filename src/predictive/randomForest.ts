import { createSeededRng } from '../engine/random.ts';
import { evaluatePredictions, stratifiedTrainTestSplit } from './evaluation.ts';
import { computeFeatureStatsFromRaw } from './preprocessing.ts';
import {
  ENGINEERED_FEATURE_NAMES,
  FEATURE_META,
  type DecisionTreeNode,
  type FeatureImportanceEntry,
  type FeatureName,
  type FeatureNormalizationStat,
  type FeatureVector,
  type PreparedRecord,
  type RandomForestConfig,
  type TrainedRandomForestModel,
} from './types.ts';

export const DEFAULT_RF_CONFIG: RandomForestConfig = {
  numTrees: 25,
  maxDepth: 7,
  minSamplesSplit: 4,
  maxFeatures: 3, // ~ floor(sqrt(11))
  testSplitRatio: 0.25,
  seed: 202612,
};

function classCountsOf(y: number[], indices: number[]): [number, number, number, number] {
  const counts: [number, number, number, number] = [0, 0, 0, 0];
  for (const idx of indices) {
    const c = y[idx];
    if (c >= 0 && c < 4) counts[c]++;
  }
  return counts;
}

function giniFromCounts(counts: [number, number, number, number], total: number): number {
  if (total <= 0) return 0;
  let sumSq = 0;
  for (let c = 0; c < 4; c++) {
    const p = counts[c] / total;
    sumSq += p * p;
  }
  return 1 - sumSq;
}

function makeLeaf(counts: [number, number, number, number]): DecisionTreeNode {
  const total = Math.max(1, counts[0] + counts[1] + counts[2] + counts[3]);
  const probs: [number, number, number, number] = [
    counts[0] / total,
    counts[1] / total,
    counts[2] / total,
    counts[3] / total,
  ];
  let best = 0;
  for (let c = 1; c < 4; c++) {
    if (counts[c] > counts[best]) best = c;
  }
  return { type: 'leaf', classCounts: counts, probs, predictedIndex: best };
}

function sampleFeatures(totalFeatures: number, maxFeatures: number, rng: () => number): number[] {
  const k = Math.max(1, Math.min(totalFeatures, maxFeatures));
  const arr = Array.from({ length: totalFeatures }, (_, i) => i);
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr.slice(0, k);
}

function weightedCountsOf(
  y: number[],
  indices: number[],
  sampleWeights?: number[]
): { counts: [number, number, number, number]; wCounts: [number, number, number, number]; wTotal: number } {
  const counts: [number, number, number, number] = [0, 0, 0, 0];
  const wCounts: [number, number, number, number] = [0, 0, 0, 0];
  let wTotal = 0;
  for (const idx of indices) {
    const c = y[idx];
    const w = sampleWeights ? sampleWeights[idx] : 1;
    if (c >= 0 && c < 4) {
      counts[c]++;
      wCounts[c] += w;
      wTotal += w;
    }
  }
  return { counts, wCounts, wTotal };
}

function buildTree(
  X: number[][],
  y: number[],
  indices: number[],
  depth: number,
  config: RandomForestConfig,
  rng: () => number,
  importanceAccum: number[],
  sampleWeights?: number[]
): DecisionTreeNode {
  const { counts, wCounts, wTotal } = weightedCountsOf(y, indices, sampleWeights);
  const total = indices.length;
  const parentGini = giniFromCounts(wCounts, wTotal);

  if (
    depth >= config.maxDepth ||
    total < config.minSamplesSplit ||
    parentGini <= 1e-6
  ) {
    // Store empirical (unweighted) class probabilities in leaves so Brier/log-loss remain honest
    return makeLeaf(counts);
  }

  const numFeatures = X[0].length;
  const featIndices = sampleFeatures(numFeatures, config.maxFeatures, rng);

  let bestGain = 0;
  let bestFeat = -1;
  let bestThreshold = 0;
  let bestLeft: number[] = [];
  let bestRight: number[] = [];

  for (const fi of featIndices) {
    // Sort unique candidate thresholds (subsample up to 16 quantiles for speed)
    const vals = indices.map((i) => X[i][fi]).sort((a, b) => a - b);
    const minV = vals[0];
    const maxV = vals[vals.length - 1];
    if (maxV - minV <= 1e-6) continue;

    const candidates: number[] = [];
    const step = Math.max(1, Math.floor(vals.length / 16));
    let lastVal = NaN;
    for (let k = 0; k < vals.length - 1; k += step) {
      const mid = (vals[k] + vals[Math.min(vals.length - 1, k + step)]) * 0.5;
      if (mid !== lastVal) {
        candidates.push(mid);
        lastVal = mid;
      }
    }

    for (const threshold of candidates) {
      const leftW: [number, number, number, number] = [0, 0, 0, 0];
      const rightW: [number, number, number, number] = [0, 0, 0, 0];
      let wLeft = 0;
      let wRight = 0;

      for (const idx of indices) {
        const c = y[idx];
        const w = sampleWeights ? sampleWeights[idx] : 1;
        if (X[idx][fi] <= threshold) {
          leftW[c] += w;
          wLeft += w;
        } else {
          rightW[c] += w;
          wRight += w;
        }
      }

      if (wLeft <= 0 || wRight <= 0) continue;

      const weightedGini =
        (wLeft / wTotal) * giniFromCounts(leftW, wLeft) +
        (wRight / wTotal) * giniFromCounts(rightW, wRight);
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = fi;
        bestThreshold = threshold;
      }
    }
  }

  if (bestFeat === -1 || bestGain <= 1e-6) {
    return makeLeaf(counts);
  }

  bestLeft = [];
  bestRight = [];
  for (const idx of indices) {
    if (X[idx][bestFeat] <= bestThreshold) bestLeft.push(idx);
    else bestRight.push(idx);
  }

  if (bestLeft.length === 0 || bestRight.length === 0) {
    return makeLeaf(counts);
  }

  // Accumulate weighted impurity decrease for MDI feature importance
  importanceAccum[bestFeat] += bestGain * wTotal;

  return {
    type: 'split',
    featureIndex: bestFeat,
    threshold: Math.round(bestThreshold * 10000) / 10000,
    left: buildTree(X, y, bestLeft, depth + 1, config, rng, importanceAccum, sampleWeights),
    right: buildTree(X, y, bestRight, depth + 1, config, rng, importanceAccum, sampleWeights),
  };
}

export function predictSingleTree(
  node: DecisionTreeNode,
  vector: number[]
): [number, number, number, number] {
  let curr = node;
  while (curr.type === 'split') {
    curr = vector[curr.featureIndex] <= curr.threshold ? curr.left : curr.right;
  }
  return curr.probs;
}

export function predictForestProbs(
  trees: DecisionTreeNode[],
  vector: number[]
): [number, number, number, number] {
  const sum: [number, number, number, number] = [0, 0, 0, 0];
  const m = Math.max(1, trees.length);
  for (const tree of trees) {
    const p = predictSingleTree(tree, vector);
    sum[0] += p[0];
    sum[1] += p[1];
    sum[2] += p[2];
    sum[3] += p[3];
  }
  return [sum[0] / m, sum[1] / m, sum[2] / m, sum[3] / m];
}

export function argMax4(probs: [number, number, number, number]): number {
  let best = 0;
  for (let i = 1; i < 4; i++) {
    if (probs[i] > probs[best]) best = i;
  }
  return best;
}

/**
 * Imputes missing/non-finite values using the saved training median and z-score normalizes
 * a feature record using the training-partition statistics saved inside a trained model.
 */
export function vectorToNormalizedArray(
  fv: Partial<Record<FeatureName, number | null | undefined>>,
  featureNames: FeatureName[],
  statsMap: Record<FeatureName, FeatureNormalizationStat>
): number[] {
  return featureNames.map((feat) => {
    const s = statsMap[feat];
    const raw = fv[feat];
    const value =
      typeof raw === 'number' && Number.isFinite(raw)
        ? raw
        : s && typeof s.median === 'number' && Number.isFinite(s.median)
          ? s.median
          : s && typeof s.mean === 'number' && Number.isFinite(s.mean)
            ? s.mean
            : 0;
    if (!s || !Number.isFinite(s.std) || s.std <= 1e-6) return 0;
    return (value - s.mean) / s.std;
  });
}

/**
 * Computes inverse-frequency balanced per-sample weights strictly from the supplied training labels.
 * Weight of class c = total / (numPresentClasses * count_c), softly damped when power < 1.
 */
export function computeTrainingFoldClassWeights(
  yTrain: number[],
  power = 1.0
): number[] {
  const counts: [number, number, number, number] = [0, 0, 0, 0];
  for (const c of yTrain) {
    if (c >= 0 && c < 4) counts[c]++;
  }
  const present = counts.filter((n) => n > 0).length;
  const total = yTrain.length;
  if (present <= 1 || total === 0) return yTrain.map(() => 1);

  const rawWeights: [number, number, number, number] = [1, 1, 1, 1];
  for (let c = 0; c < 4; c++) {
    if (counts[c] > 0) {
      rawWeights[c] = (total / (present * counts[c])) ** power;
    }
  }
  // Normalize mean sample weight to 1.0 for clean impurity scaling
  let wSum = 0;
  const weights = yTrain.map((c) => {
    const w = rawWeights[c] ?? 1;
    wSum += w;
    return w;
  });
  const scale = wSum > 0 ? total / wSum : 1;
  return weights.map((w) => w * scale);
}

/**
 * Fits Random Forest decision trees on pre-split, training-normalized matrices.
 * Shared between the standard 11-feature trainer and CAL01 LOCO / temporal CV.
 */
export function fitRandomForestTrees(options: {
  XTrain: number[][];
  yTrain: number[];
  featureNames: FeatureName[];
  config: RandomForestConfig;
  classWeighting?: 'none' | 'inverse_frequency_balanced';
}): { trees: DecisionTreeNode[]; featureImportances: FeatureImportanceEntry[] } {
  const { XTrain, yTrain, featureNames, config } = options;
  const sampleWeights =
    options.classWeighting === 'inverse_frequency_balanced'
      ? computeTrainingFoldClassWeights(yTrain, 1.0)
      : undefined;

  const importanceAccum = new Array<number>(featureNames.length).fill(0);
  const trees: DecisionTreeNode[] = [];
  const rng = createSeededRng(config.seed);

  for (let t = 0; t < config.numTrees; t++) {
    const bootIndices = new Array<number>(XTrain.length);
    for (let i = 0; i < XTrain.length; i++) {
      bootIndices[i] = Math.floor(rng() * XTrain.length);
    }
    const tree = buildTree(XTrain, yTrain, bootIndices, 0, config, rng, importanceAccum, sampleWeights);
    trees.push(tree);
  }

  const impTotal = importanceAccum.reduce((acc, v) => acc + v, 0);
  const featureImportances: FeatureImportanceEntry[] = featureNames
    .map((feature, idx) => ({
      feature,
      label: FEATURE_META[feature].label,
      importancePct: impTotal > 0 ? Math.round((importanceAccum[idx] / impTotal) * 1000) / 10 : 0,
    }))
    .sort((a, b) => b.importancePct - a.importancePct);

  return { trees, featureImportances };
}

/**
 * Trains a complete JSON-serializable Random Forest Classifier on preprocessed records:
 * 1. Splits records into stratified train/test partitions first.
 * 2. Computes missing-value medians and z-score mean/std strictly on the training split.
 * 3. Applies those training-derived statistics to both train and test partitions.
 * 4. Evaluates strictly on the held-out test partition and persists training stats on the model.
 */
export function trainRandomForestModel(options: {
  records: PreparedRecord[];
  /** @deprecated Ignored for leakage prevention; statistics are always fit strictly on the training split. */
  featureStatsMap?: Record<FeatureName, FeatureNormalizationStat>;
  datasetSourceName: string;
  datasetClassification: 'user_uploaded' | 'synthetic_template_demo' | 'blackout_cal01_calibration' | 'unknown';
  featureNames?: ReadonlyArray<FeatureName>;
  config?: Partial<RandomForestConfig>;
}): TrainedRandomForestModel {
  const featureNames: FeatureName[] = options.featureNames
    ? [...options.featureNames]
    : [...ENGINEERED_FEATURE_NAMES];
  const cfg: RandomForestConfig = {
    numTrees: Math.max(5, Math.min(80, Math.round(options.config?.numTrees ?? DEFAULT_RF_CONFIG.numTrees))),
    maxDepth: Math.max(2, Math.min(14, Math.round(options.config?.maxDepth ?? DEFAULT_RF_CONFIG.maxDepth))),
    minSamplesSplit: Math.max(2, Math.min(20, Math.round(options.config?.minSamplesSplit ?? DEFAULT_RF_CONFIG.minSamplesSplit))),
    maxFeatures: Math.max(1, Math.min(featureNames.length, Math.round(options.config?.maxFeatures ?? DEFAULT_RF_CONFIG.maxFeatures))),
    testSplitRatio: Math.max(0.1, Math.min(0.4, options.config?.testSplitRatio ?? DEFAULT_RF_CONFIG.testSplitRatio)),
    seed: Math.floor(Math.abs(options.config?.seed ?? DEFAULT_RF_CONFIG.seed)) || 202612,
  };

  const { train, test } = stratifiedTrainTestSplit(options.records, cfg.testSplitRatio, cfg.seed);
  if (train.length < 10 || test.length < 4) {
    throw new Error(
      `Insufficient unique labelled records for a train/test split (got ${train.length} train / ${test.length} test). Provide at least 20 unique valid labelled rows.`
    );
  }

  const getRawFeatures = (r: PreparedRecord): Partial<Record<FeatureName, number | null | undefined>> =>
    r.rawFeatures ?? r.features;

  // Fit imputation medians and normalization mean/std strictly on the training partition
  const trainStatsMap = computeFeatureStatsFromRaw(train.map(getRawFeatures), featureNames);

  const XTrain = train.map((r) => vectorToNormalizedArray(getRawFeatures(r), featureNames, trainStatsMap));
  const yTrain = train.map((r) => r.labelIndex ?? 0);
  const XTest = test.map((r) => vectorToNormalizedArray(getRawFeatures(r), featureNames, trainStatsMap));
  const yTest = test.map((r) => r.labelIndex ?? 0);

  const { trees, featureImportances } = fitRandomForestTrees({
    XTrain,
    yTrain,
    featureNames,
    config: cfg,
    classWeighting: 'none',
  });

  // Evaluate strictly on held-out test set
  const yPred = XTest.map((vec) => argMax4(predictForestProbs(trees, vec)));
  const evaluation = evaluatePredictions(yTest, yPred, train.length, cfg.testSplitRatio, {
    datasetClassification: options.datasetClassification,
  });

  return {
    id: `RF-${Date.now().toString(36).toUpperCase()}`,
    name: `Random Forest (${cfg.numTrees} trees · depth ${cfg.maxDepth})`,
    algorithm: 'random_forest_classifier',
    trainedAt: new Date().toISOString(),
    datasetSourceName: options.datasetSourceName,
    datasetClassification: options.datasetClassification,
    config: cfg,
    featureNames,
    featureSchemaVersion: featureNames.length === 6 ? 'blackout_cal01_6_v1' : 'fireline_11_v1',
    classWeighting: 'none',
    normalizationStats: trainStatsMap,
    preprocessingScope: 'train_only',
    trees,
    evaluation,
    featureImportances,
  };
}
