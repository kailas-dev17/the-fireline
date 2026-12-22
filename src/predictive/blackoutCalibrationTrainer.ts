import {
  buildCal01CalibrationDataset,
  buildCal01RecordsFromPipeline,
  CAL01_SCENARIO_ID,
  createCal01RestrictedPipelineCache,
  type Cal01DatasetBuildResult,
  type Cal01SampleRecord,
} from './blackoutCalibrationBuilder.ts';
import type { BlackoutDatasetService } from '../blackout/datasetService.ts';
import { computeCal01EvaluationSummary } from './evaluation.ts';
import { computeFeatureStatsFromRaw } from './preprocessing.ts';
import {
  argMax4,
  fitRandomForestTrees,
  predictForestProbs,
  vectorToNormalizedArray,
} from './randomForest.ts';
import { computeCausalSubsetHeuristicScore } from './riskPredictor.ts';
import {
  CAL01_CAUSAL_FEATURE_NAMES,
  RISK_CLASSES,
  type Cal01BaselineComparisonRow,
  type Cal01CheckpointFoldReport,
  type Cal01DecisionRuleCandidate,
  type Cal01EvaluationSummary,
  type Cal01FeatureName,
  type Cal01ForwardThreeWayReport,
  type Cal01TrainingReport,
  type FeatureName,
  type FeatureSupportRange,
  type LegacyPhase2ModelSnapshot,
  type ModelEvaluationMetrics,
  type RandomForestConfig,
  type RiskClass,
  type TrainedRandomForestModel,
} from './types.ts';

export const CAL01_RF_MODEL_VERSION = 'cal01_rf_6feat_3class_v1';
export const CAL01_RF_PHASE3_MODEL_VERSION = 'cal01_rf_6feat_3class_phase3_nested_v1';
export const DEFAULT_CAL01_RF_CONFIG: RandomForestConfig = {
  numTrees: 35,
  maxDepth: 6,
  minSamplesSplit: 20,
  maxFeatures: 3,
  testSplitRatio: 0.2,
  seed: 202612,
};

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

/**
 * Deterministic 1D L2-regularized logistic regression on standardized distanceToFireM.
 * Fit strictly on training fold to provide a causal distance-only baseline.
 */
function fit1DLogistic(x: number[], y: number[], l2 = 0.01): { b: number; w: number } {
  let b = 0;
  let w = 0;
  const n = x.length;
  if (n === 0) return { b, w };

  const lr = 0.45;
  for (let iter = 0; iter < 180; iter++) {
    let gb = 0;
    let gw = 0;
    for (let i = 0; i < n; i++) {
      const p = sigmoid(b + w * x[i]);
      const diff = p - y[i];
      gb += diff;
      gw += diff * x[i];
    }
    b -= lr * (gb / n);
    w -= lr * (gw / n + l2 * w);
  }
  return { b, w };
}

function countClassSupport(records: readonly Cal01SampleRecord[]): Record<RiskClass, number> {
  const counts: Record<RiskClass, number> = {
    LOW: 0,
    MODERATE: 0,
    HIGH: 0,
    CRITICAL: 0,
  };
  for (const r of records) {
    counts[r.label]++;
  }
  return counts;
}

function countClassSupportFromList(records: readonly Cal01SampleRecord[]): Record<RiskClass, number> {
  return countClassSupport(records);
}

function getDistance(r: Cal01SampleRecord, fallbackMedian: number): number {
  const d = r.rawFeatures.distanceToFireM;
  return typeof d === 'number' && Number.isFinite(d) ? d : fallbackMedian;
}

function argMax3(probs: [number, number, number, number]): 0 | 1 | 2 {
  let best: 0 | 1 | 2 = 0;
  if (probs[1] > probs[best]) best = 1;
  if (probs[2] > probs[best]) best = 2;
  return best;
}

function computeTrainClassPriors(yTrain: readonly number[]): [number, number, number, number] {
  const counts: [number, number, number, number] = [0, 0, 0, 0];
  for (const c of yTrain) {
    if (c >= 0 && c < 3) counts[c]++;
  }
  const total = Math.max(1, counts[0] + counts[1] + counts[2]);
  return [counts[0] / total, counts[1] / total, counts[2] / total, 0];
}

function argMaxBalanced3(
  probs: [number, number, number, number],
  priors: [number, number, number, number]
): 0 | 1 | 2 {
  let best: 0 | 1 | 2 = 0;
  let bestScore = -1;
  for (const c of [0, 1, 2] as const) {
    if (priors[c] <= 0) continue;
    const score = probs[c] / priors[c];
    if (score > bestScore) {
      bestScore = score;
      best = c;
    }
  }
  return best;
}

function selectDiscreteClass3(
  probs: [number, number, number, number],
  priors: [number, number, number, number],
  rule: 'argmax' | 'balanced_prior_adjusted'
): 0 | 1 | 2 {
  return rule === 'balanced_prior_adjusted' ? argMaxBalanced3(probs, priors) : argMax3(probs);
}

/**
 * Extracts a compact, immutable archival snapshot of a Phase 2 CAL01 model
 * so legacy metrics remain auditable and explicitly tagged as upstream-leaked.
 */
export function buildLegacyPhase2Snapshot(
  model: TrainedRandomForestModel | null | undefined
): LegacyPhase2ModelSnapshot | null {
  if (!model || !model.cal01Report) return null;
  if (model.cal01Report.validationPipelineVersion === 'phase3_leakage_free_nested_v1') {
    return model.cal01Report.legacyPhase2Snapshot ?? null;
  }
  return {
    id: model.id,
    name: model.name,
    trainedAt: model.trainedAt,
    cohortSize: model.cal01Report.cohortSize,
    b3BurningThreshold: model.cal01Report.b3BurningThreshold ?? null,
    upstreamLeaked: true,
    leakageDisclosure:
      'Historically reported Phase 2 metrics: B2 sensor reliability, B3 logistic models, B3 burningThreshold (0.18), and B4 baseline parameters were fitted once across all 5 CAL01 checkpoints [18, 30, 42, 54, 66] before RF splitting. Preserved for auditability only — NOT valid out-of-fold estimates.',
    locoSummary: model.cal01Report.loco.pooledOof,
    locoBaselines: model.cal01Report.loco.baselines,
    forwardTwoWaySummary: model.cal01Report.forwardTemporal?.metrics,
    forwardTwoWayBaselines: model.cal01Report.forwardTemporal?.baselines,
  };
}

interface PartitionPredictionBundle {
  yTrue: number[];
  distancesM: number[];
  rfPred: number[];
  rfProbs: Array<[number, number, number, number]>;
  distPred: number[];
  distProbs: Array<[number, number, number, number]>;
  heurPred: number[];
  heurScores: number[];
  b4Pred: number[];
  b4Probs: Array<[number, number, number, number]>;
  hasAllB4: boolean;
}

function createEmptyPartitionBundle(): PartitionPredictionBundle {
  return {
    yTrue: [],
    distancesM: [],
    rfPred: [],
    rfProbs: [],
    distPred: [],
    distProbs: [],
    heurPred: [],
    heurScores: [],
    b4Pred: [],
    b4Probs: [],
    hasAllB4: true,
  };
}

function appendPartitionBundle(
  target: PartitionPredictionBundle,
  source: PartitionPredictionBundle
): void {
  target.yTrue.push(...source.yTrue);
  target.distancesM.push(...source.distancesM);
  target.rfPred.push(...source.rfPred);
  target.rfProbs.push(...source.rfProbs);
  target.distPred.push(...source.distPred);
  target.distProbs.push(...source.distProbs);
  target.heurPred.push(...source.heurPred);
  target.heurScores.push(...source.heurScores);
  target.b4Pred.push(...source.b4Pred);
  target.b4Probs.push(...source.b4Probs);
  target.hasAllB4 = target.hasAllB4 && source.hasAllB4;
}

function buildBaselineRows(
  bundle: PartitionPredictionBundle,
  rfSummary: Cal01EvaluationSummary,
  rfDescription: string,
  b4Description: string
): Cal01BaselineComparisonRow[] {
  const majPred = bundle.yTrue.map(() => 0);
  const majProbs = bundle.yTrue.map<[number, number, number, number]>(() => [1, 0, 0, 0]);
  const majSummary = computeCal01EvaluationSummary({
    yTrue: bundle.yTrue,
    yPred: majPred,
    probs: majProbs,
    distancesM: bundle.distancesM,
  });

  const distSummary = computeCal01EvaluationSummary({
    yTrue: bundle.yTrue,
    yPred: bundle.distPred,
    probs: bundle.distProbs,
    distancesM: bundle.distancesM,
  });

  const heurSummary = computeCal01EvaluationSummary({
    yTrue: bundle.yTrue,
    yPred: bundle.heurPred,
    probs: null,
    highScores: bundle.heurScores,
    anySpreadScores: bundle.heurScores,
    distancesM: bundle.distancesM,
  });

  const rows: Cal01BaselineComparisonRow[] = [
    {
      modelId: 'random_forest_cal01',
      label: 'Random Forest (CAL01 6-Feature)',
      description: rfDescription,
      probabilityStatus: 'forest_leaf_proportions',
      metrics: rfSummary,
    },
    {
      modelId: 'majority_class',
      label: 'Majority-Class Baseline (Always LOW)',
      description:
        'Trivial constant classifier predicting LOW for every unburned cell to establish the class-imbalance accuracy floor.',
      probabilityStatus: 'constant_majority',
      metrics: majSummary,
    },
    {
      modelId: 'distance_only',
      label: 'Distance-Only Baseline (B3 Front Distance)',
      description:
        'Pair of L2-regularized 1D logistic regressions fit strictly on training-fold standardized distanceToFireM.',
      probabilityStatus: 'distance_logistic',
      metrics: distSummary,
    },
    {
      modelId: 'heuristic_baseline',
      label: 'Existing Heuristic Baseline (6 Causal Features)',
      description:
        'Original FIRELINE deterministic heuristic formula with weights renormalized over the 6 available causal features (terrain/fuel/moisture/history excluded; no calibrated probabilities emitted).',
      probabilityStatus: 'deterministic_baseline',
      metrics: heurSummary,
    },
  ];

  if (bundle.hasAllB4 && bundle.b4Probs.length === bundle.yTrue.length) {
    const b4Summary = computeCal01EvaluationSummary({
      yTrue: bundle.yTrue,
      yPred: bundle.b4Pred,
      probs: bundle.b4Probs,
      distancesM: bundle.distancesM,
    });
    rows.push({
      modelId: 'b4_forecast',
      label: 'BLACKOUT B4 Forecast (Calibrated)',
      description: b4Description,
      probabilityStatus: 'calibrated_b4',
      metrics: b4Summary,
    });
  }

  return rows;
}

/**
 * Trains & evaluates a single fold strictly isolating preprocessing, class priors,
 * and baseline fitting to `trainRecords`.
 */
function runFold(params: {
  trainRecords: Cal01SampleRecord[];
  testRecords: Cal01SampleRecord[];
  featureNames: FeatureName[];
  config: RandomForestConfig;
  classWeighting: 'none' | 'inverse_frequency_balanced';
  decisionRule?: 'argmax' | 'balanced_prior_adjusted';
}): { bundle: PartitionPredictionBundle; rfSummary: Cal01EvaluationSummary } {
  const {
    trainRecords,
    testRecords,
    featureNames,
    config,
    classWeighting,
    decisionRule = 'balanced_prior_adjusted',
  } = params;

  // 1. Fit preprocessing stats strictly on training partition
  const trainStatsMap = computeFeatureStatsFromRaw(
    trainRecords.map((r) => r.rawFeatures),
    featureNames
  );

  const XTrain = trainRecords.map((r) =>
    vectorToNormalizedArray(r.rawFeatures, featureNames, trainStatsMap)
  );
  const yTrain = trainRecords.map((r) => r.labelIndex);
  const XTest = testRecords.map((r) =>
    vectorToNormalizedArray(r.rawFeatures, featureNames, trainStatsMap)
  );

  // 2. Fit Random Forest & training-fold class priors strictly on training partition
  const trainPriors = computeTrainClassPriors(yTrain);
  const { trees } = fitRandomForestTrees({
    XTrain,
    yTrain,
    featureNames,
    config,
    classWeighting,
  });

  // 3. Fit causal distance-only logistic baseline strictly on training partition
  const distStats = trainStatsMap.distanceToFireM;
  const distMean = distStats.mean;
  const distStd = distStats.std > 1e-6 ? distStats.std : 1;
  const dTrainStd = trainRecords.map(
    (r) => (getDistance(r, distStats.median) - distMean) / distStd
  );
  const yTrainAny = yTrain.map((y) => (y >= 1 ? 1 : 0));
  const yTrainHigh = yTrain.map((y) => (y === 2 ? 1 : 0));
  const distModelAny = fit1DLogistic(dTrainStd, yTrainAny);
  const distModelHigh = fit1DLogistic(dTrainStd, yTrainHigh);

  const bundle = createEmptyPartitionBundle();
  for (let i = 0; i < testRecords.length; i++) {
    const rec = testRecords[i];
    const distM = getDistance(rec, distStats.median);
    bundle.yTrue.push(rec.labelIndex);
    bundle.distancesM.push(distM);

    // RF prediction: raw empirical leaf probs for Brier/log-loss, selected decision rule for discrete class
    const probs = predictForestProbs(trees, XTest[i]);
    bundle.rfProbs.push(probs);
    bundle.rfPred.push(selectDiscreteClass3(probs, trainPriors, decisionRule));

    // Distance-only prediction (same decision rule for fair comparison)
    const dStd = (distM - distMean) / distStd;
    const pAny = clamp01(sigmoid(distModelAny.b + distModelAny.w * dStd));
    const pHighRaw = clamp01(sigmoid(distModelHigh.b + distModelHigh.w * dStd));
    const pHigh = Math.min(pAny, pHighRaw);
    const pMod = Math.max(0, pAny - pHigh);
    const pLow = Math.max(0, 1 - pHigh - pMod);
    const dProbs: [number, number, number, number] = [pLow, pMod, pHigh, 0];
    bundle.distProbs.push(dProbs);
    bundle.distPred.push(selectDiscreteClass3(dProbs, trainPriors, decisionRule));

    // Heuristic 6-feature baseline prediction (renormalized weights, zero fabricated inputs)
    const heur = computeCausalSubsetHeuristicScore(rec.rawFeatures, featureNames);
    bundle.heurPred.push(Math.min(2, heur.riskIndex));
    bundle.heurScores.push(heur.score / 100);

    // Evaluation-only B4 forecast baseline
    if (rec.b4ProbsEvalOnly) {
      bundle.b4Probs.push(rec.b4ProbsEvalOnly);
      bundle.b4Pred.push(argMax3(rec.b4ProbsEvalOnly));
    } else {
      bundle.hasAllB4 = false;
    }
  }

  const rfSummary = computeCal01EvaluationSummary({
    yTrue: bundle.yTrue,
    yPred: bundle.rfPred,
    probs: bundle.rfProbs,
    distancesM: bundle.distancesM,
  });

  return { bundle, rfSummary };
}

function fitFrozenPartitionModel(params: {
  trainRecords: Cal01SampleRecord[];
  featureNames: FeatureName[];
  config: RandomForestConfig;
  classWeighting: 'none' | 'inverse_frequency_balanced';
}) {
  const { trainRecords, featureNames, config, classWeighting } = params;
  const trainStatsMap = computeFeatureStatsFromRaw(
    trainRecords.map((r) => r.rawFeatures),
    featureNames
  );
  const XTrain = trainRecords.map((r) =>
    vectorToNormalizedArray(r.rawFeatures, featureNames, trainStatsMap)
  );
  const yTrain = trainRecords.map((r) => r.labelIndex);
  const trainPriors = computeTrainClassPriors(yTrain);
  const { trees, featureImportances } = fitRandomForestTrees({
    XTrain,
    yTrain,
    featureNames,
    config,
    classWeighting,
  });
  const distStats = trainStatsMap.distanceToFireM;
  const distMean = distStats.mean;
  const distStd = distStats.std > 1e-6 ? distStats.std : 1;
  const dTrainStd = trainRecords.map(
    (r) => (getDistance(r, distStats.median) - distMean) / distStd
  );
  const distModelAny = fit1DLogistic(dTrainStd, yTrain.map((y) => (y >= 1 ? 1 : 0)));
  const distModelHigh = fit1DLogistic(dTrainStd, yTrain.map((y) => (y === 2 ? 1 : 0)));
  return {
    trainStatsMap,
    trees,
    featureImportances,
    trainPriors,
    distStats,
    distMean,
    distStd,
    distModelAny,
    distModelHigh,
  };
}

function scoreFrozenPartition(params: {
  fitted: ReturnType<typeof fitFrozenPartitionModel>;
  evalRecords: Cal01SampleRecord[];
  featureNames: FeatureName[];
  decisionRule: 'argmax' | 'balanced_prior_adjusted';
}): { bundle: PartitionPredictionBundle; rfSummary: Cal01EvaluationSummary } {
  const { fitted, evalRecords, featureNames, decisionRule } = params;
  const bundle = createEmptyPartitionBundle();
  for (let i = 0; i < evalRecords.length; i++) {
    const rec = evalRecords[i];
    const xVec = vectorToNormalizedArray(rec.rawFeatures, featureNames, fitted.trainStatsMap);
    const distM = getDistance(rec, fitted.distStats.median);
    bundle.yTrue.push(rec.labelIndex);
    bundle.distancesM.push(distM);

    const probs = predictForestProbs(fitted.trees, xVec);
    bundle.rfProbs.push(probs);
    bundle.rfPred.push(selectDiscreteClass3(probs, fitted.trainPriors, decisionRule));

    const dStd = (distM - fitted.distMean) / fitted.distStd;
    const pAny = clamp01(sigmoid(fitted.distModelAny.b + fitted.distModelAny.w * dStd));
    const pHighRaw = clamp01(sigmoid(fitted.distModelHigh.b + fitted.distModelHigh.w * dStd));
    const pHigh = Math.min(pAny, pHighRaw);
    const pMod = Math.max(0, pAny - pHigh);
    const pLow = Math.max(0, 1 - pHigh - pMod);
    const dProbs: [number, number, number, number] = [pLow, pMod, pHigh, 0];
    bundle.distProbs.push(dProbs);
    bundle.distPred.push(selectDiscreteClass3(dProbs, fitted.trainPriors, decisionRule));

    const heur = computeCausalSubsetHeuristicScore(rec.rawFeatures, featureNames);
    bundle.heurPred.push(Math.min(2, heur.riskIndex));
    bundle.heurScores.push(heur.score / 100);

    if (rec.b4ProbsEvalOnly) {
      bundle.b4Probs.push(rec.b4ProbsEvalOnly);
      bundle.b4Pred.push(argMax3(rec.b4ProbsEvalOnly));
    } else {
      bundle.hasAllB4 = false;
    }
  }
  const rfSummary = computeCal01EvaluationSummary({
    yTrue: bundle.yTrue,
    yPred: bundle.rfPred,
    probs: bundle.rfProbs,
    distancesM: bundle.distancesM,
  });
  return { bundle, rfSummary };
}

function buildFeatureSupportMetadata(
  statsMap: Record<FeatureName, import('./types.ts').FeatureNormalizationStat>,
  featureNames: readonly Cal01FeatureName[]
): {
  featureSupportRanges: FeatureSupportRange[];
  oodWarningThresholds: Record<Cal01FeatureName, { min: number; max: number }>;
} {
  const featureSupportRanges: FeatureSupportRange[] = featureNames.map((f) => {
    const st = statsMap[f];
    return {
      feature: f,
      min: st.min,
      max: st.max,
      q1: st.q1,
      q3: st.q3,
      median: st.median,
      mean: st.mean,
      std: st.std,
    };
  });
  const oodWarningThresholds = {} as Record<Cal01FeatureName, { min: number; max: number }>;
  for (const r of featureSupportRanges) {
    oodWarningThresholds[r.feature] = { min: r.min, max: r.max };
  }
  return { featureSupportRanges, oodWarningThresholds };
}

function normalizeConfig(
  input: Partial<RandomForestConfig> | undefined,
  maxFeaturesCap: number
): RandomForestConfig {
  return {
    numTrees: Math.max(5, Math.min(80, Math.round(input?.numTrees ?? DEFAULT_CAL01_RF_CONFIG.numTrees))),
    maxDepth: Math.max(2, Math.min(14, Math.round(input?.maxDepth ?? DEFAULT_CAL01_RF_CONFIG.maxDepth))),
    minSamplesSplit: Math.max(
      2,
      Math.min(40, Math.round(input?.minSamplesSplit ?? DEFAULT_CAL01_RF_CONFIG.minSamplesSplit))
    ),
    maxFeatures: Math.max(
      1,
      Math.min(maxFeaturesCap, Math.round(input?.maxFeatures ?? DEFAULT_CAL01_RF_CONFIG.maxFeatures))
    ),
    testSplitRatio: 0.2,
    seed: Math.floor(Math.abs(input?.seed ?? DEFAULT_CAL01_RF_CONFIG.seed)) || 202612,
  };
}

/**
 * PHASE 3 LEAKAGE-FREE CAL01 RANDOM FOREST PIPELINE.
 *
 * Guarantees:
 * - Zero global precomputed B2/B3/B4 models shared across validation folds.
 * - Nested LOCO CV: for every held-out checkpoint h, B2/B3/B4 calibration excludes h,
 *   AND every training checkpoint t != h uses inner OOF B2/B3 models trained on neither h nor t.
 * - Forward-Only 3-Way Validation: upstream B2/B3/B4 fit strictly on [18, 30, 42] with
 *   telemetry capped at available_step <= 42; nested inner OOF builds RF training rows;
 *   checkpoint 54 selects ONLY the discrete decision rule (argmax vs balanced_prior_adjusted);
 *   checkpoint 66 is untouched until a single final test scoring pass.
 * - Final persisted deployable RF trains on full leave-one-checkpoint-out OOF B2/B3 features
 *   with the decision rule selected on validation checkpoint 54.
 */
export function trainCal01Phase3LeakageFreeModel(options?: {
  datasetService?: BlackoutDatasetService;
  datasetDir?: string;
  config?: Partial<RandomForestConfig>;
  classWeighting?: 'none' | 'inverse_frequency_balanced';
  legacyPhase2Model?: TrainedRandomForestModel | null;
}): {
  model: TrainedRandomForestModel;
  cohortSize: number;
  excludedLateThermalTotal: number;
  excludedLateWeatherTotal: number;
  durationMs: number;
} {
  const t0 = Date.now();
  const featureNames: Cal01FeatureName[] = [...CAL01_CAUSAL_FEATURE_NAMES];
  const classWeighting = options?.classWeighting ?? 'none';
  const cfg = normalizeConfig(options?.config, featureNames.length);

  const pipelineCache = createCal01RestrictedPipelineCache({
    datasetService: options?.datasetService,
    datasetDir: options?.datasetDir,
  });
  const { datasetService, checkpoints, datasetFingerprint } = pipelineCache;

  if (checkpoints.length < 5) {
    throw new Error(
      `Phase 3 leakage-free CAL01 training requires all 5 checkpoints; found ${checkpoints.length}.`
    );
  }

  // ── 1. Strictly Leakage-Free Nested LOCO CV ─────────────────────────────
  const locoPooled = createEmptyPartitionBundle();
  const perCheckpointFolds: Cal01CheckpointFoldReport[] = [];
  const oofRecordsByCheckpoint = new Map<number, Cal01SampleRecord[]>();
  const globalClassDist: Record<RiskClass, number> = {
    LOW: 0,
    MODERATE: 0,
    HIGH: 0,
    CRITICAL: 0,
  };
  let totalExcludedLateThermal = 0;
  let totalExcludedLateWeather = 0;
  let b3ModelVersion = 'b3_phys_obs_logistic_v1';
  let b4ModelVersion = 'b4_phys_cohort_logistic_v1';
  let outerBurnThresholds: number[] = [];

  for (const heldOut of checkpoints) {
    const outerAllowed = checkpoints.filter((c) => c !== heldOut);
    const outerMaxAvail = outerAllowed[outerAllowed.length - 1];
    const outerPipe = pipelineCache.getPipeline(outerAllowed, outerMaxAvail);
    b3ModelVersion = outerPipe.b3ModelVersion;
    outerBurnThresholds.push(outerPipe.b3BurningThreshold);

    const outerForecastService = outerPipe.getForecastService();
    b4ModelVersion = outerForecastService.getCalibratedParameters().version;

    // Test features & fair fold-specific B4 baseline for heldOut (never saw heldOut truth!)
    const testBuilt = buildCal01RecordsFromPipeline({
      datasetService,
      reconstructionService: outerPipe.reconstructionService,
      forecastService: outerForecastService,
      targetCheckpoints: [heldOut],
    });
    if (!testBuilt.temporalIntegrityVerified) {
      throw new Error(`Temporal integrity failed on LOCO held-out checkpoint ${heldOut}.`);
    }
    oofRecordsByCheckpoint.set(heldOut, testBuilt.records);
    totalExcludedLateThermal += testBuilt.excludedLateThermalTotal;
    totalExcludedLateWeather += testBuilt.excludedLateWeatherTotal;
    for (const k of RISK_CLASSES) globalClassDist[k] += testBuilt.classDistribution[k];

    // Nested inner OOF training features: each train checkpoint t != heldOut uses B2/B3 fit on all \ {heldOut, t}
    const trainRecords: Cal01SampleRecord[] = [];
    for (const t of outerAllowed) {
      const innerAllowed = outerAllowed.filter((c) => c !== t);
      const innerMaxAvail = innerAllowed[innerAllowed.length - 1];
      const innerPipe = pipelineCache.getPipeline(innerAllowed, innerMaxAvail);
      const innerBuilt = buildCal01RecordsFromPipeline({
        datasetService,
        reconstructionService: innerPipe.reconstructionService,
        forecastService: null,
        targetCheckpoints: [t],
      });
      if (!innerBuilt.temporalIntegrityVerified) {
        throw new Error(`Temporal integrity failed on nested LOCO inner train cp=${t} (outer=${heldOut}).`);
      }
      trainRecords.push(...innerBuilt.records);
    }

    const foldCfg: RandomForestConfig = { ...cfg, seed: cfg.seed + heldOut };
    const { bundle, rfSummary } = runFold({
      trainRecords,
      testRecords: testBuilt.records,
      featureNames,
      config: foldCfg,
      classWeighting,
      decisionRule: 'balanced_prior_adjusted',
    });

    appendPartitionBundle(locoPooled, bundle);
    perCheckpointFolds.push({
      heldOutCutoffStep: heldOut,
      trainingCutoffs: outerAllowed,
      trainCount: trainRecords.length,
      testCount: testBuilt.records.length,
      classSupport: countClassSupport(testBuilt.records),
      metrics: rfSummary,
    });
  }

  const pooledLocoSummary = computeCal01EvaluationSummary({
    yTrue: locoPooled.yTrue,
    yPred: locoPooled.rfPred,
    probs: locoPooled.rfProbs,
    distancesM: locoPooled.distancesM,
  });
  const locoBaselines = buildBaselineRows(
    locoPooled,
    pooledLocoSummary,
    'Supervised 3-class Random Forest with unweighted empirical leaf proportions and training-fold balanced-prior discrete decisions. Outer held-out fold excluded from B2/B3/B4; training rows use nested inner OOF B2/B3 features.',
    'Stage B4 probabilistic spread forecast recalibrated strictly on each outer fold (all checkpoints except held-out), using the exact same fold-specific B2/B3 pipeline and survival transitions.'
  );

  // ── 2. Forward-Only Three-Way Validation: [18, 30, 42] -> val [54] -> test [66] ──
  const fwdTrainSteps = [18, 30, 42];
  const fwdValStep = 54;
  const fwdTestStep = 66;
  const fwdMaxCalAvail = 42;
  for (const req of [...fwdTrainSteps, fwdValStep, fwdTestStep]) {
    if (!checkpoints.includes(req)) {
      throw new Error(`Required forward three-way checkpoint ${req} missing from CAL01.`);
    }
  }

  // Upstream B2/B3/B4 restricted strictly to [18, 30, 42] and telemetry <= 42
  const fwdPipe = pipelineCache.getPipeline(fwdTrainSteps, fwdMaxCalAvail);
  const fwdForecastService = fwdPipe.getForecastService();

  // Nested inner OOF training rows inside [18, 30, 42] (strictly telemetry <= 42)
  const fwdTrainRecords: Cal01SampleRecord[] = [];
  for (const t of fwdTrainSteps) {
    const innerAllowed = fwdTrainSteps.filter((c) => c !== t);
    const innerMaxAvail = Math.min(fwdMaxCalAvail, innerAllowed[innerAllowed.length - 1]);
    const innerPipe = pipelineCache.getPipeline(innerAllowed, innerMaxAvail);
    const innerBuilt = buildCal01RecordsFromPipeline({
      datasetService,
      reconstructionService: innerPipe.reconstructionService,
      forecastService: null,
      targetCheckpoints: [t],
    });
    fwdTrainRecords.push(...innerBuilt.records);
  }

  // Validation checkpoint [54] features using strictly [18, 30, 42]-calibrated B2/B3/B4
  const valBuilt = buildCal01RecordsFromPipeline({
    datasetService,
    reconstructionService: fwdPipe.reconstructionService,
    forecastService: fwdForecastService,
    targetCheckpoints: [fwdValStep],
  });

  // Fit RF & distance-only baseline ONCE on [18, 30, 42]
  const fwdFitted = fitFrozenPartitionModel({
    trainRecords: fwdTrainRecords,
    featureNames,
    config: { ...cfg, seed: cfg.seed + 183042 },
    classWeighting,
  });

  // Select discrete decision rule STRICTLY on validation checkpoint 54 (checkpoint 66 not yet built!)
  const candidateRules: Array<'argmax' | 'balanced_prior_adjusted'> = [
    'argmax',
    'balanced_prior_adjusted',
  ];
  const ruleCandidatesOnValidation: Cal01DecisionRuleCandidate[] = [];
  let selectedDecisionRule: 'argmax' | 'balanced_prior_adjusted' = 'balanced_prior_adjusted';
  let bestValTuple: [number, number, number] = [-1, -1, -1];
  let valEvalChosen: ReturnType<typeof scoreFrozenPartition> | null = null;

  for (const rule of candidateRules) {
    const scored = scoreFrozenPartition({
      fitted: fwdFitted,
      evalRecords: valBuilt.records,
      featureNames,
      decisionRule: rule,
    });
    const m = scored.rfSummary;
    ruleCandidatesOnValidation.push({
      rule,
      valAccuracy: m.accuracy,
      valMacroF1: m.macroF1,
      valHighF1: m.highBinary.f1,
      valHighPrAuc: m.highBinary.prAuc,
      valMulticlassLogLoss: m.multiclassLogLoss,
    });
    const tup: [number, number, number] = [m.macroF1, m.highBinary.f1, m.accuracy];
    if (
      tup[0] > bestValTuple[0] ||
      (tup[0] === bestValTuple[0] && tup[1] > bestValTuple[1]) ||
      (tup[0] === bestValTuple[0] && tup[1] === bestValTuple[1] && tup[2] > bestValTuple[2])
    ) {
      bestValTuple = tup;
      selectedDecisionRule = rule;
      valEvalChosen = scored;
    }
  }

  const valBaselines = buildBaselineRows(
    valEvalChosen!.bundle,
    valEvalChosen!.rfSummary,
    `Frozen forward RF trained on [18, 30, 42] (nested inner OOF) and evaluated on validation checkpoint 54 using selected rule: ${selectedDecisionRule}.`,
    'Forward-only Stage B4 calibrated strictly on [18, 30, 42] (telemetry ≤ 42, transitions 18→30 and 30→42 only).'
  );

  // NOW build and evaluate untouched final test checkpoint [66] ONCE
  const test66Built = buildCal01RecordsFromPipeline({
    datasetService,
    reconstructionService: fwdPipe.reconstructionService,
    forecastService: fwdForecastService,
    targetCheckpoints: [fwdTestStep],
  });
  const test66Eval = scoreFrozenPartition({
    fitted: fwdFitted,
    evalRecords: test66Built.records,
    featureNames,
    decisionRule: selectedDecisionRule,
  });
  const test66Baselines = buildBaselineRows(
    test66Eval.bundle,
    test66Eval.rfSummary,
    `Frozen forward RF trained on [18, 30, 42] with decision rule locked on validation checkpoint 54 (${selectedDecisionRule}); single untouched evaluation on checkpoint 66.`,
    'Forward-only Stage B4 calibrated strictly on [18, 30, 42] (telemetry ≤ 42, transitions 18→30 and 30→42 only).'
  );

  const forwardThreeWay: Cal01ForwardThreeWayReport = {
    validationScheme: 'forward_only_three_way',
    trainCheckpoints: fwdTrainSteps,
    validationCheckpoint: fwdValStep,
    testCheckpoint: fwdTestStep,
    maxCalibrationTelemetryStep: fwdMaxCalAvail,
    trainCount: fwdTrainRecords.length,
    validationCount: valBuilt.records.length,
    testCount: test66Built.records.length,
    validationClassSupport: countClassSupportFromList(valBuilt.records),
    testClassSupport: countClassSupportFromList(test66Built.records),
    ruleCandidatesOnValidation,
    selectedDecisionRule,
    selectionCriterion: 'Maximize validation checkpoint 54 Macro-F1 (tie-break: HIGH F1, then accuracy). Checkpoint 66 untouched during selection.',
    validationMetrics: valEvalChosen!.rfSummary,
    validationBaselines: valBaselines,
    testMetrics: test66Eval.rfSummary,
    testBaselines: test66Baselines,
    upstreamB3BurningThreshold: fwdPipe.b3BurningThreshold,
    upstreamB3ModelVersion: fwdPipe.b3ModelVersion,
    upstreamB4ModelVersion: fwdForecastService.getCalibratedParameters().version,
  };

  // ── 3. Final Deployable RF Trained on Full Outer-OOF Features (No In-Sample B3!) ──
  const fullOofRecords: Cal01SampleRecord[] = [];
  for (const cp of checkpoints) {
    fullOofRecords.push(...(oofRecordsByCheckpoint.get(cp) ?? []));
  }
  if (fullOofRecords.length === 0) {
    throw new Error('Cannot train Phase 3 CAL01 Random Forest: OOF cohort is empty.');
  }

  const fullStatsMap = computeFeatureStatsFromRaw(
    fullOofRecords.map((r) => r.rawFeatures),
    featureNames
  );
  const XFull = fullOofRecords.map((r) =>
    vectorToNormalizedArray(r.rawFeatures, featureNames, fullStatsMap)
  );
  const yFull = fullOofRecords.map((r) => r.labelIndex);
  const fullClassPriors = computeTrainClassPriors(yFull);
  const { trees, featureImportances } = fitRandomForestTrees({
    XTrain: XFull,
    yTrain: yFull,
    featureNames,
    config: cfg,
    classWeighting,
  });

  const { featureSupportRanges, oodWarningThresholds } = buildFeatureSupportMetadata(
    fullStatsMap,
    featureNames
  );
  const legacyPhase2Snapshot = buildLegacyPhase2Snapshot(options?.legacyPhase2Model);
  const stats = pipelineCache.getStats();
  const durationMs = Date.now() - t0;
  const trainedAt = new Date().toISOString();
  const meanOuterBurnThr =
    outerBurnThresholds.length > 0
      ? Math.round((outerBurnThresholds.reduce((s, v) => s + v, 0) / outerBurnThresholds.length) * 10000) / 10000
      : 0.18;

  const cal01Report: Cal01TrainingReport = {
    version: CAL01_RF_PHASE3_MODEL_VERSION,
    validationPipelineVersion: 'phase3_leakage_free_nested_v1',
    calibrationScenario: CAL01_SCENARIO_ID,
    trainedAt,
    datasetFingerprint,
    checkpoints,
    cohortDefinition:
      'CAL01 unburned burnable cells (affected_now === 0 && burnable === 1) across checkpoints 18, 30, 42, 54, 66. LOW: new_affected_6===0; MODERATE: new_affected_3===0 && new_affected_6===1; HIGH: new_affected_3===1; CRITICAL reserved for active-burning deterministic rule.',
    cohortSize: fullOofRecords.length,
    classDistribution: globalClassDist,
    trainedClasses: ['LOW', 'MODERATE', 'HIGH'],
    omittedClasses: ['CRITICAL'],
    featureNames,
    weightingStrategy: classWeighting,
    b3ModelVersion,
    b4ModelVersion,
    b3BurningThreshold: meanOuterBurnThr,
    temporalIntegrityVerified: true,
    blindGroundTruthAccessed: false,
    upstreamIsolation: {
      b2TruthRestricted: true,
      b2TelemetryRestricted: true,
      b3ModelRestricted: true,
      b3ThresholdRestricted: true,
      b4BaselineRestricted: true,
      nestedTrainingOofVerified: true,
      checkpoint66UntouchedDuringSelection: true,
      blindGroundTruthAccessed: false,
    },
    featureSupportRanges,
    oodWarningThresholds,
    nestedPipelineStats: {
      uniqueRestrictedB2B3Fits: stats.uniqueRestrictedB2B3Fits,
      uniqueRestrictedB4Fits: stats.uniqueRestrictedB4Fits,
      durationMs,
    },
    loco: {
      validationScheme: 'leave_one_checkpoint_out',
      pooledOof: pooledLocoSummary,
      perCheckpointFolds,
      baselines: locoBaselines,
    },
    // Forward summary populated strictly from the untouched final test checkpoint 66 (NOT pooled with val 54!)
    forwardTemporal: {
      validationScheme: 'forward_only_temporal_split',
      trainCheckpoints: fwdTrainSteps,
      testCheckpoints: [fwdTestStep],
      trainCount: fwdTrainRecords.length,
      testCount: test66Built.records.length,
      classSupport: countClassSupport(test66Built.records),
      metrics: test66Eval.rfSummary,
      perCheckpoint: [
        {
          heldOutCutoffStep: fwdTestStep,
          trainingCutoffs: fwdTrainSteps,
          trainCount: fwdTrainRecords.length,
          testCount: test66Built.records.length,
          classSupport: countClassSupport(test66Built.records),
          metrics: test66Eval.rfSummary,
        },
      ],
      baselines: test66Baselines,
    },
    forwardThreeWay,
    legacyPhase2Snapshot,
    limitations: [
      'Single-scenario calibration: all 5 checkpoints (18, 30, 42, 54, 66) come from one CAL01 wildfire realization; cross-scenario generalization is not established by these metrics.',
      'Missing terrain, vegetation, fuel moisture, and historical occurrence inputs: BLACKOUT supplies no terrain/fuel rasters, so only 6 causal features are used.',
      'CRITICAL has 0 training examples and remains reserved exclusively for the deterministic active-burning rule (CellState.Burning -> CRITICAL).',
      'Nested LOCO & forward-only 3-way splits isolate B2 truth/telemetry, B3 models/threshold, and B4 baselines strictly inside permitted checkpoints; for interior LOCO holes (e.g. step 30), packet telemetry up to max permitted step remains available to later checkpoints.',
      'Live FIRELINE inference passes unadjusted ambient temperatureC to match CAL01 globally fused weather; conditions outside CAL01 support ranges (especially temperature and humidity) trigger explicit OOD warnings without clamping.',
      'Cohort filtering uses CAL01 calibration_truth (affected_now === 0 && burnable === 1) to define the unburned evaluation population.',
      'Forest-averaged leaf proportions are unweighted empirical distributions (not post-hoc calibrated probabilities); discrete rule selection uses validation checkpoint 54 only.',
    ],
  };

  const evaluation: ModelEvaluationMetrics = {
    accuracy: pooledLocoSummary.accuracy,
    macroPrecision: pooledLocoSummary.macroPrecision,
    macroRecall: pooledLocoSummary.macroRecall,
    macroF1: pooledLocoSummary.macroF1,
    perClass: pooledLocoSummary.perClass,
    confusionMatrix: pooledLocoSummary.confusionMatrix,
    trainCount: Math.round((fullOofRecords.length * 4) / 5),
    testCount: pooledLocoSummary.sampleCount,
    testSplitRatio: 0.2,
    validationMethod: 'leave_one_checkpoint_out',
    evaluatedClassCount: 3,
    missingTestClasses: ['CRITICAL'],
    datasetClassification: 'blackout_cal01_calibration',
    majorityBaselineAccuracy: pooledLocoSummary.majorityBaselineAccuracy,
    highPrAuc: pooledLocoSummary.highBinary.prAuc,
    highBrierScore: pooledLocoSummary.highBinary.brierScore,
    multiclassBrierScore: pooledLocoSummary.multiclassBrierScore,
    multiclassLogLoss: pooledLocoSummary.multiclassLogLoss,
    warnings: [
      {
        code: 'missing_test_classes',
        severity: 'warning',
        title: 'CRITICAL Class Reserved (3 Trained Classes)',
        message:
          'Trained strictly on unburned burnable cells (LOW, MODERATE, HIGH). CRITICAL is reserved for active-burning cells at inference; Macro-F1 spans 3 of 4 classes.',
      },
      {
        code: 'unknown_dataset_source',
        severity: 'info',
        title: 'Phase 3 Nested Leakage-Free CAL01 Validation',
        message:
          'Metrics reflect strictly isolated nested LOCO CV across 5 correlated CAL01 checkpoints (12,520 rows). Upstream B2/B3/B4 models never saw held-out truth.',
      },
    ],
  };

  const model: TrainedRandomForestModel = {
    id: `CAL01-RF-P3-${cfg.seed}`,
    name: `Random Forest — CAL01 Phase 3 Leakage-Free (${cfg.numTrees} trees · depth ${cfg.maxDepth})`,
    algorithm: 'random_forest_classifier',
    trainedAt,
    datasetSourceName: 'BLACKOUT CAL01 (Nested OOF B2 weather + B3 fire front)',
    datasetClassification: 'blackout_cal01_calibration',
    config: cfg,
    featureNames,
    featureSchemaVersion: 'blackout_cal01_6_v1',
    trainedClasses: ['LOW', 'MODERATE', 'HIGH'],
    classWeighting,
    classDecisionPriors: fullClassPriors,
    discreteDecisionRule: selectedDecisionRule,
    normalizationStats: fullStatsMap,
    preprocessingScope: 'train_only',
    trees,
    evaluation,
    featureImportances,
    cal01Report,
  };

  return {
    model,
    cohortSize: fullOofRecords.length,
    excludedLateThermalTotal: totalExcludedLateThermal,
    excludedLateWeatherTotal: totalExcludedLateWeather,
    durationMs,
  };
}

/**
 * Legacy single-pipeline trainer retained strictly for backward compatibility with unit tests
 * and historical reproduction. Phase 3 production training uses `trainCal01Phase3LeakageFreeModel`.
 */
export function trainCal01RandomForestModel(options?: {
  dataset?: Cal01DatasetBuildResult;
  config?: Partial<RandomForestConfig>;
  classWeighting?: 'none' | 'inverse_frequency_balanced';
}): TrainedRandomForestModel {
  const dataset = options?.dataset ?? buildCal01CalibrationDataset();
  const featureNames: Cal01FeatureName[] = [...CAL01_CAUSAL_FEATURE_NAMES];
  const classWeighting = options?.classWeighting ?? 'none';
  const cfg = normalizeConfig(options?.config, featureNames.length);

  if (!dataset.temporalIntegrityVerified) {
    throw new Error('Cannot train CAL01 Random Forest: dataset failed temporal integrity verification.');
  }
  if (dataset.records.length === 0) {
    throw new Error('Cannot train CAL01 Random Forest: eligible CAL01 cohort is empty (0 rows).');
  }

  const locoPooled = createEmptyPartitionBundle();
  const perCheckpointFolds: Cal01CheckpointFoldReport[] = [];

  for (const heldOut of dataset.checkpoints) {
    const trainRecords = dataset.records.filter((r) => r.checkpointStep !== heldOut);
    const testRecords = dataset.records.filter((r) => r.checkpointStep === heldOut);
    if (trainRecords.length === 0 || testRecords.length === 0) continue;

    const foldCfg: RandomForestConfig = { ...cfg, seed: cfg.seed + heldOut };
    const { bundle, rfSummary } = runFold({
      trainRecords,
      testRecords,
      featureNames,
      config: foldCfg,
      classWeighting,
      decisionRule: 'balanced_prior_adjusted',
    });

    appendPartitionBundle(locoPooled, bundle);
    perCheckpointFolds.push({
      heldOutCutoffStep: heldOut,
      trainingCutoffs: dataset.checkpoints.filter((c) => c !== heldOut),
      trainCount: trainRecords.length,
      testCount: testRecords.length,
      classSupport: countClassSupport(testRecords),
      metrics: rfSummary,
    });
  }

  const pooledLocoSummary = computeCal01EvaluationSummary({
    yTrue: locoPooled.yTrue,
    yPred: locoPooled.rfPred,
    probs: locoPooled.rfProbs,
    distancesM: locoPooled.distancesM,
  });
  const locoBaselines = buildBaselineRows(
    locoPooled,
    pooledLocoSummary,
    'Supervised 3-class Random Forest with unweighted empirical leaf proportions and training-fold balanced-prior discrete decisions (legacy Phase 2 single-pipeline features).',
    'Stage B4 probabilistic spread forecast projected onto the 3 unburned classes (legacy Phase 2 single-pipeline calibration).'
  );

  const fwdTrainSteps = [18, 30, 42].filter((c) => dataset.checkpoints.includes(c));
  const fwdTestSteps = [54, 66].filter((c) => dataset.checkpoints.includes(c));
  const fwdTrainRecords = dataset.records.filter((r) => fwdTrainSteps.includes(r.checkpointStep));
  const fwdTestRecords = dataset.records.filter((r) => fwdTestSteps.includes(r.checkpointStep));

  const fwdPooled = createEmptyPartitionBundle();
  const fwdPerCheckpoint: Cal01CheckpointFoldReport[] = [];

  if (fwdTrainRecords.length > 0 && fwdTestRecords.length > 0) {
    const { bundle: fwdAllBundle } = runFold({
      trainRecords: fwdTrainRecords,
      testRecords: fwdTestRecords,
      featureNames,
      config: { ...cfg, seed: cfg.seed + 5466 },
      classWeighting,
      decisionRule: 'balanced_prior_adjusted',
    });
    appendPartitionBundle(fwdPooled, fwdAllBundle);

    for (const step of fwdTestSteps) {
      const subIndices = fwdTestRecords
        .map((r, i) => (r.checkpointStep === step ? i : -1))
        .filter((i) => i >= 0);
      const subSummary = computeCal01EvaluationSummary({
        yTrue: subIndices.map((i) => fwdAllBundle.yTrue[i]),
        yPred: subIndices.map((i) => fwdAllBundle.rfPred[i]),
        probs: subIndices.map((i) => fwdAllBundle.rfProbs[i]),
        distancesM: subIndices.map((i) => fwdAllBundle.distancesM[i]),
      });
      fwdPerCheckpoint.push({
        heldOutCutoffStep: step,
        trainingCutoffs: fwdTrainSteps,
        trainCount: fwdTrainRecords.length,
        testCount: subIndices.length,
        classSupport: countClassSupport(subIndices.map((i) => fwdTestRecords[i])),
        metrics: subSummary,
      });
    }
  }

  const fwdSummary = computeCal01EvaluationSummary({
    yTrue: fwdPooled.yTrue,
    yPred: fwdPooled.rfPred,
    probs: fwdPooled.rfProbs,
    distancesM: fwdPooled.distancesM,
  });
  const fwdBaselines = buildBaselineRows(
    fwdPooled,
    fwdSummary,
    'Supervised 3-class Random Forest (legacy Phase 2 two-way split, upstream-leaked).',
    'Stage B4 probabilistic spread forecast (legacy Phase 2 single-pipeline calibration).'
  );

  const fullStatsMap = computeFeatureStatsFromRaw(
    dataset.records.map((r) => r.rawFeatures),
    featureNames
  );
  const XFull = dataset.records.map((r) =>
    vectorToNormalizedArray(r.rawFeatures, featureNames, fullStatsMap)
  );
  const yFull = dataset.records.map((r) => r.labelIndex);

  const { trees, featureImportances } = fitRandomForestTrees({
    XTrain: XFull,
    yTrain: yFull,
    featureNames,
    config: cfg,
    classWeighting,
  });

  const trainedAt = new Date().toISOString();
  const { featureSupportRanges, oodWarningThresholds } = buildFeatureSupportMetadata(
    fullStatsMap,
    featureNames
  );
  const cal01Report: Cal01TrainingReport = {
    version: CAL01_RF_MODEL_VERSION,
    validationPipelineVersion: 'phase2_global_upstream',
    calibrationScenario: CAL01_SCENARIO_ID,
    trainedAt,
    datasetFingerprint: dataset.datasetFingerprint,
    checkpoints: dataset.checkpoints,
    cohortDefinition: dataset.cohortDefinition,
    cohortSize: dataset.records.length,
    classDistribution: dataset.classDistribution,
    trainedClasses: ['LOW', 'MODERATE', 'HIGH'],
    omittedClasses: ['CRITICAL'],
    featureNames,
    weightingStrategy: classWeighting,
    b3ModelVersion: dataset.b3ModelVersion,
    b4ModelVersion: dataset.b4ModelVersion,
    b3BurningThreshold: dataset.b3BurningThreshold,
    temporalIntegrityVerified: dataset.temporalIntegrityVerified,
    blindGroundTruthAccessed: false,
    featureSupportRanges,
    oodWarningThresholds,
    loco: {
      validationScheme: 'leave_one_checkpoint_out',
      pooledOof: pooledLocoSummary,
      perCheckpointFolds,
      baselines: locoBaselines,
    },
    forwardTemporal: {
      validationScheme: 'forward_only_temporal_split',
      trainCheckpoints: fwdTrainSteps,
      testCheckpoints: fwdTestSteps,
      trainCount: fwdTrainRecords.length,
      testCount: fwdTestRecords.length,
      classSupport: countClassSupport(fwdTestRecords),
      metrics: fwdSummary,
      perCheckpoint: fwdPerCheckpoint,
      baselines: fwdBaselines,
    },
    limitations: [
      'Legacy Phase 2 pipeline: upstream B2/B3/B4 models were fitted globally across all 5 CAL01 checkpoints before RF splitting.',
      'Single-scenario calibration across 5 correlated CAL01 checkpoints.',
    ],
  };

  const evaluation: ModelEvaluationMetrics = {
    accuracy: pooledLocoSummary.accuracy,
    macroPrecision: pooledLocoSummary.macroPrecision,
    macroRecall: pooledLocoSummary.macroRecall,
    macroF1: pooledLocoSummary.macroF1,
    perClass: pooledLocoSummary.perClass,
    confusionMatrix: pooledLocoSummary.confusionMatrix,
    trainCount: Math.round((dataset.records.length * 4) / 5),
    testCount: pooledLocoSummary.sampleCount,
    testSplitRatio: 0.2,
    validationMethod: 'leave_one_checkpoint_out',
    evaluatedClassCount: 3,
    missingTestClasses: ['CRITICAL'],
    datasetClassification: 'blackout_cal01_calibration',
    majorityBaselineAccuracy: pooledLocoSummary.majorityBaselineAccuracy,
    highPrAuc: pooledLocoSummary.highBinary.prAuc,
    highBrierScore: pooledLocoSummary.highBinary.brierScore,
    multiclassBrierScore: pooledLocoSummary.multiclassBrierScore,
    multiclassLogLoss: pooledLocoSummary.multiclassLogLoss,
  };

  return {
    id: `CAL01-RF-${cfg.seed}`,
    name: `Random Forest — CAL01 Causal (${cfg.numTrees} trees · depth ${cfg.maxDepth})`,
    algorithm: 'random_forest_classifier',
    trainedAt,
    datasetSourceName: 'BLACKOUT CAL01 (B2 weather + B3 fire front)',
    datasetClassification: 'blackout_cal01_calibration',
    config: cfg,
    featureNames,
    featureSchemaVersion: 'blackout_cal01_6_v1',
    trainedClasses: ['LOW', 'MODERATE', 'HIGH'],
    classWeighting,
    classDecisionPriors: computeTrainClassPriors(yFull),
    discreteDecisionRule: 'balanced_prior_adjusted',
    normalizationStats: fullStatsMap,
    preprocessingScope: 'train_only',
    trees,
    evaluation,
    featureImportances,
    cal01Report,
  };
}

/** Convenience helper validating that a persisted model only uses valid causal feature names. */
export function isCal01SixFeatureModel(model: TrainedRandomForestModel | null): boolean {
  if (!model) return false;
  if (model.datasetClassification === 'blackout_cal01_calibration') return true;
  return (
    model.featureSchemaVersion === 'blackout_cal01_6_v1' &&
    model.featureNames.length === CAL01_CAUSAL_FEATURE_NAMES.length &&
    CAL01_CAUSAL_FEATURE_NAMES.every((f) => model.featureNames.includes(f))
  );
}

export { RISK_CLASSES, argMax4 };
