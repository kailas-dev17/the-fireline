import { formatCellIdFromCoords } from './cellMapping.ts';
import type { BlackoutDatasetService } from './datasetService.ts';
import type { BlackoutFusionService } from './fusionService.ts';
import {
  buildPhysicsAndSpatialPrior,
  type PhysicsPriorField,
} from './b3PhysicsPrior.ts';
import type { CalibrationRestrictionOptions } from './reliabilityModel.ts';
import {
  BLACKOUT_GRID_SIZE,
  BLACKOUT_TOTAL_CELLS,
  type GridCellCoord,
} from './types.ts';
import type { CheckpointFusionBundle } from './b2Types.ts';
import type {
  B3CalibratedParameters,
  B3CalibrationValidationReport,
  BinaryMetrics,
  CalibrationBin,
  CheckpointFoldValidation,
  LogisticModelWeights,
  LowConfidenceReason,
  ReconstructedCellEstimate,
  ReconstructedCellState,
  ReconstructedCheckpointSummary,
  TargetValidationReport,
} from './b3Types.ts';

export const B3_FEATURE_NAMES = [
  'physicsBurningPrior',
  'physicsAffectedPrior',
  'physicsBurnoutGap', // max(0, physicsAffectedPrior - physicsBurningPrior)
  'affectedFrontRing', // 4 * pAff * (1 - pAff): peaks on active perimeter boundary
  'arrivalRecencyScore', // peaks when estimatedArrivalStep is 0..7 steps before cutoff
  'recentThermalNorm', // normalized [0, 1] recent thermal (<=4 steps), 0 if missing
  'recentHotSignal', // smooth fire-intensity indicator when recent thermal is high
  'hasRecentThermal', // indicator 1 if recent thermal exists
  'historicalPeakNorm', // normalized [0, 1] max eligible thermal up to cutoff, 0 if missing
  'hasAnyDirectThermal', // indicator 1 if any valid direct observation exists
  'coolingDropNorm', // (peak - recent)/100 when peak was earlier -> burned-out scar signature
  'upwindNeighborFireSupport',
  'neighborAffectedSupport',
  'directB2Confidence',
  'relativeRadialDistance', // distFromIgnition / max(1, cutoffStep * 0.65)
] as const;

export const B3_CALIBRATION_VERSION = 'b3_phys_obs_logistic_v1';
const LOG_LOSS_EPS = 1e-6;
const CALIBRATION_SCENARIO = 'CAL01' as const;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export interface CellFeatureMatrix {
  features: Float64Array; // flattened [4096 * numFeatures]
  numFeatures: number;
  observedMask: Uint8Array; // 1 = directly_observed, 0 = spatially_inferred
  distFromIgnition: Float64Array;
}

export function extractCellFeatures(
  b2Bundle: CheckpointFusionBundle,
  prior: PhysicsPriorField,
  initialIgnitionCoord: GridCellCoord
): CellFeatureMatrix {
  const F = B3_FEATURE_NAMES.length;
  const features = new Float64Array(BLACKOUT_TOTAL_CELLS * F);
  const observedMask = new Uint8Array(BLACKOUT_TOTAL_CELLS);
  const distFromIgnition = new Float64Array(BLACKOUT_TOTAL_CELLS);

  const cutoffDenom = Math.max(4, b2Bundle.cutoffStep * 0.65);

  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    const x = i % BLACKOUT_GRID_SIZE;
    const y = Math.floor(i / BLACKOUT_GRID_SIZE);
    const dist = Math.hypot(x - initialIgnitionCoord.x, y - initialIgnitionCoord.y);
    distFromIgnition[i] = dist;

    const b2Cell = b2Bundle.thermalByCell[i];
    const hist = prior.historicalThermal[i];
    const hasDirect = b2Cell.observationCount > 0 ? 1 : 0;
    observedMask[i] = hasDirect;

    const pBurn = prior.physicsBurningPrior[i];
    const pAff = prior.physicsAffectedPrior[i];
    const pGap = Math.max(0, pAff - pBurn);
    const frontRing = 4 * pAff * (1 - pAff);
    const arrStep = prior.estimatedArrivalStep[i];
    const arrivalRecency =
      arrStep >= 0
        ? Math.exp(-Math.abs(b2Bundle.cutoffStep - arrStep - 2.5) / 5.0)
        : 0;

    const hasRecent = hist.recentWeightedThermalPct !== null ? 1 : 0;
    const recentNorm =
      hist.recentWeightedThermalPct !== null
        ? clamp(hist.recentWeightedThermalPct / 100, 0, 1)
        : 0;
    const recentHotSignal =
      hist.recentWeightedThermalPct !== null
        ? sigmoid((hist.recentWeightedThermalPct - 42) / 10)
        : 0;
    const peakNorm =
      hist.historicalPeakThermalPct !== null
        ? clamp(hist.historicalPeakThermalPct / 100, 0, 1)
        : 0;
    const coolingNorm = clamp(hist.coolingDropPct / 100, 0, 1);

    const base = i * F;
    features[base + 0] = pBurn;
    features[base + 1] = pAff;
    features[base + 2] = pGap;
    features[base + 3] = frontRing;
    features[base + 4] = arrivalRecency;
    features[base + 5] = recentNorm;
    features[base + 6] = recentHotSignal;
    features[base + 7] = hasRecent;
    features[base + 8] = peakNorm;
    features[base + 9] = hasDirect;
    features[base + 10] = coolingNorm;
    features[base + 11] = prior.upwindNeighborFireSupport[i];
    features[base + 12] = prior.neighborAffectedSupport[i];
    features[base + 13] = b2Cell.confidence;
    features[base + 14] = clamp(dist / cutoffDenom, 0, 3);
  }

  return {
    features,
    numFeatures: F,
    observedMask,
    distFromIgnition,
  };
}

/**
 * Deterministic L2-regularized logistic regression (gradient descent with standardization)
 * trained strictly on CAL01 checkpoints. Zero external ML dependencies; 100% reproducible.
 */
export function fitRegularizedLogisticModel(options: {
  featureBlocks: readonly Float64Array[];
  labelBlocks: readonly Uint8Array[];
  trainingCheckpoints: readonly number[];
  l2Lambda?: number;
  iterations?: number;
  learningRate?: number;
}): LogisticModelWeights {
  const {
    featureBlocks,
    labelBlocks,
    trainingCheckpoints,
    l2Lambda = 0.015,
    iterations = 240,
    learningRate = 0.45,
  } = options;

  const F = B3_FEATURE_NAMES.length;
  const totalSamples = labelBlocks.reduce((s, b) => s + b.length, 0);
  if (totalSamples === 0) {
    return {
      featureNames: B3_FEATURE_NAMES,
      bias: -2.0,
      weights: new Array<number>(F).fill(0),
      featureMeans: new Array<number>(F).fill(0),
      featureStds: new Array<number>(F).fill(1),
      l2Lambda,
      trainingCheckpoints: [...trainingCheckpoints],
    };
  }

  // Compute deterministic feature means and stds
  const means = new Array<number>(F).fill(0);
  for (let b = 0; b < featureBlocks.length; b++) {
    const fb = featureBlocks[b];
    const n = labelBlocks[b].length;
    for (let r = 0; r < n; r++) {
      const off = r * F;
      for (let j = 0; j < F; j++) means[j] += fb[off + j];
    }
  }
  for (let j = 0; j < F; j++) means[j] /= totalSamples;

  const stds = new Array<number>(F).fill(0);
  for (let b = 0; b < featureBlocks.length; b++) {
    const fb = featureBlocks[b];
    const n = labelBlocks[b].length;
    for (let r = 0; r < n; r++) {
      const off = r * F;
      for (let j = 0; j < F; j++) {
        const d = fb[off + j] - means[j];
        stds[j] += d * d;
      }
    }
  }
  for (let j = 0; j < F; j++) {
    stds[j] = Math.sqrt(stds[j] / totalSamples);
    if (stds[j] < 1e-6) stds[j] = 1;
  }

  // Initialize bias to log-odds of empirical positive rate for fast, stable convergence
  let posCount = 0;
  for (const lb of labelBlocks) {
    for (let r = 0; r < lb.length; r++) posCount += lb[r];
  }
  const baseRate = clamp(posCount / totalSamples, 0.005, 0.995);
  let bias = Math.log(baseRate / (1 - baseRate));
  const weights = new Array<number>(F).fill(0);
  const gradW = new Array<number>(F).fill(0);

  // Batch gradient descent with cosine-decayed step size (100% deterministic)
  for (let iter = 0; iter < iterations; iter++) {
    let gradB = 0;
    gradW.fill(0);

    for (let b = 0; b < featureBlocks.length; b++) {
      const fb = featureBlocks[b];
      const lb = labelBlocks[b];
      const n = lb.length;
      for (let r = 0; r < n; r++) {
        const off = r * F;
        let z = bias;
        for (let j = 0; j < F; j++) {
          z += weights[j] * ((fb[off + j] - means[j]) / stds[j]);
        }
        const err = sigmoid(z) - lb[r];
        gradB += err;
        for (let j = 0; j < F; j++) {
          gradW[j] += err * ((fb[off + j] - means[j]) / stds[j]);
        }
      }
    }

    const lr = learningRate * (0.25 + 0.75 * Math.cos((Math.PI * iter) / (2 * iterations)));
    bias -= (lr * gradB) / totalSamples;
    for (let j = 0; j < F; j++) {
      const g = gradW[j] / totalSamples + l2Lambda * weights[j];
      weights[j] -= lr * g;
    }
  }

  return {
    featureNames: B3_FEATURE_NAMES,
    bias: round4(bias),
    weights: weights.map(round4),
    featureMeans: means.map(round4),
    featureStds: stds.map(round4),
    l2Lambda,
    trainingCheckpoints: [...trainingCheckpoints],
  };
}

export function predictLogisticProbability(
  model: LogisticModelWeights,
  features: Float64Array,
  rowIndex: number
): number {
  const F = model.weights.length;
  const off = rowIndex * F;
  let z = model.bias;
  for (let j = 0; j < F; j++) {
    z += model.weights[j] * ((features[off + j] - model.featureMeans[j]) / model.featureStds[j]);
  }
  return clamp(sigmoid(z), 0.0005, 0.9995);
}

/**
 * Computes Brier score, log loss, precision, recall, F1, IoU, and 10-bin ECE.
 */
export function evaluateBinaryPredictions(
  probs: readonly number[],
  labels: readonly number[],
  threshold = 0.5
): { metrics: BinaryMetrics; calibrationBins: CalibrationBin[] } {
  const n = probs.length;
  const bins = Array.from({ length: 10 }, (_, idx) => ({
    binIndex: idx,
    lower: idx / 10,
    upper: (idx + 1) / 10,
    count: 0,
    sumPred: 0,
    sumLabel: 0,
  }));

  if (n === 0) {
    return {
      metrics: {
        sampleCount: 0,
        positiveCount: 0,
        predictedPositiveCount: 0,
        brierScore: 0,
        logLoss: 0,
        precision: 0,
        recall: 0,
        f1Score: 0,
        iou: 0,
        expectedCalibrationError: 0,
      },
      calibrationBins: bins.map((b) => ({
        binIndex: b.binIndex,
        lower: b.lower,
        upper: b.upper,
        count: 0,
        meanPredicted: 0,
        empiricalRate: 0,
        absGap: 0,
      })),
    };
  }

  let brier = 0;
  let logLoss = 0;
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let posCount = 0;
  let predPosCount = 0;

  for (let i = 0; i < n; i++) {
    const p = clamp(probs[i], LOG_LOSS_EPS, 1 - LOG_LOSS_EPS);
    const y = labels[i] > 0 ? 1 : 0;
    if (y === 1) posCount++;
    const pred = probs[i] >= threshold ? 1 : 0;
    if (pred === 1) predPosCount++;

    if (pred === 1 && y === 1) tp++;
    else if (pred === 1 && y === 0) fp++;
    else if (pred === 0 && y === 1) fn++;

    const diff = probs[i] - y;
    brier += diff * diff;
    logLoss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));

    const bi = Math.min(9, Math.floor(clamp(probs[i], 0, 0.999999) * 10));
    bins[bi].count++;
    bins[bi].sumPred += probs[i];
    bins[bi].sumLabel += y;
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const iou = tp + fp + fn > 0 ? tp / (tp + fp + fn) : 0;

  let ece = 0;
  const calibrationBins: CalibrationBin[] = bins.map((b) => {
    if (b.count === 0) {
      return {
        binIndex: b.binIndex,
        lower: b.lower,
        upper: b.upper,
        count: 0,
        meanPredicted: 0,
        empiricalRate: 0,
        absGap: 0,
      };
    }
    const meanPred = b.sumPred / b.count;
    const empRate = b.sumLabel / b.count;
    const absGap = Math.abs(meanPred - empRate);
    ece += (b.count / n) * absGap;
    return {
      binIndex: b.binIndex,
      lower: b.lower,
      upper: b.upper,
      count: b.count,
      meanPredicted: round4(meanPred),
      empiricalRate: round4(empRate),
      absGap: round4(absGap),
    };
  });

  return {
    metrics: {
      sampleCount: n,
      positiveCount: posCount,
      predictedPositiveCount: predPosCount,
      brierScore: round4(brier / n),
      logLoss: round4(logLoss / n),
      precision: round4(precision),
      recall: round4(recall),
      f1Score: round4(f1Score),
      iou: round4(iou),
      expectedCalibrationError: round4(ece),
    },
    calibrationBins,
  };
}

function buildTargetValidationReport(
  probs: readonly number[],
  labels: readonly number[],
  obsMask: readonly number[],
  threshold: number
): TargetValidationReport {
  const overallEval = evaluateBinaryPredictions(probs, labels, threshold);
  const obsProbs: number[] = [];
  const obsLabels: number[] = [];
  const infProbs: number[] = [];
  const infLabels: number[] = [];

  for (let i = 0; i < probs.length; i++) {
    if (obsMask[i] === 1) {
      obsProbs.push(probs[i]);
      obsLabels.push(labels[i]);
    } else {
      infProbs.push(probs[i]);
      infLabels.push(labels[i]);
    }
  }

  return {
    overall: overallEval.metrics,
    directlyObserved: evaluateBinaryPredictions(obsProbs, obsLabels, threshold).metrics,
    spatiallyInferred: evaluateBinaryPredictions(infProbs, infLabels, threshold).metrics,
    calibrationBins: overallEval.calibrationBins,
  };
}

/**
 * Calibrates the B3 reconstruction parameters STRICTLY on CAL01 and performs
 * leave-one-checkpoint-out cross-validation (LOCO-CV) across CAL01 checkpoints so
 * validation metrics are NEVER evaluated on the same checkpoint truth used for tuning.
 */
export function calibrateAndValidateB3OnCal01(
  datasetService: BlackoutDatasetService,
  fusionService: BlackoutFusionService,
  restrictions?: CalibrationRestrictionOptions
): {
  parameters: B3CalibratedParameters;
  validationReport: B3CalibrationValidationReport;
} {
  const calScenario = datasetService.getScenario(CALIBRATION_SCENARIO);
  if (!calScenario || !calScenario.initialIgnitionCoord) {
    throw new Error('Cannot calibrate Stage B3: CAL01 scenario or initial_ignition_cell missing.');
  }

  const allowedCutoffSet = restrictions?.allowedCalibrationCutoffs
    ? new Set(restrictions.allowedCalibrationCutoffs)
    : null;

  const calCheckpoints = datasetService
    .getCheckpoints(CALIBRATION_SCENARIO)
    .filter(
      (c) =>
        c.cutoff_step !== null &&
        (allowedCutoffSet === null || allowedCutoffSet.has(c.cutoff_step))
    )
    .sort((a, b) => a.cutoff_step! - b.cutoff_step!);

  const reliabilityModel = fusionService.getReliabilityModel();

  interface CalCheckpointData {
    cutoffStep: number;
    features: Float64Array;
    observedMask: Uint8Array;
    burningLabels: Uint8Array;
    affectedLabels: Uint8Array;
    validTruthCells: number;
  }

  const cpData: CalCheckpointData[] = [];

  for (const cp of calCheckpoints) {
    const cutoff = cp.cutoff_step!;
    const truthRows = datasetService.getCalibrationTruth(CALIBRATION_SCENARIO, cutoff);
    if (truthRows.length === 0) continue;

    const elig = datasetService.getEligibleObservations(CALIBRATION_SCENARIO, cutoff);
    const b2 = fusionService.fuseCheckpoint(CALIBRATION_SCENARIO, cutoff);
    const prior = buildPhysicsAndSpatialPrior({
      initialIgnitionCoord: calScenario.initialIgnitionCoord,
      eligibleThermalPackets: elig.thermalPackets,
      eligibleWeatherPackets: elig.weatherPackets,
      cutoffStep: cutoff,
      reliabilityModel,
    });
    const featMat = extractCellFeatures(b2, prior, calScenario.initialIgnitionCoord);

    const burningLabels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const affectedLabels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    let validTruthCells = 0;

    for (const tr of truthRows) {
      if (!tr.valid || !tr.cellCoord) continue;
      validTruthCells++;
      burningLabels[tr.cellCoord.index] = tr.burning_now === 1 ? 1 : 0;
      affectedLabels[tr.cellCoord.index] = tr.affected_now === 1 ? 1 : 0;
    }

    if (validTruthCells > 0) {
      cpData.push({
        cutoffStep: cutoff,
        features: featMat.features,
        observedMask: featMat.observedMask,
        burningLabels,
        affectedLabels,
        validTruthCells,
      });
    }
  }

  const selectThresholdOnTrain = (
    model: LogisticModelWeights,
    trainBlocks: readonly CalCheckpointData[],
    target: 'burning' | 'affected',
    candidates: readonly number[]
  ): number => {
    let bestT = candidates[0];
    let bestF1 = -1;
    const trainProbs: number[] = [];
    const trainLabels: number[] = [];
    for (const blk of trainBlocks) {
      const lbs = target === 'burning' ? blk.burningLabels : blk.affectedLabels;
      for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
        trainProbs.push(predictLogisticProbability(model, blk.features, i));
        trainLabels.push(lbs[i]);
      }
    }
    for (const t of candidates) {
      const f1 = evaluateBinaryPredictions(trainProbs, trainLabels, t).metrics.f1Score;
      if (f1 > bestF1) {
        bestF1 = f1;
        bestT = t;
      }
    }
    return bestT;
  };

  const burnThresholdCandidates = [0.18, 0.22, 0.25, 0.28, 0.32, 0.36, 0.40, 0.45, 0.50];
  const affectedThreshold = 0.50;
  const unknownUncertaintyThreshold = 0.72;

  // Leave-one-checkpoint-out CV (if >= 2 CAL01 checkpoints with truth exist)
  const perCheckpointFolds: CheckpointFoldValidation[] = [];
  const pooledBurnProbs: number[] = [];
  const pooledBurnLabels: number[] = [];
  const pooledAffProbs: number[] = [];
  const pooledAffLabels: number[] = [];
  const pooledObsMask: number[] = [];
  const foldBurnThresholds: number[] = [];

  if (cpData.length >= 2) {
    for (let holdIdx = 0; holdIdx < cpData.length; holdIdx++) {
      const held = cpData[holdIdx];
      const train = cpData.filter((_, idx) => idx !== holdIdx);
      const trainCutoffs = train.map((t) => t.cutoffStep);

      const foldBurnModel = fitRegularizedLogisticModel({
        featureBlocks: train.map((t) => t.features),
        labelBlocks: train.map((t) => t.burningLabels),
        trainingCheckpoints: trainCutoffs,
      });
      const foldAffModel = fitRegularizedLogisticModel({
        featureBlocks: train.map((t) => t.features),
        labelBlocks: train.map((t) => t.affectedLabels),
        trainingCheckpoints: trainCutoffs,
      });
      // Select classification threshold STRICTLY on training folds (never held-out fold)
      const foldBurnT = selectThresholdOnTrain(
        foldBurnModel,
        train,
        'burning',
        burnThresholdCandidates
      );
      foldBurnThresholds.push(foldBurnT);

      const foldBurnProbs = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const foldAffProbs = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const foldBurnLabelsArr = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const foldAffLabelsArr = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const foldObsArr = new Array<number>(BLACKOUT_TOTAL_CELLS);

      for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
        const pb = predictLogisticProbability(foldBurnModel, held.features, i);
        const paRaw = predictLogisticProbability(foldAffModel, held.features, i);
        const pa = Math.max(paRaw, pb); // physical consistency: burning => affected

        foldBurnProbs[i] = pb;
        foldAffProbs[i] = pa;
        foldBurnLabelsArr[i] = held.burningLabels[i];
        foldAffLabelsArr[i] = held.affectedLabels[i];
        foldObsArr[i] = held.observedMask[i];

        pooledBurnProbs.push(pb);
        pooledBurnLabels.push(held.burningLabels[i]);
        pooledAffProbs.push(pa);
        pooledAffLabels.push(held.affectedLabels[i]);
        pooledObsMask.push(held.observedMask[i]);
      }

      perCheckpointFolds.push({
        heldOutCutoffStep: held.cutoffStep,
        trainingCutoffs: trainCutoffs,
        burning: buildTargetValidationReport(
          foldBurnProbs,
          foldBurnLabelsArr,
          foldObsArr,
          foldBurnT
        ),
        affected: buildTargetValidationReport(
          foldAffProbs,
          foldAffLabelsArr,
          foldObsArr,
          affectedThreshold
        ),
      });
    }
  }

  // Fit final CAL01 deployment parameters across all available CAL01 checkpoints
  const allTrainCutoffs = cpData.map((d) => d.cutoffStep);
  const finalBurnModel = fitRegularizedLogisticModel({
    featureBlocks: cpData.map((d) => d.features),
    labelBlocks: cpData.map((d) => d.burningLabels),
    trainingCheckpoints: allTrainCutoffs,
  });
  const finalAffModel = fitRegularizedLogisticModel({
    featureBlocks: cpData.map((d) => d.features),
    labelBlocks: cpData.map((d) => d.affectedLabels),
    trainingCheckpoints: allTrainCutoffs,
  });
  const burningThreshold =
    cpData.length > 0
      ? selectThresholdOnTrain(finalBurnModel, cpData, 'burning', burnThresholdCandidates)
      : 0.35;
  const pooledEvalBurnThreshold =
    foldBurnThresholds.length > 0
      ? round4(foldBurnThresholds.reduce((s, v) => s + v, 0) / foldBurnThresholds.length)
      : burningThreshold;

  const validationReport: B3CalibrationValidationReport = {
    calibrationScenario: CALIBRATION_SCENARIO,
    validationScheme: 'leave_one_checkpoint_out_cv',
    checkpointsEvaluated: cpData.map((d) => d.cutoffStep),
    burningPooledLoco: buildTargetValidationReport(
      pooledBurnProbs,
      pooledBurnLabels,
      pooledObsMask,
      pooledEvalBurnThreshold
    ),
    affectedPooledLoco: buildTargetValidationReport(
      pooledAffProbs,
      pooledAffLabels,
      pooledObsMask,
      affectedThreshold
    ),
    perCheckpointFolds,
    limitations: [
      `Calibration relies on a single calibration scenario (CAL01) with only ${cpData.length} temporally ordered checkpoints (${allTrainCutoffs.join(', ')}); LOCO-CV folds remain correlated because they share the same underlying CAL01 fire realization.`,
      'Local fuel-type, slope, and burnable-barrier rasters are not supplied for BLIND01/BLIND02; CAL01 burnable masks are never transferred to blind scenarios to prevent spatial leakage.',
      'Probabilities are calibrated empirically on CAL01 via L2-regularized logistic regression and should be interpreted as CAL01-calibrated likelihood estimates rather than out-of-distribution operational guarantees.',
    ],
  };

  return {
    parameters: {
      version: B3_CALIBRATION_VERSION,
      calibrationScenario: CALIBRATION_SCENARIO,
      burningModel: finalBurnModel,
      affectedModel: finalAffModel,
      burningThreshold,
      affectedThreshold,
      unknownUncertaintyThreshold,
    },
    validationReport,
  };
}

/**
 * Produces the complete 4,096-cell hidden wildfire state reconstruction for a single checkpoint.
 */
export function reconstructCellsFromCalibratedModel(options: {
  b2Bundle: CheckpointFusionBundle;
  prior: PhysicsPriorField;
  initialIgnitionCoord: GridCellCoord;
  parameters: B3CalibratedParameters;
}): {
  cells: ReconstructedCellEstimate[];
  summary: ReconstructedCheckpointSummary;
} {
  const { b2Bundle, prior, initialIgnitionCoord, parameters } = options;
  const featMat = extractCellFeatures(b2Bundle, prior, initialIgnitionCoord);
  const latestWx = prior.weatherTimeline[b2Bundle.cutoffStep];
  const wxResult = b2Bundle.weather;
  const lowDirConsensus =
    wxResult.windDirection.circularResultantLength !== null &&
    wxResult.windDirection.circularResultantLength < 0.45;

  const cells: ReconstructedCellEstimate[] = new Array(BLACKOUT_TOTAL_CELLS);

  let directlyObservedCells = 0;
  let spatiallyInferredCells = 0;
  let activeBurningCells = 0;
  let previouslyAffectedCells = 0;
  let unaffectedCells = 0;
  let unknownInsufficientEvidenceCells = 0;
  let expectedBurningAreaCells = 0;
  let expectedAffectedAreaCells = 0;
  let sumConf = 0;
  let sumUnc = 0;
  let sumUncObs = 0;
  let sumUncInf = 0;

  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    const x = i % BLACKOUT_GRID_SIZE;
    const y = Math.floor(i / BLACKOUT_GRID_SIZE);
    const cellId = formatCellIdFromCoords(x, y);
    const b2Cell = b2Bundle.thermalByCell[i];
    const hist = prior.historicalThermal[i];

    const isDirect = b2Cell.observationCount > 0;
    if (isDirect) directlyObservedCells++;
    else spatiallyInferredCells++;

    const pBurn = predictLogisticProbability(parameters.burningModel, featMat.features, i);
    const pAffRaw = predictLogisticProbability(parameters.affectedModel, featMat.features, i);
    const pAff = Math.max(pAffRaw, pBurn);
    const pPrevAff = Math.max(0, pAff - pBurn);

    expectedBurningAreaCells += pBurn;
    expectedAffectedAreaCells += pAff;

    // Epistemic + aleatoric uncertainty estimation (explicitly distinguishes unobserved from observed)
    const binaryEntropy = (p: number): number => {
      const pc = clamp(p, 1e-6, 1 - 1e-6);
      return -(pc * Math.log2(pc) + (1 - pc) * Math.log2(1 - pc)); // [0, 1]
    };
    const stateAmbiguity = Math.max(binaryEntropy(pBurn), binaryEntropy(pAff));

    const physReach = prior.physicsAffectedPrior[i];
    const neighDensity = prior.neighborObservationDensity[i];
    const distCells = featMat.distFromIgnition[i];
    const farOutsideEnvelope =
      physReach < 0.02 &&
      prior.upwindNeighborFireSupport[i] < 0.08 &&
      prior.neighborAffectedSupport[i] < 0.08 &&
      distCells > Math.max(12, b2Bundle.cutoffStep * 0.72);

    const lowConfidenceReasons: LowConfidenceReason[] = [];
    let epistemicUncertainty: number;

    if (isDirect) {
      // Directly observed cell: inherit B2 uncertainty moderated by recency and conflict
      epistemicUncertainty = b2Cell.uncertainty;
      if (b2Cell.freshness.minAgeSteps !== null && b2Cell.freshness.minAgeSteps > 8) {
        lowConfidenceReasons.push('stale_observations');
      }
      if (b2Cell.conflict.hasConflict) {
        lowConfidenceReasons.push('sensor_conflict');
      }
      if (b2Cell.contributingSources.length === 1) {
        lowConfidenceReasons.push('single_source_only');
      }
    } else {
      // Spatially inferred cell (NO usable direct observations)
      lowConfidenceReasons.push('unobserved_cell');
      if (b2Cell.totalEligiblePacketCount > 0) {
        lowConfidenceReasons.push('missing_or_rejected_packets_only');
      }
      // Unobserved cells near or inside the fire envelope carry high epistemic uncertainty;
      // unobserved cells far beyond the physically reachable front have moderate uncertainty
      // (still strictly higher than directly observed cool cells so absence of sensors is NEVER hidden).
      if (farOutsideEnvelope) {
        epistemicUncertainty = clamp(0.48 - 0.14 * neighDensity, 0.32, 0.52);
      } else {
        epistemicUncertainty = clamp(0.86 - 0.18 * neighDensity, 0.62, 0.94);
      }
    }

    if (stateAmbiguity > 0.75) {
      lowConfidenceReasons.push('transition_boundary_ambiguity');
    }
    if (lowDirConsensus && !farOutsideEnvelope) {
      lowConfidenceReasons.push('low_weather_directional_consensus');
    }
    if (!farOutsideEnvelope) {
      lowConfidenceReasons.push('unknown_local_fuel_or_barrier');
    }

    const uncertainty = clamp(
      0.62 * epistemicUncertainty + 0.38 * stateAmbiguity,
      0.04,
      0.99
    );
    const confidence = clamp(1 - uncertainty, 0.01, 0.96);

    // Four-way state classification that NEVER mistakes missing sensors for confirmed no-fire
    let stateClassification: ReconstructedCellState;
    if (pBurn >= parameters.burningThreshold) {
      stateClassification = 'active_burning';
      activeBurningCells++;
    } else if (pAff >= parameters.affectedThreshold) {
      stateClassification = 'previously_affected';
      previouslyAffectedCells++;
    } else if (
      !isDirect &&
      !farOutsideEnvelope &&
      uncertainty >= parameters.unknownUncertaintyThreshold
    ) {
      stateClassification = 'unknown_insufficient_evidence';
      unknownInsufficientEvidenceCells++;
    } else if (
      isDirect &&
      b2Cell.evidenceState === 'insufficient_evidence' &&
      !farOutsideEnvelope &&
      uncertainty >= parameters.unknownUncertaintyThreshold
    ) {
      stateClassification = 'unknown_insufficient_evidence';
      unknownInsufficientEvidenceCells++;
    } else {
      stateClassification = 'unaffected';
      unaffectedCells++;
    }

    sumConf += confidence;
    sumUnc += uncertainty;
    if (isDirect) sumUncObs += uncertainty;
    else sumUncInf += uncertainty;

    const reconstructionMethod = isDirect
      ? 'direct_b2_thermal_plus_spatiotemporal_physics_logistic'
      : 'anisotropic_wind_physics_prior_plus_neighbor_spatial_inference';

    cells[i] = {
      cellId,
      cellIndex: i,
      x,
      y,
      burningProbability: round4(pBurn),
      affectedProbability: round4(pAff),
      previouslyAffectedProbability: round4(pPrevAff),
      stateClassification,
      confidence: round4(confidence),
      uncertainty: round4(uncertainty),
      observationStatus: isDirect ? 'directly_observed' : 'spatially_inferred',
      directFusedThermalPct: b2Cell.fusedThermalPct,
      recentThermalPct:
        hist.recentWeightedThermalPct !== null ? round4(hist.recentWeightedThermalPct) : null,
      historicalPeakThermalPct:
        hist.historicalPeakThermalPct !== null ? round4(hist.historicalPeakThermalPct) : null,
      contributingObservationIds: [...b2Cell.provenance.contributingPacketIds],
      environmentalEvidence: {
        windSpeedMs: wxResult.windSpeed.fusedValue,
        windFromDeg: wxResult.windDirection.fusedValue,
        windBlowVectorCartesian:
          wxResult.windDirection.fusedValue !== null
            ? { dx: round4(latestWx.blowDx), dy: round4(latestWx.blowDy) }
            : null,
        temperatureC: wxResult.temperature.fusedValue,
        humidityPct: wxResult.humidity.fusedValue,
        atmosphericSpreadIndex: round4(latestWx.atmosphericSpreadIndex),
        upwindNeighborFireSupport: round4(prior.upwindNeighborFireSupport[i]),
        neighborAffectedSupport: round4(prior.neighborAffectedSupport[i]),
        physicsBurningPrior: round4(prior.physicsBurningPrior[i]),
        physicsAffectedPrior: round4(prior.physicsAffectedPrior[i]),
        estimatedArrivalStep:
          prior.estimatedArrivalStep[i] >= 0 ? prior.estimatedArrivalStep[i] : null,
        distanceFromIgnitionCells: round4(distCells),
      },
      reconstructionMethod,
      lowConfidenceReasons,
    };
  }

  return {
    cells,
    summary: {
      totalCells: BLACKOUT_TOTAL_CELLS,
      directlyObservedCells,
      spatiallyInferredCells,
      activeBurningCells,
      previouslyAffectedCells,
      unaffectedCells,
      unknownInsufficientEvidenceCells,
      expectedBurningAreaCells: round4(expectedBurningAreaCells),
      expectedAffectedAreaCells: round4(expectedAffectedAreaCells),
      meanConfidence: round4(sumConf / BLACKOUT_TOTAL_CELLS),
      meanUncertainty: round4(sumUnc / BLACKOUT_TOTAL_CELLS),
      meanUncertaintyObserved:
        directlyObservedCells > 0 ? round4(sumUncObs / directlyObservedCells) : 1,
      meanUncertaintyInferred:
        spatiallyInferredCells > 0 ? round4(sumUncInf / spatiallyInferredCells) : 0,
    },
  };
}
