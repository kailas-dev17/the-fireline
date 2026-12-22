import { formatCellIdFromCoords } from './cellMapping.ts';
import type { BlackoutDatasetService } from './datasetService.ts';
import type { BlackoutReconstructionService } from './b3ReconstructionService.ts';
import type { CalibrationRestrictionOptions } from './reliabilityModel.ts';
import {
  evaluateBinaryPredictions,
  predictLogisticProbability,
} from './b3StateModel.ts';
import {
  estimateCal01BurnSurvivalCurve,
  propagateForwardWildfirePhysics,
  type ForwardPropagationResult,
} from './b4PhysicsPropagation.ts';
import {
  BLACKOUT_GRID_SIZE,
  BLACKOUT_TOTAL_CELLS,
  type CalibrationTruthRecord,
} from './types.ts';
import type {
  LogisticModelWeights,
  ReconstructedCheckpointBundle,
  TargetValidationReport,
} from './b3Types.ts';
import type {
  ActiveBurningHorizonDiagnostic,
  B4CalibratedParameters,
  B4CalibrationValidationReport,
  B4CheckpointFoldValidation,
  CellForecastEstimate,
  EmpiricalBurnSurvivalCurve,
  ForecastCheckpointSummary,
  ForecastLowConfidenceReason,
} from './b4Types.ts';

export const B4_FEATURE_NAMES = [
  'physicsNewAffected3',
  'physicsNewAffected6',
  'physicsConditionalReach3',
  'physicsConditionalReach6',
  'physicsBurning3',
  'physicsBurning6',
  'upwindExposure3',
  'upwindExposure6',
  'perimeterRing30',
  'perimeterRing60',
  'currentAffectedProb',
  'currentUnaffectedProb',
  'currentBurningProb',
  'currentUncertainty',
  'distanceToFrontNorm',
  'localWindAlignment',
  'atmosphericSpreadIndex',
  'neighborAffectedSupport',
] as const;

export const B4_MODEL_VERSION = 'b4_phys_cohort_logistic_v1';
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

function binaryEntropy(p: number): number {
  const pc = clamp(p, 1e-6, 1 - 1e-6);
  return -(pc * Math.log2(pc) + (1 - pc) * Math.log2(1 - pc));
}

export interface B4FeatureMatrix {
  features: Float64Array; // [4096 * F]
  numFeatures: number;
  observedMask: Uint8Array;
}

export function extractB4ForecastFeatures(
  b3Bundle: ReconstructedCheckpointBundle,
  prop: ForwardPropagationResult
): B4FeatureMatrix {
  const F = B4_FEATURE_NAMES.length;
  const features = new Float64Array(BLACKOUT_TOTAL_CELLS * F);
  const observedMask = new Uint8Array(BLACKOUT_TOTAL_CELLS);

  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    const cell = b3Bundle.cells[i];
    observedMask[i] = cell.observationStatus === 'directly_observed' ? 1 : 0;

    const pAff = cell.affectedProbability;
    const pUnaff = Math.max(0, 1 - pAff);
    const pBurn = cell.burningProbability;
    const distNorm = clamp(prop.distanceToActiveFront[i] / 10, 0, 4);

    const off = i * F;
    features[off + 0] = prop.physicsNewAffected3[i];
    features[off + 1] = prop.physicsNewAffected6[i];
    features[off + 2] = prop.physicsConditionalReach3[i];
    features[off + 3] = prop.physicsConditionalReach6[i];
    features[off + 4] = prop.physicsBurning3[i];
    features[off + 5] = prop.physicsBurning6[i];
    features[off + 6] = prop.upwindExposure3[i];
    features[off + 7] = prop.upwindExposure6[i];
    features[off + 8] = prop.perimeterRing30[i];
    features[off + 9] = prop.perimeterRing60[i];
    features[off + 10] = pAff;
    features[off + 11] = pUnaff;
    features[off + 12] = pBurn;
    features[off + 13] = cell.uncertainty;
    features[off + 14] = distNorm;
    features[off + 15] = prop.localWindAlignment[i];
    features[off + 16] = prop.weather.atmosphericSpreadIndex;
    features[off + 17] = cell.environmentalEvidence.neighborAffectedSupport;
  }

  return { features, numFeatures: F, observedMask };
}

/**
 * Deterministic L2-regularized batch logistic regression for B4 horizon targets
 * (trained strictly on CAL01). Zero external dependencies, 100% reproducible.
 */
export function fitB4LogisticModel(options: {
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
    l2Lambda = 0.008,
    iterations = 340,
    learningRate = 2.2,
  } = options;

  const F = B4_FEATURE_NAMES.length;
  const totalSamples = labelBlocks.reduce((s, b) => s + b.length, 0);
  if (totalSamples === 0) {
    return {
      featureNames: B4_FEATURE_NAMES,
      bias: -2.5,
      weights: new Array<number>(F).fill(0),
      featureMeans: new Array<number>(F).fill(0),
      featureStds: new Array<number>(F).fill(1),
      l2Lambda,
      trainingCheckpoints: [...trainingCheckpoints],
    };
  }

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

  let posCount = 0;
  for (const lb of labelBlocks) {
    for (let r = 0; r < lb.length; r++) posCount += lb[r];
  }
  const baseRate = clamp(posCount / totalSamples, 0.005, 0.995);
  let bias = Math.log(baseRate / (1 - baseRate));
  const weights = new Array<number>(F).fill(0);
  const velW = new Array<number>(F).fill(0);
  let velB = 0;
  const gradW = new Array<number>(F).fill(0);
  const momentum = 0.78;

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

    const lr = learningRate * (0.20 + 0.80 * Math.cos((Math.PI * iter) / (2 * iterations)));
    velB = momentum * velB + (lr * gradB) / totalSamples;
    bias -= velB;
    for (let j = 0; j < F; j++) {
      const g = gradW[j] / totalSamples + l2Lambda * weights[j];
      velW[j] = momentum * velW[j] + lr * g;
      weights[j] -= velW[j];
    }
  }

  return {
    featureNames: B4_FEATURE_NAMES,
    bias: round4(bias),
    weights: weights.map(round4),
    featureMeans: means.map(round4),
    featureStds: stds.map(round4),
    l2Lambda,
    trainingCheckpoints: [...trainingCheckpoints],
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
 * Computes consistent 30m and 60m probabilities for a single cell given calibrated
 * logistic models, physics propagation priors, and empirical burn survival curve.
 *
 * Guarantees mathematical & physical invariants:
 *  - No-fire safety: zero reachable active fire => zero spurious new ignition
 *  - Already-affected exclusion: P(new_h) <= 1 - P(affected_now)
 *  - Horizon monotonicity: 0 <= P(new_30m) <= P(new_60m) <= 1 - P(affected_now)
 *  - Cumulative affected consistency: P(aff_now) <= P(aff_30m) <= P(aff_60m) <= 1
 *  - Active burning bounds: 0 <= P(burn_h) <= P(aff_h) <= 1
 */
function computeCellHorizonProbabilities(options: {
  cellIndex: number;
  b3Bundle: ReconstructedCheckpointBundle;
  prop: ForwardPropagationResult;
  featMat: B4FeatureMatrix;
  new30Model: LogisticModelWeights;
  new60Model: LogisticModelWeights;
  survivalCurve: EmpiricalBurnSurvivalCurve;
}): {
  pNew30: number;
  pNew60: number;
  pAff30: number;
  pAff60: number;
  pBurn30: number;
  pBurn60: number;
} {
  const { cellIndex: i, b3Bundle, prop, featMat, new30Model, new60Model, survivalCurve } = options;
  const cell = b3Bundle.cells[i];
  const pAff0 = clamp(cell.affectedProbability, 0, 1);
  const pBurn0 = clamp(Math.min(cell.burningProbability, pAff0), 0, 1);
  const unburnedCap = Math.max(0, 1 - pAff0);

  // Physical reachability gate prevents logistic intercept from hallucinating fire in no-fire grids
  const noFireGrid = prop.maxInitialBurningProb < 0.03 && prop.maxInitialAffectedProb < 0.05;
  if (noFireGrid) {
    return {
      pNew30: 0,
      pNew60: 0,
      pAff30: pAff0,
      pAff60: pAff0,
      pBurn30: 0,
      pBurn60: 0,
    };
  }

  const dist = prop.distanceToActiveFront[i];
  const reach3 = Math.max(prop.physicsConditionalReach3[i], prop.upwindExposure3[i] * 0.65);
  const reach6 = Math.max(prop.physicsConditionalReach6[i], prop.upwindExposure6[i] * 0.65);

  const gate3 = dist > 5.5 && reach3 < 0.015 ? clamp(reach3 / 0.015, 0, 1) : 1;
  const gate6 = dist > 8.5 && reach6 < 0.015 ? clamp(reach6 / 0.015, 0, 1) : 1;

  const rawNew30 = predictLogisticProbability(new30Model, featMat.features, i) * gate3;
  const rawNew60 = predictLogisticProbability(new60Model, featMat.features, i) * gate6;

  // Blend in physics spread scaling when environmental conditions are extreme relative to CAL01
  // (e.g., very high moisture/humidity damping or strong directional wind) so physical sensitivity is preserved
  const envSpreadRatio = clamp(prop.weather.atmosphericSpreadIndex / 0.85, 0.2, 1.8);
  const physMod = envSpreadRatio < 0.55 ? clamp(envSpreadRatio / 0.55, 0.25, 1) : 1;

  // Enforce strict already-affected exclusion and 30m <= 60m monotonicity
  const pNew30 = clamp(rawNew30 * physMod, 0, unburnedCap);
  const pNew60 = clamp(Math.max(rawNew60 * physMod, pNew30), pNew30, unburnedCap);

  const pAff30 = clamp(pAff0 + pNew30, pAff0, 1);
  const pAff60 = clamp(pAff0 + pNew60, pAff30, 1);

  // Active burning decomposition via CAL01 empirical survival curve (mutually exclusive events):
  //   At t+3 (30m): (already burning at t & survives 3 steps) + (newly ignited in (t, t+3] & still burning)
  //   At t+6 (60m): (already burning at t & survives 6 steps)
  //               + (newly ignited in (t, t+3] & survives to age 3..5)
  //               + (newly ignited in (t+3, t+6] & still burning at age 0..2)
  const S = survivalCurve.stepSurvivalTable;
  let sRem3 = survivalCurve.remainingSurvival3Steps;
  let sRem6 = survivalCurve.remainingSurvival6Steps;

  const estArr = cell.environmentalEvidence.estimatedArrivalStep;
  if (estArr !== null && estArr <= b3Bundle.cutoffStep) {
    const estAge = clamp(Math.round(b3Bundle.cutoffStep - estArr), 0, 7);
    const sCur = S[estAge] ?? 0;
    const ageBased3 = sCur > 1e-4 ? clamp((S[estAge + 3] ?? 0) / sCur, 0, 0.92) : 0;
    const ageBased6 = sCur > 1e-4 ? clamp((S[estAge + 6] ?? 0) / sCur, 0, 0.45) : 0;
    sRem3 = 0.5 * sRem3 + 0.5 * ageBased3;
    sRem6 = 0.5 * sRem6 + 0.5 * ageBased6;
  }

  const pBurn30 = clamp(
    pBurn0 * sRem3 + pNew30 * survivalCurve.survivalAge0to2,
    0,
    pAff30
  );
  const deltaNew3to6 = Math.max(0, pNew60 - pNew30);
  const pBurn60 = clamp(
    pBurn0 * sRem6 +
      pNew30 * survivalCurve.survivalAge3to5 +
      deltaNew3to6 * survivalCurve.survivalAge0to2,
    0,
    pAff60
  );

  return { pNew30, pNew60, pAff30, pAff60, pBurn30, pBurn60 };
}

/**
 * Calibrates Stage B4 forecast parameters STRICTLY on CAL01 and validates via
 * Leave-One-Checkpoint-Out Cross-Validation (LOCO-CV) across CAL01 checkpoints.
 *
 * Also executes exact causal 120-minute (12-step) active-burning forward validation
 * across consecutive CAL01 checkpoint pairs (18->30, 30->42, 42->54, 54->66), and
 * explicitly documents the absence of direct burning_3 / burning_6 columns in calibration_truth.csv.
 */
export function calibrateAndValidateB4OnCal01(
  datasetService: BlackoutDatasetService,
  reconstructionService: BlackoutReconstructionService,
  reconstructCached: (scenarioId: string, cutoffStep: number) => ReconstructedCheckpointBundle,
  restrictions?: CalibrationRestrictionOptions
): {
  parameters: B4CalibratedParameters;
  validationReport: B4CalibrationValidationReport;
} {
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

  const truthByCutoff = new Map<number, CalibrationTruthRecord[]>();
  for (const cp of calCheckpoints) {
    const cutoff = cp.cutoff_step!;
    const rows = datasetService.getCalibrationTruth(CALIBRATION_SCENARIO, cutoff);
    if (rows.length > 0) truthByCutoff.set(cutoff, rows);
  }

  const survivalCurve = estimateCal01BurnSurvivalCurve(
    truthByCutoff,
    restrictions?.allowedCalibrationCutoffs
  );

  interface CalB4CheckpointData {
    cutoffStep: number;
    b3Bundle: ReconstructedCheckpointBundle;
    prop: ForwardPropagationResult;
    featMat: B4FeatureMatrix;
    burningNowLabels: Uint8Array;
    affectedNowLabels: Uint8Array;
    new3Labels: Uint8Array;
    new6Labels: Uint8Array;
    cumAff3Labels: Uint8Array;
    cumAff6Labels: Uint8Array;
  }

  const cpData: CalB4CheckpointData[] = [];
  for (const cp of calCheckpoints) {
    const cutoff = cp.cutoff_step!;
    const truthRows = truthByCutoff.get(cutoff);
    if (!truthRows || truthRows.length === 0) continue;

    const b3Bundle = reconstructCached(CALIBRATION_SCENARIO, cutoff);
    const prop = propagateForwardWildfirePhysics({
      cells: b3Bundle.cells,
      weather: b3Bundle.weatherAtCutoff,
      cutoffStep: cutoff,
      survivalCurve,
      horizonSteps: 6,
    });
    const featMat = extractB4ForecastFeatures(b3Bundle, prop);

    const burningNowLabels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const affectedNowLabels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const new3Labels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const new6Labels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const cumAff3Labels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const cumAff6Labels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    let validCount = 0;

    for (const tr of truthRows) {
      if (!tr.valid || !tr.cellCoord) continue;
      validCount++;
      const ci = tr.cellCoord.index;
      const bNow = tr.burning_now === 1 ? 1 : 0;
      const aNow = tr.affected_now === 1 ? 1 : 0;
      const n3 = tr.new_affected_3 === 1 ? 1 : 0;
      const n6 = tr.new_affected_6 === 1 ? 1 : 0;
      burningNowLabels[ci] = bNow;
      affectedNowLabels[ci] = aNow;
      new3Labels[ci] = n3;
      new6Labels[ci] = n6;
      cumAff3Labels[ci] = aNow === 1 || n3 === 1 ? 1 : 0;
      cumAff6Labels[ci] = aNow === 1 || n6 === 1 ? 1 : 0;
    }

    if (validCount > 0) {
      cpData.push({
        cutoffStep: cutoff,
        b3Bundle,
        prop,
        featMat,
        burningNowLabels,
        affectedNowLabels,
        new3Labels,
        new6Labels,
        cumAff3Labels,
        cumAff6Labels,
      });
    }
  }

  const selectThresholdOnTrain = (
    trainBlocks: readonly CalB4CheckpointData[],
    new30Model: LogisticModelWeights,
    new60Model: LogisticModelWeights,
    target: 'new3' | 'new6',
    candidates: readonly number[]
  ): number => {
    const trainProbs: number[] = [];
    const trainLabels: number[] = [];
    for (const blk of trainBlocks) {
      const lbs = target === 'new3' ? blk.new3Labels : blk.new6Labels;
      for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
        const res = computeCellHorizonProbabilities({
          cellIndex: i,
          b3Bundle: blk.b3Bundle,
          prop: blk.prop,
          featMat: blk.featMat,
          new30Model,
          new60Model,
          survivalCurve,
        });
        trainProbs.push(target === 'new3' ? res.pNew30 : res.pNew60);
        trainLabels.push(lbs[i]);
      }
    }
    let bestT = candidates[0];
    let bestF1 = -1;
    for (const t of candidates) {
      const f1 = evaluateBinaryPredictions(trainProbs, trainLabels, t).metrics.f1Score;
      if (f1 > bestF1) {
        bestF1 = f1;
        bestT = t;
      }
    }
    return bestT;
  };

  const newThresholdCandidates = [0.10, 0.13, 0.16, 0.19, 0.22, 0.26, 0.30, 0.35, 0.40, 0.45];
  const cumAffectedThreshold = 0.50;

  const perCheckpointFolds: B4CheckpointFoldValidation[] = [];
  const pooledNew3Probs: number[] = [];
  const pooledNew3Labels: number[] = [];
  const pooledNew6Probs: number[] = [];
  const pooledNew6Labels: number[] = [];
  const pooledCum3Probs: number[] = [];
  const pooledCum3Labels: number[] = [];
  const pooledCum6Probs: number[] = [];
  const pooledCum6Labels: number[] = [];
  const pooledObsMask: number[] = [];
  const foldT3List: number[] = [];
  const foldT6List: number[] = [];
  const burningDiagnostics: ActiveBurningHorizonDiagnostic[] = [];

  if (cpData.length >= 2) {
    for (let holdIdx = 0; holdIdx < cpData.length; holdIdx++) {
      const held = cpData[holdIdx];
      const train = cpData.filter((_, idx) => idx !== holdIdx);
      const trainCutoffs = train.map((t) => t.cutoffStep);

      const foldNew30Model = fitB4LogisticModel({
        featureBlocks: train.map((t) => t.featMat.features),
        labelBlocks: train.map((t) => t.new3Labels),
        trainingCheckpoints: trainCutoffs,
      });
      const foldNew60Model = fitB4LogisticModel({
        featureBlocks: train.map((t) => t.featMat.features),
        labelBlocks: train.map((t) => t.new6Labels),
        trainingCheckpoints: trainCutoffs,
      });

      const foldT3 = selectThresholdOnTrain(
        train,
        foldNew30Model,
        foldNew60Model,
        'new3',
        newThresholdCandidates
      );
      const foldT6 = selectThresholdOnTrain(
        train,
        foldNew30Model,
        foldNew60Model,
        'new6',
        newThresholdCandidates
      );
      foldT3List.push(foldT3);
      foldT6List.push(foldT6);

      const fNew3P = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const fNew6P = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const fCum3P = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const fCum6P = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const fNew3L = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const fNew6L = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const fCum3L = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const fCum6L = new Array<number>(BLACKOUT_TOTAL_CELLS);
      const fObs = new Array<number>(BLACKOUT_TOTAL_CELLS);

      let expBurnCur = 0;
      let expBurn30 = 0;
      let expBurn60 = 0;
      let trueBurnCur = 0;
      let sumB30OnNew3 = 0;
      let cntNew3 = 0;
      let sumB60OnNew6 = 0;
      let cntNew6 = 0;
      let sumB30OnInterior = 0;
      let sumB60OnInterior = 0;
      let cntInterior = 0;

      for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
        const pred = computeCellHorizonProbabilities({
          cellIndex: i,
          b3Bundle: held.b3Bundle,
          prop: held.prop,
          featMat: held.featMat,
          new30Model: foldNew30Model,
          new60Model: foldNew60Model,
          survivalCurve,
        });

        fNew3P[i] = pred.pNew30;
        fNew6P[i] = pred.pNew60;
        fCum3P[i] = pred.pAff30;
        fCum6P[i] = pred.pAff60;
        fNew3L[i] = held.new3Labels[i];
        fNew6L[i] = held.new6Labels[i];
        fCum3L[i] = held.cumAff3Labels[i];
        fCum6L[i] = held.cumAff6Labels[i];
        fObs[i] = held.featMat.observedMask[i];

        pooledNew3Probs.push(pred.pNew30);
        pooledNew3Labels.push(held.new3Labels[i]);
        pooledNew6Probs.push(pred.pNew60);
        pooledNew6Labels.push(held.new6Labels[i]);
        pooledCum3Probs.push(pred.pAff30);
        pooledCum3Labels.push(held.cumAff3Labels[i]);
        pooledCum6Probs.push(pred.pAff60);
        pooledCum6Labels.push(held.cumAff6Labels[i]);
        pooledObsMask.push(held.featMat.observedMask[i]);

        expBurnCur += held.b3Bundle.cells[i].burningProbability;
        expBurn30 += pred.pBurn30;
        expBurn60 += pred.pBurn60;
        trueBurnCur += held.burningNowLabels[i];
        if (held.new3Labels[i] === 1) {
          sumB30OnNew3 += pred.pBurn30;
          cntNew3++;
        }
        if (held.new6Labels[i] === 1) {
          sumB60OnNew6 += pred.pBurn60;
          cntNew6++;
        }
        if (held.affectedNowLabels[i] === 1 && held.burningNowLabels[i] === 0) {
          sumB30OnInterior += pred.pBurn30;
          sumB60OnInterior += pred.pBurn60;
          cntInterior++;
        }
      }

      burningDiagnostics.push({
        cutoffStep: held.cutoffStep,
        expectedBurningCurrent: round4(expBurnCur),
        expectedBurning30m: round4(expBurn30),
        expectedBurning60m: round4(expBurn60),
        trueBurningCurrent: trueBurnCur,
        meanBurnProb30OnTrueNew3: cntNew3 > 0 ? round4(sumB30OnNew3 / cntNew3) : 0,
        meanBurnProb30OnAlreadyBurnedOutInterior:
          cntInterior > 0 ? round4(sumB30OnInterior / cntInterior) : 0,
        meanBurnProb60OnTrueNew6: cntNew6 > 0 ? round4(sumB60OnNew6 / cntNew6) : 0,
        meanBurnProb60OnAlreadyBurnedOutInterior:
          cntInterior > 0 ? round4(sumB60OnInterior / cntInterior) : 0,
      });

      perCheckpointFolds.push({
        heldOutCutoffStep: held.cutoffStep,
        trainingCutoffs: trainCutoffs,
        newAffected30m: buildTargetValidationReport(fNew3P, fNew3L, fObs, foldT3),
        newAffected60m: buildTargetValidationReport(fNew6P, fNew6L, fObs, foldT6),
        cumulativeAffected30m: buildTargetValidationReport(
          fCum3P,
          fCum3L,
          fObs,
          cumAffectedThreshold
        ),
        cumulativeAffected60m: buildTargetValidationReport(
          fCum6P,
          fCum6L,
          fObs,
          cumAffectedThreshold
        ),
      });
    }
  }

  // Exact causal 120-minute (12-step) future active-burning validation on consecutive CAL01 pairs
  // (e.g., 18->30, 30->42, 42->54, 54->66) where exact future burning_now truth exists
  const burn120Pairs: Array<{ fromCutoffStep: number; toTargetStep: number }> = [];
  const burn120Probs: number[] = [];
  const burn120Labels: number[] = [];
  const burn120ObsMask: number[] = [];

  for (let idxA = 0; idxA < cpData.length - 1; idxA++) {
    const src = cpData[idxA];
    const dst = cpData[idxA + 1];
    const deltaSteps = dst.cutoffStep - src.cutoffStep;
    if (deltaSteps <= 0) continue;

    // Strictly causal propagation from src.cutoffStep forward by deltaSteps (no future observations!)
    const propLong = propagateForwardWildfirePhysics({
      cells: src.b3Bundle.cells,
      weather: src.b3Bundle.weatherAtCutoff,
      cutoffStep: src.cutoffStep,
      survivalCurve,
      horizonSteps: deltaSteps,
    });
    burn120Pairs.push({ fromCutoffStep: src.cutoffStep, toTargetStep: dst.cutoffStep });
    for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
      burn120Probs.push(propLong.physicsBurningFinal[i]);
      burn120Labels.push(dst.burningNowLabels[i]);
      burn120ObsMask.push(src.featMat.observedMask[i]);
    }
  }

  // Fit final CAL01 deployment models across all CAL01 checkpoints
  const allTrainCutoffs = cpData.map((d) => d.cutoffStep);
  const finalNew30Model = fitB4LogisticModel({
    featureBlocks: cpData.map((d) => d.featMat.features),
    labelBlocks: cpData.map((d) => d.new3Labels),
    trainingCheckpoints: allTrainCutoffs,
  });
  const finalNew60Model = fitB4LogisticModel({
    featureBlocks: cpData.map((d) => d.featMat.features),
    labelBlocks: cpData.map((d) => d.new6Labels),
    trainingCheckpoints: allTrainCutoffs,
  });

  const newAffected30Threshold =
    cpData.length > 0
      ? selectThresholdOnTrain(
          cpData,
          finalNew30Model,
          finalNew60Model,
          'new3',
          newThresholdCandidates
        )
      : 0.22;
  const newAffected60Threshold =
    cpData.length > 0
      ? selectThresholdOnTrain(
          cpData,
          finalNew30Model,
          finalNew60Model,
          'new6',
          newThresholdCandidates
        )
      : 0.24;

  const pooledT3 =
    foldT3List.length > 0
      ? round4(foldT3List.reduce((s, v) => s + v, 0) / foldT3List.length)
      : newAffected30Threshold;
  const pooledT6 =
    foldT6List.length > 0
      ? round4(foldT6List.reduce((s, v) => s + v, 0) / foldT6List.length)
      : newAffected60Threshold;

  const b3BurnT = reconstructionService.getCalibratedParameters().burningThreshold;
  const burning30Threshold = round4(clamp(b3BurnT, 0.16, 0.30));
  const burning60Threshold = round4(clamp(b3BurnT, 0.16, 0.30));

  const validationReport: B4CalibrationValidationReport = {
    calibrationScenario: CALIBRATION_SCENARIO,
    validationScheme: 'leave_one_checkpoint_out_cv',
    checkpointsEvaluated: allTrainCutoffs,
    newAffected30mPooledLoco: buildTargetValidationReport(
      pooledNew3Probs,
      pooledNew3Labels,
      pooledObsMask,
      pooledT3
    ),
    newAffected60mPooledLoco: buildTargetValidationReport(
      pooledNew6Probs,
      pooledNew6Labels,
      pooledObsMask,
      pooledT6
    ),
    cumulativeAffected30mPooledLoco: buildTargetValidationReport(
      pooledCum3Probs,
      pooledCum3Labels,
      pooledObsMask,
      cumAffectedThreshold
    ),
    cumulativeAffected60mPooledLoco: buildTargetValidationReport(
      pooledCum6Probs,
      pooledCum6Labels,
      pooledObsMask,
      cumAffectedThreshold
    ),
    perCheckpointFolds,
    activeBurning120mCausalValidation: {
      evaluatedPairs: burn120Pairs,
      metrics: buildTargetValidationReport(
        burn120Probs,
        burn120Labels,
        burn120ObsMask,
        burning30Threshold
      ),
      note:
        'Evaluates pure causal forward physics-survival propagation over 12 steps (120 min) from cutoff t to true burning_now at t+12 using ONLY observations available by t; serves as a conservative upper-bound difficulty check on active-burning trajectory dynamics because weather shifts across 120 minutes are unobservable at t.',
    },
    activeBurningHorizonDiagnostics: {
      directTruthAvailableAt30m60m: false,
      explanation:
        'datasets/blackout/calibration_truth.csv supplies direct binary truth for burning_now, affected_now, new_affected_3 (30m), and new_affected_6 (60m), but does not include burning_at_30m or burning_at_60m columns. Therefore 30m and 60m active-burning probabilities are computed via exact mutually exclusive survival + calibrated-ignition decomposition using CAL01 empirical burnout survival (mean active duration ~' +
        survivalCurve.meanBurnDurationSteps +
        ' steps), and must NOT be described as directly ground-truth-validated at 30m/60m.',
      perCheckpoint: burningDiagnostics,
    },
    empiricalBurnSurvivalCurve: survivalCurve,
    limitations: [
      `Calibration uses a single wildfire trajectory (CAL01) with only ${cpData.length} temporally correlated checkpoints (${allTrainCutoffs.join(', ')}); LOCO-CV prevents same-checkpoint leakage but cannot test cross-scenario generalization.`,
      'Future weather shifts (such as sudden wind reversals occurring after cutoff_step) cannot be known causally at cutoff_step; holding cutoff weather forward causes directional spread errors whenever winds rotate during the 30–60 minute horizon.',
      'datasets/blackout/calibration_truth.csv does not provide ground-truth active-burning labels at t+3 (30m) or t+6 (60m); 30m/60m active-burning probabilities rely on CAL01-calibrated new_affected_3/6 models combined with CAL01 12-step empirical burnout survival.',
      'Local fuel-type, elevation/slope, and non-burnable barrier rasters are unavailable for BLIND01 and BLIND02; CAL01 burnable masks are never transferred to blind scenarios.',
      'Probabilities are CAL01-calibrated estimates rather than out-of-distribution operationally certified risk guarantees.',
    ],
  };

  return {
    parameters: {
      version: B4_MODEL_VERSION,
      calibrationScenario: CALIBRATION_SCENARIO,
      newAffected30Model: finalNew30Model,
      newAffected60Model: finalNew60Model,
      newAffected30Threshold,
      newAffected60Threshold,
      burning30Threshold,
      burning60Threshold,
      survivalCurve,
    },
    validationReport,
  };
}

/**
 * Generates the complete 4,096-cell probabilistic 30m and 60m forecast for a checkpoint.
 */
export function forecastCellsFromCalibratedModel(options: {
  b3Bundle: ReconstructedCheckpointBundle;
  parameters: B4CalibratedParameters;
}): {
  cells: CellForecastEstimate[];
  summary: ForecastCheckpointSummary;
  propagation: ForwardPropagationResult;
} {
  const { b3Bundle, parameters } = options;

  const prop = propagateForwardWildfirePhysics({
    cells: b3Bundle.cells,
    weather: b3Bundle.weatherAtCutoff,
    cutoffStep: b3Bundle.cutoffStep,
    survivalCurve: parameters.survivalCurve,
    horizonSteps: 6,
  });
  const featMat = extractB4ForecastFeatures(b3Bundle, prop);
  const wx = prop.weather;
  const wxRaw = b3Bundle.weatherAtCutoff;

  const cells: CellForecastEstimate[] = new Array(BLACKOUT_TOTAL_CELLS);

  let directlyObservedCells = 0;
  let spatiallyInferredCells = 0;
  let expectedCurrentBurningAreaCells = 0;
  let expectedCurrentAffectedAreaCells = 0;
  let expectedBurningArea30mCells = 0;
  let expectedBurningArea60mCells = 0;
  let expectedNewlyAffectedArea30mCells = 0;
  let expectedNewlyAffectedArea60mCells = 0;
  let expectedAffectedArea30mCells = 0;
  let expectedAffectedArea60mCells = 0;
  let predictedBurningCells30m = 0;
  let predictedBurningCells60m = 0;
  let predictedNewlyAffectedCells30m = 0;
  let predictedNewlyAffectedCells60m = 0;
  let sumConf30 = 0;
  let sumUnc30 = 0;
  let sumConf60 = 0;
  let sumUnc60 = 0;

  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    const x = i % BLACKOUT_GRID_SIZE;
    const y = Math.floor(i / BLACKOUT_GRID_SIZE);
    const cellId = formatCellIdFromCoords(x, y);
    const cur = b3Bundle.cells[i];

    if (cur.observationStatus === 'directly_observed') directlyObservedCells++;
    else spatiallyInferredCells++;

    const pred = computeCellHorizonProbabilities({
      cellIndex: i,
      b3Bundle,
      prop,
      featMat,
      new30Model: parameters.newAffected30Model,
      new60Model: parameters.newAffected60Model,
      survivalCurve: parameters.survivalCurve,
    });

    const pNew30 = round4(pred.pNew30);
    // Guarantee rounded monotonicity: 0 <= pNew30 <= pNew60 <= 1 - curAff
    const maxNewRounded = round4(Math.max(0, 1 - cur.affectedProbability));
    const pNew30Safe = Math.min(pNew30, maxNewRounded);
    const pNew60Safe = Math.min(Math.max(round4(pred.pNew60), pNew30Safe), maxNewRounded);
    const pAff30 = round4(clamp(cur.affectedProbability + pNew30Safe, cur.affectedProbability, 1));
    const pAff60 = round4(clamp(cur.affectedProbability + pNew60Safe, pAff30, 1));
    const pBurn30 = round4(clamp(pred.pBurn30, 0, pAff30));
    const pBurn60 = round4(clamp(pred.pBurn60, 0, pAff60));

    // Uncertainty propagation: combine current state uncertainty, horizon growth, weather ambiguity, and forecast entropy
    const farUnreached =
      prop.distanceToActiveFront[i] > 10 &&
      prop.physicsConditionalReach6[i] < 0.01 &&
      cur.affectedProbability < 0.05;

    const weatherPenalty =
      (wx.hasMissingWeatherVariables ? 0.10 : 0) + (wx.lowDirectionalConsensus ? 0.09 : 0);
    const horizonEpistemic30 = farUnreached ? 0.04 : 0.11 + weatherPenalty * 0.7;
    const horizonEpistemic60 = farUnreached ? 0.08 : 0.21 + weatherPenalty;

    const aleatoric30 = Math.max(binaryEntropy(pBurn30), binaryEntropy(pNew30Safe));
    const aleatoric60 = Math.max(binaryEntropy(pBurn60), binaryEntropy(pNew60Safe));

    const epistemic30 = clamp(cur.uncertainty * 0.82 + horizonEpistemic30, 0.06, 0.96);
    const epistemic60 = clamp(
      Math.max(epistemic30 + (farUnreached ? 0.03 : 0.07), cur.uncertainty * 0.85 + horizonEpistemic60),
      epistemic30,
      0.98
    );

    const uncertainty30m = round4(clamp(0.62 * epistemic30 + 0.38 * aleatoric30, 0.06, 0.99));
    const uncertainty60m = round4(
      clamp(Math.max(uncertainty30m, 0.62 * epistemic60 + 0.38 * aleatoric60), uncertainty30m, 0.99)
    );
    const confidence30m = round4(clamp(1 - uncertainty30m, 0.01, 0.94));
    const confidence60m = round4(clamp(1 - uncertainty60m, 0.01, confidence30m));
    const uncertainty = round4(0.45 * uncertainty30m + 0.55 * uncertainty60m);
    const confidence = round4(clamp(1 - uncertainty, 0.01, 0.94));

    const lowConfidenceReasons: ForecastLowConfidenceReason[] = [];
    if (cur.observationStatus === 'spatially_inferred') {
      lowConfidenceReasons.push('unobserved_current_state');
    }
    if (cur.uncertainty >= 0.65) {
      lowConfidenceReasons.push('high_current_state_uncertainty');
    }
    if (cur.lowConfidenceReasons.includes('sensor_conflict')) {
      lowConfidenceReasons.push('sensor_conflict_at_cutoff');
    }
    if (wx.lowDirectionalConsensus && !farUnreached) {
      lowConfidenceReasons.push('low_weather_directional_consensus');
    }
    if (wx.hasMissingWeatherVariables) {
      lowConfidenceReasons.push('missing_weather_variables');
    }
    if (!farUnreached) {
      lowConfidenceReasons.push('horizon_amplified_uncertainty');
      lowConfidenceReasons.push('unknown_local_fuel_or_barrier');
    }
    if (Math.max(aleatoric30, aleatoric60) > 0.75) {
      lowConfidenceReasons.push('boundary_transition_ambiguity');
    }

    const localDx = prop.localSpreadDx[i];
    const localDy = prop.localSpreadDy[i];
    const hasLocalVec = Math.hypot(localDx, localDy) > 1e-4;
    const localBearing = hasLocalVec
      ? round4(((Math.atan2(localDx, localDy) * 180) / Math.PI + 360) % 360)
      : wxRaw.windDirection.fusedValue !== null
        ? wx.spreadBearingDeg
        : null;

    expectedCurrentBurningAreaCells += cur.burningProbability;
    expectedCurrentAffectedAreaCells += cur.affectedProbability;
    expectedBurningArea30mCells += pBurn30;
    expectedBurningArea60mCells += pBurn60;
    expectedNewlyAffectedArea30mCells += pNew30Safe;
    expectedNewlyAffectedArea60mCells += pNew60Safe;
    expectedAffectedArea30mCells += pAff30;
    expectedAffectedArea60mCells += pAff60;

    if (pBurn30 >= parameters.burning30Threshold) predictedBurningCells30m++;
    if (pBurn60 >= parameters.burning60Threshold) predictedBurningCells60m++;
    if (pNew30Safe >= parameters.newAffected30Threshold) predictedNewlyAffectedCells30m++;
    if (pNew60Safe >= parameters.newAffected60Threshold) predictedNewlyAffectedCells60m++;

    sumConf30 += confidence30m;
    sumUnc30 += uncertainty30m;
    sumConf60 += confidence60m;
    sumUnc60 += uncertainty60m;

    cells[i] = {
      cellId,
      cellIndex: i,
      x,
      y,
      currentState: cur.stateClassification,
      currentBurningProbability: cur.burningProbability,
      currentAffectedProbability: cur.affectedProbability,
      currentObservationStatus: cur.observationStatus,
      burningProbability30m: pBurn30,
      burningProbability60m: pBurn60,
      newlyAffectedProbability30m: pNew30Safe,
      newlyAffectedProbability60m: pNew60Safe,
      expectedAffectedProbability30m: pAff30,
      expectedAffectedProbability60m: pAff60,
      confidence30m,
      uncertainty30m,
      confidence60m,
      uncertainty60m,
      confidence,
      uncertainty,
      predictedSpreadDirection: {
        blowVectorCartesian:
          wxRaw.windDirection.fusedValue !== null
            ? { dx: round4(wx.blowDx), dy: round4(wx.blowDy) }
            : null,
        dominantSpreadBearingDeg: localBearing,
        localFrontAdvanceVector: hasLocalVec
          ? { dx: round4(localDx), dy: round4(localDy) }
          : null,
        windAlignmentScore: round4(prop.localWindAlignment[i]),
      },
      contributingEvidence: {
        currentBurningProbability: cur.burningProbability,
        currentAffectedProbability: cur.affectedProbability,
        currentObservationStatus: cur.observationStatus,
        currentUncertainty: cur.uncertainty,
        directFusedThermalPct: cur.directFusedThermalPct,
        windSpeedMs: wxRaw.windSpeed.fusedValue,
        windFromDeg: wxRaw.windDirection.fusedValue,
        temperatureC: wxRaw.temperature.fusedValue,
        humidityPct: wxRaw.humidity.fusedValue,
        atmosphericSpreadIndex: wx.atmosphericSpreadIndex,
        fuelMoistureProxyPct: wx.fuelMoistureProxyPct,
        physicsNewAffected30Prior: round4(prop.physicsNewAffected3[i]),
        physicsNewAffected60Prior: round4(prop.physicsNewAffected6[i]),
        physicsBurning30Prior: round4(prop.physicsBurning3[i]),
        physicsBurning60Prior: round4(prop.physicsBurning6[i]),
        upwindActiveFireExposure30: round4(prop.upwindExposure3[i]),
        upwindActiveFireExposure60: round4(prop.upwindExposure6[i]),
        distanceToActiveFrontCells: round4(prop.distanceToActiveFront[i]),
        contributingObservationIds: [...cur.contributingObservationIds],
      },
      lowConfidenceReasons,
      forecastMethod:
        'causal_anisotropic_cohort_physics_plus_cal01_logistic_and_empirical_burn_survival',
    };
  }

  const summary: ForecastCheckpointSummary = {
    totalCells: BLACKOUT_TOTAL_CELLS,
    directlyObservedCells,
    spatiallyInferredCells,
    expectedCurrentBurningAreaCells: round4(expectedCurrentBurningAreaCells),
    expectedCurrentAffectedAreaCells: round4(expectedCurrentAffectedAreaCells),
    expectedBurningArea30mCells: round4(expectedBurningArea30mCells),
    expectedBurningArea60mCells: round4(expectedBurningArea60mCells),
    expectedNewlyAffectedArea30mCells: round4(expectedNewlyAffectedArea30mCells),
    expectedNewlyAffectedArea60mCells: round4(expectedNewlyAffectedArea60mCells),
    expectedAffectedArea30mCells: round4(expectedAffectedArea30mCells),
    expectedAffectedArea60mCells: round4(expectedAffectedArea60mCells),
    predictedBurningCells30m,
    predictedBurningCells60m,
    predictedNewlyAffectedCells30m,
    predictedNewlyAffectedCells60m,
    meanConfidence30m: round4(sumConf30 / BLACKOUT_TOTAL_CELLS),
    meanUncertainty30m: round4(sumUnc30 / BLACKOUT_TOTAL_CELLS),
    meanConfidence60m: round4(sumConf60 / BLACKOUT_TOTAL_CELLS),
    meanUncertainty60m: round4(sumUnc60 / BLACKOUT_TOTAL_CELLS),
    dominantWindBlowVectorCartesian:
      wxRaw.windDirection.fusedValue !== null
        ? { dx: round4(wx.blowDx), dy: round4(wx.blowDy) }
        : null,
    dominantSpreadBearingDeg:
      wxRaw.windDirection.fusedValue !== null ? wx.spreadBearingDeg : null,
  };

  return { cells, summary, propagation: prop };
}
