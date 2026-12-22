import type { BlackoutDatasetService } from './datasetService.ts';
import {
  createBlackoutFusionService,
  type BlackoutFusionService,
} from './fusionService.ts';
import {
  createBlackoutReconstructionService,
  type BlackoutReconstructionService,
} from './b3ReconstructionService.ts';
import {
  estimateCal01BurnSurvivalCurve,
  propagateForwardWildfirePhysics,
  type ForwardPropagationResult,
} from './b4PhysicsPropagation.ts';
import {
  B4_MODEL_VERSION,
  extractB4ForecastFeatures,
  fitB4LogisticModel,
  forecastCellsFromCalibratedModel,
  type B4FeatureMatrix,
} from './b4ForecastModel.ts';
import {
  B5_BASELINE_DESCRIPTORS,
  assertCal01OnlyValidation,
  assertTemporalCausality,
  computeB5BinaryMetrics,
  computeB5MetricDelta,
  computeB5StratifiedMetrics,
} from './b5Metrics.ts';
import {
  BLACKOUT_TOTAL_CELLS,
  EXPECTED_FORECAST_HORIZON_1_STEPS,
  EXPECTED_FORECAST_HORIZON_2_STEPS,
  type CalibrationTruthRecord,
} from './types.ts';
import type { ReconstructedCheckpointBundle } from './b3Types.ts';
import type { B4CalibratedParameters, EmpiricalBurnSurvivalCurve } from './b4Types.ts';
import type {
  B5BaselineCellPrediction,
  B5BaselineCheckpointForecast,
  B5BaselineComparisonReport,
  B5BaselineId,
  B5BaselineTableRow,
  B5BaselineTargetComparison,
  B5EvaluationTargetKey,
  B5HorizonKey,
  B5PerCheckpointBaselineComparison,
  B5ReliabilityDiagramSeries,
  B5StratifiedMetricBundle,
  B5TemporalCausalityAudit,
} from './b5Types.ts';

const CALIBRATION_SCENARIO = 'CAL01' as const;
const UNCALIBRATED_PHYSICS_NEW_THRESHOLD = 0.2;
const CUMULATIVE_AFFECTED_THRESHOLD = 0.5;
const BURNING_120M_THRESHOLD = 0.18;
const NEW_THRESHOLD_CANDIDATES = [0.1, 0.13, 0.16, 0.19, 0.22, 0.26, 0.3, 0.35, 0.4, 0.45];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

function toTemporalAudit(b3Bundle: ReconstructedCheckpointBundle): B5TemporalCausalityAudit {
  const audit: B5TemporalCausalityAudit = {
    enforcedRule: b3Bundle.temporalIntegrity.enforcedRule,
    scenarioId: b3Bundle.scenarioId,
    cutoffStep: b3Bundle.cutoffStep,
    excludedLateThermalCount: b3Bundle.temporalIntegrity.excludedLateThermalCount,
    excludedLateWeatherCount: b3Bundle.temporalIntegrity.excludedLateWeatherCount,
    maxIncludedAvailableStep: b3Bundle.temporalIntegrity.maxIncludedAvailableStep,
    verifiedNoLeakage: b3Bundle.temporalIntegrity.verifiedNoLeakage,
  };
  assertTemporalCausality(audit);
  return audit;
}

/**
 * Approach A: Persistence Baseline.
 * Strictly causal static forecast holding the B3 reconstructed current fire state fixed
 * across 30m and 60m horizons (zero predicted expansion, zero burnout).
 */
export function buildPersistenceBaselineForecast(
  b3Bundle: ReconstructedCheckpointBundle
): B5BaselineCheckpointForecast {
  const temporalAudit = toTemporalAudit(b3Bundle);
  const predictions: B5BaselineCellPrediction[] = b3Bundle.cells.map((c) => {
    const pAff = round4(clamp(c.affectedProbability, 0, 1));
    const pBurn = round4(clamp(Math.min(c.burningProbability, pAff), 0, 1));
    return {
      cellIndex: c.cellIndex,
      cellId: c.cellId,
      newlyAffectedProbability30m: 0,
      newlyAffectedProbability60m: 0,
      expectedAffectedProbability30m: pAff,
      expectedAffectedProbability60m: pAff,
      burningProbability30m: pBurn,
      burningProbability60m: pBurn,
    };
  });

  return {
    baselineId: 'persistence',
    scenarioId: b3Bundle.scenarioId,
    cutoffStep: b3Bundle.cutoffStep,
    targetStep30m: b3Bundle.cutoffStep + EXPECTED_FORECAST_HORIZON_1_STEPS,
    targetStep60m: b3Bundle.cutoffStep + EXPECTED_FORECAST_HORIZON_2_STEPS,
    predictions,
    temporalAudit,
  };
}

/**
 * Approach B: Physics-Only Baseline.
 * Strictly causal anisotropic forward fire-spread propagation driven by FIRELINE atmospheric
 * mechanics and cutoff weather, using physical default burn survival (NO CAL01 logistic
 * calibration and NO CAL01 truth-fitted survival parameters).
 */
export function buildPhysicsOnlyBaselineForecast(
  b3Bundle: ReconstructedCheckpointBundle
): B5BaselineCheckpointForecast {
  const temporalAudit = toTemporalAudit(b3Bundle);
  const defaultPhysicalSurvival = estimateCal01BurnSurvivalCurve(new Map());

  const prop = propagateForwardWildfirePhysics({
    cells: b3Bundle.cells,
    weather: b3Bundle.weatherAtCutoff,
    cutoffStep: b3Bundle.cutoffStep,
    survivalCurve: defaultPhysicalSurvival,
    horizonSteps: EXPECTED_FORECAST_HORIZON_2_STEPS,
  });

  const predictions: B5BaselineCellPrediction[] = b3Bundle.cells.map((c, i) => {
    const curAff = clamp(c.affectedProbability, 0, 1);
    const maxNew = round4(Math.max(0, 1 - curAff));
    const pNew30 = Math.min(round4(clamp(prop.physicsNewAffected3[i], 0, 1)), maxNew);
    const pNew60 = Math.min(
      Math.max(round4(clamp(prop.physicsNewAffected6[i], 0, 1)), pNew30),
      maxNew
    );
    const pAff30 = round4(clamp(curAff + pNew30, curAff, 1));
    const pAff60 = round4(clamp(curAff + pNew60, pAff30, 1));
    const pBurn30 = round4(clamp(prop.physicsBurning3[i], 0, pAff30));
    const pBurn60 = round4(clamp(prop.physicsBurning6[i], 0, pAff60));

    return {
      cellIndex: c.cellIndex,
      cellId: c.cellId,
      newlyAffectedProbability30m: pNew30,
      newlyAffectedProbability60m: pNew60,
      expectedAffectedProbability30m: pAff30,
      expectedAffectedProbability60m: pAff60,
      burningProbability30m: pBurn30,
      burningProbability60m: pBurn60,
    };
  });

  return {
    baselineId: 'physics_only',
    scenarioId: b3Bundle.scenarioId,
    cutoffStep: b3Bundle.cutoffStep,
    targetStep30m: b3Bundle.cutoffStep + EXPECTED_FORECAST_HORIZON_1_STEPS,
    targetStep60m: b3Bundle.cutoffStep + EXPECTED_FORECAST_HORIZON_2_STEPS,
    predictions,
    temporalAudit,
  };
}

/**
 * Approach C: Full Stage B4 Probabilistic Forecasting Model.
 * Uses the provided B4 calibrated parameters (out-of-fold parameters during CAL01 LOCO-CV)
 * without altering B4 prediction equations.
 */
export function buildFullB4BaselineForecast(
  b3Bundle: ReconstructedCheckpointBundle,
  parameters: B4CalibratedParameters
): B5BaselineCheckpointForecast {
  const temporalAudit = toTemporalAudit(b3Bundle);
  const { cells } = forecastCellsFromCalibratedModel({ b3Bundle, parameters });

  const predictions: B5BaselineCellPrediction[] = cells.map((c) => ({
    cellIndex: c.cellIndex,
    cellId: c.cellId,
    newlyAffectedProbability30m: c.newlyAffectedProbability30m,
    newlyAffectedProbability60m: c.newlyAffectedProbability60m,
    expectedAffectedProbability30m: c.expectedAffectedProbability30m,
    expectedAffectedProbability60m: c.expectedAffectedProbability60m,
    burningProbability30m: c.burningProbability30m,
    burningProbability60m: c.burningProbability60m,
  }));

  return {
    baselineId: 'full_b4',
    scenarioId: b3Bundle.scenarioId,
    cutoffStep: b3Bundle.cutoffStep,
    targetStep30m: b3Bundle.cutoffStep + EXPECTED_FORECAST_HORIZON_1_STEPS,
    targetStep60m: b3Bundle.cutoffStep + EXPECTED_FORECAST_HORIZON_2_STEPS,
    predictions,
    temporalAudit,
  };
}

export interface B5BaselineCalibrationAnalysisOutput {
  report: B5BaselineComparisonReport;
  baselineComparisonTable: B5BaselineTableRow[];
  reliabilityDiagrams: B5ReliabilityDiagramSeries[];
  temporalAudits: B5TemporalCausalityAudit[];
  activeBurning30m60mTruthAvailable: false;
  blindGroundTruthAccessed: false;
  limitations: string[];
}

function buildTargetComparison(options: {
  target: B5EvaluationTargetKey;
  horizon: B5HorizonKey;
  probsByBaseline: Record<B5BaselineId, readonly number[]>;
  labels: readonly number[];
  observedMask: readonly number[];
  thresholdsByBaseline: Record<B5BaselineId, number>;
}): B5BaselineTargetComparison {
  const { target, horizon, probsByBaseline, labels, observedMask, thresholdsByBaseline } = options;

  const baselineMetrics: Record<B5BaselineId, B5StratifiedMetricBundle> = {
    persistence: computeB5StratifiedMetrics(
      probsByBaseline.persistence,
      labels,
      observedMask,
      thresholdsByBaseline.persistence
    ),
    physics_only: computeB5StratifiedMetrics(
      probsByBaseline.physics_only,
      labels,
      observedMask,
      thresholdsByBaseline.physics_only
    ),
    full_b4: computeB5StratifiedMetrics(
      probsByBaseline.full_b4,
      labels,
      observedMask,
      thresholdsByBaseline.full_b4
    ),
  };

  return {
    target,
    horizon,
    baselineMetrics,
    fullB4VsPersistence: computeB5MetricDelta(
      baselineMetrics.full_b4.overall,
      baselineMetrics.persistence.overall
    ),
    fullB4VsPhysicsOnly: computeB5MetricDelta(
      baselineMetrics.full_b4.overall,
      baselineMetrics.physics_only.overall
    ),
  };
}

/**
 * Runs Stage B5.2 Baseline Comparison & Probability Calibration Analysis strictly on CAL01
 * using identical checkpoint-separated Leave-One-Checkpoint-Out Cross-Validation (LOCO-CV)
 * across Persistence, Physics-Only, and Full B4 models.
 *
 * Guarantees:
 * - Never accesses BLIND01 or BLIND02 ground truth.
 * - Never tunes on blind outcomes or held-out CAL01 checkpoints.
 * - Strictly enforces available_step <= cutoff_step causality on every checkpoint.
 * - Evaluates only targets with genuine ground truth in calibration_truth.csv
 *   (new_affected_30m, new_affected_60m, cumulative_affected_30m, cumulative_affected_60m,
 *   and 120-min causal active_burning on consecutive checkpoint pairs).
 */
export function runB5BaselineAndCalibrationAnalysis(options: {
  datasetService: BlackoutDatasetService;
  fusionService?: BlackoutFusionService;
  reconstructionService?: BlackoutReconstructionService;
}): B5BaselineCalibrationAnalysisOutput {
  const { datasetService } = options;
  const calScenario = assertCal01OnlyValidation(CALIBRATION_SCENARIO);

  const fusionService =
    options.fusionService ?? createBlackoutFusionService(datasetService);
  const reconstructionService =
    options.reconstructionService ??
    createBlackoutReconstructionService(datasetService, fusionService);

  const calCheckpoints = datasetService
    .getCheckpoints(calScenario)
    .filter((c) => c.cutoff_step !== null)
    .sort((a, b) => a.cutoff_step! - b.cutoff_step!);

  const truthByCutoff = new Map<number, CalibrationTruthRecord[]>();
  for (const cp of calCheckpoints) {
    const cutoff = cp.cutoff_step!;
    const rows = datasetService.getCalibrationTruth(calScenario, cutoff);
    if (rows.length > 0) truthByCutoff.set(cutoff, rows);
  }

  interface CalFoldRecord {
    cutoffStep: number;
    b3Bundle: ReconstructedCheckpointBundle;
    temporalAudit: B5TemporalCausalityAudit;
    observedMask: Uint8Array;
    burningNowLabels: Uint8Array;
    affectedNowLabels: Uint8Array;
    new3Labels: Uint8Array;
    new6Labels: Uint8Array;
    cumAff3Labels: Uint8Array;
    cumAff6Labels: Uint8Array;
  }

  const folds: CalFoldRecord[] = [];
  const temporalAudits: B5TemporalCausalityAudit[] = [];

  for (const cp of calCheckpoints) {
    const cutoff = cp.cutoff_step!;
    const truthRows = truthByCutoff.get(cutoff);
    if (!truthRows || truthRows.length === 0) continue;

    const b3Bundle = reconstructionService.reconstructCheckpoint(calScenario, cutoff);
    const temporalAudit = toTemporalAudit(b3Bundle);
    temporalAudits.push(temporalAudit);

    const observedMask = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
      observedMask[i] = b3Bundle.cells[i].observationStatus === 'directly_observed' ? 1 : 0;
    }

    const burningNowLabels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const affectedNowLabels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const new3Labels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const new6Labels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const cumAff3Labels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    const cumAff6Labels = new Uint8Array(BLACKOUT_TOTAL_CELLS);
    let validRows = 0;

    for (const tr of truthRows) {
      if (!tr.valid || !tr.cellCoord) continue;
      validRows++;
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

    if (validRows > 0) {
      folds.push({
        cutoffStep: cutoff,
        b3Bundle,
        temporalAudit,
        observedMask,
        burningNowLabels,
        affectedNowLabels,
        new3Labels,
        new6Labels,
        cumAff3Labels,
        cumAff6Labels,
      });
    }
  }

  if (folds.length < 2) {
    throw new Error(
      `Stage B5.2 requires at least 2 CAL01 checkpoints with ground truth for checkpoint-separated LOCO-CV, found ${folds.length}.`
    );
  }

  const b3BurnThreshold = clamp(
    reconstructionService.getCalibratedParameters().burningThreshold,
    0.16,
    0.3
  );

  // Pooled storage across identical held-out LOCO-CV folds
  const pooledNew3: Record<B5BaselineId, number[]> = {
    persistence: [],
    physics_only: [],
    full_b4: [],
  };
  const pooledNew6: Record<B5BaselineId, number[]> = {
    persistence: [],
    physics_only: [],
    full_b4: [],
  };
  const pooledCum3: Record<B5BaselineId, number[]> = {
    persistence: [],
    physics_only: [],
    full_b4: [],
  };
  const pooledCum6: Record<B5BaselineId, number[]> = {
    persistence: [],
    physics_only: [],
    full_b4: [],
  };
  const pooledNew3Labels: number[] = [];
  const pooledNew6Labels: number[] = [];
  const pooledCum3Labels: number[] = [];
  const pooledCum6Labels: number[] = [];
  const pooledObsMask: number[] = [];

  const foldT3Values: number[] = [];
  const foldT6Values: number[] = [];
  const perCheckpointComparisons: B5PerCheckpointBaselineComparison[] = [];

  // Helper to select Full B4 binary thresholds strictly on training folds (never held-out fold)
  const selectTrainThreshold = (
    trainRecords: readonly {
      b3Bundle: ReconstructedCheckpointBundle;
      new3Labels: Uint8Array;
      new6Labels: Uint8Array;
    }[],
    foldParams: B4CalibratedParameters,
    horizon: '30m' | '60m'
  ): number => {
    const trainProbs: number[] = [];
    const trainLabels: number[] = [];
    for (const tr of trainRecords) {
      const fc = forecastCellsFromCalibratedModel({
        b3Bundle: tr.b3Bundle,
        parameters: foldParams,
      });
      const lbs = horizon === '30m' ? tr.new3Labels : tr.new6Labels;
      for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
        trainProbs.push(
          horizon === '30m'
            ? fc.cells[i].newlyAffectedProbability30m
            : fc.cells[i].newlyAffectedProbability60m
        );
        trainLabels.push(lbs[i]);
      }
    }
    let bestT = NEW_THRESHOLD_CANDIDATES[0];
    let bestF1 = -1;
    for (const t of NEW_THRESHOLD_CANDIDATES) {
      const f1 = computeB5BinaryMetrics(trainProbs, trainLabels, t).f1Score;
      if (f1 > bestF1) {
        bestF1 = f1;
        bestT = t;
      }
    }
    return bestT;
  };

  for (let holdIdx = 0; holdIdx < folds.length; holdIdx++) {
    const held = folds[holdIdx];
    const trainFolds = folds.filter((_, idx) => idx !== holdIdx);
    const trainCutoffs = trainFolds.map((f) => f.cutoffStep);

    // Strictly out-of-fold survival curve & logistic models for Full B4
    const trainTruthMap = new Map<number, CalibrationTruthRecord[]>();
    for (const tf of trainFolds) {
      const rows = truthByCutoff.get(tf.cutoffStep);
      if (rows) trainTruthMap.set(tf.cutoffStep, rows);
    }
    const foldSurvivalCurve: EmpiricalBurnSurvivalCurve =
      estimateCal01BurnSurvivalCurve(trainTruthMap);

    const trainFeatures: Float64Array[] = [];
    for (const tf of trainFolds) {
      const prop: ForwardPropagationResult = propagateForwardWildfirePhysics({
        cells: tf.b3Bundle.cells,
        weather: tf.b3Bundle.weatherAtCutoff,
        cutoffStep: tf.cutoffStep,
        survivalCurve: foldSurvivalCurve,
        horizonSteps: EXPECTED_FORECAST_HORIZON_2_STEPS,
      });
      const fm: B4FeatureMatrix = extractB4ForecastFeatures(tf.b3Bundle, prop);
      trainFeatures.push(fm.features);
    }

    const foldNew30Model = fitB4LogisticModel({
      featureBlocks: trainFeatures,
      labelBlocks: trainFolds.map((f) => f.new3Labels),
      trainingCheckpoints: trainCutoffs,
    });
    const foldNew60Model = fitB4LogisticModel({
      featureBlocks: trainFeatures,
      labelBlocks: trainFolds.map((f) => f.new6Labels),
      trainingCheckpoints: trainCutoffs,
    });

    const draftFoldParams: B4CalibratedParameters = {
      version: `${B4_MODEL_VERSION}_loco_hold_${held.cutoffStep}`,
      calibrationScenario: CALIBRATION_SCENARIO,
      newAffected30Model: foldNew30Model,
      newAffected60Model: foldNew60Model,
      newAffected30Threshold: 0.16,
      newAffected60Threshold: 0.2,
      burning30Threshold: b3BurnThreshold,
      burning60Threshold: b3BurnThreshold,
      survivalCurve: foldSurvivalCurve,
    };

    const foldT3 = selectTrainThreshold(trainFolds, draftFoldParams, '30m');
    const foldT6 = selectTrainThreshold(trainFolds, draftFoldParams, '60m');
    foldT3Values.push(foldT3);
    foldT6Values.push(foldT6);

    const foldParams: B4CalibratedParameters = {
      ...draftFoldParams,
      newAffected30Threshold: foldT3,
      newAffected60Threshold: foldT6,
    };

    // Run all three approaches on the exact same held-out causal checkpoint bundle
    const fcPersistence = buildPersistenceBaselineForecast(held.b3Bundle);
    const fcPhysicsOnly = buildPhysicsOnlyBaselineForecast(held.b3Bundle);
    const fcFullB4 = buildFullB4BaselineForecast(held.b3Bundle, foldParams);

    const fNew3: Record<B5BaselineId, number[]> = {
      persistence: fcPersistence.predictions.map((p) => p.newlyAffectedProbability30m),
      physics_only: fcPhysicsOnly.predictions.map((p) => p.newlyAffectedProbability30m),
      full_b4: fcFullB4.predictions.map((p) => p.newlyAffectedProbability30m),
    };
    const fNew6: Record<B5BaselineId, number[]> = {
      persistence: fcPersistence.predictions.map((p) => p.newlyAffectedProbability60m),
      physics_only: fcPhysicsOnly.predictions.map((p) => p.newlyAffectedProbability60m),
      full_b4: fcFullB4.predictions.map((p) => p.newlyAffectedProbability60m),
    };
    const fCum3: Record<B5BaselineId, number[]> = {
      persistence: fcPersistence.predictions.map((p) => p.expectedAffectedProbability30m),
      physics_only: fcPhysicsOnly.predictions.map((p) => p.expectedAffectedProbability30m),
      full_b4: fcFullB4.predictions.map((p) => p.expectedAffectedProbability30m),
    };
    const fCum6: Record<B5BaselineId, number[]> = {
      persistence: fcPersistence.predictions.map((p) => p.expectedAffectedProbability60m),
      physics_only: fcPhysicsOnly.predictions.map((p) => p.expectedAffectedProbability60m),
      full_b4: fcFullB4.predictions.map((p) => p.expectedAffectedProbability60m),
    };

    const obsArr = Array.from(held.observedMask);
    const n3LabelsArr = Array.from(held.new3Labels);
    const n6LabelsArr = Array.from(held.new6Labels);
    const c3LabelsArr = Array.from(held.cumAff3Labels);
    const c6LabelsArr = Array.from(held.cumAff6Labels);

    perCheckpointComparisons.push({
      cutoffStep: held.cutoffStep,
      targetComparisons: [
        buildTargetComparison({
          target: 'new_affected_30m',
          horizon: '30m',
          probsByBaseline: fNew3,
          labels: n3LabelsArr,
          observedMask: obsArr,
          thresholdsByBaseline: {
            persistence: UNCALIBRATED_PHYSICS_NEW_THRESHOLD,
            physics_only: UNCALIBRATED_PHYSICS_NEW_THRESHOLD,
            full_b4: foldT3,
          },
        }),
        buildTargetComparison({
          target: 'new_affected_60m',
          horizon: '60m',
          probsByBaseline: fNew6,
          labels: n6LabelsArr,
          observedMask: obsArr,
          thresholdsByBaseline: {
            persistence: UNCALIBRATED_PHYSICS_NEW_THRESHOLD,
            physics_only: UNCALIBRATED_PHYSICS_NEW_THRESHOLD,
            full_b4: foldT6,
          },
        }),
        buildTargetComparison({
          target: 'cumulative_affected_30m',
          horizon: '30m',
          probsByBaseline: fCum3,
          labels: c3LabelsArr,
          observedMask: obsArr,
          thresholdsByBaseline: {
            persistence: CUMULATIVE_AFFECTED_THRESHOLD,
            physics_only: CUMULATIVE_AFFECTED_THRESHOLD,
            full_b4: CUMULATIVE_AFFECTED_THRESHOLD,
          },
        }),
        buildTargetComparison({
          target: 'cumulative_affected_60m',
          horizon: '60m',
          probsByBaseline: fCum6,
          labels: c6LabelsArr,
          observedMask: obsArr,
          thresholdsByBaseline: {
            persistence: CUMULATIVE_AFFECTED_THRESHOLD,
            physics_only: CUMULATIVE_AFFECTED_THRESHOLD,
            full_b4: CUMULATIVE_AFFECTED_THRESHOLD,
          },
        }),
      ],
    });

    for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
      pooledNew3.persistence.push(fNew3.persistence[i]);
      pooledNew3.physics_only.push(fNew3.physics_only[i]);
      pooledNew3.full_b4.push(fNew3.full_b4[i]);

      pooledNew6.persistence.push(fNew6.persistence[i]);
      pooledNew6.physics_only.push(fNew6.physics_only[i]);
      pooledNew6.full_b4.push(fNew6.full_b4[i]);

      pooledCum3.persistence.push(fCum3.persistence[i]);
      pooledCum3.physics_only.push(fCum3.physics_only[i]);
      pooledCum3.full_b4.push(fCum3.full_b4[i]);

      pooledCum6.persistence.push(fCum6.persistence[i]);
      pooledCum6.physics_only.push(fCum6.physics_only[i]);
      pooledCum6.full_b4.push(fCum6.full_b4[i]);

      pooledNew3Labels.push(n3LabelsArr[i]);
      pooledNew6Labels.push(n6LabelsArr[i]);
      pooledCum3Labels.push(c3LabelsArr[i]);
      pooledCum6Labels.push(c6LabelsArr[i]);
      pooledObsMask.push(obsArr[i]);
    }
  }

  // Exact causal active-burning evaluation across consecutive CAL01 pairs where future
  // burning_now ground truth exists (e.g., 18->30, 30->42, 42->54, 54->66)
  const pooledBurn120: Record<B5BaselineId, number[]> = {
    persistence: [],
    physics_only: [],
    full_b4: [],
  };
  const pooledBurn120Labels: number[] = [];
  const pooledBurn120ObsMask: number[] = [];
  const defaultPhysicalSurvival = estimateCal01BurnSurvivalCurve(new Map());

  for (let i = 0; i < folds.length - 1; i++) {
    const src = folds[i];
    const dst = folds[i + 1];
    const deltaSteps = dst.cutoffStep - src.cutoffStep;
    if (deltaSteps <= 0) continue;

    // Leave-pair-out CAL01 empirical survival curve for Full B4 120m active-burning check
    const otherTruth = new Map<number, CalibrationTruthRecord[]>();
    for (const f of folds) {
      if (f.cutoffStep !== dst.cutoffStep) {
        const rows = truthByCutoff.get(f.cutoffStep);
        if (rows) otherTruth.set(f.cutoffStep, rows);
      }
    }
    const pairSurvival = estimateCal01BurnSurvivalCurve(otherTruth);

    const physLong = propagateForwardWildfirePhysics({
      cells: src.b3Bundle.cells,
      weather: src.b3Bundle.weatherAtCutoff,
      cutoffStep: src.cutoffStep,
      survivalCurve: defaultPhysicalSurvival,
      horizonSteps: deltaSteps,
    });
    const b4Long = propagateForwardWildfirePhysics({
      cells: src.b3Bundle.cells,
      weather: src.b3Bundle.weatherAtCutoff,
      cutoffStep: src.cutoffStep,
      survivalCurve: pairSurvival,
      horizonSteps: deltaSteps,
    });

    for (let c = 0; c < BLACKOUT_TOTAL_CELLS; c++) {
      pooledBurn120.persistence.push(src.b3Bundle.cells[c].burningProbability);
      pooledBurn120.physics_only.push(physLong.physicsBurningFinal[c]);
      pooledBurn120.full_b4.push(b4Long.physicsBurningFinal[c]);
      pooledBurn120Labels.push(dst.burningNowLabels[c]);
      pooledBurn120ObsMask.push(src.observedMask[c]);
    }
  }

  const pooledMeanT3 = round4(
    foldT3Values.reduce((s, v) => s + v, 0) / Math.max(1, foldT3Values.length)
  );
  const pooledMeanT6 = round4(
    foldT6Values.reduce((s, v) => s + v, 0) / Math.max(1, foldT6Values.length)
  );

  const pooledComparisons: B5BaselineTargetComparison[] = [
    buildTargetComparison({
      target: 'new_affected_30m',
      horizon: '30m',
      probsByBaseline: pooledNew3,
      labels: pooledNew3Labels,
      observedMask: pooledObsMask,
      thresholdsByBaseline: {
        persistence: UNCALIBRATED_PHYSICS_NEW_THRESHOLD,
        physics_only: UNCALIBRATED_PHYSICS_NEW_THRESHOLD,
        full_b4: pooledMeanT3,
      },
    }),
    buildTargetComparison({
      target: 'new_affected_60m',
      horizon: '60m',
      probsByBaseline: pooledNew6,
      labels: pooledNew6Labels,
      observedMask: pooledObsMask,
      thresholdsByBaseline: {
        persistence: UNCALIBRATED_PHYSICS_NEW_THRESHOLD,
        physics_only: UNCALIBRATED_PHYSICS_NEW_THRESHOLD,
        full_b4: pooledMeanT6,
      },
    }),
    buildTargetComparison({
      target: 'cumulative_affected_30m',
      horizon: '30m',
      probsByBaseline: pooledCum3,
      labels: pooledCum3Labels,
      observedMask: pooledObsMask,
      thresholdsByBaseline: {
        persistence: CUMULATIVE_AFFECTED_THRESHOLD,
        physics_only: CUMULATIVE_AFFECTED_THRESHOLD,
        full_b4: CUMULATIVE_AFFECTED_THRESHOLD,
      },
    }),
    buildTargetComparison({
      target: 'cumulative_affected_60m',
      horizon: '60m',
      probsByBaseline: pooledCum6,
      labels: pooledCum6Labels,
      observedMask: pooledObsMask,
      thresholdsByBaseline: {
        persistence: CUMULATIVE_AFFECTED_THRESHOLD,
        physics_only: CUMULATIVE_AFFECTED_THRESHOLD,
        full_b4: CUMULATIVE_AFFECTED_THRESHOLD,
      },
    }),
  ];

  if (pooledBurn120Labels.length > 0) {
    pooledComparisons.push(
      buildTargetComparison({
        target: 'active_burning_120m_causal',
        horizon: '120m_causal',
        probsByBaseline: pooledBurn120,
        labels: pooledBurn120Labels,
        observedMask: pooledBurn120ObsMask,
        thresholdsByBaseline: {
          persistence: BURNING_120M_THRESHOLD,
          physics_only: BURNING_120M_THRESHOLD,
          full_b4: BURNING_120M_THRESHOLD,
        },
      })
    );
  }

  const report: B5BaselineComparisonReport = {
    calibrationScenario: CALIBRATION_SCENARIO,
    validationScheme: 'cal01_checkpoint_evaluated_strictly_causal',
    checkpointsEvaluated: folds.map((f) => f.cutoffStep),
    descriptors: B5_BASELINE_DESCRIPTORS,
    pooledComparisons,
    perCheckpointComparisons,
  };

  // Machine-readable comparison table and reliability diagram series
  const baselineIds: B5BaselineId[] = ['persistence', 'physics_only', 'full_b4'];
  const baselineComparisonTable: B5BaselineTableRow[] = [];
  const reliabilityDiagrams: B5ReliabilityDiagramSeries[] = [];

  for (const tc of pooledComparisons) {
    for (const bid of baselineIds) {
      const m = tc.baselineMetrics[bid].overall;
      const cal = tc.baselineMetrics[bid].calibration;
      baselineComparisonTable.push({
        target: tc.target,
        horizon: tc.horizon,
        baselineId: bid,
        baselineName: B5_BASELINE_DESCRIPTORS[bid].name,
        brierScore: m.brierScore,
        brierSkillScore: m.brierSkillScore,
        logLoss: m.logLoss,
        precision: m.precision,
        recall: m.recall,
        f1Score: m.f1Score,
        iou: m.iou,
        expectedCalibrationError: m.expectedCalibrationError,
      });
      reliabilityDiagrams.push({
        target: tc.target,
        baselineId: bid,
        expectedCalibrationError: cal.expectedCalibrationError,
        maxCalibrationError: cal.maxCalibrationError,
        bins: cal.reliabilityBins,
      });
    }
  }

  const limitations = [
    `All baseline and calibration metrics are computed on ${folds.length} temporally correlated checkpoints (${folds.map((f) => f.cutoffStep).join(', ')}) from a single CAL01 wildfire realization; checkpoint-separated LOCO-CV prevents same-checkpoint leakage in B4 forward spread models but does NOT establish independent-event generalization.`,
    'datasets/blackout/calibration_truth.csv contains direct ground truth for new_affected_3 (30m), new_affected_6 (60m), affected_now, and burning_now, but lacks direct active-burning ground truth at t+3 (30m) and t+6 (60m); therefore active-burning baseline comparison is reported strictly at the 120-minute (12-step) checkpoint-to-checkpoint pairs where true future burning_now exists.',
    'All three approaches share the existing unmodified Stage B3 checkpoint reconstructions as causal initial state; Stage B4 forward spread parameters and decision thresholds are strictly re-fit out-of-fold on each LOCO-CV split.',
    'BLIND01 and BLIND02 ground truth were never accessed or used for baseline selection, calibration, or threshold tuning.',
  ];

  return {
    report,
    baselineComparisonTable,
    reliabilityDiagrams,
    temporalAudits,
    activeBurning30m60mTruthAvailable: false,
    blindGroundTruthAccessed: false,
    limitations,
  };
}
