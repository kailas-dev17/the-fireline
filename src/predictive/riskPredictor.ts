import {
  CellState,
  GRID_SIZE,
  TOTAL_CELLS,
  type SimulationGridData,
} from '../types/fireline.ts';
import { idx } from '../engine/gridInit.ts';
import {
  ENGINEERED_FEATURE_NAMES,
  FEATURE_META,
  RISK_CLASSES,
  type Cal01FeatureName,
  type Cal01OodReport,
  type CellFactorContribution,
  type CellPrediction,
  type FeatureImportanceEntry,
  type FeatureName,
  type FeatureVector,
  type GridPredictionSummary,
  type OodFeatureCheck,
  type RiskClass,
  type TrainedRandomForestModel,
} from './types.ts';
import { argMax4, predictForestProbs, vectorToNormalizedArray } from './randomForest.ts';

export interface PredictionInferenceOptions {
  /**
   * Unadjusted ambient temperature (°C) from live EnvironmentalParams.
   * Used strictly when running a 6-feature CAL01 Random Forest so inference matches
   * CAL01's spatially uniform fused weather temperature without elevation lapse adjustment.
   */
  ambientTemperatureC?: number;
}

const CAL01_WEATHER_OOD_FEATURES: ReadonlyArray<{
  feature: Extract<Cal01FeatureName, 'temperatureC' | 'humidityPct' | 'windSpeedKmh'>;
  paramKey: 'temperatureC' | 'humidityPct' | 'windSpeedKmh';
}> = [
  { feature: 'temperatureC', paramKey: 'temperatureC' },
  { feature: 'humidityPct', paramKey: 'humidityPct' },
  { feature: 'windSpeedKmh', paramKey: 'windSpeedKmh' },
];

/**
 * Checks live ambient weather values against the CAL01 training support envelope.
 * Never clamps inputs — returns explicit out-of-distribution diagnostics only.
 */
export function evaluateCal01OodStatus(
  params: { temperatureC: number; humidityPct: number; windSpeedKmh: number },
  trainedModel: TrainedRandomForestModel | null
): Cal01OodReport | null {
  if (!trainedModel || trainedModel.datasetClassification !== 'blackout_cal01_calibration') {
    return null;
  }

  const thresholds = trainedModel.cal01Report?.oodWarningThresholds;
  const stats = trainedModel.normalizationStats;
  const checks: OodFeatureCheck[] = [];

  for (const item of CAL01_WEATHER_OOD_FEATURES) {
    const range = thresholds?.[item.feature] ?? {
      min: stats[item.feature]?.min,
      max: stats[item.feature]?.max,
    };
    if (
      typeof range.min !== 'number' ||
      typeof range.max !== 'number' ||
      !Number.isFinite(range.min) ||
      !Number.isFinite(range.max)
    ) {
      continue;
    }

    const liveValue = params[item.paramKey];
    const meta = FEATURE_META[item.feature];
    const direction: OodFeatureCheck['direction'] =
      liveValue < range.min ? 'below' : liveValue > range.max ? 'above' : 'within';

    checks.push({
      feature: item.feature,
      label: meta.label,
      unit: meta.unit,
      liveValue,
      trainMin: range.min,
      trainMax: range.max,
      status: direction === 'within' ? 'in_range' : 'out_of_distribution',
      direction,
    });
  }

  if (checks.length === 0) return null;

  const flagged = checks.filter((c) => c.status === 'out_of_distribution');
  const summary =
    flagged.length === 0
      ? 'Live ambient weather lies within the CAL01 training support envelope.'
      : `Live weather extrapolates outside CAL01 training support (not clamped): ${flagged
          .map(
            (c) =>
              `${c.label} ${c.liveValue} ${c.unit} (${c.direction} ${c.trainMin.toFixed(1)}–${c.trainMax.toFixed(1)} ${c.unit})`
          )
          .join('; ')}.`;

  return {
    isOutOfDistribution: flagged.length > 0,
    checkedCount: checks.length,
    outOfRangeCount: flagged.length,
    checks,
    summary,
  };
}

function alignFeatureForModel(
  fv: FeatureVector,
  trainedModel: TrainedRandomForestModel | null,
  options?: PredictionInferenceOptions
): FeatureVector {
  if (
    trainedModel &&
    trainedModel.datasetClassification === 'blackout_cal01_calibration' &&
    typeof options?.ambientTemperatureC === 'number' &&
    Number.isFinite(options.ambientTemperatureC)
  ) {
    return { ...fv, temperatureC: options.ambientTemperatureC };
  }
  return fv;
}

/**
 * Selects the discrete risk class index from forest-averaged probabilities.
 * Standard 11-feature models use plain argmax. Imbalanced CAL01 3-class models may attach
 * training-fold `classDecisionPriors` to apply Bayes balanced-accuracy selection over
 * LOW/MODERATE/HIGH without altering the raw empirical leaf probabilities.
 */
export function selectModelClassIndex(
  probs: [number, number, number, number],
  trainedModel: TrainedRandomForestModel
): number {
  if (
    trainedModel.discreteDecisionRule === 'balanced_prior_adjusted' &&
    trainedModel.classDecisionPriors
  ) {
    const priors = trainedModel.classDecisionPriors;
    let best = 0;
    let bestScore = -1;
    for (let c = 0; c < 3; c++) {
      if (priors[c] <= 0) continue;
      const ratio = probs[c] / priors[c];
      if (ratio > bestScore) {
        bestScore = ratio;
        best = c;
      }
    }
    return best;
  }
  return argMax4(probs);
}

/**
 * Transparent baseline weights used ONLY when no trained Random Forest model exists.
 * Explicitly labeled as heuristic_baseline — never reported as ML accuracy.
 */
const HEURISTIC_WEIGHTS: Record<FeatureName, number> = {
  distanceToFireM: 22,
  neighborBurningCount: 16,
  vegetationMoisturePct: 14,
  vegetationDensity: 12,
  windSpeedKmh: 9,
  humidityPct: 8,
  windDirectionAlignment: 7,
  temperatureC: 5,
  slopeDeg: 4,
  historicalFireOccurrence: 2,
  elevationM: 1,
};

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function featureRiskSignal(feature: FeatureName, fv: FeatureVector): number {
  switch (feature) {
    case 'temperatureC':
      return clamp01((fv.temperatureC - 12) / 34);
    case 'humidityPct':
      return clamp01(1 - fv.humidityPct / 95);
    case 'windSpeedKmh':
      return clamp01(fv.windSpeedKmh / 65);
    case 'windDirectionAlignment':
      return clamp01((fv.windDirectionAlignment + 1) * 0.5);
    case 'vegetationDensity':
      return clamp01(fv.vegetationDensity / 1.35);
    case 'vegetationMoisturePct':
      return clamp01(1 - fv.vegetationMoisturePct / 65);
    case 'elevationM':
      return clamp01((fv.elevationM - 150) / 1400);
    case 'slopeDeg':
      return clamp01(fv.slopeDeg / 32);
    case 'distanceToFireM':
      return clamp01(Math.exp(-fv.distanceToFireM / 1200));
    case 'neighborBurningCount':
      return clamp01(fv.neighborBurningCount / 4);
    case 'historicalFireOccurrence':
      return clamp01(fv.historicalFireOccurrence);
  }
}

export function computeHeuristicBaselineScore(fv: FeatureVector): {
  score: number;
  riskClass: RiskClass;
  riskIndex: number;
  probs: [number, number, number, number];
} {
  let score = 0;
  for (const feat of ENGINEERED_FEATURE_NAMES) {
    score += featureRiskSignal(feat, fv) * HEURISTIC_WEIGHTS[feat];
  }
  const s = Math.max(0, Math.min(100, score));

  let riskIndex = 0;
  if (s >= 72) riskIndex = 3;
  else if (s >= 52) riskIndex = 2;
  else if (s >= 32) riskIndex = 1;

  // Soft heuristic membership indicator (NOT calibrated ML probability)
  const probs: [number, number, number, number] = [0, 0, 0, 0];
  probs[riskIndex] = 1;

  return { score: Math.round(s * 10) / 10, riskClass: RISK_CLASSES[riskIndex], riskIndex, probs };
}

/**
 * Evaluates the existing heuristic baseline formula renormalized strictly over a subset
 * of available causal features (used ONLY for CAL01 baseline comparison — never fabricates
 * missing terrain, vegetation, moisture, or historical occurrence features).
 */
export function computeCausalSubsetHeuristicScore(
  fv: Partial<Record<FeatureName, number | null | undefined>>,
  activeFeatures: ReadonlyArray<FeatureName>
): {
  score: number;
  riskClass: RiskClass;
  riskIndex: number;
  probs: [number, number, number, number];
} {
  let weightSum = 0;
  let weighted = 0;
  for (const feat of activeFeatures) {
    const val = fv[feat];
    if (typeof val !== 'number' || !Number.isFinite(val)) continue;
    const w = HEURISTIC_WEIGHTS[feat];
    weightSum += w;
    // Only the requested feature is read inside featureRiskSignal
    weighted += featureRiskSignal(feat, fv as FeatureVector) * w;
  }
  const s = weightSum > 0 ? Math.max(0, Math.min(100, (weighted / weightSum) * 100)) : 0;

  let riskIndex = 0;
  if (s >= 72) riskIndex = 2; // Cap unburned baseline comparison to HIGH (CRITICAL reserved for active fire)
  else if (s >= 52) riskIndex = 1;

  const probs: [number, number, number, number] = [0, 0, 0, 0];
  probs[riskIndex] = 1;

  return { score: Math.round(s * 10) / 10, riskClass: RISK_CLASSES[riskIndex], riskIndex, probs };
}

function buildCellFactors(
  fv: FeatureVector,
  importanceWeights: Record<FeatureName, number>,
  activeFeatures: ReadonlyArray<FeatureName> = ENGINEERED_FEATURE_NAMES
): CellFactorContribution[] {
  const scored = activeFeatures.map((feature) => {
    const signal = featureRiskSignal(feature, fv);
    const weight = importanceWeights[feature] ?? 1;
    const rawImpact = signal * weight;
    const meta = FEATURE_META[feature];
    const valueLabel =
      feature === 'windDirectionAlignment'
        ? fv[feature].toFixed(2)
        : feature === 'vegetationDensity'
          ? `${fv[feature].toFixed(2)}`
          : feature === 'historicalFireOccurrence'
            ? `${Math.round(fv[feature] * 100)}%`
            : `${fv[feature]} ${meta.unit}`;

    return {
      feature,
      label: meta.label,
      valueLabel,
      rawImpact,
      direction:
        signal >= 0.58
          ? ('raises_risk' as const)
          : signal <= 0.32
            ? ('reduces_risk' as const)
            : ('neutral' as const),
    };
  });

  const total = scored.reduce((acc, s) => acc + s.rawImpact, 0) || 1;
  return scored
    .sort((a, b) => b.rawImpact - a.rawImpact)
    .slice(0, 6)
    .map((s) => ({
      feature: s.feature,
      label: s.label,
      valueLabel: s.valueLabel,
      contributionPct: Math.round((s.rawImpact / total) * 1000) / 10,
      direction: s.direction,
    }));
}

/**
 * Predicts wildfire risk classes (LOW/MODERATE/HIGH/CRITICAL) across all 4,096 cells
 * using either a trained Random Forest model (when present) or the transparent
 * heuristic baseline.
 */
export function predictGridRisk(
  grid: SimulationGridData,
  featureVectors: FeatureVector[],
  trainedModel: TrainedRandomForestModel | null,
  options?: PredictionInferenceOptions
): GridPredictionSummary {
  const riskClassGrid = new Uint8Array(TOTAL_CELLS);
  const riskScoreGrid = new Float32Array(TOTAL_CELLS);
  const classCounts: Record<RiskClass, number> = {
    LOW: 0,
    MODERATE: 0,
    HIGH: 0,
    CRITICAL: 0,
  };

  const useTrainedRF = trainedModel !== null && trainedModel.trees.length > 0;
  const activeFeatureNames: ReadonlyArray<FeatureName> = useTrainedRF
    ? trainedModel.featureNames
    : ENGINEERED_FEATURE_NAMES;

  const importanceMap = {} as Record<FeatureName, number>;
  let topContributingFactors: FeatureImportanceEntry[];

  if (useTrainedRF) {
    for (const entry of trainedModel.featureImportances) {
      importanceMap[entry.feature] = entry.importancePct;
    }
    topContributingFactors = trainedModel.featureImportances;
  } else {
    const hSum = Object.values(HEURISTIC_WEIGHTS).reduce((a, b) => a + b, 0);
    topContributingFactors = ENGINEERED_FEATURE_NAMES.map((feat) => {
      const pct = Math.round((HEURISTIC_WEIGHTS[feat] / hSum) * 1000) / 10;
      importanceMap[feat] = pct;
      return {
        feature: feat,
        label: FEATURE_META[feat].label,
        importancePct: pct,
      };
    }).sort((a, b) => b.importancePct - a.importancePct);
  }

  for (let i = 0; i < TOTAL_CELLS; i++) {
    const st = grid.states[i];
    const fv = featureVectors[i];

    // Water & firebreak cells stay low risk (0)
    if (st === CellState.Water || st === CellState.Firebreak) {
      riskClassGrid[i] = 0;
      riskScoreGrid[i] = 0;
      classCounts.LOW++;
      continue;
    }

    // Active burning cells are always CRITICAL
    if (st === CellState.Burning) {
      riskClassGrid[i] = 3;
      riskScoreGrid[i] = 100;
      classCounts.CRITICAL++;
      continue;
    }

    // Spent burned scar has low re-ignition risk
    if (st === CellState.Burned) {
      riskClassGrid[i] = 0;
      riskScoreGrid[i] = 5;
      classCounts.LOW++;
      continue;
    }

    if (useTrainedRF) {
      const modelFv = alignFeatureForModel(fv, trainedModel, options);
      const normVec = vectorToNormalizedArray(
        modelFv,
        trainedModel.featureNames,
        trainedModel.normalizationStats
      );
      const probs = predictForestProbs(trainedModel.trees, normVec);
      const predIdx = selectModelClassIndex(probs, trainedModel);
      const expectedScore = ((probs[1] * 38 + probs[2] * 68 + probs[3] * 98) / 100) * 100;
      riskClassGrid[i] = predIdx;
      riskScoreGrid[i] = Math.round(expectedScore * 10) / 10;
      classCounts[RISK_CLASSES[predIdx]]++;
    } else {
      const res = computeHeuristicBaselineScore(fv);
      riskClassGrid[i] = res.riskIndex;
      riskScoreGrid[i] = res.score;
      classCounts[res.riskClass]++;
    }
  }

  const classPercentages: Record<RiskClass, number> = {
    LOW: Math.round((classCounts.LOW / TOTAL_CELLS) * 1000) / 10,
    MODERATE: Math.round((classCounts.MODERATE / TOTAL_CELLS) * 1000) / 10,
    HIGH: Math.round((classCounts.HIGH / TOTAL_CELLS) * 1000) / 10,
    CRITICAL: Math.round((classCounts.CRITICAL / TOTAL_CELLS) * 1000) / 10,
  };

  // Compute quadrant region risk summaries
  const defs = [
    { sector: 'NW Highland Timber', quadrant: 'NW', x0: 0, x1: 31, y0: 0, y1: 31 },
    { sector: 'NE Ridge Watershed', quadrant: 'NE', x0: 32, x1: 63, y0: 0, y1: 31 },
    { sector: 'SW Lower Canyon', quadrant: 'SW', x0: 0, x1: 31, y0: 32, y1: 63 },
    { sector: 'SE Creek WUI Edge', quadrant: 'SE', x0: 32, x1: 63, y0: 32, y1: 63 },
  ];

  const highestRiskRegions = defs
    .map((d) => {
      let scoreSum = 0;
      let count = 0;
      let criticalCells = 0;
      let highCells = 0;
      const localCounts: [number, number, number, number] = [0, 0, 0, 0];

      for (let y = d.y0; y <= d.y1; y++) {
        for (let x = d.x0; x <= d.x1; x++) {
          const i = idx(x, y);
          if (grid.states[i] !== CellState.Unburned) continue;
          const rc = riskClassGrid[i];
          localCounts[rc]++;
          scoreSum += riskScoreGrid[i];
          count++;
          if (rc === 3) criticalCells++;
          else if (rc === 2) highCells++;
        }
      }

      let dom = 0;
      for (let c = 1; c < 4; c++) if (localCounts[c] > localCounts[dom]) dom = c;

      return {
        sector: d.sector,
        quadrant: d.quadrant,
        meanScore: count > 0 ? Math.round((scoreSum / count) * 10) / 10 : 0,
        criticalCells,
        highCells,
        dominantClass: RISK_CLASSES[dom],
      };
    })
    .sort((a, b) => b.meanScore - a.meanScore);

  // Extract top 6 highest-risk unburned cells spaced apart for propagation vulnerability list
  const candidates: { x: number; y: number; score: number; rc: number; dist: number }[] = [];
  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, y);
      if (grid.states[i] !== CellState.Unburned) continue;
      if (riskClassGrid[i] >= 2 || riskScoreGrid[i] >= 55) {
        candidates.push({
          x,
          y,
          score: riskScoreGrid[i],
          rc: riskClassGrid[i],
          dist: featureVectors[i].distanceToFireM,
        });
      }
    }
  }
  candidates.sort((a, b) => b.score - a.score || a.dist - b.dist);

  const vulnerableZones: GridPredictionSummary['vulnerableZones'] = [];
  for (const c of candidates) {
    if (vulnerableZones.length >= 6) break;
    const tooClose = vulnerableZones.some((z) => Math.hypot(z.x - c.x, z.y - c.y) < 5);
    if (tooClose) continue;
    const modelFv = useTrainedRF
      ? alignFeatureForModel(featureVectors[idx(c.x, c.y)], trainedModel, options)
      : featureVectors[idx(c.x, c.y)];
    const factors = buildCellFactors(modelFv, importanceMap, activeFeatureNames);
    vulnerableZones.push({
      x: c.x,
      y: c.y,
      riskClass: RISK_CLASSES[c.rc],
      riskScore: Math.round(c.score),
      distanceToFireM: Math.round(c.dist),
      primaryDriver: factors[0]?.label ?? 'Proximity',
    });
  }

  return {
    modelOrigin: useTrainedRF ? 'trained_random_forest' : 'heuristic_baseline',
    modelName: useTrainedRF
      ? trainedModel.name
      : 'Heuristic Baseline (No Trained Model Loaded)',
    modelId: useTrainedRF ? trainedModel.id : null,
    trainedAt: useTrainedRF ? trainedModel.trainedAt : null,
    riskClassGrid,
    riskScoreGrid,
    classCounts,
    classPercentages,
    topContributingFactors,
    highestRiskRegions,
    vulnerableZones,
  };
}

/**
 * Computes detailed single-cell prediction & factor attribution for the cell inspector.
 */
export function inspectCellPrediction(
  x: number,
  y: number,
  grid: SimulationGridData,
  featureVectors: FeatureVector[],
  trainedModel: TrainedRandomForestModel | null,
  options?: PredictionInferenceOptions
): CellPrediction {
  const i = idx(x, y);
  const fv = featureVectors[i];
  const st = grid.states[i];

  const useTrainedRF = trainedModel !== null && trainedModel.trees.length > 0;
  const activeFeatureNames: ReadonlyArray<FeatureName> = useTrainedRF
    ? trainedModel.featureNames
    : ENGINEERED_FEATURE_NAMES;
  const importanceMap = {} as Record<FeatureName, number>;

  if (useTrainedRF) {
    for (const entry of trainedModel.featureImportances) {
      importanceMap[entry.feature] = entry.importancePct;
    }
  } else {
    const hSum = Object.values(HEURISTIC_WEIGHTS).reduce((a, b) => a + b, 0);
    for (const feat of ENGINEERED_FEATURE_NAMES) {
      importanceMap[feat] = (HEURISTIC_WEIGHTS[feat] / hSum) * 100;
    }
  }

  if (st === CellState.Burning) {
    return {
      x,
      y,
      riskClass: 'CRITICAL',
      riskIndex: 3,
      riskScore: 100,
      classProbs: [0, 0, 0, 1],
      features: fv,
      topFactors: buildCellFactors(fv, importanceMap, activeFeatureNames),
      modelOrigin: useTrainedRF ? 'trained_random_forest' : 'heuristic_baseline',
    };
  }

  if (st === CellState.Water || st === CellState.Firebreak || st === CellState.Burned) {
    return {
      x,
      y,
      riskClass: 'LOW',
      riskIndex: 0,
      riskScore: st === CellState.Burned ? 5 : 0,
      classProbs: [1, 0, 0, 0],
      features: fv,
      topFactors: buildCellFactors(fv, importanceMap, activeFeatureNames),
      modelOrigin: useTrainedRF ? 'trained_random_forest' : 'heuristic_baseline',
    };
  }

  if (useTrainedRF) {
    const modelFv = alignFeatureForModel(fv, trainedModel, options);
    const normVec = vectorToNormalizedArray(
      modelFv,
      trainedModel.featureNames,
      trainedModel.normalizationStats
    );
    const probs = predictForestProbs(trainedModel.trees, normVec);
    const predIdx = selectModelClassIndex(probs, trainedModel);
    const expectedScore = ((probs[1] * 38 + probs[2] * 68 + probs[3] * 98) / 100) * 100;
    return {
      x,
      y,
      riskClass: RISK_CLASSES[predIdx],
      riskIndex: predIdx,
      riskScore: Math.round(expectedScore * 10) / 10,
      classProbs: probs,
      features: fv,
      topFactors: buildCellFactors(modelFv, importanceMap, activeFeatureNames),
      modelOrigin: 'trained_random_forest',
    };
  }

  const base = computeHeuristicBaselineScore(fv);
  return {
    x,
    y,
    riskClass: base.riskClass,
    riskIndex: base.riskIndex,
    riskScore: base.score,
    classProbs: base.probs,
    features: fv,
    topFactors: buildCellFactors(fv, importanceMap, activeFeatureNames),
    modelOrigin: 'heuristic_baseline',
  };
}
