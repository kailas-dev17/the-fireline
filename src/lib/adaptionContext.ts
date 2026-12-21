import type { AgentSystemState } from '../agents/types.ts';
import type { ExperimentRecord } from '../optimization/types.ts';
import { OPTIMIZATION_METHODOLOGY_SPEC } from '../optimization/types.ts';
import { getMonitoredAssetsForPreset, idx } from '../engine/gridInit.ts';
import {
  buildCompactProvenanceSummary,
  buildEnvironmentalProvenanceRegistry,
  hasUsableHistoricalGrid,
} from '../engine/provenance.ts';
import { buildEvaluationWarnings } from '../predictive/evaluation.ts';
import {
  RISK_CLASSES,
  type DatasetQualityReport,
  type GridPredictionSummary,
  type TrainedRandomForestModel,
} from '../predictive/types.ts';
import type {
  AdaptionSimulationContext,
  AdaptionWildfireContext,
  HistoricalDataSourceClassification,
} from '../types/adaption.ts';
import {
  CELL_METERS,
  DOMAIN_SQ_KM,
  GRID_SIZE,
  type EnvironmentalParams,
  type SectorRiskSummary,
  type SimulationGridData,
  type SimulationMetrics,
  type TerrainPresetId,
} from '../types/fireline.ts';

function compassLabel(deg: number): string {
  const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  return dirs[Math.round((((deg % 360) + 360) % 360) / 45) % 8];
}

export function buildAdaptionContextPayload(options: {
  focusTopic: string;
  presetId: TerrainPresetId;
  seed: number;
  params: EnvironmentalParams;
  metrics: SimulationMetrics;
  sectors: SectorRiskSummary[];
  predictionSummary: GridPredictionSummary;
  trainedModel: TrainedRandomForestModel | null;
  datasetReport: DatasetQualityReport | null;
  agentState: AgentSystemState;
  latestExperiment: ExperimentRecord | null;
  grid?: SimulationGridData | null;
  historicalGrid?: number[] | null;
  historicalDataSource?: HistoricalDataSourceClassification | null;
  gridProvenance?: AdaptionSimulationContext['gridProvenance'];
}): AdaptionWildfireContext {
  const {
    focusTopic,
    presetId,
    seed,
    params,
    metrics,
    sectors,
    predictionSummary,
    trainedModel,
    datasetReport,
    agentState,
    latestExperiment,
    grid = null,
    historicalGrid = null,
    historicalDataSource = null,
    gridProvenance,
  } = options;

  const windFrom = compassLabel(params.windDirectionDeg);
  const windToward = compassLabel((params.windDirectionDeg + 180) % 360);

  const historicalDataPresent = hasUsableHistoricalGrid(historicalGrid);
  const resolvedHistoricalSource: HistoricalDataSourceClassification = !historicalDataPresent
    ? 'not_supplied'
    : historicalDataSource === 'user_uploaded' ||
        historicalDataSource === 'synthetic_template_demo'
      ? historicalDataSource
      : historicalDataSource === 'unknown'
        ? 'unknown'
        : datasetReport?.hasHistoricalColumn === true &&
            (datasetReport.dataClassification === 'user_uploaded' ||
              datasetReport.dataClassification === 'synthetic_template_demo')
          ? datasetReport.dataClassification
          : 'unknown';

  const registryGrid: SimulationGridData = grid ?? {
    size: GRID_SIZE,
    seed,
    presetId,
    initialIgnition: { x: 0, y: 0 },
    states: [],
    burnTimer: [],
    elevation: [],
    vegetation: [],
    fuelLoad: [],
    moisture: [],
    lastIgnitionProb: [],
  };
  const provenanceRegistry = buildEnvironmentalProvenanceRegistry(
    registryGrid,
    params,
    historicalGrid,
    resolvedHistoricalSource
  );
  const environmentalProvenance = buildCompactProvenanceSummary(provenanceRegistry, {
    grid,
    historicalDataPresent,
    historicalSource: resolvedHistoricalSource,
  });

  const modelSource = trainedModel ? 'trained_random_forest' : 'heuristic_baseline';
  const factorMethodology =
    modelSource === 'trained_random_forest' ? 'rf_mdi_in_sample_gini' : 'heuristic_weights';
  const resolvedDatasetClassification =
    trainedModel?.datasetClassification ?? datasetReport?.dataClassification;
  const derivedEvalMeta = trainedModel
    ? buildEvaluationWarnings({
        testCount: trainedModel.evaluation.testCount,
        perClass: trainedModel.evaluation.perClass,
        datasetClassification: trainedModel.datasetClassification,
      })
    : null;
  const resolvedWarnings = trainedModel
    ? (trainedModel.evaluation.warnings ?? derivedEvalMeta?.warnings ?? []).map((w) => ({
        code: w.code,
        severity: w.severity,
        title: w.title,
        message: w.message,
      }))
    : undefined;

  return {
    schemaVersion: '1.0',
    focusTopic: focusTopic.trim().slice(0, 300),
    simulation: {
      presetId,
      seed,
      tick: metrics.tick,
      elapsedMinutes: metrics.elapsedMinutes,
      gridScale: {
        width: GRID_SIZE,
        height: GRID_SIZE,
        cellMeters: CELL_METERS,
        totalSqKm: DOMAIN_SQ_KM,
      },
      environment: { ...params },
      windConvention: {
        directionIsFromDeg: params.windDirectionDeg,
        windFrom,
        windToward,
        convention: `Meteorological FROM direction: ${params.windDirectionDeg}° means wind blows FROM ${windFrom} TOWARD ${windToward} (downwind: ${windToward}).`,
      },
      sectorRiskSource: 'ca_ignition_risk_field',
      projectedSpreadAvailable: false,
      metrics: { ...metrics },
      sectors: sectors.map((s) => ({ ...s })),
      monitoredInfrastructure: getMonitoredAssetsForPreset(presetId).map((asset) => {
        const cellIdx = idx(asset.gridCell.x, asset.gridCell.y);
        const riskScore = Math.round(predictionSummary.riskScoreGrid[cellIdx] ?? 0);
        const riskClass = RISK_CLASSES[predictionSummary.riskClassGrid[cellIdx] ?? 0] ?? 'LOW';
        return {
          id: asset.id,
          name: asset.name,
          assetType: asset.assetType,
          gridCell: { x: asset.gridCell.x, y: asset.gridCell.y },
          riskScore,
          riskClass,
          scoreSource: 'predictive_model_score',
        };
      }),
      ...(gridProvenance ? { gridProvenance } : {}),
    },
    predictive: {
      modelSource,
      scoreScale: 'predictive_model_score',
      isTrainedMlModel: trainedModel !== null,
      factorMethodology,
      ...(resolvedDatasetClassification !== undefined
        ? { datasetClassification: resolvedDatasetClassification }
        : {}),
      ...(trainedModel?.evaluation.validationMethod !== undefined
        ? { validationMethod: trainedModel.evaluation.validationMethod }
        : {}),
      ...(trainedModel?.preprocessingScope !== undefined
        ? { preprocessingScope: trainedModel.preprocessingScope }
        : {}),
      ...(trainedModel
        ? {
            trainCount: trainedModel.evaluation.trainCount,
            testCount: trainedModel.evaluation.testCount,
            evaluatedClassCount:
              trainedModel.evaluation.evaluatedClassCount ?? derivedEvalMeta?.evaluatedClassCount,
            missingTestClasses:
              trainedModel.evaluation.missingTestClasses ?? derivedEvalMeta?.missingTestClasses,
            evaluationWarnings: resolvedWarnings,
          }
        : {}),
      modelMetrics: trainedModel
        ? {
            accuracy: trainedModel.evaluation.accuracy,
            macroPrecision: trainedModel.evaluation.macroPrecision,
            macroRecall: trainedModel.evaluation.macroRecall,
            macroF1: trainedModel.evaluation.macroF1,
          }
        : null,
      datasetSourceName: datasetReport?.sourceName ?? trainedModel?.datasetSourceName ?? null,
      datasetRecordCount: datasetReport?.validRows ?? null,
      classCounts: { ...predictionSummary.classCounts },
      topContributingFactors: predictionSummary.topContributingFactors.slice(0, 6).map((f) => ({
        feature: f.feature,
        importancePct: f.importancePct,
      })),
      highestRiskRegions: predictionSummary.highestRiskRegions.slice(0, 6).map((r) => ({
        sector: r.sector,
        quadrant: r.quadrant,
        meanScore: r.meanScore,
        criticalCells: r.criticalCells,
        highCells: r.highCells,
        dominantClass: r.dominantClass,
      })),
    },
    multiAgent: {
      autonomousEnabled: agentState.config.autonomousEnabled,
      totalUnits: agentState.agents.length,
      activeInterventions: agentState.metrics.activeInterventions,
      totalTravelDistanceKm: agentState.metrics.totalTravelDistanceKm,
      totalResourceConsumption: agentState.metrics.totalResourceConsumption,
      remainingResourcePct: agentState.metrics.remainingResourcePct,
      successfulSuppressions: agentState.metrics.successfulSuppressions,
      unassignedHighPriorityTargets: agentState.metrics.unassignedHighPriorityTargets,
      averageResponseTimeMin: agentState.metrics.averageResponseTimeMin,
      agents: agentState.agents.map((a) => ({
        id: a.id,
        callsign: a.callsign,
        type: a.type,
        status: a.status,
        position: { x: a.position.x, y: a.position.y },
        remainingResources: a.remainingResources,
        waterCapacity: a.waterCapacity,
        assignedTarget: a.assignedTarget
          ? {
              x: a.assignedTarget.x,
              y: a.assignedTarget.y,
              priorityScore: a.assignedTarget.priorityScore,
              reason: a.assignedTarget.reason,
            }
          : null,
        suppressionsCount: a.suppressionsCount,
      })),
      priorityTargets: agentState.priorityTargets.slice(0, 8).map((t) => ({
        x: t.x,
        y: t.y,
        priorityScore: t.priorityScore,
        riskClass: t.riskClass,
        isBurning: t.isBurning,
        reason: t.reason,
        assignedAgentId: t.assignedAgentId,
      })),
    },
    optimizationAndEvaluation: {
      algorithm: `Exact Kuhn-Munkres (Hungarian) Assignment (spacing ${agentState.config.minTargetSpacing}, en-route reassign threshold ${agentState.config.reassignmentThresholdPct}%)`,
      objectiveSummary: OPTIMIZATION_METHODOLOGY_SPEC.objectiveFunction,
      baselineStrategy: 'Nearest Active Fire (Greedy Sequential)',
      hasLatestExperiment: latestExperiment !== null,
      latestExperiment: latestExperiment
        ? {
            id: latestExperiment.id,
            name: latestExperiment.config.name,
            createdAt: latestExperiment.createdAt,
            presetId: latestExperiment.config.presetId,
            seed: latestExperiment.config.seed,
            durationSteps: latestExperiment.config.durationSteps,
            controlledConditionsVerified: latestExperiment.comparison.controlledConditionsVerified,
            overallVerdict: latestExperiment.comparison.overallVerdict,
            verdictExplanation: latestExperiment.comparison.verdictExplanation,
            baselineMetrics: {
              totalBurnedAreaHa: latestExperiment.baseline.metrics.totalBurnedAreaHa,
              finalBurnedAreaHa: latestExperiment.baseline.metrics.finalBurnedAreaHa,
              timeToContainmentMin: latestExperiment.baseline.metrics.timeToContainmentMin,
              totalWaterConsumed: latestExperiment.baseline.metrics.totalWaterConsumed,
              totalTravelDistanceKm: latestExperiment.baseline.metrics.totalTravelDistanceKm,
              successfulSuppressions: latestExperiment.baseline.metrics.successfulSuppressions,
              remainingResources: latestExperiment.baseline.metrics.remainingResources,
              uncontainedActiveFires: latestExperiment.baseline.metrics.uncontainedActiveFires,
            },
            optimizedMetrics: {
              totalBurnedAreaHa: latestExperiment.optimized.metrics.totalBurnedAreaHa,
              finalBurnedAreaHa: latestExperiment.optimized.metrics.finalBurnedAreaHa,
              timeToContainmentMin: latestExperiment.optimized.metrics.timeToContainmentMin,
              totalWaterConsumed: latestExperiment.optimized.metrics.totalWaterConsumed,
              totalTravelDistanceKm: latestExperiment.optimized.metrics.totalTravelDistanceKm,
              successfulSuppressions: latestExperiment.optimized.metrics.successfulSuppressions,
              remainingResources: latestExperiment.optimized.metrics.remainingResources,
              uncontainedActiveFires: latestExperiment.optimized.metrics.uncontainedActiveFires,
            },
            comparisons: latestExperiment.comparison.comparisons.map((c) => ({
              label: c.label,
              unit: c.unit,
              baselineValue: c.baselineValue,
              optimizedValue: c.optimizedValue,
              relativeImprovementPct: c.relativeImprovementPct,
              interpretation: c.interpretation,
            })),
          }
        : null,
    },
    environmentalProvenance,
  };
}
