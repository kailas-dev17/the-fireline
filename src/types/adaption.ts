import type {
  EnvironmentalParams,
  FirefightingUnit,
  InputSourceCategory,
  SectorRiskSummary,
  SimulationMetrics,
  TerrainPresetId,
} from './fireline.ts';

export type HistoricalDataSourceClassification =
  | 'not_supplied'
  | 'user_uploaded'
  | 'synthetic_template_demo'
  | 'unknown';

export interface AdaptionEnvironmentalProvenanceSummary {
  externalObservationsIntegrated: boolean;
  spatialLayers: {
    category: InputSourceCategory;
    providerId: string | null;
    isRealDataset: boolean;
    layers: string[];
    syntheticFallbackLayers?: string[];
  };
  weatherAndControls: {
    category: 'scenario_configured';
    isLiveObservation: false;
    inputs: string[];
  };
  derivedInputs: string[];
  historicalFireData: {
    present: boolean;
    sourceClassification: HistoricalDataSourceClassification;
    note: string;
  };
  interpretationConstraints: {
    simulationIsExperimental: true;
    riskScoresAreModelDerived: true;
    projectionsAreExperimentalNotOperational: true;
    aiProvidesDecisionSupportOnly: true;
  };
  limitations: string[];
}

export interface AdaptionMonitoredAssetThreat {
  id: string;
  name: string;
  assetType: string;
  gridCell: { x: number; y: number };
  riskScore: number;
  riskClass: string;
  scoreSource?: 'predictive_model_score';
}

export interface AdaptionWindConvention {
  directionIsFromDeg: number;
  windFrom: string;
  windToward: string;
  convention: string;
}

export interface AdaptionSimulationContext {
  presetId: TerrainPresetId;
  seed: number;
  tick: number;
  elapsedMinutes: number;
  gridScale: { width: number; height: number; cellMeters: number; totalSqKm: number };
  environment: EnvironmentalParams;
  windConvention?: AdaptionWindConvention;
  sectorRiskSource?: 'ca_ignition_risk_field';
  projectedSpreadAvailable?: boolean;
  metrics: SimulationMetrics;
  sectors: SectorRiskSummary[];
  monitoredInfrastructure?: AdaptionMonitoredAssetThreat[];
  gridProvenance?: {
    source: 'active_client_grid' | 'server_default_seed_reconstruction';
    isExactLiveClientGrid: boolean;
    note?: string;
  };
}

export interface AdaptionPredictiveContext {
  modelSource: 'trained_random_forest' | 'heuristic_baseline';
  scoreScale?: 'predictive_model_score';
  isTrainedMlModel?: boolean;
  factorMethodology?: 'rf_mdi_in_sample_gini' | 'heuristic_weights';
  datasetClassification?: 'user_uploaded' | 'synthetic_template_demo' | 'blackout_cal01_calibration' | 'unknown';
  validationMethod?: 'row_level_random_stratified' | 'leave_one_checkpoint_out';
  preprocessingScope?: 'train_only' | 'legacy_global';
  trainCount?: number;
  testCount?: number;
  evaluatedClassCount?: number;
  missingTestClasses?: string[];
  evaluationWarnings?: Array<{
    code: string;
    severity: 'warning' | 'info';
    title: string;
    message: string;
  }>;
  modelMetrics: {
    accuracy: number;
    macroPrecision: number;
    macroRecall: number;
    macroF1: number;
  } | null;
  datasetSourceName: string | null;
  datasetRecordCount: number | null;
  classCounts: {
    LOW: number;
    MODERATE: number;
    HIGH: number;
    CRITICAL: number;
  };
  topContributingFactors: Array<{ feature: string; importancePct: number }>;
  highestRiskRegions: Array<{
    sector: string;
    quadrant: string;
    meanScore: number;
    criticalCells: number;
    highCells: number;
    dominantClass: string;
  }>;
}

export interface AdaptionAgentContext {
  autonomousEnabled: boolean;
  totalUnits: number;
  activeInterventions: number;
  totalTravelDistanceKm: number;
  totalResourceConsumption: number;
  remainingResourcePct: number;
  successfulSuppressions: number;
  unassignedHighPriorityTargets: number;
  averageResponseTimeMin: number;
  agents: Array<{
    id: string;
    callsign: string;
    type: string;
    status: string;
    position: { x: number; y: number };
    remainingResources: number;
    waterCapacity: number;
    assignedTarget: { x: number; y: number; priorityScore: number; reason: string } | null;
    suppressionsCount: number;
  }>;
  priorityTargets: Array<{
    x: number;
    y: number;
    priorityScore: number;
    riskClass: string;
    isBurning: boolean;
    reason: string;
    assignedAgentId: string | null;
  }>;
}

export interface AdaptionOptimizationContext {
  algorithm: string;
  objectiveSummary: string;
  baselineStrategy: string;
  hasLatestExperiment: boolean;
  latestExperiment: {
    id: string;
    name: string;
    createdAt: string;
    presetId: string;
    seed: number;
    durationSteps: number;
    controlledConditionsVerified: boolean;
    overallVerdict: string;
    verdictExplanation: string;
    baselineMetrics: {
      totalBurnedAreaHa: number;
      finalBurnedAreaHa: number;
      timeToContainmentMin: number | null;
      totalWaterConsumed: number;
      totalTravelDistanceKm: number;
      successfulSuppressions: number;
      remainingResources: number;
      uncontainedActiveFires: number;
    };
    optimizedMetrics: {
      totalBurnedAreaHa: number;
      finalBurnedAreaHa: number;
      timeToContainmentMin: number | null;
      totalWaterConsumed: number;
      totalTravelDistanceKm: number;
      successfulSuppressions: number;
      remainingResources: number;
      uncontainedActiveFires: number;
    };
    comparisons: Array<{
      label: string;
      unit: string;
      baselineValue: number | null;
      optimizedValue: number | null;
      relativeImprovementPct: number | null;
      interpretation: string;
    }>;
  } | null;
}

export interface AdaptionWildfireContext {
  schemaVersion: '1.0';
  focusTopic: string;
  simulation: AdaptionSimulationContext;
  predictive: AdaptionPredictiveContext;
  multiAgent: AdaptionAgentContext;
  optimizationAndEvaluation: AdaptionOptimizationContext;
  environmentalProvenance?: AdaptionEnvironmentalProvenanceSummary;
  legacyUnitsSummary?: Array<{
    id: string;
    callsign: string;
    type: FirefightingUnit['type'];
    status: FirefightingUnit['status'];
    position: FirefightingUnit['position'];
    waterCapacityPct: number;
  }>;
}

export interface AdaptionAnalysisSections {
  wildfireSituationAnalysis: string;
  highRiskRegionExplanations: string[];
  infrastructureThreats?: string[];
  resourceDeploymentAssessment: string[];
  alternativeInterventionRecommendations: string[];
  baselineVsOptimizedExplanation: string;
  uncertaintyAndLimits: string;
}

export type AdaptionRequestStatus =
  | 'live_ok'
  | 'fallback_used'
  | 'unconfigured'
  | 'failed';

export interface AdaptionTokenUsage {
  inputTokens: number | null;
  outputTokens: number | null;
  totalTokens: number | null;
}

export interface AdaptionProvenance {
  requestId: string;
  responseId?: string | null;
  providerId: 'adaption_ai';
  status: AdaptionRequestStatus;
  isLiveAdaptionResponse: boolean;
  isFallback: boolean;
  modelReported: string | null; // STRICT: actual model echoed by Adaption or null (never fabricated)
  configuredModelEnv: string | null;
  endpointHost: string | null;
  httpStatus: number | null;
  latencyMs: number;
  tokenUsage?: AdaptionTokenUsage | null;
  payloadSha256Prefix: string;
  timestamp: string;
  reason: string;
  errorCode?: string | null;
}

export type AdaptionValidationStatus = 'passed' | 'passed_with_warnings' | 'truncated';

export type AdaptionValidationSeverity = 'warning' | 'info';

export type AdaptionValidationWarningCode =
  | 'EXPERIMENT_UNSUPPORTED_COMPARISON'
  | 'EXPERIMENT_UNSUPPORTED_PERCENTAGE'
  | 'EXPERIMENT_UNSUPPORTED_WINNER'
  | 'EXPERIMENT_ID_MISMATCH'
  | 'BURNING_CELLS_MISMATCH'
  | 'BURNED_CELLS_MISMATCH'
  | 'AFFECTED_HA_MISMATCH'
  | 'UNITS_COUNT_MISMATCH'
  | 'WATER_PCT_MISMATCH'
  | 'WATER_CONSUMED_MISMATCH'
  | 'MISSING_SYNTHETIC_DISCLOSURE'
  | 'MODEL_PROVENANCE_MISMATCH'
  | 'UNCALIBRATED_PROBABILITY_CLAIM'
  | 'PROJECTED_SPREAD_UNSUPPORTED'
  | 'EXTERNAL_OBSERVATION_UNSUPPORTED'
  | 'RESPONSE_TRUNCATED'
  | 'EXTRACTED_FROM_PROSE';

export interface AdaptionValidationWarning {
  code: AdaptionValidationWarningCode;
  section: keyof AdaptionAnalysisSections | 'response';
  severity: AdaptionValidationSeverity;
  message: string;
  expected?: string;
  observed?: string;
}

export interface AdaptionValidationReport {
  status: AdaptionValidationStatus;
  isComplete: boolean;
  wasTruncated: boolean;
  extractedFromProse: boolean;
  warnings: AdaptionValidationWarning[];
  checkedAt: string;
}

export interface AdaptionContextSnapshot {
  presetId: string;
  tick: number;
  elapsedMinutes?: number;
  burningCells: number;
  burnedCells?: number;
  totalAffectedHa: number;
  windDirectionDeg?: number;
  windFrom?: string;
  windToward?: string;
  windSpeedKmh?: number;
  humidityPct?: number;
  highestCaSectorMeanRisk?: number | null;
  highestPredictiveRegionMeanScore?: number | null;
  predictiveSource: string;
  isTrainedMlModel?: boolean;
  totalUnits?: number;
  activeOrEnRouteUnits?: number;
  idleUnits?: number;
  remainingResourcePct?: number;
  waterUnitsConsumed?: number;
  hasLatestExperiment?: boolean;
  experimentId: string | null;
  projectedSpreadAvailable?: boolean;
}

export interface AdaptionRequestLogEntry {
  id: string;
  createdAt: string;
  focusTopic: string;
  provenance: AdaptionProvenance;
  sections: AdaptionAnalysisSections | null;
  validation?: AdaptionValidationReport | null;
  rawOutputPreview?: string | null;
  contextSnapshot: AdaptionContextSnapshot;
  errorDetail: string | null;
}

export interface AdaptionStatusSnapshot {
  configured: boolean;
  hasEndpoint: boolean;
  hasApiKey: boolean;
  endpointValid: boolean;
  endpointHost: string | null;
  endpointValidationMessage: string | null;
  configuredModelEnv: string | null;
  timeoutMs: number;
  adapterVersion: string;
  statusNote: string;
}
