import type {
  EnvironmentalParams,
  GridPoint,
  TerrainPresetId,
} from '../types/fireline.ts';
import type {
  AllocationStrategy,
  ContainmentContingencySummary,
  ExperimentAgentConfig,
  ExperimentComparisonSummary,
  MultiSeedMetricSummary,
} from '../optimization/types.ts';

export type StressScenarioCategory =
  | 'environmental'
  | 'ignition_pattern'
  | 'resource_fleet'
  | 'predictive_eval';

export type FleetPresetId =
  | 'full'
  | 'half'
  | 'severe_scarcity'
  | 'ground_only'
  | 'aerial_heavy'
  | 'mixed_balanced';

export interface WindScheduleEntry {
  fromStep: number; // 1-based inclusive
  windDirectionDeg: number;
  windSpeedKmh?: number;
}

export interface StressScenarioDef {
  id: string;
  name: string;
  category: StressScenarioCategory;
  description: string;
  originClassification: 'synthetic_stress';
  presetId: TerrainPresetId;
  params: Partial<EnvironmentalParams>;
  windSchedule?: WindScheduleEntry[];
  initialIgnition?: GridPoint;
  extraIgnitions?: GridPoint[];
  durationSteps: number;
  fleetPreset: FleetPresetId;
  baseSeed: number;
  pairCount: number;
  tags: string[];
}

export interface FleetConfigurationSummary {
  fleetPreset: FleetPresetId;
  label: string;
  totalEnabled: number;
  suppressionUnits: number;
  groundUnits: number;
  aerialUnits: number;
  reconUnits: number;
  totalWaterCapacity: number;
  isSyntheticVariant: boolean;
}

export interface FailureWarning {
  code:
    | 'unreachable_target'
    | 'repeated_reassignment'
    | 'unattended_threats'
    | 'excessive_resource_consumption'
    | 'unreachable_asset'
    | 'clamped_scenario_input'
    | 'degenerate_statistical_comparison'
    | 'insufficient_sample_size'
    | 'predictive_high_false_negatives'
    | 'predictive_high_false_positives'
    | 'early_boundary_contact'
    | 'execution_error';
  severity: 'info' | 'warning' | 'critical';
  message: string;
  detail?: string;
  strategy?: AllocationStrategy;
}

export interface PredictiveEvalMetrics {
  horizonSteps: number;
  horizonMinutes: number;
  modelOrigin: 'trained_random_forest' | 'heuristic_baseline';
  isSyntheticOutcomeEval: true;
  evaluatedUnburnedCells: number;
  tp: number; // predicted HIGH/CRITICAL and burned/burning by horizon
  fp: number; // predicted HIGH/CRITICAL and remained unburned
  tn: number; // predicted LOW/MODERATE and remained unburned
  fn: number; // predicted LOW/MODERATE and burned/burning by horizon
  predictedHighRiskCount: number;
  actualBurnedCount: number;
  highRiskUnburnedCount: number;
  unpredictedSpreadCount: number;
  precision: number | null;
  recall: number | null;
  specificity: number | null;
  f1: number | null;
  accuracy: number | null;
  uncalibratedScoreWarning: string;
}

export interface AgentWorkloadSummary {
  id: string;
  callsign: string;
  type: ExperimentAgentConfig['type'];
  distanceKm: number;
  waterConsumed: number;
  waterRefilled: number;
  suppressions: number;
  interventions: number;
  reassignments: number;
  unreachableEvents: number;
}

export interface StrategyStressSnapshot {
  strategy: AllocationStrategy;
  seed: number;
  finalTick: number;
  totalBurnedAreaHa: number;
  finalBurnedAreaHa: number;
  contained: boolean;
  timeToContainmentMin: number | null;
  uncontainedActiveFires: number;
  totalWaterConsumed: number;
  totalWaterRefilled: number;
  totalAvailableCapacity: number;
  resourceUtilizationPct: number;
  tankTurnoverRatio: number;
  totalTravelDistanceKm: number;
  successfulSuppressions: number;
  successfulSuppressionRatePct: number;
  duplicateAssignments: number;
  meanUnattendedThreats: number;
  agentWorkloadBalancePct: number;
  resourceAllocationEfficiency: number;
  averageResponseTimeMin: number;
  unreachableTargetEvents: number;
  reassignmentEvents: number;
  boundaryCellsBurned: number;
  ecologicalCellsBurned: number;
  settlementCellsBurned: number;
  finalGridSnapshotChecksum: number;
  perAgentWorkload: AgentWorkloadSummary[];
}

export interface StressPairSummary {
  pairIndex: number;
  seed: number;
  controlledConditionsVerified: boolean;
  overallVerdict: ExperimentComparisonSummary['overallVerdict'];
  baseline: StrategyStressSnapshot;
  optimized: StrategyStressSnapshot;
}

export interface StressScenarioRunRecord {
  id: string;
  scenarioId: string;
  scenarioName: string;
  category: StressScenarioCategory;
  description: string;
  presetId: TerrainPresetId;
  datasetProvenance: {
    origin: 'synthetic_stress_scenario';
    isRealWorldData: false;
    note: string;
  };
  envParams: EnvironmentalParams;
  clampedParamKeys: string[];
  windScheduleApplied: WindScheduleEntry[];
  ignitionConfig: {
    primary: GridPoint;
    extraIgnitions: GridPoint[];
    totalIgnitionPoints: number;
  };
  fleetSummary: FleetConfigurationSummary;
  durationSteps: number;
  baseSeed: number;
  derivedSeeds: number[];
  completedPairs: number;
  allControlledConditionsVerified: boolean;
  status: 'completed' | 'warning' | 'failed';
  errorMessage?: string;
  verdictCounts: Record<ExperimentComparisonSummary['overallVerdict'], number>;
  containmentContingency: ContainmentContingencySummary;
  metricSummaries: MultiSeedMetricSummary[];
  coordinationMetricSummaries: MultiSeedMetricSummary[];
  unreachableAssets: Array<{ id: string; name: string; category: string; gridCell: GridPoint }>;
  baselineUnreachableTargetTotal: number;
  optimizedUnreachableTargetTotal: number;
  baselineReassignmentTotal: number;
  optimizedReassignmentTotal: number;
  baselineBoundaryBurnedMax: number;
  optimizedBoundaryBurnedMax: number;
  baselineEcologicalBurnedMax: number;
  optimizedEcologicalBurnedMax: number;
  baselineSettlementBurnedMax: number;
  optimizedSettlementBurnedMax: number;
  predictiveEval: PredictiveEvalMetrics | null;
  warnings: FailureWarning[];
  runtimeMs: number;
  createdAt: string;
}

export interface StressTestBatchRecord {
  id: string;
  name: string;
  suiteType: StressScenarioCategory | 'full_suite' | 'custom';
  createdAt: string;
  runtimeMs: number;
  dataOrigin: 'synthetic_stress_evaluation';
  totalScenarios: number;
  completedScenarios: number;
  warningCount: number;
  criticalWarningCount: number;
  multipleComparisonsCaveat: string;
  runs: StressScenarioRunRecord[];
}
