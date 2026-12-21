import type { MultiSeedExperimentRecord } from '../optimization/types.ts';
import type { StressTestBatchRecord } from '../stressTesting/types.ts';
import type { GridPoint, TerrainPresetId } from '../types/fireline.ts';

export type EvidenceProvenanceTag =
  | 'observed_simulation'
  | 'derived_metric'
  | 'synthetic_benchmark'
  | 'heuristic_recommendation'
  | 'insufficient_evidence';

export type ConfidenceLevel = 'high' | 'moderate' | 'low' | 'insufficient';

export interface EvidenceLink {
  sourceType: 'live_simulation' | 'multi_seed_benchmark' | 'stress_test_batch' | 'stress_scenario';
  sourceId: string;
  label: string;
  navigateTo?: 'simulation' | 'agents' | 'evaluation' | 'explorer' | 'predictive';
}

export interface AllocationExplanationRecord {
  agentId: string;
  callsign: string;
  agentType: string;
  status: string;
  /** Fields directly recorded on agent.assignedTarget and agent state at decision time */
  recordedDecisionInputs: {
    target: GridPoint;
    priorityScore: number;
    riskClass: string;
    reason: string;
    assignedAtTick: number;
    initialDispatchTick: number | null;
    reassignmentCount: number;
    previousTarget: GridPoint | null;
    manualOverride: boolean;
    remainingResources: number;
    waterCapacity: number;
    resourceCostPerIntervention: number;
    operationalRange: number;
    suppressionPower: number;
    movementSpeed: number;
  };
  /** Fields reconstructed after assignment from current grid, targets, and assets */
  reconstructedContext: {
    estimatedRemainingPathCells: number;
    estimatedEtaMinutes: number | null;
    nearestAssetCategory: string | null;
    nearestAssetName: string | null;
    nearestAssetDistanceM: number | null;
    matchedPriorityAssetBonus: number | null;
    matchedPriorityDistanceToFireM: number | null;
    competingUnassignedTargets: number;
    alternativeIdleAgents: string[];
    alternativeReasonNote: string;
  };
  /** Explicit disclosure of decision inputs NOT persisted by the current allocator */
  notRecordedDisclosure: string[];
  provenance: EvidenceProvenanceTag;
}

export type StrategyOutcomeClassification =
  | 'optimized_better'
  | 'baseline_better'
  | 'negligible_or_tied'
  | 'mixed_tradeoffs'
  | 'insufficient_data';

export interface StrategyEvidenceFinding {
  id: string;
  sourceType: 'multi_seed_benchmark' | 'stress_scenario';
  sourceBatchId: string;
  sourceId: string;
  title: string;
  presetId: TerrainPresetId;
  fleetLabel: string;
  pairCount: number;
  classification: StrategyOutcomeClassification;
  significantAtAlpha05: boolean;
  burnBaseMeanHa: number | null;
  burnOptMeanHa: number | null;
  burnMedianDiffHa: number | null;
  burnPValue: number | null;
  containmentBase: number;
  containmentOpt: number;
  waterBaseMean: number | null;
  waterOptMean: number | null;
  dupBaseMean: number | null;
  dupOptMean: number | null;
  reassignBaseTotal: number | null;
  reassignOptTotal: number | null;
  unreachableBaseTotal: number | null;
  unreachableOptTotal: number | null;
  interpretation: string;
  provenance: EvidenceProvenanceTag;
}

export interface StrategyAnalysisSummary {
  totalMultiSeedBatches: number;
  totalStressScenarios: number;
  hasSufficientEvidence: boolean;
  optimizedAdvantageCount: number;
  baselineAdvantageCount: number;
  negligibleCount: number;
  mixedCount: number;
  findings: StrategyEvidenceFinding[];
  keyPatterns: Array<{
    code:
      | 'reassignment_churn_link'
      | 'fleet_scarcity_convergence'
      | 'aerial_capacity_effect'
      | 'terrain_sensitivity'
      | 'reachability_gap'
      | 'ecological_settlement_outcome'
      | 'insufficient_benchmark_data';
    title: string;
    detail: string;
    evidenceIds: string[];
    provenance: EvidenceProvenanceTag;
  }>;
}

export interface OperationalRecommendation {
  id: string;
  category:
    | 'reassignment_control'
    | 'asset_protection'
    | 'reachability_aerial'
    | 'fleet_capacity'
    | 'risk_saturation'
    | 'strategy_selection'
    | 'evidence_gap';
  severity: 'critical' | 'warning' | 'info';
  /** 1. Actionable recommendation */
  recommendation: string;
  /** 2. Concrete supporting evidence */
  supportingEvidence: string;
  /** 3. Key numeric simulation / benchmark metrics */
  relevantMetrics: Array<{ label: string; value: string }>;
  /** 4. Expected operational benefit or trade-off */
  expectedBenefitOrTradeoff: string;
  /** 5. Honest confidence classification */
  confidence: ConfidenceLevel;
  /** 6. Provenance classification */
  provenance: EvidenceProvenanceTag;
  /** 7. Conditions under which this recommendation may become invalid */
  invalidationConditions: string[];
  /** Explicit trace links back to persisted records or live view */
  evidenceLinks: EvidenceLink[];
}

export interface ExplainableRiskSummary {
  modelOrigin: 'trained_random_forest' | 'heuristic_baseline';
  modelName: string;
  isUncalibrated: true;
  classificationThresholds: Array<{ label: string; range: string }>;
  topFactors: Array<{
    feature: string;
    label: string;
    influencePct: number;
    source: 'rf_split_importance' | 'heuristic_configured_weight';
  }>;
  liveHighPlusCriticalCount: number;
  liveEvaluatedUnburnedPct: number;
  saturationWarningActive: boolean;
  saturationWarningMessage: string | null;
  stressSaturationEvidenceId: string | null;
  limitations: string[];
  provenance: EvidenceProvenanceTag;
}

export interface DecisionIntelligenceReport {
  schemaVersion: 'the_fireline_f6_decision_intel_v1';
  generatedAt: string;
  dataOrigin: 'synthetic_simulation_and_benchmarks';
  liveContext: {
    presetId: TerrainPresetId;
    seed: number;
    tick: number;
    burningCells: number;
    totalAffectedHa: number;
    containmentPct: number;
    activeSuppressionUnits: number;
    totalWaterCapacity: number;
    remainingResourcePct: number;
    unattendedThreats: number;
    duplicateAssignments: number;
    averageResponseTimeMin: number;
  };
  evidenceInventory: {
    multiSeedBatchesCount: number;
    stressBatchesCount: number;
    stressScenariosCount: number;
    hasPersistedBenchmarks: boolean;
  };
  allocationExplanations: AllocationExplanationRecord[];
  strategyAnalysis: StrategyAnalysisSummary;
  riskExplanation: ExplainableRiskSummary;
  recommendations: OperationalRecommendation[];
  topThreats: Array<{
    id: string;
    name: string;
    category: string;
    threatLevel: string;
    distanceToFireM: number | null;
    predictedRiskScore: number | null;
    envelopeBand: 0 | 1 | 2 | 3;
    isRealWorldCoordinate: false;
  }>;
  globalDisclosures: string[];
}

export interface PersistedEvidencePayload {
  multiSeedExperiments: MultiSeedExperimentRecord[];
  stressBatches: StressTestBatchRecord[];
  lastUpdatedAt: string | null;
}
