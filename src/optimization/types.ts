import type { AgentType } from '../agents/types.ts';
import type { BaseOrigin, EnvironmentalParams, GridPoint, TerrainPresetId } from '../types/fireline.ts';

export type AllocationStrategy = 'baseline_nearest' | 'optimized_hungarian';

export interface ExperimentAgentConfig {
  id: string;
  callsign: string;
  type: AgentType;
  enabled: boolean;
  startPosition: GridPoint;
  basePosition: GridPoint;
  baseSector?: string;
  baseOrigin?: BaseOrigin;
  baseStationId?: string | null;
  movementSpeed: number;
  waterCapacity: number;
  resourceCostPerIntervention: number;
  operationalRange: number;
  suppressionPower: number;
  cooldownDuration: number;
}

export interface ExperimentConfig {
  name: string;
  presetId: TerrainPresetId;
  initialIgnition: GridPoint;
  params: EnvironmentalParams;
  durationSteps: number; // each step = 10 minutes
  seed: number;
  refillThresholdPct: number;
  refillRatePerStep: number;
  minTargetSpacing: number;
  reassignmentThresholdPct: number;
  agents: ExperimentAgentConfig[];
}

export interface StrategyStepPoint {
  tick: number;
  elapsedMinutes: number;
  burningCells: number;
  burnedCells: number;
  totalAffectedHa: number;
  firebreakCells: number;
  cumulativeWaterConsumed: number;
  cumulativeTravelDistanceKm: number;
  cumulativeSuppressions: number;
  cumulativeInterventions: number;
  remainingResources: number;
  remainingResourcePct: number;
  unassignedHighPriorityTargets: number;
}

export interface StrategyMetricsSummary {
  totalBurnedAreaHa: number;       // total cells ever burned or currently burning (Burning + Burned)
  finalBurnedAreaHa: number;       // cells in Burned state at end of run
  timeToContainmentMin: number | null; // null when active fires remain at end of run
  contained: boolean;
  totalWaterConsumed: number;
  totalWaterRefilled?: number;     // cumulative water/retardant units refilled at base
  totalAvailableCapacity?: number; // initial enabled fleet capacity + cumulative refills
  resourceUtilizationPct: number;  // % of total available capacity (initial + refills) expended [0..100]
  tankTurnoverRatio?: number;      // cumulative consumption / initial single-tank capacity (tank-loads)
  totalTravelDistanceKm: number;
  totalTravelDistanceCells: number;
  successfulSuppressions: number;
  successfulSuppressionRatePct: number; // % of suppression deployment turns that extinguished >= 1 cell
  interventionsCount: number;
  duplicateAssignments: number;    // cumulative overlapping assignments on already-covered clusters
  meanUnattendedThreats: number;   // mean active perimeter cells outside assigned target coverage per active tick
  agentWorkloadBalancePct: number; // Jain fairness index (0..100%) across enabled suppression units (descriptive trade-off for heterogeneous fleets)
  resourceAllocationEfficiency: number; // burning cells extinguished per 100 water units consumed
  remainingResources: number;
  totalWaterCapacity: number;
  remainingResourcePct: number;
  uncontainedActiveFires: number;
  averageResponseTimeMin: number;
}

export interface StrategyRunResult {
  strategy: AllocationStrategy;
  label: string;
  seed: number;
  durationSteps: number;
  finalTick: number;
  metrics: StrategyMetricsSummary;
  timeSeries: StrategyStepPoint[];
  finalGridSnapshotChecksum: number;
}

export interface MetricComparison {
  key: keyof StrategyMetricsSummary | 'burnedArea';
  label: string;
  unit: string;
  baselineValue: number | null;
  optimizedValue: number | null;
  delta: number | null;               // optimized - baseline
  relativeImprovementPct: number | null; // positive = optimized is better; null when undefined
  higherIsBetter: boolean;
  interpretation: 'improved' | 'worsened' | 'tied' | 'not_comparable';
}

export interface ExperimentComparisonSummary {
  comparisons: MetricComparison[];
  overallVerdict: 'optimized_better' | 'baseline_better' | 'mixed_tradeoffs' | 'equivalent';
  verdictExplanation: string;
  controlledConditionsVerified: boolean;
}

export interface ExperimentRecord {
  id: string;
  createdAt: string;
  runtimeMs: number;
  config: ExperimentConfig;
  baseline: StrategyRunResult;
  optimized: StrategyRunResult;
  comparison: ExperimentComparisonSummary;
  dataOrigin: 'controlled_simulation';
}

export const OPTIMIZATION_METHODOLOGY_SPEC = {
  title: 'Resource Optimisation & Evaluation Methodology',
  objectiveFunction:
    'Minimize global assignment cost C(a, t) = -(W_risk · riskScore + W_intensity · burnIntensity + W_asset · assetThreat + W_spread · spreadFactor + W_cap · capacityFit + W_eff · waterEfficiency) + W_dist · travelEtaCost + W_stale · burnoutPenalty + W_dup · coverageOverlapPenalty using exact Kuhn-Munkres (Hungarian) matching.',
  constraints: [
    'Reachability-enforced matching assigns Infinity cost to terrain-unreachable targets and scales cluster slots proportionally to local burning cell demand to curb redundant pile-ups.',
    'Ground agents (Engine, Hotshot Crew) navigate strictly via 8-connected A* / single-pass Dijkstra reachability avoiding water barriers, impassable extreme slope rock, and interior burning cells.',
    'Aerial units (Helitack, Air Tanker, Recon Drone) traverse directly over terrain barriers without diagonal corner blocking.',
    'Suppression interventions strictly require remaining water ≥ intervention cost, zero cooldown, and burning cells within operational range.',
    'Both baseline and optimised strategies share identical en-route blocked-path detection and A* rerouting around spreading fire in the shared movement loop; optimised allocation additionally applies hysteresis-guarded target reassignment when utility improvements exceed configured thresholds.',
  ],
  baselineMethodology:
    'Conventional nearest-active-fire dispatch. Eligible idle agents are greedily assigned to the closest active burning perimeter cell (or closest burning cell if no perimeter exists) using identical A* movement, blocked-path rerouting, speed, water capacity, cooldown, and suppression mechanics—without predictive risk scoring, wind alignment, asset threat, or global matching.',
  evaluationMethodology:
    'Both strategies execute independently from deep-cloned copies of the exact same initial 64 × 64 terrain grid, ignition point, environmental parameters, agent configurations, simulation duration, and random seed. Each simulation step uses a deterministic step-indexed PRNG. Relative improvement percentages are reported only where baseline denominators are mathematically non-zero and both runs yield comparable values.',
  assumptions: [
    'Each grid cell covers 100 m × 100 m (1 hectare); full domain spans 40.96 km².',
    'Each simulation step represents 10 minutes of elapsed operational time.',
    'No passive unit suppression bonuses are injected into the cellular automaton; all suppression originates strictly from simulated agent interventions.',
    'Containment is defined as zero active BURNING cells remaining on the grid.',
    'Monitored assets include settlements, critical infrastructure, operations staging, an Old-Growth Ecological Reserve, and a Sensitive Wildlife Habitat Corridor.',
  ],
  limitations: [
    'All outputs represent synthetic cellular-automaton simulations, not real-world wildfire observations or operationally certified forecasts.',
    'Centralized Hungarian assignment solves single-step matching without multi-horizon stochastic planning or reinforcement learning.',
    'Sequential in-tick agent execution reserves already-targeted cells within a tick so simultaneous overlapping deployments can incur zero-effect turns.',
    'Fire spread ignores ember spotting, crown-fire transitions, diurnal weather shifts, fuel moisture recovery, and real road networks.',
    'Tanker refill queues, aerial deconfliction altitudes, fuel endurance, and crew fatigue are not modeled.',
  ],
} as const;

// ============================================================================
// Stage E4.4a: Paired Multi-Seed Experiment & Statistical Summary Types
// ============================================================================

export const MULTI_SEED_BATCH_LIMITS = {
  minPairs: 1,
  maxPairs: 30,
  defaultPairs: 10,
  defaultBootstrapResamples: 1000,
  minBootstrapResamples: 200,
  maxBootstrapResamples: 5000,
  tieTolerance: 1e-6,
} as const;

export interface MultiSeedExperimentConfig {
  name: string;
  baseConfig: ExperimentConfig;
  baseSeed: number;
  pairCount: number; // validated integer in [1, 30]
  bootstrapResamples: number;
}

export interface MultiSeedPairStrategySnapshot {
  totalBurnedAreaHa: number;
  finalBurnedAreaHa: number;
  contained: boolean;
  timeToContainmentMin: number | null; // null when active fires remain at end of run
  totalWaterConsumed: number;
  totalTravelDistanceKm: number;
  successfulSuppressions: number;
  uncontainedActiveFires: number;
  finalTick: number;
  averageResponseTimeMin?: number;
  totalWaterRefilled?: number;
  totalAvailableCapacity?: number;
  resourceUtilizationPct?: number;
  tankTurnoverRatio?: number;
  successfulSuppressionRatePct?: number;
  duplicateAssignments?: number;
  meanUnattendedThreats?: number;
  agentWorkloadBalancePct?: number;
  resourceAllocationEfficiency?: number;
}

export interface MultiSeedPairSummary {
  pairIndex: number; // 0-based pair index in derivedSeeds
  seed: number;
  controlledConditionsVerified: boolean;
  overallVerdict: ExperimentComparisonSummary['overallVerdict'];
  baseline: MultiSeedPairStrategySnapshot;
  optimized: MultiSeedPairStrategySnapshot;
}

export interface PairedOutcomeCounts {
  wins: number;   // positive paired difference > tieTolerance (optimized better)
  losses: number; // negative paired difference < -tieTolerance (baseline better)
  ties: number;   // |paired difference| <= tieTolerance
  tieTolerance: number;
}

export interface DistributionSummary {
  count: number;
  mean: number | null;
  median: number | null;
  min: number | null;
  max: number | null;
  q1: number | null;
  q3: number | null;
  iqr: number | null;
}

export interface ConfidenceIntervalSummary {
  method: 'paired_t' | 'bootstrap_percentile';
  estimateName: 'mean_diff' | 'median_diff';
  confidenceLevel: number;
  sampleSize: number;
  estimate: number | null;
  lower: number | null;
  upper: number | null;
  standardError?: number | null;
  bootstrapResamples?: number;
  bootstrapSeed?: number;
  sufficientData: boolean;
  smallSampleWarning: boolean;
  note: string;
}

export interface StatisticalTestResult {
  test: 'wilcoxon_signed_rank';
  alternative: 'two_sided';
  method: 'exact_signed_rank' | 'normal_approx_with_ties' | 'insufficient_data';
  totalPairs: number;
  effectiveSampleSize: number;
  zeroDifferencesExcluded: number;
  tiesPresent: boolean;
  statisticWPlus: number | null;
  statisticWMinus: number | null;
  statisticW: number | null;
  pValue: number | null;
  significantAtAlpha05: boolean | null;
  sufficientData: boolean;
  smallSampleWarning: boolean;
  syntheticSeedWarning: string;
  note: string;
}

export interface MultiSeedMetricSummary {
  key: keyof MultiSeedPairStrategySnapshot | 'timeToContainmentMin';
  label: string;
  unit: string;
  higherIsBetter: boolean;
  signConvention: 'positive_means_optimized_better';
  pairCount: number;
  validPairCount: number;
  excludedPairsCount: number;
  baselineStats: DistributionSummary;
  optimizedStats: DistributionSummary;
  diffStats: DistributionSummary;
  meanDiff: number | null;
  medianDiff: number | null;
  diffIqr: number | null;
  outcomes: PairedOutcomeCounts;
  medianRelativeImprovementPct: number | null;
  relativeImprovementEligibleCount: number;
  relativeImprovementExcludedCount: number;
  meanDiffCI95: ConfidenceIntervalSummary;
  medianDiffCI95: ConfidenceIntervalSummary;
  wilcoxonTest: StatisticalTestResult;
  insufficientData: boolean;
  isTradeOffMetric?: boolean;
  note?: string;
}

export interface ContainmentContingencySummary {
  completedPairs: number;
  bothContained: number;
  optimizedOnlyContained: number;
  baselineOnlyContained: number;
  neitherContained: number;
  baselineContainedCount: number;
  optimizedContainedCount: number;
  baselineContainmentRate: number | null;
  optimizedContainmentRate: number | null;
  bothContainedRate: number | null;
  commonContainedTimeMetric: MultiSeedMetricSummary;
}

export interface MultiSeedExperimentRecord {
  id: string;
  createdAt: string;
  runtimeMs: number;
  dataOrigin: 'controlled_simulation';
  config: MultiSeedExperimentConfig;
  derivedSeeds: number[];
  completedPairs: number;
  allControlledConditionsVerified: boolean;
  pairSummaries: MultiSeedPairSummary[];
  metricSummaries: MultiSeedMetricSummary[];
  coordinationMetricSummaries?: MultiSeedMetricSummary[];
  containmentContingency: ContainmentContingencySummary;
  overallVerdictCounts: Record<ExperimentComparisonSummary['overallVerdict'], number>;
  methodology: {
    seedDerivation: string;
    signConvention: string;
    statisticalTests: string;
    censoringPolicy: string;
    syntheticSeedWarning?: string;
    multipleComparisonsWarning?: string;
    limitations: readonly string[];
  };
}

export type MultiSeedExecutionStatus =
  | 'idle'
  | 'running'
  | 'completed'
  | 'cancelled'
  | 'error';

export interface MultiSeedExecutionProgress {
  status: MultiSeedExecutionStatus;
  totalPairs: number;
  completedPairs: number;
  currentPairNumber: number; // 1-based while running (1..totalPairs), 0 when idle
  currentSeed: number | null;
  progressPct: number; // 0..100
  derivedSeeds: number[];
  partialSummaries: MultiSeedPairSummary[];
  errorMessage?: string;
}


