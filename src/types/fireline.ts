export const GRID_SIZE = 64;
export const CELL_METERS = 100; // Each cell = 100m × 100m (1 hectare)
export const CELL_HECTARES = 1; // 100m × 100m = 10,000 m² = 1 ha
export const DOMAIN_KM = (GRID_SIZE * CELL_METERS) / 1000; // 6.4 km × 6.4 km
export const DOMAIN_SQ_KM = DOMAIN_KM * DOMAIN_KM; // 40.96 km²
export const TOTAL_CELLS = GRID_SIZE * GRID_SIZE; // 4,096 cells
export const MINUTES_PER_STEP = 10; // Each simulation step represents 10 minutes

export const CellState = {
  Unburned: 0,
  Burning: 1,
  Burned: 2,
  Firebreak: 3,
  Water: 4,
} as const;

export type CellState = (typeof CellState)[keyof typeof CellState];

export type SimulationLifecycleStatus = 'idle' | 'running' | 'paused' | 'completed';

export type VegetationType =
  | 'pine_forest'
  | 'chaparral'
  | 'grassland'
  | 'alpine_meadow'
  | 'urban_edge'
  | 'bare_rock'
  | 'water';

export type TerrainPresetId = 'cedar_ridge' | 'mesa_canyon' | 'delta_basin';

export interface EnvironmentalParams {
  windDirectionDeg: number;       // Scenario-configured direction wind blows FROM (0 = N, 90 = E, 180 = S, 270 = W)
  windSpeedKmh: number;           // Scenario-configured 0 - 80 km/h (windFactor saturates at ~57.2 km/h)
  humidityPct: number;            // Scenario-configured 5 - 95 % relative humidity
  temperatureC: number;           // Scenario-configured 10 - 50 °C ambient temperature (at 400 m ref)
  vegetationDensity: number;      // Scenario-configured 0.1 - 1.5 density multiplier
  vegetationMoisturePct: number;  // Scenario-configured 5 - 80 % baseline fuel moisture
  terrainElevationOffsetM: number; // -200 to +800 m offset added to synthetic procedural elevation
  terrainSlopeFactor: number;     // Scenario-configured 0.0 - 2.5 slope influence multiplier
}

export interface GridPoint {
  x: number;
  y: number;
}

export type InputSourceCategory =
  | 'synthetic_procedural'
  | 'scenario_configured'
  | 'derived'
  | 'user_uploaded'
  | 'external_observed';

export type InputValidationStatus =
  | 'unvalidated_synthetic'
  | 'scenario_input'
  | 'user_supplied'
  | 'validated_external';

export interface EnvironmentalInputProvenance {
  inputId: string;
  sourceCategory: InputSourceCategory;
  sourceName: string | null;
  acquisitionMethod: string;
  units: string;
  acquiredAtIso: string | null;
  processingNotes: string;
  spatialCoverage: string | null;
  temporalCoverage: string | null;
  validationStatus: InputValidationStatus;
  limitations: string;
}

export interface SpatialSourceProviderMetadata {
  id: string;
  name: string;
  isRealDataset: boolean;
}

export interface SimulationGridData {
  size: number;
  seed: number;
  presetId: TerrainPresetId;
  initialIgnition: GridPoint;
  states: number[];       // CellState[] length 4096 (synthetic river/WUI geometry)
  burnTimer: number[];    // remaining burn steps per active cell
  elevation: number[];    // synthetic procedural elevation in meters (180m - 1240m; not real DEM)
  vegetation: VegetationType[]; // procedurally generated vegetation distribution
  fuelLoad: number[];     // 0.0 - 1.0 synthetic local fuel load
  moisture: number[];     // 0.0 - 1.0 synthetic baseline fuel moisture
  lastIgnitionProb: number[]; // diagnostic: ignition probability computed on previous step (0-1)
  sourceProvider?: SpatialSourceProviderMetadata; // optional spatial-layer origin metadata (does not describe scenario weather)
}

export interface SimulationHistoryPoint {
  tick: number;
  elapsedMinutes: number;
  activeCells: number;
  burnedCells: number;
  unburnedCells: number;
  firebreakCells: number;
  totalAffectedHa: number;
  spreadRateHaPerHr: number;
}

export interface SimulationMetrics {
  tick: number;
  elapsedMinutes: number;
  unburnedCells: number;
  burningCells: number;
  burnedCells: number;
  firebreakCells: number;
  waterCells: number;
  burnedAreaHa: number;
  totalAffectedHa: number;
  burnedAreaKm2: number;
  activePerimeterCells: number;
  spreadRateHaPerHr: number;
  /** Geometric Perimeter Protection Estimate (%): Water & Firebreak boundary edges vs. exposed unburned combustible edges (excludes Burned interior cells and out-of-bounds neighbors; not operational containment). */
  containmentEstimatePct: number;
  meanIgnitionRisk: number;
  highRiskCellsCount: number;
  maxRiskCell: { x: number; y: number; risk: number };
}

export type IncidentStatus = 'active' | 'contained' | 'monitoring' | 'resolved';
export type IncidentSeverity = 'critical' | 'high' | 'moderate' | 'low';

export interface WildfireIncident {
  id: string;
  name: string;
  sector: string;
  status: IncidentStatus;
  severity: IncidentSeverity;
  ignitionCell: GridPoint;
  areaHa: number;
  containmentPct: number;
  detectedAt: string;
  notes: string;
  dataOrigin: 'simulation_live' | 'illustrative_scenario';
}

export type UnitType =
  | 'engine'
  | 'hotshot_crew'
  | 'helicopter'
  | 'air_tanker'
  | 'recon_drone';

export type UnitStatus =
  | 'idle'
  | 'en_route'
  | 'suppressing'
  | 'cooldown'
  | 'refilling'
  | 'offline';

export type RiskClassLabel = 'LOW' | 'MODERATE' | 'HIGH' | 'CRITICAL';

export interface AssignedTarget {
  x: number;
  y: number;
  priorityScore: number;
  riskClass: RiskClassLabel;
  reason: string;
  assignedAtTick: number;
  initialDispatchTick?: number;
  reassignmentCount?: number;
  previousTarget?: GridPoint | null;
}

export type BaseOrigin = 'preset' | 'custom' | 'emergency_fallback' | 'legacy_unknown';

/**
 * Single canonical firefighting unit/agent model shared across Command Center,
 * Simulation, Predictive Intelligence, Resource Management, Multi-Agent Coordination,
 * Performance Evaluation, and backend persistence.
 */
export interface FirefightingUnit {
  id: string;
  callsign: string;
  type: UnitType;
  position: GridPoint;
  basePosition: GridPoint;
  baseOrigin?: BaseOrigin;             // explicit base identity (never inferred from coordinates alone)
  baseStationId?: string | null;       // canonical PRESET_STATIONS id when baseOrigin === 'preset'
  movementSpeed: number;               // grid cells per 10-minute step
  waterCapacity: number;               // max water/retardant resource units
  remainingResources: number;          // current water/retardant units (0..waterCapacity)
  resourceCostPerIntervention: number; // finite units deducted per suppression action
  operationalRange: number;            // suppression/recon radius in grid cells (1 cell = 100 m)
  suppressionPower: number;            // extinguishment potency (0.0 - 1.0)
  status: UnitStatus;
  cooldownDuration: number;            // steps required after each intervention
  cooldownRemaining: number;           // remaining cooldown steps
  assignedTarget: AssignedTarget | null;
  path: GridPoint[];                   // assigned A* navigation path remaining
  manualOverride: boolean;             // true when manually dispatched by operator
  crewCount: number;
  baseSector: string;
  assignedIncidentId: string | null;
  totalDistanceCells: number;
  totalResourcesConsumed: number;
  totalResourcesRefilled?: number;
  interventionsCount: number;
  suppressionsCount: number;           // burning cells actually extinguished
  responseTimeTicks: number;
  responsesCompleted: number;
}

export interface SectorRiskSummary {
  sector: string;
  quadrant: string;
  meanRisk: number;
  peakRisk: number;
  dominantFuel: VegetationType;
  activeCells: number;
  highRiskCells: number;
  exposureLabel: 'Critical' | 'Elevated' | 'Moderate' | 'Low';
}

export interface ProjectionEnvelopeSummary {
  horizonLabel: string;
  stepsAhead: number;
  projectedBurnedHa: number;
  projectedActiveCells: number;
  deltaHa: number;
  confidenceNote: string;
  modelOrigin: 'heuristic_cellular_automaton';
}

export interface PredictiveReport {
  generatedAt: string;
  modelName: string;
  dataOrigin: 'heuristic_cellular_automaton';
  disclaimer: string;
  meanIgnitionRisk: number;
  highRiskCells: number;
  criticalCells: number;
  sectors: SectorRiskSummary[];
  envelopes: ProjectionEnvelopeSummary[];
  vulnerableAssets: {
    id: string;
    name: string;
    gridCell: GridPoint;
    assetType: string;
    riskScore: number;
    distanceMeters: number;
    originLabel: string;
  }[];
}

export type AIProviderId = 'gemini_server' | 'adaption_ai' | 'deterministic_brief';

export interface AIProviderInfo {
  id: AIProviderId;
  name: string;
  status: 'connected' | 'not_configured' | 'awaiting_adapter' | 'local_rule_based';
  modelLabel: string;
  description: string;
  dataClassification: 'external_llm' | 'future_adapter' | 'non_ai_heuristic';
  capabilities: string[];
  adapterContractNote: string;
}

export interface AIEntryValidationWarning {
  code: string;
  section: string;
  severity: 'warning' | 'info';
  message: string;
  expected?: string;
  observed?: string;
}

export interface AIEntryValidationReport {
  status: 'passed' | 'passed_with_warnings' | 'truncated';
  isComplete?: boolean;
  wasTruncated?: boolean;
  extractedFromProse?: boolean;
  warnings: AIEntryValidationWarning[];
  checkedAt: string;
  note?: string;
}

export interface AIEntryGridProvenance {
  source: 'active_client_grid' | 'server_default_seed_reconstruction';
  isExactLiveClientGrid: boolean;
  note?: string;
}

export interface AIAnalysisEntry {
  id: string;
  providerId: AIProviderId;
  providerName: string;
  createdAt: string;
  focusTopic: string;
  dataOrigin: 'adaption_live' | 'adaption_fallback' | 'gemini_live' | 'deterministic_summary';
  modelUsed: string;
  executiveSummary: string;
  riskDrivers: string[];
  containmentRecommendations: string[];
  resourcePriorities: string[];
  uncertaintyAndLimits: string;
  validation?: AIEntryValidationReport | null;
  gridProvenance?: AIEntryGridProvenance | null;
  contextSnapshot: {
    tick: number;
    activeCells: number;
    totalAffectedHa: number;
    windDirectionDeg: number;
    windSpeedKmh: number;
    humidityPct: number;
  };
}

export interface PersistedAgentCoordinationSummary {
  autonomousEnabled: boolean;
  seed: number;
  minTargetSpacing: number;
  refillThresholdPct: number;
  refillRatePerStep: number;
  reassignmentThresholdPct?: number;
  priorityTargets: Array<{
    x: number;
    y: number;
    priorityScore: number;
    riskClass: RiskClassLabel;
    isBurning: boolean;
    distanceToFireM: number;
    assetThreatBonus: number;
    reason: string;
    assignedAgentId: string | null;
  }>;
  recentEvents: Array<{
    id: string;
    tick: number;
    elapsedMinutes: number;
    agentId: string;
    agentCallsign: string;
    x: number;
    y: number;
    cellsTargeted: number;
    cellsExtinguished: number;
    intensityReduced: number;
    resourcesSpent: number;
    outcome: 'suppressed' | 'intensity_reduced' | 'firebreak_cut' | 'scouted' | 'insufficient_resources' | 'no_effect';
  }>;
}

export interface FirelineOverviewResponse {
  incidents: WildfireIncident[];
  resources: FirefightingUnit[];
  agentCoordination?: PersistedAgentCoordinationSummary;
  metrics: SimulationMetrics;
  params: EnvironmentalParams;
  presetId: TerrainPresetId;
  history: SimulationHistoryPoint[];
  highRiskSectors: SectorRiskSummary[];
  dataNotice: string;
}

export interface PersistedAppState {
  schemaVersion?: number;
  presetId: TerrainPresetId;
  params: EnvironmentalParams;
  incidents: WildfireIncident[];
  resources: FirefightingUnit[];
  agentCoordination?: PersistedAgentCoordinationSummary;
  aiHistory: AIAnalysisEntry[];
  lastSimulationMetrics: SimulationMetrics;
  lastUpdatedAt: string;
}
