import type {
  AssignedTarget as CanonicalAssignedTarget,
  FirefightingUnit,
  UnitStatus,
  UnitType,
} from '../types/fireline.ts';
import type { RiskClass } from '../predictive/types.ts';

export type AgentType = UnitType;
export type AgentStatus = UnitStatus;
export type AssignedTarget = CanonicalAssignedTarget;
export type FirefightingAgent = FirefightingUnit;

export interface PriorityTarget {
  x: number;
  y: number;
  priorityScore: number;
  riskClass: RiskClass;
  isBurning: boolean;
  distanceToFireM: number;
  assetThreatBonus: number;
  reason: string;
  assignedAgentId: string | null;
}

export interface InterventionEvent {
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
}

export interface CoordinationMetrics {
  totalTravelDistanceCells: number;
  totalTravelDistanceKm: number;
  totalResourceConsumption: number;
  totalRemainingResources: number;
  totalCapacity: number;
  remainingResourcePct: number;
  interventionsCount: number;
  successfulSuppressions: number;
  unassignedHighPriorityTargets: number;
  averageResponseTimeMin: number;
  activeInterventions: number;
}

export interface AgentCoordinationConfig {
  autonomousEnabled: boolean;
  seed: number;
  minTargetSpacing: number;     // cells separating concurrent target assignments
  refillThresholdPct: number;   // return to base when below this %
  refillRatePerStep: number;    // resource units restored per 10-min step at base
  reassignmentThresholdPct: number; // minimum % cost improvement required to reassign an en-route unit (0..100, default 20)
}

export interface AgentSystemState {
  agents: FirefightingAgent[];
  priorityTargets: PriorityTarget[];
  recentEvents: InterventionEvent[];
  metrics: CoordinationMetrics;
  config: AgentCoordinationConfig;
}

export const AGENT_MODEL_SPEC = {
  title: 'Multi-Agent Coordination Assumptions & Limitations',
  assumptions: [
    'Each simulation step represents 10 minutes of real operational time on the 64 × 64 grid (100 m per cell, 40.96 km² domain).',
    'Ground units (Engine, Hotshot Crew) navigate using 8-connected A* pathfinding while avoiding water barriers, impassable extreme slope rock, and interior burning cells.',
    'Aerial units (Helitack, Air Tanker, Recon Drone) traverse over terrain barriers directly with slight slope-turbulence traversal cost.',
    'Target allocation scores each candidate cell using the live Predictive Wildfire Intelligence risk map, active fire proximity, predicted spread risk, vegetation load, and illustrative asset exposure.',
    'Suppression interventions strictly require remaining resources ≥ intervention cost, zero cooldown, and burning cells within operational range. Extractions update the live simulation grid directly.',
    'All tie-breaking and suppression probability rolls use the configured simulation random seed for deterministic reproducibility.',
  ],
  limitations: [
    'Does not model road-network routing, air-traffic deconfliction altitudes, fuel/battery endurance separate from water capacity, or crew fatigue.',
    'Refill cycle restores resources linearly at the unit base cell without accounting for external tanker queue delays.',
    'Suppression physics use simplified intensity-reduction and seeded extinguishment probabilities rather than calibrated flame-length/retardant efficacy curves.',
    'Centralized greedy utility allocation approximates coordination and does not yet run global auction/RL solvers (future Adaption AI hook).',
  ],
} as const;
