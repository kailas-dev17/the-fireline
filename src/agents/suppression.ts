import {
  CellState,
  MINUTES_PER_STEP,
  type EnvironmentalParams,
  type SimulationGridData,
} from '../types/fireline.ts';
import { idx, inBounds } from '../engine/gridInit.ts';
import type { FirefightingAgent, InterventionEvent } from './types.ts';

/**
 * Executes an actual firefighting intervention on the live 64 × 64 simulation grid
 * when an agent reaches its assigned target. Strictly respects resource availability,
 * operational cooldown, and suppression range.
 */
export function executeAgentIntervention(options: {
  agent: FirefightingAgent;
  grid: SimulationGridData;
  states: number[];
  burnTimer: number[];
  params: EnvironmentalParams;
  tick: number;
  rng: () => number;
  alreadyTargetedCells?: Set<number>;
}): { event: InterventionEvent; didModifyGrid: boolean } {
  const { agent, states, burnTimer, params, tick, rng, alreadyTargetedCells } = options;

  // Offline units never intervene
  if (agent.status === 'offline') {
    const event: InterventionEvent = {
      id: `INT-${tick}-${agent.id}`,
      tick,
      elapsedMinutes: tick * MINUTES_PER_STEP,
      agentId: agent.id,
      agentCallsign: agent.callsign,
      x: agent.position.x,
      y: agent.position.y,
      cellsTargeted: 0,
      cellsExtinguished: 0,
      intensityReduced: 0,
      resourcesSpent: 0,
      outcome: 'insufficient_resources',
    };
    return { event, didModifyGrid: false };
  }

  // Recon drone gathers risk intel without consuming water or modifying burning cells
  if (agent.type === 'recon_drone') {
    agent.interventionsCount++;
    agent.cooldownRemaining = agent.cooldownDuration;
    agent.status = agent.cooldownDuration > 0 ? 'cooldown' : 'idle';
    const event: InterventionEvent = {
      id: `INT-${tick}-${agent.id}`,
      tick,
      elapsedMinutes: tick * MINUTES_PER_STEP,
      agentId: agent.id,
      agentCallsign: agent.callsign,
      x: agent.position.x,
      y: agent.position.y,
      cellsTargeted: 0,
      cellsExtinguished: 0,
      intensityReduced: 0,
      resourcesSpent: 0,
      outcome: 'scouted',
    };
    return { event, didModifyGrid: false };
  }

  // Strictly enforce finite resource requirement — never suppress with zero or insufficient water
  if (
    agent.waterCapacity <= 0 ||
    agent.remainingResources <= 0 ||
    agent.remainingResources < agent.resourceCostPerIntervention
  ) {
    agent.status = 'refilling';
    const event: InterventionEvent = {
      id: `INT-${tick}-${agent.id}`,
      tick,
      elapsedMinutes: tick * MINUTES_PER_STEP,
      agentId: agent.id,
      agentCallsign: agent.callsign,
      x: agent.position.x,
      y: agent.position.y,
      cellsTargeted: 0,
      cellsExtinguished: 0,
      intensityReduced: 0,
      resourcesSpent: 0,
      outcome: 'insufficient_resources',
    };
    return { event, didModifyGrid: false };
  }

  // Collect active burning cells inside operational range not yet acted on this tick
  const r = Math.max(1, Math.ceil(agent.operationalRange));
  const candidates: { x: number; y: number; dist: number; i: number }[] = [];

  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      const nx = agent.position.x + dx;
      const ny = agent.position.y + dy;
      if (!inBounds(nx, ny)) continue;
      const d = Math.hypot(dx, dy);
      if (d > agent.operationalRange) continue;
      const ni = idx(nx, ny);
      if (states[ni] === CellState.Burning && !alreadyTargetedCells?.has(ni)) {
        candidates.push({ x: nx, y: ny, dist: d, i: ni });
      }
    }
  }

  candidates.sort((a, b) => a.dist - b.dist);

  // Adverse wind & low humidity reduce intervention effectiveness realistically
  const weatherDamp = Math.max(
    0.45,
    1.15 - params.windSpeedKmh / 140 - (1 - params.humidityPct / 100) * 0.25
  );

  let cellsExtinguished = 0;
  let intensityReduced = 0;
  let didModifyGrid = false;
  const maxCells = agent.type === 'air_tanker' ? 8 : agent.type === 'helicopter' ? 5 : 3;
  const targeted = candidates.slice(0, maxCells);

  for (const cell of targeted) {
    alreadyTargetedCells?.add(cell.i);
    const distFactor = Math.max(0.35, 1 - cell.dist / (agent.operationalRange + 0.8));
    const effectivePower = Math.min(0.95, agent.suppressionPower * distFactor * weatherDamp);

    // Reduce active burn timer (intensity) or extinguish cell directly
    const timerDrop = Math.max(1, Math.round(effectivePower * 4.5));
    const prevTimer = burnTimer[cell.i];
    const nextTimer = prevTimer - timerDrop;

    if (nextTimer <= 0 || rng() < effectivePower * 0.62) {
      states[cell.i] = CellState.Burned;
      burnTimer[cell.i] = 0;
      cellsExtinguished++;
      didModifyGrid = true;
    } else {
      burnTimer[cell.i] = nextTimer;
      intensityReduced += timerDrop;
      didModifyGrid = true;
    }
  }

  let outcome: InterventionEvent['outcome'] =
    cellsExtinguished > 0 ? 'suppressed' : intensityReduced > 0 ? 'intensity_reduced' : 'firebreak_cut';

  // If no burning cell in immediate range, ground crews cut a preventive firebreak on target cell
  if (targeted.length === 0 && (agent.type === 'hotshot_crew' || agent.type === 'engine')) {
    const ti = idx(agent.position.x, agent.position.y);
    if (states[ti] === CellState.Unburned) {
      states[ti] = CellState.Firebreak;
      burnTimer[ti] = 0;
      didModifyGrid = true;
      outcome = 'firebreak_cut';
    }
  }

  // If no burning cell was targeted and no firebreak could be cut, do not charge resources
  if (targeted.length === 0 && !didModifyGrid) {
    agent.status = 'idle';
    const event: InterventionEvent = {
      id: `INT-${tick}-${agent.id}`,
      tick,
      elapsedMinutes: tick * MINUTES_PER_STEP,
      agentId: agent.id,
      agentCallsign: agent.callsign,
      x: agent.position.x,
      y: agent.position.y,
      cellsTargeted: 0,
      cellsExtinguished: 0,
      intensityReduced: 0,
      resourcesSpent: 0,
      outcome: 'no_effect',
    };
    return { event, didModifyGrid: false };
  }

  // Consume real resources & apply operational cooldown
  const spent = Math.min(agent.remainingResources, agent.resourceCostPerIntervention);
  agent.remainingResources = Math.max(0, Math.round((agent.remainingResources - spent) * 10) / 10);
  agent.totalResourcesConsumed = Math.round((agent.totalResourcesConsumed + spent) * 10) / 10;
  agent.interventionsCount++;
  agent.suppressionsCount += cellsExtinguished;
  agent.cooldownRemaining = agent.cooldownDuration;
  agent.status = agent.cooldownDuration > 0 ? 'cooldown' : 'idle';

  const event: InterventionEvent = {
    id: `INT-${tick}-${agent.id}`,
    tick,
    elapsedMinutes: tick * MINUTES_PER_STEP,
    agentId: agent.id,
    agentCallsign: agent.callsign,
    x: agent.position.x,
    y: agent.position.y,
    cellsTargeted: targeted.length,
    cellsExtinguished,
    intensityReduced,
    resourcesSpent: spent,
    outcome,
  };

  return { event, didModifyGrid };
}
