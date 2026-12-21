import {
  CELL_METERS,
  CellState,
  GRID_SIZE,
  MINUTES_PER_STEP,
  TOTAL_CELLS,
  type EnvironmentalParams,
  type SimulationGridData,
} from '../types/fireline.ts';
import { deriveAtmosphericFactors, getWindBlowVector } from './envParams.ts';
import { VEGETATION_META, idx, inBounds } from './gridInit.ts';

/**
 * Pluggable interface allowing external propagation models (e.g., Adaption AI,
 * Rothermel/FARSITE wrappers, or ML surrogates) to replace the built-in
 * probabilistic cellular automaton without modifying UI or orchestration layers.
 */
export interface PropagationStepOutput {
  nextStates: number[];
  nextBurnTimer: number[];
  lastIgnitionProb: number[];
  newIgnitions: number;
  extinguished: number;
}

export interface PropagationModelAdapter {
  id: string;
  name: string;
  isOperationalForecast: boolean;
  step(
    grid: SimulationGridData,
    params: EnvironmentalParams,
    rng: () => number
  ): PropagationStepOutput;
}

export const NEIGHBORS_8: { dx: number; dy: number; dist: number }[] = [
  { dx: -1, dy: 0, dist: 1 },
  { dx: 1, dy: 0, dist: 1 },
  { dx: 0, dy: -1, dist: 1 },
  { dx: 0, dy: 1, dist: 1 },
  { dx: -1, dy: -1, dist: Math.SQRT2 },
  { dx: 1, dy: -1, dist: Math.SQRT2 },
  { dx: -1, dy: 1, dist: Math.SQRT2 },
  { dx: 1, dy: 1, dist: Math.SQRT2 },
];

/**
 * Scientific documentation metadata rendered transparently in the UI.
 */
export const SIMULATION_MODEL_SPEC = {
  id: 'probabilistic_ca_v1',
  name: 'Probabilistic Cellular Automata (Initial Research Engine)',
  resolutionLabel: '64 × 64 cells · 100 m × 100 m (1 ha/cell) · 40.96 km²',
  timeStepLabel: `${MINUTES_PER_STEP} minutes per discrete step`,
  equation:
    'P(ignite) = clamp(1 − ∏_{k ∈ burning 8-neighbors} (1 − clamp(p₀ · F_flam · max(0.05, F_load · D_veg) · M_ext · H_rh · T_amb · W_dir · S_slope · (1/d_k) · S_supp, 0, 0.90)), 0, 0.98)',
  assumptions: [
    'Eight-neighbor Moore topology (NEIGHBORS_8) where each 100 m × 100 m (1 ha) cell stores one vegetation class, synthetic baseline moisture value, and procedural elevation. Water and bare_rock are non-combustible (flammability = 0).',
    'Diagonal spread across NEIGHBORS_8 is blocked when both shared orthogonal cells are non-combustible barriers (Water or Firebreak), preventing diagonal tunneling across 1-cell barriers while preserving diagonal spread when at least one orthogonal route remains open.',
    'Single-edge spread combines p₀ = 0.24, target biome flammability (F_flam), fuel factor max(0.05, fuelLoad · vegetationDensity), diagonal distance weight 1 / d_k (1 cardinal, 1 / √2 diagonal), and suppression damping S_supp = max(0.08, 1 − suppressionFactor · 0.85) (step() passes suppressionFactor = 0).',
    'Wind alignment uses W_dir = exp(windDot · windFactor · 0.78) with windFactor = min(2.6, windSpeedKmh / 22). At windSpeedKmh = 0, windFactor = 0 so W_dir = 1 identically in all directions (zero-wind neutrality). windFactor saturates at ~57.2 km/h even though the configurable range reaches 80 km/h.',
    'Relative humidity damping H_rh = max(0.15, 1.16 − humidityPct / 92) (clamping at 0.15 for RH ≥ 92.92%). Fuel-moisture damping M_ext = max(0.06, exp(−combinedMoisture · 2.55)), where combinedMoisture = clamp(0.04, 0.95, (vegetationMoisturePct / 100) · 0.72 + cellMoisture · 0.28); the 0.06 floor is unreachable because exp(−0.95 · 2.55) ≈ 0.0887.',
    'Temperature modifier T_amb = clamp(0.72, 1.48, 0.78 + max(0, localTempC − 12) / 52) (effective range 0.78–1.48), using localTempC = temperatureC − (effectiveElev − 400) · 0.0065 °C/m. No separate elevationCooling multiplier is applied in propagation (avoids double-counting lapse-rate cooling).',
    'Terrain slope uses directional pairwise elevation differences dz = elev[to] − elev[from] with slopeTan = dz / (stepDist · 100 m) and S_slope = clamp(0.52, 2.25, 1 + slopeTan · 2.15 · terrainSlopeFactor). Central elevation differences (getCellSlopeDeg) are used only for risk scoring and predictive features.',
    'Per-neighbor edge probabilities are clamped to [0, 0.90] and aggregated via independent complement 1 − ∏(1 − p_k), then clamped to [0, 0.98] for the cell ignition probability.',
    'Zero passive extinguishing occurs inside the CA step (extinguished = 0); all fire suppression occurs strictly outside propagation inside src/agents/suppression.ts.',
    'Randomness uses a deterministic 32-bit Mulberry32 PRNG. Live steps seed with normalizeSeed(seed) + (tick + 1) · 7919 (note normalizeSeed(0) maps to 104729). Projected lookahead envelopes use a separate tick-aware salted stream (deriveProjectionStepSeed). Inside step(), rng() is consumed only for unburned cells with burning neighbors, creating iteration-order coupling if cell states are edited mid-run.',
  ],
  limitations: [
    'Not a validated operational wildfire model (does not implement Rothermel surface spread, crown-fire transition, or FARSITE/Prometheus wavelets).',
    'All spatial layers are synthetic: procedural terrain elevation, synthetic vegetation distribution, synthetic baseline fuel moisture, synthetic river geometry, and synthetic WUI geometry (not real-world observations or DEM/satellite rasters).',
    'Does not simulate long-range ember spotting across wide barriers, dynamic pyrocumulonimbus wind feedback, or fuel-specific moisture-of-extinction thresholds.',
    'Atmospheric parameters remain spatially uniform across the 40.96 km² grid unless manually adjusted by the operator, and windFactor saturates at ~57.2 km/h despite the 0–80 km/h input range.',
    'Adaption AI is integrated for simulation decision-support analysis (via server/adaptionClient.ts), not as the underlying cellular-automaton propagation engine; all fire-spread equations remain implemented locally.',
  ],
  extensionPoints: [
    'TerrainDataProvider (src/engine/gridInit.ts): replace procedural FBM terrain with real GeoTIFF DEM and NDVI/fuel rasters.',
    'PropagationModelAdapter (src/engine/propagation.ts): swap in trained ML surrogates or Rothermel/FARSITE wrappers without altering orchestration or UI layers.',
    'SimulationStateManager (src/engine/simulationState.ts): supports headless Node execution for batch ensemble sweeps and backend replay.',
  ],
} as const;

const BASE_IGNITION_COEFF = 0.24; // Heuristic scalar tuned for 10-minute discrete steps at 100m resolution (experimental, unvalidated)

function isFireBarrierCell(grid: SimulationGridData, x: number, y: number): boolean {
  if (!inBounds(x, y)) return true;
  const st = grid.states[idx(x, y)];
  return st === CellState.Water || st === CellState.Firebreak;
}

/**
 * Prevents diagonal fire tunneling across 1-cell barriers: a diagonal step from
 * (fromX, fromY) to (toX, toY) is blocked when BOTH shared orthogonal corner
 * cells (toX, fromY) and (fromX, toY) are Water or Firebreak.
 */
export function isDiagonalFireCornerBlocked(
  grid: SimulationGridData,
  fromX: number,
  fromY: number,
  toX: number,
  toY: number
): boolean {
  const dx = toX - fromX;
  const dy = toY - fromY;
  if (dx === 0 || dy === 0) return false;
  return isFireBarrierCell(grid, toX, fromY) && isFireBarrierCell(grid, fromX, toY);
}

/**
 * Computes the model-derived single-edge ignition probability from burning source cell
 * (fromX, fromY) to unburned neighbor cell (toX, toY) using the experimental,
 * unvalidated heuristic probabilistic cellular-automaton kernel.
 */
export function computeSpreadEdgeProbability(options: {
  grid: SimulationGridData;
  params: EnvironmentalParams;
  windVec: { dx: number; dy: number };
  fromX: number;
  fromY: number;
  toX: number;
  toY: number;
  stepDist: number;
  suppressionFactor?: number;
}): number {
  const { grid, params, windVec, fromX, fromY, toX, toY, stepDist, suppressionFactor = 0 } = options;
  if (!inBounds(fromX, fromY) || !inBounds(toX, toY)) return 0;
  if (isDiagonalFireCornerBlocked(grid, fromX, fromY, toX, toY)) return 0;
  const i = idx(toX, toY);
  const si = idx(fromX, fromY);
  const vegMeta = VEGETATION_META[grid.vegetation[i]];
  if (vegMeta.flammability <= 0.01) return 0;

  const atmo = deriveAtmosphericFactors(params, grid.elevation[i], grid.moisture[i]);
  const fuelFactor = Math.max(0.05, grid.fuelLoad[i] * params.vegetationDensity);
  const suppDamp = Math.max(0.08, 1 - suppressionFactor * 0.85);

  const ux = (toX - fromX) / stepDist;
  const uy = (toY - fromY) / stepDist;
  const windDot = ux * windVec.dx + uy * windVec.dy;
  const windAlign = Math.exp(windDot * atmo.windFactor * 0.78);

  const dz = grid.elevation[i] - grid.elevation[si];
  const slopeTan = dz / (stepDist * CELL_METERS);
  const slopeMult = Math.max(
    0.52,
    Math.min(2.25, 1 + slopeTan * 2.15 * params.terrainSlopeFactor)
  );

  const distWeight = 1 / stepDist;

  const pNeighbor =
    BASE_IGNITION_COEFF *
    vegMeta.flammability *
    fuelFactor *
    atmo.moistureDamping *
    atmo.humidityDamping *
    atmo.tempModifier *
    windAlign *
    slopeMult *
    distWeight *
    suppDamp;

  return Math.max(0, Math.min(0.9, pNeighbor));
}

/**
 * Computes the combined probabilistic ignition likelihood (0 - 1) for a single
 * UNBURNED cell given its burning Moore-neighborhood cells, local fuel, moisture,
 * wind push vector, and terrain slope. Suppression is handled strictly by the
 * canonical resource-consuming agent engine after the propagation step.
 */
export function computeCellIgnitionProbability(
  grid: SimulationGridData,
  params: EnvironmentalParams,
  x: number,
  y: number,
  suppressionFactor = 0
): { probability: number; hasBurningNeighbor: boolean } {
  const i = idx(x, y);
  const vegMeta = VEGETATION_META[grid.vegetation[i]];
  if (vegMeta.flammability <= 0.01) {
    return { probability: 0, hasBurningNeighbor: false };
  }

  const windVec = getWindBlowVector(params.windDirectionDeg);
  const atmo = deriveAtmosphericFactors(params, grid.elevation[i], grid.moisture[i]);
  const fuelFactor = Math.max(0.05, grid.fuelLoad[i] * params.vegetationDensity);
  const suppDamp = Math.max(0.08, 1 - suppressionFactor * 0.85);

  let combinedNoIgnite = 1;
  let hasBurningNeighbor = false;

  for (const n of NEIGHBORS_8) {
    const sx = x - n.dx;
    const sy = y - n.dy;
    if (!inBounds(sx, sy)) continue;
    const si = idx(sx, sy);
    if (grid.states[si] !== CellState.Burning) continue;
    if (n.dx !== 0 && n.dy !== 0 && isDiagonalFireCornerBlocked(grid, sx, sy, x, y)) {
      continue;
    }
    hasBurningNeighbor = true;

    // Direction unit vector from burning source -> target cell
    const ux = n.dx / n.dist;
    const uy = n.dy / n.dist;
    const windDot = ux * windVec.dx + uy * windVec.dy; // -1 (upwind) to +1 (downwind)
    const windAlign = Math.exp(windDot * atmo.windFactor * 0.78);

    // Slope acceleration: positive dz indicates uphill spread toward (x, y)
    const dz = grid.elevation[i] - grid.elevation[si];
    const slopeTan = dz / (n.dist * CELL_METERS); // rise / run
    const slopeMult = Math.max(
      0.52,
      Math.min(2.25, 1 + slopeTan * 2.15 * params.terrainSlopeFactor)
    );

    const distWeight = 1 / n.dist;

    const pNeighbor =
      BASE_IGNITION_COEFF *
      vegMeta.flammability *
      fuelFactor *
      atmo.moistureDamping *
      atmo.humidityDamping *
      atmo.tempModifier *
      windAlign *
      slopeMult *
      distWeight *
      suppDamp;

    const clamped = Math.max(0, Math.min(0.9, pNeighbor));
    combinedNoIgnite *= 1 - clamped;
  }

  return {
    probability: hasBurningNeighbor ? Math.max(0, Math.min(0.98, 1 - combinedNoIgnite)) : 0,
    hasBurningNeighbor,
  };
}

/**
 * Built-in Probabilistic Cellular Automata Propagation Adapter (10-minute step).
 * Contains zero passive unit suppression — all extinguishing happens inside
 * src/agents/suppression.ts with finite water/retardant deductions.
 */
export const probabilisticCAAdapter: PropagationModelAdapter = {
  id: SIMULATION_MODEL_SPEC.id,
  name: SIMULATION_MODEL_SPEC.name,
  isOperationalForecast: false,
  step(grid, params, rng) {
    const nextStates = grid.states.slice();
    const nextBurnTimer = grid.burnTimer.slice();
    const lastIgnitionProb = new Array<number>(TOTAL_CELLS).fill(0);

    let newIgnitions = 0;

    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const i = idx(x, y);
        const state = grid.states[i];

        if (state === CellState.Burning) {
          lastIgnitionProb[i] = 1;
          const remaining = grid.burnTimer[i] - 1;
          if (remaining <= 0) {
            nextStates[i] = CellState.Burned;
            nextBurnTimer[i] = 0;
          } else {
            nextBurnTimer[i] = remaining;
          }
          continue;
        }

        if (state !== CellState.Unburned) continue;

        const { probability, hasBurningNeighbor } = computeCellIgnitionProbability(
          grid,
          params,
          x,
          y,
          0
        );
        lastIgnitionProb[i] = probability;

        if (hasBurningNeighbor && rng() < probability) {
          const vegMeta = VEGETATION_META[grid.vegetation[i]];
          nextStates[i] = CellState.Burning;
          nextBurnTimer[i] = Math.max(2, Math.round(vegMeta.burnSteps * (0.85 + rng() * 0.3)));
          newIgnitions++;
        }
      }
    }

    return { nextStates, nextBurnTimer, lastIgnitionProb, newIgnitions, extinguished: 0 };
  },
};

export const heuristicCAAdapter = probabilisticCAAdapter;
