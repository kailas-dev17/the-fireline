import { deriveAtmosphericFactors } from '../engine/envParams.ts';
import { idx, inBounds } from '../engine/gridInit.ts';
import { NEIGHBORS_8 } from '../engine/propagation.ts';
import { getBlackoutWindBlowVector } from './b3PhysicsPrior.ts';
import {
  BLACKOUT_GRID_SIZE,
  BLACKOUT_TOTAL_CELLS,
  type CalibrationTruthRecord,
} from './types.ts';
import type { WeatherFusionResult } from './b2Types.ts';
import type { ReconstructedCellEstimate } from './b3Types.ts';
import type { EmpiricalBurnSurvivalCurve } from './b4Types.ts';

const DEFAULT_WIND_SPEED_MS = 8.5;
const DEFAULT_WIND_FROM_DEG = 0;
const DEFAULT_TEMP_C = 26;
const DEFAULT_HUMIDITY_PCT = 44;

// Base forward spread coefficient aligned with THE BLACKOUT's ~0.44 cell/step (100 m / 10 min) scale
const FORWARD_BASE_SPREAD_RATE = 0.44;
const MAX_BURN_AGE_TRACKED = 9; // age 0..9 steps (cells >= 9 steps are burned out)

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function round4(v: number): number {
  return Math.round(v * 10000) / 10000;
}

/**
 * Estimates the empirical active-burning survival curve strictly from CAL01
 * 12-step checkpoint transitions (18->30, 30->42, 42->54, 54->66).
 *
 * Uses exact observed counts:
 * - Cells ignited in (t+6, t+12] have age 0..5 at t+12 -> measures average survival over ages 0..5
 * - Cells ignited in (t+3, t+6] have age 6..8 at t+12 -> measures average survival over ages 6..8
 * - Cells ignited in (t, t+3] or already burning at t have age >= 9 at t+12 -> measures survival >= 9
 *
 * Falls back cleanly to physically grounded defaults when fewer than 2 CAL01 checkpoints are provided
 * (e.g., compact synthetic unit tests).
 */
export function estimateCal01BurnSurvivalCurve(
  cal01TruthByCutoff: ReadonlyMap<number, readonly CalibrationTruthRecord[]>,
  allowedCalibrationCutoffs?: readonly number[]
): EmpiricalBurnSurvivalCurve {
  const allowedSet = allowedCalibrationCutoffs
    ? new Set(allowedCalibrationCutoffs)
    : null;
  const cutoffs = Array.from(cal01TruthByCutoff.keys())
    .filter((c) => allowedSet === null || allowedSet.has(c))
    .sort((a, b) => a - b);

  let age0to5Total = 0;
  let age0to5Burning = 0;
  let age6to8Total = 0;
  let age6to8Burning = 0;
  let age9PlusTotal = 0;
  let age9PlusBurning = 0;

  for (let i = 0; i < cutoffs.length - 1; i++) {
    const c0 = cutoffs[i];
    const c1 = cutoffs[i + 1];
    if (c1 - c0 !== 12) continue;
    const rows0 = cal01TruthByCutoff.get(c0)!;
    const rows1 = cal01TruthByCutoff.get(c1)!;
    if (rows0.length !== rows1.length) continue;

    const map1 = new Map<number, CalibrationTruthRecord>();
    for (const r of rows1) {
      if (r.valid && r.cellCoord) map1.set(r.cellCoord.index, r);
    }

    for (const r0 of rows0) {
      if (!r0.valid || !r0.cellCoord) continue;
      const r1 = map1.get(r0.cellCoord.index);
      if (!r1) continue;
      const b1 = r1.burning_now === 1 ? 1 : 0;

      if (r0.affected_now === 0 && r0.new_affected_6 === 0 && r1.affected_now === 1) {
        // Ignited in (c0+6, c0+12], so age at c1 is 0..5 steps
        age0to5Total++;
        age0to5Burning += b1;
      } else if (r0.new_affected_6 === 1 && r0.new_affected_3 === 0) {
        // Ignited in (c0+3, c0+6], so age at c1 is 6..8 steps
        age6to8Total++;
        age6to8Burning += b1;
      } else if (r0.new_affected_3 === 1 || r0.burning_now === 1) {
        // Ignited <= c0+3, so age at c1 is >= 9 steps
        age9PlusTotal++;
        age9PlusBurning += b1;
      }
    }
  }

  // Empirical rates with physically consistent fallback for small synthetic fixtures
  const rate0to5 = age0to5Total >= 20 ? clamp(age0to5Burning / age0to5Total, 0.55, 0.98) : 0.88;
  const rate6to8 = age6to8Total >= 20 ? clamp(age6to8Burning / age6to8Total, 0.01, 0.35) : 0.08;
  const rate9Plus = age9PlusTotal >= 20 ? clamp(age9PlusBurning / age9PlusTotal, 0, 0.05) : 0.0;

  // Decompose ages 0..5 into fresh (0..2) and mid-burn (3..5) monotonically while matching rate0to5:
  // (survivalAge0to2 + survivalAge3to5) / 2 = rate0to5
  const survivalAge0to2 = clamp(Math.min(0.98, rate0to5 + 0.085), 0.75, 0.99);
  const survivalAge3to5 = clamp(2 * rate0to5 - survivalAge0to2, 0.35, survivalAge0to2);
  const survivalAge6to8 = clamp(rate6to8, 0.01, survivalAge3to5 * 0.5);
  const survivalAge9Plus = clamp(rate9Plus, 0, survivalAge6to8 * 0.3);

  // Smooth monotone discrete survival table S(age) for age = 0..10 consistent with bin averages
  const stepSurvivalTable = [
    1.0, // age 0 (just ignited)
    round4(clamp(survivalAge0to2 + 0.01, 0.85, 0.995)), // age 1
    round4(clamp(survivalAge0to2 - 0.02, 0.75, 0.98)), // age 2
    round4(clamp(survivalAge3to5 + 0.10, 0.55, 0.95)), // age 3
    round4(clamp(survivalAge3to5, 0.40, 0.90)), // age 4
    round4(clamp(survivalAge3to5 - 0.12, 0.25, 0.82)), // age 5
    round4(clamp(survivalAge6to8 * 2.1, 0.04, 0.45)), // age 6
    round4(clamp(survivalAge6to8 * 0.8, 0.01, 0.22)), // age 7
    round4(clamp(survivalAge6to8 * 0.2, 0.0, 0.08)), // age 8
    round4(survivalAge9Plus), // age 9
    0.0, // age 10+
  ];

  // Expected active burn duration = sum_{a=0..9} S(a)
  let meanBurnDurationSteps = 0;
  for (let a = 0; a < 10; a++) meanBurnDurationSteps += stepSurvivalTable[a];

  // Stationary renewal probability that a currently burning cell is still burning 3 or 6 steps later:
  // P(still burning at t+k | burning at t) = sum_a S(a+k) / sum_a S(a)
  let rem3Num = 0;
  let rem6Num = 0;
  for (let a = 0; a < 10; a++) {
    rem3Num += a + 3 < stepSurvivalTable.length ? stepSurvivalTable[a + 3] : 0;
    rem6Num += a + 6 < stepSurvivalTable.length ? stepSurvivalTable[a + 6] : 0;
  }
  const remainingSurvival3Steps = clamp(rem3Num / Math.max(1e-6, meanBurnDurationSteps), 0.1, 0.85);
  const remainingSurvival6Steps = clamp(rem6Num / Math.max(1e-6, meanBurnDurationSteps), 0.01, 0.45);

  return {
    calibrationSource: 'CAL01_12step_transitions',
    meanBurnDurationSteps: round4(meanBurnDurationSteps),
    survivalAge0to2: round4(survivalAge0to2),
    survivalAge3to5: round4(survivalAge3to5),
    survivalAge6to8: round4(survivalAge6to8),
    survivalAge9Plus: round4(survivalAge9Plus),
    remainingSurvival3Steps: round4(remainingSurvival3Steps),
    remainingSurvival6Steps: round4(remainingSurvival6Steps),
    stepSurvivalTable,
  };
}

export interface ForwardPropagationWeather {
  windSpeedMs: number;
  windFromDeg: number;
  blowDx: number;
  blowDy: number;
  spreadBearingDeg: number;
  temperatureC: number;
  humidityPct: number;
  fuelMoistureProxyPct: number;
  atmosphericSpreadIndex: number;
  hasMissingWeatherVariables: boolean;
  lowDirectionalConsensus: boolean;
}

export function extractCausalForecastWeather(
  weather: WeatherFusionResult
): ForwardPropagationWeather {
  const hasMissingWeatherVariables =
    weather.windSpeed.fusedValue === null ||
    weather.windDirection.fusedValue === null ||
    weather.temperature.fusedValue === null ||
    weather.humidity.fusedValue === null;

  const windSpeedMs = weather.windSpeed.fusedValue ?? DEFAULT_WIND_SPEED_MS;
  const windFromDeg = weather.windDirection.fusedValue ?? DEFAULT_WIND_FROM_DEG;
  const temperatureC = weather.temperature.fusedValue ?? DEFAULT_TEMP_C;
  const humidityPct = weather.humidity.fusedValue ?? DEFAULT_HUMIDITY_PCT;
  const fuelMoistureProxyPct = clamp(humidityPct * 0.45, 8, 48);

  const blow = getBlackoutWindBlowVector(windFromDeg);
  const spreadBearingDeg = ((windFromDeg + 180) % 360 + 360) % 360;

  const atmo = deriveAtmosphericFactors(
    {
      windDirectionDeg: windFromDeg,
      windSpeedKmh: windSpeedMs * 3.6,
      humidityPct,
      temperatureC,
      vegetationDensity: 1.0,
      vegetationMoisturePct: fuelMoistureProxyPct,
      terrainElevationOffsetM: 0,
      terrainSlopeFactor: 1.0,
    },
    400,
    0.24
  );

  const atmosphericSpreadIndex = clamp(
    atmo.humidityDamping * atmo.tempModifier * atmo.moistureDamping * (1 + 0.25 * atmo.windFactor),
    0.08,
    2.8
  );

  const lowDirectionalConsensus =
    weather.windDirection.circularResultantLength !== null &&
    weather.windDirection.circularResultantLength < 0.45;

  return {
    windSpeedMs,
    windFromDeg,
    blowDx: blow.dx,
    blowDy: blow.dy,
    spreadBearingDeg: round4(spreadBearingDeg),
    temperatureC,
    humidityPct,
    fuelMoistureProxyPct: round4(fuelMoistureProxyPct),
    atmosphericSpreadIndex: round4(atmosphericSpreadIndex),
    hasMissingWeatherVariables,
    lowDirectionalConsensus,
  };
}

export interface ForwardPropagationResult {
  horizonSteps: number;
  weather: ForwardPropagationWeather;
  // Physics prior fields at step 3 (30m) and step 6 (60m), plus final horizonSteps
  physicsNewAffected3: Float64Array; // P(unaffected at t & affected by t+3)
  physicsNewAffected6: Float64Array; // P(unaffected at t & affected by t+6)
  physicsConditionalReach3: Float64Array; // P(reached by t+3 | unaffected at t)
  physicsConditionalReach6: Float64Array; // P(reached by t+6 | unaffected at t)
  physicsBurning3: Float64Array; // P(actively burning at t+3)
  physicsBurning6: Float64Array; // P(actively burning at t+6)
  physicsBurningFinal: Float64Array; // P(actively burning at t+horizonSteps)
  physicsNewAffectedFinal: Float64Array; // P(newly affected by t+horizonSteps)
  upwindExposure3: Float64Array; // directional upwind active-front exposure at 30m scale
  upwindExposure6: Float64Array; // directional upwind active-front exposure at 60m scale
  distanceToActiveFront: Float64Array; // Euclidean cells to nearest perimeter/active front cell
  perimeterRing30: Float64Array; // unburned band peaking 1..2.5 cells outside affected perimeter
  perimeterRing60: Float64Array; // unburned band peaking 1.5..4.5 cells outside affected perimeter
  localSpreadDx: Float64Array; // unit vector x of local incoming front
  localSpreadDy: Float64Array; // unit vector y of local incoming front
  localWindAlignment: Float64Array; // [-1, 1] dot product with wind blow vector
  maxInitialBurningProb: number;
  maxInitialAffectedProb: number;
}

/**
 * Deterministic physics-informed forward probabilistic wildfire propagation from the
 * B3 reconstructed checkpoint state using FIRELINE atmospheric spread mechanics,
 * verified BLACKOUT Cartesian wind vectors (+x East, +y North), and CAL01-estimated
 * age-structured burning survival / burnout dynamics.
 *
 * Strictly causal: uses ONLY B3 state at cutoffStep and B2 weather fused at cutoffStep.
 */
export function propagateForwardWildfirePhysics(options: {
  cells: readonly ReconstructedCellEstimate[];
  weather: WeatherFusionResult;
  cutoffStep: number;
  survivalCurve: EmpiricalBurnSurvivalCurve;
  horizonSteps?: number;
}): ForwardPropagationResult {
  const { cells, weather, cutoffStep, survivalCurve, horizonSteps = 6 } = options;
  const H = Math.max(6, horizonSteps);
  const wx = extractCausalForecastWeather(weather);

  // FIRELINE atmospheric factors at cutoffStep (held causally across the short 30-60 min horizon)
  const atmo = deriveAtmosphericFactors(
    {
      windDirectionDeg: wx.windFromDeg,
      windSpeedKmh: wx.windSpeedMs * 3.6,
      humidityPct: wx.humidityPct,
      temperatureC: wx.temperatureC,
      vegetationDensity: 1.0,
      vegetationMoisturePct: wx.fuelMoistureProxyPct,
      terrainElevationOffsetM: 0,
      terrainSlopeFactor: 1.0,
    },
    400,
    0.24
  );

  const windFactor = Math.min(2.8, (wx.windSpeedMs * 3.6) / 22);
  // Per-step isotropic spread rate strongly modulated by humidity, temperature, and moisture damping
  const stepBaseCoeff = clamp(
    FORWARD_BASE_SPREAD_RATE *
      0.46 *
      atmo.humidityDamping *
      atmo.tempModifier *
      atmo.moistureDamping,
    0.015,
    0.38
  );

  // Precompute anisotropic directional edge multipliers (from source s -> target cell i along (n.dx, n.dy))
  const dirMultipliers = NEIGHBORS_8.map((n) => {
    const ux = n.dx / n.dist;
    const uy = n.dy / n.dist;
    const windDot = ux * wx.blowDx + uy * wx.blowDy;
    const windAlign = Math.exp(windDot * windFactor * 0.50);
    return clamp((stepBaseCoeff * windAlign) / n.dist, 0, 0.78);
  });

  // Conditional per-age survival ratio r(a) = S(a+1) / S(a)
  const S = survivalCurve.stepSurvivalTable;
  const ageCondSurv = new Float64Array(MAX_BURN_AGE_TRACKED);
  for (let a = 0; a < MAX_BURN_AGE_TRACKED; a++) {
    const curS = S[a] ?? 0;
    const nxtS = S[a + 1] ?? 0;
    ageCondSurv[a] = curS > 1e-6 ? clamp(nxtS / curS, 0, 1) : 0;
  }

  // Initialize age-structured active-burning cohorts and unburned/conditional-survival arrays
  let cohorts: Float64Array[] = Array.from(
    { length: MAX_BURN_AGE_TRACKED + 1 },
    () => new Float64Array(BLACKOUT_TOTAL_CELLS)
  );
  let nextCohorts: Float64Array[] = Array.from(
    { length: MAX_BURN_AGE_TRACKED + 1 },
    () => new Float64Array(BLACKOUT_TOTAL_CELLS)
  );

  const pAff0 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const pBurn0 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const frontEnergy0 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const unburned = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const condUnreached = new Float64Array(BLACKOUT_TOTAL_CELLS).fill(1);
  const newAff = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const totalBurn = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const incomingDx = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const incomingDy = new Float64Array(BLACKOUT_TOTAL_CELLS);

  let maxInitialBurningProb = 0;
  let maxInitialAffectedProb = 0;

  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    const c = cells[i];
    const pa = clamp(c.affectedProbability, 0, 1);
    const pb = clamp(Math.min(c.burningProbability, pa), 0, 1);
    pAff0[i] = pa;
    pBurn0[i] = pb;
    unburned[i] = Math.max(0, 1 - pa);
    if (pb > maxInitialBurningProb) maxInitialBurningProb = pb;
    if (pa > maxInitialAffectedProb) maxInitialAffectedProb = pa;
  }

  // Identify the sharp outer perimeter of the reconstructed affected footprint:
  // cells with affectedProbability >= 0.42 that neighbor at least one less-affected cell,
  // or cells with strong active burning probability.
  const activeFrontCoords: Array<{ x: number; y: number; weight: number }> = [];
  for (let y = 0; y < BLACKOUT_GRID_SIZE; y++) {
    for (let x = 0; x < BLACKOUT_GRID_SIZE; x++) {
      const i = idx(x, y);
      const pa = pAff0[i];
      const pb = pBurn0[i];
      let maxNeighborUnburned = 0;
      for (let ni = 0; ni < NEIGHBORS_8.length; ni++) {
        const nx = x + NEIGHBORS_8[ni].dx;
        const ny = y + NEIGHBORS_8[ni].dy;
        if (!inBounds(nx, ny)) continue;
        const u = 1 - pAff0[idx(nx, ny)];
        if (u > maxNeighborUnburned) maxNeighborUnburned = u;
      }
      // Perimeter fire energy is high where affected area meets unburned fuel OR burning is directly high
      const perimeterSignal = pa * maxNeighborUnburned;
      const effFront = clamp(Math.max(pb, 0.72 * perimeterSignal), 0, pa);
      frontEnergy0[i] = effFront;

      if ((pa >= 0.45 && maxNeighborUnburned >= 0.35) || pb >= 0.22) {
        activeFrontCoords.push({ x, y, weight: Math.max(effFront, 0.25) });
      }

      // Seed active burning cohorts with effective front energy (prevents interior burned-out smear)
      if (effFront > 0.03) {
        const estArr = cells[i].environmentalEvidence.estimatedArrivalStep;
        if (estArr !== null && estArr <= cutoffStep) {
          const estAge = clamp(Math.round(cutoffStep - estArr), 0, 5);
          const aLo = Math.max(0, estAge - 1);
          const aHi = Math.min(6, estAge + 1);
          cohorts[aLo][i] += effFront * 0.25;
          cohorts[estAge][i] += effFront * 0.50;
          cohorts[aHi][i] += effFront * 0.25;
        } else {
          let wSum = 0;
          for (let a = 0; a <= 5; a++) wSum += S[a] ?? 0;
          for (let a = 0; a <= 5; a++) {
            cohorts[a][i] += effFront * ((S[a] ?? 0) / Math.max(1e-6, wSum));
          }
        }
      }
      totalBurn[i] = effFront > 0.03 ? effFront : 0;
    }
  }

  // Distance to nearest sharp perimeter/active front cell + outer expansion ring features
  const distanceToActiveFront = new Float64Array(BLACKOUT_TOTAL_CELLS).fill(64);
  const perimeterRing30 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const perimeterRing60 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  if (activeFrontCoords.length > 0) {
    for (let y = 0; y < BLACKOUT_GRID_SIZE; y++) {
      for (let x = 0; x < BLACKOUT_GRID_SIZE; x++) {
        const ci = idx(x, y);
        let minD2 = 64 * 64;
        for (let k = 0; k < activeFrontCoords.length; k++) {
          const dx = x - activeFrontCoords[k].x;
          const dy = y - activeFrontCoords[k].y;
          const d2 = dx * dx + dy * dy;
          if (d2 < minD2) minD2 = d2;
        }
        const d = Math.sqrt(minD2);
        distanceToActiveFront[ci] = d;
        const u0 = unburned[ci];
        perimeterRing30[ci] = u0 * Math.exp(-((d - 1.35) * (d - 1.35)) / 2.2);
        perimeterRing60[ci] = u0 * Math.exp(-((d - 2.25) * (d - 2.25)) / 5.4);
      }
    }
  }

  // Compute upwind directional exposure at 30m (radius 4) and 60m (radius 7) scales from sharp front energy
  const upwindExposure3 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const upwindExposure6 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  if (maxInitialBurningProb > 0.02 || maxInitialAffectedProb > 0.05) {
    for (let y = 0; y < BLACKOUT_GRID_SIZE; y++) {
      for (let x = 0; x < BLACKOUT_GRID_SIZE; x++) {
        const ci = idx(x, y);
        let maxExp3 = 0;
        let maxExp6 = 0;
        let sumExp3 = 0;
        let sumExp6 = 0;
        for (let dy = -7; dy <= 7; dy++) {
          for (let dx = -7; dx <= 7; dx++) {
            if (dx === 0 && dy === 0) continue;
            const sx = x + dx;
            const sy = y + dy;
            if (!inBounds(sx, sy)) continue;
            const d = Math.hypot(dx, dy);
            if (d > 7.2) continue;
            const sb = frontEnergy0[idx(sx, sy)];
            if (sb < 0.05) continue;
            // Vector from source (sx, sy) -> target (x, y) is (-dx, -dy)
            const ux = -dx / d;
            const uy = -dy / d;
            const dot = ux * wx.blowDx + uy * wx.blowDy;
            const wBoost = Math.exp(dot * windFactor * 0.45);
            const sig6 = sb * Math.exp(-d / 2.8) * wBoost * wx.atmosphericSpreadIndex;
            if (sig6 > maxExp6) maxExp6 = sig6;
            sumExp6 += sig6;
            if (d <= 4.2) {
              const sig3 = sb * Math.exp(-d / 1.5) * wBoost * wx.atmosphericSpreadIndex;
              if (sig3 > maxExp3) maxExp3 = sig3;
              sumExp3 += sig3;
            }
          }
        }
        upwindExposure3[ci] = clamp(1 - Math.exp(-(0.70 * maxExp3 + 0.20 * sumExp3)), 0, 1);
        upwindExposure6[ci] = clamp(1 - Math.exp(-(0.62 * maxExp6 + 0.14 * sumExp6)), 0, 1);
      }
    }
  }

  const physicsNewAffected3 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const physicsNewAffected6 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const physicsConditionalReach3 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const physicsConditionalReach6 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const physicsBurning3 = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const physicsBurning6 = new Float64Array(BLACKOUT_TOTAL_CELLS);

  // Forward multi-step deterministic propagation loop (tau = 1..H)
  for (let tau = 1; tau <= H; tau++) {
    for (let a = 0; a <= MAX_BURN_AGE_TRACKED; a++) {
      nextCohorts[a].fill(0);
    }

    for (let y = 0; y < BLACKOUT_GRID_SIZE; y++) {
      for (let x = 0; x < BLACKOUT_GRID_SIZE; x++) {
        const i = idx(x, y);

        let noIgnite = 1;
        let vecX = 0;
        let vecY = 0;

        for (let ni = 0; ni < NEIGHBORS_8.length; ni++) {
          const n = NEIGHBORS_8[ni];
          const sx = x - n.dx;
          const sy = y - n.dy;
          if (!inBounds(sx, sy)) continue;
          const srcBurn = totalBurn[idx(sx, sy)];
          // Require meaningful source burning mass (prevents exponential continuum diffusion over long horizons)
          if (srcBurn < 0.04) continue;
          const effSrc = srcBurn * clamp((srcBurn - 0.03) / 0.18, 0.2, 1.0);
          const q = clamp(effSrc * dirMultipliers[ni], 0, 0.84);
          noIgnite *= 1 - q;
          if (tau <= 6) {
            vecX += q * (n.dx / n.dist);
            vecY += q * (n.dy / n.dist);
          }
        }

        const pCondIgn = 1 - noIgnite;
        const deltaIgn = unburned[i] * pCondIgn;
        unburned[i] = Math.max(0, unburned[i] - deltaIgn);
        newAff[i] = clamp(newAff[i] + deltaIgn, 0, Math.max(0, 1 - pAff0[i]));
        condUnreached[i] = clamp(condUnreached[i] * (1 - pCondIgn), 0, 1);

        if (tau <= 6) {
          incomingDx[i] += vecX;
          incomingDy[i] += vecY;
        }

        // Advance burning cohorts with empirical survival + add freshly ignited mass at age 0
        nextCohorts[0][i] = deltaIgn;
        for (let a = 0; a < MAX_BURN_AGE_TRACKED; a++) {
          const prevMass = cohorts[a][i];
          if (prevMass > 1e-7) {
            nextCohorts[a + 1][i] += prevMass * ageCondSurv[a];
          }
        }
      }
    }

    // Swap cohort buffers and recompute totalBurn
    const tmp = cohorts;
    cohorts = nextCohorts;
    nextCohorts = tmp;

    for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
      let bSum = 0;
      for (let a = 0; a <= MAX_BURN_AGE_TRACKED; a++) bSum += cohorts[a][i];
      totalBurn[i] = clamp(bSum, 0, clamp(pAff0[i] + newAff[i], 0, 1));
    }

    if (tau === 3) {
      physicsNewAffected3.set(newAff);
      physicsBurning3.set(totalBurn);
      for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
        physicsConditionalReach3[i] = clamp(1 - condUnreached[i], 0, 1);
      }
    }
    if (tau === 6) {
      physicsNewAffected6.set(newAff);
      physicsBurning6.set(totalBurn);
      for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
        physicsConditionalReach6[i] = clamp(1 - condUnreached[i], 0, 1);
      }
    }
  }

  // Normalize local front spread vectors and compute alignment with wind blow vector
  const localSpreadDx = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const localSpreadDy = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const localWindAlignment = new Float64Array(BLACKOUT_TOTAL_CELLS);

  for (let i = 0; i < BLACKOUT_TOTAL_CELLS; i++) {
    const mag = Math.hypot(incomingDx[i], incomingDy[i]);
    if (mag > 1e-5) {
      const ux = incomingDx[i] / mag;
      const uy = incomingDy[i] / mag;
      localSpreadDx[i] = ux;
      localSpreadDy[i] = uy;
      localWindAlignment[i] = clamp(ux * wx.blowDx + uy * wx.blowDy, -1, 1);
    } else {
      localSpreadDx[i] = 0;
      localSpreadDy[i] = 0;
      localWindAlignment[i] = 0;
    }
  }

  return {
    horizonSteps: H,
    weather: wx,
    physicsNewAffected3,
    physicsNewAffected6,
    physicsConditionalReach3,
    physicsConditionalReach6,
    physicsBurning3,
    physicsBurning6,
    physicsBurningFinal: totalBurn,
    physicsNewAffectedFinal: newAff,
    upwindExposure3,
    upwindExposure6,
    distanceToActiveFront,
    perimeterRing30,
    perimeterRing60,
    localSpreadDx,
    localSpreadDy,
    localWindAlignment,
    maxInitialBurningProb,
    maxInitialAffectedProb,
  };
}
