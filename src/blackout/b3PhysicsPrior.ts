import { deriveAtmosphericFactors } from '../engine/envParams.ts';
import { idx, inBounds } from '../engine/gridInit.ts';
import { NEIGHBORS_8 } from '../engine/propagation.ts';
import {
  assessEligibleThermalPackets,
  assessEligibleWeatherPacketsMeta,
  computeWindSpeedSpikeThresholdMs,
  isSentinelValue,
} from './packetQuality.ts';
import {
  BLACKOUT_GRID_SIZE,
  BLACKOUT_TOTAL_CELLS,
  type GridCellCoord,
  type ThermalPacketRecord,
  type WeatherPacketRecord,
} from './types.ts';
import type { SensorReliabilityModel } from './b2Types.ts';

export interface StepWeatherEstimate {
  step: number;
  windSpeedMs: number;
  windFromDeg: number;
  blowDx: number; // +x East
  blowDy: number; // +y North (verified BLACKOUT Cartesian convention)
  temperatureC: number;
  humidityPct: number;
  atmosphericSpreadIndex: number;
  observationCount: number;
}

export interface CellHistoricalThermalProfile {
  hasDirectObservation: boolean;
  observationCount: number;
  latestEventStep: number | null;
  recentWeightedThermalPct: number | null; // event_step in [cutoff-4, cutoff]
  recentObsCount: number;
  historicalPeakThermalPct: number | null;
  peakEventStep: number | null;
  historicalWeightedMeanPct: number | null;
  earlyLowCount: number;
  recentLowCount: number;
  recentHighCount: number;
  coolingDropPct: number; // max(0, peak - recent) when peak occurred strictly earlier
}

export interface PhysicsPriorField {
  weatherTimeline: StepWeatherEstimate[];
  physicsBurningPrior: Float64Array; // length 4096, [0, 1]
  physicsAffectedPrior: Float64Array; // length 4096, [0, 1]
  estimatedArrivalStep: Float64Array; // length 4096, -1 if unreached
  historicalThermal: CellHistoricalThermalProfile[];
  upwindNeighborFireSupport: Float64Array; // length 4096, [0, 1]
  neighborAffectedSupport: Float64Array; // length 4096, [0, 1]
  neighborObservationDensity: Float64Array; // length 4096, [0, 1]
}

const DEFAULT_FALLBACK_TEMP_C = 26;
const DEFAULT_FALLBACK_HUMIDITY_PCT = 44;
const DEFAULT_FALLBACK_WIND_MS = 8.5;
const DEFAULT_FALLBACK_WIND_DEG = 0;
const BASE_SPREAD_RATE_CELLS_PER_STEP = 0.44; // physically grounded in 100m / 10-min step scale
const MEAN_ACTIVE_BURN_STEPS = 7.5; // matches FIRELINE chaparral/pine active burn window (7-10 steps)

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

/**
 * Converts meteorological wind_from_deg (0=N, 90=E, 180=S, 270=W) into a unit blow-TOWARD
 * vector in THE BLACKOUT's Cartesian (x_m East, y_m North) grid convention:
 *   toRad = (wind_from_deg + 180) * pi / 180
 *   dx = sin(toRad), dy = +cos(toRad)
 * Verified empirically against CAL01 centroid shifts across wind reversals.
 */
export function getBlackoutWindBlowVector(windFromDeg: number): { dx: number; dy: number } {
  const toRad = ((windFromDeg + 180) % 360) * (Math.PI / 180);
  return {
    dx: Math.sin(toRad),
    dy: Math.cos(toRad),
  };
}

/**
 * Reconstructs a causal step-by-step weather timeline for steps 0..cutoffStep using ONLY
 * eligible weather packets that arrived by cutoffStep (available_step <= cutoffStep).
 * Rejects duplicates, sentinels, invalid values, and extreme wind-speed spikes.
 */
export function buildCausalWeatherTimeline(
  eligibleWeatherPackets: readonly WeatherPacketRecord[],
  cutoffStep: number
): StepWeatherEstimate[] {
  const assessed = assessEligibleWeatherPacketsMeta(eligibleWeatherPackets, cutoffStep);

  const nonNegSpeeds: number[] = [];
  for (const m of assessed) {
    if (m.hasStructuralError) continue;
    const spd = m.packet.normalizedWindSpeedMs;
    if (spd !== null && spd >= 0 && !isSentinelValue(m.packet.wind_speed)) {
      nonNegSpeeds.push(spd);
    }
  }
  const spikeThreshold = computeWindSpeedSpikeThresholdMs(nonNegSpeeds).upperThresholdMs;

  interface StepBin {
    spdSum: number;
    spdN: number;
    sinSum: number;
    cosSum: number;
    dirN: number;
    tempSum: number;
    tempN: number;
    rhSum: number;
    rhN: number;
    obsN: number;
  }
  const bins: StepBin[] = Array.from({ length: cutoffStep + 1 }, () => ({
    spdSum: 0,
    spdN: 0,
    sinSum: 0,
    cosSum: 0,
    dirN: 0,
    tempSum: 0,
    tempN: 0,
    rhSum: 0,
    rhN: 0,
    obsN: 0,
  }));

  for (const m of assessed) {
    if (m.hasStructuralError) continue;
    const p = m.packet;
    const step = p.event_step;
    if (step === null || step < 0 || step > cutoffStep) continue;
    const b = bins[step];
    b.obsN++;

    if (
      p.normalizedWindSpeedMs !== null &&
      p.normalizedWindSpeedMs >= 0 &&
      !isSentinelValue(p.wind_speed) &&
      p.normalizedWindSpeedMs <= spikeThreshold
    ) {
      b.spdSum += p.normalizedWindSpeedMs;
      b.spdN++;
    }
    if (
      p.normalizedWindFromDeg !== null &&
      !p.windDirectionInvalid &&
      !p.windDirectionSentinel
    ) {
      const rad = (p.normalizedWindFromDeg * Math.PI) / 180;
      b.sinSum += Math.sin(rad);
      b.cosSum += Math.cos(rad);
      b.dirN++;
    }
    if (p.temp_c !== null && !isSentinelValue(p.temp_c) && p.temp_c >= -90 && p.temp_c <= 70) {
      b.tempSum += p.temp_c;
      b.tempN++;
    }
    if (
      p.humidity_pct !== null &&
      !isSentinelValue(p.humidity_pct) &&
      p.humidity_pct >= 0 &&
      p.humidity_pct <= 100
    ) {
      b.rhSum += p.humidity_pct;
      b.rhN++;
    }
  }

  // Smooth over a 5-step causal-eligible neighborhood (all packets already satisfy available_step <= cutoffStep)
  const timeline: StepWeatherEstimate[] = [];
  let lastSpd = DEFAULT_FALLBACK_WIND_MS;
  let lastDeg = DEFAULT_FALLBACK_WIND_DEG;
  let lastTemp = DEFAULT_FALLBACK_TEMP_C;
  let lastRh = DEFAULT_FALLBACK_HUMIDITY_PCT;

  for (let s = 0; s <= cutoffStep; s++) {
    let wSpd = 0,
      wSpdDen = 0;
    let wSin = 0,
      wCos = 0,
      wDirDen = 0;
    let wTemp = 0,
      wTempDen = 0;
    let wRh = 0,
      wRhDen = 0;

    const lo = Math.max(0, s - 3);
    const hi = Math.min(cutoffStep, s + 3);
    for (let k = lo; k <= hi; k++) {
      const kernel = Math.exp(-Math.abs(k - s) / 1.8);
      const b = bins[k];
      if (b.spdN > 0) {
        wSpd += kernel * b.spdSum;
        wSpdDen += kernel * b.spdN;
      }
      if (b.dirN > 0) {
        wSin += kernel * b.sinSum;
        wCos += kernel * b.cosSum;
        wDirDen += kernel * b.dirN;
      }
      if (b.tempN > 0) {
        wTemp += kernel * b.tempSum;
        wTempDen += kernel * b.tempN;
      }
      if (b.rhN > 0) {
        wRh += kernel * b.rhSum;
        wRhDen += kernel * b.rhN;
      }
    }

    const windSpeedMs = wSpdDen > 0 ? wSpd / wSpdDen : lastSpd;
    let windFromDeg = lastDeg;
    if (wDirDen > 0 && Math.hypot(wSin, wCos) > 1e-4) {
      const deg = (Math.atan2(wSin, wCos) * 180) / Math.PI;
      windFromDeg = ((deg % 360) + 360) % 360;
    }
    const temperatureC = wTempDen > 0 ? wTemp / wTempDen : lastTemp;
    const humidityPct = wRhDen > 0 ? wRh / wRhDen : lastRh;

    lastSpd = windSpeedMs;
    lastDeg = windFromDeg;
    lastTemp = temperatureC;
    lastRh = humidityPct;

    const blow = getBlackoutWindBlowVector(windFromDeg);
    const atmo = deriveAtmosphericFactors(
      {
        windDirectionDeg: windFromDeg,
        windSpeedKmh: windSpeedMs * 3.6,
        humidityPct,
        temperatureC,
        vegetationDensity: 1.0,
        vegetationMoisturePct: clamp(humidityPct * 0.45, 8, 45),
        terrainElevationOffsetM: 0,
        terrainSlopeFactor: 1.0,
      },
      400,
      0.24
    );

    const atmosphericSpreadIndex = clamp(
      atmo.humidityDamping * atmo.tempModifier * atmo.moistureDamping * (1 + 0.25 * atmo.windFactor),
      0.1,
      2.5
    );

    timeline.push({
      step: s,
      windSpeedMs,
      windFromDeg,
      blowDx: blow.dx,
      blowDy: blow.dy,
      temperatureC,
      humidityPct,
      atmosphericSpreadIndex,
      observationCount: bins[s].obsN,
    });
  }

  return timeline;
}

/**
 * Builds a physics-informed spatio-temporal prior field + per-cell historical thermal summary
 * strictly using eligible packets (available_step <= cutoffStep).
 *
 * 1. Forward deterministic anisotropic front evolution from initialIgnitionCoord (t = 0..cutoffStep)
 *    driven by FIRELINE atmospheric spread factors and BLACKOUT Cartesian wind vectors.
 * 2. Soft likelihood assimilation of reliable thermal packets at each step t so observed hot spots
 *    anchor the front and repeated reliable cool readings gently damp false advance.
 * 3. Multi-ring anisotropic spatial neighborhood support (radius 1..3) weighted by wind alignment
 *    so upwind active fire evidence informs downwind unobserved cells without blindly propagating fire.
 */
export function buildPhysicsAndSpatialPrior(options: {
  initialIgnitionCoord: GridCellCoord;
  eligibleThermalPackets: readonly ThermalPacketRecord[];
  eligibleWeatherPackets: readonly WeatherPacketRecord[];
  cutoffStep: number;
  reliabilityModel: SensorReliabilityModel;
}): PhysicsPriorField {
  const {
    initialIgnitionCoord,
    eligibleThermalPackets,
    eligibleWeatherPackets,
    cutoffStep,
    reliabilityModel,
  } = options;

  const weatherTimeline = buildCausalWeatherTimeline(eligibleWeatherPackets, cutoffStep);
  const assessedThermal = assessEligibleThermalPackets(
    eligibleThermalPackets,
    cutoffStep,
    reliabilityModel
  );

  // Organize accepted thermal observations by cell and by event_step
  const obsByStep: Array<Array<{ cellIndex: number; val: number; rel: number; weight: number }>> =
    Array.from({ length: cutoffStep + 1 }, () => []);

  const histAccum = Array.from({ length: BLACKOUT_TOTAL_CELLS }, () => ({
    obsCount: 0,
    latestEventStep: -1,
    recentSum: 0,
    recentW: 0,
    recentCount: 0,
    peakVal: -1,
    peakStep: -1,
    histSum: 0,
    histW: 0,
    earlyLowCount: 0,
    recentLowCount: 0,
    recentHighCount: 0,
  }));

  for (const a of assessedThermal) {
    if (!a.accepted || !a.packet.cellCoord || a.packet.event_step === null) continue;
    const ci = a.packet.cellCoord.index;
    const step = a.packet.event_step;
    if (step < 0 || step > cutoffStep) continue;
    const v = a.packet.normalizedThermalPct!;
    const rel = a.sourceReliability;
    const pktW = Math.max(0.05, rel * a.packetQualityScore);

    obsByStep[step].push({ cellIndex: ci, val: v, rel, weight: pktW });

    const h = histAccum[ci];
    h.obsCount++;
    if (step > h.latestEventStep) h.latestEventStep = step;
    if (v > h.peakVal) {
      h.peakVal = v;
      h.peakStep = step;
    }
    const age = cutoffStep - step;
    const recencyW = pktW * Math.exp(-age / 8);
    h.histSum += recencyW * v;
    h.histW += recencyW;

    if (age <= 4) {
      const rw = pktW * Math.exp(-age / 3);
      h.recentSum += rw * v;
      h.recentW += rw;
      h.recentCount++;
      if (v < 22) h.recentLowCount++;
      if (v >= 55) h.recentHighCount++;
    } else if (v < 22) {
      h.earlyLowCount++;
    }
  }

  const historicalThermal: CellHistoricalThermalProfile[] = histAccum.map((h) => {
    const recentWeightedThermalPct = h.recentW > 0 ? h.recentSum / h.recentW : null;
    const historicalPeakThermalPct = h.peakVal >= 0 ? h.peakVal : null;
    const historicalWeightedMeanPct = h.histW > 0 ? h.histSum / h.histW : null;
    const coolingDropPct =
      historicalPeakThermalPct !== null &&
      recentWeightedThermalPct !== null &&
      h.peakStep >= 0 &&
      h.peakStep < cutoffStep - 2
        ? Math.max(0, historicalPeakThermalPct - recentWeightedThermalPct)
        : 0;
    return {
      hasDirectObservation: h.obsCount > 0,
      observationCount: h.obsCount,
      latestEventStep: h.latestEventStep >= 0 ? h.latestEventStep : null,
      recentWeightedThermalPct,
      recentObsCount: h.recentCount,
      historicalPeakThermalPct,
      peakEventStep: h.peakStep >= 0 ? h.peakStep : null,
      historicalWeightedMeanPct,
      earlyLowCount: h.earlyLowCount,
      recentLowCount: h.recentLowCount,
      recentHighCount: h.recentHighCount,
      coolingDropPct,
    };
  });

  // Forward deterministic continuum fire-front filter from t=0 to cutoffStep
  // State per cell: pAffected in [0, 1], pBurning in [0, 1], arrivalStep (-1 until crossed 0.35)
  let pAff = new Float64Array(BLACKOUT_TOTAL_CELLS);
  let pBurn = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const arrivalStep = new Float64Array(BLACKOUT_TOTAL_CELLS).fill(-1);

  const ignIdx = initialIgnitionCoord.index;
  pAff[ignIdx] = 1.0;
  pBurn[ignIdx] = 1.0;
  arrivalStep[ignIdx] = 0;

  // Seed small immediate kernel around ignition (matching initial ignition cluster physics)
  for (const n of NEIGHBORS_8) {
    const nx = initialIgnitionCoord.x + n.dx;
    const ny = initialIgnitionCoord.y + n.dy;
    if (!inBounds(nx, ny)) continue;
    const ni = idx(nx, ny);
    const seedVal = n.dist === 1 ? 0.35 : 0.15;
    pAff[ni] = seedVal;
    pBurn[ni] = seedVal;
  }

  const nextAff = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const nextBurn = new Float64Array(BLACKOUT_TOTAL_CELLS);

  for (let t = 1; t <= cutoffStep; t++) {
    const wx = weatherTimeline[t];
    const windFactor = Math.min(2.6, (wx.windSpeedMs * 3.6) / 22);
    const atmo = deriveAtmosphericFactors(
      {
        windDirectionDeg: wx.windFromDeg,
        windSpeedKmh: wx.windSpeedMs * 3.6,
        humidityPct: wx.humidityPct,
        temperatureC: wx.temperatureC,
        vegetationDensity: 1.0,
        vegetationMoisturePct: clamp(wx.humidityPct * 0.45, 8, 45),
        terrainElevationOffsetM: 0,
        terrainSlopeFactor: 1.0,
      },
      400,
      0.24
    );

    // Per-step isotropic base edge spread calibrated to FIRELINE's ~0.44 cell/step scale
    const stepBaseCoeff = clamp(
      BASE_SPREAD_RATE_CELLS_PER_STEP *
        0.52 *
        atmo.humidityDamping *
        atmo.tempModifier *
        (0.65 + 0.55 * atmo.moistureDamping),
      0.04,
      0.42
    );

    // Pre-compute the 8 directional edge multipliers for step t
    const dirMultipliers = NEIGHBORS_8.map((n) => {
      // Direction from burning neighbor (sx, sy) -> target (x, y) is (n.dx, n.dy)
      const ux = n.dx / n.dist;
      const uy = n.dy / n.dist;
      const windDot = ux * wx.blowDx + uy * wx.blowDy;
      const windAlign = Math.exp(windDot * windFactor * 0.42);
      return clamp((stepBaseCoeff * windAlign) / n.dist, 0, 0.72);
    });

    const burnoutRate = 1 / MEAN_ACTIVE_BURN_STEPS;

    for (let y = 0; y < BLACKOUT_GRID_SIZE; y++) {
      for (let x = 0; x < BLACKOUT_GRID_SIZE; x++) {
        const i = idx(x, y);
        const curAff = pAff[i];
        const curBurn = pBurn[i];
        const unburnedMass = Math.max(0, 1 - curAff);

        let noIgnite = 1;
        if (unburnedMass > 1e-4) {
          for (let ni = 0; ni < NEIGHBORS_8.length; ni++) {
            const n = NEIGHBORS_8[ni];
            const sx = x - n.dx;
            const sy = y - n.dy;
            if (!inBounds(sx, sy)) continue;
            const srcBurn = pBurn[idx(sx, sy)];
            if (srcBurn < 0.015) continue;
            noIgnite *= 1 - clamp(srcBurn * dirMultipliers[ni], 0, 0.82);
          }
        }

        const pNewIgnite = unburnedMass * (1 - noIgnite);
        const updAff = clamp(curAff + pNewIgnite, 0, 1);
        const updBurn = clamp(curBurn * (1 - burnoutRate) + pNewIgnite, 0, updAff);

        nextAff[i] = updAff;
        nextBurn[i] = updBurn;

        if (arrivalStep[i] < 0 && updAff >= 0.35) {
          arrivalStep[i] = t;
        }
      }
    }

    // Soft Bayesian-style observation assimilation at step t (strictly eligible packets)
    const stepObs = obsByStep[t];
    for (let o = 0; o < stepObs.length; o++) {
      const { cellIndex, val, rel } = stepObs[o];
      // Require spatial plausibility (avoid teleporting fire to far-flung single-sensor false positives):
      // check whether cell or 3-cell neighborhood already has some fire connectivity
      const cx = cellIndex % BLACKOUT_GRID_SIZE;
      const cy = Math.floor(cellIndex / BLACKOUT_GRID_SIZE);
      let localReach = nextAff[cellIndex];
      for (let dy = -2; dy <= 2 && localReach < 0.15; dy++) {
        for (let dx = -2; dx <= 2; dx++) {
          const nx = cx + dx;
          const ny = cy + dy;
          if (!inBounds(nx, ny)) continue;
          const vAff = nextAff[idx(nx, ny)];
          if (vAff > localReach) localReach = vAff;
        }
      }

      if (val >= 58) {
        // High thermal observation: strong positive evidence if near reachable front, mild nudge if isolated
        const gain = rel * (localReach >= 0.08 ? 0.32 : 0.07);
        const targetBurn = clamp((val - 30) / 65, 0.35, 0.95);
        nextBurn[cellIndex] = clamp(nextBurn[cellIndex] + gain * (targetBurn - nextBurn[cellIndex]), 0, 1);
        nextAff[cellIndex] = Math.max(nextAff[cellIndex], nextBurn[cellIndex]);
        if (arrivalStep[cellIndex] < 0 && nextAff[cellIndex] >= 0.35) {
          arrivalStep[cellIndex] = t;
        }
      } else if (val <= 18) {
        // Cool observation: gently damp active burning belief without erasing confirmed past burn scars
        const damp = rel * 0.20;
        nextBurn[cellIndex] = clamp(nextBurn[cellIndex] * (1 - damp), 0, 1);
        if (nextAff[cellIndex] < 0.6) {
          nextAff[cellIndex] = clamp(nextAff[cellIndex] * (1 - damp * 0.65), nextBurn[cellIndex], 1);
        }
      }
    }

    pAff.set(nextAff);
    pBurn.set(nextBurn);
  }

  // Compute anisotropic wind-aligned spatial neighborhood thermal support at cutoffStep
  const latestWx = weatherTimeline[cutoffStep];
  const latestWindFactor = Math.min(2.6, (latestWx.windSpeedMs * 3.6) / 22);
  const upwindNeighborFireSupport = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const neighborAffectedSupport = new Float64Array(BLACKOUT_TOTAL_CELLS);
  const neighborObservationDensity = new Float64Array(BLACKOUT_TOTAL_CELLS);

  for (let y = 0; y < BLACKOUT_GRID_SIZE; y++) {
    for (let x = 0; x < BLACKOUT_GRID_SIZE; x++) {
      const ci = idx(x, y);
      let burnNum = 0,
        burnDen = 0;
      let affNum = 0,
        affDen = 0;
      let obsCellsInRadius = 0;
      let totalCellsInRadius = 0;

      for (let dy = -3; dy <= 3; dy++) {
        for (let dx = -3; dx <= 3; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          const ny = y + dy;
          if (!inBounds(nx, ny)) continue;
          const dist = Math.hypot(dx, dy);
          if (dist > 3.2) continue;
          totalCellsInRadius++;

          const ni = idx(nx, ny);
          const nh = historicalThermal[ni];
          if (!nh.hasDirectObservation) continue;
          obsCellsInRadius++;

          // Vector from neighbor (nx, ny) -> target (x, y) is (-dx, -dy)
          const ux = -dx / dist;
          const uy = -dy / dist;
          const windDot = ux * latestWx.blowDx + uy * latestWx.blowDy;
          const windWeight = Math.exp(windDot * latestWindFactor * 0.35);
          const distDecay = Math.exp(-dist / 1.6);
          const w = distDecay * windWeight;

          if (nh.recentWeightedThermalPct !== null) {
            const fireSig = clamp((nh.recentWeightedThermalPct - 20) / 55, 0, 1);
            burnNum += w * fireSig;
            burnDen += w;
          }
          if (nh.historicalPeakThermalPct !== null) {
            const affSig = clamp((nh.historicalPeakThermalPct - 22) / 50, 0, 1);
            affNum += distDecay * affSig;
            affDen += distDecay;
          }
        }
      }

      upwindNeighborFireSupport[ci] = burnDen > 0 ? clamp(burnNum / burnDen, 0, 1) : 0;
      neighborAffectedSupport[ci] = affDen > 0 ? clamp(affNum / affDen, 0, 1) : 0;
      neighborObservationDensity[ci] =
        totalCellsInRadius > 0 ? obsCellsInRadius / totalCellsInRadius : 0;
    }
  }

  return {
    weatherTimeline,
    physicsBurningPrior: pBurn,
    physicsAffectedPrior: pAff,
    estimatedArrivalStep: arrivalStep,
    historicalThermal,
    upwindNeighborFireSupport,
    neighborAffectedSupport,
    neighborObservationDensity,
  };
}
