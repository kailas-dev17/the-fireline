import {
  CELL_HECTARES,
  CellState,
  GRID_SIZE,
  MINUTES_PER_STEP,
  TOTAL_CELLS,
  type EnvironmentalParams,
  type GridPoint,
  type SectorRiskSummary,
  type SimulationGridData,
  type SimulationMetrics,
  type VegetationType,
} from '../types/fireline.ts';
import { deriveAtmosphericFactors, getWindBlowVector } from './envParams.ts';
import { VEGETATION_META, getCellSlopeDeg, idx, inBounds } from './gridInit.ts';
import { NEIGHBORS_8 } from './propagation.ts';

/**
 * Computes a per-cell heuristic ignition risk score (0 - 100) for visualization,
 * sector triage, and predictive exposure tables.
 */
export function computeIgnitionRiskField(
  grid: SimulationGridData,
  params: EnvironmentalParams
): Float32Array {
  const risk = new Float32Array(TOTAL_CELLS);
  const windVec = getWindBlowVector(params.windDirectionDeg);
  const windNorm = Math.max(0, Math.min(1, params.windSpeedKmh / 65));

  const burningPts: GridPoint[] = [];
  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      if (grid.states[idx(x, y)] === CellState.Burning) {
        burningPts.push({ x, y });
      }
    }
  }

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, y);
      const st = grid.states[i];
      if (st === CellState.Water || st === CellState.Firebreak || st === CellState.Burned) {
        risk[i] = 0;
        continue;
      }
      if (st === CellState.Burning) {
        risk[i] = 100;
        continue;
      }

      const vegMeta = VEGETATION_META[grid.vegetation[i]];
      const atmo = deriveAtmosphericFactors(params, grid.elevation[i], grid.moisture[i]);
      const drynessNorm = Math.max(0, Math.min(1, atmo.moistureDamping * 0.65 + atmo.humidityDamping * 0.35));
      const baseSusceptibility =
        vegMeta.flammability * 0.36 +
        Math.min(1, grid.fuelLoad[i] * params.vegetationDensity) * 0.24 +
        drynessNorm * 0.28 +
        Math.min(1, (atmo.tempModifier - 0.7) / 0.75) * 0.12;

      let fireExposure = 0;
      if (burningPts.length > 0) {
        let minDist = Infinity;
        let bestDot = 0;
        for (const bp of burningPts) {
          const dx = x - bp.x;
          const dy = y - bp.y;
          const d = Math.hypot(dx, dy);
          if (d < minDist) {
            minDist = d;
            bestDot = d > 0 ? (dx / d) * windVec.dx + (dy / d) * windVec.dy : 0;
          }
        }
        const proximity = Math.exp(-minDist / (10 + windNorm * 10));
        const downwindBoost = 0.65 + Math.max(0, bestDot) * (windNorm * 0.9);
        fireExposure = Math.min(1, proximity * downwindBoost);
      }

      const slopeDeg = getCellSlopeDeg(grid.elevation, x, y);
      const slopeNorm = Math.min(1, slopeDeg / 32);

      const score =
        baseSusceptibility * 56 +
        fireExposure * 34 +
        slopeNorm * 10 * Math.min(2, params.terrainSlopeFactor);
      risk[i] = Math.max(0, Math.min(99, score));
    }
  }

  return risk;
}

/**
 * Calculates live cellular metrics (each cell = 100m × 100m = 1 hectare; 1 step = 10 min).
 */
export function computeSimulationMetrics(
  grid: SimulationGridData,
  params: EnvironmentalParams,
  tick: number,
  prevAffectedHa: number,
  riskField?: Float32Array
): SimulationMetrics {
  const risk = riskField ?? computeIgnitionRiskField(grid, params);
  let unburnedCells = 0;
  let burningCells = 0;
  let burnedCells = 0;
  let firebreakCells = 0;
  let waterCells = 0;
  let activePerimeterCells = 0;
  let riskSum = 0;
  let riskCount = 0;
  let highRiskCellsCount = 0;
  let maxRisk = 0;
  let maxRiskCell = { x: 0, y: 0, risk: 0 };

  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, y);
      const s = grid.states[i];
      if (s === CellState.Unburned) {
        unburnedCells++;
        const r = risk[i];
        riskSum += r;
        riskCount++;
        if (r >= 68) highRiskCellsCount++;
        if (r > maxRisk) {
          maxRisk = r;
          maxRiskCell = { x, y, risk: Math.round(r) };
        }
      } else if (s === CellState.Burning) {
        burningCells++;
        let touchesNonFire = false;
        for (const n of NEIGHBORS_8) {
          const nx = x + n.dx;
          const ny = y + n.dy;
          if (!inBounds(nx, ny)) continue;
          const ns = grid.states[idx(nx, ny)];
          if (ns === CellState.Unburned || ns === CellState.Firebreak) {
            touchesNonFire = true;
            break;
          }
        }
        if (touchesNonFire) activePerimeterCells++;
      } else if (s === CellState.Burned) {
        burnedCells++;
      } else if (s === CellState.Firebreak) {
        firebreakCells++;
      } else if (s === CellState.Water) {
        waterCells++;
      }
    }
  }

  const burnedAreaHa = burnedCells * CELL_HECTARES;
  const totalAffectedHa = (burningCells + burnedCells) * CELL_HECTARES;
  const burnedAreaKm2 = Math.round((totalAffectedHa / 100) * 100) / 100;
  const elapsedMinutes = tick * MINUTES_PER_STEP;

  // Rate in ha/hr derived from delta over 10-minute step (×6 steps/hour)
  const deltaHa = Math.max(0, totalAffectedHa - prevAffectedHa);
  const stepsPerHour = 60 / MINUTES_PER_STEP;
  const spreadRateHaPerHr = tick === 0 ? 0 : Math.round(deltaHa * stepsPerHour * 10) / 10;

  // Geometric Perimeter Protection Estimate across all 8 directed Moore edges from each burning cell:
  // - Water and Firebreak count as protected boundary edges.
  // - Unburned combustible cells (flammability > 0.01) count as exposed boundary edges.
  // - Burned interior cells do NOT count as active protective barriers.
  // - Out-of-bounds neighbors are excluded so map edges do not inflate protection.
  // - When zero active burning cells remain (or zero barrier/exposed boundary edges exist),
  //   the metric returns 100 by convention. Not operational fireline containment.
  let protectedEdges = 0;
  let exposedEdges = 0;
  for (let y = 0; y < GRID_SIZE; y++) {
    for (let x = 0; x < GRID_SIZE; x++) {
      const i = idx(x, y);
      if (grid.states[i] !== CellState.Burning) continue;
      for (const n of NEIGHBORS_8) {
        const nx = x + n.dx;
        const ny = y + n.dy;
        if (!inBounds(nx, ny)) continue;
        const ni = idx(nx, ny);
        const ns = grid.states[ni];
        if (ns === CellState.Firebreak || ns === CellState.Water) {
          protectedEdges++;
        } else if (
          ns === CellState.Unburned &&
          VEGETATION_META[grid.vegetation[ni]].flammability > 0.01
        ) {
          exposedEdges++;
        }
      }
    }
  }

  const totalBoundaryEdges = protectedEdges + exposedEdges;
  // Explicit zero-active-fire / zero-exposed-boundary handling preserved for compatibility
  const containmentEstimatePct =
    burningCells === 0 || totalBoundaryEdges === 0
      ? 100
      : Math.round((protectedEdges / totalBoundaryEdges) * 100);

  return {
    tick,
    elapsedMinutes,
    unburnedCells,
    burningCells,
    burnedCells,
    firebreakCells,
    waterCells,
    burnedAreaHa,
    totalAffectedHa,
    burnedAreaKm2,
    activePerimeterCells,
    spreadRateHaPerHr,
    containmentEstimatePct,
    meanIgnitionRisk: riskCount > 0 ? Math.round((riskSum / riskCount) * 10) / 10 : 0,
    highRiskCellsCount,
    maxRiskCell,
  };
}

export function computeSectorRiskSummaries(
  grid: SimulationGridData,
  riskField: Float32Array
): SectorRiskSummary[] {
  const defs = [
    { sector: 'NW Highland Timber', quadrant: 'NW', x0: 0, x1: 31, y0: 0, y1: 31 },
    { sector: 'NE Ridge Watershed', quadrant: 'NE', x0: 32, x1: 63, y0: 0, y1: 31 },
    { sector: 'SW Lower Canyon', quadrant: 'SW', x0: 0, x1: 31, y0: 32, y1: 63 },
    { sector: 'SE Creek WUI Edge', quadrant: 'SE', x0: 32, x1: 63, y0: 32, y1: 63 },
  ];

  return defs.map((d) => {
    let sum = 0;
    let count = 0;
    let peak = 0;
    let activeCells = 0;
    let highRiskCells = 0;
    const vegCounts: Partial<Record<VegetationType, number>> = {};

    for (let y = d.y0; y <= d.y1; y++) {
      for (let x = d.x0; x <= d.x1; x++) {
        const i = idx(x, y);
        const st = grid.states[i];
        const v = grid.vegetation[i];
        if (v !== 'water') vegCounts[v] = (vegCounts[v] ?? 0) + 1;
        if (st === CellState.Burning) activeCells++;
        if (st === CellState.Unburned) {
          const r = riskField[i];
          sum += r;
          count++;
          if (r > peak) peak = r;
          if (r >= 68) highRiskCells++;
        }
      }
    }

    let dominantFuel: VegetationType = 'pine_forest';
    let topCount = -1;
    for (const [k, v] of Object.entries(vegCounts)) {
      if ((v ?? 0) > topCount) {
        topCount = v ?? 0;
        dominantFuel = k as VegetationType;
      }
    }

    const meanRisk = count > 0 ? Math.round((sum / count) * 10) / 10 : 0;
    const exposureLabel: SectorRiskSummary['exposureLabel'] =
      activeCells > 0 && meanRisk >= 52
        ? 'Critical'
        : meanRisk >= 55 || highRiskCells > 180
          ? 'Elevated'
          : meanRisk >= 38
            ? 'Moderate'
            : 'Low';

    return {
      sector: d.sector,
      quadrant: d.quadrant,
      meanRisk,
      peakRisk: Math.round(peak),
      dominantFuel,
      activeCells,
      highRiskCells,
      exposureLabel,
    };
  });
}
