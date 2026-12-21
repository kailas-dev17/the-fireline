import { getCellSlopeDeg } from '../engine/simulationEngine.ts';
import { getMonitoredAssetsForPreset, idx, inBounds, type MonitoredAsset } from '../engine/gridInit.ts';
import type { FirefightingAgent, PriorityTarget } from '../agents/types.ts';
import type { FeatureVector, GridPredictionSummary } from '../predictive/types.ts';
import {
  CELL_METERS,
  CellState,
  GRID_SIZE,
  type EnvironmentalParams,
  type GridPoint,
  type SimulationGridData,
} from '../types/fireline.ts';
import type { MultiSeedMetricSummary } from '../optimization/types.ts';

export type ExtendedGridLayerMode =
  | 'fire'
  | 'risk'
  | 'risk_class'
  | 'elevation'
  | 'slope'
  | 'vegetation'
  | 'humidity'
  | 'moisture'
  | 'fuel'
  | 'envelope';

export type LayerOriginTag = 'observed' | 'synthetic' | 'derived' | 'estimated' | 'mixed';

export interface EnvironmentalLayerMeta {
  id: ExtendedGridLayerMode;
  label: string;
  shortLabel: string;
  unit: string;
  origin: LayerOriginTag;
  originLabel: string;
  summary: string;
  dataSourceNote: string;
  minLabel: string;
  maxLabel: string;
}

export function getEnvironmentalLayerMeta(
  layer: ExtendedGridLayerMode,
  params: EnvironmentalParams,
  grid?: SimulationGridData
): EnvironmentalLayerMeta {
  const isImportedReal = grid?.sourceProvider?.isRealDataset === true;
  const terrainOrigin: LayerOriginTag = isImportedReal ? 'observed' : 'synthetic';
  const terrainLabel = isImportedReal ? 'Observed / Imported' : 'Synthetic Terrain';

  switch (layer) {
    case 'fire':
      return {
        id: 'fire',
        label: 'Fire State & Intensity',
        shortLabel: 'Fire State',
        unit: 'burn timer (steps)',
        origin: 'derived',
        originLabel: 'Live CA Output',
        summary: 'Active burning intensity, burned interior, firebreaks, water barriers, and unburned fuels.',
        dataSourceNote: 'Computed live by the probabilistic 64×64 cellular automaton (10 min/step). Not an operational forecast.',
        minLabel: 'Low intensity',
        maxLabel: 'Peak active fire',
      };
    case 'risk_class':
      return {
        id: 'risk_class',
        label: 'Predicted Fire Risk Class',
        shortLabel: 'Pred. Risk',
        unit: 'LOW–CRITICAL',
        origin: 'derived',
        originLabel: 'Model Prediction',
        summary: '4-class ignition risk map from active ML Random Forest or deterministic heuristic baseline.',
        dataSourceNote: 'Uncalibrated 0–100 model output distinct from the CA Ignition-Risk Index. Not real-world ignition probability.',
        minLabel: 'LOW',
        maxLabel: 'CRITICAL',
      };
    case 'risk':
      return {
        id: 'risk',
        label: 'CA Ignition-Risk Index',
        shortLabel: 'CA Risk',
        unit: '0–99 index',
        origin: 'derived',
        originLabel: 'Derived Index',
        summary: 'Cell-level ignition propensity combining wind, humidity, temperature, fuel load, and moisture.',
        dataSourceNote: 'Dimensionless CA heuristic index (not calibrated probability).',
        minLabel: '0 (low)',
        maxLabel: '99 (high)',
      };
    case 'envelope':
      return {
        id: 'envelope',
        label: 'Projected Spread Outlook',
        shortLabel: 'Spread Outlook',
        unit: '+1h / +3h / +6h',
        origin: 'derived',
        originLabel: 'Simulated Projection',
        summary: 'Deterministic spread lookahead bands (+6, +18, +36 steps) from the current burning perimeter.',
        dataSourceNote: 'Illustrative simulated envelope under static weather; not a real-world fire forecast.',
        minLabel: '+6 hr band',
        maxLabel: '+1 hr band',
      };
    case 'elevation':
      return {
        id: 'elevation',
        label: 'Terrain Elevation',
        shortLabel: 'Elevation',
        unit: 'm (ASL)',
        origin: terrainOrigin,
        originLabel: terrainLabel,
        summary: `Procedural terrain elevation with ${params.terrainElevationOffsetM >= 0 ? '+' : ''}${params.terrainElevationOffsetM} m scenario offset and 120 m contour bands.`,
        dataSourceNote: isImportedReal
          ? 'Includes imported dataset elevation overrides where grid coordinates were supplied.'
          : 'Synthetic fBM ridge elevation (180–1,240 m base); not real DEM survey data.',
        minLabel: '180 m',
        maxLabel: '1,240 m+',
      };
    case 'slope':
      return {
        id: 'slope',
        label: 'Terrain Slope',
        shortLabel: 'Slope',
        unit: 'deg (°)',
        origin: 'derived',
        originLabel: 'Derived from DEM',
        summary: `Central-difference terrain slope angle scaled in simulation by ${params.terrainSlopeFactor.toFixed(2)}× slope factor.`,
        dataSourceNote: 'Derived from grid elevation using finite differences; uphill fire propagation accelerates along steeper slopes.',
        minLabel: '0° flat',
        maxLabel: '45°+ steep',
      };
    case 'humidity':
      return {
        id: 'humidity',
        label: 'Relative Humidity (Est.)',
        shortLabel: 'Humidity',
        unit: '% RH',
        origin: 'estimated',
        originLabel: 'Scenario + Lapse Est.',
        summary: `Baseline ${params.humidityPct}% RH adjusted visually by elevation lapse cooling proxy across terrain.`,
        dataSourceNote: 'Scenario-configured uniform humidity modulated visually by elevation delta; not real weather-station grid data.',
        minLabel: '5% dry',
        maxLabel: '95% humid',
      };
    case 'moisture':
      return {
        id: 'moisture',
        label: 'Vegetation Moisture',
        shortLabel: 'Moisture',
        unit: '%',
        origin: isImportedReal ? 'mixed' : 'synthetic',
        originLabel: isImportedReal ? 'Mixed (Scenario + Grid)' : 'Synthetic + Scenario',
        summary: `Combined fuel moisture: 72% scenario baseline (${params.vegetationMoisturePct}%) + 28% cell-local moisture.`,
        dataSourceNote: 'Matches exact propagation weighting in src/engine/envParams.ts (clamped 4–95%).',
        minLabel: '5% tinder-dry',
        maxLabel: '80%+ damp',
      };
    case 'fuel':
      return {
        id: 'fuel',
        label: 'Effective Fuel Load',
        shortLabel: 'Fuel Load',
        unit: '0–1.5× norm',
        origin: isImportedReal ? 'mixed' : 'synthetic',
        originLabel: isImportedReal ? 'Mixed (Imported + Base)' : 'Synthetic Fuel',
        summary: `Cell-level fuel load multiplied by scenario vegetation density (${params.vegetationDensity.toFixed(2)}×).`,
        dataSourceNote: 'Procedural biome fuel distribution unless overridden via imported grid-indexed dataset.',
        minLabel: '0.0 non-fuel',
        maxLabel: '1.5× heavy',
      };
    case 'vegetation':
      return {
        id: 'vegetation',
        label: 'Land Cover & Vegetation',
        shortLabel: 'Vegetation',
        unit: 'biome class',
        origin: terrainOrigin,
        originLabel: terrainLabel,
        summary: 'Categorical vegetation and surface cover: pine, chaparral, grassland, meadow, WUI, bare rock, water.',
        dataSourceNote: isImportedReal
          ? 'Contains imported land-cover overrides on matching grid coordinates.'
          : 'Procedural land-cover distribution; WUI geometry is synthetic.',
        minLabel: 'Water / Rock',
        maxLabel: 'Dense Pine',
      };
  }
}

export const ALL_EXTENDED_LAYERS: ExtendedGridLayerMode[] = [
  'fire',
  'risk_class',
  'risk',
  'envelope',
  'elevation',
  'slope',
  'humidity',
  'moisture',
  'fuel',
  'vegetation',
];

/**
 * Computes the active fire perimeter mask (burning cells with >= 1 non-burning orthogonal neighbor).
 */
export function computeActiveFirePerimeter(grid: SimulationGridData): {
  mask: Uint8Array;
  cells: GridPoint[];
} {
  const n = grid.size * grid.size;
  const mask = new Uint8Array(n);
  const cells: GridPoint[] = [];
  const dirs = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ];

  for (let y = 0; y < grid.size; y++) {
    for (let x = 0; x < grid.size; x++) {
      const i = y * grid.size + x;
      if (grid.states[i] !== CellState.Burning) continue;
      let isEdge = false;
      for (const [dx, dy] of dirs) {
        const nx = x + dx;
        const ny = y + dy;
        if (!inBounds(nx, ny)) {
          isEdge = true;
          break;
        }
        if (grid.states[ny * grid.size + nx] !== CellState.Burning) {
          isEdge = true;
          break;
        }
      }
      if (isEdge) {
        mask[i] = 1;
        cells.push({ x, y });
      }
    }
  }
  return { mask, cells };
}

export interface ThreatenedAssetIntel {
  asset: MonitoredAsset;
  category: NonNullable<MonitoredAsset['category']>;
  distanceToFireM: number | null;
  nearestFireCell: GridPoint | null;
  envelopeBand: 0 | 1 | 2 | 3; // 0=outside, 1=+1h, 2=+3h, 3=+6h
  predictedRiskScore: number | null;
  threatLevel: 'critical' | 'high' | 'elevated' | 'low' | 'safe';
  dataOrigin: 'synthetic_preset_asset';
  isRealWorldCoordinate: false;
}

export function computeThreatenedAssetsIntelligence(
  grid: SimulationGridData,
  predictionSummary?: GridPredictionSummary | null,
  featureVectors?: FeatureVector[] | null,
  envelopeGrid?: Uint8Array | null
): ThreatenedAssetIntel[] {
  const assets = getMonitoredAssetsForPreset(grid.presetId);
  const burningCells: GridPoint[] = [];
  for (let y = 0; y < grid.size; y++) {
    for (let x = 0; x < grid.size; x++) {
      if (grid.states[y * grid.size + x] === CellState.Burning) {
        burningCells.push({ x, y });
      }
    }
  }

  return assets
    .map((asset): ThreatenedAssetIntel => {
      const i = idx(asset.gridCell.x, asset.gridCell.y);
      let nearestDistM: number | null = null;
      let nearestFireCell: GridPoint | null = null;

      if (burningCells.length > 0) {
        let bestSq = Infinity;
        for (const fc of burningCells) {
          const dx = fc.x - asset.gridCell.x;
          const dy = fc.y - asset.gridCell.y;
          const dSq = dx * dx + dy * dy;
          if (dSq < bestSq) {
            bestSq = dSq;
            nearestFireCell = fc;
          }
        }
        nearestDistM = Math.round(Math.sqrt(bestSq) * CELL_METERS);
      } else if (featureVectors && featureVectors[i]?.distanceToFireM !== undefined) {
        const fvDist = featureVectors[i].distanceToFireM;
        nearestDistM = Number.isFinite(fvDist) && fvDist < 50000 ? Math.round(fvDist) : null;
      }

      const rawBand = envelopeGrid ? envelopeGrid[i] ?? 0 : 0;
      const envelopeBand: 0 | 1 | 2 | 3 = rawBand === 1 ? 1 : rawBand === 2 ? 2 : rawBand === 3 ? 3 : 0;
      const predictedRiskScore = predictionSummary
        ? Math.round(predictionSummary.riskScoreGrid[i] ?? 0)
        : null;

      let threatLevel: ThreatenedAssetIntel['threatLevel'] = 'safe';
      if (grid.states[i] === CellState.Burning || (nearestDistM !== null && nearestDistM <= 300) || envelopeBand === 1) {
        threatLevel = 'critical';
      } else if ((nearestDistM !== null && nearestDistM <= 800) || envelopeBand === 2 || (predictedRiskScore !== null && predictedRiskScore >= 72)) {
        threatLevel = 'high';
      } else if ((nearestDistM !== null && nearestDistM <= 1600) || envelopeBand === 3 || (predictedRiskScore !== null && predictedRiskScore >= 52)) {
        threatLevel = 'elevated';
      } else if (nearestDistM !== null && nearestDistM <= 2600) {
        threatLevel = 'low';
      }

      return {
        asset,
        category: asset.category ?? 'infrastructure',
        distanceToFireM: nearestDistM,
        nearestFireCell,
        envelopeBand,
        predictedRiskScore,
        threatLevel,
        dataOrigin: 'synthetic_preset_asset',
        isRealWorldCoordinate: false,
      };
    })
    .sort((a, b) => {
      const rank = { critical: 4, high: 3, elevated: 2, low: 1, safe: 0 };
      const rDiff = rank[b.threatLevel] - rank[a.threatLevel];
      if (rDiff !== 0) return rDiff;
      return (a.distanceToFireM ?? 99999) - (b.distanceToFireM ?? 99999);
    });
}

export function getEffectiveCellHumidityPct(
  grid: SimulationGridData,
  params: EnvironmentalParams,
  x: number,
  y: number
): number {
  const i = y * grid.size + x;
  const elev = Math.max(0, grid.elevation[i] + params.terrainElevationOffsetM);
  // Subtle elevation-based visual adjustment (higher ridges slightly cooler -> mildly higher RH proxy)
  const adj = (elev - 400) * 0.012;
  return Math.max(5, Math.min(95, params.humidityPct + adj));
}

export function getEffectiveCellMoisturePct(
  grid: SimulationGridData,
  params: EnvironmentalParams,
  x: number,
  y: number
): number {
  const i = y * grid.size + x;
  return Math.max(
    4,
    Math.min(95, params.vegetationMoisturePct * 0.72 + grid.moisture[i] * 100 * 0.28)
  );
}

export function getEffectiveCellSlopeDeg(grid: SimulationGridData, x: number, y: number): number {
  return getCellSlopeDeg(grid.elevation, x, y);
}

export type AgentOperationalBadge =
  | 'suppressing'
  | 'reassigned'
  | 'en_route'
  | 'refilling'
  | 'cooldown'
  | 'offline'
  | 'recon'
  | 'available';

export function classifyAgentOperationalBadge(agent: FirefightingAgent): {
  badge: AgentOperationalBadge;
  label: string;
  colorHex: string;
  borderHex: string;
  bgHex: string;
} {
  if (agent.status === 'offline') {
    return {
      badge: 'offline',
      label: 'Offline',
      colorHex: '#687c71',
      borderHex: '#4f5d55',
      bgHex: '#151a17',
    };
  }
  if (agent.type === 'recon_drone') {
    return {
      badge: 'recon',
      label: agent.status === 'en_route' ? 'Recon (En Route)' : 'Recon',
      colorHex: '#7dd3fc',
      borderHex: '#38bdf8',
      bgHex: '#0c2130',
    };
  }
  if (agent.status === 'suppressing') {
    return {
      badge: 'suppressing',
      label: 'Suppressing',
      colorHex: '#ef6a56',
      borderHex: '#ef6a56',
      bgHex: '#281411',
    };
  }
  if (agent.status === 'refilling') {
    return {
      badge: 'refilling',
      label: 'Refilling',
      colorHex: '#60a5fa',
      borderHex: '#60a5fa',
      bgHex: '#112032',
    };
  }
  if (agent.status === 'en_route' && (agent.assignedTarget?.reassignmentCount ?? 0) > 0) {
    return {
      badge: 'reassigned',
      label: `Reassigned (${agent.assignedTarget?.reassignmentCount})`,
      colorHex: '#fbbf24',
      borderHex: '#f59e0b',
      bgHex: '#2b1e0a',
    };
  }
  if (agent.status === 'en_route') {
    return {
      badge: 'en_route',
      label: 'En Route',
      colorHex: '#f2b154',
      borderHex: '#e59834',
      bgHex: '#241b0e',
    };
  }
  if (agent.status === 'cooldown') {
    return {
      badge: 'cooldown',
      label: 'Cooldown',
      colorHex: '#98aba0',
      borderHex: '#687c71',
      bgHex: '#18221d',
    };
  }
  return {
    badge: 'available',
    label: 'Available',
    colorHex: '#42b87e',
    borderHex: '#2d9e68',
    bgHex: '#10241b',
  };
}

/**
 * Deterministic radial offsets (in pixels) when multiple agents share the same or
 * immediately adjacent cell so badges do not completely occlude one another.
 */
export function buildAgentClusterOffsets(
  agents: ReadonlyArray<{ id: string; position: GridPoint }>,
  spreadPx = 7
): Map<string, { dx: number; dy: number }> {
  const buckets = new Map<string, string[]>();
  for (const a of agents) {
    // Cluster by exact cell coordinate
    const key = `${a.position.x},${a.position.y}`;
    const list = buckets.get(key);
    if (list) list.push(a.id);
    else buckets.set(key, [a.id]);
  }
  const offsets = new Map<string, { dx: number; dy: number }>();
  for (const ids of buckets.values()) {
    if (ids.length === 1) {
      offsets.set(ids[0], { dx: 0, dy: 0 });
      continue;
    }
    ids.forEach((id, k) => {
      const angle = (Math.PI * 2 * k) / ids.length - Math.PI / 2;
      offsets.set(id, {
        dx: Math.round(Math.cos(angle) * spreadPx * 10) / 10,
        dy: Math.round(Math.sin(angle) * spreadPx * 10) / 10,
      });
    });
  }
  return offsets;
}

export interface GroundedAllocationExplanation {
  agentId: string;
  callsign: string;
  agentType: FirefightingAgent['type'];
  status: FirefightingAgent['status'];
  target: GridPoint;
  priorityScore: number;
  riskClass: string;
  reason: string;
  mode: 'manual_override' | 'autonomous_hungarian' | 'recon_patrol';
  remainingPathSteps: number;
  assignedAtTick: number;
  initialDispatchTick: number;
  reassignmentCount: number;
  previousTarget: GridPoint | null;
  assetThreatBonus: number | null;
  distanceToFireM: number | null;
}

/**
 * Produces strictly grounded allocation explanations derived solely from real
 * agent.assignedTarget and matching priorityTargets state. Never fabricates causes.
 */
export function buildAllocationExplanations(
  agents: FirefightingAgent[],
  priorityTargets: PriorityTarget[]
): GroundedAllocationExplanation[] {
  const out: GroundedAllocationExplanation[] = [];
  for (const a of agents) {
    if (!a.assignedTarget) continue;
    const tgt = a.assignedTarget;
    const matched = priorityTargets.find(
      (pt) => pt.assignedAgentId === a.id || (pt.x === tgt.x && pt.y === tgt.y)
    );
    out.push({
      agentId: a.id,
      callsign: a.callsign,
      agentType: a.type,
      status: a.status,
      target: { x: tgt.x, y: tgt.y },
      priorityScore: tgt.priorityScore,
      riskClass: tgt.riskClass,
      reason: tgt.reason,
      mode: a.manualOverride
        ? 'manual_override'
        : a.type === 'recon_drone'
          ? 'recon_patrol'
          : 'autonomous_hungarian',
      remainingPathSteps: a.path.length,
      assignedAtTick: tgt.assignedAtTick,
      initialDispatchTick: tgt.initialDispatchTick ?? tgt.assignedAtTick,
      reassignmentCount: tgt.reassignmentCount ?? 0,
      previousTarget: tgt.previousTarget ?? null,
      assetThreatBonus: matched ? matched.assetThreatBonus : null,
      distanceToFireM: matched ? matched.distanceToFireM : null,
    });
  }
  return out.sort((a, b) => b.priorityScore - a.priorityScore);
}

export interface AgentWorkloadRow {
  id: string;
  callsign: string;
  type: FirefightingAgent['type'];
  distanceKm: number;
  waterConsumed: number;
  waterRefilled: number;
  suppressions: number;
  interventions: number;
  shareOfWaterPct: number;
  shareOfSuppressionsPct: number;
}

export function computeWorkloadDistribution(agents: FirefightingAgent[]): AgentWorkloadRow[] {
  const totalWater = agents.reduce((acc, a) => acc + a.totalResourcesConsumed, 0);
  const totalSuppr = agents.reduce((acc, a) => acc + a.suppressionsCount, 0);
  return agents.map((a) => ({
    id: a.id,
    callsign: a.callsign,
    type: a.type,
    distanceKm: Math.round(a.totalDistanceCells * 0.1 * 100) / 100,
    waterConsumed: a.totalResourcesConsumed,
    waterRefilled: a.totalResourcesRefilled ?? 0,
    suppressions: a.suppressionsCount,
    interventions: a.interventionsCount,
    shareOfWaterPct: totalWater > 0 ? Math.round((a.totalResourcesConsumed / totalWater) * 1000) / 10 : 0,
    shareOfSuppressionsPct: totalSuppr > 0 ? Math.round((a.suppressionsCount / totalSuppr) * 1000) / 10 : 0,
  }));
}

export type MetricEvidenceClass =
  | 'sig_opt_favored'
  | 'sig_base_favored'
  | 'descriptive_only'
  | 'insufficient_data';

export function classifyMultiSeedOutcome(summary: MultiSeedMetricSummary): {
  evidenceClass: MetricEvidenceClass;
  label: string;
  pValue: number | null;
  meanDiff: number | null;
} {
  const p = summary.wilcoxonTest.pValue;
  const meanDiff = summary.meanDiff;
  if (summary.validPairCount < 2 || p === null || !Number.isFinite(p) || meanDiff === null) {
    return {
      evidenceClass: 'insufficient_data',
      label: 'Insufficient Data',
      pValue: p,
      meanDiff,
    };
  }
  if (p < 0.05) {
    if (meanDiff > 0) {
      return {
        evidenceClass: 'sig_opt_favored',
        label: 'Stat. Sig. · Optimised',
        pValue: p,
        meanDiff,
      };
    }
    if (meanDiff < 0) {
      return {
        evidenceClass: 'sig_base_favored',
        label: 'Stat. Sig. · Baseline',
        pValue: p,
        meanDiff,
      };
    }
  }
  return {
    evidenceClass: 'descriptive_only',
    label: 'Descriptive / NS (p ≥ 0.05)',
    pValue: p,
    meanDiff,
  };
}

export const GRID_DOMAIN_CONSTANTS = {
  GRID_SIZE,
  CELL_METERS,
};
