import { DEFAULT_ENV_PARAMS, ENV_PARAM_BOUNDS, clampEnvironmentalParams } from '../engine/envParams.ts';
import {
  PRESET_ECOLOGICAL_RESERVE_POSITIONS,
  PRESET_META,
  getMonitoredAssetsForPreset,
} from '../engine/gridInit.ts';
import { createDefaultFleet } from '../agents/agentEngine.ts';
import { UNIT_TYPE_DEFAULTS } from '../agents/fleetModel.ts';
import type { ExperimentAgentConfig } from '../optimization/types.ts';
import type { EnvironmentalParams, SimulationGridData, TerrainPresetId } from '../types/fireline.ts';
import type {
  FleetConfigurationSummary,
  FleetPresetId,
  StressScenarioDef,
} from './types.ts';

export const FLEET_PRESET_LABELS: Record<FleetPresetId, { label: string; description: string }> = {
  full: {
    label: 'Full Fleet (8 units)',
    description: 'Default 7 suppression units (3 engines, 2 hotshots, 1 helitack, 1 air tanker) + 1 recon drone.',
  },
  half: {
    label: 'Half Fleet (4 units)',
    description: 'Reduced response: 1 engine, 1 hotshot crew, 1 helitack, and 1 recon drone.',
  },
  severe_scarcity: {
    label: 'Severe Scarcity (1 engine)',
    description: 'Single ground engine (UNIT-E12) defending the entire 40.96 km² domain.',
  },
  ground_only: {
    label: 'Ground-Only (5 units)',
    description: 'All 5 ground suppression units (3 engines, 2 hotshot crews); zero aerial or recon support.',
  },
  aerial_heavy: {
    label: 'Aerial-Heavy (5 units)',
    description: 'Synthetic aerial-heavy mix: 2 helitacks, 1 air tanker, 1 engine, and 1 recon drone.',
  },
  mixed_balanced: {
    label: 'Mixed Balanced (5 units)',
    description: '1 engine, 1 hotshot crew, 1 helitack, 1 air tanker, and 1 recon drone.',
  },
};

export const ALL_FLEET_PRESETS: FleetPresetId[] = [
  'full',
  'half',
  'severe_scarcity',
  'ground_only',
  'aerial_heavy',
  'mixed_balanced',
];

export function buildFleetForPreset(
  presetId: TerrainPresetId,
  grid: SimulationGridData,
  fleetPreset: FleetPresetId
): { agents: ExperimentAgentConfig[]; summary: FleetConfigurationSummary } {
  const defaultFleet = createDefaultFleet(presetId, grid);
  const toExpConfig = (u: (typeof defaultFleet)[number], enabled = true): ExperimentAgentConfig => ({
    id: u.id,
    callsign: u.callsign,
    type: u.type,
    enabled,
    startPosition: { ...u.position },
    basePosition: { ...u.basePosition },
    baseSector: u.baseSector,
    baseOrigin: u.baseOrigin,
    baseStationId: u.baseStationId ?? null,
    movementSpeed: u.movementSpeed,
    waterCapacity: u.waterCapacity,
    resourceCostPerIntervention: u.resourceCostPerIntervention,
    operationalRange: u.operationalRange,
    suppressionPower: u.suppressionPower,
    cooldownDuration: u.cooldownDuration,
  });

  let agents: ExperimentAgentConfig[];
  let isSyntheticVariant = false;

  switch (fleetPreset) {
    case 'full':
      agents = defaultFleet.map((u) => toExpConfig(u, true));
      break;
    case 'half': {
      const keep = new Set(['UNIT-E12', 'UNIT-HS04', 'UNIT-HT07', 'UNIT-DR01']);
      agents = defaultFleet.map((u) => toExpConfig(u, keep.has(u.id)));
      break;
    }
    case 'severe_scarcity': {
      const keep = new Set(['UNIT-E12']);
      agents = defaultFleet.map((u) => toExpConfig(u, keep.has(u.id)));
      break;
    }
    case 'ground_only': {
      const keep = new Set(['UNIT-E12', 'UNIT-HS04', 'UNIT-E19', 'UNIT-HS09', 'UNIT-E05']);
      agents = defaultFleet.map((u) => toExpConfig(u, keep.has(u.id)));
      break;
    }
    case 'aerial_heavy': {
      isSyntheticVariant = true;
      const keep = new Set(['UNIT-E12', 'UNIT-HT07', 'UNIT-AT02', 'UNIT-DR01']);
      agents = defaultFleet.map((u) => toExpConfig(u, keep.has(u.id)));
      const htRef = defaultFleet.find((u) => u.id === 'UNIT-HT07') ?? defaultFleet[0];
      const htDefaults = UNIT_TYPE_DEFAULTS.helicopter;
      agents.push({
        id: 'UNIT-HT11',
        callsign: 'Helitack 11 (Stress)',
        type: 'helicopter',
        enabled: true,
        startPosition: {
          x: Math.min(60, htRef.position.x + 2),
          y: Math.max(4, htRef.position.y - 2),
        },
        basePosition: { ...htRef.basePosition },
        baseSector: htRef.baseSector,
        baseOrigin: htRef.baseOrigin,
        baseStationId: htRef.baseStationId ?? null,
        movementSpeed: htDefaults.movementSpeed,
        waterCapacity: htDefaults.waterCapacity,
        resourceCostPerIntervention: htDefaults.resourceCostPerIntervention,
        operationalRange: htDefaults.operationalRange,
        suppressionPower: htDefaults.suppressionPower,
        cooldownDuration: htDefaults.cooldownDuration,
      });
      break;
    }
    case 'mixed_balanced': {
      const keep = new Set(['UNIT-E12', 'UNIT-HS04', 'UNIT-HT07', 'UNIT-AT02', 'UNIT-DR01']);
      agents = defaultFleet.map((u) => toExpConfig(u, keep.has(u.id)));
      break;
    }
  }

  const enabled = agents.filter((a) => a.enabled);
  const groundUnits = enabled.filter((a) => a.type === 'engine' || a.type === 'hotshot_crew').length;
  const aerialUnits = enabled.filter((a) => a.type === 'helicopter' || a.type === 'air_tanker').length;
  const reconUnits = enabled.filter((a) => a.type === 'recon_drone').length;
  const totalWaterCapacity = enabled.reduce((acc, a) => acc + Math.max(0, a.waterCapacity), 0);

  return {
    agents,
    summary: {
      fleetPreset,
      label: FLEET_PRESET_LABELS[fleetPreset].label,
      totalEnabled: enabled.length,
      suppressionUnits: groundUnits + aerialUnits,
      groundUnits,
      aerialUnits,
      reconUnits,
      totalWaterCapacity,
      isSyntheticVariant,
    },
  };
}

/**
 * Checks whether any raw numeric environmental param falls outside ENV_PARAM_BOUNDS
 * before clamping so unstable/out-of-range scenario inputs produce explicit warnings.
 */
export function detectClampedParams(raw: Partial<EnvironmentalParams>): {
  clamped: EnvironmentalParams;
  clampedKeys: string[];
} {
  const clampedKeys: string[] = [];
  (Object.keys(ENV_PARAM_BOUNDS) as Array<keyof typeof ENV_PARAM_BOUNDS>).forEach((key) => {
    const val = raw[key];
    if (val === undefined) return;
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      clampedKeys.push(`${key} (non-finite)`);
      return;
    }
    const bounds = ENV_PARAM_BOUNDS[key];
    if (val < bounds.min || val > bounds.max) {
      clampedKeys.push(`${key} (${val}→${Math.max(bounds.min, Math.min(bounds.max, val))})`);
    }
  });
  return { clamped: clampEnvironmentalParams(raw), clampedKeys };
}

const DEFAULT_SEED = 104729;

export function buildEnvironmentalStressScenarios(): StressScenarioDef[] {
  return [
    {
      id: 'env_high_wind_low_rh',
      name: 'High Wind & Low Humidity',
      category: 'environmental',
      description: 'Strong sustained NW wind (68 km/h) paired with critically low 9% relative humidity.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS, windSpeedKmh: 68, windDirectionDeg: 315, humidityPct: 9, temperatureC: 36 },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['high-wind', 'low-humidity', 'synthetic'],
    },
    {
      id: 'env_extreme_dryness',
      name: 'High Vegetation Dryness',
      category: 'environmental',
      description: 'Severe drought fuel moisture (6%) under hot 42 °C afternoon conditions and 15% RH.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS, vegetationMoisturePct: 6, humidityPct: 15, temperatureC: 42, windSpeedKmh: 30 },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['drought', 'dry-fuel', 'synthetic'],
    },
    {
      id: 'env_dense_fuel',
      name: 'Dense Vegetation & High Fuel',
      category: 'environmental',
      description: 'Maximum vegetation density multiplier (1.5×) across forested ridges.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS, vegetationDensity: 1.5, vegetationMoisturePct: 16, windSpeedKmh: 32 },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['dense-fuel', 'synthetic'],
    },
    {
      id: 'env_steep_terrain',
      name: 'Steep Canyon Terrain',
      category: 'environmental',
      description: 'High uphill slope amplification (2.45×) on Redrock Mesa Canyon steep channels.',
      originClassification: 'synthetic_stress',
      presetId: 'mesa_canyon',
      params: { ...DEFAULT_ENV_PARAMS, terrainSlopeFactor: 2.45, windSpeedKmh: 36, windDirectionDeg: 270 },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: PRESET_META.mesa_canyon.defaultSeed,
      pairCount: 5,
      tags: ['steep-terrain', 'mesa-canyon', 'synthetic'],
    },
    {
      id: 'env_shifting_wind',
      name: 'Changing Wind Direction',
      category: 'environmental',
      description: 'Wind shifts progressively from NW (315°) → W (270°) → SW (225°) → S (180°) during the run.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS, windDirectionDeg: 315, windSpeedKmh: 40, humidityPct: 18 },
      windSchedule: [
        { fromStep: 1, windDirectionDeg: 315, windSpeedKmh: 40 },
        { fromStep: 7, windDirectionDeg: 270, windSpeedKmh: 44 },
        { fromStep: 13, windDirectionDeg: 225, windSpeedKmh: 48 },
        { fromStep: 19, windDirectionDeg: 180, windSpeedKmh: 42 },
      ],
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['wind-shift', 'temporal', 'synthetic'],
    },
    {
      id: 'env_combined_extreme',
      name: 'Combined Extreme Conditions',
      category: 'environmental',
      description: 'Near-ceiling wind (78 km/h), 6% RH, 48 °C, 5% fuel moisture, 1.5× fuel density, 2.5× slope.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: {
        windDirectionDeg: 315,
        windSpeedKmh: 78,
        humidityPct: 6,
        temperatureC: 48,
        vegetationDensity: 1.5,
        vegetationMoisturePct: 5,
        terrainElevationOffsetM: 0,
        terrainSlopeFactor: 2.5,
      },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['extreme', 'combined', 'synthetic'],
    },
    {
      id: 'env_mild_conditions',
      name: 'Mild Fire Conditions',
      category: 'environmental',
      description: 'Low wind (8 km/h), humid air (68% RH), cool 18 °C, damp fuel (58%), sparse density (0.45×).',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: {
        windDirectionDeg: 315,
        windSpeedKmh: 8,
        humidityPct: 68,
        temperatureC: 18,
        vegetationDensity: 0.45,
        vegetationMoisturePct: 58,
        terrainElevationOffsetM: 0,
        terrainSlopeFactor: 0.8,
      },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['mild', 'baseline-check', 'synthetic'],
    },
  ];
}

export function buildIgnitionRobustnessScenarios(): StressScenarioDef[] {
  const crAssets = getMonitoredAssetsForPreset('cedar_ridge');
  const wui = crAssets.find((a) => a.id === 'asset-wui')?.gridCell ?? { x: 49, y: 46 };
  const eco = PRESET_ECOLOGICAL_RESERVE_POSITIONS.cedar_ridge;

  return [
    {
      id: 'ign_single_baseline',
      name: 'Single Ignition (Default)',
      category: 'ignition_pattern',
      description: 'Standard single ignition point on Cedar Ridge Watershed.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS },
      initialIgnition: { ...PRESET_META.cedar_ridge.defaultIgnition },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['single-ignition'],
    },
    {
      id: 'ign_multi_two_front',
      name: 'Dual Ignition Fronts',
      category: 'ignition_pattern',
      description: 'Two simultaneous ignitions splitting fleet response across NW and SW sectors.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS, windSpeedKmh: 34, humidityPct: 18 },
      initialIgnition: { x: 16, y: 18 },
      extraIgnitions: [{ x: 18, y: 44 }],
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['multi-ignition', 'split-front'],
    },
    {
      id: 'ign_near_assets',
      name: 'Ignition Near Monitored Station',
      category: 'ignition_pattern',
      description: 'Active ignition immediately adjacent to Ranger Station 04 operations base.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS, windSpeedKmh: 30 },
      initialIgnition: { x: 25, y: 41 },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['near-asset', 'operations'],
    },
    {
      id: 'ign_far_from_agents',
      name: 'Ignition Far From Staged Fleet',
      category: 'ignition_pattern',
      description: 'Remote NE ridge ignition maximizing initial ground travel time across river barrier.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS, windDirectionDeg: 45, windSpeedKmh: 36 },
      initialIgnition: { x: 54, y: 10 },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['remote', 'response-time'],
    },
    {
      id: 'ign_toward_ecology',
      name: 'Spread Toward Ecological Reserve',
      category: 'ignition_pattern',
      description: 'Wind aligned from NW directly toward Old-Growth Ecological Reserve.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS, windDirectionDeg: 315, windSpeedKmh: 46, humidityPct: 14 },
      initialIgnition: { x: Math.max(4, eco.x - 6), y: Math.max(4, eco.y - 6) },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['ecological', 'threat-alignment'],
    },
    {
      id: 'ign_toward_settlement',
      name: 'Spread Toward WUI Settlement',
      category: 'ignition_pattern',
      description: 'Wind aligned directly toward Oak Creek WUI Perimeter settlement edge.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS, windDirectionDeg: 315, windSpeedKmh: 46, humidityPct: 14 },
      initialIgnition: { x: Math.max(4, wui.x - 6), y: Math.max(4, wui.y - 6) },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['settlement', 'wui'],
    },
    {
      id: 'ign_near_boundary',
      name: 'Ignition Near Domain Boundary',
      category: 'ignition_pattern',
      description: 'Corner ignition near NW boundary (2, 2) checking perimeter edge clipping and spread.',
      originClassification: 'synthetic_stress',
      presetId: 'cedar_ridge',
      params: { ...DEFAULT_ENV_PARAMS, windDirectionDeg: 315, windSpeedKmh: 42 },
      initialIgnition: { x: 2, y: 2 },
      durationSteps: 24,
      fleetPreset: 'full',
      baseSeed: DEFAULT_SEED,
      pairCount: 5,
      tags: ['boundary', 'edge-case'],
    },
  ];
}

export function buildResourceFleetScenarios(): StressScenarioDef[] {
  return ALL_FLEET_PRESETS.map((fleetPreset) => ({
    id: `fleet_${fleetPreset}`,
    name: `Fleet: ${FLEET_PRESET_LABELS[fleetPreset].label}`,
    category: 'resource_fleet',
    description: FLEET_PRESET_LABELS[fleetPreset].description,
    originClassification: 'synthetic_stress',
    presetId: 'cedar_ridge',
    params: { ...DEFAULT_ENV_PARAMS, windSpeedKmh: 38, humidityPct: 16 },
    durationSteps: 24,
    fleetPreset,
    baseSeed: DEFAULT_SEED,
    pairCount: 5,
    tags: ['fleet', fleetPreset],
  }));
}

export function buildPredictiveEvalScenarios(): StressScenarioDef[] {
  return (['cedar_ridge', 'mesa_canyon', 'delta_basin'] as TerrainPresetId[]).map((presetId) => ({
    id: `pred_eval_${presetId}`,
    name: `Predictive Eval: ${PRESET_META[presetId].name}`,
    category: 'predictive_eval',
    description: `Evaluates initial t=0 risk classifications against uncontrolled simulated spread over 12 steps (2 h) on ${PRESET_META[presetId].name}.`,
    originClassification: 'synthetic_stress',
    presetId,
    params: { ...DEFAULT_ENV_PARAMS, windSpeedKmh: 38, humidityPct: 18 },
    durationSteps: 18,
    fleetPreset: 'full',
    baseSeed: PRESET_META[presetId].defaultSeed,
    pairCount: 3,
    tags: ['predictive-eval', presetId],
  }));
}

export function getAllBuiltInStressScenarios(): StressScenarioDef[] {
  return [
    ...buildEnvironmentalStressScenarios(),
    ...buildIgnitionRobustnessScenarios(),
    ...buildResourceFleetScenarios(),
    ...buildPredictiveEvalScenarios(),
  ];
}
