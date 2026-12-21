import type {
  AdaptionEnvironmentalProvenanceSummary,
  HistoricalDataSourceClassification,
} from '../types/adaption.ts';
import {
  CELL_METERS,
  DOMAIN_SQ_KM,
  GRID_SIZE,
  MINUTES_PER_STEP,
  type EnvironmentalInputProvenance,
  type EnvironmentalParams,
  type SimulationGridData,
} from '../types/fireline.ts';
import { ENV_PARAM_BOUNDS } from './envParams.ts';

function formatRange(key: keyof typeof ENV_PARAM_BOUNDS): string {
  const b = ENV_PARAM_BOUNDS[key];
  return `${b.min}–${b.max} ${b.unit} (step ${b.step})`;
}

/**
 * Pure predicate returning true only when a non-empty array contains at least one
 * finite numeric value. An all-zero finite array is treated as valid supplied data;
 * null, undefined, empty arrays, and all-non-finite arrays are treated as absent.
 */
export function hasUsableHistoricalGrid(
  historicalGrid?: number[] | null
): historicalGrid is number[] {
  return (
    Array.isArray(historicalGrid) &&
    historicalGrid.length > 0 &&
    historicalGrid.some((v) => typeof v === 'number' && Number.isFinite(v))
  );
}

/**
 * Pure, deterministic builder producing machine-readable provenance metadata for all
 * spatial, scenario-configured, derived, and optional historical environmental inputs.
 *
 * Explicitly avoids fabricating acquisition timestamps, external provider names,
 * validation claims, or confidence scores.
 */
export function buildEnvironmentalProvenanceRegistry(
  grid: SimulationGridData,
  params: EnvironmentalParams,
  historicalGrid?: number[] | null,
  historicalSource?: HistoricalDataSourceClassification | null
): EnvironmentalInputProvenance[] {
  const spatialCoverage = `${GRID_SIZE}×${GRID_SIZE} cells @ ${CELL_METERS} m (${DOMAIN_SQ_KM.toFixed(2)} km²)`;
  const gridSourceName = grid.sourceProvider
    ? `${grid.sourceProvider.name} (${grid.sourceProvider.id})`
    : null;
  const gridIsReal = grid.sourceProvider?.isRealDataset === true;
  const spatialCategory = gridIsReal ? 'external_observed' : 'synthetic_procedural';
  const spatialValidation = gridIsReal ? 'validated_external' : 'unvalidated_synthetic';
  const spatialLimitation =
    'Synthetic procedural layer generated from preset rules and seeded noise; not real-world DEM, satellite, or field observation.';

  const historicalDataPresent = hasUsableHistoricalGrid(historicalGrid);
  const resolvedHistoricalSource: HistoricalDataSourceClassification = !historicalDataPresent
    ? 'not_supplied'
    : historicalSource === 'user_uploaded' || historicalSource === 'synthetic_template_demo'
      ? historicalSource
      : 'unknown';

  return [
    {
      inputId: 'terrain_elevation',
      sourceCategory: spatialCategory,
      sourceName: gridSourceName,
      acquisitionMethod: gridIsReal
        ? 'external_terrain_provider'
        : `procedural_fbm_ridge (preset=${grid.presetId}, seed=${grid.seed})`,
      units: 'm',
      acquiredAtIso: null,
      processingNotes:
        `Synthetic base elevation (180–1240 m; water cells clamped ≤ 240 m). Effective elevation adds terrainElevationOffsetM (${params.terrainElevationOffsetM} m), floored at 0 m.`,
      spatialCoverage,
      temporalCoverage: 'static_per_grid_seed',
      validationStatus: spatialValidation,
      limitations: spatialLimitation,
    },
    {
      inputId: 'terrain_slope',
      sourceCategory: 'derived',
      sourceName: gridSourceName,
      acquisitionMethod:
        'propagation: pairwise dz/(stepDist·100 m); risk/features: central finite differences (getCellSlopeDeg)',
      units: 'rise/run (propagation) | deg (risk/features)',
      acquiredAtIso: null,
      processingNotes:
        `Derived from grid.elevation. Propagation uses pairwise dz/(stepDist·100 m) scaled by 2.15 × terrainSlopeFactor (${params.terrainSlopeFactor}) and clamps slopeMult to [0.52, 2.25]. FeatureVector.slopeDeg uses central-difference getCellSlopeDeg multiplied by clamp(0, 2.5, terrainSlopeFactor). computeIgnitionRiskField caps terrainSlopeFactor at min(2, terrainSlopeFactor).`,
      spatialCoverage,
      temporalCoverage: 'static_per_grid_seed',
      validationStatus: spatialValidation,
      limitations:
        'Derived slope approximation (not independently field-validated); water clamping (≤ 240 m) can create artificial cliffs beside rivers.',
    },
    {
      inputId: 'vegetation_biome',
      sourceCategory: spatialCategory,
      sourceName: gridSourceName,
      acquisitionMethod: gridIsReal
        ? 'external_terrain_provider'
        : `procedural_fbm_elevation_thresholds (preset=${grid.presetId}, seed=${grid.seed})`,
      units: 'categorical (7 VegetationType classes)',
      acquiredAtIso: null,
      processingNotes:
        'Assigned from normalized elevation (hNorm), FBM noise, and synthetic river/WUI masks.',
      spatialCoverage,
      temporalCoverage: 'static_per_grid_seed',
      validationStatus: spatialValidation,
      limitations: spatialLimitation,
    },
    {
      inputId: 'fuel_load',
      sourceCategory: spatialCategory,
      sourceName: gridSourceName,
      acquisitionMethod: gridIsReal
        ? 'external_terrain_provider'
        : 'VEGETATION_META.baseFuel × procedural noise multiplier',
      units: 'normalized (0–1)',
      acquiredAtIso: null,
      processingNotes:
        `Land values clamped to [0.05, 1.0]; WUI cells use 0.62 + detail·0.18; water is 0. Multiplied by scenario vegetationDensity (${params.vegetationDensity}) in propagation with 0.05 floor.`,
      spatialCoverage,
      temporalCoverage: 'static_per_grid_seed',
      validationStatus: spatialValidation,
      limitations:
        'Normalized heuristic fuel load, not measured biomass (Mg/ha) or standard Rothermel fuel-model classes.',
    },
    {
      inputId: 'fuel_flammability',
      sourceCategory: 'synthetic_procedural',
      sourceName: 'VEGETATION_META (src/engine/gridInit.ts)',
      acquisitionMethod: 'hardcoded_biome_lookup_table',
      units: 'dimensionless (0–1)',
      acquiredAtIso: null,
      processingNotes:
        'Lookup by grid.vegetation[i]. Water = 0 (non-burnable); bare_rock = 0 (non-combustible); land biomes range 0.54–0.96.',
      spatialCoverage,
      temporalCoverage: 'static_constant',
      validationStatus: 'unvalidated_synthetic',
      limitations:
        'Heuristic constants without fuel-specific moisture-of-extinction thresholds or lab/field calibration.',
    },
    {
      inputId: 'cell_local_moisture',
      sourceCategory: spatialCategory,
      sourceName: gridSourceName,
      acquisitionMethod: gridIsReal
        ? 'external_terrain_provider'
        : '0.18 + biome_offset + (1 - hNorm) × 0.08',
      units: 'fraction (0–1)',
      acquiredAtIso: null,
      processingNotes:
        'Land clamped to [0.08, 0.85]; WUI fixed at 0.25; water fixed at 1.0. Blended 28% with 72% scenario vegetationMoisturePct in combined_fuel_moisture.',
      spatialCoverage,
      temporalCoverage: 'static_per_grid_seed',
      validationStatus: spatialValidation,
      limitations:
        'Synthetic baseline moisture, not measured dead/live fuel moisture or time-lagged EMC observations.',
    },
    {
      inputId: 'river_water_geometry',
      sourceCategory: spatialCategory,
      sourceName: gridSourceName,
      acquisitionMethod: `analytic_preset_geometry (preset=${grid.presetId})`,
      units: 'categorical (CellState.Water)',
      acquiredAtIso: null,
      processingNotes:
        'Generated from preset-specific sine/cosine river curves or elliptical lake mask. Elevation clamped ≤ 240 m.',
      spatialCoverage,
      temporalCoverage: 'static_per_grid_seed',
      validationStatus: spatialValidation,
      limitations: 'Synthetic hydrological barrier geometry; not derived from real river GIS data.',
    },
    {
      inputId: 'wui_geometry',
      sourceCategory: spatialCategory,
      sourceName: gridSourceName,
      acquisitionMethod: 'analytic_se_box_masked_by_hash2D',
      units: 'categorical (urban_edge biome)',
      acquiredAtIso: null,
      processingNotes:
        'SE quadrant box (x: 46–57, y: 43–55) masked by hash2D(x, y, seed + 99) > 0.32.',
      spatialCoverage,
      temporalCoverage: 'static_per_grid_seed',
      validationStatus: spatialValidation,
      limitations: 'Synthetic wildland–urban interface layout; not real parcel or structure footprints.',
    },
    {
      inputId: 'wind_speed',
      sourceCategory: 'scenario_configured',
      sourceName: null,
      acquisitionMethod: 'operator_scenario_parameter',
      units: 'km/h',
      acquiredAtIso: null,
      processingNotes:
        `Configured range ${formatRange('windSpeedKmh')}; current value ${params.windSpeedKmh} km/h. Propagation computes windFactor = min(2.6, speed/22), saturating at ~57.2 km/h.`,
      spatialCoverage: 'uniform_across_domain',
      temporalCoverage: `static_per_scenario (${MINUTES_PER_STEP} min/step)`,
      validationStatus: 'scenario_input',
      limitations:
        'Spatially uniform scenario input (not live anemometer or weather-model data); windFactor saturates above ~57.2 km/h.',
    },
    {
      inputId: 'wind_direction',
      sourceCategory: 'scenario_configured',
      sourceName: null,
      acquisitionMethod: 'operator_scenario_parameter',
      units: 'deg (meteorological FROM)',
      acquiredAtIso: null,
      processingNotes:
        `Configured range ${formatRange('windDirectionDeg')}; current value ${params.windDirectionDeg}°. Converted to grid TOWARD unit vector via getWindBlowVector(). Zero-wind yields windAlign = 1 identically.`,
      spatialCoverage: 'uniform_across_domain',
      temporalCoverage: `static_per_scenario (${MINUTES_PER_STEP} min/step)`,
      validationStatus: 'scenario_input',
      limitations: 'Uniform wind direction without terrain channeling, gusts, or vertical shear.',
    },
    {
      inputId: 'relative_humidity',
      sourceCategory: 'scenario_configured',
      sourceName: null,
      acquisitionMethod: 'operator_scenario_parameter',
      units: '%',
      acquiredAtIso: null,
      processingNotes:
        `Configured range ${formatRange('humidityPct')}; current value ${params.humidityPct}%. Propagation applies humidityDamping = max(0.15, 1.16 - RH/92) (floors at 0.15 for RH ≥ 92.92%).`,
      spatialCoverage: 'uniform_across_domain',
      temporalCoverage: `static_per_scenario (${MINUTES_PER_STEP} min/step)`,
      validationStatus: 'scenario_input',
      limitations:
        'Not coupled to equilibrium moisture content (EMC) and remains uniform without diurnal cycling.',
    },
    {
      inputId: 'ambient_temperature',
      sourceCategory: 'scenario_configured',
      sourceName: null,
      acquisitionMethod: 'operator_scenario_parameter',
      units: '°C (at 400 m ref)',
      acquiredAtIso: null,
      processingNotes:
        `Configured range ${formatRange('temperatureC')}; current value ${params.temperatureC} °C. Adjusted per cell by −0.0065 °C/m lapse rate relative to 400 m; tempModifier clamps to [0.72, 1.48] (effective 0.78–1.48). FeatureVector.temperatureC stores the derived lapse-adjusted local temperature (localTempC), not this raw scenario value.`,
      spatialCoverage: 'uniform_reference_adjusted_by_synthetic_elevation',
      temporalCoverage: `static_per_scenario (${MINUTES_PER_STEP} min/step)`,
      validationStatus: 'scenario_input',
      limitations: 'No diurnal heating cycle, solar aspect radiation, or measured weather-station input.',
    },
    {
      inputId: 'vegetation_density',
      sourceCategory: 'scenario_configured',
      sourceName: null,
      acquisitionMethod: 'operator_scenario_parameter',
      units: 'multiplier (×)',
      acquiredAtIso: null,
      processingNotes:
        `Configured range ${formatRange('vegetationDensity')}; current value ${params.vegetationDensity}×. Multiplies synthetic grid.fuelLoad[i] (floored at 0.05 in propagation).`,
      spatialCoverage: 'uniform_across_domain',
      temporalCoverage: 'static_per_scenario',
      validationStatus: 'scenario_input',
      limitations:
        'Global scalar multiplier; FeatureVector.vegetationDensity stores the cell product fuelLoad × vegetationDensity rather than the raw multiplier.',
    },
    {
      inputId: 'scenario_vegetation_moisture',
      sourceCategory: 'scenario_configured',
      sourceName: null,
      acquisitionMethod: 'operator_scenario_parameter',
      units: '%',
      acquiredAtIso: null,
      processingNotes:
        `Configured range ${formatRange('vegetationMoisturePct')}; current value ${params.vegetationMoisturePct}%. Blended 72% with 28% synthetic cell_local_moisture.`,
      spatialCoverage: 'uniform_across_domain',
      temporalCoverage: 'static_per_scenario',
      validationStatus: 'scenario_input',
      limitations: 'Single scalar baseline across all fuel classes; no dead vs. live fuel moisture split.',
    },
    {
      inputId: 'terrain_elevation_offset',
      sourceCategory: 'scenario_configured',
      sourceName: null,
      acquisitionMethod: 'operator_scenario_parameter',
      units: 'm',
      acquiredAtIso: null,
      processingNotes:
        `Configured range ${formatRange('terrainElevationOffsetM')}; current value ${params.terrainElevationOffsetM} m. Added uniformly to synthetic grid.elevation (cancels in pairwise dz slope; shifts lapse temperature).`,
      spatialCoverage: 'uniform_across_domain',
      temporalCoverage: 'static_per_scenario',
      validationStatus: 'scenario_input',
      limitations: 'Global offset over synthetic elevation; not applied in agent pathfinding or base-station placement.',
    },
    {
      inputId: 'terrain_slope_factor',
      sourceCategory: 'scenario_configured',
      sourceName: null,
      acquisitionMethod: 'operator_scenario_parameter',
      units: 'multiplier (×)',
      acquiredAtIso: null,
      processingNotes:
        `Configured range ${formatRange('terrainSlopeFactor')}; current value ${params.terrainSlopeFactor}×. Scales pairwise slope effect in propagation and risk/feature slope terms.`,
      spatialCoverage: 'uniform_across_domain',
      temporalCoverage: 'static_per_scenario',
      validationStatus: 'scenario_input',
      limitations: 'Heuristic multiplier; not applied in agent pathfinding or base-station placement.',
    },
    {
      inputId: 'combined_fuel_moisture',
      sourceCategory: 'derived',
      sourceName: null,
      acquisitionMethod: 'weighted_blend (72% scenario + 28% synthetic cell)',
      units: 'fraction (0.04–0.95) | % in FeatureVector',
      acquiredAtIso: null,
      processingNotes:
        'Propagation computes clamp(0.04, 0.95, (vegetationMoisturePct/100)·0.72 + cellMoisture·0.28) with moistureDamping = max(0.06, exp(−combinedMoisture·2.55)) (0.06 floor unreachable; min ≈ 0.0887). FeatureVector.vegetationMoisturePct uses the same 72%/28% blend without the [4%, 95%] clamp (e.g., water cells at 80% scenario moisture yield 85.6%).',
      spatialCoverage,
      temporalCoverage: `static_per_scenario (${MINUTES_PER_STEP} min/step)`,
      validationStatus: 'unvalidated_synthetic',
      limitations:
        'Derived blend of scenario input and synthetic cell moisture; do not treat as raw measured fuel moisture.',
    },
    {
      inputId: 'effective_elevation',
      sourceCategory: 'derived',
      sourceName: gridSourceName,
      acquisitionMethod: 'max(0, grid.elevation + terrainElevationOffsetM)',
      units: 'm',
      acquiredAtIso: null,
      processingNotes:
        `Derived from base grid.elevation and scenario terrainElevationOffsetM (${params.terrainElevationOffsetM} m), floored at 0 m. Used by lapse-rate local temperature and FeatureVector.elevationM; pairwise propagation slope uses raw grid.elevation differences.`,
      spatialCoverage,
      temporalCoverage: 'static_per_scenario',
      validationStatus: spatialValidation,
      limitations: 'Combines base terrain with uniform scenario offset; not applied in agent pathfinding or base placement.',
    },
    {
      inputId: 'local_air_temperature',
      sourceCategory: 'derived',
      sourceName: null,
      acquisitionMethod: 'temperatureC − (effectiveElevation − 400) × 0.0065',
      units: '°C',
      acquiredAtIso: null,
      processingNotes:
        'Derived lapse-adjusted per-cell air temperature consumed by tempModifier and stored in FeatureVector.temperatureC (rounded to 1 decimal).',
      spatialCoverage,
      temporalCoverage: `static_per_scenario (${MINUTES_PER_STEP} min/step)`,
      validationStatus: 'unvalidated_synthetic',
      limitations: 'Simple constant adiabatic lapse rate over terrain elevation without solar aspect or diurnal variation.',
    },
    {
      inputId: 'historical_fire_occurrence',
      sourceCategory:
        resolvedHistoricalSource === 'user_uploaded'
          ? 'user_uploaded'
          : resolvedHistoricalSource === 'synthetic_template_demo'
            ? 'synthetic_procedural'
            : 'derived',
      sourceName:
        resolvedHistoricalSource === 'user_uploaded'
          ? 'user_uploaded_dataset'
          : resolvedHistoricalSource === 'synthetic_template_demo'
            ? 'synthetic_template_demo'
            : null,
      acquisitionMethod:
        resolvedHistoricalSource === 'not_supplied'
          ? 'missing_input_fallback_zero'
          : resolvedHistoricalSource === 'unknown'
            ? 'caller_supplied_source_unknown'
            : resolvedHistoricalSource,
      units: 'frequency (0–1)',
      acquiredAtIso: null,
      processingNotes:
        resolvedHistoricalSource === 'not_supplied'
          ? 'No historicalGrid supplied; FeatureVector.historicalFireOccurrence falls back to 0. EngineeredGridFeatures.historicalDataPresent is false.'
          : `historicalGrid supplied (sourceClassification=${resolvedHistoricalSource}); FeatureVector.historicalFireOccurrence rounds cell values to 3 decimals.`,
      spatialCoverage: historicalDataPresent ? spatialCoverage : null,
      temporalCoverage: null,
      validationStatus:
        resolvedHistoricalSource === 'user_uploaded' ? 'user_supplied' : 'unvalidated_synthetic',
      limitations:
        resolvedHistoricalSource === 'not_supplied'
          ? 'Missing data defaults to 0 for schema compatibility; must not be interpreted as verified zero-fire history.'
          : resolvedHistoricalSource === 'unknown'
            ? 'Caller-supplied historical array has unknown provenance; do not label as user-uploaded or externally verified.'
            : 'No acquisition timestamp or external verification metadata attached to supplied array.',
    },
  ];
}

/**
 * Distills the detailed provenance registry into a compact, token-efficient summary
 * suitable for inclusion in Adaption AI context payloads without fabricating external
 * providers, timestamps, validation claims, or confidence scores.
 */
export function buildCompactProvenanceSummary(
  registry: EnvironmentalInputProvenance[],
  options: {
    grid?: Pick<SimulationGridData, 'sourceProvider'> | null;
    historicalDataPresent: boolean;
    historicalSource?: HistoricalDataSourceClassification | null;
  }
): AdaptionEnvironmentalProvenanceSummary {
  const spatialLayers = registry
    .filter((e) => e.inputId !== 'historical_fire_occurrence' && e.sourceCategory === 'synthetic_procedural')
    .map((e) => e.inputId);
  const externalLayers = registry
    .filter((e) => e.inputId !== 'historical_fire_occurrence' && e.sourceCategory === 'external_observed')
    .map((e) => e.inputId);
  const weatherInputs = registry
    .filter((e) => e.sourceCategory === 'scenario_configured')
    .map((e) => e.inputId);
  const derivedInputs = registry
    .filter((e) => e.inputId !== 'historical_fire_occurrence' && e.sourceCategory === 'derived')
    .map((e) => e.inputId);

  const isReal = options.grid?.sourceProvider?.isRealDataset === true;
  const resolvedHistorical: HistoricalDataSourceClassification = !options.historicalDataPresent
    ? 'not_supplied'
    : options.historicalSource === 'user_uploaded' ||
        options.historicalSource === 'synthetic_template_demo'
      ? options.historicalSource
      : 'unknown';

  const historicalNote =
    resolvedHistorical === 'not_supplied'
      ? 'Not supplied; FeatureVector defaults to 0 (do not treat as verified zero-fire history).'
      : resolvedHistorical === 'unknown'
        ? 'Supplied by caller with unknown source (do not assume user-uploaded or externally verified).'
        : resolvedHistorical === 'user_uploaded'
          ? 'Supplied via user-uploaded dataset (unverified external timestamp).'
          : 'Synthetic demonstration template data (not real-world history).';

  const hasExternalLayers = isReal && externalLayers.length > 0;
  return {
    externalObservationsIntegrated: hasExternalLayers,
    spatialLayers: {
      category: hasExternalLayers ? 'external_observed' : 'synthetic_procedural',
      providerId: options.grid?.sourceProvider?.id ?? null,
      isRealDataset: hasExternalLayers,
      layers: hasExternalLayers ? externalLayers : spatialLayers,
      ...(hasExternalLayers && spatialLayers.length > 0
        ? { syntheticFallbackLayers: spatialLayers }
        : {}),
    },
    weatherAndControls: {
      category: 'scenario_configured',
      isLiveObservation: false,
      inputs: weatherInputs,
    },
    derivedInputs,
    historicalFireData: {
      present: options.historicalDataPresent,
      sourceClassification: resolvedHistorical,
      note: historicalNote,
    },
    interpretationConstraints: {
      simulationIsExperimental: true,
      riskScoresAreModelDerived: true,
      projectionsAreExperimentalNotOperational: true,
      aiProvidesDecisionSupportOnly: true,
    },
    limitations: [
      hasExternalLayers
        ? 'External terrain layers are configured, but non-external entries (e.g., fuel_flammability) remain synthetic procedural constants and weather remains scenario-configured.'
        : 'Spatial layers are synthetic/procedural; no live satellite, DEM, GIS, or weather-station observations are integrated.',
      'windFactor saturates at ~57.2 km/h (input range 0–80 km/h); humidity and moisture lack fuel-specific extinction thresholds.',
      'Risk scores and spread envelopes are model-derived experimental indicators, not operational forecasts or emergency instructions.',
    ],
  };
}

/**
 * Backwards-compatible provenance enrichment attaching Stage F3 imported dataset
 * origins (observed, synthetic, derived, estimated_imputed) onto existing
 * scenario-configured entries without modifying default registry callers.
 */
export function enrichProvenanceWithEnvScenario(
  registry: EnvironmentalInputProvenance[],
  context: {
    datasetId: string;
    originalFilename: string;
    importedAtIso: string;
    paramSources: Record<
      string,
      {
        sourceKind: 'supplied' | 'derived' | 'estimated_imputed' | 'defaulted';
        originClassification: 'observed' | 'synthetic' | 'derived' | 'estimated_imputed' | 'missing' | 'unknown';
        sourceColumn: string | null;
        originalUnit: string | null;
        note: string;
      }
    >;
  }
): EnvironmentalInputProvenance[] {
  const inputToParam: Record<string, string> = {
    wind_speed: 'windSpeedKmh',
    wind_direction: 'windDirectionDeg',
    relative_humidity: 'humidityPct',
    ambient_temperature: 'temperatureC',
    vegetation_density: 'vegetationDensity',
    scenario_vegetation_moisture: 'vegetationMoisturePct',
    terrain_elevation_offset: 'terrainElevationOffsetM',
    terrain_slope_factor: 'terrainSlopeFactor',
  };

  return registry.map((entry) => {
    const paramKey = inputToParam[entry.inputId];
    if (!paramKey) return entry;
    const src = context.paramSources[paramKey];
    if (!src || src.sourceKind === 'defaulted') return entry;

    const category: EnvironmentalInputProvenance['sourceCategory'] =
      src.sourceKind === 'derived' || src.sourceKind === 'estimated_imputed'
        ? 'derived'
        : src.originClassification === 'observed'
          ? 'external_observed'
          : src.originClassification === 'synthetic'
            ? 'synthetic_procedural'
            : 'user_uploaded';

    const validationStatus: EnvironmentalInputProvenance['validationStatus'] =
      src.sourceKind === 'derived' || src.sourceKind === 'estimated_imputed'
        ? 'user_supplied'
        : src.originClassification === 'observed'
          ? 'user_supplied'
          : 'unvalidated_synthetic';

    return {
      ...entry,
      sourceCategory: category,
      sourceName: `${context.originalFilename} (${context.datasetId})`,
      acquiredAtIso: context.importedAtIso,
      validationStatus,
      processingNotes: `${src.note} (Original column: ${src.sourceColumn ?? 'N/A'}, unit: ${src.originalUnit ?? 'N/A'}).`,
    };
  });
}
