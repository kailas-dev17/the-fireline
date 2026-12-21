import {
  DEFAULT_ENV_PARAMS,
  ENV_PARAM_BOUNDS,
  clampEnvironmentalParams,
} from '../engine/envParams.ts';
import { initializeGrid } from '../engine/gridInit.ts';
import type { EnvironmentalParams, TerrainPresetId } from '../types/fireline.ts';
import type {
  EnvAggregationStrategy,
  EnvCleanedRecord,
  EnvOriginClassification,
  EnvParamProvenanceEntry,
  EnvResolvedScenarioInputs,
  EnvTransformationLogEntry,
  EnvValidatedDataset,
  EnvVariableMappingRule,
} from './types.ts';
import {
  deriveSlopeFactorFromDegrees,
  normalizeWindDirectionDeg,
} from './units.ts';

function computeMedian(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1] + sorted[mid]) / 2
    : sorted[mid];
}

function aggregateValues(
  values: number[],
  strategy: EnvAggregationStrategy,
  mode: 'high_is_risk' | 'low_is_risk' | 'neutral'
): number {
  if (values.length === 0) return 0;
  if (values.length === 1) return values[0];
  if (strategy === 'latest') return values[values.length - 1];
  if (strategy === 'median') return computeMedian(values);
  if (strategy === 'peak_risk') {
    if (mode === 'high_is_risk') return Math.max(...values);
    if (mode === 'low_is_risk') return Math.min(...values);
    return computeMedian(values);
  }
  return values.reduce((acc, v) => acc + v, 0) / values.length;
}

function roundToStep(value: number, step: number): number {
  if (!Number.isFinite(step) || step <= 0) return value;
  return Math.round(value / step) * step;
}

function computePresetMeanElevation(presetId: TerrainPresetId, seed?: number): number {
  const grid = initializeGrid(presetId, seed);
  let sum = 0;
  let count = 0;
  for (let i = 0; i < grid.elevation.length; i++) {
    if (grid.vegetation[i] !== 'water') {
      sum += grid.elevation[i];
      count++;
    }
  }
  return count > 0 ? Math.round(sum / count) : 450;
}

/**
 * Translates a validated environmental dataset + explicit mapping rules into
 * simulation-ready EnvironmentalParams, optional spatial grid overrides, optional
 * step-varying temporal sequence, and complete per-parameter provenance records.
 *
 * Strictly preserves transparency: never claims defaulted, derived, imputed, or
 * synthetic inputs are real observed measurements.
 */
export function resolveScenarioInputsFromDataset(options: {
  dataset: EnvValidatedDataset;
  mappings: EnvVariableMappingRule[];
  presetId: TerrainPresetId;
  seed?: number;
  baseParams?: Partial<EnvironmentalParams>;
  aggregationStrategy?: EnvAggregationStrategy;
  deriveMoistureFromPrecipitation?: boolean;
  deriveElevationOffset?: boolean;
}): EnvResolvedScenarioInputs {
  const { dataset, mappings, presetId } = options;
  const strategy: EnvAggregationStrategy = options.aggregationStrategy ?? 'mean';
  const baseParams = clampEnvironmentalParams(options.baseParams ?? DEFAULT_ENV_PARAMS);
  const enabledMappings = mappings.filter((m) => m.enabled);
  const transformations: EnvTransformationLogEntry[] = [...dataset.qualityReport.transformations];
  const limitations: string[] = [...dataset.provenance.limitations];

  // Exclude duplicates from scenario aggregation (never silently deleted — still in dataset.records!)
  const usableRecords: EnvCleanedRecord[] = dataset.records
    .filter((r) => !r.isDuplicate)
    .sort((a, b) => {
      if (a.timestampIso && b.timestampIso) {
        return a.timestampIso.localeCompare(b.timestampIso);
      }
      return a.rowIndex - b.rowIndex;
    });

  const resolved: EnvironmentalParams = { ...baseParams };
  const datasetOrigin = dataset.provenance.originClassification;

  const makeDefaultEntry = (key: keyof EnvironmentalParams): EnvParamProvenanceEntry => ({
    paramKey: key,
    value: baseParams[key],
    unit: ENV_PARAM_BOUNDS[key].unit,
    sourceKind: 'defaulted',
    originClassification: 'missing',
    sourceColumn: null,
    originalUnit: null,
    aggregationUsed: 'preset_default',
    note: `Not supplied in dataset; retained scenario default (${baseParams[key]} ${ENV_PARAM_BOUNDS[key].unit}).`,
  });

  const paramSources: Record<keyof EnvironmentalParams, EnvParamProvenanceEntry> = {
    windDirectionDeg: makeDefaultEntry('windDirectionDeg'),
    windSpeedKmh: makeDefaultEntry('windSpeedKmh'),
    humidityPct: makeDefaultEntry('humidityPct'),
    temperatureC: makeDefaultEntry('temperatureC'),
    vegetationDensity: makeDefaultEntry('vegetationDensity'),
    vegetationMoisturePct: makeDefaultEntry('vegetationMoisturePct'),
    terrainElevationOffsetM: makeDefaultEntry('terrainElevationOffsetM'),
    terrainSlopeFactor: makeDefaultEntry('terrainSlopeFactor'),
  };

  const applyNumericParam = (opts: {
    varKey: keyof EnvCleanedRecord['values'];
    paramKey: keyof EnvironmentalParams;
    riskMode: 'high_is_risk' | 'low_is_risk' | 'neutral';
    transform?: (raw: number) => { value: number; derivedNote?: string };
    forceDerived?: boolean;
  }) => {
    const rule = enabledMappings.find((m) => m.targetVariable === opts.varKey);
    if (!rule) return;

    const pool: number[] = [];
    let imputedUsedCount = 0;
    for (const r of usableRecords) {
      const v = r.values[opts.varKey];
      if (typeof v === 'number' && Number.isFinite(v)) {
        pool.push(v);
        if (r.imputedFields.includes(opts.varKey)) imputedUsedCount++;
      }
    }
    if (pool.length === 0) return;

    const rawAgg = aggregateValues(pool, strategy, opts.riskMode);
    const transformed = opts.transform ? opts.transform(rawAgg) : { value: rawAgg };
    const bounds = ENV_PARAM_BOUNDS[opts.paramKey];
    const rounded = Math.round(roundToStep(transformed.value, bounds.step) * 1000) / 1000;
    const clamped = Math.max(bounds.min, Math.min(bounds.max, rounded));
    const wasClamped = Math.abs(clamped - transformed.value) > 1e-6 && Math.abs(clamped - rounded) > 1e-6;

    resolved[opts.paramKey] = clamped;

    const hasImputation = imputedUsedCount > 0;
    const sourceKind: EnvParamProvenanceEntry['sourceKind'] =
      opts.forceDerived || Boolean(transformed.derivedNote)
        ? 'derived'
        : hasImputation
          ? 'estimated_imputed'
          : 'supplied';

    const originClass: EnvOriginClassification =
      sourceKind === 'derived'
        ? 'derived'
        : sourceKind === 'estimated_imputed'
          ? 'estimated_imputed'
          : datasetOrigin;

    const notes: string[] = [
      `Aggregated ${pool.length} valid record(s) via ${strategy} from "${rule.sourceColumn}" (${rule.sourceUnit}).`,
    ];
    if (transformed.derivedNote) notes.push(transformed.derivedNote);
    if (wasClamped) {
      notes.push(`Clamped ${transformed.value.toFixed(2)} → ${clamped} ${bounds.unit} to respect simulation bounds [${bounds.min}, ${bounds.max}].`);
      transformations.push({
        stage: 'bounds_clamp',
        field: opts.paramKey,
        sourceColumn: rule.sourceColumn,
        description: `Aggregated value clamped to simulation bounds [${bounds.min}, ${bounds.max}] ${bounds.unit}.`,
        affectedCount: 1,
        exampleBefore: `${transformed.value.toFixed(2)} ${bounds.unit}`,
        exampleAfter: `${clamped} ${bounds.unit}`,
      });
    }
    if (hasImputation) {
      notes.push(`Includes ${imputedUsedCount} median-imputed record(s) (classified estimated_imputed).`);
    }

    paramSources[opts.paramKey] = {
      paramKey: opts.paramKey,
      value: clamped,
      unit: bounds.unit,
      sourceKind,
      originClassification: originClass,
      sourceColumn: rule.sourceColumn,
      originalUnit: rule.sourceUnit,
      aggregationUsed: sourceKind === 'derived' ? 'derived_rule' : strategy,
      note: notes.join(' '),
    };

    transformations.push({
      stage: sourceKind === 'derived' ? 'derivation' : 'aggregation',
      field: opts.paramKey,
      sourceColumn: rule.sourceColumn,
      description: `Set ${opts.paramKey} = ${clamped} ${bounds.unit} (${strategy} over ${pool.length} record(s)).`,
      affectedCount: pool.length,
    });
  };

  applyNumericParam({
    varKey: 'temperature',
    paramKey: 'temperatureC',
    riskMode: 'high_is_risk',
  });
  applyNumericParam({
    varKey: 'humidity',
    paramKey: 'humidityPct',
    riskMode: 'low_is_risk',
  });
  applyNumericParam({
    varKey: 'windSpeed',
    paramKey: 'windSpeedKmh',
    riskMode: 'high_is_risk',
  });
  applyNumericParam({
    varKey: 'windDirection',
    paramKey: 'windDirectionDeg',
    riskMode: 'neutral',
    transform: (deg) => {
      const norm = normalizeWindDirectionDeg(deg);
      return { value: norm.value, derivedNote: norm.note };
    },
  });
  applyNumericParam({
    varKey: 'vegetationMoisture',
    paramKey: 'vegetationMoisturePct',
    riskMode: 'low_is_risk',
  });
  applyNumericParam({
    varKey: 'forestDensity',
    paramKey: 'vegetationDensity',
    riskMode: 'high_is_risk',
  });

  // Slope: either direct multiplier ('ratio') or derived from slope degrees
  const slopeRule = enabledMappings.find((m) => m.targetVariable === 'slope');
  if (slopeRule) {
    applyNumericParam({
      varKey: 'slope',
      paramKey: 'terrainSlopeFactor',
      riskMode: 'high_is_risk',
      forceDerived: slopeRule.sourceUnit !== 'ratio',
      transform:
        slopeRule.sourceUnit === 'ratio'
          ? undefined
          : (deg) => ({
              value: deriveSlopeFactorFromDegrees(deg),
              derivedNote: `Derived terrainSlopeFactor from ${deg.toFixed(1)}° slope using linear heuristic 0.65 + (deg/45)×1.45.`,
            }),
    });
  }

  // Optional derived elevation offset relative to preset mean land elevation
  if (options.deriveElevationOffset !== false) {
    const elevRule = enabledMappings.find((m) => m.targetVariable === 'elevation');
    if (elevRule) {
      const presetMean = computePresetMeanElevation(presetId, options.seed);
      applyNumericParam({
        varKey: 'elevation',
        paramKey: 'terrainElevationOffsetM',
        riskMode: 'neutral',
        forceDerived: true,
        transform: (elevM) => {
          const offset = elevM - presetMean;
          return {
            value: offset,
            derivedNote: `Derived elevation offset = ${elevM.toFixed(0)} m − preset mean (${presetMean} m) = ${offset.toFixed(0)} m.`,
          };
        },
      });
    }
  }

  // Optional derived precipitation -> vegetation moisture cue (explicitly opt-in & transparent!)
  if (
    options.deriveMoistureFromPrecipitation &&
    paramSources.vegetationMoisturePct.sourceKind === 'defaulted'
  ) {
    const precipRule = enabledMappings.find((m) => m.targetVariable === 'precipitation');
    if (precipRule) {
      const pool = usableRecords
        .map((r) => r.values.precipitation)
        .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
      if (pool.length > 0) {
        const meanPrecipMm = pool.reduce((a, b) => a + b, 0) / pool.length;
        const derivedMoisture = Math.max(
          ENV_PARAM_BOUNDS.vegetationMoisturePct.min,
          Math.min(
            ENV_PARAM_BOUNDS.vegetationMoisturePct.max,
            Math.round(baseParams.vegetationMoisturePct + meanPrecipMm * 2.2)
          )
        );
        resolved.vegetationMoisturePct = derivedMoisture;
        paramSources.vegetationMoisturePct = {
          paramKey: 'vegetationMoisturePct',
          value: derivedMoisture,
          unit: '%',
          sourceKind: 'derived',
          originClassification: 'derived',
          sourceColumn: precipRule.sourceColumn,
          originalUnit: precipRule.sourceUnit,
          aggregationUsed: 'derived_rule',
          note: `Derived moisture adjustment from ${meanPrecipMm.toFixed(1)} mm mean precipitation (+2.2% per mm over baseline ${baseParams.vegetationMoisturePct}%). Note: CA engine does not model rainfall directly.`,
        };
        transformations.push({
          stage: 'derivation',
          field: 'vegetationMoisturePct',
          sourceColumn: precipRule.sourceColumn,
          description: `Opt-in heuristic: precipitation (${meanPrecipMm.toFixed(1)} mm) → vegetationMoisturePct (${derivedMoisture}%).`,
          affectedCount: pool.length,
          exampleBefore: `${meanPrecipMm.toFixed(1)} mm`,
          exampleAfter: `${derivedMoisture}%`,
        });
      }
    }
  }

  // Collect spatial overrides when explicit gridX/gridY coordinates exist
  const spatialOverrides: EnvResolvedScenarioInputs['spatialOverrides'] = [];
  for (const r of usableRecords) {
    if (r.gridX === null || r.gridY === null) continue;
    const hasSpatialVal =
      typeof r.values.elevation === 'number' ||
      typeof r.values.fuelLoad === 'number' ||
      typeof r.values.vegetationMoisture === 'number' ||
      r.landCover !== null;
    if (!hasSpatialVal) continue;
    spatialOverrides.push({
      x: r.gridX,
      y: r.gridY,
      ...(typeof r.values.elevation === 'number' ? { elevationM: Math.max(0, Math.round(r.values.elevation)) } : {}),
      ...(typeof r.values.fuelLoad === 'number' ? { fuelLoad: Math.max(0.05, Math.min(1.0, r.values.fuelLoad)) } : {}),
      ...(r.landCover !== null ? { landCover: r.landCover } : {}),
      ...(typeof r.values.vegetationMoisture === 'number'
        ? { moistureFrac: Math.max(0.08, Math.min(0.85, r.values.vegetationMoisture / 100)) }
        : {}),
    });
  }

  // Build step-varying temporal sequence for multi-timestamp playback
  const temporalSequence: EnvResolvedScenarioInputs['temporalSequence'] = [];
  const hasAnyTemporal = usableRecords.some((r) => r.timestampIso !== null);
  if (usableRecords.length >= 2 && hasAnyTemporal) {
    usableRecords.forEach((r, idx) => {
      const stepParams: EnvironmentalParams = {
        ...resolved,
        ...(typeof r.values.temperature === 'number' ? { temperatureC: r.values.temperature } : {}),
        ...(typeof r.values.humidity === 'number' ? { humidityPct: r.values.humidity } : {}),
        ...(typeof r.values.windSpeed === 'number' ? { windSpeedKmh: r.values.windSpeed } : {}),
        ...(typeof r.values.windDirection === 'number'
          ? { windDirectionDeg: normalizeWindDirectionDeg(r.values.windDirection).value }
          : {}),
        ...(typeof r.values.vegetationMoisture === 'number'
          ? { vegetationMoisturePct: r.values.vegetationMoisture }
          : {}),
        ...(typeof r.values.forestDensity === 'number' ? { vegetationDensity: r.values.forestDensity } : {}),
      };
      temporalSequence.push({
        stepIndex: idx,
        timestampIso: r.timestampIso,
        params: clampEnvironmentalParams(stepParams),
      });
    });
  }

  // Honest scenario-level provenance classification
  const sourceList = Object.values(paramSources);
  const nonDefaulted = sourceList.filter((s) => s.sourceKind !== 'defaulted');
  const hasDefaulted = sourceList.some((s) => s.sourceKind === 'defaulted');
  const hasObserved = nonDefaulted.some((s) => s.originClassification === 'observed');
  const hasSynthetic = nonDefaulted.some((s) => s.originClassification === 'synthetic');
  const hasDerivedOrImputed = nonDefaulted.some(
    (s) => s.originClassification === 'derived' || s.originClassification === 'estimated_imputed'
  );

  let scenarioClassification: EnvResolvedScenarioInputs['scenarioClassification'] = 'preset_default';
  if (nonDefaulted.length === 0) {
    scenarioClassification = 'preset_default';
  } else if (hasObserved && !hasSynthetic && !hasDerivedOrImputed && !hasDefaulted) {
    scenarioClassification = 'observed';
  } else if (hasSynthetic && !hasObserved && !hasDerivedOrImputed && !hasDefaulted) {
    scenarioClassification = 'synthetic';
  } else {
    scenarioClassification = 'mixed';
  }

  if (enabledMappings.some((m) => m.targetVariable === 'precipitation') && !options.deriveMoistureFromPrecipitation) {
    limitations.push(
      'Precipitation column was validated for provenance/audit, but the CA engine does not directly model rainfall unless opt-in moisture derivation is enabled.'
    );
  }

  return {
    params: clampEnvironmentalParams(resolved),
    paramSources,
    spatialOverrides,
    temporalSequence,
    scenarioClassification,
    transformations,
    limitations,
  };
}

/**
 * Generates an explicit SYNTHETIC demonstration CSV dataset showcasing multi-timestamp
 * observations, mixed units (Fahrenheit, m/s, fraction moisture), and clean provenance.
 * Never labeled as real-world observation data!
 */
export function buildSyntheticEnvDemoCsv(): string {
  return [
    'timestamp,latitude,longitude,grid_x,grid_y,air_temperature_f,relative_humidity_pct,wind_speed_ms,wind_direction_deg,precipitation_mm,vegetation_moisture_frac,forest_density,elevation_m,slope_deg,land_cover',
    '2026-08-14T12:00:00Z,39.1201,-120.4512,18,22,95,18,9.5,315,0,0.12,1.15,720,18,pine_forest',
    '2026-08-14T13:00:00Z,39.1205,-120.4508,19,22,98,15,11.2,320,0,0.10,1.20,745,20,pine_forest',
    '2026-08-14T14:00:00Z,39.1210,-120.4501,20,23,101,13,12.0,310,0,0.09,1.18,760,22,dry_chaparral_scrub',
    '2026-08-14T15:00:00Z,39.1214,-120.4495,21,23,99,16,10.5,305,0,0.11,1.10,730,19,chaparral',
    '2026-08-14T16:00:00Z,39.1219,-120.4490,22,24,93,22,8.4,295,0.5,0.15,1.00,695,16,grassland',
    '2026-08-14T17:00:00Z,39.1223,-120.4484,23,24,88,28,6.8,290,1.2,0.19,0.92,660,14,alpine_meadow',
  ].join('\n');
}
