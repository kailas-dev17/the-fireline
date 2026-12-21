import { ENV_PARAM_BOUNDS } from '../engine/envParams.ts';
import type { VegetationType } from '../types/fireline.ts';
import type { EnvUnit, EnvVariableKey } from './types.ts';

export interface EnvVariableMeta {
  key: EnvVariableKey;
  label: string;
  canonicalUnit: EnvUnit;
  allowedUnits: EnvUnit[];
  envParamKey?: keyof typeof ENV_PARAM_BOUNDS;
  physicalMin?: number;
  physicalMax?: number;
  simMin?: number;
  simMax?: number;
  description: string;
}

export const ENV_VARIABLE_META: Record<EnvVariableKey, EnvVariableMeta> = {
  temperature: {
    key: 'temperature',
    label: 'Temperature',
    canonicalUnit: 'C',
    allowedUnits: ['C', 'F', 'K'],
    envParamKey: 'temperatureC',
    physicalMin: -90,
    physicalMax: 65,
    simMin: ENV_PARAM_BOUNDS.temperatureC.min,
    simMax: ENV_PARAM_BOUNDS.temperatureC.max,
    description: 'Ambient air temperature (°C reference at 400 m elevation).',
  },
  humidity: {
    key: 'humidity',
    label: 'Relative Humidity',
    canonicalUnit: 'pct',
    allowedUnits: ['pct', 'fraction'],
    envParamKey: 'humidityPct',
    physicalMin: 0,
    physicalMax: 100,
    simMin: ENV_PARAM_BOUNDS.humidityPct.min,
    simMax: ENV_PARAM_BOUNDS.humidityPct.max,
    description: 'Atmospheric relative humidity (% or 0–1 fraction).',
  },
  windSpeed: {
    key: 'windSpeed',
    label: 'Wind Speed',
    canonicalUnit: 'kmh',
    allowedUnits: ['kmh', 'ms', 'mph'],
    envParamKey: 'windSpeedKmh',
    physicalMin: 0,
    physicalMax: 250,
    simMin: ENV_PARAM_BOUNDS.windSpeedKmh.min,
    simMax: ENV_PARAM_BOUNDS.windSpeedKmh.max,
    description: 'Sustained surface wind speed (converted to km/h).',
  },
  windDirection: {
    key: 'windDirection',
    label: 'Wind Direction (FROM)',
    canonicalUnit: 'deg',
    allowedUnits: ['deg'],
    envParamKey: 'windDirectionDeg',
    physicalMin: 0,
    physicalMax: 360,
    simMin: ENV_PARAM_BOUNDS.windDirectionDeg.min,
    simMax: ENV_PARAM_BOUNDS.windDirectionDeg.max,
    description: 'Meteorological wind bearing FROM (0=N, 90=E, 180=S, 270=W).',
  },
  precipitation: {
    key: 'precipitation',
    label: 'Precipitation',
    canonicalUnit: 'mm',
    allowedUnits: ['mm', 'in'],
    physicalMin: 0,
    physicalMax: 1000,
    description: 'Rainfall amount (contextual; optionally informs derived fuel moisture).',
  },
  vegetationMoisture: {
    key: 'vegetationMoisture',
    label: 'Vegetation / Fuel Moisture',
    canonicalUnit: 'pct',
    allowedUnits: ['pct', 'fraction'],
    envParamKey: 'vegetationMoisturePct',
    physicalMin: 0,
    physicalMax: 100,
    simMin: ENV_PARAM_BOUNDS.vegetationMoisturePct.min,
    simMax: ENV_PARAM_BOUNDS.vegetationMoisturePct.max,
    description: 'Baseline dead/live vegetation moisture (% or 0–1 fraction).',
  },
  fuelLoad: {
    key: 'fuelLoad',
    label: 'Fuel Load',
    canonicalUnit: 'fraction',
    allowedUnits: ['fraction', 'pct', 'ratio'],
    physicalMin: 0,
    physicalMax: 2.5,
    simMin: 0.05,
    simMax: 1.0,
    description: 'Normalized fuel load (0–1); applied spatially when grid coords exist.',
  },
  elevation: {
    key: 'elevation',
    label: 'Elevation',
    canonicalUnit: 'm',
    allowedUnits: ['m', 'ft'],
    envParamKey: 'terrainElevationOffsetM',
    physicalMin: -500,
    physicalMax: 9000,
    simMin: ENV_PARAM_BOUNDS.terrainElevationOffsetM.min,
    simMax: ENV_PARAM_BOUNDS.terrainElevationOffsetM.max,
    description: 'Terrain elevation in meters (or feet converted to meters).',
  },
  slope: {
    key: 'slope',
    label: 'Terrain Slope / Factor',
    canonicalUnit: 'deg',
    allowedUnits: ['deg', 'ratio'],
    envParamKey: 'terrainSlopeFactor',
    physicalMin: 0,
    physicalMax: 89,
    simMin: ENV_PARAM_BOUNDS.terrainSlopeFactor.min,
    simMax: ENV_PARAM_BOUNDS.terrainSlopeFactor.max,
    description: 'Slope angle in degrees (derived to slope factor) or direct multiplier (0–2.5×).',
  },
  landCover: {
    key: 'landCover',
    label: 'Land-Cover Classification',
    canonicalUnit: 'category',
    allowedUnits: ['category'],
    description: 'Categorical biome/fuel class mapped onto canonical VegetationType.',
  },
  forestDensity: {
    key: 'forestDensity',
    label: 'Forest / Canopy Density',
    canonicalUnit: 'ratio',
    allowedUnits: ['ratio', 'pct', 'fraction'],
    envParamKey: 'vegetationDensity',
    physicalMin: 0,
    physicalMax: 2.5,
    simMin: ENV_PARAM_BOUNDS.vegetationDensity.min,
    simMax: ENV_PARAM_BOUNDS.vegetationDensity.max,
    description: 'Canopy/fuel density multiplier (0.1–1.5×) or percentage converted to multiplier.',
  },
  timestamp: {
    key: 'timestamp',
    label: 'Timestamp',
    canonicalUnit: 'iso_timestamp',
    allowedUnits: ['iso_timestamp'],
    description: 'Observation timestamp (ISO-8601 or parseable date/time).',
  },
  latitude: {
    key: 'latitude',
    label: 'Latitude',
    canonicalUnit: 'decimal_deg',
    allowedUnits: ['decimal_deg'],
    physicalMin: -90,
    physicalMax: 90,
    description: 'Optional WGS84 latitude (-90 to +90).',
  },
  longitude: {
    key: 'longitude',
    label: 'Longitude',
    canonicalUnit: 'decimal_deg',
    allowedUnits: ['decimal_deg'],
    physicalMin: -180,
    physicalMax: 180,
    description: 'Optional WGS84 longitude (-180 to +180).',
  },
  gridX: {
    key: 'gridX',
    label: 'Grid X (col)',
    canonicalUnit: 'grid_index',
    allowedUnits: ['grid_index'],
    physicalMin: 0,
    physicalMax: 63,
    description: 'Optional simulation grid column index (0–63).',
  },
  gridY: {
    key: 'gridY',
    label: 'Grid Y (row)',
    canonicalUnit: 'grid_index',
    allowedUnits: ['grid_index'],
    physicalMin: 0,
    physicalMax: 63,
    description: 'Optional simulation grid row index (0–63).',
  },
};

export const UNIT_LABELS: Record<EnvUnit, string> = {
  C: '°C',
  F: '°F',
  K: 'K',
  kmh: 'km/h',
  ms: 'm/s',
  mph: 'mph',
  deg: '°',
  pct: '%',
  fraction: '0–1 frac',
  mm: 'mm',
  in: 'in',
  m: 'm',
  ft: 'ft',
  ratio: 'multiplier (×)',
  category: 'label',
  iso_timestamp: 'ISO time',
  decimal_deg: 'deg (WGS84)',
  grid_index: 'idx (0–63)',
  unknown: 'unknown',
};

export function normalizeEnvHeader(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/[\s\-()/%°]+/g, '_')
    .replace(/^_+|_+$/g, '');
}

/**
 * Deterministic unit converter producing the value in the variable's canonical simulation unit.
 * Never invents values for incompatible units.
 */
export function convertUnitValue(
  value: number,
  fromUnit: EnvUnit,
  toUnit: EnvUnit
): { value: number; converted: boolean; formulaNote: string } {
  if (!Number.isFinite(value)) {
    throw new RangeError(`Cannot convert non-finite value (${String(value)}) from ${fromUnit} to ${toUnit}.`);
  }
  if (fromUnit === toUnit || fromUnit === 'unknown') {
    return { value, converted: false, formulaNote: 'identity' };
  }

  // Temperature
  if (fromUnit === 'F' && toUnit === 'C') {
    return { value: ((value - 32) * 5) / 9, converted: true, formulaNote: '(F − 32) × 5/9 → °C' };
  }
  if (fromUnit === 'C' && toUnit === 'F') {
    return { value: (value * 9) / 5 + 32, converted: true, formulaNote: 'C × 9/5 + 32 → °F' };
  }
  if (fromUnit === 'K' && toUnit === 'C') {
    return { value: value - 273.15, converted: true, formulaNote: 'K − 273.15 → °C' };
  }

  // Wind speed
  if (fromUnit === 'ms' && toUnit === 'kmh') {
    return { value: value * 3.6, converted: true, formulaNote: 'm/s × 3.6 → km/h' };
  }
  if (fromUnit === 'mph' && toUnit === 'kmh') {
    return { value: value * 1.60934, converted: true, formulaNote: 'mph × 1.60934 → km/h' };
  }
  if (fromUnit === 'kmh' && toUnit === 'ms') {
    return { value: value / 3.6, converted: true, formulaNote: 'km/h ÷ 3.6 → m/s' };
  }

  // Precipitation
  if (fromUnit === 'in' && toUnit === 'mm') {
    return { value: value * 25.4, converted: true, formulaNote: 'in × 25.4 → mm' };
  }

  // Elevation
  if (fromUnit === 'ft' && toUnit === 'm') {
    return { value: value * 0.3048, converted: true, formulaNote: 'ft × 0.3048 → m' };
  }

  // Percent <-> fraction
  if (fromUnit === 'fraction' && toUnit === 'pct') {
    return { value: value * 100, converted: true, formulaNote: 'fraction × 100 → %' };
  }
  if (fromUnit === 'pct' && toUnit === 'fraction') {
    return { value: value / 100, converted: true, formulaNote: '% ÷ 100 → fraction' };
  }

  // Forest density pct/fraction -> multiplier (ratio)
  if (fromUnit === 'pct' && toUnit === 'ratio') {
    return { value: value / 100, converted: true, formulaNote: '% ÷ 100 → multiplier (×)' };
  }
  if (fromUnit === 'fraction' && toUnit === 'ratio') {
    return { value: value, converted: false, formulaNote: '0–1 fraction treated as × multiplier' };
  }
  if (fromUnit === 'ratio' && toUnit === 'fraction') {
    return { value: value, converted: false, formulaNote: 'ratio retained as fraction' };
  }

  throw new Error(`Unsupported unit conversion from "${fromUnit}" to "${toUnit}".`);
}

const LAND_COVER_ALIASES: Record<string, VegetationType> = {
  pine: 'pine_forest',
  pine_forest: 'pine_forest',
  dense_pine_forest: 'pine_forest',
  conifer: 'pine_forest',
  conifer_forest: 'pine_forest',
  forest: 'pine_forest',
  timber: 'pine_forest',
  dense_forest: 'pine_forest',
  chaparral: 'chaparral',
  dry_chaparral_scrub: 'chaparral',
  scrub: 'chaparral',
  shrub: 'chaparral',
  shrubland: 'chaparral',
  brush: 'chaparral',
  grass: 'grassland',
  grassland: 'grassland',
  highland_grassland: 'grassland',
  savanna: 'grassland',
  prairie: 'grassland',
  meadow: 'alpine_meadow',
  alpine_meadow: 'alpine_meadow',
  alpine: 'alpine_meadow',
  urban: 'urban_edge',
  urban_edge: 'urban_edge',
  wui: 'urban_edge',
  settlement: 'urban_edge',
  built_up: 'urban_edge',
  rock: 'bare_rock',
  bare_rock: 'bare_rock',
  barren: 'bare_rock',
  exposed_rock: 'bare_rock',
  water: 'water',
  river: 'water',
  lake: 'water',
  reservoir: 'water',
};

export function parseLandCoverLabel(raw: string): VegetationType | null {
  const norm = normalizeEnvHeader(raw);
  if (!norm) return null;
  return LAND_COVER_ALIASES[norm] ?? null;
}

/**
 * Parses a numeric cell string that may optionally carry an inline unit suffix
 * (e.g., "32.5 C", "85F", "10 m/s", "24%"). Never guesses ambiguous non-numeric text.
 */
export function parseNumericWithOptionalUnit(raw: string): {
  value: number | null;
  inlineUnit: EnvUnit | null;
  invalid: boolean;
} {
  const trimmed = raw.trim();
  if (trimmed === '' || /^(na|n\/a|null|none|nan|--|-)$/i.test(trimmed)) {
    return { value: null, inlineUnit: null, invalid: false };
  }

  const plainNum = Number(trimmed);
  if (Number.isFinite(plainNum)) {
    return { value: plainNum, inlineUnit: null, invalid: false };
  }

  const match = trimmed.match(/^([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)\s*([a-zA-Z°%/_]+)$/i);
  if (!match) {
    return { value: null, inlineUnit: null, invalid: true };
  }
  const num = Number(match[1]);
  if (!Number.isFinite(num)) {
    return { value: null, inlineUnit: null, invalid: true };
  }
  const unitRaw = match[2].toLowerCase().replace(/\s+/g, '');
  let inlineUnit: EnvUnit | null = null;
  if (unitRaw === 'c' || unitRaw === '°c' || unitRaw === 'degc') inlineUnit = 'C';
  else if (unitRaw === 'f' || unitRaw === '°f' || unitRaw === 'degf') inlineUnit = 'F';
  else if (unitRaw === 'k') inlineUnit = 'K';
  else if (unitRaw === 'km/h' || unitRaw === 'kmh' || unitRaw === 'kph') inlineUnit = 'kmh';
  else if (unitRaw === 'm/s' || unitRaw === 'ms') inlineUnit = 'ms';
  else if (unitRaw === 'mph') inlineUnit = 'mph';
  else if (unitRaw === '%' || unitRaw === 'pct') inlineUnit = 'pct';
  else if (unitRaw === 'mm') inlineUnit = 'mm';
  else if (unitRaw === 'in' || unitRaw === 'inch' || unitRaw === 'inches') inlineUnit = 'in';
  else if (unitRaw === 'm' || unitRaw === 'meters' || unitRaw === 'meter') inlineUnit = 'm';
  else if (unitRaw === 'ft' || unitRaw === 'feet' || unitRaw === 'foot') inlineUnit = 'ft';
  else if (unitRaw === 'deg' || unitRaw === '°') inlineUnit = 'deg';
  else {
    return { value: null, inlineUnit: null, invalid: true };
  }

  return { value: num, inlineUnit, invalid: false };
}

/**
 * Infers unit solely from explicit header tokens or clear value bounds.
 * Returns 'unknown' when genuinely ambiguous rather than guessing.
 */
export function detectUnitFromHeader(header: string, variable: EnvVariableKey | null): EnvUnit {
  const h = header.toLowerCase();
  if (variable === 'timestamp') return 'iso_timestamp';
  if (variable === 'latitude' || variable === 'longitude') return 'decimal_deg';
  if (variable === 'gridX' || variable === 'gridY') return 'grid_index';
  if (variable === 'landCover') return 'category';

  if (variable === 'temperature') {
    if (/(^|[_\s(])(f|degf|fahrenheit|°f)([_\s)]|$)/.test(h)) return 'F';
    if (/(^|[_\s(])(k|kelvin)([_\s)]|$)/.test(h)) return 'K';
    if (/(^|[_\s(])(c|degc|celsius|°c)([_\s)]|$)/.test(h)) return 'C';
    return 'unknown';
  }
  if (variable === 'windSpeed') {
    if (/(m\/s|m_s|mps|ms)([_\s)]|$)/.test(h)) return 'ms';
    if (/(mph|mi\/h|mi_h)([_\s)]|$)/.test(h)) return 'mph';
    if (/(km\/h|km_h|kmh|kph)([_\s)]|$)/.test(h)) return 'kmh';
    return 'unknown';
  }
  if (variable === 'windDirection') {
    if (/(deg|°|bearing|az|dir)/.test(h)) return 'deg';
    return 'deg';
  }
  if (variable === 'precipitation') {
    if (/(^|[_\s(])(in|inch|inches)([_\s)]|$)/.test(h)) return 'in';
    if (/(^|[_\s(])(mm|millimet)([_\s)]|$)/.test(h)) return 'mm';
    return 'unknown';
  }
  if (variable === 'humidity' || variable === 'vegetationMoisture') {
    if (/(frac|fraction|ratio|norm|0_1)/.test(h)) return 'fraction';
    if (/(pct|percent|%)/.test(h)) return 'pct';
    return 'unknown';
  }
  if (variable === 'elevation') {
    if (/(^|[_\s(])(ft|feet|foot)([_\s)]|$)/.test(h)) return 'ft';
    if (/(^|[_\s(])(m|meter|meters|metre)([_\s)]|$)/.test(h)) return 'm';
    return 'unknown';
  }
  if (variable === 'slope') {
    if (/(factor|mult|ratio)/.test(h)) return 'ratio';
    if (/(deg|°|angle)/.test(h)) return 'deg';
    return 'unknown';
  }
  if (variable === 'forestDensity') {
    if (/(pct|percent|%)/.test(h)) return 'pct';
    if (/(frac|fraction)/.test(h)) return 'fraction';
    if (/(mult|factor|ratio|density|index)/.test(h)) return 'ratio';
    return 'unknown';
  }
  if (variable === 'fuelLoad') {
    if (/(pct|percent|%)/.test(h)) return 'pct';
    return 'fraction';
  }
  return 'unknown';
}

export function normalizeWindDirectionDeg(rawDeg: number): {
  value: number;
  normalized: boolean;
  note?: string;
} {
  if (!Number.isFinite(rawDeg)) {
    throw new RangeError(`Invalid wind direction: ${String(rawDeg)}`);
  }
  let deg = rawDeg % 360;
  if (deg < 0) deg += 360;
  const clamped = Math.min(ENV_PARAM_BOUNDS.windDirectionDeg.max, deg);
  const changed = Math.abs(clamped - rawDeg) > 1e-6;
  return {
    value: clamped,
    normalized: changed,
    ...(changed ? { note: `Normalized ${rawDeg}° → ${clamped}° to match simulation range [0, 355]°.` } : {}),
  };
}

/**
 * Converts a slope angle (degrees) into the dimensionless CA terrainSlopeFactor multiplier.
 * Transparent heuristic anchored at 1.0× around a moderate 15° slope and clamped to [0, 2.5].
 */
export function deriveSlopeFactorFromDegrees(slopeDeg: number): number {
  const factor = 0.65 + (Math.max(0, slopeDeg) / 45) * 1.45;
  return Math.max(
    ENV_PARAM_BOUNDS.terrainSlopeFactor.min,
    Math.min(ENV_PARAM_BOUNDS.terrainSlopeFactor.max, Math.round(factor * 100) / 100)
  );
}
