import { parseCSVText } from '../predictive/preprocessing.ts';
import type {
  EnvCleanedRecord,
  EnvColumnProfile,
  EnvCoverageSummary,
  EnvDatasetFormat,
  EnvDatasetProvenance,
  EnvDatasetQualityReport,
  EnvMissingValuePolicy,
  EnvOriginClassification,
  EnvParsedDataset,
  EnvTransformationLogEntry,
  EnvUnit,
  EnvValidatedDataset,
  EnvValidationIssue,
  EnvVariableKey,
  EnvVariableMappingRule,
} from './types.ts';
import {
  ENV_VARIABLE_META,
  convertUnitValue,
  detectUnitFromHeader,
  normalizeEnvHeader,
  parseLandCoverLabel,
  parseNumericWithOptionalUnit,
} from './units.ts';

let envDatasetSeq = 0;

export function generateEnvDatasetId(sourceName: string): string {
  const slug = sourceName
    .replace(/[^a-zA-Z0-9]+/g, '')
    .toUpperCase()
    .slice(0, 8) || 'DATA';
  return `ENVDS-${Date.now().toString(36).toUpperCase()}-${slug}-${(++envDatasetSeq).toString(36).toUpperCase()}`;
}

const EXACT_HEADER_MAP: Record<string, { key: EnvVariableKey; confidence: 'high' | 'medium' }> = {
  temperature: { key: 'temperature', confidence: 'high' },
  air_temperature: { key: 'temperature', confidence: 'high' },
  air_temp: { key: 'temperature', confidence: 'high' },
  temp_c: { key: 'temperature', confidence: 'high' },
  temperature_c: { key: 'temperature', confidence: 'high' },
  air_temperature_c: { key: 'temperature', confidence: 'high' },
  temp_f: { key: 'temperature', confidence: 'high' },
  temperature_f: { key: 'temperature', confidence: 'high' },
  air_temperature_f: { key: 'temperature', confidence: 'high' },
  temp_k: { key: 'temperature', confidence: 'high' },
  temp: { key: 'temperature', confidence: 'medium' },
  t2m: { key: 'temperature', confidence: 'medium' },

  humidity: { key: 'humidity', confidence: 'high' },
  relative_humidity: { key: 'humidity', confidence: 'high' },
  relative_humidity_pct: { key: 'humidity', confidence: 'high' },
  humidity_pct: { key: 'humidity', confidence: 'high' },
  humiditypct: { key: 'humidity', confidence: 'high' },
  rh: { key: 'humidity', confidence: 'high' },
  rh_pct: { key: 'humidity', confidence: 'high' },
  rh_frac: { key: 'humidity', confidence: 'high' },

  wind_speed: { key: 'windSpeed', confidence: 'high' },
  windspeed: { key: 'windSpeed', confidence: 'high' },
  wind_speed_kmh: { key: 'windSpeed', confidence: 'high' },
  windspeedkmh: { key: 'windSpeed', confidence: 'high' },
  wind_speed_km_h: { key: 'windSpeed', confidence: 'high' },
  wind_speed_ms: { key: 'windSpeed', confidence: 'high' },
  wind_speed_m_s: { key: 'windSpeed', confidence: 'high' },
  wind_speed_mph: { key: 'windSpeed', confidence: 'high' },
  wind_kmh: { key: 'windSpeed', confidence: 'high' },
  wind_ms: { key: 'windSpeed', confidence: 'high' },
  wind_mph: { key: 'windSpeed', confidence: 'high' },

  wind_direction: { key: 'windDirection', confidence: 'high' },
  winddirection: { key: 'windDirection', confidence: 'high' },
  wind_direction_deg: { key: 'windDirection', confidence: 'high' },
  winddirectiondeg: { key: 'windDirection', confidence: 'high' },
  wind_dir: { key: 'windDirection', confidence: 'high' },
  wind_dir_deg: { key: 'windDirection', confidence: 'high' },
  wind_bearing: { key: 'windDirection', confidence: 'high' },

  precipitation: { key: 'precipitation', confidence: 'high' },
  precipitation_mm: { key: 'precipitation', confidence: 'high' },
  precipitation_in: { key: 'precipitation', confidence: 'high' },
  precip: { key: 'precipitation', confidence: 'high' },
  precip_mm: { key: 'precipitation', confidence: 'high' },
  rainfall: { key: 'precipitation', confidence: 'high' },
  rainfall_mm: { key: 'precipitation', confidence: 'high' },
  rain_mm: { key: 'precipitation', confidence: 'high' },
  rain_in: { key: 'precipitation', confidence: 'high' },

  vegetation_moisture: { key: 'vegetationMoisture', confidence: 'high' },
  vegetation_moisture_pct: { key: 'vegetationMoisture', confidence: 'high' },
  vegetationmoisturepct: { key: 'vegetationMoisture', confidence: 'high' },
  fuel_moisture: { key: 'vegetationMoisture', confidence: 'high' },
  fuel_moisture_pct: { key: 'vegetationMoisture', confidence: 'high' },
  fuel_moisture_frac: { key: 'vegetationMoisture', confidence: 'high' },
  veg_moisture: { key: 'vegetationMoisture', confidence: 'high' },
  veg_moisture_pct: { key: 'vegetationMoisture', confidence: 'high' },

  fuel_load: { key: 'fuelLoad', confidence: 'high' },
  fuelload: { key: 'fuelLoad', confidence: 'high' },
  fuel_load_index: { key: 'fuelLoad', confidence: 'high' },
  fuel_index: { key: 'fuelLoad', confidence: 'medium' },

  elevation: { key: 'elevation', confidence: 'high' },
  elevation_m: { key: 'elevation', confidence: 'high' },
  elevationm: { key: 'elevation', confidence: 'high' },
  elevation_ft: { key: 'elevation', confidence: 'high' },
  terrain_elevation: { key: 'elevation', confidence: 'high' },
  dem_m: { key: 'elevation', confidence: 'medium' },

  slope: { key: 'slope', confidence: 'high' },
  slope_deg: { key: 'slope', confidence: 'high' },
  slopedeg: { key: 'slope', confidence: 'high' },
  terrain_slope: { key: 'slope', confidence: 'high' },
  terrain_slope_factor: { key: 'slope', confidence: 'high' },
  slope_factor: { key: 'slope', confidence: 'high' },

  land_cover: { key: 'landCover', confidence: 'high' },
  landcover: { key: 'landCover', confidence: 'high' },
  land_cover_class: { key: 'landCover', confidence: 'high' },
  vegetation: { key: 'landCover', confidence: 'high' },
  vegetation_type: { key: 'landCover', confidence: 'high' },
  biome: { key: 'landCover', confidence: 'high' },
  fuel_type: { key: 'landCover', confidence: 'medium' },

  forest_density: { key: 'forestDensity', confidence: 'high' },
  vegetation_density: { key: 'forestDensity', confidence: 'high' },
  vegetationdensity: { key: 'forestDensity', confidence: 'high' },
  canopy_density: { key: 'forestDensity', confidence: 'high' },
  canopy_cover: { key: 'forestDensity', confidence: 'medium' },
  veg_density: { key: 'forestDensity', confidence: 'high' },

  timestamp: { key: 'timestamp', confidence: 'high' },
  observed_at: { key: 'timestamp', confidence: 'high' },
  recorded_at: { key: 'timestamp', confidence: 'high' },
  datetime: { key: 'timestamp', confidence: 'high' },
  date_time: { key: 'timestamp', confidence: 'high' },
  date: { key: 'timestamp', confidence: 'high' },
  time: { key: 'timestamp', confidence: 'medium' },

  latitude: { key: 'latitude', confidence: 'high' },
  lat: { key: 'latitude', confidence: 'high' },
  longitude: { key: 'longitude', confidence: 'high' },
  lon: { key: 'longitude', confidence: 'high' },
  lng: { key: 'longitude', confidence: 'high' },

  grid_x: { key: 'gridX', confidence: 'high' },
  x: { key: 'gridX', confidence: 'high' },
  col: { key: 'gridX', confidence: 'medium' },
  grid_y: { key: 'gridY', confidence: 'high' },
  y: { key: 'gridY', confidence: 'high' },
  row: { key: 'gridY', confidence: 'medium' },
};

function parseTimestampStrict(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;
  // Require at least a 4-digit year pattern to avoid JS Date parsing random numbers like "12"
  if (!/\d{4}/.test(trimmed)) return null;
  const ms = Date.parse(trimmed);
  if (!Number.isFinite(ms)) return null;
  const d = new Date(ms);
  const year = d.getUTCFullYear();
  if (year < 1900 || year > 2100) return null;
  return d.toISOString();
}

function flattenJsonRecord(obj: Record<string, unknown>, prefix = ''): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [key, val] of Object.entries(obj)) {
    const fullKey = prefix ? `${prefix}_${key}` : key;
    if (val === null || val === undefined) {
      out[fullKey] = '';
    } else if (typeof val === 'object' && !Array.isArray(val)) {
      const nested = flattenJsonRecord(val as Record<string, unknown>, fullKey);
      Object.assign(out, nested);
    } else if (Array.isArray(val)) {
      out[fullKey] = JSON.stringify(val);
    } else {
      out[fullKey] = String(val);
    }
  }
  return out;
}

/**
 * Parses CSV or JSON environmental observation content without losing raw strings
 * or silently coercing ambiguous/invalid entries. Reuses `parseCSVText` for RFC-4180 CSV.
 */
export function parseEnvDataset(options: {
  content: string;
  format?: EnvDatasetFormat;
  sourceName: string;
  datasetId?: string;
  importedAtIso?: string;
}): EnvParsedDataset {
  const trimmed = options.content.replace(/^\uFEFF/, '').trim();
  if (!trimmed) {
    throw new Error('Dataset content is empty. Provide a valid CSV or JSON observation dataset.');
  }

  const format: EnvDatasetFormat =
    options.format ?? (trimmed.startsWith('{') || trimmed.startsWith('[') ? 'json' : 'csv');

  let headers: string[] = [];
  let rawRows: Record<string, string>[] = [];

  if (format === 'csv') {
    const parsed = parseCSVText(trimmed);
    headers = parsed.headers;
    rawRows = parsed.rows;
  } else {
    let parsedJson: unknown;
    try {
      parsedJson = JSON.parse(trimmed);
    } catch (err) {
      throw new Error(
        `Invalid JSON syntax: ${err instanceof Error ? err.message : 'Unable to parse JSON'}`
      );
    }

    let items: unknown[] = [];
    if (Array.isArray(parsedJson)) {
      items = parsedJson;
    } else if (parsedJson && typeof parsedJson === 'object') {
      const obj = parsedJson as Record<string, unknown>;
      const listCandidate = obj.records ?? obj.observations ?? obj.data ?? obj.rows;
      if (Array.isArray(listCandidate)) {
        items = listCandidate;
      } else {
        // Single structured environmental observation object
        items = [obj];
      }
    } else {
      throw new Error(
        'JSON environmental dataset must be an observation object, an array of objects, or contain a "records" / "observations" / "data" array.'
      );
    }

    const headerSet = new Set<string>();
    const normalizedItems: Record<string, string>[] = [];
    for (const item of items) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) continue;
      const flat = flattenJsonRecord(item as Record<string, unknown>);
      Object.keys(flat).forEach((k) => headerSet.add(k));
      normalizedItems.push(flat);
    }
    headers = Array.from(headerSet);
    rawRows = normalizedItems.map((row) => {
      const full: Record<string, string> = {};
      for (const h of headers) full[h] = row[h] ?? '';
      return full;
    });
  }

  if (headers.length === 0 || rawRows.length === 0) {
    throw new Error('Dataset must contain at least one column header and one observation record.');
  }

  const profiles = profileColumns(headers, rawRows);
  const suggestedMappings = buildSuggestedMappings(profiles);

  return {
    datasetId: options.datasetId ?? generateEnvDatasetId(options.sourceName),
    sourceName: options.sourceName.trim() || `env_dataset.${format}`,
    format,
    headers,
    rawRows,
    rawContent: options.content,
    profiles,
    suggestedMappings,
    importedAtIso: options.importedAtIso ?? new Date().toISOString(),
  };
}

function profileColumns(headers: string[], rawRows: Record<string, string>[]): EnvColumnProfile[] {
  const total = rawRows.length;
  return headers.map((column) => {
    let missingCount = 0;
    let numericCount = 0;
    let tsCount = 0;
    let nonEmptyCount = 0;
    const inlineUnits = new Set<EnvUnit>();
    const distinct = new Set<string>();
    const sampleValues: string[] = [];
    const numSamples: number[] = [];

    for (const row of rawRows) {
      const val = (row[column] ?? '').trim();
      const parsedNum = parseNumericWithOptionalUnit(val);
      if (val === '' || (parsedNum.value === null && !parsedNum.invalid)) {
        missingCount++;
        continue;
      }
      nonEmptyCount++;
      distinct.add(val);
      if (sampleValues.length < 4 && !sampleValues.includes(val)) {
        sampleValues.push(val);
      }
      if (parsedNum.value !== null) {
        numericCount++;
        numSamples.push(parsedNum.value);
        if (parsedNum.inlineUnit) inlineUnits.add(parsedNum.inlineUnit);
      } else if (parseTimestampStrict(val) !== null) {
        tsCount++;
      }
    }

    let detectedType: EnvColumnProfile['detectedType'] = 'empty';
    if (nonEmptyCount === 0) detectedType = 'empty';
    else if (numericCount === nonEmptyCount) detectedType = 'numeric';
    else if (tsCount === nonEmptyCount) detectedType = 'timestamp';
    else if (numericCount === 0 && tsCount === 0) detectedType = 'string';
    else detectedType = 'mixed';

    const norm = normalizeEnvHeader(column);
    const match = EXACT_HEADER_MAP[norm] ?? null;
    const suggestedVariable = match?.key ?? null;
    const confidence: EnvColumnProfile['confidence'] = match?.confidence ?? 'none';

    let detectedUnit = detectUnitFromHeader(column, suggestedVariable);
    if (inlineUnits.size === 1 && detectedUnit === 'unknown') {
      detectedUnit = Array.from(inlineUnits)[0];
    }

    // Detect mixed fractional vs percentage heuristics inside humidity / moisture columns
    let unitInconsistent = inlineUnits.size > 1;
    if (
      (suggestedVariable === 'humidity' || suggestedVariable === 'vegetationMoisture') &&
      numSamples.length >= 2 &&
      detectedUnit === 'unknown'
    ) {
      const hasFractionsOnly = numSamples.some((v) => v > 0 && v < 1);
      const hasLargePct = numSamples.some((v) => v > 5);
      if (hasFractionsOnly && hasLargePct) {
        unitInconsistent = true;
      } else if (numSamples.every((v) => v >= 0 && v <= 1)) {
        detectedUnit = 'fraction';
      } else {
        detectedUnit = 'pct';
      }
    }

    const requiresManualMapping =
      !suggestedVariable ||
      confidence !== 'high' ||
      unitInconsistent ||
      (suggestedVariable !== 'landCover' &&
        suggestedVariable !== 'timestamp' &&
        detectedUnit === 'unknown');

    let mappingNote = 'Ready';
    if (!suggestedVariable) {
      mappingNote = 'Unknown column name — select a target variable manually or leave unmapped.';
    } else if (unitInconsistent) {
      mappingNote = 'Mixed units detected in values — verify source unit carefully.';
    } else if (detectedUnit === 'unknown' && suggestedVariable !== 'landCover') {
      mappingNote = 'Unit could not be confirmed from header — confirm unit explicitly.';
    } else if (confidence === 'medium') {
      mappingNote = 'Ambiguous column alias — review mapping before running simulation.';
    }

    return {
      column,
      nonEmptyCount,
      missingCount,
      missingPct: total > 0 ? Math.round((missingCount / total) * 1000) / 10 : 0,
      numericCount,
      distinctCount: distinct.size,
      sampleValues,
      detectedType,
      detectedUnit,
      unitInconsistent,
      suggestedVariable,
      confidence,
      requiresManualMapping,
      mappingNote,
    };
  });
}

function buildSuggestedMappings(profiles: EnvColumnProfile[]): EnvVariableMappingRule[] {
  const claimedTargets = new Set<EnvVariableKey>();
  const rules: EnvVariableMappingRule[] = [];

  // Auto-enable ONLY unambiguous, high-confidence matches with non-conflicting units
  for (const p of profiles) {
    if (!p.suggestedVariable || claimedTargets.has(p.suggestedVariable)) continue;
    const meta = ENV_VARIABLE_META[p.suggestedVariable];
    const unit: EnvUnit =
      p.detectedUnit !== 'unknown' ? p.detectedUnit : meta.canonicalUnit;
    const canAutoEnable =
      p.confidence === 'high' &&
      !p.unitInconsistent &&
      (p.detectedUnit !== 'unknown' ||
        p.suggestedVariable === 'landCover' ||
        p.suggestedVariable === 'timestamp' ||
        p.suggestedVariable === 'latitude' ||
        p.suggestedVariable === 'longitude' ||
        p.suggestedVariable === 'gridX' ||
        p.suggestedVariable === 'gridY');

    if (canAutoEnable) {
      claimedTargets.add(p.suggestedVariable);
      rules.push({
        sourceColumn: p.column,
        targetVariable: p.suggestedVariable,
        sourceUnit: unit,
        enabled: true,
      });
    }
  }
  return rules;
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1] + sorted[mid]) / 2
    : sorted[mid];
}

/**
 * Full transparent Stage F3 validation & quality-report pipeline.
 * Never silently discards invalid, duplicate, out-of-range, or ambiguous rows.
 */
export function validateAndCleanEnvDataset(options: {
  parsed: EnvParsedDataset;
  mappings: EnvVariableMappingRule[];
  missingValuePolicy?: EnvMissingValuePolicy;
  originClassification?: Exclude<EnvOriginClassification, 'missing'>;
  sourceDescription?: string;
}): EnvValidatedDataset {
  const { parsed, mappings } = options;
  const missingValuePolicy = options.missingValuePolicy ?? 'flag_only';
  const originClassification = options.originClassification ?? 'unknown';
  const enabledMappings = mappings.filter((m) => m.enabled);
  const validationWarnings: EnvValidationIssue[] = [];
  const transformations: EnvTransformationLogEntry[] = [];

  const originalUnits: Record<string, EnvUnit> = {};
  const detectedUnits: Record<string, EnvUnit> = {};
  const missingValuePctByColumn: Record<string, number> = {};

  for (const p of parsed.profiles) {
    detectedUnits[p.column] = p.detectedUnit;
    missingValuePctByColumn[p.column] = p.missingPct;
  }
  for (const m of enabledMappings) {
    originalUnits[m.sourceColumn] = m.sourceUnit;
  }

  const fieldsRequiringManualMapping = parsed.profiles
    .filter((p) => {
      const explicitRule = enabledMappings.find((m) => m.sourceColumn === p.column);
      if (explicitRule) return false;
      return p.requiresManualMapping;
    })
    .map((p) => p.column);

  // Flag inline unit inconsistencies discovered at profile stage
  for (const p of parsed.profiles) {
    if (p.unitInconsistent) {
      validationWarnings.push({
        rowIndex: 0,
        column: p.column,
        type: 'inconsistent_unit',
        severity: 'warning',
        rawValue: p.sampleValues.join(', '),
        message: `Column "${p.column}" contains mixed unit indicators or mixed fractional/percentage scales.`,
        actionTaken: 'Flagged for explicit user unit verification; no silent coercion performed.',
      });
    }
  }

  type DraftRow = EnvCleanedRecord & { hasFatal: boolean; hasRepair: boolean };
  const draftRows: DraftRow[] = [];
  const numericPools: Record<string, number[]> = {};
  const conversionLogged = new Set<string>();
  const clampCountByField: Record<string, { count: number; exampleBefore: string; exampleAfter: string }> = {};

  for (let i = 0; i < parsed.rawRows.length; i++) {
    const rowIndex = i + 1;
    const rawValues = parsed.rawRows[i];
    const rowIssues: EnvValidationIssue[] = [];
    const values: EnvCleanedRecord['values'] = {};
    const imputedFields: string[] = [];
    const clampedFields: string[] = [];
    let timestampIso: string | null = null;
    let latitude: number | null = null;
    let longitude: number | null = null;
    let gridX: number | null = null;
    let gridY: number | null = null;
    let landCover: EnvCleanedRecord['landCover'] = null;
    let hasFatal = false;
    let hasRepair = false;

    for (const rule of enabledMappings) {
      const rawCell = (rawValues[rule.sourceColumn] ?? '').trim();
      const target = rule.targetVariable;
      const meta = ENV_VARIABLE_META[target];

      if (target === 'timestamp') {
        if (!rawCell) {
          rowIssues.push({
            rowIndex,
            column: rule.sourceColumn,
            type: 'missing_value',
            severity: 'warning',
            rawValue: '',
            message: 'Missing timestamp value.',
            actionTaken: 'Retained as null timestamp.',
          });
          continue;
        }
        const parsedTs = parseTimestampStrict(rawCell);
        if (!parsedTs) {
          rowIssues.push({
            rowIndex,
            column: rule.sourceColumn,
            type: 'invalid_timestamp',
            severity: 'warning',
            rawValue: rawCell,
            message: `Invalid timestamp "${rawCell}".`,
            actionTaken: 'Retained row with null timestamp; excluded from temporal ordering.',
          });
          hasFatal = true;
        } else {
          timestampIso = parsedTs;
        }
        continue;
      }

      if (target === 'landCover') {
        if (!rawCell) {
          rowIssues.push({
            rowIndex,
            column: rule.sourceColumn,
            type: 'missing_value',
            severity: 'warning',
            rawValue: '',
            message: 'Missing land-cover label.',
            actionTaken: 'Retained as null.',
          });
          continue;
        }
        const canonical = parseLandCoverLabel(rawCell);
        if (!canonical) {
          rowIssues.push({
            rowIndex,
            column: rule.sourceColumn,
            type: 'inconsistent_category',
            severity: 'warning',
            rawValue: rawCell,
            message: `Unrecognized land-cover label "${rawCell}".`,
            actionTaken: 'Kept unrecognized label unmapped (not silently substituted).',
          });
          hasFatal = true;
        } else {
          landCover = canonical;
          if (rawCell.toLowerCase() !== canonical) {
            hasRepair = true;
            const logKey = `cat:${rule.sourceColumn}`;
            if (!conversionLogged.has(logKey)) {
              conversionLogged.add(logKey);
              transformations.push({
                stage: 'unit_conversion',
                field: 'landCover',
                sourceColumn: rule.sourceColumn,
                description: `Canonicalized categorical land-cover labels to VegetationType.`,
                affectedCount: 1,
                exampleBefore: rawCell,
                exampleAfter: canonical,
              });
            } else {
              const existing = transformations.find(
                (t) => t.sourceColumn === rule.sourceColumn && t.field === 'landCover'
              );
              if (existing) existing.affectedCount++;
            }
          }
        }
        continue;
      }

      const parsedNum = parseNumericWithOptionalUnit(rawCell);
      if (parsedNum.invalid) {
        rowIssues.push({
          rowIndex,
          column: rule.sourceColumn,
          type: 'invalid_numeric',
          severity: 'error',
          rawValue: rawCell,
          message: `Invalid numeric value "${rawCell}" for ${meta.label}.`,
          actionTaken:
            missingValuePolicy === 'impute_median'
              ? 'Flagged and queued for explicit median imputation.'
              : 'Retained as null (invalid).',
        });
        hasFatal = true;
        continue;
      }

      if (parsedNum.value === null) {
        rowIssues.push({
          rowIndex,
          column: rule.sourceColumn,
          type: 'missing_value',
          severity: missingValuePolicy === 'impute_median' ? 'warning' : 'info',
          rawValue: rawCell,
          message: `Missing value for ${meta.label}.`,
          actionTaken:
            missingValuePolicy === 'impute_median'
              ? 'Queued for explicit median imputation (marked estimated_imputed).'
              : 'Retained as missing (flag_only policy).',
        });
        if (target !== 'latitude' && target !== 'longitude' && target !== 'gridX' && target !== 'gridY') {
          values[target] = null;
        }
        continue;
      }

      const effectiveFromUnit: EnvUnit = parsedNum.inlineUnit ?? rule.sourceUnit;
      if (parsedNum.inlineUnit && rule.sourceUnit !== 'unknown' && parsedNum.inlineUnit !== rule.sourceUnit) {
        rowIssues.push({
          rowIndex,
          column: rule.sourceColumn,
          type: 'inconsistent_unit',
          severity: 'warning',
          rawValue: rawCell,
          message: `Inline unit "${parsedNum.inlineUnit}" differs from selected column unit "${rule.sourceUnit}".`,
          actionTaken: `Converted using inline unit "${parsedNum.inlineUnit}".`,
        });
        hasRepair = true;
      }

      let canonicalVal = parsedNum.value;
      const targetUnit =
        target === 'slope' && effectiveFromUnit === 'ratio' ? 'ratio' : meta.canonicalUnit;

      try {
        const conv = convertUnitValue(parsedNum.value, effectiveFromUnit, targetUnit);
        canonicalVal = conv.value;
        if (conv.converted) {
          hasRepair = true;
          const logKey = `unit:${rule.sourceColumn}:${effectiveFromUnit}->${targetUnit}`;
          if (!conversionLogged.has(logKey)) {
            conversionLogged.add(logKey);
            transformations.push({
              stage: 'unit_conversion',
              field: target,
              sourceColumn: rule.sourceColumn,
              description: `Converted ${meta.label} using ${conv.formulaNote}.`,
              affectedCount: 1,
              exampleBefore: `${parsedNum.value} ${effectiveFromUnit}`,
              exampleAfter: `${Math.round(canonicalVal * 100) / 100} ${targetUnit}`,
            });
          } else {
            const existing = transformations.find(
              (t) => t.stage === 'unit_conversion' && t.sourceColumn === rule.sourceColumn && t.field === target
            );
            if (existing) existing.affectedCount++;
          }
        }
      } catch (err) {
        rowIssues.push({
          rowIndex,
          column: rule.sourceColumn,
          type: 'inconsistent_unit',
          severity: 'error',
          rawValue: rawCell,
          message: err instanceof Error ? err.message : 'Incompatible unit conversion.',
          actionTaken: 'Retained row as invalid; value not applied.',
        });
        hasFatal = true;
        continue;
      }

      // Coordinates validation
      if (target === 'latitude') {
        if (canonicalVal < -90 || canonicalVal > 90) {
          rowIssues.push({
            rowIndex,
            column: rule.sourceColumn,
            type: 'malformed_coordinate',
            severity: 'error',
            rawValue: rawCell,
            message: `Latitude ${canonicalVal} is outside [-90, 90].`,
            actionTaken: 'Coordinate rejected (retained as null).',
          });
          hasFatal = true;
        } else {
          latitude = Math.round(canonicalVal * 1e6) / 1e6;
        }
        continue;
      }
      if (target === 'longitude') {
        if (canonicalVal < -180 || canonicalVal > 180) {
          rowIssues.push({
            rowIndex,
            column: rule.sourceColumn,
            type: 'malformed_coordinate',
            severity: 'error',
            rawValue: rawCell,
            message: `Longitude ${canonicalVal} is outside [-180, 180].`,
            actionTaken: 'Coordinate rejected (retained as null).',
          });
          hasFatal = true;
        } else {
          longitude = Math.round(canonicalVal * 1e6) / 1e6;
        }
        continue;
      }
      if (target === 'gridX') {
        if (canonicalVal < 0 || canonicalVal > 63) {
          rowIssues.push({
            rowIndex,
            column: rule.sourceColumn,
            type: 'malformed_coordinate',
            severity: 'error',
            rawValue: rawCell,
            message: `Grid X ${canonicalVal} is outside [0, 63].`,
            actionTaken: 'Grid coordinate rejected (retained as null).',
          });
          hasFatal = true;
        } else {
          gridX = Math.round(canonicalVal);
        }
        continue;
      }
      if (target === 'gridY') {
        if (canonicalVal < 0 || canonicalVal > 63) {
          rowIssues.push({
            rowIndex,
            column: rule.sourceColumn,
            type: 'malformed_coordinate',
            severity: 'error',
            rawValue: rawCell,
            message: `Grid Y ${canonicalVal} is outside [0, 63].`,
            actionTaken: 'Grid coordinate rejected (retained as null).',
          });
          hasFatal = true;
        } else {
          gridY = Math.round(canonicalVal);
        }
        continue;
      }

      // Physical impossibility check
      if (
        (meta.physicalMin !== undefined && canonicalVal < meta.physicalMin) ||
        (meta.physicalMax !== undefined && canonicalVal > meta.physicalMax)
      ) {
        rowIssues.push({
          rowIndex,
          column: rule.sourceColumn,
          type: 'impossible_range',
          severity: 'error',
          rawValue: rawCell,
          message: `Physically impossible ${meta.label}: ${canonicalVal.toFixed(2)} ${targetUnit} (expected [${meta.physicalMin}, ${meta.physicalMax}]).`,
          actionTaken: 'Marked invalid; excluded from simulation aggregation unless manually corrected.',
        });
        values[target] = null;
        hasFatal = true;
        continue;
      }

      // Simulation bounds check (suspicious range — kept, flagged, and clamped only during scenario resolution)
      if (
        target !== 'precipitation' &&
        !(target === 'slope' && effectiveFromUnit === 'deg') &&
        target !== 'elevation' &&
        meta.simMin !== undefined &&
        meta.simMax !== undefined &&
        (canonicalVal < meta.simMin || canonicalVal > meta.simMax)
      ) {
        const clamped = Math.max(meta.simMin, Math.min(meta.simMax, canonicalVal));
        rowIssues.push({
          rowIndex,
          column: rule.sourceColumn,
          type: 'suspicious_range',
          severity: 'warning',
          rawValue: rawCell,
          message: `${meta.label} (${canonicalVal.toFixed(2)} ${targetUnit}) lies outside simulation bounds [${meta.simMin}, ${meta.simMax}] ${targetUnit}.`,
          actionTaken: `Retained raw audit value; simulation resolution clamps to [${meta.simMin}, ${meta.simMax}].`,
        });
        clampedFields.push(target);
        hasRepair = true;
        const prev = clampCountByField[target];
        if (!prev) {
          clampCountByField[target] = {
            count: 1,
            exampleBefore: `${canonicalVal.toFixed(2)} ${targetUnit}`,
            exampleAfter: `${clamped.toFixed(2)} ${targetUnit}`,
          };
        } else {
          prev.count++;
        }
      }

      const roundedVal = Math.round(canonicalVal * 1000) / 1000;
      values[target] = roundedVal;
      if (!numericPools[target]) numericPools[target] = [];
      numericPools[target].push(roundedVal);
    }

    draftRows.push({
      rowIndex,
      status: hasFatal ? 'invalid' : hasRepair ? 'repaired' : 'valid',
      isDuplicate: false,
      timestampIso,
      latitude,
      longitude,
      gridX,
      gridY,
      values,
      landCover,
      rawValues,
      imputedFields,
      clampedFields,
      issues: rowIssues,
      hasFatal,
      hasRepair,
    });
  }

  for (const [field, info] of Object.entries(clampCountByField)) {
    transformations.push({
      stage: 'bounds_clamp',
      field,
      description: `Values outside simulation bounds flagged for clamping during scenario execution.`,
      affectedCount: info.count,
      exampleBefore: info.exampleBefore,
      exampleAfter: info.exampleAfter,
    });
  }

  // Optional explicit median imputation (never silent!)
  if (missingValuePolicy === 'impute_median') {
    for (const [field, pool] of Object.entries(numericPools)) {
      if (pool.length === 0) continue;
      const med = Math.round(median(pool) * 1000) / 1000;
      let count = 0;
      for (const row of draftRows) {
        const key = field as keyof EnvCleanedRecord['values'];
        if (row.values[key] === null && enabledMappings.some((m) => m.targetVariable === key)) {
          row.values[key] = med;
          row.imputedFields.push(field);
          if (row.status === 'valid') row.status = 'repaired';
          row.issues.push({
            rowIndex: row.rowIndex,
            column: field,
            type: 'missing_value',
            severity: 'warning',
            rawValue: '',
            message: `Missing/invalid ${field} imputed with column median (${med}).`,
            actionTaken: `Imputed → ${med} (marked estimated_imputed).`,
          });
          count++;
        }
      }
      if (count > 0) {
        transformations.push({
          stage: 'imputation',
          field,
          description: `Replaced ${count} missing/invalid value(s) with observed column median.`,
          affectedCount: count,
          exampleBefore: 'missing / invalid',
          exampleAfter: `${med} (estimated_imputed)`,
        });
      }
    }
  }

  // Duplicate detection on canonical mapped signature (timestamp + coords + numeric values + landCover)
  const seenSignatures = new Set<string>();
  let duplicateCount = 0;
  for (const row of draftRows) {
    const sig = JSON.stringify({
      ts: row.timestampIso,
      lat: row.latitude,
      lon: row.longitude,
      gx: row.gridX,
      gy: row.gridY,
      lc: row.landCover,
      v: row.values,
    });
    if (seenSignatures.has(sig)) {
      row.isDuplicate = true;
      duplicateCount++;
      row.issues.push({
        rowIndex: row.rowIndex,
        column: 'row',
        type: 'duplicate_record',
        severity: 'warning',
        rawValue: `Duplicate of earlier record`,
        message: `Row ${row.rowIndex} duplicates an earlier record with identical timestamp, coordinates, and values.`,
        actionTaken: 'Retained in audit report and flagged duplicate; excluded from scenario aggregation.',
      });
    } else {
      seenSignatures.add(sig);
    }
    validationWarnings.push(...row.issues);
  }

  // Coverage analysis
  const geoRows = draftRows.filter((r) => r.latitude !== null && r.longitude !== null);
  const gridRows = draftRows.filter((r) => r.gridX !== null && r.gridY !== null);
  const uniqueGeo = new Set(geoRows.map((r) => `${r.latitude},${r.longitude}`));
  const uniqueGrid = new Set(gridRows.map((r) => `${r.gridX},${r.gridY}`));
  const tsList = draftRows
    .map((r) => r.timestampIso)
    .filter((t): t is string => t !== null)
    .sort();
  const earliestIso = tsList.length > 0 ? tsList[0] : null;
  const latestIso = tsList.length > 0 ? tsList[tsList.length - 1] : null;
  const spanHours =
    earliestIso && latestIso
      ? Math.round(((Date.parse(latestIso) - Date.parse(earliestIso)) / 3600000) * 100) / 100
      : null;

  const coverage: EnvCoverageSummary = {
    spatial: {
      hasGeoCoordinates: geoRows.length > 0,
      hasGridCoordinates: gridRows.length > 0,
      uniqueGeoPoints: uniqueGeo.size,
      uniqueGridPoints: uniqueGrid.size,
      latMin: geoRows.length > 0 ? Math.min(...geoRows.map((r) => r.latitude!)) : null,
      latMax: geoRows.length > 0 ? Math.max(...geoRows.map((r) => r.latitude!)) : null,
      lonMin: geoRows.length > 0 ? Math.min(...geoRows.map((r) => r.longitude!)) : null,
      lonMax: geoRows.length > 0 ? Math.max(...geoRows.map((r) => r.longitude!)) : null,
      sufficient: uniqueGeo.size >= 2 || uniqueGrid.size >= 2,
    },
    temporal: {
      hasTimestamps: tsList.length > 0,
      validTimestampCount: tsList.length,
      earliestIso,
      latestIso,
      spanHours,
      sufficient: tsList.length >= 2 && (spanHours ?? 0) > 0,
    },
  };

  if (!coverage.spatial.sufficient) {
    validationWarnings.push({
      rowIndex: 0,
      column: 'spatial_coverage',
      type: 'insufficient_spatial_coverage',
      severity: 'info',
      rawValue: `geo=${uniqueGeo.size}, grid=${uniqueGrid.size}`,
      message: 'Dataset provides fewer than 2 distinct spatial locations; parameters will apply uniformly across the 64×64 grid.',
      actionTaken: 'Documented uniform domain application.',
    });
  }
  if (!coverage.temporal.sufficient) {
    validationWarnings.push({
      rowIndex: 0,
      column: 'temporal_coverage',
      type: 'insufficient_temporal_coverage',
      severity: 'info',
      rawValue: `timestamps=${tsList.length}`,
      message: 'Dataset provides fewer than 2 distinct timestamps; scenario runs as a static environmental snapshot.',
      actionTaken: 'Documented static temporal coverage.',
    });
  }

  if (fieldsRequiringManualMapping.length > 0) {
    validationWarnings.push({
      rowIndex: 0,
      column: fieldsRequiringManualMapping.join(', '),
      type: 'ambiguous_field',
      severity: 'info',
      rawValue: fieldsRequiringManualMapping.join(', '),
      message: `${fieldsRequiringManualMapping.length} column(s) were not auto-mapped because names or units were unknown or ambiguous.`,
      actionTaken: 'Awaiting manual user mapping confirmation.',
    });
  }

  const records: EnvCleanedRecord[] = draftRows.map(({ hasFatal: _f, hasRepair: _r, ...rest }) => rest);
  const validRecords = records.filter((r) => r.status === 'valid').length;
  const repairedRecords = records.filter((r) => r.status === 'repaired').length;
  const invalidRecords = records.filter((r) => r.status === 'invalid').length;

  const qualityReport: EnvDatasetQualityReport = {
    datasetId: parsed.datasetId,
    sourceName: parsed.sourceName,
    format: parsed.format,
    generatedAt: new Date().toISOString(),
    totalRecords: records.length,
    validRecords,
    repairedRecords,
    invalidRecords,
    duplicateCount,
    missingValuePctByColumn,
    detectedUnits,
    validationWarnings: validationWarnings.slice(0, 200),
    totalIssuesCount: validationWarnings.length,
    fieldsRequiringManualMapping,
    coverage,
    transformations,
    missingValuePolicy,
  };

  const validationStatus: EnvDatasetProvenance['validationStatus'] =
    invalidRecords > 0
      ? 'has_errors'
      : validationWarnings.some((w) => w.severity === 'warning')
        ? 'valid_with_warnings'
        : 'valid';

  const limitations = [
    'Imported environmental inputs drive the existing heuristic 64×64 cellular automaton — outputs are experimental simulations, not certified real-world wildfire forecasts.',
    originClassification === 'synthetic'
      ? 'Dataset is explicitly classified as synthetic data and must not be represented as real field observation.'
      : originClassification === 'observed'
        ? 'Dataset origin is user-declared as observed; external sensor calibration and QA were not independently verified by THE FIRELINE.'
        : 'Dataset origin is unknown; do not claim values are verified real-world observations.',
  ];
  if (!coverage.spatial.sufficient) {
    limitations.push('Spatially sparse or point observations are applied uniformly across the 40.96 km² grid.');
  }

  const provenance: EnvDatasetProvenance = {
    datasetId: parsed.datasetId,
    originalFilename: parsed.sourceName,
    sourceDescription:
      options.sourceDescription?.trim() ||
      `Imported ${parsed.format.toUpperCase()} dataset (${records.length} record${records.length === 1 ? '' : 's'})`,
    originClassification,
    importedAtIso: parsed.importedAtIso,
    format: parsed.format,
    originalUnits,
    recordTimestampRange: {
      earliestIso,
      latestIso,
    },
    appliedTransformations: transformations,
    validationStatus,
    limitations,
  };

  return {
    datasetId: parsed.datasetId,
    sourceName: parsed.sourceName,
    format: parsed.format,
    records,
    qualityReport,
    provenance,
  };
}
