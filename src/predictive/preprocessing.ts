import {
  ENGINEERED_FEATURE_NAMES,
  FEATURE_META,
  RISK_CLASSES,
  type DatasetClassification,
  type DatasetIssue,
  type DatasetQualityReport,
  type FeatureName,
  type FeatureNormalizationStat,
  type FeatureVector,
  type MissingValueStrategy,
  type PreparedRecord,
  type PreprocessedDataset,
  type RiskClass,
} from './types.ts';

/**
 * Maps common column header aliases in CSV/JSON files to canonical feature names.
 */
const HEADER_ALIASES: Record<string, FeatureName | 'risk_class' | 'x' | 'y'> = {
  temperature: 'temperatureC',
  temperaturec: 'temperatureC',
  temp: 'temperatureC',
  temp_c: 'temperatureC',
  temperature_c: 'temperatureC',
  humidity: 'humidityPct',
  humiditypct: 'humidityPct',
  relative_humidity: 'humidityPct',
  rh: 'humidityPct',
  wind_speed: 'windSpeedKmh',
  windspeed: 'windSpeedKmh',
  windspeedkmh: 'windSpeedKmh',
  wind_speed_kmh: 'windSpeedKmh',
  wind_direction_alignment: 'windDirectionAlignment',
  winddirectionalignment: 'windDirectionAlignment',
  wind_alignment: 'windDirectionAlignment',
  wind_direction: 'windDirectionAlignment',
  winddirectiondeg: 'windDirectionAlignment',
  wind_dir: 'windDirectionAlignment',
  vegetation_density: 'vegetationDensity',
  vegetationdensity: 'vegetationDensity',
  fuel_density: 'vegetationDensity',
  veg_density: 'vegetationDensity',
  vegetation_moisture: 'vegetationMoisturePct',
  vegetationmoisturepct: 'vegetationMoisturePct',
  fuel_moisture: 'vegetationMoisturePct',
  veg_moisture: 'vegetationMoisturePct',
  elevation: 'elevationM',
  elevationm: 'elevationM',
  terrain_elevation: 'elevationM',
  slope: 'slopeDeg',
  slopedeg: 'slopeDeg',
  terrain_slope: 'slopeDeg',
  distance_to_fire: 'distanceToFireM',
  distancetofirem: 'distanceToFireM',
  distance_from_fire: 'distanceToFireM',
  fire_distance_m: 'distanceToFireM',
  neighbor_burning_count: 'neighborBurningCount',
  neighborburningcount: 'neighborBurningCount',
  neighbourburningcount: 'neighborBurningCount',
  neighbour_burning_cells: 'neighborBurningCount',
  neighbor_burning_cells: 'neighborBurningCount',
  burning_neighbors: 'neighborBurningCount',
  neighbouring_burning: 'neighborBurningCount',
  historical_fire_occurrence: 'historicalFireOccurrence',
  historicalfireoccurrence: 'historicalFireOccurrence',
  historical_occurrence: 'historicalFireOccurrence',
  historical_fire: 'historicalFireOccurrence',
  history: 'historicalFireOccurrence',
  risk_class: 'risk_class',
  riskclass: 'risk_class',
  risk: 'risk_class',
  label: 'risk_class',
  class: 'risk_class',
  target: 'risk_class',
  x: 'x',
  col: 'x',
  grid_x: 'x',
  y: 'y',
  row: 'y',
  grid_y: 'y',
};

function normalizeHeader(raw: string): string {
  return raw.trim().toLowerCase().replace(/[\s\-()/%]+/g, '_').replace(/^_+|_+$/g, '');
}

function parseRiskLabel(raw: unknown): RiskClass | null {
  if (raw === null || raw === undefined) return null;
  const s = String(raw).trim().toUpperCase();
  if (!s) return null;
  if (s === 'LOW' || s === '0') return 'LOW';
  if (s === 'MODERATE' || s === 'MEDIUM' || s === 'MOD' || s === '1') return 'MODERATE';
  if (s === 'HIGH' || s === '2') return 'HIGH';
  if (s === 'CRITICAL' || s === 'EXTREME' || s === 'SEVERE' || s === '3') return 'CRITICAL';
  return null;
}

/**
 * RFC-4180 compliant CSV parser handling quoted values, escaped quotes, and CRLF/LF.
 */
export function parseCSVText(text: string): { headers: string[]; rows: Record<string, string>[] } {
  const clean = text.replace(/^\uFEFF/, '');
  const matrix: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let inQuotes = false;

  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    const next = clean[i + 1];
    if (inQuotes) {
      if (ch === '"' && next === '"') {
        cell += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(cell.trim());
      cell = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && next === '\n') i++;
      row.push(cell.trim());
      cell = '';
      if (row.some((v) => v.length > 0)) matrix.push(row);
      row = [];
    } else {
      cell += ch;
    }
  }
  row.push(cell.trim());
  if (row.some((v) => v.length > 0)) matrix.push(row);

  if (matrix.length === 0) return { headers: [], rows: [] };
  const headers = matrix[0];
  const rows = matrix.slice(1).map((vals) => {
    const obj: Record<string, string> = {};
    headers.forEach((h, idx) => {
      obj[h] = vals[idx] ?? '';
    });
    return obj;
  });
  return { headers, rows };
}

export function parseRawDataset(
  content: string,
  format: 'csv' | 'json'
): Record<string, unknown>[] {
  if (format === 'csv') {
    const { rows } = parseCSVText(content);
    return rows;
  }

  const parsed = JSON.parse(content) as unknown;
  if (Array.isArray(parsed)) {
    return parsed.filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object');
  }
  if (parsed && typeof parsed === 'object') {
    const wrapped = (parsed as { records?: unknown; data?: unknown; rows?: unknown });
    const candidate = wrapped.records ?? wrapped.data ?? wrapped.rows;
    if (Array.isArray(candidate)) {
      return candidate.filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object');
    }
  }
  throw new Error('JSON dataset must be an array of row objects or an object containing a "records" / "data" array.');
}

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  const next = sorted[base + 1];
  return next !== undefined ? sorted[base] + rest * (next - sorted[base]) : sorted[base];
}

function round(v: number, digits = 3): number {
  const m = 10 ** digits;
  return Math.round(v * m) / m;
}

/**
 * Computes per-feature preprocessing statistics (mean, std, median, min, max, q1, q3,
 * missingCount, outlierCount) strictly from the supplied array of raw feature records.
 * Used on the training partition alone to prevent test-set leakage into imputation/scaling.
 */
export function computeFeatureStatsFromRaw(
  rawRecords: ReadonlyArray<Partial<Record<FeatureName, number | null | undefined>>>,
  featureNames: ReadonlyArray<FeatureName> = ENGINEERED_FEATURE_NAMES
): Record<FeatureName, FeatureNormalizationStat> {
  const statsMap = {} as Record<FeatureName, FeatureNormalizationStat>;

  for (const feat of featureNames) {
    const pool: number[] = [];
    let missingCount = 0;

    for (const rec of rawRecords) {
      const v = rec[feat];
      if (typeof v === 'number' && Number.isFinite(v)) {
        pool.push(v);
      } else {
        missingCount++;
      }
    }

    pool.sort((a, b) => a - b);
    const n = pool.length;
    const mean = n > 0 ? pool.reduce((acc, v) => acc + v, 0) / n : 0;
    const variance = n > 1 ? pool.reduce((acc, v) => acc + (v - mean) ** 2, 0) / n : 0;
    const std = Math.sqrt(variance);
    const min = n > 0 ? pool[0] : 0;
    const max = n > 0 ? pool[n - 1] : 0;
    const median = n > 0 ? quantile(pool, 0.5) : 0;
    const q1 = n > 0 ? quantile(pool, 0.25) : 0;
    const q3 = n > 0 ? quantile(pool, 0.75) : 0;

    const iqr = q3 - q1;
    let outlierCount = 0;
    if (iqr > 1e-6) {
      const low = q1 - 1.5 * iqr;
      const high = q3 + 1.5 * iqr;
      for (const v of pool) {
        if (v < low || v > high) outlierCount++;
      }
    }

    statsMap[feat] = {
      feature: feat,
      mean: round(mean, 4),
      std: round(std, 4),
      min: round(min, 4),
      max: round(max, 4),
      median: round(median, 4),
      q1: round(q1, 4),
      q3: round(q3, 4),
      missingCount,
      outlierCount,
    };
  }

  return statsMap;
}

/**
 * Full transparent dataset preprocessing pipeline.
 * Audits every row explicitly — missing values, invalid types, duplicates, and outliers
 * are never silently discarded. Preserves pre-imputation `rawFeatures` so downstream
 * model training computes imputation medians and normalization stats strictly on the
 * training partition (eliminating train/test data leakage).
 */
export function preprocessDataset(options: {
  rawRows: Record<string, unknown>[];
  sourceName: string;
  format: 'csv' | 'json';
  missingValueStrategy?: MissingValueStrategy;
  dataClassification?: 'user_uploaded' | 'synthetic_template_demo' | 'unknown';
}): PreprocessedDataset {
  const missingValueStrategy = options.missingValueStrategy ?? 'impute_median';
  const dataClassification = options.dataClassification ?? 'unknown';
  const allIssues: DatasetIssue[] = [];

  if (options.rawRows.length === 0) {
    throw new Error('Dataset contains zero rows. Upload a CSV or JSON file with at least one header and data record.');
  }

  // Detect column aliases present in rawRows
  const sampleKeys = new Set<string>();
  options.rawRows.slice(0, 25).forEach((r) => Object.keys(r).forEach((k) => sampleKeys.add(k)));
  const keyMap = new Map<string, FeatureName | 'risk_class' | 'x' | 'y'>();
  let hasHistoricalColumn = false;
  let hasCoordinateColumns = false;
  let hasX = false;
  let hasY = false;

  for (const key of sampleKeys) {
    const norm = normalizeHeader(key);
    const mapped = HEADER_ALIASES[norm];
    if (mapped) {
      keyMap.set(key, mapped);
      if (mapped === 'historicalFireOccurrence') hasHistoricalColumn = true;
      if (mapped === 'x') hasX = true;
      if (mapped === 'y') hasY = true;
    }
  }
  hasCoordinateColumns = hasX && hasY;

  // Pass 1: Extract raw typed values per feature to compute medians and IQRs
  const numericPools: Record<FeatureName, number[]> = {
    temperatureC: [],
    humidityPct: [],
    windSpeedKmh: [],
    windDirectionAlignment: [],
    vegetationDensity: [],
    vegetationMoisturePct: [],
    elevationM: [],
    slopeDeg: [],
    distanceToFireM: [],
    neighborBurningCount: [],
    historicalFireOccurrence: [],
  };

  type RawParsedRow = {
    rowIndex: number;
    x?: number;
    y?: number;
    values: Partial<Record<FeatureName, number | null>>;
    label: RiskClass | null;
    issues: DatasetIssue[];
    hasFatalError: boolean;
    hasRepair: boolean;
  };

  const parsedRows: RawParsedRow[] = [];

  options.rawRows.forEach((rawRow, idx0) => {
    const rowIndex = idx0 + 1;
    const rowIssues: DatasetIssue[] = [];
    const values: Partial<Record<FeatureName, number | null>> = {};
    let hasFatalError = false;
    let hasRepair = false;

    const canonicalRaw: Partial<Record<FeatureName | 'risk_class' | 'x' | 'y', unknown>> = {};
    for (const [k, v] of Object.entries(rawRow)) {
      const target = keyMap.get(k);
      if (target) canonicalRaw[target] = v;
    }

    // Parse optional coordinates
    let x: number | undefined;
    let y: number | undefined;
    if (canonicalRaw.x !== undefined && canonicalRaw.x !== '') {
      const nx = Number(canonicalRaw.x);
      if (Number.isFinite(nx) && nx >= 0 && nx < 64) x = Math.round(nx);
    }
    if (canonicalRaw.y !== undefined && canonicalRaw.y !== '') {
      const ny = Number(canonicalRaw.y);
      if (Number.isFinite(ny) && ny >= 0 && ny < 64) y = Math.round(ny);
    }

    // Parse label
    let label: RiskClass | null = null;
    if (canonicalRaw.risk_class === undefined || canonicalRaw.risk_class === null || String(canonicalRaw.risk_class).trim() === '') {
      rowIssues.push({
        rowIndex,
        field: 'risk_class',
        type: 'missing_label',
        severity: 'warning',
        rawValue: '',
        actionTaken: 'Row kept for audit/inference; excluded from supervised training.',
      });
    } else {
      label = parseRiskLabel(canonicalRaw.risk_class);
      if (!label) {
        rowIssues.push({
          rowIndex,
          field: 'risk_class',
          type: 'invalid_label',
          severity: 'error',
          rawValue: String(canonicalRaw.risk_class),
          actionTaken: 'Invalid class label flagged (expected LOW/MODERATE/HIGH/CRITICAL). Row excluded from training.',
        });
        hasFatalError = true;
      }
    }

    // Parse all 11 engineered features
    for (const feat of ENGINEERED_FEATURE_NAMES) {
      const rawVal = canonicalRaw[feat];
      const meta = FEATURE_META[feat];

      // Historical column is optional; default missing column cleanly to 0 without penalizing every row
      if (feat === 'historicalFireOccurrence' && !hasHistoricalColumn) {
        values[feat] = 0;
        continue;
      }

      if (rawVal === undefined || rawVal === null || String(rawVal).trim() === '') {
        values[feat] = null;
        if (missingValueStrategy === 'reject_row') {
          rowIssues.push({
            rowIndex,
            field: feat,
            type: 'missing_value',
            severity: 'error',
            rawValue: '',
            actionTaken: 'Rejected row per missing-value policy.',
          });
          hasFatalError = true;
        } else {
          rowIssues.push({
            rowIndex,
            field: feat,
            type: 'missing_value',
            severity: 'warning',
            rawValue: '',
            actionTaken: 'Queued for median imputation.',
          });
          hasRepair = true;
        }
        continue;
      }

      let num = Number(rawVal);
      if (!Number.isFinite(num)) {
        values[feat] = null;
        rowIssues.push({
          rowIndex,
          field: feat,
          type: 'invalid_type',
          severity: missingValueStrategy === 'reject_row' ? 'error' : 'warning',
          rawValue: String(rawVal),
          actionTaken:
            missingValueStrategy === 'reject_row'
              ? 'Rejected due to non-numeric value.'
              : 'Non-numeric value replaced by column median.',
        });
        if (missingValueStrategy === 'reject_row') hasFatalError = true;
        else hasRepair = true;
        continue;
      }

      // If user supplied wind_direction in degrees (0-360), map it onto [-1, 1] cosine alignment
      if (feat === 'windDirectionAlignment' && (num < -1.001 || num > 1.001) && num >= 0 && num <= 360) {
        num = Math.cos((num * Math.PI) / 180);
      }

      if (num < meta.min || num > meta.max) {
        rowIssues.push({
          rowIndex,
          field: feat,
          type: 'out_of_range',
          severity: 'warning',
          rawValue: String(rawVal),
          actionTaken: `Clamped to physical domain [${meta.min}, ${meta.max}].`,
        });
        num = Math.max(meta.min, Math.min(meta.max, num));
        hasRepair = true;
      }

      values[feat] = num;
      numericPools[feat].push(num);
    }

    parsedRows.push({ rowIndex, x, y, values, label, issues: rowIssues, hasFatalError, hasRepair });
  });

  // Pass 2: Compute column statistics (mean, std, median, Q1, Q3)
  const featureStatsMap = {} as Record<FeatureName, FeatureNormalizationStat>;
  const featureStats: FeatureNormalizationStat[] = [];

  for (const feat of ENGINEERED_FEATURE_NAMES) {
    const pool = numericPools[feat].slice().sort((a, b) => a - b);
    const n = pool.length;
    const mean = n > 0 ? pool.reduce((acc, v) => acc + v, 0) / n : 0;
    const variance = n > 1 ? pool.reduce((acc, v) => acc + (v - mean) ** 2, 0) / n : 0;
    const std = Math.sqrt(variance);
    const min = n > 0 ? pool[0] : 0;
    const max = n > 0 ? pool[n - 1] : 0;
    const median = n > 0 ? quantile(pool, 0.5) : 0;
    const q1 = n > 0 ? quantile(pool, 0.25) : 0;
    const q3 = n > 0 ? quantile(pool, 0.75) : 0;

    const stat: FeatureNormalizationStat = {
      feature: feat,
      mean: round(mean, 4),
      std: round(std, 4),
      min: round(min, 4),
      max: round(max, 4),
      median: round(median, 4),
      q1: round(q1, 4),
      q3: round(q3, 4),
      missingCount: 0,
      outlierCount: 0,
    };
    featureStatsMap[feat] = stat;
    featureStats.push(stat);
  }

  // Pass 3: Impute missing values, detect duplicates & IQR outliers, compute normalized vectors
  const seenSignatures = new Set<string>();
  const classDistribution: Record<RiskClass, number> = {
    LOW: 0,
    MODERATE: 0,
    HIGH: 0,
    CRITICAL: 0,
  };

  let validRows = 0;
  let repairedRows = 0;
  let rejectedRows = 0;
  let duplicateRows = 0;
  let outlierRows = 0;
  let labelledRows = 0;
  let unlabelledRows = 0;

  const records: PreparedRecord[] = parsedRows.map((pr) => {
    const filled = {} as FeatureVector;
    let hasOutlier = false;

    for (const feat of ENGINEERED_FEATURE_NAMES) {
      const stat = featureStatsMap[feat];
      let val = pr.values[feat];
      if (val === null || val === undefined) {
        stat.missingCount++;
        val = stat.median;
      }
      filled[feat] = round(val, 4);

      // IQR outlier check (only when feature has meaningful variance)
      const iqr = stat.q3 - stat.q1;
      if (iqr > 1e-6 && (val < stat.q1 - 1.5 * iqr || val > stat.q3 + 1.5 * iqr)) {
        hasOutlier = true;
        stat.outlierCount++;
        pr.issues.push({
          rowIndex: pr.rowIndex,
          field: feat,
          type: 'outlier',
          severity: 'warning',
          rawValue: String(val),
          actionTaken: 'Flagged as IQR outlier (retained in audit report).',
        });
      }
    }

    if (hasOutlier) outlierRows++;

    // Duplicate detection on rounded feature signature + optional coords
    const sig = [
      pr.x ?? '',
      pr.y ?? '',
      ...ENGINEERED_FEATURE_NAMES.map((f) => filled[f].toFixed(2)),
      pr.label ?? '',
    ].join('|');

    let isDuplicate = false;
    if (seenSignatures.has(sig)) {
      isDuplicate = true;
      duplicateRows++;
      pr.issues.push({
        rowIndex: pr.rowIndex,
        field: 'row',
        type: 'duplicate_row',
        severity: 'warning',
        rawValue: `Duplicate of earlier row`,
        actionTaken: 'Flagged duplicate; excluded from train/test split to prevent leakage.',
      });
    } else {
      seenSignatures.add(sig);
    }

    // Z-score normalization
    const normalizedFeatures = ENGINEERED_FEATURE_NAMES.map((feat) => {
      const s = featureStatsMap[feat];
      return s.std > 1e-6 ? round((filled[feat] - s.mean) / s.std, 4) : 0;
    });

    const status: PreparedRecord['status'] = pr.hasFatalError
      ? 'rejected'
      : pr.hasRepair
        ? 'repaired'
        : 'valid';

    if (status === 'rejected') rejectedRows++;
    else if (status === 'repaired') repairedRows++;
    else validRows++;

    if (pr.label) {
      labelledRows++;
      if (status !== 'rejected' && !isDuplicate) {
        classDistribution[pr.label]++;
      }
    } else {
      unlabelledRows++;
    }

    allIssues.push(...pr.issues);

    return {
      rowIndex: pr.rowIndex,
      x: pr.x,
      y: pr.y,
      rawFeatures: { ...pr.values },
      features: filled,
      normalizedFeatures,
      label: pr.label,
      labelIndex: pr.label ? RISK_CLASSES.indexOf(pr.label) : null,
      status,
      isDuplicate,
      hasOutlier,
      issues: pr.issues,
    };
  });

  const usableLabelled = records.filter(
    (r) => r.status !== 'rejected' && !r.isDuplicate && r.labelIndex !== null
  );
  const distinctClasses = new Set(usableLabelled.map((r) => r.label)).size;

  const readinessNotes: string[] = [];
  let canTrainModel = false;

  if (usableLabelled.length < 20) {
    readinessNotes.push(
      `Need at least 20 unique valid labelled rows to train and evaluate a Random Forest (found ${usableLabelled.length}).`
    );
  } else if (distinctClasses < 2) {
    readinessNotes.push(
      `At least 2 distinct risk classes are required for classification training (found ${distinctClasses}).`
    );
  } else {
    canTrainModel = true;
    readinessNotes.push(
      `Ready to train Random Forest on ${usableLabelled.length} unique labelled rows across ${distinctClasses} classes.`
    );
  }

  if (duplicateRows > 0) {
    readinessNotes.push(`${duplicateRows} duplicate row(s) flagged and excluded from train/test splits.`);
  }
  if (outlierRows > 0) {
    readinessNotes.push(`${outlierRows} row(s) contain IQR outliers (visible in the audit table).`);
  }
  if (!hasHistoricalColumn) {
    readinessNotes.push('No historical fire occurrence column found; defaulted to 0 for model compatibility.');
  }

  const report: DatasetQualityReport = {
    sourceName: options.sourceName,
    format: options.format,
    uploadedAt: new Date().toISOString(),
    dataClassification,
    missingValueStrategy,
    totalRows: options.rawRows.length,
    validRows,
    repairedRows,
    rejectedRows,
    duplicateRows,
    outlierRows,
    labelledRows,
    unlabelledRows,
    hasHistoricalColumn,
    hasCoordinateColumns,
    classDistribution,
    featureStats,
    issuesSample: allIssues.slice(0, 150),
    totalIssuesCount: allIssues.length,
    canTrainModel,
    readinessNotes,
  };

  return { report, records, featureStatsMap };
}

/**
 * Generates a downloadable CSV format template illustrating required headers.
 * Explicitly contains header schema + minimal format examples — NOT real wildfire data.
 */
export function buildCsvSchemaTemplate(): string {
  const header = [
    'x',
    'y',
    ...ENGINEERED_FEATURE_NAMES,
    'risk_class',
  ].join(',');
  const exampleRows = [
    '12,18,18,68,8,-0.4,0.35,45,420,4,2400,0,0.05,LOW',
    '24,26,28,38,18,0.2,0.72,24,680,12,950,0,0.25,MODERATE',
    '22,23,34,22,32,0.75,0.95,15,820,18,320,1,0.55,HIGH',
    '19,22,40,12,48,0.96,1.18,9,940,26,100,4,0.85,CRITICAL',
  ];
  return [header, ...exampleRows].join('\n');
}

/**
 * Resolves honest dataset classification for uploads/pastes without blindly
 * treating every file as real-world data. Built-in schema templates always resolve
 * to `synthetic_template_demo`; otherwise preserves the explicitly declared
 * origin or falls back to `unknown`.
 */
export function resolveUploadDatasetClassification(options: {
  declaredClassification?: DatasetClassification;
  sourceName?: string;
  content?: string;
}): DatasetClassification {
  const nameLower = (options.sourceName ?? '').trim().toLowerCase();
  const trimmed = (options.content ?? '').replace(/^\uFEFF/, '').trim();
  if (
    nameLower.includes('fireline_dataset_schema_template') ||
    (trimmed.length > 0 && trimmed === buildCsvSchemaTemplate().trim())
  ) {
    return 'synthetic_template_demo';
  }
  if (
    options.declaredClassification === 'user_uploaded' ||
    options.declaredClassification === 'synthetic_template_demo' ||
    options.declaredClassification === 'unknown'
  ) {
    return options.declaredClassification;
  }
  return 'unknown';
}
