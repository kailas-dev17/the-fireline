import { convertUnitValue } from '../envData/units.ts';
import { parseCellId, validateWeatherStationCoords } from './cellMapping.ts';
import {
  isMissingCell,
  parseStrictCsv,
  parseStrictFiniteNumber,
  parseStrictInteger,
} from './csvParser.ts';
import {
  BLACKOUT_CELL_METERS,
  BLACKOUT_DATASET_FILES,
  BLACKOUT_DOMAIN_METERS,
  BLACKOUT_MINUTES_PER_STEP,
  EXPECTED_CHECKPOINTS_PER_SCENARIO,
  EXPECTED_FORECAST_HORIZON_1_STEPS,
  EXPECTED_FORECAST_HORIZON_2_STEPS,
  EXPECTED_PRIMARY_SCENARIOS,
  type BlackoutDatasetBundle,
  type BlackoutFileKey,
  type BlackoutFileMetadata,
  type BlackoutFilename,
  type BlackoutIssue,
  type BlackoutQualityReport,
  type BlackoutRawFileMap,
  type CalibrationTruthRecord,
  type CheckpointEligibilityReport,
  type CheckpointRecord,
  type EligibleObservationsResult,
  type EligiblePacketSummary,
  type ScenarioCatalogRecord,
  type SensorSourceRecord,
  type ThermalPacketRecord,
  type WeatherPacketRecord,
} from './types.ts';

export const REQUIRED_HEADERS: Record<BlackoutFileKey, readonly string[]> = {
  sensorSources: ['source_id', 'sensor_type', 'thermal_units', 'description'],
  scenarioCatalog: [
    'scenario_id',
    'split',
    'initial_step',
    'last_truth_step',
    'initial_ignition_cell',
  ],
  checkpoints: [
    'scenario_id',
    'cutoff_step',
    'cutoff_minute',
    'forecast_horizon_steps_1',
    'forecast_horizon_steps_2',
  ],
  thermalPackets: [
    'scenario_id',
    'packet_id',
    'source_id',
    'cell_id',
    'event_step',
    'available_step',
    'thermal_value',
    'thermal_unit',
    'quality_hint',
  ],
  weatherPackets: [
    'scenario_id',
    'packet_id',
    'station_id',
    'event_step',
    'available_step',
    'x_m',
    'y_m',
    'wind_speed',
    'speed_unit',
    'wind_from_deg',
    'temp_c',
    'humidity_pct',
  ],
  calibrationTruth: [
    'scenario_id',
    'cutoff_step',
    'cell_id',
    'burning_now',
    'affected_now',
    'new_affected_3',
    'new_affected_6',
    'burnable',
  ],
};

const WIND_DIRECTION_SENTINELS = new Set([-999, -9999, -99, 999, 9999]);

function normalizeThermalUnitToken(raw: string): 'pct' | 'fraction' | null {
  const token = raw.trim().toLowerCase();
  if (token === 'pct' || token === '%' || token === 'percent' || token === 'percentage') {
    return 'pct';
  }
  if (token === 'fraction' || token === 'frac' || token === 'ratio' || token === '0-1') {
    return 'fraction';
  }
  return null;
}

function normalizeSensorThermalUnitsDecl(raw: string): 'pct' | 'fraction' | 'fraction_or_pct' | null {
  const single = normalizeThermalUnitToken(raw);
  if (single) return single;
  const compact = raw.trim().toLowerCase().replace(/\s+/g, ' ');
  if (
    compact === 'fraction or pct' ||
    compact === 'pct or fraction' ||
    compact === 'fraction/pct' ||
    compact === 'pct/fraction'
  ) {
    return 'fraction_or_pct';
  }
  return null;
}

function normalizeWindSpeedUnitToken(raw: string): 'ms' | 'kmh' | null {
  const token = raw.trim().toLowerCase().replace(/\s+/g, '');
  if (token === 'm/s' || token === 'ms' || token === 'mps' || token === 'm_s') {
    return 'ms';
  }
  if (token === 'km/h' || token === 'kmh' || token === 'kph' || token === 'km_h') {
    return 'kmh';
  }
  return null;
}

/**
 * Normalizes a valid meteorological bearing (degrees FROM) into [0, 360).
 * Explicitly rejects known sentinel values (e.g. -999, 999, -9999) and
 * out-of-range bearings (outside [-360, 720]) so invalid readings are NEVER
 * silently converted into plausible bearings.
 */
export function normalizeBlackoutWindDirection(rawDeg: number): {
  value: number | null;
  isSentinel: boolean;
  isInvalid: boolean;
  reason: string | null;
} {
  if (!Number.isFinite(rawDeg)) {
    return { value: null, isSentinel: false, isInvalid: true, reason: 'Non-finite wind direction.' };
  }
  if (WIND_DIRECTION_SENTINELS.has(rawDeg)) {
    return {
      value: null,
      isSentinel: true,
      isInvalid: true,
      reason: `Sentinel wind direction value (${rawDeg}) flagged as invalid; not normalized.`,
    };
  }
  if (rawDeg < -360 || rawDeg > 720) {
    return {
      value: null,
      isSentinel: false,
      isInvalid: true,
      reason: `Wind direction (${rawDeg}°) outside plausible bearing range [-360, 720].`,
    };
  }
  const mod = ((rawDeg % 360) + 360) % 360;
  // Normalize -0 or floating drift very close to 360 back to 0
  const clean = Math.abs(mod - 360) < 1e-9 || Math.abs(mod) < 1e-9 ? 0 : mod;
  return { value: clean, isSentinel: false, isInvalid: false, reason: null };
}

function parseBinaryFlag(raw: string | undefined): {
  value: number | null;
  missing: boolean;
  invalid: boolean;
} {
  if (isMissingCell(raw)) return { value: null, missing: true, invalid: false };
  const s = raw!.trim().toLowerCase();
  if (s === '0' || s === 'false') return { value: 0, missing: false, invalid: false };
  if (s === '1' || s === 'true') return { value: 1, missing: false, invalid: false };
  return { value: null, missing: false, invalid: true };
}

function pushIssue(issues: BlackoutIssue[], issue: BlackoutIssue): void {
  issues.push(issue);
}

/**
 * Pure, deterministic ingestion and validation pipeline for all six BLACKOUT CSV files.
 * Never discards malformed rows silently, never mutates raw values, and never uses
 * `event_step` as a substitute for `available_step`.
 */
export function ingestBlackoutDataset(
  rawFiles: BlackoutRawFileMap,
  options?: {
    sourceDirectory?: string | null;
    dataOrigin?: 'supplied_local_csv' | 'in_memory_input';
    loadedAtIso?: string | null;
    fileHashes?: Partial<Record<BlackoutFileKey, string | null>>;
  }
): BlackoutDatasetBundle {
  const issues: BlackoutIssue[] = [];

  const parsedSensor = parseStrictCsv(
    rawFiles.sensorSources,
    BLACKOUT_DATASET_FILES.sensorSources,
    REQUIRED_HEADERS.sensorSources
  );
  const parsedScenarios = parseStrictCsv(
    rawFiles.scenarioCatalog,
    BLACKOUT_DATASET_FILES.scenarioCatalog,
    REQUIRED_HEADERS.scenarioCatalog
  );
  const parsedCheckpoints = parseStrictCsv(
    rawFiles.checkpoints,
    BLACKOUT_DATASET_FILES.checkpoints,
    REQUIRED_HEADERS.checkpoints
  );
  const parsedThermal = parseStrictCsv(
    rawFiles.thermalPackets,
    BLACKOUT_DATASET_FILES.thermalPackets,
    REQUIRED_HEADERS.thermalPackets
  );
  const parsedWeather = parseStrictCsv(
    rawFiles.weatherPackets,
    BLACKOUT_DATASET_FILES.weatherPackets,
    REQUIRED_HEADERS.weatherPackets
  );
  const parsedTruth = parseStrictCsv(
    rawFiles.calibrationTruth,
    BLACKOUT_DATASET_FILES.calibrationTruth,
    REQUIRED_HEADERS.calibrationTruth
  );

  issues.push(
    ...parsedSensor.issues,
    ...parsedScenarios.issues,
    ...parsedCheckpoints.issues,
    ...parsedThermal.issues,
    ...parsedWeather.issues,
    ...parsedTruth.issues
  );

  const rowHasParseMismatch = new Map<string, Set<number>>();
  for (const iss of issues) {
    if (iss.code === 'column_count_mismatch' || iss.code === 'csv_parse_error') {
      const set = rowHasParseMismatch.get(iss.file) ?? new Set<number>();
      set.add(iss.row);
      rowHasParseMismatch.set(iss.file, set);
    }
  }
  const hasRowParseError = (file: BlackoutFilename, row: number): boolean =>
    rowHasParseMismatch.get(file)?.has(row) ?? false;

  // 1. Sensor Sources
  const sensorSourceMap = new Map<string, SensorSourceRecord>();
  const sensorSources: SensorSourceRecord[] = parsedSensor.rows.map(({ rowNumber, record }) => {
    const file = BLACKOUT_DATASET_FILES.sensorSources;
    let valid = !hasRowParseError(file, rowNumber);
    const source_id = (record.source_id ?? '').trim();
    const sensor_type = (record.sensor_type ?? '').trim();
    const thermal_units = (record.thermal_units ?? '').trim();
    const description = (record.description ?? '').trim();

    if (!source_id) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'source_id',
        scenarioId: null,
        message: `Missing source_id in ${file} line ${rowNumber}.`,
      });
    }
    if (!sensor_type) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'sensor_type',
        scenarioId: null,
        message: `Missing sensor_type for ${source_id || 'unknown'} in ${file} line ${rowNumber}.`,
      });
    }
    const normalizedThermalUnit = normalizeSensorThermalUnitsDecl(thermal_units);
    if (!normalizedThermalUnit) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_unit',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'thermal_units',
        scenarioId: null,
        rawValue: thermal_units,
        message: `Unsupported thermal_units "${thermal_units}" for source "${source_id}" in ${file} line ${rowNumber}.`,
      });
    }
    if (source_id && sensorSourceMap.has(source_id)) {
      valid = false;
      pushIssue(issues, {
        code: 'duplicate_record',
        severity: 'warning',
        file,
        row: rowNumber,
        field: 'source_id',
        scenarioId: null,
        rawValue: source_id,
        message: `Duplicate source_id "${source_id}" in ${file} line ${rowNumber}.`,
      });
    }
    const rec: SensorSourceRecord = {
      row: rowNumber,
      source_id,
      sensor_type,
      thermal_units,
      description,
      normalizedThermalUnit,
      valid,
    };
    if (source_id && !sensorSourceMap.has(source_id)) {
      sensorSourceMap.set(source_id, rec);
    }
    return rec;
  });

  // 2. Scenario Catalog
  const scenarioMap = new Map<string, ScenarioCatalogRecord>();
  const scenarios: ScenarioCatalogRecord[] = parsedScenarios.rows.map(({ rowNumber, record }) => {
    const file = BLACKOUT_DATASET_FILES.scenarioCatalog;
    let valid = !hasRowParseError(file, rowNumber);
    const scenario_id = (record.scenario_id ?? '').trim();
    const split = (record.split ?? '').trim();
    const initial_ignition_cell = (record.initial_ignition_cell ?? '').trim();

    if (!scenario_id) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'scenario_id',
        scenarioId: null,
        message: `Missing scenario_id in ${file} line ${rowNumber}.`,
      });
    }
    if (!split) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'split',
        scenarioId: scenario_id || null,
        message: `Missing split for scenario "${scenario_id}" in ${file} line ${rowNumber}.`,
      });
    }

    const initStep = parseStrictInteger(record.initial_step);
    const lastStep = parseStrictInteger(record.last_truth_step);
    if (initStep.missing || initStep.invalid || (initStep.value !== null && initStep.value < 0)) {
      valid = false;
      pushIssue(issues, {
        code: initStep.missing ? 'missing_required_value' : 'invalid_timestamp',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'initial_step',
        scenarioId: scenario_id || null,
        rawValue: record.initial_step,
        message: `Invalid initial_step "${record.initial_step}" in ${file} line ${rowNumber}.`,
      });
    }
    if (lastStep.missing || lastStep.invalid || (lastStep.value !== null && lastStep.value < 0)) {
      valid = false;
      pushIssue(issues, {
        code: lastStep.missing ? 'missing_required_value' : 'invalid_timestamp',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'last_truth_step',
        scenarioId: scenario_id || null,
        rawValue: record.last_truth_step,
        message: `Invalid last_truth_step "${record.last_truth_step}" in ${file} line ${rowNumber}.`,
      });
    }
    if (
      initStep.value !== null &&
      lastStep.value !== null &&
      lastStep.value < initStep.value
    ) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_temporal_order',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'last_truth_step',
        scenarioId: scenario_id || null,
        message: `last_truth_step (${lastStep.value}) < initial_step (${initStep.value}) in ${file} line ${rowNumber}.`,
      });
    }

    const initialIgnitionCoord = parseCellId(initial_ignition_cell);
    if (!initialIgnitionCoord) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_cell_id',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'initial_ignition_cell',
        scenarioId: scenario_id || null,
        rawValue: initial_ignition_cell,
        message: `Invalid initial_ignition_cell "${initial_ignition_cell}" in ${file} line ${rowNumber}. Expected C0000..C4095.`,
      });
    }

    if (scenario_id && scenarioMap.has(scenario_id)) {
      valid = false;
      pushIssue(issues, {
        code: 'duplicate_record',
        severity: 'warning',
        file,
        row: rowNumber,
        field: 'scenario_id',
        scenarioId: scenario_id,
        rawValue: scenario_id,
        message: `Duplicate scenario_id "${scenario_id}" in ${file} line ${rowNumber}.`,
      });
    }

    const rec: ScenarioCatalogRecord = {
      row: rowNumber,
      scenario_id,
      split,
      initial_step: initStep.value,
      last_truth_step: lastStep.value,
      initial_ignition_cell,
      initialIgnitionCoord,
      raw: { ...record },
      valid,
    };
    if (scenario_id && !scenarioMap.has(scenario_id)) {
      scenarioMap.set(scenario_id, rec);
    }
    return rec;
  });

  // 3. Checkpoints
  const checkpointKeySet = new Set<string>();
  const checkpointsByScenario = new Map<string, CheckpointRecord[]>();
  const checkpoints: CheckpointRecord[] = parsedCheckpoints.rows.map(({ rowNumber, record }) => {
    const file = BLACKOUT_DATASET_FILES.checkpoints;
    let valid = !hasRowParseError(file, rowNumber);
    const scenario_id = (record.scenario_id ?? '').trim();

    if (!scenario_id) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'scenario_id',
        scenarioId: null,
        message: `Missing scenario_id in ${file} line ${rowNumber}.`,
      });
    } else if (scenarioMap.size > 0 && !scenarioMap.has(scenario_id)) {
      valid = false;
      pushIssue(issues, {
        code: 'unknown_scenario_ref',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'scenario_id',
        scenarioId: scenario_id,
        rawValue: scenario_id,
        message: `Checkpoint references unknown scenario_id "${scenario_id}" in ${file} line ${rowNumber}.`,
      });
    }

    const cutoffStep = parseStrictInteger(record.cutoff_step);
    const cutoffMin = parseStrictFiniteNumber(record.cutoff_minute);
    const h1 = parseStrictInteger(record.forecast_horizon_steps_1);
    const h2 = parseStrictInteger(record.forecast_horizon_steps_2);

    if (cutoffStep.missing || cutoffStep.invalid || (cutoffStep.value !== null && cutoffStep.value < 0)) {
      valid = false;
      pushIssue(issues, {
        code: cutoffStep.missing ? 'missing_required_value' : 'invalid_timestamp',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'cutoff_step',
        scenarioId: scenario_id || null,
        rawValue: record.cutoff_step,
        message: `Invalid cutoff_step "${record.cutoff_step}" in ${file} line ${rowNumber}.`,
      });
    }
    if (cutoffMin.missing || cutoffMin.invalid || (cutoffMin.value !== null && cutoffMin.value < 0)) {
      valid = false;
      pushIssue(issues, {
        code: cutoffMin.missing ? 'missing_required_value' : 'invalid_timestamp',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'cutoff_minute',
        scenarioId: scenario_id || null,
        rawValue: record.cutoff_minute,
        message: `Invalid cutoff_minute "${record.cutoff_minute}" in ${file} line ${rowNumber}.`,
      });
    } else if (
      cutoffStep.value !== null &&
      cutoffMin.value !== null &&
      Math.abs(cutoffMin.value - cutoffStep.value * BLACKOUT_MINUTES_PER_STEP) > 1e-6
    ) {
      valid = false;
      pushIssue(issues, {
        code: 'checkpoint_validation_mismatch',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'cutoff_minute',
        scenarioId: scenario_id || null,
        rawValue: record.cutoff_minute,
        message: `cutoff_minute (${cutoffMin.value}) does not match cutoff_step × ${BLACKOUT_MINUTES_PER_STEP} (${cutoffStep.value * BLACKOUT_MINUTES_PER_STEP}) in ${file} line ${rowNumber}.`,
      });
    }

    if (h1.missing || h1.invalid || h1.value !== EXPECTED_FORECAST_HORIZON_1_STEPS) {
      valid = false;
      pushIssue(issues, {
        code: 'horizon_validation_mismatch',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'forecast_horizon_steps_1',
        scenarioId: scenario_id || null,
        rawValue: record.forecast_horizon_steps_1,
        message: `Expected forecast_horizon_steps_1=${EXPECTED_FORECAST_HORIZON_1_STEPS} (30 min), got "${record.forecast_horizon_steps_1}" in ${file} line ${rowNumber}.`,
      });
    }
    if (h2.missing || h2.invalid || h2.value !== EXPECTED_FORECAST_HORIZON_2_STEPS) {
      valid = false;
      pushIssue(issues, {
        code: 'horizon_validation_mismatch',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'forecast_horizon_steps_2',
        scenarioId: scenario_id || null,
        rawValue: record.forecast_horizon_steps_2,
        message: `Expected forecast_horizon_steps_2=${EXPECTED_FORECAST_HORIZON_2_STEPS} (60 min), got "${record.forecast_horizon_steps_2}" in ${file} line ${rowNumber}.`,
      });
    }

    if (scenario_id && cutoffStep.value !== null) {
      const key = `${scenario_id}::${cutoffStep.value}`;
      if (checkpointKeySet.has(key)) {
        valid = false;
        pushIssue(issues, {
          code: 'duplicate_record',
          severity: 'warning',
          file,
          row: rowNumber,
          field: 'cutoff_step',
          scenarioId: scenario_id,
          rawValue: String(cutoffStep.value),
          message: `Duplicate checkpoint (${scenario_id}, cutoff_step=${cutoffStep.value}) in ${file} line ${rowNumber}.`,
        });
      }
      checkpointKeySet.add(key);
    }

    const rec: CheckpointRecord = {
      row: rowNumber,
      scenario_id,
      cutoff_step: cutoffStep.value,
      cutoff_minute: cutoffMin.value,
      forecast_horizon_steps_1: h1.value,
      forecast_horizon_steps_2: h2.value,
      forecastHorizonMinutes1: h1.value !== null ? h1.value * BLACKOUT_MINUTES_PER_STEP : null,
      forecastHorizonMinutes2: h2.value !== null ? h2.value * BLACKOUT_MINUTES_PER_STEP : null,
      raw: { ...record },
      valid,
    };

    if (scenario_id) {
      const list = checkpointsByScenario.get(scenario_id) ?? [];
      list.push(rec);
      checkpointsByScenario.set(scenario_id, list);
    }
    return rec;
  });

  // Verify each primary scenario present in catalog or checkpoints has exactly 5 checkpoints
  for (const primaryId of EXPECTED_PRIMARY_SCENARIOS) {
    const list = checkpointsByScenario.get(primaryId) ?? [];
    if (list.length !== EXPECTED_CHECKPOINTS_PER_SCENARIO) {
      pushIssue(issues, {
        code: 'checkpoint_validation_mismatch',
        severity: 'error',
        file: BLACKOUT_DATASET_FILES.checkpoints,
        row: 0,
        field: 'cutoff_step',
        scenarioId: primaryId,
        message: `Expected exactly ${EXPECTED_CHECKPOINTS_PER_SCENARIO} checkpoints for ${primaryId}, found ${list.length}.`,
      });
    }
  }

  // 4. Thermal Packets
  const seenThermalPacketIds = new Set<string>();
  const thermalPackets: ThermalPacketRecord[] = parsedThermal.rows.map(({ rowNumber, record }) => {
    const file = BLACKOUT_DATASET_FILES.thermalPackets;
    let valid = !hasRowParseError(file, rowNumber);
    const scenario_id = (record.scenario_id ?? '').trim();
    const packet_id = (record.packet_id ?? '').trim();
    const source_id = (record.source_id ?? '').trim();
    const cell_id = (record.cell_id ?? '').trim();
    const thermal_value_raw = record.thermal_value ?? '';
    const thermal_unit_raw = (record.thermal_unit ?? '').trim();
    const quality_hint = (record.quality_hint ?? '').trim();

    if (!scenario_id) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'scenario_id',
        scenarioId: null,
        message: `Missing scenario_id in ${file} line ${rowNumber}.`,
      });
    } else if (scenarioMap.size > 0 && !scenarioMap.has(scenario_id)) {
      valid = false;
      pushIssue(issues, {
        code: 'unknown_scenario_ref',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'scenario_id',
        scenarioId: scenario_id,
        rawValue: scenario_id,
        message: `Unknown scenario_id "${scenario_id}" in ${file} line ${rowNumber}.`,
      });
    }

    let isDuplicatePacketId = false;
    if (!packet_id) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'packet_id',
        scenarioId: scenario_id || null,
        message: `Missing packet_id in ${file} line ${rowNumber}.`,
      });
    } else {
      const dedupeKey = `${scenario_id}::${packet_id}`;
      if (seenThermalPacketIds.has(dedupeKey)) {
        isDuplicatePacketId = true;
        pushIssue(issues, {
          code: 'duplicate_packet_id',
          severity: 'warning',
          file,
          row: rowNumber,
          field: 'packet_id',
          scenarioId: scenario_id || null,
          rawValue: packet_id,
          message: `Duplicate thermal packet_id "${packet_id}" in scenario "${scenario_id}" (${file} line ${rowNumber}).`,
        });
      }
      seenThermalPacketIds.add(dedupeKey);
    }

    const knownSource = source_id ? sensorSourceMap.get(source_id) : undefined;
    if (!source_id) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'source_id',
        scenarioId: scenario_id || null,
        message: `Missing source_id in ${file} line ${rowNumber}.`,
      });
    } else if (sensorSourceMap.size > 0 && !knownSource) {
      valid = false;
      pushIssue(issues, {
        code: 'unknown_source_ref',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'source_id',
        scenarioId: scenario_id || null,
        rawValue: source_id,
        message: `Thermal packet references unknown source_id "${source_id}" in ${file} line ${rowNumber}.`,
      });
    }

    const cellCoord = parseCellId(cell_id);
    if (!cellCoord) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_cell_id',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'cell_id',
        scenarioId: scenario_id || null,
        rawValue: cell_id,
        message: `Invalid cell_id "${cell_id}" in ${file} line ${rowNumber}. Expected C0000..C4095.`,
      });
    }

    const eventStep = parseStrictInteger(record.event_step);
    const availStep = parseStrictInteger(record.available_step);
    let hasTemporalError = false;
    if (eventStep.missing || eventStep.invalid || (eventStep.value !== null && eventStep.value < 0)) {
      valid = false;
      hasTemporalError = true;
      pushIssue(issues, {
        code: eventStep.missing ? 'missing_required_value' : 'invalid_timestamp',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'event_step',
        scenarioId: scenario_id || null,
        rawValue: record.event_step,
        message: `Invalid event_step "${record.event_step}" in ${file} line ${rowNumber}.`,
      });
    }
    if (availStep.missing || availStep.invalid || (availStep.value !== null && availStep.value < 0)) {
      valid = false;
      hasTemporalError = true;
      pushIssue(issues, {
        code: availStep.missing ? 'missing_required_value' : 'invalid_timestamp',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'available_step',
        scenarioId: scenario_id || null,
        rawValue: record.available_step,
        message: `Invalid available_step "${record.available_step}" in ${file} line ${rowNumber}.`,
      });
    }

    let latencySteps: number | null = null;
    let isDelayed = false;
    if (eventStep.value !== null && availStep.value !== null) {
      latencySteps = availStep.value - eventStep.value;
      if (latencySteps < 0) {
        valid = false;
        hasTemporalError = true;
        pushIssue(issues, {
          code: 'invalid_temporal_order',
          severity: 'error',
          file,
          row: rowNumber,
          field: 'available_step',
          scenarioId: scenario_id || null,
          message: `Impossible arrival time: available_step (${availStep.value}) < event_step (${eventStep.value}) in ${file} line ${rowNumber}.`,
        });
      } else if (latencySteps > 0) {
        isDelayed = true;
        pushIssue(issues, {
          code: 'delayed_packet',
          severity: 'info',
          file,
          row: rowNumber,
          field: 'available_step',
          scenarioId: scenario_id || null,
          message: `Delayed thermal packet "${packet_id}": event_step=${eventStep.value}, available_step=${availStep.value} (+${latencySteps} steps).`,
        });
      }
    }

    const thermalParsed = parseStrictFiniteNumber(thermal_value_raw);
    const thermalUnitToken = normalizeThermalUnitToken(thermal_unit_raw);
    if (!thermalUnitToken) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_unit',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'thermal_unit',
        scenarioId: scenario_id || null,
        rawValue: thermal_unit_raw,
        message: `Unsupported thermal_unit "${thermal_unit_raw}" in ${file} line ${rowNumber}. Expected fraction or pct.`,
      });
    } else if (
      knownSource?.normalizedThermalUnit &&
      knownSource.normalizedThermalUnit !== 'fraction_or_pct' &&
      knownSource.normalizedThermalUnit !== thermalUnitToken
    ) {
      pushIssue(issues, {
        code: 'unit_inconsistency',
        severity: 'warning',
        file,
        row: rowNumber,
        field: 'thermal_unit',
        scenarioId: scenario_id || null,
        rawValue: thermal_unit_raw,
        message: `Thermal unit "${thermalUnitToken}" differs from sensor_sources declaration "${knownSource.normalizedThermalUnit}" for source "${source_id}" (${file} line ${rowNumber}).`,
      });
    }

    let isMissingMeasurement = false;
    let normalizedThermalPct: number | null = null;
    if (thermalParsed.missing) {
      isMissingMeasurement = true;
      pushIssue(issues, {
        code: 'missing_measurement',
        severity: 'warning',
        file,
        row: rowNumber,
        field: 'thermal_value',
        scenarioId: scenario_id || null,
        rawValue: thermal_value_raw,
        message: `Missing thermal_value for packet "${packet_id}" in ${file} line ${rowNumber}.`,
      });
    } else if (thermalParsed.invalid) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_number',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'thermal_value',
        scenarioId: scenario_id || null,
        rawValue: thermal_value_raw,
        message: `Invalid numeric thermal_value "${thermal_value_raw}" in ${file} line ${rowNumber}.`,
      });
    } else if (thermalParsed.value !== null && thermalUnitToken) {
      normalizedThermalPct = convertUnitValue(thermalParsed.value, thermalUnitToken, 'pct').value;
      if (normalizedThermalPct < 0 || normalizedThermalPct > 100) {
        valid = false;
        pushIssue(issues, {
          code: 'invalid_thermal_range',
          severity: 'error',
          file,
          row: rowNumber,
          field: 'thermal_value',
          scenarioId: scenario_id || null,
          rawValue: thermal_value_raw,
          message: `Normalized thermal value ${normalizedThermalPct.toFixed(2)}% (raw: ${thermal_value_raw} ${thermal_unit_raw}) is outside [0, 100]% in ${file} line ${rowNumber}.`,
        });
      }
    }

    return {
      row: rowNumber,
      scenario_id,
      packet_id,
      source_id,
      cell_id,
      cellCoord,
      event_step: eventStep.value,
      available_step: availStep.value,
      thermal_value_raw,
      thermal_value: thermalParsed.value,
      thermal_unit_raw,
      quality_hint,
      normalizedThermalPct,
      normalizedThermalUnit: normalizedThermalPct !== null ? 'pct' : null,
      latencySteps,
      isDelayed,
      isMissingMeasurement,
      isDuplicatePacketId,
      hasTemporalError,
      raw: { ...record },
      valid,
    };
  });

  // 5. Weather Packets
  const seenWeatherPacketIds = new Set<string>();
  const weatherPackets: WeatherPacketRecord[] = parsedWeather.rows.map(({ rowNumber, record }) => {
    const file = BLACKOUT_DATASET_FILES.weatherPackets;
    let valid = !hasRowParseError(file, rowNumber);
    const scenario_id = (record.scenario_id ?? '').trim();
    const packet_id = (record.packet_id ?? '').trim();
    const station_id = (record.station_id ?? '').trim();
    const wind_speed_raw = record.wind_speed ?? '';
    const speed_unit_raw = (record.speed_unit ?? '').trim();
    const wind_from_deg_raw = record.wind_from_deg ?? '';

    if (!scenario_id) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'scenario_id',
        scenarioId: null,
        message: `Missing scenario_id in ${file} line ${rowNumber}.`,
      });
    } else if (scenarioMap.size > 0 && !scenarioMap.has(scenario_id)) {
      valid = false;
      pushIssue(issues, {
        code: 'unknown_scenario_ref',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'scenario_id',
        scenarioId: scenario_id,
        rawValue: scenario_id,
        message: `Unknown scenario_id "${scenario_id}" in ${file} line ${rowNumber}.`,
      });
    }

    let isDuplicatePacketId = false;
    if (!packet_id) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'packet_id',
        scenarioId: scenario_id || null,
        message: `Missing packet_id in ${file} line ${rowNumber}.`,
      });
    } else {
      const dedupeKey = `${scenario_id}::${packet_id}`;
      if (seenWeatherPacketIds.has(dedupeKey)) {
        isDuplicatePacketId = true;
        pushIssue(issues, {
          code: 'duplicate_packet_id',
          severity: 'warning',
          file,
          row: rowNumber,
          field: 'packet_id',
          scenarioId: scenario_id || null,
          rawValue: packet_id,
          message: `Duplicate weather packet_id "${packet_id}" in scenario "${scenario_id}" (${file} line ${rowNumber}).`,
        });
      }
      seenWeatherPacketIds.add(dedupeKey);
    }

    if (!station_id) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'station_id',
        scenarioId: scenario_id || null,
        message: `Missing station_id in ${file} line ${rowNumber}.`,
      });
    }

    const eventStep = parseStrictInteger(record.event_step);
    const availStep = parseStrictInteger(record.available_step);
    let hasTemporalError = false;
    if (eventStep.missing || eventStep.invalid || (eventStep.value !== null && eventStep.value < 0)) {
      valid = false;
      hasTemporalError = true;
      pushIssue(issues, {
        code: eventStep.missing ? 'missing_required_value' : 'invalid_timestamp',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'event_step',
        scenarioId: scenario_id || null,
        rawValue: record.event_step,
        message: `Invalid event_step "${record.event_step}" in ${file} line ${rowNumber}.`,
      });
    }
    if (availStep.missing || availStep.invalid || (availStep.value !== null && availStep.value < 0)) {
      valid = false;
      hasTemporalError = true;
      pushIssue(issues, {
        code: availStep.missing ? 'missing_required_value' : 'invalid_timestamp',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'available_step',
        scenarioId: scenario_id || null,
        rawValue: record.available_step,
        message: `Invalid available_step "${record.available_step}" in ${file} line ${rowNumber}.`,
      });
    }

    let latencySteps: number | null = null;
    let isDelayed = false;
    if (eventStep.value !== null && availStep.value !== null) {
      latencySteps = availStep.value - eventStep.value;
      if (latencySteps < 0) {
        valid = false;
        hasTemporalError = true;
        pushIssue(issues, {
          code: 'invalid_temporal_order',
          severity: 'error',
          file,
          row: rowNumber,
          field: 'available_step',
          scenarioId: scenario_id || null,
          message: `Impossible arrival time: available_step (${availStep.value}) < event_step (${eventStep.value}) in ${file} line ${rowNumber}.`,
        });
      } else if (latencySteps > 0) {
        isDelayed = true;
        pushIssue(issues, {
          code: 'delayed_packet',
          severity: 'info',
          file,
          row: rowNumber,
          field: 'available_step',
          scenarioId: scenario_id || null,
          message: `Delayed weather packet "${packet_id}": event_step=${eventStep.value}, available_step=${availStep.value} (+${latencySteps} steps).`,
        });
      }
    }

    const xParsed = parseStrictFiniteNumber(record.x_m);
    const yParsed = parseStrictFiniteNumber(record.y_m);
    if (xParsed.invalid || yParsed.invalid) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_coordinate',
        severity: 'error',
        file,
        row: rowNumber,
        field: xParsed.invalid ? 'x_m' : 'y_m',
        scenarioId: scenario_id || null,
        rawValue: xParsed.invalid ? record.x_m : record.y_m,
        message: `Non-numeric station coordinates (${record.x_m}, ${record.y_m}) in ${file} line ${rowNumber}.`,
      });
    }
    const coordCheck = validateWeatherStationCoords(xParsed.value, yParsed.value);
    if (!coordCheck.valid) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_coordinate',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'x_m/y_m',
        scenarioId: scenario_id || null,
        rawValue: `${record.x_m},${record.y_m}`,
        message: `${coordCheck.reason} (${file} line ${rowNumber}).`,
      });
    }

    let isMissingMeasurement = false;

    const windSpeedParsed = parseStrictFiniteNumber(wind_speed_raw);
    const speedUnitToken = normalizeWindSpeedUnitToken(speed_unit_raw);
    if (!speedUnitToken) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_unit',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'speed_unit',
        scenarioId: scenario_id || null,
        rawValue: speed_unit_raw,
        message: `Unsupported wind speed unit "${speed_unit_raw}" in ${file} line ${rowNumber}. Expected m/s or km/h.`,
      });
    }
    let normalizedWindSpeedMs: number | null = null;
    if (windSpeedParsed.missing) {
      isMissingMeasurement = true;
      pushIssue(issues, {
        code: 'missing_measurement',
        severity: 'warning',
        file,
        row: rowNumber,
        field: 'wind_speed',
        scenarioId: scenario_id || null,
        message: `Missing wind_speed for packet "${packet_id}" in ${file} line ${rowNumber}.`,
      });
    } else if (windSpeedParsed.invalid) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_number',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'wind_speed',
        scenarioId: scenario_id || null,
        rawValue: wind_speed_raw,
        message: `Invalid numeric wind_speed "${wind_speed_raw}" in ${file} line ${rowNumber}.`,
      });
    } else if (windSpeedParsed.value !== null && speedUnitToken) {
      normalizedWindSpeedMs = convertUnitValue(windSpeedParsed.value, speedUnitToken, 'ms').value;
      if (normalizedWindSpeedMs < 0) {
        valid = false;
        pushIssue(issues, {
          code: 'invalid_wind_speed_range',
          severity: 'error',
          file,
          row: rowNumber,
          field: 'wind_speed',
          scenarioId: scenario_id || null,
          rawValue: wind_speed_raw,
          message: `Negative wind_speed (${wind_speed_raw} ${speed_unit_raw}) in ${file} line ${rowNumber}.`,
        });
      }
    }

    const windDirParsed = parseStrictFiniteNumber(wind_from_deg_raw);
    let normalizedWindFromDeg: number | null = null;
    let windDirectionInvalid = false;
    let windDirectionSentinel = false;
    if (windDirParsed.missing) {
      isMissingMeasurement = true;
      pushIssue(issues, {
        code: 'missing_measurement',
        severity: 'warning',
        file,
        row: rowNumber,
        field: 'wind_from_deg',
        scenarioId: scenario_id || null,
        message: `Missing wind_from_deg for packet "${packet_id}" in ${file} line ${rowNumber}.`,
      });
    } else if (windDirParsed.invalid) {
      valid = false;
      windDirectionInvalid = true;
      pushIssue(issues, {
        code: 'invalid_number',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'wind_from_deg',
        scenarioId: scenario_id || null,
        rawValue: wind_from_deg_raw,
        message: `Invalid numeric wind_from_deg "${wind_from_deg_raw}" in ${file} line ${rowNumber}.`,
      });
    } else if (windDirParsed.value !== null) {
      const dirNorm = normalizeBlackoutWindDirection(windDirParsed.value);
      normalizedWindFromDeg = dirNorm.value;
      windDirectionInvalid = dirNorm.isInvalid;
      windDirectionSentinel = dirNorm.isSentinel;
      if (dirNorm.isInvalid) {
        valid = false;
        pushIssue(issues, {
          code: dirNorm.isSentinel
            ? 'invalid_wind_direction_sentinel'
            : 'invalid_wind_direction_range',
          severity: 'error',
          file,
          row: rowNumber,
          field: 'wind_from_deg',
          scenarioId: scenario_id || null,
          rawValue: wind_from_deg_raw,
          message: `${dirNorm.reason} (${file} line ${rowNumber}).`,
        });
      }
    }

    const tempParsed = parseStrictFiniteNumber(record.temp_c);
    if (tempParsed.missing) {
      isMissingMeasurement = true;
      pushIssue(issues, {
        code: 'missing_measurement',
        severity: 'warning',
        file,
        row: rowNumber,
        field: 'temp_c',
        scenarioId: scenario_id || null,
        message: `Missing temp_c for packet "${packet_id}" in ${file} line ${rowNumber}.`,
      });
    } else if (tempParsed.invalid) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_number',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'temp_c',
        scenarioId: scenario_id || null,
        rawValue: record.temp_c,
        message: `Invalid numeric temp_c "${record.temp_c}" in ${file} line ${rowNumber}.`,
      });
    } else if (tempParsed.value !== null && (tempParsed.value < -90 || tempParsed.value > 70)) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_temperature_range',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'temp_c',
        scenarioId: scenario_id || null,
        rawValue: record.temp_c,
        message: `temp_c (${tempParsed.value}°C) outside plausible range [-90, 70]°C in ${file} line ${rowNumber}.`,
      });
    }

    const rhParsed = parseStrictFiniteNumber(record.humidity_pct);
    if (rhParsed.missing) {
      isMissingMeasurement = true;
      pushIssue(issues, {
        code: 'missing_measurement',
        severity: 'warning',
        file,
        row: rowNumber,
        field: 'humidity_pct',
        scenarioId: scenario_id || null,
        message: `Missing humidity_pct for packet "${packet_id}" in ${file} line ${rowNumber}.`,
      });
    } else if (rhParsed.invalid) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_number',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'humidity_pct',
        scenarioId: scenario_id || null,
        rawValue: record.humidity_pct,
        message: `Invalid numeric humidity_pct "${record.humidity_pct}" in ${file} line ${rowNumber}.`,
      });
    } else if (rhParsed.value !== null && (rhParsed.value < 0 || rhParsed.value > 100)) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_humidity_range',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'humidity_pct',
        scenarioId: scenario_id || null,
        rawValue: record.humidity_pct,
        message: `humidity_pct (${rhParsed.value}%) outside [0, 100]% in ${file} line ${rowNumber}.`,
      });
    }

    return {
      row: rowNumber,
      scenario_id,
      packet_id,
      station_id,
      event_step: eventStep.value,
      available_step: availStep.value,
      x_m: xParsed.value,
      y_m: yParsed.value,
      wind_speed_raw,
      wind_speed: windSpeedParsed.value,
      speed_unit_raw,
      wind_from_deg_raw,
      wind_from_deg: windDirParsed.value,
      temp_c: tempParsed.value,
      humidity_pct: rhParsed.value,
      normalizedWindSpeedMs,
      normalizedWindSpeedUnit: normalizedWindSpeedMs !== null ? 'm/s' : null,
      normalizedWindFromDeg,
      coordinatesValid: coordCheck.valid && !xParsed.invalid && !yParsed.invalid,
      windDirectionInvalid,
      windDirectionSentinel,
      latencySteps,
      isDelayed,
      isMissingMeasurement,
      isDuplicatePacketId,
      hasTemporalError,
      raw: { ...record },
      valid,
    };
  });

  // 6. Calibration Truth
  const calibrationTruth: CalibrationTruthRecord[] = parsedTruth.rows.map(({ rowNumber, record }) => {
    const file = BLACKOUT_DATASET_FILES.calibrationTruth;
    let valid = !hasRowParseError(file, rowNumber);
    const scenario_id = (record.scenario_id ?? '').trim();
    const cell_id = (record.cell_id ?? '').trim();

    if (!scenario_id) {
      valid = false;
      pushIssue(issues, {
        code: 'missing_required_value',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'scenario_id',
        scenarioId: null,
        message: `Missing scenario_id in ${file} line ${rowNumber}.`,
      });
    } else if (scenarioMap.size > 0 && !scenarioMap.has(scenario_id)) {
      valid = false;
      pushIssue(issues, {
        code: 'unknown_scenario_ref',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'scenario_id',
        scenarioId: scenario_id,
        rawValue: scenario_id,
        message: `Unknown scenario_id "${scenario_id}" in ${file} line ${rowNumber}.`,
      });
    }

    const cutoffStep = parseStrictInteger(record.cutoff_step);
    if (cutoffStep.missing || cutoffStep.invalid || (cutoffStep.value !== null && cutoffStep.value < 0)) {
      valid = false;
      pushIssue(issues, {
        code: cutoffStep.missing ? 'missing_required_value' : 'invalid_timestamp',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'cutoff_step',
        scenarioId: scenario_id || null,
        rawValue: record.cutoff_step,
        message: `Invalid cutoff_step "${record.cutoff_step}" in ${file} line ${rowNumber}.`,
      });
    } else if (scenario_id && cutoffStep.value !== null && checkpointKeySet.size > 0) {
      if (!checkpointKeySet.has(`${scenario_id}::${cutoffStep.value}`)) {
        pushIssue(issues, {
          code: 'checkpoint_validation_mismatch',
          severity: 'warning',
          file,
          row: rowNumber,
          field: 'cutoff_step',
          scenarioId: scenario_id,
          rawValue: String(cutoffStep.value),
          message: `Calibration truth references (${scenario_id}, cutoff_step=${cutoffStep.value}) not found in checkpoints.csv (${file} line ${rowNumber}).`,
        });
      }
    }

    const cellCoord = parseCellId(cell_id);
    if (!cellCoord) {
      valid = false;
      pushIssue(issues, {
        code: 'invalid_cell_id',
        severity: 'error',
        file,
        row: rowNumber,
        field: 'cell_id',
        scenarioId: scenario_id || null,
        rawValue: cell_id,
        message: `Invalid cell_id "${cell_id}" in ${file} line ${rowNumber}. Expected C0000..C4095.`,
      });
    }

    const flagFields = ['burning_now', 'affected_now', 'new_affected_3', 'new_affected_6', 'burnable'] as const;
    const flags: Record<(typeof flagFields)[number], number | null> = {
      burning_now: null,
      affected_now: null,
      new_affected_3: null,
      new_affected_6: null,
      burnable: null,
    };
    for (const f of flagFields) {
      const parsed = parseBinaryFlag(record[f]);
      flags[f] = parsed.value;
      if (parsed.missing || parsed.invalid) {
        valid = false;
        pushIssue(issues, {
          code: parsed.missing ? 'missing_required_value' : 'invalid_boolean_flag',
          severity: 'error',
          file,
          row: rowNumber,
          field: f,
          scenarioId: scenario_id || null,
          rawValue: record[f],
          message: `Expected binary flag 0/1 for ${f}, got "${record[f]}" in ${file} line ${rowNumber}.`,
        });
      }
    }

    return {
      row: rowNumber,
      scenario_id,
      cutoff_step: cutoffStep.value,
      cell_id,
      cellCoord,
      ...flags,
      raw: { ...record },
      valid,
    };
  });

  // Build quality report deterministically
  const makeFileMeta = <T extends { valid: boolean }>(
    key: BlackoutFileKey,
    headers: string[],
    records: T[]
  ): BlackoutFileMetadata => {
    const validRecordCount = records.filter((r) => r.valid).length;
    return {
      key,
      filename: BLACKOUT_DATASET_FILES[key],
      headers,
      rawRowCount: records.length,
      validRecordCount,
      invalidRecordCount: records.length - validRecordCount,
      sha256: options?.fileHashes?.[key] ?? null,
    };
  };

  const perFile: Record<BlackoutFileKey, BlackoutFileMetadata> = {
    sensorSources: makeFileMeta('sensorSources', parsedSensor.headers, sensorSources),
    scenarioCatalog: makeFileMeta('scenarioCatalog', parsedScenarios.headers, scenarios),
    checkpoints: makeFileMeta('checkpoints', parsedCheckpoints.headers, checkpoints),
    thermalPackets: makeFileMeta('thermalPackets', parsedThermal.headers, thermalPackets),
    weatherPackets: makeFileMeta('weatherPackets', parsedWeather.headers, weatherPackets),
    calibrationTruth: makeFileMeta('calibrationTruth', parsedTruth.headers, calibrationTruth),
  };

  const perSourcePacketCounts: Record<string, number> = {};
  const perScenarioPacketCounts: Record<string, { thermal: number; weather: number; total: number }> = {};

  for (const p of thermalPackets) {
    const srcKey = p.source_id || 'UNKNOWN';
    perSourcePacketCounts[srcKey] = (perSourcePacketCounts[srcKey] ?? 0) + 1;
    const scKey = p.scenario_id || 'UNKNOWN';
    const entry = perScenarioPacketCounts[scKey] ?? { thermal: 0, weather: 0, total: 0 };
    entry.thermal++;
    entry.total++;
    perScenarioPacketCounts[scKey] = entry;
  }
  for (const p of weatherPackets) {
    const scKey = p.scenario_id || 'UNKNOWN';
    const entry = perScenarioPacketCounts[scKey] ?? { thermal: 0, weather: 0, total: 0 };
    entry.weather++;
    entry.total++;
    perScenarioPacketCounts[scKey] = entry;
  }

  const allMeta = Object.values(perFile);
  const totalRecords = allMeta.reduce((s, m) => s + m.rawRowCount, 0);
  const validRecords = allMeta.reduce((s, m) => s + m.validRecordCount, 0);
  const invalidRecords = allMeta.reduce((s, m) => s + m.invalidRecordCount, 0);

  const countCode = (codes: BlackoutIssue['code'][]): number =>
    issues.filter((i) => codes.includes(i.code)).length;

  const tempDataset: BlackoutDatasetBundle = {
    provenance: {
      datasetName: 'THE BLACKOUT',
      mission:
        'Ooty Hacks 12-hour bonus mission — Resilient Wildfire Intelligence Under Partial Observability',
      sourceDirectory: options?.sourceDirectory ?? null,
      dataOrigin: options?.dataOrigin ?? 'in_memory_input',
      offlineCapable: true,
      gridConvention:
        'row_major_y_times_64_plus_x (matches src/engine/gridInit.ts idx(x, y) = y * GRID_SIZE + x)',
      domainMeters: {
        width: BLACKOUT_DOMAIN_METERS,
        height: BLACKOUT_DOMAIN_METERS,
        cellMeters: BLACKOUT_CELL_METERS,
      },
      minutesPerStep: BLACKOUT_MINUTES_PER_STEP,
      loadedAtIso: options?.loadedAtIso ?? null,
      fileHashes: {
        sensorSources: options?.fileHashes?.sensorSources ?? null,
        scenarioCatalog: options?.fileHashes?.scenarioCatalog ?? null,
        checkpoints: options?.fileHashes?.checkpoints ?? null,
        thermalPackets: options?.fileHashes?.thermalPackets ?? null,
        weatherPackets: options?.fileHashes?.weatherPackets ?? null,
        calibrationTruth: options?.fileHashes?.calibrationTruth ?? null,
      },
      notes: [
        'Temporal eligibility strictly enforces packet.available_step <= cutoff_step; event_step is never substituted for available_step.',
        'Original raw values and units are preserved alongside normalized canonical values (thermal %, wind m/s, wind bearing [0, 360)).',
        'Invalid wind-direction sentinel values (e.g. -999) are flagged and retained as null normalized bearings.',
        'Stage B1 performs ingestion, validation, normalization, and temporal filtering only; sensor fusion (B2) is intentionally not performed.',
      ],
    },
    sensorSources,
    scenarios,
    checkpoints,
    thermalPackets,
    weatherPackets,
    calibrationTruth,
    qualityReport: {
      totalRecords,
      validRecords,
      invalidRecords,
      duplicateRecords: countCode(['duplicate_packet_id', 'duplicate_record']),
      missingValues: countCode(['missing_measurement', 'missing_required_value']),
      unitInconsistencies: countCode(['unit_inconsistency', 'invalid_unit']),
      invalidCoordinates: countCode(['invalid_coordinate', 'invalid_cell_id']),
      invalidTimestamps: countCode(['invalid_timestamp', 'invalid_temporal_order']),
      delayedObservations:
        thermalPackets.filter((p) => p.isDelayed).length +
        weatherPackets.filter((p) => p.isDelayed).length,
      errorCount: issues.filter((i) => i.severity === 'error').length,
      warningCount: issues.filter((i) => i.severity === 'warning').length,
      infoCount: issues.filter((i) => i.severity === 'info').length,
      perFile,
      perSourcePacketCounts,
      perScenarioPacketCounts,
      perCheckpointEligibility: [],
      issues,
    },
  };

  // Compute deterministic per-checkpoint eligibility report strictly using available_step
  const perCheckpointEligibility: CheckpointEligibilityReport[] = [];
  const sortedCheckpoints = [...checkpoints].sort((a, b) => {
    const sc = a.scenario_id.localeCompare(b.scenario_id);
    if (sc !== 0) return sc;
    return (a.cutoff_step ?? -1) - (b.cutoff_step ?? -1);
  });

  for (const cp of sortedCheckpoints) {
    if (!cp.scenario_id || cp.cutoff_step === null) continue;
    const elig = getEligibleObservations(tempDataset, cp.scenario_id, cp.cutoff_step);
    perCheckpointEligibility.push({
      scenarioId: cp.scenario_id,
      cutoffStep: cp.cutoff_step,
      cutoffMinute: cp.cutoff_minute,
      eligibleThermalCount: elig.thermalSummary.eligibleCount,
      excludedLateThermalCount: elig.thermalSummary.excludedLateCount,
      eligibleWeatherCount: elig.weatherSummary.eligibleCount,
      excludedLateWeatherCount: elig.weatherSummary.excludedLateCount,
      totalEligibleCount: elig.totalEligibleCount,
      totalExcludedLateCount: elig.totalExcludedLateCount,
      missingMeasurementsAtCutoff: elig.totalMissingMeasurements,
      duplicatePacketIdsAtCutoff: elig.totalDuplicatePacketIds,
      invalidTemporalRecords: elig.totalInvalidTemporalRecords,
    });
  }

  tempDataset.qualityReport.perCheckpointEligibility = perCheckpointEligibility;
  return tempDataset;
}

/**
 * Deterministic temporal eligibility filter enforcing STRICT arrival-time gating:
 *   packet.available_step <= cutoffStep
 *
 * - Never substitutes `event_step` for `available_step`.
 * - Enforces strict scenario isolation (`packet.scenario_id === scenarioId`).
 * - Excludes records with missing/invalid temporal fields (`available_step === null` or `hasTemporalError`).
 * - Late packets (`available_step > cutoffStep`) remain strictly excluded even if `event_step <= cutoffStep`.
 */
export function getEligibleObservations(
  dataset: Pick<BlackoutDatasetBundle, 'thermalPackets' | 'weatherPackets'>,
  scenarioId: string,
  cutoffStep: number
): EligibleObservationsResult {
  if (!Number.isInteger(cutoffStep) || cutoffStep < 0) {
    throw new RangeError(`Invalid cutoffStep (${String(cutoffStep)}). Expected non-negative integer.`);
  }

  const filterPackets = <
    T extends {
      scenario_id: string;
      available_step: number | null;
      hasTemporalError: boolean;
      isMissingMeasurement: boolean;
      isDuplicatePacketId: boolean;
      isDelayed: boolean;
    }
  >(
    packets: T[]
  ): { eligible: T[]; excludedLate: T[]; summary: EligiblePacketSummary } => {
    const eligible: T[] = [];
    const excludedLate: T[] = [];
    let excludedInvalidTemporalCount = 0;

    for (const pkt of packets) {
      // Strict cross-scenario isolation
      if (pkt.scenario_id !== scenarioId) continue;

      if (pkt.hasTemporalError || pkt.available_step === null) {
        excludedInvalidTemporalCount++;
        continue;
      }

      if (pkt.available_step <= cutoffStep) {
        eligible.push(pkt);
      } else {
        excludedLate.push(pkt);
      }
    }

    return {
      eligible,
      excludedLate,
      summary: {
        eligibleCount: eligible.length,
        excludedLateCount: excludedLate.length,
        excludedInvalidTemporalCount,
        missingMeasurementCount: eligible.filter((p) => p.isMissingMeasurement).length,
        duplicatePacketIdCount: eligible.filter((p) => p.isDuplicatePacketId).length,
        delayedEligibleCount: eligible.filter((p) => p.isDelayed).length,
      },
    };
  };

  const th = filterPackets(dataset.thermalPackets);
  const wx = filterPackets(dataset.weatherPackets);

  return {
    scenarioId,
    cutoffStep,
    thermalPackets: th.eligible,
    weatherPackets: wx.eligible,
    excludedLateThermalPackets: th.excludedLate,
    excludedLateWeatherPackets: wx.excludedLate,
    thermalSummary: th.summary,
    weatherSummary: wx.summary,
    totalEligibleCount: th.summary.eligibleCount + wx.summary.eligibleCount,
    totalExcludedLateCount: th.summary.excludedLateCount + wx.summary.excludedLateCount,
    totalMissingMeasurements:
      th.summary.missingMeasurementCount + wx.summary.missingMeasurementCount,
    totalDuplicatePacketIds:
      th.summary.duplicatePacketIdCount + wx.summary.duplicatePacketIdCount,
    totalInvalidTemporalRecords:
      th.summary.excludedInvalidTemporalCount + wx.summary.excludedInvalidTemporalCount,
  };
}
