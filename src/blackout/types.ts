import {
  CELL_METERS,
  GRID_SIZE,
  MINUTES_PER_STEP,
  TOTAL_CELLS,
} from '../types/fireline.ts';

export const BLACKOUT_DOMAIN_METERS = GRID_SIZE * CELL_METERS; // 6,400 m × 6,400 m
export const BLACKOUT_GRID_SIZE = GRID_SIZE; // 64
export const BLACKOUT_TOTAL_CELLS = TOTAL_CELLS; // 4,096
export const BLACKOUT_CELL_METERS = CELL_METERS; // 100
export const BLACKOUT_MINUTES_PER_STEP = MINUTES_PER_STEP; // 10

export const EXPECTED_CHECKPOINTS_PER_SCENARIO = 5;
export const EXPECTED_FORECAST_HORIZON_1_STEPS = 3; // 30 minutes
export const EXPECTED_FORECAST_HORIZON_2_STEPS = 6; // 60 minutes
export const EXPECTED_PRIMARY_SCENARIOS = ['CAL01', 'BLIND01', 'BLIND02'] as const;

export const BLACKOUT_DATASET_FILES = {
  sensorSources: 'sensor_sources.csv',
  scenarioCatalog: 'scenario_catalog.csv',
  checkpoints: 'checkpoints.csv',
  thermalPackets: 'thermal_packets.csv',
  weatherPackets: 'weather_packets.csv',
  calibrationTruth: 'calibration_truth.csv',
} as const;

export type BlackoutFileKey = keyof typeof BLACKOUT_DATASET_FILES;
export type BlackoutFilename = (typeof BLACKOUT_DATASET_FILES)[BlackoutFileKey];

export type BlackoutValidationSeverity = 'error' | 'warning' | 'info';

export type BlackoutIssueCode =
  | 'missing_required_header'
  | 'csv_parse_error'
  | 'column_count_mismatch'
  | 'missing_required_value'
  | 'missing_measurement'
  | 'invalid_integer'
  | 'invalid_number'
  | 'invalid_boolean_flag'
  | 'invalid_unit'
  | 'unit_inconsistency'
  | 'invalid_wind_direction_sentinel'
  | 'invalid_wind_direction_range'
  | 'invalid_thermal_range'
  | 'invalid_humidity_range'
  | 'invalid_temperature_range'
  | 'invalid_wind_speed_range'
  | 'invalid_cell_id'
  | 'invalid_coordinate'
  | 'invalid_timestamp'
  | 'invalid_temporal_order'
  | 'duplicate_packet_id'
  | 'duplicate_record'
  | 'unknown_scenario_ref'
  | 'unknown_source_ref'
  | 'checkpoint_validation_mismatch'
  | 'horizon_validation_mismatch'
  | 'delayed_packet';

export interface BlackoutIssue {
  code: BlackoutIssueCode;
  severity: BlackoutValidationSeverity;
  file: BlackoutFilename;
  row: number; // 1-indexed source file line number (1 = header; >=2 = data row; 0 = file-level)
  field: string | null;
  scenarioId: string | null;
  message: string;
  rawValue?: string | null;
}

export interface GridCellCoord {
  cellId: string;
  index: number; // row-major idx(x, y) = y * 64 + x (matches src/engine/gridInit.ts)
  x: number; // column [0..63]
  y: number; // row [0..63]
}

export interface BlackoutFileMetadata {
  key: BlackoutFileKey;
  filename: BlackoutFilename;
  headers: string[];
  rawRowCount: number;
  validRecordCount: number;
  invalidRecordCount: number;
  sha256: string | null;
}

export interface BlackoutProvenance {
  datasetName: 'THE BLACKOUT';
  mission: 'Ooty Hacks 12-hour bonus mission — Resilient Wildfire Intelligence Under Partial Observability';
  sourceDirectory: string | null;
  dataOrigin: 'supplied_local_csv' | 'in_memory_input';
  offlineCapable: true;
  gridConvention: 'row_major_y_times_64_plus_x (matches src/engine/gridInit.ts idx(x, y) = y * GRID_SIZE + x)';
  domainMeters: { width: number; height: number; cellMeters: number };
  minutesPerStep: number;
  loadedAtIso: string | null;
  fileHashes: Record<BlackoutFileKey, string | null>;
  notes: string[];
}

export interface SensorSourceRecord {
  row: number;
  source_id: string;
  sensor_type: string;
  thermal_units: string;
  description: string;
  normalizedThermalUnit: 'pct' | 'fraction' | 'fraction_or_pct' | null;
  valid: boolean;
}

export interface ScenarioCatalogRecord {
  row: number;
  scenario_id: string;
  split: string;
  initial_step: number | null;
  last_truth_step: number | null;
  initial_ignition_cell: string;
  initialIgnitionCoord: GridCellCoord | null;
  raw: Record<string, string>;
  valid: boolean;
}

export interface CheckpointRecord {
  row: number;
  scenario_id: string;
  cutoff_step: number | null;
  cutoff_minute: number | null;
  forecast_horizon_steps_1: number | null;
  forecast_horizon_steps_2: number | null;
  forecastHorizonMinutes1: number | null;
  forecastHorizonMinutes2: number | null;
  raw: Record<string, string>;
  valid: boolean;
}

export type ThermalUnitNormalized = 'pct';
export type WindSpeedUnitNormalized = 'm/s';

export interface ThermalPacketRecord {
  row: number;
  scenario_id: string;
  packet_id: string;
  source_id: string;
  cell_id: string;
  cellCoord: GridCellCoord | null;
  event_step: number | null;
  available_step: number | null;
  // Original preserved values & units
  thermal_value_raw: string;
  thermal_value: number | null;
  thermal_unit_raw: string;
  quality_hint: string;
  // Normalized canonical value (%)
  normalizedThermalPct: number | null;
  normalizedThermalUnit: ThermalUnitNormalized | null;
  // Temporal & validation flags
  latencySteps: number | null; // available_step - event_step
  isDelayed: boolean;
  isMissingMeasurement: boolean;
  isDuplicatePacketId: boolean;
  hasTemporalError: boolean;
  raw: Record<string, string>;
  valid: boolean;
}

export interface WeatherPacketRecord {
  row: number;
  scenario_id: string;
  packet_id: string;
  station_id: string;
  event_step: number | null;
  available_step: number | null;
  // Original preserved values & units
  x_m: number | null;
  y_m: number | null;
  wind_speed_raw: string;
  wind_speed: number | null;
  speed_unit_raw: string;
  wind_from_deg_raw: string;
  wind_from_deg: number | null;
  temp_c: number | null;
  humidity_pct: number | null;
  // Normalized canonical values
  normalizedWindSpeedMs: number | null;
  normalizedWindSpeedUnit: WindSpeedUnitNormalized | null;
  normalizedWindFromDeg: number | null; // [0, 360) when valid; null when sentinel/invalid
  // Spatial / temporal / validation flags
  coordinatesValid: boolean;
  windDirectionInvalid: boolean;
  windDirectionSentinel: boolean;
  latencySteps: number | null;
  isDelayed: boolean;
  isMissingMeasurement: boolean;
  isDuplicatePacketId: boolean;
  hasTemporalError: boolean;
  raw: Record<string, string>;
  valid: boolean;
}

export interface CalibrationTruthRecord {
  row: number;
  scenario_id: string;
  cutoff_step: number | null;
  cell_id: string;
  cellCoord: GridCellCoord | null;
  burning_now: number | null;
  affected_now: number | null;
  new_affected_3: number | null;
  new_affected_6: number | null;
  burnable: number | null;
  raw: Record<string, string>;
  valid: boolean;
}

export interface EligiblePacketSummary {
  eligibleCount: number;
  excludedLateCount: number;
  excludedInvalidTemporalCount: number;
  missingMeasurementCount: number;
  duplicatePacketIdCount: number;
  delayedEligibleCount: number;
}

export interface EligibleObservationsResult {
  scenarioId: string;
  cutoffStep: number;
  thermalPackets: ThermalPacketRecord[];
  weatherPackets: WeatherPacketRecord[];
  excludedLateThermalPackets: ThermalPacketRecord[];
  excludedLateWeatherPackets: WeatherPacketRecord[];
  thermalSummary: EligiblePacketSummary;
  weatherSummary: EligiblePacketSummary;
  totalEligibleCount: number;
  totalExcludedLateCount: number;
  totalMissingMeasurements: number;
  totalDuplicatePacketIds: number;
  totalInvalidTemporalRecords: number;
}

export interface CheckpointEligibilityReport {
  scenarioId: string;
  cutoffStep: number;
  cutoffMinute: number | null;
  eligibleThermalCount: number;
  excludedLateThermalCount: number;
  eligibleWeatherCount: number;
  excludedLateWeatherCount: number;
  totalEligibleCount: number;
  totalExcludedLateCount: number;
  missingMeasurementsAtCutoff: number;
  duplicatePacketIdsAtCutoff: number;
  invalidTemporalRecords: number;
}

export interface BlackoutQualityReport {
  totalRecords: number;
  validRecords: number;
  invalidRecords: number;
  duplicateRecords: number;
  missingValues: number;
  unitInconsistencies: number;
  invalidCoordinates: number;
  invalidTimestamps: number;
  delayedObservations: number;
  errorCount: number;
  warningCount: number;
  infoCount: number;
  perFile: Record<BlackoutFileKey, BlackoutFileMetadata>;
  perSourcePacketCounts: Record<string, number>;
  perScenarioPacketCounts: Record<string, { thermal: number; weather: number; total: number }>;
  perCheckpointEligibility: CheckpointEligibilityReport[];
  issues: BlackoutIssue[];
}

export interface BlackoutDatasetBundle {
  provenance: BlackoutProvenance;
  sensorSources: SensorSourceRecord[];
  scenarios: ScenarioCatalogRecord[];
  checkpoints: CheckpointRecord[];
  thermalPackets: ThermalPacketRecord[];
  weatherPackets: WeatherPacketRecord[];
  calibrationTruth: CalibrationTruthRecord[];
  qualityReport: BlackoutQualityReport;
}

export type BlackoutRawFileMap = Record<BlackoutFileKey, string>;
