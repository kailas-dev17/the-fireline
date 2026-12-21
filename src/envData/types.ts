import type {
  EnvironmentalParams,
  GridPoint,
  SimulationHistoryPoint,
  SimulationMetrics,
  TerrainPresetId,
  VegetationType,
} from '../types/fireline.ts';

export type EnvVariableKey =
  | 'temperature'
  | 'humidity'
  | 'windSpeed'
  | 'windDirection'
  | 'precipitation'
  | 'vegetationMoisture'
  | 'fuelLoad'
  | 'elevation'
  | 'slope'
  | 'landCover'
  | 'forestDensity'
  | 'timestamp'
  | 'latitude'
  | 'longitude'
  | 'gridX'
  | 'gridY';

export type EnvUnit =
  | 'C'
  | 'F'
  | 'K'
  | 'kmh'
  | 'ms'
  | 'mph'
  | 'deg'
  | 'pct'
  | 'fraction'
  | 'mm'
  | 'in'
  | 'm'
  | 'ft'
  | 'ratio'
  | 'category'
  | 'iso_timestamp'
  | 'decimal_deg'
  | 'grid_index'
  | 'unknown';

export type EnvOriginClassification =
  | 'observed'
  | 'synthetic'
  | 'derived'
  | 'estimated_imputed'
  | 'missing'
  | 'unknown';

export type EnvDatasetFormat = 'csv' | 'json';

export type EnvMissingValuePolicy = 'flag_only' | 'impute_median';

export type EnvAggregationStrategy = 'mean' | 'median' | 'latest' | 'peak_risk';

export type EnvTemporalMode = 'static_aggregated' | 'step_sequence';

export type EnvValidationIssueType =
  | 'missing_value'
  | 'duplicate_record'
  | 'invalid_numeric'
  | 'impossible_range'
  | 'suspicious_range'
  | 'inconsistent_unit'
  | 'invalid_timestamp'
  | 'malformed_coordinate'
  | 'inconsistent_category'
  | 'insufficient_spatial_coverage'
  | 'insufficient_temporal_coverage'
  | 'ambiguous_field';

export type EnvIssueSeverity = 'info' | 'warning' | 'error';

export interface EnvValidationIssue {
  rowIndex: number; // 1-based row number, or 0 for dataset-level issues
  column: string;
  type: EnvValidationIssueType;
  severity: EnvIssueSeverity;
  rawValue: string;
  message: string;
  actionTaken: string;
}

export interface EnvColumnProfile {
  column: string;
  nonEmptyCount: number;
  missingCount: number;
  missingPct: number;
  numericCount: number;
  distinctCount: number;
  sampleValues: string[];
  detectedType: 'numeric' | 'string' | 'timestamp' | 'mixed' | 'empty';
  detectedUnit: EnvUnit;
  unitInconsistent: boolean;
  suggestedVariable: EnvVariableKey | null;
  confidence: 'high' | 'medium' | 'none';
  requiresManualMapping: boolean;
  mappingNote: string;
}

export interface EnvVariableMappingRule {
  sourceColumn: string;
  targetVariable: EnvVariableKey;
  sourceUnit: EnvUnit;
  enabled: boolean;
  originNote?: string;
}

export interface EnvTransformationLogEntry {
  stage: 'parse' | 'validation' | 'unit_conversion' | 'imputation' | 'bounds_clamp' | 'aggregation' | 'derivation';
  field: string;
  sourceColumn?: string;
  description: string;
  affectedCount: number;
  exampleBefore?: string;
  exampleAfter?: string;
}

export interface EnvCleanedRecord {
  rowIndex: number;
  status: 'valid' | 'repaired' | 'invalid';
  isDuplicate: boolean;
  timestampIso: string | null;
  latitude: number | null;
  longitude: number | null;
  gridX: number | null;
  gridY: number | null;
  values: Partial<Record<Exclude<EnvVariableKey, 'landCover' | 'timestamp' | 'latitude' | 'longitude' | 'gridX' | 'gridY'>, number | null>>;
  landCover: VegetationType | null;
  rawValues: Record<string, string>;
  imputedFields: string[];
  clampedFields: string[];
  issues: EnvValidationIssue[];
}

export interface EnvCoverageSummary {
  spatial: {
    hasGeoCoordinates: boolean;
    hasGridCoordinates: boolean;
    uniqueGeoPoints: number;
    uniqueGridPoints: number;
    latMin: number | null;
    latMax: number | null;
    lonMin: number | null;
    lonMax: number | null;
    sufficient: boolean;
  };
  temporal: {
    hasTimestamps: boolean;
    validTimestampCount: number;
    earliestIso: string | null;
    latestIso: string | null;
    spanHours: number | null;
    sufficient: boolean;
  };
}

export interface EnvDatasetQualityReport {
  datasetId: string;
  sourceName: string;
  format: EnvDatasetFormat;
  generatedAt: string;
  totalRecords: number;
  validRecords: number;
  repairedRecords: number;
  invalidRecords: number;
  duplicateCount: number;
  missingValuePctByColumn: Record<string, number>;
  detectedUnits: Record<string, EnvUnit>;
  validationWarnings: EnvValidationIssue[];
  totalIssuesCount: number;
  fieldsRequiringManualMapping: string[];
  coverage: EnvCoverageSummary;
  transformations: EnvTransformationLogEntry[];
  missingValuePolicy: EnvMissingValuePolicy;
}

export interface EnvDatasetProvenance {
  datasetId: string;
  originalFilename: string;
  sourceDescription: string;
  originClassification: Exclude<EnvOriginClassification, 'missing'>;
  importedAtIso: string;
  format: EnvDatasetFormat;
  originalUnits: Record<string, EnvUnit>;
  recordTimestampRange: {
    earliestIso: string | null;
    latestIso: string | null;
  };
  appliedTransformations: EnvTransformationLogEntry[];
  validationStatus: 'valid' | 'valid_with_warnings' | 'has_errors';
  limitations: string[];
}

export interface EnvParsedDataset {
  datasetId: string;
  sourceName: string;
  format: EnvDatasetFormat;
  headers: string[];
  rawRows: Record<string, string>[];
  rawContent: string;
  profiles: EnvColumnProfile[];
  suggestedMappings: EnvVariableMappingRule[];
  importedAtIso: string;
}

export interface EnvValidatedDataset {
  datasetId: string;
  sourceName: string;
  format: EnvDatasetFormat;
  records: EnvCleanedRecord[];
  qualityReport: EnvDatasetQualityReport;
  provenance: EnvDatasetProvenance;
}

export type EnvParamSourceKind = 'supplied' | 'derived' | 'estimated_imputed' | 'defaulted';

export interface EnvParamProvenanceEntry {
  paramKey: keyof EnvironmentalParams;
  value: number;
  unit: string;
  sourceKind: EnvParamSourceKind;
  originClassification: EnvOriginClassification;
  sourceColumn: string | null;
  originalUnit: EnvUnit | null;
  aggregationUsed: EnvAggregationStrategy | 'preset_default' | 'derived_rule' | 'step_sequence';
  note: string;
}

export interface EnvResolvedScenarioInputs {
  params: EnvironmentalParams;
  paramSources: Record<keyof EnvironmentalParams, EnvParamProvenanceEntry>;
  spatialOverrides: Array<{
    x: number;
    y: number;
    elevationM?: number;
    fuelLoad?: number;
    landCover?: VegetationType;
    moistureFrac?: number;
  }>;
  temporalSequence: Array<{
    stepIndex: number;
    timestampIso: string | null;
    params: EnvironmentalParams;
  }>;
  scenarioClassification: 'observed' | 'synthetic' | 'mixed' | 'preset_default';
  transformations: EnvTransformationLogEntry[];
  limitations: string[];
}

export interface EnvDatasetAsset {
  id: string;
  name: string;
  originalFilename: string;
  format: EnvDatasetFormat;
  sourceDescription: string;
  originClassification: Exclude<EnvOriginClassification, 'missing'>;
  importedAtIso: string;
  /** Stored once to avoid redundant copies; cleaned records are deterministically rebuilt using mappingConfig + missingValuePolicy. */
  rawContent: string;
  recordCount: number;
  mappingConfig: EnvVariableMappingRule[];
  missingValuePolicy: EnvMissingValuePolicy;
  qualityReport: EnvDatasetQualityReport;
  provenance: EnvDatasetProvenance;
}

export interface OfflineScenarioConfig {
  id: string;
  name: string;
  description: string;
  presetId: TerrainPresetId;
  seed: number;
  durationSteps: number;
  initialIgnition: GridPoint;
  baseParams: EnvironmentalParams;
  resolvedParams: EnvironmentalParams;
  datasetAssetId: string | null;
  datasetName: string | null;
  mappingConfig: EnvVariableMappingRule[];
  missingValuePolicy: EnvMissingValuePolicy;
  aggregationStrategy: EnvAggregationStrategy;
  temporalMode: EnvTemporalMode;
  deriveMoistureFromPrecipitation: boolean;
  deriveElevationOffset: boolean;
  originClassification: Exclude<EnvOriginClassification, 'missing'>;
  scenarioClassification: 'observed' | 'synthetic' | 'mixed' | 'preset_default';
  paramSources: Record<keyof EnvironmentalParams, EnvParamProvenanceEntry>;
  spatialOverrideCount: number;
  createdAt: string;
  updatedAt: string;
}

export interface OfflineScenarioRunResult {
  scenarioId: string;
  runAt: string;
  runtimeMs: number;
  presetId: TerrainPresetId;
  seed: number;
  durationSteps: number;
  finalTick: number;
  offlineVerified: true;
  externalAiUsed: false;
  temporalModeUsed: EnvTemporalMode;
  scenarioClassification: 'observed' | 'synthetic' | 'mixed' | 'preset_default';
  paramsUsed: EnvironmentalParams;
  finalMetrics: SimulationMetrics;
  history: SimulationHistoryPoint[];
  finalGridSnapshotChecksum: number;
  paramSources: Record<keyof EnvironmentalParams, EnvParamProvenanceEntry>;
  spatialOverridesApplied: number;
  limitations: string[];
}

export interface OfflineScenarioAsset {
  config: OfflineScenarioConfig;
  lastResult: OfflineScenarioRunResult | null;
}

export interface PersistedEnvDataState {
  schemaVersion: number;
  datasets: EnvDatasetAsset[];
  scenarios: OfflineScenarioAsset[];
  lastUpdatedAt: string;
}
