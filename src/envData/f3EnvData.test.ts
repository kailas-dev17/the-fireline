import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { EnvDataStore } from '../../server/envDataStore.ts';
import { DEFAULT_ENV_PARAMS, ENV_PARAM_BOUNDS } from '../engine/envParams.ts';
import { initializeGrid } from '../engine/gridInit.ts';
import {
  buildEnvironmentalProvenanceRegistry,
  enrichProvenanceWithEnvScenario,
} from '../engine/provenance.ts';
import {
  serializeCleanedDatasetToCsv,
  serializeCleanedDatasetToJson,
  serializeQualityReportToJson,
  serializeScenarioBundleToJson,
  serializeScenarioHistoryToCsv,
  serializeValidationIssuesToCsv,
} from './exportUtils.ts';
import { parseEnvDataset, validateAndCleanEnvDataset } from './ingestion.ts';
import {
  buildSyntheticEnvDemoCsv,
  resolveScenarioInputsFromDataset,
} from './mapping.ts';
import { runOfflineScenarioSimulation } from './offlineRunner.ts';
import type { OfflineScenarioConfig } from './types.ts';
import {
  convertUnitValue,
  normalizeWindDirectionDeg,
  parseLandCoverLabel,
} from './units.ts';

let passed = 0;
let failed = 0;

function test(name: string, fn: () => void) {
  try {
    fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (err) {
    failed++;
    console.error(`  FAIL  ${name}`);
    console.error(`        ${err instanceof Error ? err.stack : String(err)}`);
  }
}

console.log('=== Stage F3: Environmental Data Intelligence & Offline Simulation Tests ===');

test('1. CSV ingestion supports BOM, CRLF, RFC-4180 quotes, and partial columns', () => {
  const csv = [
    '\uFEFFtimestamp,air_temperature_c,relative_humidity_pct,notes',
    '2026-08-01T10:00:00Z,34,20,"ridge, east"',
    '2026-08-01T11:00:00Z,36,18,"gusty ""afternoon"""',
  ].join('\r\n');

  const parsed = parseEnvDataset({ content: csv, sourceName: 'partial.csv' });
  assert.equal(parsed.format, 'csv');
  assert.equal(parsed.rawRows.length, 2);
  assert.equal(parsed.rawRows[0].notes, 'ridge, east');
  assert.equal(parsed.rawRows[1].notes, 'gusty "afternoon"');
  // Unknown column "notes" must never be auto-enabled
  const notesRule = parsed.suggestedMappings.find((m) => m.sourceColumn === 'notes');
  assert.equal(notesRule, undefined);
  const notesProfile = parsed.profiles.find((p) => p.column === 'notes');
  assert.equal(notesProfile?.requiresManualMapping, true);
});

test('2. JSON ingestion supports arrays, wrapped observations, nested objects, and rejects malformed JSON', () => {
  const wrapped = JSON.stringify({
    observations: [
      { timestamp: '2026-08-01T12:00:00Z', weather: { temp_c: 31, rh_pct: 25 }, wind_speed_kmh: 22 },
      { timestamp: '2026-08-01T13:00:00Z', weather: { temp_c: 33, rh_pct: 21 }, wind_speed_kmh: 28 },
    ],
  });
  const parsed = parseEnvDataset({ content: wrapped, sourceName: 'obs.json' });
  assert.equal(parsed.format, 'json');
  assert.equal(parsed.rawRows.length, 2);
  assert.ok(parsed.headers.includes('weather_temp_c'));

  const single = JSON.stringify({ temperature_c: 29, humidity_pct: 40 });
  const parsedSingle = parseEnvDataset({ content: single, format: 'json', sourceName: 'single.json' });
  assert.equal(parsedSingle.rawRows.length, 1);

  assert.throws(() => parseEnvDataset({ content: '{ bad json', format: 'json', sourceName: 'broken.json' }));
});

test('3. Unit conversions and land-cover alias normalization are exact', () => {
  assert.ok(Math.abs(convertUnitValue(95, 'F', 'C').value - 35) < 0.01);
  assert.ok(Math.abs(convertUnitValue(300.15, 'K', 'C').value - 27) < 0.01);
  assert.ok(Math.abs(convertUnitValue(10, 'ms', 'kmh').value - 36) < 0.01);
  assert.ok(Math.abs(convertUnitValue(10, 'mph', 'kmh').value - 16.0934) < 0.01);
  assert.ok(Math.abs(convertUnitValue(0.25, 'fraction', 'pct').value - 25) < 0.01);
  assert.ok(Math.abs(convertUnitValue(1000, 'ft', 'm').value - 304.8) < 0.01);
  assert.ok(Math.abs(convertUnitValue(2, 'in', 'mm').value - 50.8) < 0.01);

  const wrapped360 = normalizeWindDirectionDeg(360);
  assert.equal(wrapped360.value, 0);
  assert.equal(wrapped360.normalized, true);

  assert.equal(parseLandCoverLabel('dry_chaparral_scrub'), 'chaparral');
  assert.equal(parseLandCoverLabel('Conifer Forest'), 'pine_forest');
  assert.equal(parseLandCoverLabel('unknown_biome'), null);
});

test('4. Quality validation detects missing values, duplicates, impossible/suspicious ranges, invalid dates/coords, mixed units, and bad categories', () => {
  const dirtyCsv = [
    'timestamp,latitude,longitude,grid_x,grid_y,temperature_c,humidity_pct,wind_speed_kmh,land_cover',
    '2026-08-01T10:00:00Z,39.1,-120.4,10,12,30 C,120,25,pine_forest',
    '2026-08-01T10:00:00Z,39.1,-120.4,10,12,30 C,120,25,pine_forest', // duplicate
    'not-a-date,95,-120.4,80,12,85 F,N/A,abc,unknown_biome', // invalid ts, lat, gridX, mixed unit, missing RH, invalid wind, bad category
    '2026-08-01T11:00:00Z,39.2,-120.5,11,13,55,20,30,grassland', // suspicious temp 55°C
  ].join('\n');

  const parsed = parseEnvDataset({ content: dirtyCsv, format: 'csv', sourceName: 'dirty.csv' });
  // Mixed-unit temperature_c must NOT be auto-enabled without confirmation
  const tempRule = parsed.suggestedMappings.find((m) => m.sourceColumn === 'temperature_c');
  assert.equal(tempRule, undefined);
  // Explicitly confirm temperature_c mapping to validate suspicious_range (55°C > simMax 50°C)
  const confirmedMappings = [
    ...parsed.suggestedMappings,
    { sourceColumn: 'temperature_c', targetVariable: 'temperature' as const, sourceUnit: 'C' as const, enabled: true },
  ];
  const validatedFlag = validateAndCleanEnvDataset({
    parsed,
    mappings: confirmedMappings,
    missingValuePolicy: 'flag_only',
    originClassification: 'unknown',
  });

  // Never silently discards rows
  assert.equal(validatedFlag.records.length, 4);
  assert.equal(validatedFlag.qualityReport.duplicateCount, 1);
  const issueTypes = new Set(validatedFlag.qualityReport.validationWarnings.map((w) => w.type));
  assert.ok(issueTypes.has('duplicate_record'), 'expected duplicate_record');
  assert.ok(issueTypes.has('impossible_range'), 'expected impossible_range');
  assert.ok(issueTypes.has('suspicious_range'), 'expected suspicious_range');
  assert.ok(issueTypes.has('invalid_timestamp'), 'expected invalid_timestamp');
  assert.ok(issueTypes.has('malformed_coordinate'), 'expected malformed_coordinate');
  assert.ok(issueTypes.has('invalid_numeric'), 'expected invalid_numeric');
  assert.ok(issueTypes.has('missing_value'), 'expected missing_value');
  assert.ok(issueTypes.has('inconsistent_unit'), 'expected inconsistent_unit');
  assert.ok(issueTypes.has('inconsistent_category'), 'expected inconsistent_category');
  assert.ok(validatedFlag.qualityReport.missingValuePctByColumn.humidity_pct > 0);

  // Impute median marks repaired rows & logs transformation
  const validatedImputed = validateAndCleanEnvDataset({
    parsed,
    mappings: parsed.suggestedMappings,
    missingValuePolicy: 'impute_median',
    originClassification: 'unknown',
  });
  const row3 = validatedImputed.records[2];
  assert.ok(row3.imputedFields.includes('humidity'));
  assert.ok(validatedImputed.qualityReport.transformations.some((t) => t.stage === 'imputation'));
});

test('5. Insufficient spatial & temporal coverage warnings trigger for single point without timestamp', () => {
  const csv = 'temperature_c,humidity_pct\n30,22';
  const parsed = parseEnvDataset({ content: csv, format: 'csv', sourceName: 'tiny.csv' });
  const validated = validateAndCleanEnvDataset({
    parsed,
    mappings: parsed.suggestedMappings,
    missingValuePolicy: 'flag_only',
    originClassification: 'unknown',
  });
  const types = new Set(validated.qualityReport.validationWarnings.map((w) => w.type));
  assert.ok(types.has('insufficient_spatial_coverage'));
  assert.ok(types.has('insufficient_temporal_coverage'));
  assert.equal(validated.qualityReport.coverage.spatial.sufficient, false);
  assert.equal(validated.qualityReport.coverage.temporal.sufficient, false);
});

test('6. Provenance strictly distinguishes synthetic, observed, derived, imputed, and missing defaults', () => {
  const demoCsv = buildSyntheticEnvDemoCsv();
  const parsed = parseEnvDataset({ content: demoCsv, format: 'csv', sourceName: 'synthetic_demo.csv' });
  const validated = validateAndCleanEnvDataset({
    parsed,
    mappings: parsed.suggestedMappings,
    missingValuePolicy: 'flag_only',
    originClassification: 'synthetic',
    sourceDescription: 'Built-in synthetic test CSV',
  });
  const resolved = resolveScenarioInputsFromDataset({
    dataset: validated,
    mappings: parsed.suggestedMappings,
    presetId: 'cedar_ridge',
    seed: 104729,
    baseParams: DEFAULT_ENV_PARAMS,
    aggregationStrategy: 'mean',
  });

  // temperature, humidity, wind come from synthetic CSV; slope/elevation are derived
  assert.equal(resolved.paramSources.temperatureC.originClassification, 'synthetic');
  assert.equal(resolved.paramSources.terrainSlopeFactor.originClassification, 'derived');
  // Must NOT claim observed!
  assert.notEqual(resolved.scenarioClassification, 'observed');
  assert.equal(resolved.scenarioClassification, 'mixed');

  const grid = initializeGrid('cedar_ridge', 104729);
  const reg = buildEnvironmentalProvenanceRegistry(grid, resolved.params);
  const enriched = enrichProvenanceWithEnvScenario(reg, {
    datasetId: validated.datasetId,
    originalFilename: validated.sourceName,
    importedAtIso: parsed.importedAtIso,
    paramSources: resolved.paramSources,
  });
  assert.equal(enriched.length, reg.length);
  const envEntry = enriched.find((e) => e.inputId === 'ambient_temperature');
  assert.ok(envEntry, 'expected enriched provenance entry for ambient_temperature');
  assert.equal(envEntry.sourceCategory, 'synthetic_procedural');
});

test('7. Bounds enforcement clamps extreme inputs strictly to ENV_PARAM_BOUNDS', () => {
  const extremeCsv = 'temperature_c,humidity_pct,wind_speed_kmh,vegetation_moisture_pct\n58,6,200,5';
  const parsed = parseEnvDataset({ content: extremeCsv, format: 'csv', sourceName: 'extreme.csv' });
  const validated = validateAndCleanEnvDataset({
    parsed,
    mappings: parsed.suggestedMappings,
    missingValuePolicy: 'flag_only',
    originClassification: 'synthetic',
  });
  const resolved = resolveScenarioInputsFromDataset({
    dataset: validated,
    mappings: parsed.suggestedMappings,
    presetId: 'cedar_ridge',
    seed: 42,
    baseParams: DEFAULT_ENV_PARAMS,
  });

  assert.equal(resolved.params.temperatureC, ENV_PARAM_BOUNDS.temperatureC.max);
  assert.equal(resolved.params.windSpeedKmh, ENV_PARAM_BOUNDS.windSpeedKmh.max);
  assert.ok(resolved.params.humidityPct >= ENV_PARAM_BOUNDS.humidityPct.min);
});

test('8. Imported datasets genuinely drive CA fire spread, spatial overrides, and temporal playback offline', () => {
  const hotDryCsv = [
    'timestamp,grid_x,grid_y,temperature_c,humidity_pct,wind_speed_kmh,wind_direction_deg,vegetation_moisture_pct,fuel_load',
    '2026-08-14T12:00:00Z,32,32,44,10,50,270,8,0.95',
    '2026-08-14T13:00:00Z,33,32,45,8,55,270,7,0.95',
  ].join('\n');
  const coolWetCsv = [
    'timestamp,grid_x,grid_y,temperature_c,humidity_pct,wind_speed_kmh,wind_direction_deg,vegetation_moisture_pct,fuel_load',
    '2026-08-14T12:00:00Z,32,32,14,82,4,90,62,0.2',
    '2026-08-14T13:00:00Z,33,32,13,86,2,90,68,0.2',
  ].join('\n');

  const buildCfgAndInputs = (csv: string, name: string, temporalMode: 'static_aggregated' | 'step_sequence') => {
    const parsed = parseEnvDataset({ content: csv, format: 'csv', sourceName: name });
    const validated = validateAndCleanEnvDataset({
      parsed,
      mappings: parsed.suggestedMappings,
      missingValuePolicy: 'flag_only',
      originClassification: 'synthetic',
    });
    const resolved = resolveScenarioInputsFromDataset({
      dataset: validated,
      mappings: parsed.suggestedMappings,
      presetId: 'cedar_ridge',
      seed: 104729,
      baseParams: DEFAULT_ENV_PARAMS,
    });
    const config: OfflineScenarioConfig = {
      id: `SCEN-TEST-${name}`,
      name,
      description: 'Test scenario',
      presetId: 'cedar_ridge',
      seed: 104729,
      durationSteps: 20,
      initialIgnition: { x: 24, y: 24 },
      baseParams: DEFAULT_ENV_PARAMS,
      resolvedParams: resolved.params,
      datasetAssetId: parsed.datasetId,
      datasetName: name,
      mappingConfig: parsed.suggestedMappings,
      missingValuePolicy: 'flag_only',
      aggregationStrategy: 'mean',
      temporalMode,
      deriveMoistureFromPrecipitation: false,
      deriveElevationOffset: true,
      originClassification: 'synthetic',
      scenarioClassification: resolved.scenarioClassification,
      paramSources: resolved.paramSources,
      spatialOverrideCount: resolved.spatialOverrides.length,
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
    return { config, resolved };
  };

  const hot = buildCfgAndInputs(hotDryCsv, 'hot.csv', 'static_aggregated');
  const cool = buildCfgAndInputs(coolWetCsv, 'cool.csv', 'static_aggregated');

  const resHot1 = runOfflineScenarioSimulation({ config: hot.config, resolvedInputs: hot.resolved });
  const resHot2 = runOfflineScenarioSimulation({ config: hot.config, resolvedInputs: hot.resolved });
  const resCool = runOfflineScenarioSimulation({ config: cool.config, resolvedInputs: cool.resolved });

  // Deterministic checksum repeatability
  assert.equal(resHot1.finalGridSnapshotChecksum, resHot2.finalGridSnapshotChecksum);
  assert.equal(resHot1.finalMetrics.totalAffectedHa, resHot2.finalMetrics.totalAffectedHa);

  // Offline zero-AI flags
  assert.equal(resHot1.offlineVerified, true);
  assert.equal(resHot1.externalAiUsed, false);

  // Spatial overrides applied
  assert.equal(resHot1.spatialOverridesApplied, 2);

  // Hot/dry/windy burns strictly more area than cool/wet/calm
  assert.ok(
    resHot1.finalMetrics.totalAffectedHa > resCool.finalMetrics.totalAffectedHa,
    `Expected hot (${resHot1.finalMetrics.totalAffectedHa} ha) > cool (${resCool.finalMetrics.totalAffectedHa} ha)`
  );

  // Temporal playback executes cleanly with step_sequence mode
  const hotSeq = buildCfgAndInputs(hotDryCsv, 'hot_seq.csv', 'step_sequence');
  const resSeq = runOfflineScenarioSimulation({ config: hotSeq.config, resolvedInputs: hotSeq.resolved });
  assert.equal(resSeq.temporalModeUsed, 'step_sequence');
});

test('9. EnvDataStore persists/reloads/deletes without duplicating rawContent inside scenarios', () => {
  const tmpFile = path.join(os.tmpdir(), `fireline-env-test-${Date.now()}.json`);
  try {
    const store = new EnvDataStore(tmpFile);
    const demoCsv = buildSyntheticEnvDemoCsv();
    const parsed = parseEnvDataset({ content: demoCsv, format: 'csv', sourceName: 'demo.csv' });
    const validated = validateAndCleanEnvDataset({
      parsed,
      mappings: parsed.suggestedMappings,
      missingValuePolicy: 'flag_only',
      originClassification: 'synthetic',
    });
    const resolved = resolveScenarioInputsFromDataset({
      dataset: validated,
      mappings: parsed.suggestedMappings,
      presetId: 'cedar_ridge',
      seed: 7,
      baseParams: DEFAULT_ENV_PARAMS,
    });

    store.upsertDataset({
      id: parsed.datasetId,
      name: 'demo.csv',
      originalFilename: 'demo.csv',
      format: 'csv',
      sourceDescription: 'Synthetic test dataset',
      originClassification: 'synthetic',
      importedAtIso: parsed.importedAtIso,
      rawContent: demoCsv,
      recordCount: validated.records.length,
      mappingConfig: parsed.suggestedMappings,
      missingValuePolicy: 'flag_only',
      qualityReport: validated.qualityReport,
      provenance: validated.provenance,
    });

    const config: OfflineScenarioConfig = {
      id: 'SCEN-STORE-1',
      name: 'Stored Demo Scenario',
      description: 'Persistence check',
      presetId: 'cedar_ridge',
      seed: 7,
      durationSteps: 10,
      initialIgnition: { x: 24, y: 24 },
      baseParams: DEFAULT_ENV_PARAMS,
      resolvedParams: resolved.params,
      datasetAssetId: parsed.datasetId,
      datasetName: 'demo.csv',
      mappingConfig: parsed.suggestedMappings,
      missingValuePolicy: 'flag_only',
      aggregationStrategy: 'mean',
      temporalMode: 'static_aggregated',
      deriveMoistureFromPrecipitation: false,
      deriveElevationOffset: true,
      originClassification: 'synthetic',
      scenarioClassification: resolved.scenarioClassification,
      paramSources: resolved.paramSources,
      spatialOverrideCount: resolved.spatialOverrides.length,
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
    const result = runOfflineScenarioSimulation({ config, resolvedInputs: resolved });
    store.upsertScenario({ config, lastResult: result });

    // Reload from disk via a fresh store instance
    const reloaded = new EnvDataStore(tmpFile);
    const ds = reloaded.getDataset(parsed.datasetId);
    const sc = reloaded.getScenario('SCEN-STORE-1');
    assert.ok(ds);
    assert.ok(sc);
    assert.equal(ds.rawContent, demoCsv);
    assert.equal(sc.config.datasetAssetId, parsed.datasetId);
    assert.equal('rawContent' in sc.config, false);
    assert.equal(sc.lastResult?.finalGridSnapshotChecksum, result.finalGridSnapshotChecksum);

    assert.equal(reloaded.removeScenario('SCEN-STORE-1').deleted, true);
    assert.equal(reloaded.removeDataset(parsed.datasetId).deleted, true);
    assert.equal(reloaded.list().datasets.length, 0);
  } finally {
    if (fs.existsSync(tmpFile)) fs.unlinkSync(tmpFile);
  }
});

test('10. CSV/JSON exports include provenance and neutralize CSV formula injection', () => {
  const csv = 'timestamp,temperature_c,land_cover\n2026-08-01T10:00:00Z,32,=cmd|calc';
  const parsed = parseEnvDataset({ content: csv, format: 'csv', sourceName: 'inject.csv' });
  const validated = validateAndCleanEnvDataset({
    parsed,
    mappings: parsed.suggestedMappings,
    missingValuePolicy: 'flag_only',
    originClassification: 'unknown',
  });
  const resolved = resolveScenarioInputsFromDataset({
    dataset: validated,
    mappings: parsed.suggestedMappings,
    presetId: 'cedar_ridge',
    seed: 1,
    baseParams: DEFAULT_ENV_PARAMS,
  });

  const issuesCsv = serializeValidationIssuesToCsv(validated.qualityReport);
  assert.ok(issuesCsv.includes("'=cmd|calc"), 'formula injection prefix must be neutralized');

  const cleanedCsv = serializeCleanedDatasetToCsv(validated);
  assert.ok(cleanedCsv.includes('origin_classification'));
  const cleanedJson = JSON.parse(serializeCleanedDatasetToJson(validated));
  assert.equal(cleanedJson.provenance.datasetId, validated.datasetId);
  const qualityJson = JSON.parse(serializeQualityReportToJson(validated.qualityReport));
  assert.equal(qualityJson.totalRecords, 1);

  const config: OfflineScenarioConfig = {
    id: 'SCEN-EXP-1',
    name: 'Export Test',
    description: 'Check exports',
    presetId: 'cedar_ridge',
    seed: 1,
    durationSteps: 5,
    initialIgnition: { x: 24, y: 24 },
    baseParams: DEFAULT_ENV_PARAMS,
    resolvedParams: resolved.params,
    datasetAssetId: null,
    datasetName: null,
    mappingConfig: parsed.suggestedMappings,
    missingValuePolicy: 'flag_only',
    aggregationStrategy: 'mean',
    temporalMode: 'static_aggregated',
    deriveMoistureFromPrecipitation: false,
    deriveElevationOffset: true,
    originClassification: 'unknown',
    scenarioClassification: resolved.scenarioClassification,
    paramSources: resolved.paramSources,
    spatialOverrideCount: 0,
    createdAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
  };
  const result = runOfflineScenarioSimulation({ config, resolvedInputs: resolved });
  const bundle = JSON.parse(serializeScenarioBundleToJson({ config, lastResult: result }));
  assert.equal(bundle.lastResult.offlineVerified, true);
  assert.equal(bundle.lastResult.externalAiUsed, false);

  const historyCsv = serializeScenarioHistoryToCsv({ config, lastResult: result });
  assert.ok(historyCsv.includes('TICK,ELAPSED_MIN'));
  assert.ok(historyCsv.includes('META,offline_verified,true'));
});

console.log(`\nResult: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
