import type {
  EnvDatasetAsset,
  EnvDatasetQualityReport,
  EnvValidatedDataset,
  OfflineScenarioAsset,
} from './types.ts';

function csvEscape(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) return '';
  const raw = String(value);
  const formulaSafe =
    raw.length > 0 && ['=', '+', '-', '@', '\t', '\r'].includes(raw[0])
      ? `'${raw}`
      : raw;
  if (formulaSafe.includes(',') || formulaSafe.includes('"') || formulaSafe.includes('\n') || formulaSafe.includes('\r')) {
    return `"${formulaSafe.replace(/"/g, '""')}"`;
  }
  return formulaSafe;
}

export function serializeQualityReportToJson(report: EnvDatasetQualityReport): string {
  return JSON.stringify(report, null, 2);
}

export function serializeValidationIssuesToCsv(report: EnvDatasetQualityReport): string {
  const lines = [
    'ROW_INDEX,COLUMN,TYPE,SEVERITY,RAW_VALUE,MESSAGE,ACTION_TAKEN',
  ];
  for (const issue of report.validationWarnings) {
    lines.push(
      [
        issue.rowIndex,
        csvEscape(issue.column),
        csvEscape(issue.type),
        csvEscape(issue.severity),
        csvEscape(issue.rawValue),
        csvEscape(issue.message),
        csvEscape(issue.actionTaken),
      ].join(',')
    );
  }
  return lines.join('\n');
}

export function serializeCleanedDatasetToCsv(validated: EnvValidatedDataset): string {
  const varCols = [
    'temperature',
    'humidity',
    'windSpeed',
    'windDirection',
    'precipitation',
    'vegetationMoisture',
    'fuelLoad',
    'elevation',
    'slope',
    'forestDensity',
  ] as const;

  const header = [
    'row_index',
    'status',
    'is_duplicate',
    'origin_classification',
    'timestamp_iso',
    'latitude',
    'longitude',
    'grid_x',
    'grid_y',
    ...varCols,
    'land_cover',
    'imputed_fields',
    'clamped_fields',
  ].join(',');

  const lines = [header];
  for (const r of validated.records) {
    lines.push(
      [
        r.rowIndex,
        r.status,
        r.isDuplicate,
        csvEscape(validated.provenance.originClassification),
        csvEscape(r.timestampIso),
        r.latitude ?? '',
        r.longitude ?? '',
        r.gridX ?? '',
        r.gridY ?? '',
        ...varCols.map((c) => r.values[c] ?? ''),
        csvEscape(r.landCover),
        csvEscape(r.imputedFields.join(';')),
        csvEscape(r.clampedFields.join(';')),
      ].join(',')
    );
  }
  return lines.join('\n');
}

export function serializeCleanedDatasetToJson(validated: EnvValidatedDataset): string {
  return JSON.stringify(
    {
      datasetId: validated.datasetId,
      sourceName: validated.sourceName,
      format: validated.format,
      provenance: validated.provenance,
      qualityReport: validated.qualityReport,
      records: validated.records,
    },
    null,
    2
  );
}

export function serializeScenarioBundleToJson(
  scenario: OfflineScenarioAsset,
  datasetAsset?: EnvDatasetAsset | null
): string {
  return JSON.stringify(
    {
      bundleType: 'the_fireline_offline_scenario_bundle_v1',
      exportedAt: new Date().toISOString(),
      scenario: scenario.config,
      lastResult: scenario.lastResult,
      datasetMetadata: datasetAsset
        ? {
            id: datasetAsset.id,
            name: datasetAsset.name,
            originalFilename: datasetAsset.originalFilename,
            format: datasetAsset.format,
            originClassification: datasetAsset.originClassification,
            importedAtIso: datasetAsset.importedAtIso,
            recordCount: datasetAsset.recordCount,
            mappingConfig: datasetAsset.mappingConfig,
            missingValuePolicy: datasetAsset.missingValuePolicy,
            qualityReport: datasetAsset.qualityReport,
            provenance: datasetAsset.provenance,
          }
        : null,
    },
    null,
    2
  );
}

export function serializeScenarioHistoryToCsv(scenario: OfflineScenarioAsset): string {
  const res = scenario.lastResult;
  const lines = [
    `META,scenario_id,${csvEscape(scenario.config.id)}`,
    `META,scenario_name,${csvEscape(scenario.config.name)}`,
    `META,preset_id,${csvEscape(scenario.config.presetId)}`,
    `META,seed,${csvEscape(scenario.config.seed)}`,
    `META,scenario_classification,${csvEscape(scenario.config.scenarioClassification)}`,
    `META,offline_verified,${csvEscape(res?.offlineVerified ?? false)}`,
    `META,external_ai_used,${csvEscape(res?.externalAiUsed ?? false)}`,
    `META,checksum,${csvEscape(res?.finalGridSnapshotChecksum ?? 'N/A')}`,
    '',
    'TICK,ELAPSED_MIN,ACTIVE_CELLS,BURNED_CELLS,UNBURNED_CELLS,FIREBREAK_CELLS,TOTAL_AFFECTED_HA,SPREAD_RATE_HA_HR',
  ];
  for (const pt of res?.history ?? []) {
    lines.push(
      [
        pt.tick,
        pt.elapsedMinutes,
        pt.activeCells,
        pt.burnedCells,
        pt.unburnedCells,
        pt.firebreakCells,
        pt.totalAffectedHa,
        pt.spreadRateHaPerHr,
      ].join(',')
    );
  }
  return lines.join('\n');
}
