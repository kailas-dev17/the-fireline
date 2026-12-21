import type { StressTestBatchRecord } from './types.ts';

function csvEscape(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) return '';
  const raw = String(value);
  const safe = raw.length > 0 && ['=', '+', '-', '@', '\t', '\r'].includes(raw[0]) ? `'${raw}` : raw;
  if (safe.includes(',') || safe.includes('"') || safe.includes('\n') || safe.includes('\r')) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function serializeStressBatchToJson(batch: StressTestBatchRecord): string {
  return JSON.stringify(
    {
      schema: 'the_fireline_f5_stress_batch_v1',
      exportedAt: new Date().toISOString(),
      ...batch,
    },
    null,
    2
  );
}

export function serializeStressBatchToCsv(batch: StressTestBatchRecord): string {
  const lines = [
    `META,batch_id,${csvEscape(batch.id)}`,
    `META,batch_name,${csvEscape(batch.name)}`,
    `META,suite_type,${csvEscape(batch.suiteType)}`,
    `META,data_origin,${csvEscape(batch.dataOrigin)}`,
    `META,created_at,${csvEscape(batch.createdAt)}`,
    `META,caveat,${csvEscape(batch.multipleComparisonsCaveat)}`,
    '',
    [
      'SCENARIO_ID',
      'SCENARIO_NAME',
      'CATEGORY',
      'PRESET_ID',
      'FLEET_PRESET',
      'SUPPRESSION_UNITS',
      'WATER_CAPACITY',
      'BASE_SEED',
      'PAIRS',
      'DURATION_STEPS',
      'IGNITION_POINTS',
      'PROVENANCE',
      'STATUS',
      'BASE_CONTAINED',
      'OPT_CONTAINED',
      'BURN_MED_DIFF_HA',
      'BURN_P_VALUE',
      'WATER_MED_DIFF',
      'DUP_MED_DIFF',
      'PRED_PRECISION',
      'PRED_RECALL',
      'PRED_F1',
      'WARNINGS_COUNT',
      'WARNING_CODES',
    ].join(','),
  ];

  for (const r of batch.runs) {
    const burnM = r.metricSummaries.find((m) => m.key === 'totalBurnedAreaHa');
    const waterM = r.metricSummaries.find((m) => m.key === 'totalWaterConsumed');
    const dupM = r.coordinationMetricSummaries.find((m) => m.key === 'duplicateAssignments');
    const pe = r.predictiveEval;

    lines.push(
      [
        csvEscape(r.scenarioId),
        csvEscape(r.scenarioName),
        csvEscape(r.category),
        csvEscape(r.presetId),
        csvEscape(r.fleetSummary.fleetPreset),
        r.fleetSummary.suppressionUnits,
        r.fleetSummary.totalWaterCapacity,
        r.baseSeed,
        r.completedPairs,
        r.durationSteps,
        r.ignitionConfig.totalIgnitionPoints,
        csvEscape(r.datasetProvenance.origin),
        csvEscape(r.status),
        r.containmentContingency.baselineContainedCount,
        r.containmentContingency.optimizedContainedCount,
        burnM?.medianDiff ?? 'N/A',
        burnM?.wilcoxonTest.pValue ?? 'N/A',
        waterM?.medianDiff ?? 'N/A',
        dupM?.medianDiff ?? 'N/A',
        pe?.precision ?? 'N/A',
        pe?.recall ?? 'N/A',
        pe?.f1 ?? 'N/A',
        r.warnings.length,
        csvEscape(r.warnings.map((w) => w.code).join(';')),
      ].join(',')
    );
  }

  return lines.join('\n');
}
