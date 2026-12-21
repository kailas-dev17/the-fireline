import type { DecisionIntelligenceReport } from './types.ts';

function csvEscape(value: string | number | boolean | null | undefined): string {
  if (value === null || value === undefined) return '';
  const raw = String(value);
  const safe = raw.length > 0 && ['=', '+', '-', '@', '\t', '\r'].includes(raw[0]) ? `'${raw}` : raw;
  if (safe.includes(',') || safe.includes('"') || safe.includes('\n') || safe.includes('\r')) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function serializeDecisionReportToJson(report: DecisionIntelligenceReport): string {
  return JSON.stringify(
    {
      exportedAt: report.generatedAt,
      ...report,
    },
    null,
    2
  );
}

export function serializeDecisionReportToCsv(report: DecisionIntelligenceReport): string {
  const lines = [
    `META,schema,${csvEscape(report.schemaVersion)}`,
    `META,generated_at,${csvEscape(report.generatedAt)}`,
    `META,data_origin,${csvEscape(report.dataOrigin)}`,
    `META,preset_id,${csvEscape(report.liveContext.presetId)}`,
    `META,seed,${csvEscape(report.liveContext.seed)}`,
    `META,tick,${csvEscape(report.liveContext.tick)}`,
    `META,multiseed_batches,${csvEscape(report.evidenceInventory.multiSeedBatchesCount)}`,
    `META,stress_scenarios,${csvEscape(report.evidenceInventory.stressScenariosCount)}`,
    '',
    [
      'RECORD_TYPE',
      'ID',
      'CATEGORY',
      'SEVERITY_OR_OUTCOME',
      'CONFIDENCE',
      'PROVENANCE',
      'STATEMENT',
      'SUPPORTING_EVIDENCE',
      'METRICS_SUMMARY',
      'SOURCE_IDS',
      'INVALIDATION_CONDITIONS',
    ].join(','),
  ];

  for (const r of report.recommendations) {
    lines.push(
      [
        'recommendation',
        csvEscape(r.id),
        csvEscape(r.category),
        csvEscape(r.severity),
        csvEscape(r.confidence),
        csvEscape(r.provenance),
        csvEscape(r.recommendation),
        csvEscape(r.supportingEvidence),
        csvEscape(r.relevantMetrics.map((m) => `${m.label}=${m.value}`).join('; ')),
        csvEscape(r.evidenceLinks.map((e) => e.sourceId).join('; ')),
        csvEscape(r.invalidationConditions.join(' | ')),
      ].join(',')
    );
  }

  for (const f of report.strategyAnalysis.findings) {
    lines.push(
      [
        'strategy_finding',
        csvEscape(f.id),
        csvEscape(f.sourceType),
        csvEscape(f.classification),
        f.significantAtAlpha05 ? 'p<0.05_unadjusted' : 'descriptive',
        csvEscape(f.provenance),
        csvEscape(f.title),
        csvEscape(f.interpretation),
        csvEscape(`preset=${f.presetId}; pairs=${f.pairCount}; burnB=${f.burnBaseMeanHa ?? 'N/A'}; burnO=${f.burnOptMeanHa ?? 'N/A'}; medDiff=${f.burnMedianDiffHa ?? 'N/A'}; p=${f.burnPValue ?? 'N/A'}`),
        csvEscape(f.sourceBatchId),
        '',
      ].join(',')
    );
  }

  return lines.join('\n');
}
