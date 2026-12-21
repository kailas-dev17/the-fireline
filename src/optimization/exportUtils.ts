import type { ExperimentRecord, MultiSeedExperimentRecord } from './types.ts';

function csvEscape(val: unknown): string {
  if (val === null || val === undefined) return '';
  const str = String(val);
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function serializeExperimentToJson(record: ExperimentRecord): string {
  return JSON.stringify(record, null, 2);
}

export function serializeExperimentToCsv(record: ExperimentRecord): string {
  const lines: string[] = [];

  // Summary metadata header
  lines.push('SECTION,KEY,VALUE');
  lines.push(`META,experiment_id,${csvEscape(record.id)}`);
  lines.push(`META,name,${csvEscape(record.config.name)}`);
  lines.push(`META,created_at,${csvEscape(record.createdAt)}`);
  lines.push(`META,data_origin,${csvEscape(record.dataOrigin)}`);
  lines.push(`META,preset_id,${csvEscape(record.config.presetId)}`);
  lines.push(`META,seed,${csvEscape(record.config.seed)}`);
  lines.push(`META,duration_steps,${csvEscape(record.config.durationSteps)}`);
  lines.push(`META,ignition_xy,${csvEscape(`${record.config.initialIgnition.x},${record.config.initialIgnition.y}`)}`);
  lines.push(`META,controlled_verified,${csvEscape(record.comparison.controlledConditionsVerified)}`);
  lines.push(`META,verdict,${csvEscape(record.comparison.overallVerdict)}`);
  lines.push('');

  // Side-by-side metric comparison table
  lines.push('METRIC,UNIT,BASELINE,OPTIMIZED,DELTA_OPT_MINUS_BASE,RELATIVE_IMPROVEMENT_PCT,INTERPRETATION');
  for (const row of record.comparison.comparisons) {
    lines.push(
      [
        csvEscape(row.label),
        csvEscape(row.unit),
        csvEscape(row.baselineValue ?? 'N/A'),
        csvEscape(row.optimizedValue ?? 'N/A'),
        csvEscape(row.delta ?? 'N/A'),
        csvEscape(row.relativeImprovementPct !== null ? `${row.relativeImprovementPct}%` : 'N/A'),
        csvEscape(row.interpretation),
      ].join(',')
    );
  }
  lines.push('');

  // Per-step time series comparison
  lines.push(
    'TICK,ELAPSED_MIN,BASE_AFFECTED_HA,OPT_AFFECTED_HA,BASE_BURNING,OPT_BURNING,BASE_WATER_USED,OPT_WATER_USED,BASE_DIST_KM,OPT_DIST_KM,BASE_SUPPRESSIONS,OPT_SUPPRESSIONS'
  );
  const maxLen = Math.max(record.baseline.timeSeries.length, record.optimized.timeSeries.length);
  for (let i = 0; i < maxLen; i++) {
    const b = record.baseline.timeSeries[i];
    const o = record.optimized.timeSeries[i];
    const tick = b?.tick ?? o?.tick ?? i;
    const elapsed = b?.elapsedMinutes ?? o?.elapsedMinutes ?? i * 10;
    lines.push(
      [
        tick,
        elapsed,
        b?.totalAffectedHa ?? '',
        o?.totalAffectedHa ?? '',
        b?.burningCells ?? '',
        o?.burningCells ?? '',
        b?.cumulativeWaterConsumed ?? '',
        o?.cumulativeWaterConsumed ?? '',
        b?.cumulativeTravelDistanceKm ?? '',
        o?.cumulativeTravelDistanceKm ?? '',
        b?.cumulativeSuppressions ?? '',
        o?.cumulativeSuppressions ?? '',
      ].join(',')
    );
  }

  return lines.join('\n');
}

export function serializeMultiSeedToJson(record: MultiSeedExperimentRecord): string {
  return JSON.stringify(record, null, 2);
}

export function serializeMultiSeedToCsv(record: MultiSeedExperimentRecord): string {
  const lines: string[] = [];

  lines.push('SECTION,KEY,VALUE');
  lines.push(`META,batch_id,${csvEscape(record.id)}`);
  lines.push(`META,name,${csvEscape(record.config.name)}`);
  lines.push(`META,created_at,${csvEscape(record.createdAt)}`);
  lines.push(`META,data_origin,${csvEscape(record.dataOrigin)}`);
  lines.push(`META,preset_id,${csvEscape(record.config.baseConfig.presetId)}`);
  lines.push(`META,base_seed,${csvEscape(record.config.baseSeed)}`);
  lines.push(`META,pair_count,${csvEscape(record.config.pairCount)}`);
  lines.push(`META,completed_pairs,${csvEscape(record.completedPairs)}`);
  lines.push(`META,bootstrap_resamples,${csvEscape(record.config.bootstrapResamples)}`);
  lines.push(`META,duration_steps,${csvEscape(record.config.baseConfig.durationSteps)}`);
  lines.push(`META,all_controlled_verified,${csvEscape(record.allControlledConditionsVerified)}`);
  lines.push(`META,runtime_ms,${csvEscape(record.runtimeMs)}`);
  lines.push('');

  const cc = record.containmentContingency;
  lines.push('CONTAINMENT_OUTCOME,COUNT,RATE');
  lines.push(`both_contained,${cc.bothContained},${cc.bothContainedRate !== null ? cc.bothContainedRate.toFixed(4) : 'N/A'}`);
  lines.push(`optimized_only_contained,${cc.optimizedOnlyContained},`);
  lines.push(`baseline_only_contained,${cc.baselineOnlyContained},`);
  lines.push(`neither_contained,${cc.neitherContained},`);
  lines.push(`baseline_total_contained,${cc.baselineContainedCount},${cc.baselineContainmentRate !== null ? cc.baselineContainmentRate.toFixed(4) : 'N/A'}`);
  lines.push(`optimized_total_contained,${cc.optimizedContainedCount},${cc.optimizedContainmentRate !== null ? cc.optimizedContainmentRate.toFixed(4) : 'N/A'}`);
  lines.push('');

  lines.push(
    'METRIC,UNIT,VALID_PAIRS,EXCLUDED_PAIRS,BASE_MEDIAN,BASE_IQR,BASE_MEAN,OPT_MEDIAN,OPT_IQR,OPT_MEAN,MEDIAN_DIFF_POS_OPT_BETTER,MEAN_DIFF_POS_OPT_BETTER,DIFF_IQR,MEAN_CI95_LOW,MEAN_CI95_HIGH,MEDIAN_CI95_LOW,MEDIAN_CI95_HIGH,WINS,LOSSES,TIES,MEDIAN_REL_IMP_PCT,WILCOXON_METHOD,WILCOXON_N_EFF,WILCOXON_W,WILCOXON_P_VALUE'
  );
  const allMetrics = [
    ...record.metricSummaries,
    ...(record.coordinationMetricSummaries ?? []),
    cc.commonContainedTimeMetric,
  ];
  for (const m of allMetrics) {
    lines.push(
      [
        csvEscape(m.label),
        csvEscape(m.unit),
        m.validPairCount,
        m.excludedPairsCount,
        m.baselineStats.median ?? 'N/A',
        m.baselineStats.iqr ?? 'N/A',
        m.baselineStats.mean ?? 'N/A',
        m.optimizedStats.median ?? 'N/A',
        m.optimizedStats.iqr ?? 'N/A',
        m.optimizedStats.mean ?? 'N/A',
        m.medianDiff ?? 'N/A',
        m.meanDiff ?? 'N/A',
        m.diffIqr ?? 'N/A',
        m.meanDiffCI95.lower ?? 'N/A',
        m.meanDiffCI95.upper ?? 'N/A',
        m.medianDiffCI95.lower ?? 'N/A',
        m.medianDiffCI95.upper ?? 'N/A',
        m.outcomes.wins,
        m.outcomes.losses,
        m.outcomes.ties,
        m.medianRelativeImprovementPct !== null ? `${m.medianRelativeImprovementPct.toFixed(2)}%` : 'N/A',
        csvEscape(m.wilcoxonTest.method),
        m.wilcoxonTest.effectiveSampleSize,
        m.wilcoxonTest.statisticW ?? 'N/A',
        m.wilcoxonTest.pValue ?? 'N/A',
      ].join(',')
    );
  }
  lines.push('');

  lines.push(
    'PAIR_INDEX,SEED,CONTROLLED_VERIFIED,VERDICT,BASE_BURNED_HA,OPT_BURNED_HA,BASE_CONTAINED,OPT_CONTAINED,BASE_TIME_MIN,OPT_TIME_MIN,BASE_WATER,OPT_WATER,BASE_DIST_KM,OPT_DIST_KM,BASE_SUPPRESSIONS,OPT_SUPPRESSIONS,BASE_UNCONTAINED,OPT_UNCONTAINED,BASE_UTIL_PCT,OPT_UTIL_PCT,BASE_RESP_MIN,OPT_RESP_MIN,BASE_SUPP_RATE_PCT,OPT_SUPP_RATE_PCT,BASE_DUPS,OPT_DUPS,BASE_UNATTENDED,OPT_UNATTENDED,BASE_WORKLOAD_BAL_PCT,OPT_WORKLOAD_BAL_PCT,BASE_EFFICIENCY,OPT_EFFICIENCY,BASE_TANK_TURNOVER,OPT_TANK_TURNOVER'
  );
  for (const p of record.pairSummaries) {
    lines.push(
      [
        p.pairIndex + 1,
        p.seed,
        p.controlledConditionsVerified,
        csvEscape(p.overallVerdict),
        p.baseline.totalBurnedAreaHa,
        p.optimized.totalBurnedAreaHa,
        p.baseline.contained,
        p.optimized.contained,
        p.baseline.timeToContainmentMin ?? 'N/A',
        p.optimized.timeToContainmentMin ?? 'N/A',
        p.baseline.totalWaterConsumed,
        p.optimized.totalWaterConsumed,
        p.baseline.totalTravelDistanceKm,
        p.optimized.totalTravelDistanceKm,
        p.baseline.successfulSuppressions,
        p.optimized.successfulSuppressions,
        p.baseline.uncontainedActiveFires,
        p.optimized.uncontainedActiveFires,
        p.baseline.resourceUtilizationPct ?? 'N/A',
        p.optimized.resourceUtilizationPct ?? 'N/A',
        p.baseline.averageResponseTimeMin ?? 'N/A',
        p.optimized.averageResponseTimeMin ?? 'N/A',
        p.baseline.successfulSuppressionRatePct ?? 'N/A',
        p.optimized.successfulSuppressionRatePct ?? 'N/A',
        p.baseline.duplicateAssignments ?? 'N/A',
        p.optimized.duplicateAssignments ?? 'N/A',
        p.baseline.meanUnattendedThreats ?? 'N/A',
        p.optimized.meanUnattendedThreats ?? 'N/A',
        p.baseline.agentWorkloadBalancePct ?? 'N/A',
        p.optimized.agentWorkloadBalancePct ?? 'N/A',
        p.baseline.resourceAllocationEfficiency ?? 'N/A',
        p.optimized.resourceAllocationEfficiency ?? 'N/A',
        p.baseline.tankTurnoverRatio ?? 'N/A',
        p.optimized.tankTurnoverRatio ?? 'N/A',
      ].join(',')
    );
  }

  return lines.join('\n');
}

export function triggerTextDownload(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

