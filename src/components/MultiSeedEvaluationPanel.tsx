import { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  Loader2,
  StopCircle,
  Trash2,
} from 'lucide-react';
import { PRESET_META } from '../engine/gridInit';
import {
  serializeMultiSeedToCsv,
  serializeMultiSeedToJson,
  triggerTextDownload,
} from '../optimization/exportUtils';
import type {
  ConfidenceIntervalSummary,
  MultiSeedExecutionProgress,
  MultiSeedExperimentRecord,
  MultiSeedMetricSummary,
} from '../optimization/types';
import { classifyMultiSeedOutcome } from '../visualization/operationalIntelligence';

interface MultiSeedEvaluationPanelProps {
  progress: MultiSeedExecutionProgress | null;
  onCancelBatch: () => void;
  batches: MultiSeedExperimentRecord[];
  selectedBatch: MultiSeedExperimentRecord | null;
  loadingHistory: boolean;
  onSelectBatch: (id: string) => void;
  onDeleteBatch: (id: string) => void;
  onClearBatches: () => void;
}

function fmtNum(val: number | null, digits = 1): string {
  if (val === null || !Number.isFinite(val)) return 'N/A';
  return Number.isInteger(val) ? String(val) : val.toFixed(digits);
}

function fmtSigned(val: number | null, unit: string, digits = 1): string {
  if (val === null || !Number.isFinite(val)) return 'N/A';
  const sign = val > 0 ? '+' : '';
  const body = Number.isInteger(val) ? String(val) : val.toFixed(digits);
  return `${sign}${body}${unit ? ` ${unit}` : ''}`;
}

function fmtCI(ci: ConfidenceIntervalSummary, digits = 1): string {
  if (!ci.sufficientData || ci.lower === null || ci.upper === null) {
    return 'Insufficient (n<2)';
  }
  return `[${fmtNum(ci.lower, digits)}, ${fmtNum(ci.upper, digits)}]`;
}

function fmtPValue(p: number | null): string {
  if (p === null || !Number.isFinite(p)) return 'N/A';
  if (p < 0.0001) return '<0.0001';
  return p.toFixed(4);
}

function fmtPct(rate: number | null): string {
  if (rate === null || !Number.isFinite(rate)) return 'N/A';
  return `${(rate * 100).toFixed(1)}%`;
}

function metricDigits(key: string): number {
  if (
    key === 'tankTurnoverRatio' ||
    key === 'resourceAllocationEfficiency' ||
    key === 'meanUnattendedThreats'
  ) {
    return 2;
  }
  return 1;
}

export function MultiSeedEvaluationPanel({
  progress,
  onCancelBatch,
  batches,
  selectedBatch,
  loadingHistory,
  onSelectBatch,
  onDeleteBatch,
  onClearBatches,
}: MultiSeedEvaluationPanelProps) {
  const [showPairsTable, setShowPairsTable] = useState(true);
  const [showAllPartialSummaries, setShowAllPartialSummaries] = useState(false);

  function handleExportCsv(record: MultiSeedExperimentRecord) {
    const csv = serializeMultiSeedToCsv(record);
    triggerTextDownload(`${record.id}_multiseed.csv`, csv, 'text/csv;charset=utf-8');
  }

  function handleExportJson(record: MultiSeedExperimentRecord) {
    const json = serializeMultiSeedToJson(record);
    triggerTextDownload(`${record.id}_multiseed.json`, json, 'application/json;charset=utf-8');
  }

  const showProgressCard =
    progress !== null &&
    (progress.status === 'running' ||
      progress.status === 'cancelled' ||
      progress.status === 'error');

  const seedStatusLabel =
    progress?.status === 'running'
      ? 'Active Seed'
      : progress?.status === 'cancelled'
        ? 'Stopped at Seed'
        : progress?.status === 'error'
          ? 'Failed at Seed'
          : 'Seed';

  const coreMetrics: MultiSeedMetricSummary[] = selectedBatch
    ? [
        ...selectedBatch.metricSummaries,
        selectedBatch.containmentContingency.commonContainedTimeMetric,
      ]
    : [];

  const coordinationMetrics: MultiSeedMetricSummary[] =
    selectedBatch?.coordinationMetricSummaries ?? [];

  const allMetrics: MultiSeedMetricSummary[] = [...coreMetrics, ...coordinationMetrics];

  const anySmallSample = allMetrics.some(
    (m) => m.validPairCount > 0 && (m.meanDiffCI95.smallSampleWarning || m.wilcoxonTest.smallSampleWarning)
  );

  const syntheticSeedNotice =
    selectedBatch?.methodology.syntheticSeedWarning ??
    selectedBatch?.methodology.limitations.find((l) =>
      l.toLowerCase().includes('synthetic paired ca seeds')
    ) ??
    selectedBatch?.metricSummaries[0]?.wilcoxonTest.syntheticSeedWarning ??
    '';

  return (
    <div className="space-y-6">
      {/* Incremental Execution Progress Card */}
      {showProgressCard && progress && (
        <section className="border border-[#254938] bg-[#0c1a13] p-5">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1">
              <div className="flex items-center gap-2">
                {progress.status === 'running' ? (
                  <Loader2 className="h-4 w-4 animate-spin text-[#42b87e]" />
                ) : (
                  <AlertTriangle className="h-4 w-4 text-[#f2b154]" />
                )}
                <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
                  Incremental Paired Batch Execution ({progress.status.toUpperCase()})
                </h3>
              </div>
              <p className="font-mono text-xs text-[#98aba0] tabular-nums">
                Pair {progress.currentPairNumber} / {progress.totalPairs} · Completed{' '}
                {progress.completedPairs} / {progress.totalPairs} ({progress.progressPct}%)
                {progress.currentSeed !== null ? ` · ${seedStatusLabel}: ${progress.currentSeed}` : ''}
              </p>
              {progress.errorMessage && (
                <p className="text-xs text-[#ef6a56]">{progress.errorMessage}</p>
              )}
            </div>

            {progress.status === 'running' && (
              <button
                type="button"
                onClick={onCancelBatch}
                className="inline-flex items-center gap-1.5 border border-[#5c2c26] bg-[#1a0f0d] px-3 py-1.5 text-xs font-medium text-[#ef6a56] hover:border-[#ef6a56] cursor-pointer"
              >
                <StopCircle className="h-3.5 w-3.5" />
                Cancel Batch
              </button>
            )}
          </div>

          {/* Progress Bar */}
          <div className="mt-3 h-2 w-full bg-[#090e0c] border border-[#213029]">
            <div
              className={`h-full transition-all duration-200 ${
                progress.status === 'error'
                  ? 'bg-[#ef6a56]'
                  : progress.status === 'cancelled'
                    ? 'bg-[#e59834]'
                    : 'bg-[#42b87e]'
              }`}
              style={{ width: `${progress.progressPct}%` }}
            />
          </div>

          {progress.partialSummaries.length > 0 && (
            <div className="mt-3 space-y-2">
              <div className="flex items-center justify-between gap-2 text-[11px] text-[#98aba0]">
                <span>
                  Completed Partial Pairs ({progress.partialSummaries.length} of{' '}
                  {progress.totalPairs})
                </span>
                {progress.partialSummaries.length > 6 && (
                  <button
                    type="button"
                    onClick={() => setShowAllPartialSummaries((v) => !v)}
                    className="inline-flex items-center gap-1 text-[#84d8ad] hover:text-[#e6ece8] cursor-pointer"
                  >
                    {showAllPartialSummaries ? (
                      <>
                        Show Latest 6 <ChevronUp className="h-3 w-3" />
                      </>
                    ) : (
                      <>
                        Show All {progress.partialSummaries.length}{' '}
                        <ChevronDown className="h-3 w-3" />
                      </>
                    )}
                  </button>
                )}
              </div>
              <div
                className={`flex flex-wrap gap-2 text-[11px] font-mono text-[#98aba0] ${
                  showAllPartialSummaries && progress.partialSummaries.length > 6
                    ? 'max-h-36 overflow-y-auto pr-1'
                    : ''
                }`}
              >
                {(showAllPartialSummaries
                  ? progress.partialSummaries
                  : progress.partialSummaries.slice(-6)
                ).map((ps) => (
                  <span
                    key={ps.seed}
                    className="border border-[#213029] bg-[#090e0c] px-2 py-1 tabular-nums"
                  >
                    #{ps.pairIndex + 1} ({ps.seed}): {ps.baseline.totalBurnedAreaHa}→
                    {ps.optimized.totalBurnedAreaHa} ha
                  </span>
                ))}
              </div>
            </div>
          )}
        </section>
      )}

      {/* Selected Batch Aggregate Results */}
      {!selectedBatch ? (
        <section className="border border-[#213029] bg-[#0f1613] p-10 text-center">
          <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
            {loadingHistory
              ? 'Loading multi-seed batch history...'
              : 'No multi-seed paired batches recorded yet'}
          </h3>
          <p className="mx-auto mt-1 max-w-lg text-xs text-[#687c71]">
            Choose 1–30 paired seeds above and click Run Multi-Seed Batch to compute distribution
            summaries, 95% confidence intervals, containment contingency rates, and exact
            Wilcoxon signed-rank tests.
          </p>
        </section>
      ) : (
        <>
          {/* Batch Summary Banner */}
          <section className="border border-[#254938] bg-[#0f1d16] p-5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
                  <span className="font-semibold text-[#e6ece8]">{selectedBatch.config.name}</span>
                  <span className="text-[#687c71]">· {selectedBatch.id}</span>
                  <span className="text-[#687c71]">· Base Seed {selectedBatch.config.baseSeed}</span>
                  <span className="text-[#687c71]">
                    · {selectedBatch.completedPairs}/{selectedBatch.config.pairCount} Pairs
                  </span>
                  <span className="text-[#687c71]">
                    · {PRESET_META[selectedBatch.config.baseConfig.presetId].name}
                  </span>
                </div>

                <p className="text-xs text-[#98aba0]">
                  Verdicts across {selectedBatch.completedPairs} paired seeds:{' '}
                  <span className="font-mono text-[#42b87e]">
                    {selectedBatch.overallVerdictCounts.optimized_better} optimised better
                  </span>
                  {' · '}
                  <span className="font-mono text-[#e6ece8]">
                    {selectedBatch.overallVerdictCounts.mixed_tradeoffs} mixed tradeoffs
                  </span>
                  {' · '}
                  <span className="font-mono text-[#f2b154]">
                    {selectedBatch.overallVerdictCounts.baseline_better} baseline better
                  </span>
                  {' · '}
                  <span className="font-mono text-[#98aba0]">
                    {selectedBatch.overallVerdictCounts.equivalent} equivalent
                  </span>
                </p>

                <div className="flex flex-wrap items-center gap-4 text-[11px] text-[#98aba0]">
                  <span className="inline-flex items-center gap-1">
                    <CheckCircle2
                      className={`h-3.5 w-3.5 ${
                        selectedBatch.allControlledConditionsVerified
                          ? 'text-[#42b87e]'
                          : 'text-[#ef6a56]'
                      }`}
                    />
                    All pairs verified:{' '}
                    {selectedBatch.allControlledConditionsVerified ? 'YES' : 'NO'}
                  </span>
                  <span>
                    Duration: {selectedBatch.config.baseConfig.durationSteps} steps (
                    {selectedBatch.config.baseConfig.durationSteps * 10} min)
                  </span>
                  <span>Bootstrap: {selectedBatch.config.bootstrapResamples} resamples</span>
                  <span>Origin: Synthetic Controlled Simulation</span>
                  <span>Compute: {selectedBatch.runtimeMs} ms</span>
                </div>
              </div>

              <div className="flex shrink-0 items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleExportCsv(selectedBatch)}
                  className="inline-flex items-center gap-1.5 border border-[#2e4238] bg-[#0b110f] px-3 py-1.5 text-xs font-medium text-[#e6ece8] hover:border-[#42b87e] cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export CSV
                </button>
                <button
                  type="button"
                  onClick={() => handleExportJson(selectedBatch)}
                  className="inline-flex items-center gap-1.5 border border-[#2e4238] bg-[#0b110f] px-3 py-1.5 text-xs font-medium text-[#e6ece8] hover:border-[#42b87e] cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export JSON
                </button>
              </div>
            </div>
          </section>

          {/* Small-Sample & Synthetic Seed Transparency Banner */}
          <section className="border border-[#4a3a1e] bg-[#16120b] px-4 py-3 text-xs text-[#e0c385] space-y-1">
            <div className="font-semibold">
              Statistical Interpretation & Synthetic Seed Notice
            </div>
            <p className="text-[11px] leading-relaxed">
              Sign convention: <strong className="text-[#e6ece8]">positive paired differences always favor Optimised (Hungarian)</strong>{' '}
              (Baseline − Optimised for lower-is-better metrics; Optimised − Baseline for higher-is-better metrics such as Successful Suppressions, Suppression Success Rate, Workload Balance, and Resource Allocation Efficiency).{' '}
              {syntheticSeedNotice}
              {anySmallSample &&
                ' Current sample size has n < 10 pairs: treat t-intervals and percentile bootstrap bounds as exploratory.'}
            </p>
            <p className="text-[11px] leading-relaxed text-[#cbb589]">
              {selectedBatch.methodology.multipleComparisonsWarning ??
                'Multiple-comparisons caveat: p-values are unadjusted exact two-sided Wilcoxon tests computed per metric and preset. Apply Holm-Bonferroni or FDR adjustment when interpreting multiple metrics across presets.'}{' '}
              Note: paired Wilcoxon tests evaluate within-seed differences (e.g., Baseline − Optimised), so skewed distributions can yield a significant paired difference even when marginal medians move in the opposite direction.
            </p>
          </section>

          {/* Containment Contingency & Censored Time-to-Containment Card */}
          <section className="border border-[#213029] bg-[#0f1613] p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
                Containment Contingency & Censored Time Analysis
              </h3>
              <span className="font-mono text-[11px] text-[#98aba0]">
                Baseline Contained:{' '}
                <strong className="text-[#e59834]">
                  {selectedBatch.containmentContingency.baselineContainedCount}/
                  {selectedBatch.containmentContingency.completedPairs} (
                  {fmtPct(selectedBatch.containmentContingency.baselineContainmentRate)})
                </strong>
                {' · '}
                Optimised Contained:{' '}
                <strong className="text-[#42b87e]">
                  {selectedBatch.containmentContingency.optimizedContainedCount}/
                  {selectedBatch.containmentContingency.completedPairs} (
                  {fmtPct(selectedBatch.containmentContingency.optimizedContainmentRate)})
                </strong>
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <div className="border border-[#213029] bg-[#0b110f] p-3">
                <div className="text-[11px] text-[#687c71]">Both Contained</div>
                <div className="mt-1 font-mono text-lg font-semibold text-[#42b87e] tabular-nums">
                  {selectedBatch.containmentContingency.bothContained}
                </div>
                <div className="font-mono text-[10px] text-[#687c71]">
                  {fmtPct(selectedBatch.containmentContingency.bothContainedRate)} of batch
                </div>
              </div>
              <div className="border border-[#213029] bg-[#0b110f] p-3">
                <div className="text-[11px] text-[#687c71]">Optimised Only Contained</div>
                <div className="mt-1 font-mono text-lg font-semibold text-[#84d8ad] tabular-nums">
                  {selectedBatch.containmentContingency.optimizedOnlyContained}
                </div>
                <div className="font-mono text-[10px] text-[#687c71]">Baseline uncontained</div>
              </div>
              <div className="border border-[#213029] bg-[#0b110f] p-3">
                <div className="text-[11px] text-[#687c71]">Baseline Only Contained</div>
                <div className="mt-1 font-mono text-lg font-semibold text-[#f2b154] tabular-nums">
                  {selectedBatch.containmentContingency.baselineOnlyContained}
                </div>
                <div className="font-mono text-[10px] text-[#687c71]">Optimised uncontained</div>
              </div>
              <div className="border border-[#213029] bg-[#0b110f] p-3">
                <div className="text-[11px] text-[#687c71]">Neither Contained</div>
                <div className="mt-1 font-mono text-lg font-semibold text-[#98aba0] tabular-nums">
                  {selectedBatch.containmentContingency.neitherContained}
                </div>
                <div className="font-mono text-[10px] text-[#687c71]">Both censored (null time)</div>
              </div>
            </div>

            <p className="mt-3 text-[11px] text-[#98aba0]">
              {selectedBatch.containmentContingency.commonContainedTimeMetric.note}
            </p>
          </section>

          {/* F4.6 Statistical Significance vs Descriptive Trade-Off Summary */}
          <section className="border border-[#213029] bg-[#0f1613] p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
                Paired Effect Overview &amp; Operational Trade-Offs (95% CI)
              </h3>
              <div className="flex flex-wrap items-center gap-3 text-[10px] font-mono">
                <span className="text-[#42b87e]">● Sig. Optimised (p&lt;0.05)</span>
                <span className="text-[#ef6a56]">● Sig. Baseline / Trade-off</span>
                <span className="text-[#98aba0]">● Descriptive / NS</span>
              </div>
            </div>
            <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
              {coreMetrics.map((ms) => {
                const ev = classifyMultiSeedOutcome(ms);
                const ci = ms.meanDiffCI95;
                const valColor =
                  ev.evidenceClass === 'sig_opt_favored'
                    ? 'text-[#42b87e]'
                    : ev.evidenceClass === 'sig_base_favored'
                      ? 'text-[#ef6a56]'
                      : 'text-[#98aba0]';
                const borderColor =
                  ev.evidenceClass === 'sig_opt_favored'
                    ? 'border-[#2d9e68]/40 bg-[#0d1913]'
                    : ev.evidenceClass === 'sig_base_favored'
                      ? 'border-[#ef6a56]/40 bg-[#1a1110]'
                      : 'border-[#213029] bg-[#0b110f]';
                return (
                  <div key={ms.key} className={`border px-3 py-2 text-xs ${borderColor}`}>
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-[#e6ece8] truncate">{ms.label}</span>
                      <span className={`font-mono text-[10px] shrink-0 ${valColor}`}>{ev.label}</span>
                    </div>
                    <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[11px] tabular-nums">
                      <span className={valColor}>
                        Δ {fmtSigned(ms.meanDiff, ms.unit, metricDigits(ms.key))}
                      </span>
                      <span className="text-[#687c71]">
                        CI {fmtCI(ci, metricDigits(ms.key))} · p={fmtPValue(ms.wilcoxonTest.pValue)}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Aggregate Statistical Comparison Table */}
          <section className="border border-[#213029] bg-[#0f1613] p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
                Paired Multi-Seed Statistical Summary
              </h3>
              <span className="text-[11px] text-[#687c71]">
                Positive paired diffs favor Optimised · Medians reported with IQR · Exact two-sided Wilcoxon signed-rank test
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[940px] text-left text-xs">
                <thead>
                  <tr className="border-b border-[#213029] text-[11px] text-[#687c71]">
                    <th className="py-2 pr-3 font-medium">Metric</th>
                    <th className="py-2 pr-3 font-medium">Baseline Med (IQR) / Mean</th>
                    <th className="py-2 pr-3 font-medium">Optimised Med (IQR) / Mean</th>
                    <th className="py-2 pr-3 font-medium">Paired Diff Med / Mean (+ Opt)</th>
                    <th className="py-2 pr-3 font-medium">95% CIs (Mean t / Med Boot)</th>
                    <th className="py-2 pr-3 font-medium">W / L / T · Med Rel%</th>
                    <th className="py-2 font-medium">Wilcoxon (Exact 2-Sided)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#16211c]">
                  {coreMetrics.map((m) => (
                    <tr key={m.key} className="align-top text-[#e6ece8]">
                      <td className="py-2.5 pr-3">
                        <div className="font-medium">{m.label}</div>
                        <div className="font-mono text-[10px] text-[#687c71]">
                          n={m.validPairCount}/{m.pairCount} · {m.unit}
                          {m.higherIsBetter ? ' (higher better)' : ' (lower better)'}
                        </div>
                      </td>
                      <td className="py-2.5 pr-3 font-mono tabular-nums text-[#e59834]">
                        <div>
                          {fmtNum(m.baselineStats.median)} ({fmtNum(m.baselineStats.iqr)})
                        </div>
                        <div className="text-[10px] text-[#98aba0]">
                          μ {fmtNum(m.baselineStats.mean)}
                        </div>
                      </td>
                      <td className="py-2.5 pr-3 font-mono tabular-nums text-[#42b87e]">
                        <div>
                          {fmtNum(m.optimizedStats.median)} ({fmtNum(m.optimizedStats.iqr)})
                        </div>
                        <div className="text-[10px] text-[#98aba0]">
                          μ {fmtNum(m.optimizedStats.mean)}
                        </div>
                      </td>
                      <td className="py-2.5 pr-3 font-mono tabular-nums">
                        <div
                          className={
                            m.medianDiff === null
                              ? 'text-[#687c71]'
                              : m.medianDiff > 0
                                ? 'text-[#42b87e]'
                                : m.medianDiff < 0
                                  ? 'text-[#ef6a56]'
                                  : 'text-[#98aba0]'
                          }
                        >
                          Med {fmtSigned(m.medianDiff, m.unit)}
                        </div>
                        <div className="text-[10px] text-[#98aba0]">
                          Mean {fmtSigned(m.meanDiff, m.unit)}
                        </div>
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-[11px] tabular-nums text-[#98aba0]">
                        <div>t: {fmtCI(m.meanDiffCI95)}</div>
                        <div>b: {fmtCI(m.medianDiffCI95)}</div>
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-[11px] tabular-nums">
                        <div>
                          <span className="text-[#42b87e]">{m.outcomes.wins}</span>/
                          <span className="text-[#ef6a56]">{m.outcomes.losses}</span>/
                          <span className="text-[#98aba0]">{m.outcomes.ties}</span>
                        </div>
                        <div className="text-[10px] text-[#98aba0]">
                          {m.medianRelativeImprovementPct !== null
                            ? `${m.medianRelativeImprovementPct > 0 ? '+' : ''}${m.medianRelativeImprovementPct.toFixed(1)}%`
                            : 'N/A'}
                        </div>
                      </td>
                      <td className="py-2.5 font-mono text-[11px] tabular-nums">
                        {m.wilcoxonTest.sufficientData ? (
                          <>
                            <div
                              className={
                                m.wilcoxonTest.significantAtAlpha05
                                  ? 'text-[#42b87e]'
                                  : 'text-[#e6ece8]'
                              }
                            >
                              p = {fmtPValue(m.wilcoxonTest.pValue)}
                              {m.wilcoxonTest.significantAtAlpha05 ? ' *' : ''}
                            </div>
                            <div className="text-[10px] text-[#687c71]">
                              n_eff={m.wilcoxonTest.effectiveSampleSize} · W={m.wilcoxonTest.statisticW}
                              {m.wilcoxonTest.tiesPresent ? ' (ties)' : ''}
                            </div>
                          </>
                        ) : (
                          <span className="text-[#687c71]">
                            Insufficient (n_eff={m.wilcoxonTest.effectiveSampleSize})
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                  {coordinationMetrics.length > 0 && (
                    <tr className="bg-[#0c1210]">
                      <td
                        colSpan={7}
                        className="py-2 pr-3 font-mono text-[11px] font-semibold uppercase tracking-wider text-[#84d8ad]"
                      >
                        Coordination &amp; Resource Efficiency Metrics
                      </td>
                    </tr>
                  )}
                  {coordinationMetrics.map((m) => {
                    const digits = metricDigits(m.key);
                    return (
                      <tr key={m.key} className="align-top text-[#e6ece8]">
                        <td className="py-2.5 pr-3">
                          <div className="font-medium">{m.label}</div>
                          <div className="font-mono text-[10px] text-[#687c71]">
                            n={m.validPairCount}/{m.pairCount} · {m.unit}
                            {m.isTradeOffMetric
                              ? ' (descriptive trade-off)'
                              : m.higherIsBetter
                                ? ' (higher better)'
                                : ' (lower better)'}
                          </div>
                          {m.isTradeOffMetric && m.note && (
                            <div className="mt-0.5 max-w-[260px] text-[10px] leading-snug text-[#98aba0]">
                              {m.note}
                            </div>
                          )}
                        </td>
                        <td className="py-2.5 pr-3 font-mono tabular-nums text-[#e59834]">
                          <div>
                            {fmtNum(m.baselineStats.median, digits)} ({fmtNum(m.baselineStats.iqr, digits)})
                          </div>
                          <div className="text-[10px] text-[#98aba0]">
                            μ {fmtNum(m.baselineStats.mean, digits)}
                          </div>
                        </td>
                        <td className="py-2.5 pr-3 font-mono tabular-nums text-[#42b87e]">
                          <div>
                            {fmtNum(m.optimizedStats.median, digits)} ({fmtNum(m.optimizedStats.iqr, digits)})
                          </div>
                          <div className="text-[10px] text-[#98aba0]">
                            μ {fmtNum(m.optimizedStats.mean, digits)}
                          </div>
                        </td>
                        <td className="py-2.5 pr-3 font-mono tabular-nums">
                          <div
                            className={
                              m.isTradeOffMetric
                                ? 'text-[#e6ece8]'
                                : m.medianDiff === null
                                  ? 'text-[#687c71]'
                                  : m.medianDiff > 0
                                    ? 'text-[#42b87e]'
                                    : m.medianDiff < 0
                                      ? 'text-[#ef6a56]'
                                      : 'text-[#98aba0]'
                            }
                          >
                            Med {fmtSigned(m.medianDiff, m.unit, digits)}
                          </div>
                          <div className="text-[10px] text-[#98aba0]">
                            Mean {fmtSigned(m.meanDiff, m.unit, digits)}
                          </div>
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-[11px] tabular-nums text-[#98aba0]">
                          <div>t: {fmtCI(m.meanDiffCI95, digits)}</div>
                          <div>b: {fmtCI(m.medianDiffCI95, digits)}</div>
                        </td>
                        <td className="py-2.5 pr-3 font-mono text-[11px] tabular-nums">
                          <div>
                            <span className="text-[#42b87e]">{m.outcomes.wins}</span>/
                            <span className="text-[#ef6a56]">{m.outcomes.losses}</span>/
                            <span className="text-[#98aba0]">{m.outcomes.ties}</span>
                          </div>
                          <div className="text-[10px] text-[#98aba0]">
                            {m.medianRelativeImprovementPct !== null
                              ? `${m.medianRelativeImprovementPct > 0 ? '+' : ''}${m.medianRelativeImprovementPct.toFixed(1)}%`
                              : 'N/A'}
                          </div>
                        </td>
                        <td className="py-2.5 font-mono text-[11px] tabular-nums">
                          {m.wilcoxonTest.sufficientData ? (
                            <>
                              <div
                                className={
                                  m.wilcoxonTest.significantAtAlpha05
                                    ? m.isTradeOffMetric
                                      ? 'text-[#e0c385]'
                                      : 'text-[#42b87e]'
                                    : 'text-[#e6ece8]'
                                }
                              >
                                p = {fmtPValue(m.wilcoxonTest.pValue)}
                                {m.wilcoxonTest.significantAtAlpha05 ? ' *' : ''}
                              </div>
                              <div className="text-[10px] text-[#687c71]">
                                n_eff={m.wilcoxonTest.effectiveSampleSize} · W={m.wilcoxonTest.statisticW}
                                {m.wilcoxonTest.tiesPresent ? ' (ties)' : ''}
                              </div>
                            </>
                          ) : (
                            <span className="text-[#687c71]">
                              Insufficient (n_eff={m.wilcoxonTest.effectiveSampleSize})
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Compact Per-Seed Pair Breakdown */}
          <section className="border border-[#213029] bg-[#0f1613] p-5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
                Per-Seed Pair Outcomes ({selectedBatch.pairSummaries.length} pairs)
              </h3>
              <button
                type="button"
                onClick={() => setShowPairsTable((v) => !v)}
                className="inline-flex items-center gap-1 text-xs text-[#98aba0] hover:text-[#e6ece8] cursor-pointer"
              >
                {showPairsTable ? (
                  <>
                    Hide Pairs <ChevronUp className="h-3.5 w-3.5" />
                  </>
                ) : (
                  <>
                    Show Pairs <ChevronDown className="h-3.5 w-3.5" />
                  </>
                )}
              </button>
            </div>

            {showPairsTable && (
              <div className="mt-3 max-h-80 overflow-auto">
                <table className="w-full min-w-[960px] text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#213029] text-[11px] text-[#687c71]">
                      <th className="py-1.5 pr-3 font-medium">Pair</th>
                      <th className="py-1.5 pr-3 font-medium">Seed</th>
                      <th className="py-1.5 pr-3 font-medium">Burned (Base → Opt)</th>
                      <th className="py-1.5 pr-3 font-medium">Contained (B / O)</th>
                      <th className="py-1.5 pr-3 font-medium">Time (B / O min)</th>
                      <th className="py-1.5 pr-3 font-medium">Water (B → O)</th>
                      <th className="py-1.5 pr-3 font-medium">Dist (B → O km)</th>
                      <th className="py-1.5 pr-3 font-medium">Succ% (B → O)</th>
                      <th className="py-1.5 pr-3 font-medium">Dup (B → O)</th>
                      <th className="py-1.5 font-medium">Verdict</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#16211c] font-mono text-[11px] tabular-nums">
                    {selectedBatch.pairSummaries.map((p) => (
                      <tr key={p.pairIndex} className="text-[#e6ece8]">
                        <td className="py-1.5 pr-3 text-[#98aba0]">#{p.pairIndex + 1}</td>
                        <td className="py-1.5 pr-3 text-[#98aba0]">{p.seed}</td>
                        <td className="py-1.5 pr-3">
                          <span className="text-[#e59834]">{p.baseline.totalBurnedAreaHa}</span>
                          {' → '}
                          <span className="text-[#42b87e]">{p.optimized.totalBurnedAreaHa}</span> ha
                        </td>
                        <td className="py-1.5 pr-3">
                          {p.baseline.contained ? 'Yes' : 'No'} /{' '}
                          {p.optimized.contained ? 'Yes' : 'No'}
                        </td>
                        <td className="py-1.5 pr-3 text-[#98aba0]">
                          {p.baseline.timeToContainmentMin ?? 'N/A'} /{' '}
                          {p.optimized.timeToContainmentMin ?? 'N/A'}
                        </td>
                        <td className="py-1.5 pr-3">
                          {p.baseline.totalWaterConsumed} → {p.optimized.totalWaterConsumed}
                        </td>
                        <td className="py-1.5 pr-3">
                          {p.baseline.totalTravelDistanceKm} → {p.optimized.totalTravelDistanceKm}
                        </td>
                        <td className="py-1.5 pr-3 text-[#98aba0]">
                          {p.baseline.successfulSuppressionRatePct !== undefined
                            ? `${p.baseline.successfulSuppressionRatePct.toFixed(0)}%`
                            : 'N/A'}
                          {' → '}
                          {p.optimized.successfulSuppressionRatePct !== undefined
                            ? `${p.optimized.successfulSuppressionRatePct.toFixed(0)}%`
                            : 'N/A'}
                        </td>
                        <td className="py-1.5 pr-3 text-[#98aba0]">
                          {p.baseline.duplicateAssignments ?? 'N/A'} →{' '}
                          {p.optimized.duplicateAssignments ?? 'N/A'}
                        </td>
                        <td className="py-1.5 capitalize text-[#98aba0]">
                          {p.overallVerdict.replace('_', ' ')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}

      {/* Multi-Seed Batch History */}
      <section className="border border-[#213029] bg-[#0f1613] p-5">
        <div className="mb-3 flex items-center justify-between gap-2">
          <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
            Saved Multi-Seed Batches ({batches.length})
          </h3>
          {batches.length > 0 && (
            <button
              type="button"
              onClick={onClearBatches}
              className="text-xs text-[#98aba0] hover:text-[#ef6a56] cursor-pointer"
            >
              Clear Multi-Seed History
            </button>
          )}
        </div>

        {batches.length === 0 ? (
          <p className="text-xs text-[#687c71]">
            Completed multi-seed paired evaluation batches will appear here for inspection and export.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[740px] text-left text-xs">
              <thead>
                <tr className="border-b border-[#213029] text-[11px] text-[#687c71]">
                  <th className="py-2 pr-3 font-medium">Batch</th>
                  <th className="py-2 pr-3 font-medium">Preset / Base Seed</th>
                  <th className="py-2 pr-3 font-medium">Pairs</th>
                  <th className="py-2 pr-3 font-medium">Burned Med Diff (+Opt)</th>
                  <th className="py-2 pr-3 font-medium">Containment (B / O)</th>
                  <th className="py-2 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#16211c]">
                {batches.map((b) => {
                  const active = selectedBatch?.id === b.id;
                  const burnedSummary = b.metricSummaries.find(
                    (m) => m.key === 'totalBurnedAreaHa'
                  );
                  return (
                    <tr
                      key={b.id}
                      className={active ? 'bg-[#15201b]' : 'hover:bg-[#111a16]'}
                    >
                      <td className="py-2 pr-3">
                        <button
                          type="button"
                          onClick={() => onSelectBatch(b.id)}
                          className="text-left font-medium text-[#e6ece8] hover:text-[#42b87e] cursor-pointer"
                        >
                          {b.config.name}
                        </button>
                        <div className="font-mono text-[10px] text-[#687c71]">
                          {b.id} · {new Date(b.createdAt).toLocaleTimeString()}
                        </div>
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px] text-[#98aba0] tabular-nums">
                        {PRESET_META[b.config.baseConfig.presetId].name} · {b.config.baseSeed}
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px] text-[#e6ece8] tabular-nums">
                        {b.completedPairs}
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px] tabular-nums text-[#42b87e]">
                        {burnedSummary ? fmtSigned(burnedSummary.medianDiff, 'ha') : 'N/A'}
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px] tabular-nums text-[#98aba0]">
                        {b.containmentContingency.baselineContainedCount}/
                        {b.containmentContingency.completedPairs} →{' '}
                        {b.containmentContingency.optimizedContainedCount}/
                        {b.containmentContingency.completedPairs}
                      </td>
                      <td className="py-2 text-right">
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => handleExportCsv(b)}
                            className="text-[#98aba0] hover:text-[#e6ece8] cursor-pointer"
                            title="Export Multi-Seed CSV"
                          >
                            CSV
                          </button>
                          <button
                            type="button"
                            onClick={() => handleExportJson(b)}
                            className="text-[#98aba0] hover:text-[#e6ece8] cursor-pointer"
                            title="Export Multi-Seed JSON"
                          >
                            JSON
                          </button>
                          <button
                            type="button"
                            onClick={() => onDeleteBatch(b.id)}
                            className="text-[#687c71] hover:text-[#ef6a56] cursor-pointer"
                            title="Delete multi-seed batch"
                            aria-label={`Delete ${b.id}`}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
