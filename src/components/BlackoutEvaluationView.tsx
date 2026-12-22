import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileJson,
  RefreshCw,
  ShieldCheck,
} from 'lucide-react';
import { firelineApi } from '../lib/api';
import {
  BaselineMetricComparisonChart,
  EnvironmentalSensitivityChart,
  ReliabilityDiagramChart,
  RobustnessDegradationChart,
  UncertaintyQuartileChart,
} from './BlackoutEvaluationCharts';
import type {
  B5BaselineId,
  B5EvaluationTargetKey,
  B5UnifiedEvaluationBundle,
} from '../blackout/b5Types';

export interface BlackoutEvaluationViewProps {
  /** Optional preloaded evaluation bundle (used in tests or offline static renders). */
  initialEvaluation?: B5UnifiedEvaluationBundle | null;
  /** Optional initial error message (used in tests to verify error-state rendering). */
  initialError?: string | null;
}

const BASELINE_LABELS: Record<B5BaselineId, string> = {
  persistence: 'Persistence',
  physics_only: 'Physics-Only',
  full_b4: 'Full Stage B4',
};

const TARGET_LABELS: Record<B5EvaluationTargetKey, string> = {
  new_affected_30m: '30m Newly Affected',
  new_affected_60m: '60m Newly Affected',
  cumulative_affected_30m: '30m Cumulative Affected',
  cumulative_affected_60m: '60m Cumulative Affected',
  active_burning_120m_causal: '120m Causal Active Burning',
};

function fmt4(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return 'null';
  return v.toFixed(4);
}

function fmtSigned4(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return 'null';
  return v >= 0 ? `+${v.toFixed(4)}` : v.toFixed(4);
}

function triggerJsonDownload(filename: string, payload: unknown): void {
  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: 'application/json;charset=utf-8',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function BlackoutEvaluationView({
  initialEvaluation = null,
  initialError = null,
}: BlackoutEvaluationViewProps) {
  const [evaluation, setEvaluation] = useState<B5UnifiedEvaluationBundle | null>(
    initialEvaluation
  );
  const [loading, setLoading] = useState<boolean>(!initialEvaluation && !initialError);
  const [rerunning, setRerunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(initialError);

  // Section-local interactive controls
  const [selectedTarget, setSelectedTarget] =
    useState<B5EvaluationTargetKey>('new_affected_60m');
  const [baselineChartGroup, setBaselineChartGroup] = useState<
    'probabilistic' | 'classification'
  >('probabilistic');
  const [calibrationTarget, setCalibrationTarget] = useState<
    'new_affected_30m' | 'new_affected_60m'
  >('new_affected_60m');
  const [robustnessMetric, setRobustnessMetric] = useState<'brier60' | 'f1_60'>('brier60');
  const [uncertaintyHorizon, setUncertaintyHorizon] = useState<
    'new_affected_30m' | 'new_affected_60m'
  >('new_affected_60m');
  const [selectedSweepId, setSelectedSweepId] = useState<string>('sens_cal01_wind_speed');

  const fetchEvaluation = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await firelineApi.getBlackoutB5Evaluation();
      setEvaluation(res.evaluation);
      if (res.evaluation.status === 'failed') {
        setError(res.evaluation.errorMessage ?? 'Stage B5 evaluation returned failed status.');
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Failed to load THE BLACKOUT Stage B5 evaluation report.'
      );
    } finally {
      setLoading(false);
    }
  }, []);

  const handleRerun = useCallback(async () => {
    setRerunning(true);
    setError(null);
    try {
      const res = await firelineApi.runBlackoutB5Evaluation();
      setEvaluation(res.evaluation);
      if (res.evaluation.status === 'failed') {
        setError(res.evaluation.errorMessage ?? 'Deterministic re-run failed.');
      }
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Unable to re-run Stage B5 evaluation.'
      );
    } finally {
      setRerunning(false);
    }
  }, []);

  useEffect(() => {
    if (initialEvaluation || initialError) return;
    void fetchEvaluation();
  }, [initialEvaluation, initialError, fetchEvaluation]);

  const report = evaluation?.report ?? null;
  const viz = evaluation?.visualizationPayload ?? null;
  const summary = evaluation?.executiveSummary ?? null;
  const meta = evaluation?.metadata ?? null;

  const activeTargetComparison = useMemo(() => {
    if (!report) return null;
    return (
      report.baselineComparison.pooledComparisons.find((c) => c.target === selectedTarget) ??
      report.baselineComparison.pooledComparisons[0] ??
      null
    );
  }, [report, selectedTarget]);

  const activeBestFinding = useMemo(() => {
    if (!summary || !activeTargetComparison) return null;
    return (
      summary.bestApproachByTarget.find((b) => b.target === activeTargetComparison.target) ?? null
    );
  }, [summary, activeTargetComparison]);

  const activeReliabilitySeries = useMemo(() => {
    if (!viz) return [];
    return viz.reliabilityDiagrams.filter((d) => d.target === calibrationTarget);
  }, [viz, calibrationTarget]);

  const activeCalComparison = useMemo(() => {
    if (!report) return null;
    return (
      report.baselineComparison.pooledComparisons.find((c) => c.target === calibrationTarget) ??
      null
    );
  }, [report, calibrationTarget]);

  const activeUncertaintyCorr = useMemo(() => {
    if (!report) return null;
    return (
      report.uncertaintyAnalysis.errorCalibrationByTarget.find(
        (u) => u.target === uncertaintyHorizon
      ) ?? report.uncertaintyAnalysis.errorCalibrationByTarget[0] ?? null
    );
  }, [report, uncertaintyHorizon]);

  const activeObservedVsInferred = useMemo(() => {
    if (!report) return null;
    return uncertaintyHorizon === 'new_affected_30m' &&
      report.uncertaintyAnalysis.observedVsInferred30m
      ? report.uncertaintyAnalysis.observedVsInferred30m
      : report.uncertaintyAnalysis.observedVsInferred60m;
  }, [report, uncertaintyHorizon]);

  const activeSweep = useMemo(() => {
    if (!report) return null;
    return (
      report.sensitivityResults.find((s) => s.sweepId === selectedSweepId) ??
      report.sensitivityResults[0] ??
      null
    );
  }, [report, selectedSweepId]);

  const handleDownloadFullJson = () => {
    if (!evaluation || !report || !summary || !viz) return;
    triggerJsonDownload(`blackout_b5_evaluation_${evaluation.metadata.runId}.json`, {
      schemaVersion: evaluation.metadata.evaluationVersion,
      exportedAtIso: new Date().toISOString(),
      metadata: evaluation.metadata,
      executiveSummary: summary,
      report,
      visualizationPayload: viz,
    });
  };

  const handleDownloadSummaryJson = () => {
    if (!evaluation || !report || !summary || !viz) return;
    triggerJsonDownload(`blackout_b5_summary_${evaluation.metadata.runId}.json`, {
      schemaVersion: evaluation.metadata.evaluationVersion,
      exportedAtIso: new Date().toISOString(),
      metadata: evaluation.metadata,
      executiveSummary: summary,
      isolationAudit: report.isolationAudit,
      baselineComparisonTable: viz.baselineComparisonTable,
      robustnessSeries: viz.robustnessSeries,
      uncertaintySummary: {
        horizonUncertaintyGrowth: report.uncertaintyAnalysis.horizonUncertaintyGrowth,
        errorCalibrationByTarget: report.uncertaintyAnalysis.errorCalibrationByTarget.map((u) => ({
          target: u.target,
          pearsonUncertaintyVsAbsError: u.pearsonUncertaintyVsAbsError,
          spearmanUncertaintyVsAbsError: u.spearmanUncertaintyVsAbsError,
          overallErrorRate: u.overallErrorRate,
          highConfidenceErrorRate: u.highConfidenceErrorRate,
          highConfidenceDisproportionatelyWrong: u.highConfidenceDisproportionatelyWrong,
        })),
        blindUncertaintySnapshots: report.uncertaintyAnalysis.blindUncertaintySnapshots,
      },
      sensitivitySummary: report.sensitivityResults.map((s) => ({
        sweepId: s.sweepId,
        factor: s.factor,
        scenarioId: s.scenarioId,
        cutoffStep: s.cutoffStep,
        physicallyConsistentResponse: s.physicallyConsistentResponse,
        physicsResponseRangeNew60mCells: s.physicsResponseRangeNew60mCells,
        responseRangeNew60mCells: s.responseRangeNew60mCells,
        blindGroundTruthAccessed: false,
      })),
      limitations: report.limitations,
    });
  };

  if (loading) {
    return (
      <div className="cmd-panel rounded-sm p-8">
        <div className="flex items-center gap-3 text-sm font-medium text-[#eef2f6]">
          <RefreshCw className="h-4 w-4 animate-spin text-[#fb923c]" />
          Running offline Stage B5 scientific evaluation on datasets/blackout/…
        </div>
        <p className="mt-2 max-w-2xl text-xs leading-relaxed text-[#9aa8b8]">
          Coordinating CAL01 leave-one-checkpoint-out baseline comparison, reliability calibration,
          deterministic robustness perturbations, uncertainty error correlation, and atmospheric
          sensitivity sweeps. Subsequent visits load instantaneously from the cached deterministic
          evaluation run.
        </p>
      </div>
    );
  }

  if (error || !evaluation || evaluation.status === 'failed' || !report || !summary || !viz || !meta) {
    return (
      <div className="rounded-sm border border-[#dc2626]/45 bg-[#180d0e] p-6">
        <div className="flex items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 text-sm font-semibold text-[#f87171]">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              Stage B5 Evaluation Unavailable
            </div>
            <p className="mt-2 text-xs leading-relaxed text-[#eef2f6]">
              {error ?? evaluation?.errorMessage ?? 'Unable to load Stage B5 evaluation bundle.'}
            </p>
            <p className="mt-2 text-xs text-[#9aa8b8]">
              Ensure all six supplied CSV files exist under datasets/blackout/ and retry the
              offline evaluation.
            </p>
          </div>
          <button
            type="button"
            onClick={() => void fetchEvaluation()}
            className="inline-flex items-center gap-1.5 rounded-sm border border-[#323f52] bg-[#161c26] px-3.5 py-2 text-xs font-medium text-[#eef2f6] transition-colors hover:border-[#f97316]/60 hover:bg-[#1e2633] whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry Evaluation
          </button>
        </div>
      </div>
    );
  }

  const b4New60 = report.baselineComparison.pooledComparisons.find(
    (c) => c.target === 'new_affected_60m'
  )?.baselineMetrics.full_b4.overall;
  const unc60 = report.uncertaintyAnalysis.errorCalibrationByTarget.find(
    (u) => u.target === 'new_affected_60m'
  );

  return (
    <div className="space-y-8">
      {/* Top Toolbar: Provenance Metadata + Section Anchor Links + Export Actions */}
      <div className="cmd-panel flex flex-col gap-4 rounded-sm p-5 lg:flex-row lg:items-center lg:justify-between">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2 text-xs text-[#9aa8b8]">
            <span className="inline-flex items-center gap-1.5 font-medium text-[#3ec481]">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Completed
            </span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums text-[#c9d4e0]">Run {meta.runId}</span>
            <span aria-hidden="true">·</span>
            <span>Offline Deterministic</span>
            <span aria-hidden="true">·</span>
            <span>Blind Truth Excluded</span>
            {meta.generatedAtIso && (
              <>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">{meta.generatedAtIso}</span>
              </>
            )}
          </div>
          <h2 className="mt-1.5 font-display text-xl font-semibold tracking-tight text-[#eef2f6]">
            THE BLACKOUT — Scientific Evaluation &amp; Verification Dashboard
          </h2>
          <p className="mt-1 max-w-3xl text-xs leading-relaxed text-[#9aa8b8]">
            Unified causal evaluation of Stage B1–B4 wildfire forecasting on{' '}
            {summary.datasetSummary.calibrationScenario} (checkpoints{' '}
            {summary.datasetSummary.cal01CheckpointsEvaluated.join(', ')}) with strict isolation of{' '}
            {summary.datasetSummary.blindScenariosIsolated.join(' and ')}.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={handleDownloadSummaryJson}
            className="inline-flex items-center gap-1.5 rounded-sm border border-[#323f52] bg-[#161c26] px-3 py-2 text-xs font-medium text-[#eef2f6] transition-colors hover:border-[#f97316]/50 hover:bg-[#1e2633] whitespace-nowrap shrink-0 cursor-pointer"
          >
            <FileJson className="h-3.5 w-3.5 text-[#38bdf8]" />
            Download Summary JSON
          </button>
          <button
            type="button"
            onClick={handleDownloadFullJson}
            className="inline-flex items-center gap-1.5 rounded-sm bg-[#f97316] px-3.5 py-2 text-xs font-semibold text-[#090c10] transition-colors hover:bg-[#fb923c] whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="h-3.5 w-3.5" />
            Export Full JSON
          </button>
          <button
            type="button"
            onClick={() => void handleRerun()}
            disabled={rerunning}
            className="inline-flex items-center gap-1.5 rounded-sm border border-[#222b38] bg-[#0b0e13] px-3 py-2 text-xs font-medium text-[#9aa8b8] transition-colors hover:border-[#323f52] hover:text-[#eef2f6] disabled:opacity-50 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${rerunning ? 'animate-spin' : ''}`} />
            {rerunning ? 'Re-running…' : 'Re-run'}
          </button>
        </div>
      </div>

      {/* Quick Section Navigation Strip */}
      <nav
        aria-label="Evaluation report sections"
        className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-[#222b38] pb-3 text-xs font-medium text-[#9aa8b8]"
      >
        <a href="#b5-section-a" className="transition-colors hover:text-[#fb923c] whitespace-nowrap">
          A. Executive Summary
        </a>
        <a href="#b5-section-b" className="transition-colors hover:text-[#fb923c] whitespace-nowrap">
          B. Baseline Comparison
        </a>
        <a href="#b5-section-c" className="transition-colors hover:text-[#fb923c] whitespace-nowrap">
          C. Probability Calibration
        </a>
        <a href="#b5-section-d" className="transition-colors hover:text-[#fb923c] whitespace-nowrap">
          D. Robustness Analysis
        </a>
        <a href="#b5-section-e" className="transition-colors hover:text-[#fb923c] whitespace-nowrap">
          E. Uncertainty Quality
        </a>
        <a href="#b5-section-f" className="transition-colors hover:text-[#fb923c] whitespace-nowrap">
          F. Environmental Sensitivity
        </a>
        <a href="#b5-section-g" className="transition-colors hover:text-[#fb923c] whitespace-nowrap">
          G. Scientific Limitations
        </a>
      </nav>

      {/* ===================================================================== */}
      {/* A. EXECUTIVE SUMMARY                                                  */}
      {/* ===================================================================== */}
      <section id="b5-section-a" className="space-y-4">
        <div>
          <h3 className="font-display text-lg font-semibold tracking-tight text-[#eef2f6]">
            A. Executive Summary
          </h3>
          <p className="mt-1 text-xs leading-relaxed text-[#9aa8b8]">
            {summary.headlineVerdict}
          </p>
        </div>

        {/* 4-Column Quantitative Headline Strip */}
        <div className="cmd-kpi-strip grid divide-y divide-[#222b38] rounded-sm sm:grid-cols-2 sm:divide-x lg:grid-cols-4 lg:divide-y-0">
          <div className="p-4">
            <div className="text-xs text-[#9aa8b8]">Full B4 · 60m Brier Score</div>
            <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#3ec481]">
              {fmt4(b4New60?.brierScore)}
            </div>
            <div className="mt-1 font-mono text-[11px] tabular-nums text-[#768598]">
              ECE {fmt4(b4New60?.expectedCalibrationError)} · F1 {fmt4(b4New60?.f1Score)}
            </div>
          </div>

          <div className="p-4">
            <div className="text-xs text-[#9aa8b8]">Uncertainty–Error Rank (60m)</div>
            <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#38bdf8]">
              ρ = {fmt4(unc60?.spearmanUncertaintyVsAbsError)}
            </div>
            <div className="mt-1 font-mono text-[11px] tabular-nums text-[#768598]">
              Pearson r = {fmt4(unc60?.pearsonUncertaintyVsAbsError)} · Q1 err{' '}
              {((unc60?.highConfidenceErrorRate ?? 0) * 100).toFixed(2)}%
            </div>
          </div>

          <div className="p-4">
            <div className="text-xs text-[#9aa8b8]">Robustness &amp; Invariants</div>
            <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#eef2f6]">
              {summary.auditHighlights.completedRobustnessExperiments}/
              {summary.auditHighlights.completedRobustnessExperiments +
                summary.auditHighlights.failedRobustnessExperiments}
            </div>
            <div className="mt-1 font-mono text-[11px] tabular-nums text-[#3ec481]">
              {summary.auditHighlights.allRobustnessInvariantsPreserved
                ? '100% bounds & monotonicity verified'
                : 'Invariant violations detected'}
            </div>
          </div>

          <div className="p-4">
            <div className="text-xs text-[#9aa8b8]">Causality &amp; Blind Isolation</div>
            <div className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#3ec481]">
              {summary.auditHighlights.allTemporalCausalityVerified ? 'Verified' : 'Flagged'}
            </div>
            <div className="mt-1 font-mono text-[11px] tabular-nums text-[#768598]">
              {summary.auditHighlights.totalTemporalAudits} audits ·{' '}
              {meta.seedsUsed.length} deterministic seeds
            </div>
          </div>
        </div>

        {/* Findings & Dataset Metadata Grid */}
        <div className="grid gap-4 lg:grid-cols-[1.5fr_1fr]">
          <div className="cmd-panel rounded-sm p-5">
            <h4 className="text-xs font-semibold tracking-wide text-[#eef2f6]">Main Scientific Findings</h4>
            <ul className="mt-3 space-y-2 text-xs leading-relaxed text-[#c9d4e0]">
              {summary.keyFindings.map((finding, idx) => (
                <li key={idx} className="flex gap-2.5">
                  <span className="font-mono text-[#fb923c] tabular-nums">0{idx + 1}.</span>
                  <span>{finding}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="cmd-panel rounded-sm p-5">
            <h4 className="text-xs font-semibold tracking-wide text-[#eef2f6]">
              Evaluation Dataset &amp; Checkpoint Scope
            </h4>
            <dl className="mt-3 space-y-2 text-xs">
              <div className="flex justify-between gap-2 border-b border-[#1e2734] pb-1.5">
                <dt className="text-[#9aa8b8]">Dataset</dt>
                <dd className="font-mono text-[#eef2f6]">
                  {summary.datasetSummary.datasetName} ({summary.datasetSummary.dataOrigin})
                </dd>
              </div>
              <div className="flex justify-between gap-2 border-b border-[#1e2734] pb-1.5">
                <dt className="text-[#9aa8b8]">Observations</dt>
                <dd className="font-mono tabular-nums text-[#eef2f6]">
                  {summary.datasetSummary.thermalPacketCount.toLocaleString()} thermal ·{' '}
                  {summary.datasetSummary.weatherPacketCount.toLocaleString()} weather
                </dd>
              </div>
              <div className="flex justify-between gap-2 border-b border-[#1e2734] pb-1.5">
                <dt className="text-[#9aa8b8]">Supervised Truth</dt>
                <dd className="font-mono tabular-nums text-[#eef2f6]">
                  {summary.datasetSummary.calibrationScenario} (
                  {summary.datasetSummary.calibrationTruthCount.toLocaleString()} rows)
                </dd>
              </div>
              <div className="flex justify-between gap-2 border-b border-[#1e2734] pb-1.5">
                <dt className="text-[#9aa8b8]">CAL01 Checkpoints</dt>
                <dd className="font-mono tabular-nums text-[#eef2f6]">
                  steps {summary.datasetSummary.cal01CheckpointsEvaluated.join(', ')} (LOCO-CV)
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[#9aa8b8]">Blind Scenarios Isolated</dt>
                <dd className="font-mono text-[#f2b154]">
                  {summary.datasetSummary.blindScenariosIsolated.join(', ')} (truth unaccessed)
                </dd>
              </div>
            </dl>
          </div>
        </div>
      </section>

      {/* ===================================================================== */}
      {/* B. BASELINE COMPARISON                                                */}
      {/* ===================================================================== */}
      <section id="b5-section-b" className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h3 className="font-display text-lg font-semibold tracking-tight text-[#eef2f6]">
              B. Baseline Comparison
            </h3>
            <p className="mt-1 text-xs text-[#9aa8b8]">
              Identical CAL01 checkpoint-separated LOCO-CV across Persistence, uncalibrated
              Physics-Only propagation, and Full Stage B4 probabilistic forecasting.
            </p>
          </div>
          <div className="flex items-center gap-1 rounded-sm border border-[#222b38] bg-[#0b0e13] p-1">
            <button
              type="button"
              onClick={() => setBaselineChartGroup('probabilistic')}
              className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                baselineChartGroup === 'probabilistic'
                  ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                  : 'text-[#9aa8b8] hover:text-[#eef2f6]'
              }`}
            >
              Brier &amp; Log Loss
            </button>
            <button
              type="button"
              onClick={() => setBaselineChartGroup('classification')}
              className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                baselineChartGroup === 'classification'
                  ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                  : 'text-[#9aa8b8] hover:text-[#eef2f6]'
              }`}
            >
              F1 &amp; IoU
            </button>
          </div>
        </div>

        <BaselineMetricComparisonChart
          comparisons={report.baselineComparison.pooledComparisons}
          metricGroup={baselineChartGroup}
        />

        {/* Target Switcher + Detailed Table */}
        <div className="cmd-panel rounded-sm p-4">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1 rounded-sm border border-[#222b38] bg-[#0b0e13] p-1">
              {report.baselineComparison.pooledComparisons.map((tc) => (
                <button
                  key={tc.target}
                  type="button"
                  onClick={() => setSelectedTarget(tc.target)}
                  className={`rounded-sm px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                    selectedTarget === tc.target
                      ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                      : 'text-[#9aa8b8] hover:text-[#eef2f6]'
                  }`}
                >
                  {TARGET_LABELS[tc.target]}
                </button>
              ))}
            </div>
            {activeTargetComparison && (
              <span className="font-mono text-[11px] text-[#768598] tabular-nums">
                n = {activeTargetComparison.baselineMetrics.full_b4.overall.sampleCount.toLocaleString()} cells ·
                base rate {(activeTargetComparison.baselineMetrics.full_b4.overall.baseRate * 100).toFixed(2)}%
              </span>
            )}
          </div>

          {activeTargetComparison && activeBestFinding && (
            <>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#222b38] text-[11px] text-[#9aa8b8]">
                      <th className="py-2 pr-4 font-medium">Forecasting Approach</th>
                      <th className="py-2 px-3 font-medium">Brier ↓</th>
                      <th className="py-2 px-3 font-medium">BSS ↑</th>
                      <th className="py-2 px-3 font-medium">Log Loss ↓</th>
                      <th className="py-2 px-3 font-medium">Precision</th>
                      <th className="py-2 px-3 font-medium">Recall</th>
                      <th className="py-2 px-3 font-medium">F1 ↑</th>
                      <th className="py-2 px-3 font-medium">IoU ↑</th>
                      <th className="py-2 pl-3 font-medium">ECE ↓</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1e2734] font-mono tabular-nums">
                    {(['persistence', 'physics_only', 'full_b4'] as const).map((bid) => {
                      const m = activeTargetComparison.baselineMetrics[bid].overall;
                      return (
                        <tr key={bid} className={bid === 'full_b4' ? 'bg-[#121e1a]' : ''}>
                          <td className="py-2.5 pr-4 font-sans font-medium text-[#eef2f6]">
                            {BASELINE_LABELS[bid]}
                          </td>
                          <td
                            className={`py-2.5 px-3 ${
                              activeBestFinding.bestBrierBaseline === bid
                                ? 'font-semibold text-[#3ec481]'
                                : 'text-[#c9d4e0]'
                            }`}
                          >
                            {fmt4(m.brierScore)}
                            {activeBestFinding.bestBrierBaseline === bid ? ' ★' : ''}
                          </td>
                          <td className="py-2.5 px-3 text-[#c9d4e0]">{fmt4(m.brierSkillScore)}</td>
                          <td
                            className={`py-2.5 px-3 ${
                              activeBestFinding.bestLogLossBaseline === bid
                                ? 'font-semibold text-[#3ec481]'
                                : 'text-[#c9d4e0]'
                            }`}
                          >
                            {fmt4(m.logLoss)}
                            {activeBestFinding.bestLogLossBaseline === bid ? ' ★' : ''}
                          </td>
                          <td className="py-2.5 px-3 text-[#c9d4e0]">{fmt4(m.precision)}</td>
                          <td className="py-2.5 px-3 text-[#c9d4e0]">{fmt4(m.recall)}</td>
                          <td
                            className={`py-2.5 px-3 ${
                              activeBestFinding.bestF1Baseline === bid
                                ? 'font-semibold text-[#3ec481]'
                                : 'text-[#c9d4e0]'
                            }`}
                          >
                            {fmt4(m.f1Score)}
                            {activeBestFinding.bestF1Baseline === bid ? ' ★' : ''}
                          </td>
                          <td
                            className={`py-2.5 px-3 ${
                              activeBestFinding.bestIouBaseline === bid
                                ? 'font-semibold text-[#3ec481]'
                                : 'text-[#c9d4e0]'
                            }`}
                          >
                            {fmt4(m.iou)}
                            {activeBestFinding.bestIouBaseline === bid ? ' ★' : ''}
                          </td>
                          <td
                            className={`py-2.5 pl-3 ${
                              activeBestFinding.bestEceBaseline === bid
                                ? 'font-semibold text-[#3ec481]'
                                : 'text-[#c9d4e0]'
                            }`}
                          >
                            {fmt4(m.expectedCalibrationError)}
                            {activeBestFinding.bestEceBaseline === bid ? ' ★' : ''}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#1e2734] pt-3 font-mono text-[11px] tabular-nums text-[#9aa8b8]">
                <span>
                  ★ marks best approach per metric · Full B4 vs Persistence: ΔBrier{' '}
                  {fmtSigned4(activeTargetComparison.fullB4VsPersistence.brierDelta)}, ΔLogLoss{' '}
                  {fmtSigned4(activeTargetComparison.fullB4VsPersistence.logLossDelta)}, ΔF1{' '}
                  {fmtSigned4(activeTargetComparison.fullB4VsPersistence.f1Delta)}
                </span>
                <span>
                  Full B4 vs Physics-Only: ΔBrier{' '}
                  {fmtSigned4(activeTargetComparison.fullB4VsPhysicsOnly.brierDelta)}, ΔLogLoss{' '}
                  {fmtSigned4(activeTargetComparison.fullB4VsPhysicsOnly.logLossDelta)}, ΔECE{' '}
                  {fmtSigned4(activeTargetComparison.fullB4VsPhysicsOnly.eceDelta)}
                </span>
              </div>
            </>
          )}
        </div>
      </section>

      {/* ===================================================================== */}
      {/* C. PROBABILITY CALIBRATION                                            */}
      {/* ===================================================================== */}
      <section id="b5-section-c" className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h3 className="font-display text-lg font-semibold tracking-tight text-[#eef2f6]">
              C. Probability Calibration
            </h3>
            <p className="mt-1 text-xs text-[#9aa8b8]">
              Reliability curves, expected calibration error (ECE), calibration slope/intercept, and
              Murphy Brier decomposition across approaches.
            </p>
          </div>
          <div className="flex items-center gap-1 rounded-sm border border-[#222b38] bg-[#0b0e13] p-1">
            <button
              type="button"
              onClick={() => setCalibrationTarget('new_affected_30m')}
              className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                calibrationTarget === 'new_affected_30m'
                  ? 'bg-[#38bdf8]/16 text-[#38bdf8] ring-1 ring-inset ring-[#38bdf8]/40'
                  : 'text-[#9aa8b8] hover:text-[#eef2f6]'
              }`}
            >
              30m Newly Affected
            </button>
            <button
              type="button"
              onClick={() => setCalibrationTarget('new_affected_60m')}
              className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                calibrationTarget === 'new_affected_60m'
                  ? 'bg-[#38bdf8]/16 text-[#38bdf8] ring-1 ring-inset ring-[#38bdf8]/40'
                  : 'text-[#9aa8b8] hover:text-[#eef2f6]'
              }`}
            >
              60m Newly Affected
            </button>
          </div>
        </div>

        <div className="grid gap-4 lg:grid-cols-[1.25fr_1fr]">
          <ReliabilityDiagramChart
            diagrams={activeReliabilitySeries}
            title={`Reliability Diagram — ${TARGET_LABELS[calibrationTarget]}`}
          />

          <div className="cmd-panel rounded-sm p-4">
            <h4 className="mb-3 text-xs font-semibold tracking-wide text-[#eef2f6]">
              Calibration Diagnostics &amp; Brier Decomposition
            </h4>
            {activeCalComparison && (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#222b38] text-[11px] text-[#9aa8b8]">
                      <th className="py-2 pr-3 font-medium">Approach</th>
                      <th className="py-2 px-2 font-medium">ECE ↓</th>
                      <th className="py-2 px-2 font-medium">MCE ↓</th>
                      <th className="py-2 px-2 font-medium">Slope</th>
                      <th className="py-2 px-2 font-medium">Intercept</th>
                      <th className="py-2 px-2 font-medium">Rel ↓</th>
                      <th className="py-2 pl-2 font-medium">Res ↑</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1e2734] font-mono tabular-nums">
                    {(['persistence', 'physics_only', 'full_b4'] as const).map((bid) => {
                      const cal = activeCalComparison.baselineMetrics[bid].calibration;
                      return (
                        <tr key={bid} className={bid === 'full_b4' ? 'bg-[#121e1a]' : ''}>
                          <td className="py-2.5 pr-3 font-sans font-medium text-[#eef2f6]">
                            {BASELINE_LABELS[bid]}
                          </td>
                          <td className="py-2.5 px-2 text-[#c9d4e0]">
                            {fmt4(cal.expectedCalibrationError)}
                          </td>
                          <td className="py-2.5 px-2 text-[#c9d4e0]">
                            {fmt4(cal.maxCalibrationError)}
                          </td>
                          <td className="py-2.5 px-2 text-[#c9d4e0]">
                            {fmt4(cal.calibrationSlope)}
                          </td>
                          <td className="py-2.5 px-2 text-[#c9d4e0]">
                            {fmtSigned4(cal.calibrationIntercept)}
                          </td>
                          <td className="py-2.5 px-2 text-[#c9d4e0]">
                            {fmt4(cal.brierDecomposition.reliability)}
                          </td>
                          <td className="py-2.5 pl-2 text-[#3ec481]">
                            {fmt4(cal.brierDecomposition.resolution)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            <p className="mt-3 text-[11px] leading-relaxed text-[#768598]">
              Ideal calibration achieves ECE near 0, calibration slope near 1.0, intercept near 0.0,
              low Murphy Reliability error, and higher Resolution (ability to separate spreading
              fronts from climatological base rate).
            </p>
          </div>
        </div>
      </section>

      {/* ===================================================================== */}
      {/* D. ROBUSTNESS ANALYSIS                                                */}
      {/* ===================================================================== */}
      <section id="b5-section-d" className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h3 className="font-display text-lg font-semibold tracking-tight text-[#eef2f6]">
              D. Robustness Analysis
            </h3>
            <p className="mt-1 text-xs text-[#9aa8b8]">
              Controlled deterministic perturbations across sensor dropout, observation delays,
              missing thermal/weather data, inter-sensor disagreement, extreme wind spikes, and
              reduced sensor quality.
            </p>
          </div>
          <div className="flex items-center gap-1 rounded-sm border border-[#222b38] bg-[#0b0e13] p-1">
            <button
              type="button"
              onClick={() => setRobustnessMetric('brier60')}
              className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                robustnessMetric === 'brier60'
                  ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                  : 'text-[#9aa8b8] hover:text-[#eef2f6]'
              }`}
            >
              ΔBrier 60m
            </button>
            <button
              type="button"
              onClick={() => setRobustnessMetric('f1_60')}
              className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                robustnessMetric === 'f1_60'
                  ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                  : 'text-[#9aa8b8] hover:text-[#eef2f6]'
              }`}
            >
              ΔF1 60m
            </button>
          </div>
        </div>

        <RobustnessDegradationChart results={report.robustnessResults} metric={robustnessMetric} />

        <div className="cmd-panel rounded-sm p-4">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#222b38] text-[11px] text-[#9aa8b8]">
                  <th className="py-2 pr-3 font-medium">Experiment</th>
                  <th className="py-2 px-2 font-medium">Scenario</th>
                  <th className="py-2 px-2 font-medium">Seed</th>
                  <th className="py-2 px-2 font-medium">Affected Pkts</th>
                  <th className="py-2 px-2 font-medium">Mean |Δp60|</th>
                  <th className="py-2 px-2 font-medium">ΔUnc60</th>
                  <th className="py-2 px-2 font-medium">ΔBrier60</th>
                  <th className="py-2 px-2 font-medium">ΔLogLoss60</th>
                  <th className="py-2 px-2 font-medium">ΔF1 60m</th>
                  <th className="py-2 pl-2 font-medium">Invariants</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2734] font-mono tabular-nums">
                {report.robustnessResults.map((r) => {
                  const d60 = r.cal01TargetDegradation.new_affected_60m?.metricDelta ?? null;
                  const isBlind = r.config.targetScenario !== 'CAL01';
                  return (
                    <tr key={r.config.experimentId}>
                      <td className="py-2.5 pr-3 font-sans text-[#eef2f6]">{r.config.label}</td>
                      <td className="py-2.5 px-2 text-[#9aa8b8]">{r.config.targetScenario}</td>
                      <td className="py-2.5 px-2 text-[#768598]">{r.config.seed}</td>
                      <td className="py-2.5 px-2 text-[#c9d4e0]">
                        {((r.affectedThermalPacketCount ?? 0) + (r.affectedWeatherPacketCount ?? 0)).toLocaleString()}
                      </td>
                      <td className="py-2.5 px-2 text-[#c9d4e0]">
                        {fmt4(r.stabilitySummary.meanProbShift60m)}
                      </td>
                      <td className="py-2.5 px-2 text-[#c9d4e0]">
                        {fmtSigned4(r.stabilitySummary.meanUncertaintyShift60m)}
                      </td>
                      <td className="py-2.5 px-2 text-[#c9d4e0]">
                        {isBlind ? 'null' : fmtSigned4(d60?.brierDelta)}
                      </td>
                      <td className="py-2.5 px-2 text-[#c9d4e0]">
                        {isBlind ? 'null' : fmtSigned4(d60?.logLossDelta)}
                      </td>
                      <td className="py-2.5 px-2 text-[#c9d4e0]">
                        {isBlind ? 'null' : fmtSigned4(d60?.f1Delta)}
                      </td>
                      <td className="py-2.5 pl-2">
                        {r.status === 'failed' ? (
                          <span className="text-[#f87171]">Failed</span>
                        ) : r.invariants.allInvariantsPreserved ? (
                          <span className="text-[#3ec481]">Pass</span>
                        ) : (
                          <span className="text-[#f87171]">Violated</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* ===================================================================== */}
      {/* E. UNCERTAINTY QUALITY                                                */}
      {/* ===================================================================== */}
      <section id="b5-section-e" className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h3 className="font-display text-lg font-semibold tracking-tight text-[#eef2f6]">
              E. Uncertainty Quality
            </h3>
            <p className="mt-1 text-xs text-[#9aa8b8]">
              Out-of-fold uncertainty versus actual prediction error across four quartiles,
              observed versus spatially inferred slices, high-confidence error checks, and blind
              horizon snapshots.
            </p>
          </div>
          <div className="flex items-center gap-1 rounded-sm border border-[#222b38] bg-[#0b0e13] p-1">
            <button
              type="button"
              onClick={() => setUncertaintyHorizon('new_affected_30m')}
              className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                uncertaintyHorizon === 'new_affected_30m'
                  ? 'bg-[#38bdf8]/16 text-[#38bdf8] ring-1 ring-inset ring-[#38bdf8]/40'
                  : 'text-[#9aa8b8] hover:text-[#eef2f6]'
              }`}
            >
              30m Horizon
            </button>
            <button
              type="button"
              onClick={() => setUncertaintyHorizon('new_affected_60m')}
              className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                uncertaintyHorizon === 'new_affected_60m'
                  ? 'bg-[#38bdf8]/16 text-[#38bdf8] ring-1 ring-inset ring-[#38bdf8]/40'
                  : 'text-[#9aa8b8] hover:text-[#eef2f6]'
              }`}
            >
              60m Horizon
            </button>
          </div>
        </div>

        {activeUncertaintyCorr && (
          <div className="grid gap-4 lg:grid-cols-[1.2fr_1fr]">
            <UncertaintyQuartileChart analysis={activeUncertaintyCorr} />

            <div className="cmd-panel rounded-sm p-4 space-y-4">
              <h4 className="text-xs font-semibold tracking-wide text-[#eef2f6]">
                Correlation &amp; High-Confidence Error Audit
              </h4>
              <div className="grid grid-cols-2 gap-3 font-mono tabular-nums text-xs">
                <div className="rounded-sm border border-[#1e2734] bg-[#0b0e13] p-3">
                  <div className="font-sans text-[11px] text-[#9aa8b8]">Spearman ρ (Unc vs |e|)</div>
                  <div className="mt-1 text-lg font-semibold text-[#3ec481]">
                    {fmt4(activeUncertaintyCorr.spearmanUncertaintyVsAbsError)}
                  </div>
                </div>
                <div className="rounded-sm border border-[#1e2734] bg-[#0b0e13] p-3">
                  <div className="font-sans text-[11px] text-[#9aa8b8]">Pearson r (Unc vs |e|)</div>
                  <div className="mt-1 text-lg font-semibold text-[#eef2f6]">
                    {fmt4(activeUncertaintyCorr.pearsonUncertaintyVsAbsError)}
                  </div>
                </div>
                <div className="rounded-sm border border-[#1e2734] bg-[#0b0e13] p-3">
                  <div className="font-sans text-[11px] text-[#9aa8b8]">Q1 High-Conf Error Rate</div>
                  <div className="mt-1 text-lg font-semibold text-[#eef2f6]">
                    {((activeUncertaintyCorr.highConfidenceErrorRate ?? 0) * 100).toFixed(2)}%
                  </div>
                  <div className="mt-0.5 text-[10.5px] text-[#768598]">
                    vs {((activeUncertaintyCorr.overallErrorRate ?? 0) * 100).toFixed(2)}% overall
                  </div>
                </div>
                <div className="rounded-sm border border-[#1e2734] bg-[#0b0e13] p-3">
                  <div className="font-sans text-[11px] text-[#9aa8b8]">High-Conf Disproportionately Wrong</div>
                  <div
                    className={`mt-1 text-lg font-semibold ${
                      activeUncertaintyCorr.highConfidenceDisproportionatelyWrong
                        ? 'text-[#f87171]'
                        : 'text-[#3ec481]'
                    }`}
                  >
                    {activeUncertaintyCorr.highConfidenceDisproportionatelyWrong ? 'Yes' : 'No'}
                  </div>
                  <div className="mt-0.5 text-[10.5px] text-[#768598]">
                    Horizon growth +
                    {fmt4(report.uncertaintyAnalysis.horizonUncertaintyGrowth.meanGrowthDelta)} (
                    {(
                      report.uncertaintyAnalysis.horizonUncertaintyGrowth.monotonicGrowthFraction *
                      100
                    ).toFixed(0)}
                    % mono)
                  </div>
                </div>
              </div>

              {activeObservedVsInferred && (
                <div>
                  <h5 className="mb-2 text-[11px] font-semibold tracking-wide text-[#c9d4e0]">
                    Directly Observed vs. Spatially Inferred Cells
                  </h5>
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-[#222b38] text-[11px] text-[#9aa8b8]">
                        <th className="py-1.5 pr-2 font-medium">Slice</th>
                        <th className="py-1.5 px-2 font-medium">Cells</th>
                        <th className="py-1.5 px-2 font-medium">Mean Unc</th>
                        <th className="py-1.5 px-2 font-medium">MAE</th>
                        <th className="py-1.5 px-2 font-medium">Brier</th>
                        <th className="py-1.5 pl-2 font-medium">ECE</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1e2734] font-mono tabular-nums">
                      {[
                        {
                          label: 'Directly Observed',
                          s: activeObservedVsInferred.directlyObserved,
                        },
                        {
                          label: 'Spatially Inferred',
                          s: activeObservedVsInferred.spatiallyInferred,
                        },
                      ].map((row) => (
                        <tr key={row.label}>
                          <td className="py-2 pr-2 font-sans text-[#eef2f6]">{row.label}</td>
                          <td className="py-2 px-2 text-[#c9d4e0]">
                            {row.s.cellCount.toLocaleString()}
                          </td>
                          <td className="py-2 px-2 text-[#c9d4e0]">
                            {fmt4(row.s.meanUncertainty)}
                          </td>
                          <td className="py-2 px-2 text-[#c9d4e0]">{fmt4(row.s.meanAbsError)}</td>
                          <td className="py-2 px-2 text-[#c9d4e0]">{fmt4(row.s.brierScore)}</td>
                          <td className="py-2 pl-2 text-[#c9d4e0]">
                            {fmt4(row.s.expectedCalibrationError)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Four Quartiles Breakdown Table */}
        {activeUncertaintyCorr && (
          <div className="cmd-panel rounded-sm p-4">
            <h4 className="mb-3 text-xs font-semibold tracking-wide text-[#eef2f6]">
              Uncertainty Quartile Calibration Breakdown ({TARGET_LABELS[uncertaintyHorizon]})
            </h4>
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#222b38] text-[11px] text-[#9aa8b8]">
                    <th className="py-2 pr-3 font-medium">Quartile</th>
                    <th className="py-2 px-2 font-medium">Cells</th>
                    <th className="py-2 px-2 font-medium">Mean Unc</th>
                    <th className="py-2 px-2 font-medium">Mean Pred</th>
                    <th className="py-2 px-2 font-medium">Empirical Rate</th>
                    <th className="py-2 px-2 font-medium">MAE</th>
                    <th className="py-2 px-2 font-medium">Brier</th>
                    <th className="py-2 px-2 font-medium">Error Rate</th>
                    <th className="py-2 pl-2 font-medium">ECE</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1e2734] font-mono tabular-nums">
                  {activeUncertaintyCorr.quartiles.map((q) => (
                    <tr key={q.sliceName}>
                      <td className="py-2 pr-3 font-sans text-[#eef2f6]">{q.sliceName}</td>
                      <td className="py-2 px-2 text-[#c9d4e0]">{q.cellCount.toLocaleString()}</td>
                      <td className="py-2 px-2 text-[#c9d4e0]">{fmt4(q.meanUncertainty)}</td>
                      <td className="py-2 px-2 text-[#c9d4e0]">
                        {fmt4(q.meanPredictedProbability)}
                      </td>
                      <td className="py-2 px-2 text-[#c9d4e0]">{fmt4(q.empiricalRate)}</td>
                      <td className="py-2 px-2 text-[#f2b154]">{fmt4(q.meanAbsError)}</td>
                      <td className="py-2 px-2 text-[#3ec481]">{fmt4(q.brierScore)}</td>
                      <td className="py-2 px-2 text-[#c9d4e0]">
                        {q.errorRate !== null ? `${(q.errorRate * 100).toFixed(2)}%` : 'null'}
                      </td>
                      <td className="py-2 pl-2 text-[#c9d4e0]">
                        {fmt4(q.expectedCalibrationError)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* ===================================================================== */}
      {/* F. ENVIRONMENTAL SENSITIVITY                                          */}
      {/* ===================================================================== */}
      <section id="b5-section-f" className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h3 className="font-display text-lg font-semibold tracking-tight text-[#eef2f6]">
              F. Environmental Sensitivity
            </h3>
            <p className="mt-1 text-xs text-[#9aa8b8]">
              Controlled deterministic atmospheric sweeps separating (1) physical propagation model
              response, (2) calibrated forecast probability response, and (3) CAL01 predictive
              accuracy.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1 rounded-sm border border-[#222b38] bg-[#0b0e13] p-1">
            {report.sensitivityResults.map((sw) => (
              <button
                key={sw.sweepId}
                type="button"
                onClick={() => setSelectedSweepId(sw.sweepId)}
                className={`rounded-sm px-2.5 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                  activeSweep?.sweepId === sw.sweepId
                    ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                    : 'text-[#9aa8b8] hover:text-[#eef2f6]'
                }`}
              >
                {sw.factor === 'wind_direction_offset_deg'
                  ? 'Wind Direction'
                  : sw.factor === 'wind_speed_multiplier'
                    ? sw.scenarioId === 'CAL01'
                      ? 'Wind Speed'
                      : 'BLIND01 Wind Speed'
                    : sw.factor === 'humidity_offset_pct'
                      ? 'Humidity'
                      : 'Missing Weather'}
              </button>
            ))}
          </div>
        </div>

        {activeSweep && (
          <>
            <EnvironmentalSensitivityChart sweep={activeSweep} />

            <div className="cmd-panel rounded-sm p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="font-semibold text-[#eef2f6]">
                  {activeSweep.label} · Cutoff Step {activeSweep.cutoffStep} · Seed{' '}
                  {activeSweep.seed}
                </div>
                <div className="font-mono text-[11px] text-[#3ec481]">
                  Physical Response:{' '}
                  {activeSweep.physicallyConsistentResponse ? 'Consistent' : 'Non-Monotonic'} ·
                  Physics Range {(activeSweep.physicsResponseRangeNew60mCells ?? 0).toFixed(1)}{' '}
                  cells · Calibrated Range {activeSweep.responseRangeNew60mCells.toFixed(1)} cells
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#222b38] text-[11px] text-[#9aa8b8]">
                      <th className="py-2 pr-3 font-medium">Sweep Setting</th>
                      <th className="py-2 px-2 font-medium">Physics 60m (cells)</th>
                      <th className="py-2 px-2 font-medium">Atmo Index</th>
                      <th className="py-2 px-2 font-medium">Bearing (°)</th>
                      <th className="py-2 px-2 font-medium">Calibrated 60m (cells)</th>
                      <th className="py-2 px-2 font-medium">Mean |Δp60|</th>
                      <th className="py-2 px-2 font-medium">Mean Unc60</th>
                      <th className="py-2 px-2 font-medium">CAL01 Brier60</th>
                      <th className="py-2 pl-2 font-medium">CAL01 F1 60m</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1e2734] font-mono tabular-nums">
                    {activeSweep.points.map((pt) => (
                      <tr key={pt.label}>
                        <td className="py-2 pr-3 font-sans text-[#eef2f6]">{pt.label}</td>
                        <td className="py-2 px-2 text-[#f2b154]">
                          {(pt.physicsExpectedNew60mCells ?? 0).toFixed(1)}
                        </td>
                        <td className="py-2 px-2 text-[#c9d4e0]">
                          {fmt4(pt.atmosphericSpreadIndex)}
                        </td>
                        <td className="py-2 px-2 text-[#c9d4e0]">
                          {pt.dominantSpreadBearingDeg !== null &&
                          pt.dominantSpreadBearingDeg !== undefined
                            ? pt.dominantSpreadBearingDeg.toFixed(1)
                            : 'null'}
                        </td>
                        <td className="py-2 px-2 text-[#3ec481]">
                          {pt.expectedNewlyAffected60mCells.toFixed(1)}
                        </td>
                        <td className="py-2 px-2 text-[#c9d4e0]">{fmt4(pt.meanAbsProbShift60m)}</td>
                        <td className="py-2 px-2 text-[#c9d4e0]">{fmt4(pt.meanUncertainty60m)}</td>
                        <td className="py-2 px-2 text-[#c9d4e0]">{fmt4(pt.cal01New60Brier)}</td>
                        <td className="py-2 pl-2 text-[#c9d4e0]">{fmt4(pt.cal01New60F1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {activeSweep.accuracyCaveat && (
                <p className="mt-3 border-t border-[#1e2734] pt-2.5 text-[11px] leading-relaxed text-[#9aa8b8]">
                  {activeSweep.accuracyCaveat}
                </p>
              )}
            </div>
          </>
        )}
      </section>

      {/* ===================================================================== */}
      {/* G. SCIENTIFIC LIMITATIONS & PROVENANCE                                */}
      {/* ===================================================================== */}
      <section id="b5-section-g" className="space-y-4">
        <div>
          <h3 className="font-display text-lg font-semibold tracking-tight text-[#eef2f6]">
            G. Scientific Limitations &amp; Data Integrity Provenance
          </h3>
          <p className="mt-1 text-xs text-[#9aa8b8]">
            Explicit methodological boundaries, non-claims, deterministic seed registry, and
            causality/isolation audit metadata.
          </p>
        </div>

        <div className="grid gap-4 lg:grid-cols-[1.4fr_1fr]">
          <div className="cmd-panel rounded-sm p-5">
            <h4 className="text-xs font-semibold tracking-wide text-[#eef2f6]">
              Methodological Limitations &amp; Non-Claims
            </h4>
            <ul className="mt-3 space-y-2.5 text-xs leading-relaxed text-[#c9d4e0]">
              {report.limitations.map((item, idx) => (
                <li key={idx} className="flex gap-2.5">
                  <span className="font-mono text-[#e59834] tabular-nums">0{idx + 1}.</span>
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="cmd-panel rounded-sm p-5 space-y-3">
            <div className="flex items-center gap-2 text-xs font-semibold tracking-wide text-[#eef2f6]">
              <ShieldCheck className="h-4 w-4 text-[#3ec481]" />
              Reproducibility &amp; Isolation Provenance
            </div>
            <dl className="space-y-2 text-xs">
              <div className="flex justify-between gap-2 border-b border-[#1e2734] pb-1.5">
                <dt className="text-[#9aa8b8]">Deterministic Run ID</dt>
                <dd className="font-mono text-[#eef2f6]">{meta.runId}</dd>
              </div>
              <div className="flex justify-between gap-2 border-b border-[#1e2734] pb-1.5">
                <dt className="text-[#9aa8b8]">Models</dt>
                <dd className="font-mono text-[#c9d4e0]">
                  {meta.b3ModelVersion} · {meta.b4ModelVersion}
                </dd>
              </div>
              <div className="flex justify-between gap-2 border-b border-[#1e2734] pb-1.5">
                <dt className="text-[#9aa8b8]">Blind Ground Truth Accessed</dt>
                <dd className="font-mono text-[#3ec481]">
                  {String(report.isolationAudit.blindGroundTruthAccessed)}
                </dd>
              </div>
              <div className="flex justify-between gap-2 border-b border-[#1e2734] pb-1.5">
                <dt className="text-[#9aa8b8]">Original Dataset Mutated</dt>
                <dd className="font-mono text-[#3ec481]">
                  {String(report.isolationAudit.originalDatasetMutated)}
                </dd>
              </div>
              <div className="flex justify-between gap-2 border-b border-[#1e2734] pb-1.5">
                <dt className="text-[#9aa8b8]">Temporal Audits Verified</dt>
                <dd className="font-mono tabular-nums text-[#3ec481]">
                  {report.temporalAudits.filter((a) => a.verifiedNoLeakage).length}/
                  {report.temporalAudits.length} (available_step ≤ cutoff_step)
                </dd>
              </div>
              <div>
                <dt className="text-[#9aa8b8]">Deterministic Seeds</dt>
                <dd className="mt-1 font-mono text-[11px] leading-relaxed tabular-nums text-[#9aa8b8]">
                  {meta.seedsUsed.join(', ')}
                </dd>
              </div>
            </dl>
          </div>
        </div>
      </section>
    </div>
  );
}
