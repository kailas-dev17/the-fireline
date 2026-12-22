import { AlertTriangle, CheckCircle2, Info, ShieldCheck } from 'lucide-react';
import {
  FEATURE_META,
  RISK_CLASSES,
  type Cal01BaselineComparisonRow,
  type RiskClass,
  type TrainedRandomForestModel,
} from '../predictive/types';

interface Cal01ModelReportPanelProps {
  model: TrainedRandomForestModel;
}

const CLASS_TEXT_COLOR: Record<RiskClass, string> = {
  LOW: 'text-[#3ec481]',
  MODERATE: 'text-[#eab308]',
  HIGH: 'text-[#f97316]',
  CRITICAL: 'text-[#ef4444]',
};

function fmtPct(v: number): string {
  return `${(v * 100).toFixed(1)}%`;
}

function fmtNum(v: number | null, digits = 3): string {
  return v === null || !Number.isFinite(v) ? 'N/A' : v.toFixed(digits);
}

function ConfusionMatrix4x4({
  matrix,
  title,
  subtitle,
}: {
  matrix: number[][];
  title: string;
  subtitle: string;
}) {
  return (
    <div className="border border-[#222b38] bg-[#0b0e13]">
      <div className="border-b border-[#222b38] px-4 py-2.5">
        <div className="text-xs font-semibold text-[#eef2f6]">{title}</div>
        <div className="text-[11px] text-[#768598]">{subtitle}</div>
      </div>
      <div className="overflow-x-auto p-3">
        <table className="w-full min-w-[360px] border-collapse text-center font-mono text-[11px] tabular-nums">
          <thead>
            <tr>
              <th className="p-1.5 text-left font-sans font-normal text-[#768598]">
                Actual \ Pred
              </th>
              {RISK_CLASSES.map((rc) => (
                <th key={rc} className={`p-1.5 font-medium ${CLASS_TEXT_COLOR[rc]}`}>
                  {rc.slice(0, 3)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {RISK_CLASSES.map((rc, rIdx) => (
              <tr key={rc}>
                <td
                  className={`border border-[#1e2734] p-1.5 text-left font-medium ${CLASS_TEXT_COLOR[rc]}`}
                >
                  {rc}
                </td>
                {RISK_CLASSES.map((colRc, cIdx) => {
                  const val = matrix[rIdx]?.[cIdx] ?? 0;
                  const isDiag = rIdx === cIdx;
                  return (
                    <td
                      key={colRc}
                      className={`border border-[#1e2734] p-1.5 ${
                        isDiag && val > 0
                          ? 'bg-[#132c20] font-semibold text-[#eef2f6]'
                          : val > 0
                            ? 'bg-[#2a1714] text-[#f87171]'
                            : 'bg-[#07090c] text-[#768598]'
                      }`}
                    >
                      {val.toLocaleString()}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function BaselineTable({
  rows,
  title,
  subtitle,
  tone = 'default',
}: {
  rows: Cal01BaselineComparisonRow[];
  title: string;
  subtitle: string;
  tone?: 'default' | 'legacy';
}) {
  const borderClass = tone === 'legacy' ? 'border-[#544020]' : 'border-[#222b38]';
  const headerBg = tone === 'legacy' ? 'bg-[#171209]' : 'bg-[#0b0e13]';
  return (
    <div className={`border ${borderClass} ${headerBg}`}>
      <div className={`border-b ${borderClass} px-4 py-2.5`}>
        <div
          className={`text-xs font-semibold ${
            tone === 'legacy' ? 'text-[#f2b154]' : 'text-[#eef2f6]'
          }`}
        >
          {title}
        </div>
        <div className="text-[11px] text-[#768598]">{subtitle}</div>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[820px] text-left text-[11px]">
          <thead>
            <tr className={`border-b ${borderClass} text-[#768598]`}>
              <th className="px-4 py-2 font-medium">Model</th>
              <th className="px-2.5 py-2 text-right font-medium">Accuracy</th>
              <th className="px-2.5 py-2 text-right font-medium">Macro-F1 (3/4)</th>
              <th className="px-2.5 py-2 text-right font-medium">HIGH P / R / F1</th>
              <th className="px-2.5 py-2 text-right font-medium">HIGH PR-AUC</th>
              <th className="px-2.5 py-2 text-right font-medium">HIGH Brier</th>
              <th className="px-2.5 py-2 text-right font-medium">MC LogLoss</th>
              <th className="px-4 py-2 text-right font-medium">NF HIGH PR-AUC</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#1e2633] font-mono tabular-nums">
            {rows.map((row) => {
              const isRf = row.modelId === 'random_forest_cal01';
              const isB4 = row.modelId === 'b4_forecast';
              const m = row.metrics;
              return (
                <tr
                  key={row.modelId}
                  className={
                    isRf
                      ? tone === 'legacy'
                        ? 'bg-[#e59834]/10'
                        : 'bg-[#f97316]/8'
                      : 'hover:bg-[#161c26]/60'
                  }
                >
                  <td className="px-4 py-2 font-sans">
                    <div
                      className={`font-medium ${
                        isRf
                          ? tone === 'legacy'
                            ? 'text-[#f2b154]'
                            : 'text-[#fb923c]'
                          : isB4
                            ? 'text-[#38bdf8]'
                            : 'text-[#eef2f6]'
                      }`}
                    >
                      {row.label}
                    </div>
                    <div className="max-w-[280px] text-[10px] leading-snug text-[#768598]">
                      {row.description}
                    </div>
                  </td>
                  <td className="px-2.5 py-2 text-right text-[#eef2f6]">{fmtPct(m.accuracy)}</td>
                  <td className="px-2.5 py-2 text-right text-[#eef2f6]">{fmtPct(m.macroF1)}</td>
                  <td className="px-2.5 py-2 text-right text-[#9aa8b8]">
                    {fmtPct(m.highBinary.precision)} / {fmtPct(m.highBinary.recall)} /{' '}
                    {fmtPct(m.highBinary.f1)}
                  </td>
                  <td className="px-2.5 py-2 text-right text-[#3ec481]">
                    {fmtNum(m.highBinary.prAuc)}
                  </td>
                  <td className="px-2.5 py-2 text-right text-[#9aa8b8]">
                    {fmtNum(m.highBinary.brierScore)}
                  </td>
                  <td className="px-2.5 py-2 text-right text-[#9aa8b8]">
                    {fmtNum(m.multiclassLogLoss)}
                  </td>
                  <td className="px-4 py-2 text-right text-[#38bdf8]">
                    {fmtNum(m.nearFront.highPrAuc)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/**
 * Displays complete scientific provenance, 6-feature support envelope, Phase 3 nested
 * leakage-free LOCO CV, forward-only three-way split ([18,30,42] -> val 54 -> test 66),
 * baseline comparisons, and any archived upstream-leaked legacy Phase 2 snapshot.
 */
export function Cal01ModelReportPanel({ model }: Cal01ModelReportPanelProps) {
  const report = model.cal01Report;
  if (!report) return null;

  const isPhase3 = report.validationPipelineVersion === 'phase3_leakage_free_nested_v1';
  const iso = report.upstreamIsolation;
  const loco = report.loco.pooledOof;
  const fwd = report.forwardTemporal;
  const fwd3 = report.forwardThreeWay;
  const legacy = report.legacyPhase2Snapshot;

  return (
    <div className="space-y-4">
      {/* Schema, Pipeline Version & Upstream Isolation Provenance */}
      <div className="space-y-3 border border-[#222b38] bg-[#0b0e13] p-4 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div
            className={`flex items-center gap-2 font-semibold ${
              isPhase3 ? 'text-[#3ec481]' : 'text-[#f2b154]'
            }`}
          >
            {isPhase3 ? (
              <ShieldCheck className="h-4 w-4 shrink-0" />
            ) : (
              <AlertTriangle className="h-4 w-4 shrink-0" />
            )}
            <span>
              {isPhase3
                ? `Phase 3 Leakage-Free CAL01 Report · ${report.version}`
                : `Legacy Phase 2 CAL01 Report (Upstream-Leaked) · ${report.version}`}
            </span>
          </div>
          <span className="font-mono text-[11px] text-[#9aa8b8] tabular-nums">
            {report.cohortSize.toLocaleString()} rows · {report.checkpoints.length} checkpoints ·
            B3 thr {report.b3BurningThreshold}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-3 text-[11px] sm:grid-cols-4">
          <div className="border border-[#1e2633] bg-[#07090c] p-2.5">
            <div className="text-[#768598]">Trained Scenario</div>
            <div className="mt-0.5 font-mono text-[#eef2f6]">CAL01 only (blind isolated)</div>
          </div>
          <div className="border border-[#1e2633] bg-[#07090c] p-2.5">
            <div className="text-[#768598]">Class Distribution</div>
            <div className="mt-0.5 font-mono text-[#eef2f6] tabular-nums">
              L {report.classDistribution.LOW.toLocaleString()} · M{' '}
              {report.classDistribution.MODERATE} · H {report.classDistribution.HIGH}
            </div>
          </div>
          <div className="border border-[#1e2633] bg-[#07090c] p-2.5">
            <div className="text-[#768598]">Dataset Fingerprint</div>
            <div
              className="mt-0.5 font-mono text-[#38bdf8] truncate"
              title={report.datasetFingerprint ?? 'Not computed for legacy snapshot'}
            >
              {report.datasetFingerprint
                ? `${report.datasetFingerprint.slice(0, 16)}…`
                : 'Legacy (none)'}
            </div>
          </div>
          <div className="border border-[#1e2633] bg-[#07090c] p-2.5">
            <div className="text-[#768598]">Discrete Decision Rule</div>
            <div className="mt-0.5 font-mono text-[#38bdf8]">
              {model.discreteDecisionRule === 'balanced_prior_adjusted'
                ? 'Balanced prior ratio'
                : 'Argmax'}
            </div>
          </div>
        </div>

        {/* Phase 3 Upstream Isolation Verification Strip */}
        {iso && (
          <div className="border border-[#1f4d36] bg-[#09140f] px-3 py-2.5 text-[11px]">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-[#3ec481]">
                Upstream Isolation Checks (Per-Fold Checkpoint Restriction)
              </span>
              {report.nestedPipelineStats && (
                <span className="font-mono text-[10px] text-[#9aa8b8] tabular-nums">
                  {report.nestedPipelineStats.uniqueRestrictedB2B3Fits} unique B2/B3 fits ·{' '}
                  {report.nestedPipelineStats.uniqueRestrictedB4Fits} B4 fits ·{' '}
                  {(report.nestedPipelineStats.durationMs / 1000).toFixed(1)}s
                </span>
              )}
            </div>
            <div className="grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[10px] text-[#c3e9d6] sm:grid-cols-4">
              <span>{iso.b2TruthRestricted ? '✓' : '✗'} B2 truth restricted</span>
              <span>{iso.b2TelemetryRestricted ? '✓' : '✗'} B2 telemetry capped</span>
              <span>{iso.b3ModelRestricted ? '✓' : '✗'} B3 weights restricted</span>
              <span>{iso.b3ThresholdRestricted ? '✓' : '✗'} B3 threshold restricted</span>
              <span>{iso.b4BaselineRestricted ? '✓' : '✗'} B4 baseline restricted</span>
              <span>{iso.nestedTrainingOofVerified ? '✓' : '✗'} Nested train OOF</span>
              <span>{iso.checkpoint66UntouchedDuringSelection ? '✓' : '✗'} CP 66 untouched</span>
              <span>{iso.blindGroundTruthAccessed === false ? '✓' : '✗'} Blind truth isolated</span>
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          <span className="mr-1 text-[#768598]">6 Causal Features:</span>
          {report.featureNames.map((f) => (
            <span
              key={f}
              className="rounded-sm border border-[#283445] bg-[#10151c] px-2 py-0.5 font-mono text-[10px] text-[#38bdf8]"
            >
              {FEATURE_META[f].label}
            </span>
          ))}
        </div>

        <div className="flex items-start gap-2 rounded-sm border border-[#323f52] bg-[#10151c] px-3 py-2 text-[11px] text-[#9aa8b8]">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#38bdf8]" />
          <span>
            <strong className="text-[#eef2f6]">Omitted training class: CRITICAL (0 rows).</strong>{' '}
            CRITICAL remains strictly reserved for the deterministic active-burning rule (
            <code>CellState.Burning</code>). Macro-F1 spans <strong>3 of 4</strong> risk classes.
            Forest leaf proportions remain unweighted empirical distributions for honest Brier and
            log-loss reporting.
          </span>
        </div>
      </div>

      {/* Phase 3 Feature Support Ranges & OOD Envelope */}
      {report.featureSupportRanges && report.featureSupportRanges.length > 0 && (
        <div className="border border-[#222b38] bg-[#0b0e13]">
          <div className="border-b border-[#222b38] px-4 py-2.5">
            <div className="text-xs font-semibold text-[#eef2f6]">
              CAL01 Feature Support Envelope (Used for Live OOD Warnings — Never Clamped)
            </div>
            <div className="text-[11px] text-[#768598]">
              Live weather inputs outside these min–max bounds trigger an explicit out-of-distribution
              banner on the Risk Map tab.
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[660px] text-left text-[11px]">
              <thead>
                <tr className="border-b border-[#222b38] text-[#768598]">
                  <th className="px-4 py-2 font-medium">Feature</th>
                  <th className="px-2.5 py-2 text-right font-medium">Min</th>
                  <th className="px-2.5 py-2 text-right font-medium">Q1</th>
                  <th className="px-2.5 py-2 text-right font-medium">Median</th>
                  <th className="px-2.5 py-2 text-right font-medium">Q3</th>
                  <th className="px-2.5 py-2 text-right font-medium">Max</th>
                  <th className="px-4 py-2 text-right font-medium">Mean ± Std</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2633] font-mono tabular-nums">
                {report.featureSupportRanges.map((r) => (
                  <tr key={r.feature} className="hover:bg-[#161c26]/60">
                    <td className="px-4 py-1.5 font-sans text-[#eef2f6]">
                      {FEATURE_META[r.feature].label}{' '}
                      <span className="text-[10px] text-[#768598]">
                        ({FEATURE_META[r.feature].unit || 'unitless'})
                      </span>
                    </td>
                    <td className="px-2.5 py-1.5 text-right text-[#f2b154]">{r.min.toFixed(2)}</td>
                    <td className="px-2.5 py-1.5 text-right text-[#9aa8b8]">{r.q1.toFixed(2)}</td>
                    <td className="px-2.5 py-1.5 text-right text-[#eef2f6]">{r.median.toFixed(2)}</td>
                    <td className="px-2.5 py-1.5 text-right text-[#9aa8b8]">{r.q3.toFixed(2)}</td>
                    <td className="px-2.5 py-1.5 text-right text-[#f2b154]">{r.max.toFixed(2)}</td>
                    <td className="px-4 py-1.5 text-right text-[#768598]">
                      {r.mean.toFixed(2)} ± {r.std.toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* LOCO Pooled Baseline Comparison + Confusion Matrix */}
      <BaselineTable
        rows={report.loco.baselines}
        title={
          isPhase3
            ? 'Strictly Leakage-Free Nested LOCO CV — Pooled Out-of-Fold Baseline Comparison'
            : 'Legacy Phase 2 LOCO CV (Upstream-Leaked — Not Valid Out-of-Fold)'
        }
        subtitle={`All 5 CAL01 checkpoints (${report.checkpoints.join(', ')}) · NF = near-front hard-negative subset (causal B3 distance ≤ ${loco.nearFront.distanceThresholdM} m, n=${loco.nearFront.sampleCount.toLocaleString()}, hard neg=${loco.nearFront.hardNegativeCount.toLocaleString()})`}
        tone={isPhase3 ? 'default' : 'legacy'}
      />

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="xl:col-span-5">
          <ConfusionMatrix4x4
            matrix={loco.confusionMatrix}
            title={
              isPhase3
                ? 'Nested LOCO 4×4 Confusion Matrix (RF)'
                : 'Legacy Phase 2 LOCO Confusion Matrix'
            }
            subtitle={`Pooled across ${loco.sampleCount.toLocaleString()} out-of-fold rows (CRITICAL omitted in training)`}
          />
        </div>

        {/* Per-Checkpoint LOCO Fold Table */}
        <div className="border border-[#222b38] bg-[#0b0e13] xl:col-span-7">
          <div className="border-b border-[#222b38] px-4 py-2.5">
            <div className="text-xs font-semibold text-[#eef2f6]">
              LOCO Per-Checkpoint Held-Out Performance (Random Forest)
            </div>
            <div className="text-[11px] text-[#768598]">
              {isPhase3
                ? 'Outer fold excludes held-out CP from B2, B3, B4 & RF; training rows use inner nested B2/B3 fits.'
                : 'Each fold held out CP from RF only; upstream B2/B3 was shared across all 5 checkpoints.'}
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[540px] text-left text-[11px]">
              <thead>
                <tr className="border-b border-[#222b38] text-[#768598]">
                  <th className="px-4 py-2 font-medium">Held-Out CP</th>
                  <th className="px-2 py-2 text-right font-medium">L / M / H</th>
                  <th className="px-2 py-2 text-right font-medium">Acc</th>
                  <th className="px-2 py-2 text-right font-medium">Macro-F1</th>
                  <th className="px-2 py-2 text-right font-medium">HIGH PR-AUC</th>
                  <th className="px-4 py-2 text-right font-medium">MC LogLoss</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2633] font-mono tabular-nums">
                {report.loco.perCheckpointFolds.map((f) => (
                  <tr key={f.heldOutCutoffStep} className="hover:bg-[#161c26]/60">
                    <td className="px-4 py-2 text-[#eef2f6]">
                      Step {f.heldOutCutoffStep} ({f.heldOutCutoffStep * 10}m)
                    </td>
                    <td className="px-2 py-2 text-right text-[#9aa8b8]">
                      {f.classSupport.LOW}/{f.classSupport.MODERATE}/{f.classSupport.HIGH}
                    </td>
                    <td className="px-2 py-2 text-right text-[#eef2f6]">
                      {fmtPct(f.metrics.accuracy)}
                    </td>
                    <td className="px-2 py-2 text-right text-[#eef2f6]">
                      {fmtPct(f.metrics.macroF1)}
                    </td>
                    <td className="px-2 py-2 text-right text-[#3ec481]">
                      {fmtNum(f.metrics.highBinary.prAuc)}
                    </td>
                    <td className="px-4 py-2 text-right text-[#9aa8b8]">
                      {fmtNum(f.metrics.multiclassLogLoss)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Phase 3 Forward-Only Three-Way Temporal Split */}
      {fwd3 ? (
        <div className="space-y-4">
          <div className="border border-[#283445] bg-[#0b0e13]">
            <div className="border-b border-[#222b38] px-4 py-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-[#eef2f6]">
                  Forward-Only Three-Way Split: Train [{fwd3.trainCheckpoints.join(', ')}] (telemetry
                  ≤ {fwd3.maxCalibrationTelemetryStep}) → Val [{fwd3.validationCheckpoint}] →
                  Untouched Test [{fwd3.testCheckpoint}]
                </div>
                <span className="font-mono text-[10px] text-[#38bdf8]">
                  Selected rule: {fwd3.selectedDecisionRule}
                </span>
              </div>
              <div className="mt-0.5 text-[11px] text-[#768598]">
                {fwd3.selectionCriterion} · Val CP {fwd3.validationCheckpoint} n=
                {fwd3.validationCount.toLocaleString()} (L {fwd3.validationClassSupport.LOW} / M{' '}
                {fwd3.validationClassSupport.MODERATE} / H {fwd3.validationClassSupport.HIGH}) ·
                Test CP {fwd3.testCheckpoint} n={fwd3.testCount.toLocaleString()} (L{' '}
                {fwd3.testClassSupport.LOW} / M {fwd3.testClassSupport.MODERATE} / H{' '}
                {fwd3.testClassSupport.HIGH})
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-[11px]">
                <thead>
                  <tr className="border-b border-[#222b38] text-[#768598]">
                    <th className="px-4 py-2 font-medium">
                      Validation Candidate Rule (CP {fwd3.validationCheckpoint})
                    </th>
                    <th className="px-2.5 py-2 text-right font-medium">Val Acc</th>
                    <th className="px-2.5 py-2 text-right font-medium">Val Macro-F1</th>
                    <th className="px-2.5 py-2 text-right font-medium">Val HIGH F1</th>
                    <th className="px-2.5 py-2 text-right font-medium">Val HIGH PR-AUC</th>
                    <th className="px-4 py-2 text-right font-medium">Val MC LogLoss</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1e2633] font-mono tabular-nums">
                  {fwd3.ruleCandidatesOnValidation.map((cand) => {
                    const selected = cand.rule === fwd3.selectedDecisionRule;
                    return (
                      <tr
                        key={cand.rule}
                        className={selected ? 'bg-[#28a366]/10' : 'hover:bg-[#161c26]/60'}
                      >
                        <td className="px-4 py-2 font-sans">
                          <span className={selected ? 'font-semibold text-[#3ec481]' : 'text-[#eef2f6]'}>
                            {cand.rule}
                          </span>
                          {selected && (
                            <span className="ml-2 rounded-sm border border-[#28a366]/45 bg-[#28a366]/15 px-1.5 py-0.5 text-[10px] font-mono text-[#3ec481]">
                              Selected
                            </span>
                          )}
                        </td>
                        <td className="px-2.5 py-2 text-right text-[#eef2f6]">
                          {fmtPct(cand.valAccuracy)}
                        </td>
                        <td className="px-2.5 py-2 text-right text-[#eef2f6]">
                          {fmtPct(cand.valMacroF1)}
                        </td>
                        <td className="px-2.5 py-2 text-right text-[#f97316]">
                          {fmtPct(cand.valHighF1)}
                        </td>
                        <td className="px-2.5 py-2 text-right text-[#3ec481]">
                          {fmtNum(cand.valHighPrAuc)}
                        </td>
                        <td className="px-4 py-2 text-right text-[#9aa8b8]">
                          {fmtNum(cand.valMulticlassLogLoss)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <BaselineTable
            rows={fwd3.testBaselines}
            title={`Untouched Final Forward Test — Checkpoint ${fwd3.testCheckpoint} (Scored Once)`}
            subtitle={`Upstream B3 thr ${fwd3.upstreamB3BurningThreshold} (fit strictly on [${fwd3.trainCheckpoints.join(', ')}], telemetry ≤ ${fwd3.maxCalibrationTelemetryStep}) · B4 fit strictly on [${fwd3.trainCheckpoints.join(', ')}]`}
          />

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
            <div className="xl:col-span-5">
              <ConfusionMatrix4x4
                matrix={fwd3.testMetrics.confusionMatrix}
                title={`Untouched Test CP ${fwd3.testCheckpoint} Confusion Matrix`}
                subtitle={`Rule: ${fwd3.selectedDecisionRule} · n=${fwd3.testCount.toLocaleString()} future rows`}
              />
            </div>
            <div className="flex flex-col justify-between border border-[#222b38] bg-[#0b0e13] p-4 text-[11px] text-[#9aa8b8] xl:col-span-7">
              <div className="space-y-1.5">
                <div className="text-xs font-semibold text-[#eef2f6]">
                  Forward Split Provenance
                </div>
                <p>
                  • Training partition <span className="font-mono text-[#eef2f6]">[{fwd3.trainCheckpoints.join(', ')}]</span> uses inner nested B2/B3 calibration capped at <span className="font-mono text-[#eef2f6]">available_step ≤ {fwd3.maxCalibrationTelemetryStep}</span>.
                </p>
                <p>
                  • Validation checkpoint <span className="font-mono text-[#eef2f6]">{fwd3.validationCheckpoint}</span> selects only the discrete decision rule (<span className="font-mono">argmax</span> vs. <span className="font-mono">balanced_prior_adjusted</span>) without touching RF weights or tree leaves.
                </p>
                <p>
                  • Final test checkpoint <span className="font-mono text-[#eef2f6]">{fwd3.testCheckpoint}</span> was constructed and scored strictly once after rule selection completed.
                </p>
              </div>
              <div className="mt-3 border-t border-[#1e2633] pt-2.5 font-mono text-[10px] text-[#768598]">
                B3: {fwd3.upstreamB3ModelVersion} · B4: {fwd3.upstreamB4ModelVersion}
              </div>
            </div>
          </div>
        </div>
      ) : (
        <BaselineTable
          rows={fwd.baselines}
          title={`Forward-Only Temporal Validation (Separate from LOCO): Train [${fwd.trainCheckpoints.join(', ')}] → Test [${fwd.testCheckpoints.join(', ')}]`}
          subtitle={`${fwd.trainCount.toLocaleString()} train rows / ${fwd.testCount.toLocaleString()} future test rows · Class support L ${fwd.classSupport.LOW} / M ${fwd.classSupport.MODERATE} / H ${fwd.classSupport.HIGH}`}
          tone={isPhase3 ? 'default' : 'legacy'}
        />
      )}

      {/* Archived Legacy Phase 2 Upstream-Leaked Snapshot (Distinct Amber Warning Zone) */}
      {legacy && (
        <div className="space-y-3 border border-[#6e4b16] bg-[#140e05] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-[#f2b154]">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>
                Legacy Phase 2 Archive — {legacy.id} (Historically Reported · Upstream-Leaked)
              </span>
            </div>
            <span className="rounded-sm border border-[#e59834]/45 bg-[#e59834]/15 px-2 py-0.5 font-mono text-[10px] uppercase text-[#f2b154]">
              Not Valid OOF
            </span>
          </div>
          <p className="text-[11px] leading-relaxed text-[#f2d092]/90">
            {legacy.leakageDisclosure} Preserved verbatim for scientific auditability and kept
            strictly separate from Phase 3 metrics above.
          </p>
          <BaselineTable
            rows={legacy.locoBaselines}
            title={`Archived ${legacy.id} LOCO Table (Upstream-Leaked Reference Only)`}
            subtitle={`${legacy.cohortSize.toLocaleString()} rows · Shared global B3 thr ${legacy.b3BurningThreshold ?? 'N/A'} fit across all 5 checkpoints · Trained ${legacy.trainedAt}`}
            tone="legacy"
          />
        </div>
      )}

      {/* Explicit Scientific Limitations */}
      <div className="space-y-1.5 border border-[#544020] bg-[#171209] p-3.5 text-[11px]">
        <div className="flex items-center gap-1.5 font-semibold text-[#f2b154]">
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
          Scientific Limitations &amp; Scope Disclosures
        </div>
        <ul className="space-y-1 text-[#f2d092]/90">
          {report.limitations.map((lim, i) => (
            <li key={i}>• {lim}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}
