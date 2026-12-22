import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  Download,
  Info,
  Lightbulb,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';
import { buildDecisionIntelligenceReport } from '../decisionIntel/engine';
import {
  serializeDecisionReportToCsv,
  serializeDecisionReportToJson,
} from '../decisionIntel/exportUtils';
import type {
  ConfidenceLevel,
  EvidenceProvenanceTag,
  PersistedEvidencePayload,
} from '../decisionIntel/types';
import type { AgentSystemState } from '../agents/types';
import { PRESET_META } from '../engine/gridInit';
import { firelineApi } from '../lib/api';
import { triggerTextDownload } from '../optimization/exportUtils';
import type { FeatureVector, GridPredictionSummary } from '../predictive/types';
import type {
  SimulationGridData,
  SimulationMetrics,
  TerrainPresetId,
} from '../types/fireline';
import { computeThreatenedAssetsIntelligence } from '../visualization/operationalIntelligence';

interface DecisionIntelligenceViewProps {
  presetId: TerrainPresetId;
  seed: number;
  grid: SimulationGridData;
  metrics: SimulationMetrics;
  agentState: AgentSystemState;
  predictionSummary: GridPredictionSummary;
  featureVectors: FeatureVector[];
  envelopeGrid: Uint8Array;
  onNavigate: (tab: 'simulation' | 'agents' | 'evaluation' | 'explorer' | 'predictive') => void;
}

const PROVENANCE_STYLE: Record<EvidenceProvenanceTag, { label: string; cls: string }> = {
  observed_simulation: {
    label: 'Observed Sim Output',
    cls: 'border-[#28a366]/60 bg-[#0e1f17] text-[#3ec481]',
  },
  derived_metric: {
    label: 'Derived Metric',
    cls: 'border-[#38bdf8]/50 bg-[#0c1d28] text-[#7dd3fc]',
  },
  synthetic_benchmark: {
    label: 'Synthetic Benchmark',
    cls: 'border-[#a78bfa]/50 bg-[#191429] text-[#c4b5fd]',
  },
  heuristic_recommendation: {
    label: 'Heuristic Recommendation',
    cls: 'border-[#e59834]/50 bg-[#22190c] text-[#f2b154]',
  },
  insufficient_evidence: {
    label: 'Insufficient Evidence',
    cls: 'border-[#4b5d54] bg-[#141a17] text-[#9aa8b8]',
  },
};

const CONFIDENCE_STYLE: Record<ConfidenceLevel, string> = {
  high: 'text-[#3ec481]',
  moderate: 'text-[#7dd3fc]',
  low: 'text-[#f2b154]',
  insufficient: 'text-[#9aa8b8]',
};

function fmtPValue(p: number | null): string {
  if (p === null || !Number.isFinite(p)) return 'N/A';
  if (p < 0.0001) return '<0.0001';
  return p.toFixed(4);
}

export function DecisionIntelligenceView({
  presetId,
  seed,
  grid,
  metrics,
  agentState,
  predictionSummary,
  featureVectors,
  envelopeGrid,
  onNavigate,
}: DecisionIntelligenceViewProps) {
  const [evidence, setEvidence] = useState<PersistedEvidencePayload>({
    multiSeedExperiments: [],
    stressBatches: [],
    lastUpdatedAt: null,
  });
  const [loading, setLoading] = useState(true);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [strategyFilter, setStrategyFilter] = useState<'all' | 'optimized_better' | 'baseline_better' | 'negligible_or_tied'>('all');

  async function loadEvidence() {
    setLoading(true);
    setFetchError(null);
    try {
      const payload = await firelineApi.getDecisionEvidence();
      setEvidence(payload);
    } catch (err) {
      setFetchError(
        err instanceof Error
          ? `Persisted benchmark archive unavailable (${err.message}). Showing live simulation analysis only.`
          : 'Persisted benchmark archive unavailable. Showing live simulation analysis only.'
      );
      setEvidence({ multiSeedExperiments: [], stressBatches: [], lastUpdatedAt: null });
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadEvidence();
  }, []);

  const threatenedAssets = useMemo(
    () => computeThreatenedAssetsIntelligence(grid, predictionSummary, featureVectors, envelopeGrid),
    [grid, predictionSummary, featureVectors, envelopeGrid]
  );

  const report = useMemo(
    () =>
      buildDecisionIntelligenceReport({
        presetId,
        seed,
        metrics,
        agents: agentState.agents,
        priorityTargets: agentState.priorityTargets,
        threatenedAssets,
        predictionSummary,
        unattendedThreats: agentState.metrics.unattendedThreats,
        duplicateAssignments: agentState.metrics.duplicateAssignments,
        averageResponseTimeMin: agentState.metrics.averageResponseTimeMin,
        reassignmentThresholdPct: agentState.config.reassignmentThresholdPct,
        multiSeedBatches: evidence.multiSeedExperiments,
        stressBatches: evidence.stressBatches,
      }),
    [
      presetId,
      seed,
      metrics,
      agentState,
      threatenedAssets,
      predictionSummary,
      evidence,
    ]
  );

  const filteredFindings = useMemo(() => {
    if (strategyFilter === 'all') return report.strategyAnalysis.findings;
    return report.strategyAnalysis.findings.filter((f) => f.classification === strategyFilter);
  }, [report.strategyAnalysis.findings, strategyFilter]);

  return (
    <div className="space-y-6">
      {/* Header Ribbon & Provenance Legend */}
      <div className="border border-[#222b38] bg-[#10151c] p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="font-display text-base font-semibold text-[#eef2f6]">
              Explainable Decision Intelligence
            </h2>
            <p className="text-xs text-[#9aa8b8]">
              Deterministic recommendations and strategy insights grounded strictly in live state ({PRESET_META[presetId].name} · Seed {seed} · Step {metrics.tick}) and persisted F1–F5 benchmarks.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => void loadEvidence()}
              className="inline-flex items-center gap-1.5 border border-[#222b38] bg-[#07090c] px-3 py-1.5 text-xs text-[#eef2f6] hover:border-[#28a366] cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              Refresh Evidence
            </button>
            <button
              type="button"
              onClick={() =>
                triggerTextDownload(
                  `fireline-decision-intel-${presetId}-t${metrics.tick}.csv`,
                  serializeDecisionReportToCsv(report),
                  'text/csv;charset=utf-8'
                )
              }
              className="inline-flex items-center gap-1.5 border border-[#222b38] bg-[#07090c] px-3 py-1.5 text-xs text-[#eef2f6] hover:border-[#28a366] cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" /> Export CSV
            </button>
            <button
              type="button"
              onClick={() =>
                triggerTextDownload(
                  `fireline-decision-intel-${presetId}-t${metrics.tick}.json`,
                  serializeDecisionReportToJson(report),
                  'application/json'
                )
              }
              className="inline-flex items-center gap-1.5 bg-[#28a366] px-3 py-1.5 text-xs font-medium text-[#06110b] hover:bg-[#3ec481] cursor-pointer"
            >
              <Download className="h-3.5 w-3.5" /> Export JSON
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono">
          {Object.entries(PROVENANCE_STYLE).map(([k, v]) => (
            <span key={k} className={`border px-2 py-0.5 ${v.cls}`}>
              {v.label}
            </span>
          ))}
        </div>

        {fetchError && (
          <div className="border border-[#5a4319] bg-[#1d170c] px-3 py-2 text-xs text-[#f2b154]">
            {fetchError}
          </div>
        )}
      </div>

      {/* Operational Context Strip */}
      <div className="grid grid-cols-2 divide-y divide-[#222b38] border border-[#222b38] bg-[#10151c] sm:grid-cols-3 lg:grid-cols-6 lg:divide-x lg:divide-y-0">
        <div className="p-3.5">
          <div className="text-[11px] text-[#9aa8b8]">Active Burning</div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#f87171] tabular-nums">
            {report.liveContext.burningCells}
            <span className="ml-1 text-[11px] font-normal text-[#768598]">cells</span>
          </div>
          <div className="text-[10px] font-mono text-[#768598]">{report.liveContext.totalAffectedHa} ha affected</div>
        </div>
        <div className="p-3.5">
          <div className="text-[11px] text-[#9aa8b8]">Suppression Units</div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#eef2f6] tabular-nums">
            {report.liveContext.activeSuppressionUnits}
          </div>
          <div className="text-[10px] font-mono text-[#768598]">{report.liveContext.remainingResourcePct}% water left</div>
        </div>
        <div className="p-3.5">
          <div className="text-[11px] text-[#9aa8b8]">Unattended Threats</div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#f2b154] tabular-nums">
            {report.liveContext.unattendedThreats}
          </div>
          <div className="text-[10px] font-mono text-[#768598]">dup: {report.liveContext.duplicateAssignments}</div>
        </div>
        <div className="p-3.5">
          <div className="text-[11px] text-[#9aa8b8]">Multi-Seed Archive</div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#c4b5fd] tabular-nums">
            {report.evidenceInventory.multiSeedBatchesCount}
          </div>
          <div className="text-[10px] font-mono text-[#768598]">F1/F2 batches</div>
        </div>
        <div className="p-3.5">
          <div className="text-[11px] text-[#9aa8b8]">Stress Archive</div>
          <div className="mt-1 font-mono text-lg font-semibold text-[#c4b5fd] tabular-nums">
            {report.evidenceInventory.stressScenariosCount}
          </div>
          <div className="text-[10px] font-mono text-[#768598]">{report.evidenceInventory.stressBatchesCount} suites</div>
        </div>
        <div className="p-3.5">
          <div className="text-[11px] text-[#9aa8b8]">Strategy Split</div>
          <div className="mt-1 font-mono text-sm font-semibold tabular-nums">
            <span className="text-[#3ec481]">{report.strategyAnalysis.optimizedAdvantageCount}O</span>
            <span className="mx-1 text-[#768598]">/</span>
            <span className="text-[#f2b154]">{report.strategyAnalysis.baselineAdvantageCount}B</span>
            <span className="mx-1 text-[#768598]">/</span>
            <span className="text-[#9aa8b8]">{report.strategyAnalysis.negligibleCount}T</span>
          </div>
          <div className="text-[10px] font-mono text-[#768598]">incl. {report.strategyAnalysis.mixedCount} mixed</div>
        </div>
      </div>

      {/* F6.3 Recommended Actions */}
      <section className="space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 font-display text-sm font-semibold text-[#eef2f6]">
            <Lightbulb className="h-4 w-4 text-[#f2b154]" />
            Operational Recommendations ({report.recommendations.length})
          </h3>
          <span className="text-[11px] text-[#768598]">
            Deterministic rules · Not guaranteed outcomes
          </span>
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          {report.recommendations.map((rec) => {
            const pStyle = PROVENANCE_STYLE[rec.provenance];
            const borderCls =
              rec.severity === 'critical'
                ? 'border-[#7f2b22]'
                : rec.severity === 'warning'
                  ? 'border-[#5a4319]'
                  : 'border-[#222b38]';
            return (
              <article key={rec.id} className={`border ${borderCls} bg-[#10151c] p-4 space-y-2.5 text-xs`}>
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="font-semibold text-[#eef2f6] leading-snug">{rec.recommendation}</div>
                  <div className="flex items-center gap-1.5 shrink-0 font-mono text-[10px]">
                    <span className={`border px-1.5 py-0.5 ${pStyle.cls}`}>{pStyle.label}</span>
                    <span className={`uppercase ${CONFIDENCE_STYLE[rec.confidence]}`}>
                      conf: {rec.confidence}
                    </span>
                  </div>
                </div>

                <div>
                  <span className="text-[#768598] font-medium">Evidence: </span>
                  <span className="text-[#c5d1ca]">{rec.supportingEvidence}</span>
                </div>

                <div className="flex flex-wrap gap-2 font-mono text-[11px]">
                  {rec.relevantMetrics.map((m) => (
                    <span key={m.label} className="border border-[#222b38] bg-[#07090c] px-2 py-0.5 text-[#eef2f6]">
                      <span className="text-[#768598]">{m.label}: </span>
                      {m.value}
                    </span>
                  ))}
                </div>

                <div>
                  <span className="text-[#768598] font-medium">Benefit / Trade-off: </span>
                  <span className="text-[#9aa8b8]">{rec.expectedBenefitOrTradeoff}</span>
                </div>

                <div className="border-t border-[#1e2633] pt-2 text-[11px] text-[#768598]">
                  <strong className="text-[#9aa8b8]">Invalidation conditions:</strong>{' '}
                  {rec.invalidationConditions.join(' · ')}
                </div>

                <div className="flex flex-wrap gap-2 pt-0.5">
                  {rec.evidenceLinks.map((link, idx) => (
                    <button
                      key={`${link.sourceId}-${idx}`}
                      type="button"
                      onClick={() => link.navigateTo && onNavigate(link.navigateTo)}
                      className="inline-flex items-center gap-1 border border-[#222b38] bg-[#07090c] px-2 py-1 font-mono text-[10px] text-[#7dd3fc] hover:border-[#38bdf8] cursor-pointer"
                    >
                      {link.label}
                      {link.navigateTo && <ArrowUpRight className="h-3 w-3" />}
                    </button>
                  ))}
                </div>
              </article>
            );
          })}
        </div>
      </section>

      {/* Split: Highest-Priority Threats + Explainable Predictive Risk */}
      <div className="grid gap-5 lg:grid-cols-12">
        {/* Top Threats */}
        <section className="border border-[#222b38] bg-[#10151c] p-4 lg:col-span-6 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-[#eef2f6]">Highest-Priority Threatened Assets</h3>
            <span className={`border px-1.5 py-0.5 font-mono text-[10px] ${PROVENANCE_STYLE.observed_simulation.cls}`}>
              Synthetic Preset Assets
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[#222b38] text-[11px] text-[#768598]">
                  <th className="py-2 pr-2 font-medium">Asset</th>
                  <th className="py-2 pr-2 font-medium">Category</th>
                  <th className="py-2 pr-2 font-medium text-right">Dist</th>
                  <th className="py-2 pr-2 font-medium text-right">Risk</th>
                  <th className="py-2 font-medium text-right">Threat</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2633] font-mono tabular-nums">
                {report.topThreats.map((t) => (
                  <tr key={t.id}>
                    <td className="py-2 pr-2 font-sans text-[#eef2f6]">{t.name}</td>
                    <td className="py-2 pr-2 font-sans text-[#9aa8b8] capitalize">{t.category}</td>
                    <td className="py-2 pr-2 text-right text-[#9aa8b8]">
                      {t.distanceToFireM !== null ? `${t.distanceToFireM} m` : 'N/A'}
                    </td>
                    <td className="py-2 pr-2 text-right text-[#7dd3fc]">
                      {t.predictedRiskScore !== null ? t.predictedRiskScore : 'N/A'}
                    </td>
                    <td className="py-2 text-right uppercase text-[10px]">
                      <span
                        className={
                          t.threatLevel === 'critical'
                            ? 'text-[#f87171]'
                            : t.threatLevel === 'high'
                              ? 'text-[#f2b154]'
                              : t.threatLevel === 'elevated'
                                ? 'text-[#7dd3fc]'
                                : 'text-[#768598]'
                        }
                      >
                        {t.threatLevel}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* F6.5 Explainable Predictive Risk */}
        <section className="border border-[#222b38] bg-[#10151c] p-4 lg:col-span-6 space-y-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-[#eef2f6]">
              <ShieldAlert className="h-4 w-4 text-[#7dd3fc]" />
              Explainable Predictive Risk
            </h3>
            <span className={`border px-1.5 py-0.5 font-mono text-[10px] ${PROVENANCE_STYLE[report.riskExplanation.provenance].cls}`}>
              {report.riskExplanation.modelOrigin === 'trained_random_forest' ? 'RF Importances' : 'Heuristic Weights'}
            </span>
          </div>

          {report.riskExplanation.saturationWarningActive && report.riskExplanation.saturationWarningMessage && (
            <div className="flex items-start gap-2 border border-[#5a4319] bg-[#1d170c] p-2.5 text-[11px] text-[#f2b154]">
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
              <span>{report.riskExplanation.saturationWarningMessage}</span>
            </div>
          )}

          <div className="space-y-1.5">
            {report.riskExplanation.topFactors.slice(0, 6).map((f) => (
              <div key={f.feature} className="space-y-0.5">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="text-[#c5d1ca]">{f.label}</span>
                  <span className="font-mono text-[#7dd3fc] tabular-nums">{f.influencePct.toFixed(1)}%</span>
                </div>
                <div className="h-1.5 w-full bg-[#07090c]">
                  <div
                    className="h-full bg-[#38bdf8]"
                    style={{ width: `${Math.min(100, f.influencePct * 3)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-1.5 pt-1 font-mono text-[10px] text-[#9aa8b8]">
            {report.riskExplanation.classificationThresholds.map((th) => (
              <div key={th.label} className="border border-[#222b38] bg-[#07090c] px-2 py-1">
                <strong className="text-[#eef2f6]">{th.label}:</strong> {th.range}
              </div>
            ))}
          </div>

          <p className="text-[10px] text-[#768598]">
            {report.riskExplanation.limitations.join(' ')}
          </p>
        </section>
      </div>

      {/* F6.1 Explainable Resource Allocation */}
      <section className="border border-[#222b38] bg-[#10151c] p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[#eef2f6]">
              Explainable Resource Allocation ({report.allocationExplanations.length} active dispatches)
            </h3>
            <p className="text-[11px] text-[#768598]">
              Clearly separates recorded assignment inputs from post-hoc reconstructed context and undisclosed allocator internals.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('agents')}
            className="text-xs text-[#7dd3fc] hover:underline cursor-pointer"
          >
            Open Agent Coordination →
          </button>
        </div>

        {report.allocationExplanations.length === 0 ? (
          <div className="border border-[#222b38] bg-[#07090c] p-4 text-xs text-[#768598]">
            No units are currently dispatched. Start or step the wildfire simulation to inspect live allocation explanations.
          </div>
        ) : (
          <div className="grid gap-3 md:grid-cols-2">
            {report.allocationExplanations.map((ex) => (
              <div key={ex.agentId} className="border border-[#222b38] bg-[#07090c] p-3 text-xs space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="font-semibold text-[#eef2f6]">
                    {ex.callsign} <span className="font-mono text-[10px] text-[#768598]">({ex.agentType})</span>
                  </div>
                  <span className="font-mono text-[10px] text-[#3ec481]">
                    Score {ex.recordedDecisionInputs.priorityScore} · {ex.recordedDecisionInputs.riskClass}
                  </span>
                </div>
                <div className="text-[11px] text-[#c5d1ca]">
                  <span className="font-mono text-[10px] text-[#3ec481] mr-1">[RECORDED]</span>
                  {ex.recordedDecisionInputs.reason} → ({ex.recordedDecisionInputs.target.x}, {ex.recordedDecisionInputs.target.y}) · {ex.recordedDecisionInputs.remainingResources}/{ex.recordedDecisionInputs.waterCapacity}w
                  {ex.recordedDecisionInputs.reassignmentCount > 0
                    ? ` · reassigned ${ex.recordedDecisionInputs.reassignmentCount}×`
                    : ''}
                </div>
                <div className="text-[11px] text-[#9aa8b8]">
                  <span className="font-mono text-[10px] text-[#7dd3fc] mr-1">[RECONSTRUCTED]</span>
                  ETA ~{ex.reconstructedContext.estimatedEtaMinutes}m ({ex.reconstructedContext.estimatedRemainingPathCells} cells)
                  {ex.reconstructedContext.nearestAssetName
                    ? ` · Nearest asset: ${ex.reconstructedContext.nearestAssetName} (${ex.reconstructedContext.nearestAssetDistanceM} m)`
                    : ''}
                  {' · '}{ex.reconstructedContext.competingUnassignedTargets} competing unassigned high-priority target(s).
                </div>
                <div className="text-[10px] text-[#768598]">
                  {ex.reconstructedContext.alternativeReasonNote}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* F6.2 Baseline vs Optimised Evidence-Based Strategy Findings */}
      <section className="border border-[#222b38] bg-[#10151c] p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-[#eef2f6]">
              Baseline vs. Optimised Strategy Evidence (F1/F2 &amp; F5)
            </h3>
            <p className="text-[11px] text-[#768598]">
              Grounded strictly in persisted paired benchmarks. Never assumes Hungarian optimisation always wins.
            </p>
          </div>
          <div className="flex flex-wrap gap-1 border border-[#222b38] bg-[#07090c] p-1 text-[11px]">
            {(
              [
                ['all', 'All'],
                ['optimized_better', 'Opt Led'],
                ['baseline_better', 'Base Led'],
                ['negligible_or_tied', 'Negligible'],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setStrategyFilter(val)}
                className={`px-2 py-1 cursor-pointer ${
                  strategyFilter === val ? 'bg-[#1e2633] text-[#eef2f6]' : 'text-[#9aa8b8]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Key Cross-Benchmark Patterns */}
        <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
          {report.strategyAnalysis.keyPatterns.map((p) => (
            <div key={p.code} className="border border-[#222b38] bg-[#07090c] p-3 text-xs space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-[#eef2f6]">{p.title}</span>
                <span className={`border px-1.5 py-0.5 font-mono text-[9px] shrink-0 ${PROVENANCE_STYLE[p.provenance].cls}`}>
                  {p.provenance === 'insufficient_evidence' ? 'Missing' : 'Bench'}
                </span>
              </div>
              <p className="text-[11px] text-[#9aa8b8]">{p.detail}</p>
            </div>
          ))}
        </div>

        {filteredFindings.length > 0 && (
          <div className="overflow-x-auto border border-[#222b38]">
            <table className="w-full min-w-[780px] text-left text-xs">
              <thead>
                <tr className="border-b border-[#222b38] bg-[#07090c] text-[11px] text-[#768598]">
                  <th className="px-3 py-2 font-medium">Scenario / Benchmark</th>
                  <th className="px-3 py-2 font-medium">Fleet</th>
                  <th className="px-3 py-2 font-medium text-right">Burn B / O (ha)</th>
                  <th className="px-3 py-2 font-medium text-right">Med Δ</th>
                  <th className="px-3 py-2 font-medium text-right">p (unadj.)</th>
                  <th className="px-3 py-2 font-medium text-right">Reassign B/O</th>
                  <th className="px-3 py-2 font-medium">Outcome</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2633] font-mono tabular-nums">
                {filteredFindings.map((f) => (
                  <tr key={f.id} className="hover:bg-[#161c26]">
                    <td className="px-3 py-2 font-sans text-[#eef2f6]">
                      <div>{f.title}</div>
                      <div className="font-mono text-[10px] text-[#768598]">
                        {f.sourceId} · {f.presetId} · n={f.pairCount}
                      </div>
                    </td>
                    <td className="px-3 py-2 font-sans text-[#9aa8b8]">{f.fleetLabel}</td>
                    <td className="px-3 py-2 text-right text-[#eef2f6]">
                      {f.burnBaseMeanHa !== null ? f.burnBaseMeanHa.toFixed(1) : 'N/A'} /{' '}
                      {f.burnOptMeanHa !== null ? f.burnOptMeanHa.toFixed(1) : 'N/A'}
                    </td>
                    <td
                      className={`px-3 py-2 text-right ${
                        (f.burnMedianDiffHa ?? 0) > 0
                          ? 'text-[#3ec481]'
                          : (f.burnMedianDiffHa ?? 0) < 0
                            ? 'text-[#f2b154]'
                            : 'text-[#9aa8b8]'
                      }`}
                    >
                      {f.burnMedianDiffHa !== null
                        ? `${f.burnMedianDiffHa > 0 ? '+' : ''}${f.burnMedianDiffHa.toFixed(1)}`
                        : 'N/A'}
                    </td>
                    <td className="px-3 py-2 text-right text-[#9aa8b8]">{fmtPValue(f.burnPValue)}</td>
                    <td className="px-3 py-2 text-right text-[#9aa8b8]">
                      {f.reassignBaseTotal !== null ? `${f.reassignBaseTotal}/${f.reassignOptTotal}` : '—'}
                    </td>
                    <td className="px-3 py-2 font-sans text-[11px]">
                      <span
                        className={
                          f.classification === 'optimized_better'
                            ? 'text-[#3ec481]'
                            : f.classification === 'baseline_better'
                              ? 'text-[#f2b154]'
                              : 'text-[#9aa8b8]'
                        }
                      >
                        {f.classification.replace(/_/g, ' ')}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Global Disclosures */}
      <footer className="border border-[#222b38] bg-[#0b0e13] p-4 text-[11px] text-[#768598] space-y-1">
        <div className="flex items-center gap-1.5 font-semibold text-[#9aa8b8]">
          <Info className="h-3.5 w-3.5" /> Evidence &amp; Interpretation Caveats
        </div>
        {report.globalDisclosures.map((d, i) => (
          <p key={i}>• {d}</p>
        ))}
      </footer>
    </div>
  );
}
