import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Code2,
  Cpu,
  RefreshCw,
  ShieldCheck,
  Trash2,
} from 'lucide-react';
import type { AgentSystemState } from '../agents/types';
import { buildAdaptionContextPayload } from '../lib/adaptionContext';
import { firelineApi } from '../lib/api';
import type { ExperimentRecord } from '../optimization/types';
import type {
  DatasetQualityReport,
  GridPredictionSummary,
  TrainedRandomForestModel,
} from '../predictive/types';
import type {
  AdaptionRequestLogEntry,
  AdaptionStatusSnapshot,
} from '../types/adaption';
import type {
  AIAnalysisEntry,
  AIProviderId,
  AIProviderInfo,
  EnvironmentalParams,
  SectorRiskSummary,
  SimulationGridData,
  SimulationMetrics,
  TerrainPresetId,
} from '../types/fireline';

export interface ProviderContextDisclosure {
  bannerLead: string;
  boxTitle: string;
  scopeNote: string;
  runningLabel: string;
  emptyStateBody: string;
}

export function getProviderContextDisclosure(providerId: AIProviderId): ProviderContextDisclosure {
  switch (providerId) {
    case 'adaption_ai':
      return {
        bannerLead:
          'Adaption AI analyzes synthetic terrain, procedurally generated vegetation & fuel, synthetic baseline fuel moisture, synthetic river/WUI geometry, and scenario-configured weather — not live observations.',
        boxTitle: 'Structured 5-Module Context Attached',
        scopeNote:
          'Attaches Simulation, Predictive ML/Heuristic, Multi-Agent, Optimization, and Experiment Benchmark modules plus environmental provenance.',
        runningLabel: 'Sending Structured Context...',
        emptyStateBody:
          'Submit a request with Adaption AI to send structured outputs from all five modules through the server-side adapter, verify model provenance, or inspect an explicitly labeled deterministic fallback when external credentials are absent.',
      };
    case 'gemini_server':
      return {
        bannerLead:
          'Gemini Analytical Brief receives simulation metrics, scenario-configured environment, sector summaries, and unit status from synthetic terrain/fuel layers — not live observations, predictive ML outputs, or experiment benchmarks.',
        boxTitle: 'Simulation & Fleet Snapshot Attached (Gemini)',
        scopeNote:
          'Receives simulation metrics, scenario environment, sector summaries, and server-loaded fleet status. Predictive ML outputs, experiment benchmarks, and the full 5-module Adaption context are not attached.',
        runningLabel: 'Running Gemini Analytical Brief...',
        emptyStateBody:
          'Submit a request with Gemini Analytical Brief to analyze the current simulation snapshot (simulation metrics, scenario environment, sector summaries, and fleet status; predictive ML and benchmarks are not attached).',
      };
    case 'deterministic_brief':
      return {
        bannerLead:
          'Rule-Based Metric Summary (Non-AI) produces a deterministic threshold summary from supplied simulation metrics, scenario parameters, sector summaries, and unit status — it does not run an AI model or evaluate predictive ML outputs or experiment benchmarks.',
        boxTitle: 'Supplied Rule-Engine Inputs (Non-AI)',
        scopeNote:
          'Evaluates fixed threshold rules on supplied simulation metrics, scenario parameters, sector summaries, and server-loaded fleet status. Does not run an AI model or independently analyse predictive ML outputs or experiment benchmarks.',
        runningLabel: 'Generating Rule-Based Summary...',
        emptyStateBody:
          'Run the Rule-Based Metric Summary to generate a transparent deterministic checklist from supplied simulation metrics, scenario parameters, sector summaries, and fleet status without calling any AI model.',
      };
  }
}

export function isLegacyEntryVisibleForProvider(
  entry: AIAnalysisEntry | null,
  selectedProvider: AIProviderId
): entry is AIAnalysisEntry {
  return entry !== null && entry.providerId === selectedProvider;
}

interface AIIntelligenceViewProps {
  presetId: TerrainPresetId;
  seed: number;
  metrics: SimulationMetrics;
  params: EnvironmentalParams;
  sectors: SectorRiskSummary[];
  predictionSummary: GridPredictionSummary;
  trainedModel: TrainedRandomForestModel | null;
  datasetReport: DatasetQualityReport | null;
  agentState: AgentSystemState;
  grid?: SimulationGridData | null;
  historicalGrid?: number[] | null;
}

export function AIIntelligenceView({
  presetId,
  seed,
  metrics,
  params,
  sectors,
  predictionSummary,
  trainedModel,
  datasetReport,
  agentState,
  grid = null,
  historicalGrid = null,
}: AIIntelligenceViewProps) {
  const [providers, setProviders] = useState<AIProviderInfo[]>([]);
  const [legacyHistory, setLegacyHistory] = useState<AIAnalysisEntry[]>([]);
  const [adaptionStatus, setAdaptionStatus] = useState<AdaptionStatusSnapshot | null>(null);
  const [adaptionLogs, setAdaptionLogs] = useState<AdaptionRequestLogEntry[]>([]);
  const [latestExperiment, setLatestExperiment] = useState<ExperimentRecord | null>(null);

  const [selectedProvider, setSelectedProvider] = useState<AIProviderId>('adaption_ai');
  const [focusTopic, setFocusTopic] = useState(
    'Assess active wildfire threat, explain high-risk regions, evaluate agent deployment, and compare baseline vs optimised results'
  );
  const [allowFallback, setAllowFallback] = useState(true);
  const [showPayloadJson, setShowPayloadJson] = useState(false);

  const [loadingProviders, setLoadingProviders] = useState(true);
  const [running, setRunning] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [activeAdaptionLog, setActiveAdaptionLog] = useState<AdaptionRequestLogEntry | null>(null);
  const [activeLegacyEntry, setActiveLegacyEntry] = useState<AIAnalysisEntry | null>(null);

  const adaptionContext = useMemo(
    () =>
      buildAdaptionContextPayload({
        focusTopic,
        presetId,
        seed,
        params,
        metrics,
        sectors,
        predictionSummary,
        trainedModel,
        datasetReport,
        agentState,
        latestExperiment,
        grid,
        historicalGrid,
      }),
    [
      focusTopic,
      presetId,
      seed,
      params,
      metrics,
      sectors,
      predictionSummary,
      trainedModel,
      datasetReport,
      agentState,
      latestExperiment,
      grid,
      historicalGrid,
    ]
  );

  async function refreshAll() {
    setLoadingProviders(true);
    try {
      const [provRes, adStatusRes, adLogsRes, expRes] = await Promise.all([
        firelineApi.getAIProviders(),
        firelineApi.getAdaptionStatus(),
        firelineApi.getAdaptionLogs(),
        firelineApi.getExperiments().catch(() => ({ experiments: [], lastUpdatedAt: '' })),
      ]);

      setProviders(provRes.providers);
      setLegacyHistory(provRes.history);
      setAdaptionStatus(adStatusRes.status);
      setAdaptionLogs(adLogsRes.logs);
      setLatestExperiment(expRes.experiments[0] ?? null);

      if (adLogsRes.logs.length > 0 && !activeAdaptionLog) {
        setActiveAdaptionLog(adLogsRes.logs[0]);
      }
      if (selectedProvider !== 'adaption_ai' && provRes.history.length > 0 && !activeLegacyEntry) {
        const match = provRes.history.find((entry) => entry.providerId === selectedProvider) ?? null;
        setActiveLegacyEntry(match);
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : 'Unable to refresh AI Intelligence state.');
    } finally {
      setLoadingProviders(false);
    }
  }

  useEffect(() => {
    void refreshAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleRunAnalysis(e: React.FormEvent) {
    e.preventDefault();
    setRunning(true);
    setErrorBanner(null);

    if (selectedProvider === 'adaption_ai') {
      try {
        const res = await firelineApi.runAdaptionAnalysis({
          context: adaptionContext,
          allowFallback,
        });
        setAdaptionLogs(res.logs);
        setActiveAdaptionLog(res.logEntry);
        setActiveLegacyEntry(null);
      } catch (err) {
        const typed = err as Error & {
          payload?: {
            errorMessage?: string;
            logEntry?: AdaptionRequestLogEntry;
            logs?: AdaptionRequestLogEntry[];
          };
        };
        if (typed.payload?.logs) setAdaptionLogs(typed.payload.logs);
        if (typed.payload?.logEntry) {
          setActiveAdaptionLog(typed.payload.logEntry);
          setActiveLegacyEntry(null);
        }
        setErrorBanner(typed.payload?.errorMessage ?? typed.message);
      } finally {
        setRunning(false);
      }
      return;
    }

    // Existing Gemini / Deterministic rule-based workflow preserved
    try {
      const res = await firelineApi.runAIAnalysis({
        providerId: selectedProvider,
        focusTopic,
        metrics,
        params,
        sectors,
      });
      if (res.entry) {
        setActiveLegacyEntry(res.entry);
        setActiveAdaptionLog(null);
        setLegacyHistory((prev) => [res.entry!, ...prev]);
      }
    } catch (err) {
      const typed = err as Error & { payload?: { errorMessage?: string } };
      setErrorBanner(typed.payload?.errorMessage ?? typed.message);
    } finally {
      setRunning(false);
    }
  }

  async function handleClearAdaptionLogs() {
    try {
      const res = await firelineApi.clearAdaptionLogs();
      setAdaptionLogs(res.logs);
      setActiveAdaptionLog(null);
    } catch {
      setAdaptionLogs([]);
      setActiveAdaptionLog(null);
    }
  }

  const activeProviderObj = providers.find((p) => p.id === selectedProvider);
  const contextDisclosure = getProviderContextDisclosure(selectedProvider);
  const visibleAdaptionLog = selectedProvider === 'adaption_ai' ? activeAdaptionLog : null;
  const visibleLegacyEntry = isLegacyEntryVisibleForProvider(activeLegacyEntry, selectedProvider)
    ? activeLegacyEntry
    : null;

  const statusLabel = (st: AdaptionRequestLogEntry['provenance']['status']) => {
    switch (st) {
      case 'live_ok':
        return { text: 'Live Adaption AI Response', cls: 'text-[#3ec481]' };
      case 'fallback_used':
        return { text: 'Deterministic Fallback (Not Adaption AI)', cls: 'text-[#f2b154]' };
      case 'unconfigured':
        return { text: 'Unconfigured (No Model Called)', cls: 'text-[#9aa8b8]' };
      case 'failed':
        return { text: 'Request Failed', cls: 'text-[#f87171]' };
    }
  };

  return (
    <div className="space-y-6">
      {/* Compact Data Provenance Disclosure */}
      <div className="flex flex-wrap items-center justify-between gap-2 border border-[#543c1a] bg-[#17120a] px-4 py-2.5 text-xs text-[#f2d092]">
        <span>
          <span className="font-semibold text-[#f2b154]">Simulated Data Context:</span>{' '}
          {contextDisclosure.bannerLead}
        </span>
        <span className="font-mono text-[11px] opacity-85 shrink-0">
          Experimental decision support · Not operational forecast
        </span>
      </div>

      {/* Provider Registry */}
      <section className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {loadingProviders
          ? [0, 1, 2].map((n) => (
              <div key={n} className="h-36 border border-[#222b38] bg-[#10151c] p-5" />
            ))
          : providers.map((p) => {
              const selected = p.id === selectedProvider;
              const statusText =
                p.status === 'connected'
                  ? '● Connected (Server)'
                  : p.status === 'local_rule_based'
                    ? '● Local Rule Engine'
                    : p.id === 'adaption_ai'
                      ? '▲ Credentials Missing'
                      : '▲ Not Configured';
              const statusColor =
                p.status === 'connected' || p.status === 'local_rule_based'
                  ? 'text-[#3ec481]'
                  : 'text-[#f2b154]';

              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => {
                    setSelectedProvider(p.id);
                    setErrorBanner(null);
                    if (p.id === 'adaption_ai') {
                      setActiveLegacyEntry(null);
                      setActiveAdaptionLog((prev) => prev ?? adaptionLogs[0] ?? null);
                    } else {
                      setActiveAdaptionLog(null);
                      const matching = legacyHistory.find((entry) => entry.providerId === p.id) ?? null;
                      setActiveLegacyEntry(matching);
                    }
                  }}
                  className={`flex flex-col text-left border p-5 transition-colors cursor-pointer ${
                    selected
                      ? 'border-[#28a366] bg-[#131e19]'
                      : 'border-[#222b38] bg-[#10151c] hover:bg-[#161c26]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <span className={`font-medium ${statusColor}`}>{statusText}</span>
                    <span className="font-mono text-[11px] text-[#768598]">{p.id}</span>
                  </div>
                  <h3 className="mt-2.5 text-base font-semibold text-[#eef2f6]">{p.name}</h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#9aa8b8]">{p.description}</p>
                  <div className="mt-auto pt-3 text-[11px] font-mono text-[#768598] truncate">
                    {p.modelLabel}
                  </div>
                </button>
              );
            })}
      </section>

      {/* Server-side Adaption AI Status Bar */}
      {adaptionStatus && (
        <section className="border border-[#222b38] bg-[#0b0e13] px-5 py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-4 text-xs">
            <div className="flex items-center gap-2">
              <ShieldCheck
                className={`h-4 w-4 ${adaptionStatus.configured ? 'text-[#3ec481]' : 'text-[#f2b154]'}`}
              />
              <span className="font-medium text-[#eef2f6]">Adaption AI Server Integration</span>
              <span className="font-mono text-[11px] text-[#768598]">
                v{adaptionStatus.adapterVersion}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[11px] text-[#9aa8b8]">
              <span>
                Endpoint:{' '}
                <span className="text-[#eef2f6]">
                  {adaptionStatus.endpointHost ?? 'not set'}
                </span>
              </span>
              <span>
                Server Key:{' '}
                <span className={adaptionStatus.hasApiKey ? 'text-[#3ec481]' : 'text-[#f2b154]'}>
                  {adaptionStatus.hasApiKey ? 'configured' : 'missing'}
                </span>
              </span>
              <span>
                Env Model:{' '}
                <span className="text-[#eef2f6]">
                  {adaptionStatus.configuredModelEnv ?? 'not set'}
                </span>
              </span>
              <span>
                Timeout:{' '}
                <span className={adaptionStatus.timeoutMs < 60000 ? 'text-[#f2b154]' : 'text-[#eef2f6]'}>
                  {adaptionStatus.timeoutMs}ms
                </span>
              </span>
              <span>Keys never sent to browser</span>
            </div>
          </div>
          <p className="mt-1.5 text-[11px] text-[#768598]">{adaptionStatus.statusNote}</p>
        </section>
      )}

      {/* Request Composer & Output Provenance Inspector */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="border border-[#222b38] bg-[#10151c] p-5 lg:col-span-5">
          <div className="mb-4 flex items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-[#eef2f6]">Decision Support Request</h2>
            <button
              type="button"
              onClick={() => void refreshAll()}
              className="inline-flex items-center gap-1 text-xs text-[#9aa8b8] hover:text-[#eef2f6] cursor-pointer"
              title="Refresh provider status, latest experiment, and logs"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>

          <form onSubmit={handleRunAnalysis} className="space-y-4">
            <div>
              <label htmlFor="focus-topic" className="block text-xs font-medium text-[#9aa8b8]">
                Analysis Focus Prompt
              </label>
              <textarea
                id="focus-topic"
                rows={3}
                value={focusTopic}
                onChange={(e) => setFocusTopic(e.target.value)}
                className="mt-2 w-full border border-[#222b38] bg-[#07090c] px-3 py-2 text-xs text-[#eef2f6] placeholder-[#768598] focus:border-[#3ec481] focus:outline-none"
              />
            </div>

            {/* Provider-Specific Attached Context Summary */}
            <div className="border border-[#1e2734] bg-[#0b0e13] p-3 text-xs space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-medium text-[#eef2f6]">{contextDisclosure.boxTitle}</span>
                <button
                  type="button"
                  onClick={() => setShowPayloadJson((v) => !v)}
                  className="inline-flex items-center gap-1 font-mono text-[11px] text-[#3ec481] hover:underline cursor-pointer"
                >
                  <Code2 className="h-3 w-3" />
                  {showPayloadJson ? 'Hide JSON' : 'Inspect JSON'}
                </button>
              </div>
              {selectedProvider === 'adaption_ai' ? (
                <div className="grid grid-cols-2 gap-y-1 font-mono text-[11px] tabular-nums">
                  <span className="text-[#768598]">1. Simulation</span>
                  <span className="text-right text-[#eef2f6]">
                    T+{metrics.elapsedMinutes}m · {metrics.burningCells} active · {metrics.totalAffectedHa} ha
                  </span>
                  <span className="text-[#768598]">2. Predictive</span>
                  <span className="text-right text-[#eef2f6]">
                    {trainedModel ? 'Random Forest' : 'Heuristic'} · {predictionSummary.classCounts.CRITICAL} crit
                  </span>
                  <span className="text-[#768598]">3. Multi-Agent</span>
                  <span className="text-right text-[#eef2f6]">
                    {agentState.agents.length} units · {agentState.metrics.successfulSuppressions} sup
                  </span>
                  <span className="text-[#768598]">4. Optimisation</span>
                  <span className="text-right text-[#eef2f6]">Hungarian Matching</span>
                  <span className="text-[#768598]">5. Evaluation</span>
                  <span className="text-right text-[#eef2f6]">
                    {latestExperiment ? latestExperiment.id : 'No run saved'}
                  </span>
                </div>
              ) : (
                <div className="grid grid-cols-2 gap-y-1 font-mono text-[11px] tabular-nums">
                  <span className="text-[#768598]">Simulation Metrics</span>
                  <span className="text-right text-[#eef2f6]">
                    T+{metrics.elapsedMinutes}m · {metrics.burningCells} active · {metrics.totalAffectedHa} ha
                  </span>
                  <span className="text-[#768598]">Scenario &amp; Sectors</span>
                  <span className="text-right text-[#eef2f6]">
                    {params.windSpeedKmh} km/h · {params.humidityPct}% RH · {sectors.length} sectors
                  </span>
                  <span className="text-[#768598]">Fleet Status</span>
                  <span className="text-right text-[#eef2f6]">
                    {agentState.agents.length} units (server-loaded)
                  </span>
                  <span className="text-[#768598]">Not Attached</span>
                  <span className="text-right text-[#f2b154]">
                    ML outputs · Experiments · 5-module context
                  </span>
                </div>
              )}
              <p className="text-[11px] leading-relaxed text-[#768598]">{contextDisclosure.scopeNote}</p>

              {showPayloadJson && (
                <pre className="mt-2 max-h-56 overflow-auto border-t border-[#1e2734] pt-2 font-mono text-[10px] text-[#9aa8b8]">
                  {JSON.stringify(
                    selectedProvider === 'adaption_ai'
                      ? adaptionContext
                      : {
                          providerId: selectedProvider,
                          focusTopic,
                          environment: params,
                          simulationMetrics: metrics,
                          sectorSummaries: sectors,
                          unitsNote: 'Loaded server-side from persisted stateStore fleet units.',
                          predictiveMlAttached: false,
                          experimentBenchmarksAttached: false,
                          fiveModuleAdaptionContextAttached: false,
                        },
                    null,
                    2
                  )}
                </pre>
              )}
            </div>

            {selectedProvider === 'adaption_ai' && (
              <label className="flex items-start gap-2.5 text-xs text-[#9aa8b8] cursor-pointer">
                <input
                  type="checkbox"
                  checked={allowFallback}
                  onChange={(e) => setAllowFallback(e.target.checked)}
                  className="mt-0.5 accent-[#3ec481] cursor-pointer"
                />
                <span>
                  Use deterministic fallback when Adaption AI is unavailable (clearly marked as non-AI fallback, never disguised as a live model response).
                </span>
              </label>
            )}

            {activeProviderObj && (
              <p className="text-[11px] leading-relaxed text-[#768598]">
                {activeProviderObj.adapterContractNote}
              </p>
            )}

            <button
              type="submit"
              disabled={running}
              className="inline-flex w-full items-center justify-center gap-2 bg-[#28a366] px-4 py-2.5 text-xs font-semibold text-[#06110b] hover:bg-[#3ec481] disabled:opacity-50 cursor-pointer"
            >
              <Cpu className="h-3.5 w-3.5" />
              {running
                ? contextDisclosure.runningLabel
                : selectedProvider === 'adaption_ai'
                  ? 'Run Adaption AI Analysis'
                  : selectedProvider === 'deterministic_brief'
                    ? 'Run Rule-Based Summary (Non-AI)'
                    : 'Run Gemini Analytical Brief'}
            </button>
          </form>

          {errorBanner && (
            <div className="mt-4 border border-[#5a3b1f] bg-[#19130c] p-3 text-xs leading-relaxed text-[#f2b154]">
              {errorBanner}
            </div>
          )}
        </section>

        {/* Active Response & Model Provenance Panel */}
        <section className="flex flex-col border border-[#222b38] bg-[#10151c] p-5 lg:col-span-7">
          {visibleAdaptionLog ? (
            <div className="space-y-5">
              {/* Provenance Banner */}
              <div
                className={`border p-4 ${
                  visibleAdaptionLog.provenance.isLiveAdaptionResponse
                    ? 'border-[#254938] bg-[#0d1a14]'
                    : visibleAdaptionLog.provenance.isFallback
                      ? 'border-[#544020] bg-[#1a150b]'
                      : 'border-[#5c2c26] bg-[#1a0f0d]'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span
                    className={`inline-flex items-center gap-1.5 font-semibold ${statusLabel(visibleAdaptionLog.provenance.status).cls}`}
                  >
                    {visibleAdaptionLog.provenance.isLiveAdaptionResponse ? (
                      <CheckCircle2 className="h-4 w-4" />
                    ) : (
                      <AlertTriangle className="h-4 w-4" />
                    )}
                    {statusLabel(visibleAdaptionLog.provenance.status).text}
                  </span>
                  <span className="font-mono text-[11px] text-[#9aa8b8] tabular-nums">
                    {visibleAdaptionLog.provenance.requestId} ·{' '}
                    {new Date(visibleAdaptionLog.provenance.timestamp).toLocaleString()}
                  </span>
                </div>

                {/* Strict Model Provenance Metadata */}
                <div className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1.5 border-t border-[#222b38]/60 pt-2.5 font-mono text-[11px] sm:grid-cols-3">
                  <div>
                    <span className="text-[#768598]">Reported Model: </span>
                    <span className="text-[#eef2f6]">
                      {visibleAdaptionLog.provenance.modelReported ?? 'None reported'}
                    </span>
                  </div>
                  <div>
                    <span className="text-[#768598]">Response ID: </span>
                    <span className="text-[#eef2f6]">
                      {visibleAdaptionLog.provenance.responseId ?? 'None'}
                    </span>
                  </div>
                  <div>
                    <span className="text-[#768598]">Endpoint Host: </span>
                    <span className="text-[#eef2f6]">
                      {visibleAdaptionLog.provenance.endpointHost ?? 'None'}
                    </span>
                  </div>
                  <div>
                    <span className="text-[#768598]">HTTP / Latency: </span>
                    <span className="text-[#eef2f6] tabular-nums">
                      {visibleAdaptionLog.provenance.httpStatus ?? '—'} ·{' '}
                      {visibleAdaptionLog.provenance.latencyMs}ms
                    </span>
                  </div>
                  <div>
                    <span className="text-[#768598]">Token Usage: </span>
                    <span className="text-[#eef2f6] tabular-nums">
                      {visibleAdaptionLog.provenance.tokenUsage
                        ? `${visibleAdaptionLog.provenance.tokenUsage.totalTokens ?? '—'} tok (${visibleAdaptionLog.provenance.tokenUsage.inputTokens ?? '—'} in / ${visibleAdaptionLog.provenance.tokenUsage.outputTokens ?? '—'} out)`
                        : '—'}
                    </span>
                  </div>
                  <div>
                    <span className="text-[#768598]">Payload SHA-256: </span>
                    <span className="text-[#eef2f6]">
                      {visibleAdaptionLog.provenance.payloadSha256Prefix}
                    </span>
                  </div>
                  <div>
                    <span className="text-[#768598]">Live Adaption: </span>
                    <span className="text-[#eef2f6]">
                      {visibleAdaptionLog.provenance.isLiveAdaptionResponse ? 'YES' : 'NO'}
                    </span>
                  </div>
                  <div>
                    <span className="text-[#768598]">Fallback Used: </span>
                    <span className="text-[#eef2f6]">
                      {visibleAdaptionLog.provenance.isFallback ? 'YES' : 'NO'}
                    </span>
                  </div>
                  {visibleAdaptionLog.provenance.errorCode && (
                    <div>
                      <span className="text-[#768598]">Error Code: </span>
                      <span className="text-[#f2b154]">
                        {visibleAdaptionLog.provenance.errorCode}
                      </span>
                    </div>
                  )}
                  {visibleAdaptionLog.validation && (
                    <div>
                      <span className="text-[#768598]">Validation: </span>
                      <span
                        className={
                          visibleAdaptionLog.validation.status === 'passed'
                            ? 'text-[#3ec481]'
                            : visibleAdaptionLog.validation.status === 'truncated'
                              ? 'text-[#f87171]'
                              : 'text-[#f2b154]'
                        }
                      >
                        {visibleAdaptionLog.validation.status === 'passed'
                          ? 'passed'
                          : visibleAdaptionLog.validation.status === 'truncated'
                            ? 'truncated (incomplete)'
                            : `warnings (${visibleAdaptionLog.validation.warnings.filter((w) => w.severity === 'warning').length})`}
                      </span>
                    </div>
                  )}
                </div>
                <p className="mt-2 text-[11px] text-[#9aa8b8]">
                  {visibleAdaptionLog.provenance.reason}
                </p>
                {visibleAdaptionLog.validation && visibleAdaptionLog.validation.warnings.length > 0 && (
                  <ul className="mt-2 space-y-1 border-t border-[#222b38]/60 pt-2 text-[11px] text-[#f2b154]">
                    {visibleAdaptionLog.validation.warnings.map((w, idx) => (
                      <li key={`${w.code}-${idx}`} className="font-mono">
                        [{w.code}] {w.message}
                      </li>
                    ))}
                  </ul>
                )}
                <details className="mt-2.5 border-t border-[#222b38]/60 pt-2 text-[11px]">
                  <summary className="cursor-pointer select-none font-medium text-[#d1ddd5] hover:text-[#3ec481]">
                    {(() => {
                      const snap = visibleAdaptionLog.contextSnapshot;
                      const currentExpId = latestExperiment?.id ?? null;
                      const isCurrent =
                        snap.presetId === presetId &&
                        snap.tick === metrics.tick &&
                        snap.burningCells === metrics.burningCells &&
                        snap.totalAffectedHa === metrics.totalAffectedHa &&
                        (snap.experimentId ?? null) === currentExpId;
                      return (
                        <span>
                          Decision Context Snapshot (T{snap.tick}) ·{' '}
                          <span className={isCurrent ? 'text-[#3ec481]' : 'text-[#f2b154]'}>
                            {isCurrent
                              ? 'Matches current simulation state'
                              : `Older snapshot (live is T${metrics.tick})`}
                          </span>
                        </span>
                      );
                    })()}
                  </summary>
                  {(() => {
                    const snap = visibleAdaptionLog.contextSnapshot;
                    const fmt = (v: number | string | null | undefined, suffix = '') =>
                      v === undefined || v === null ? 'Unknown' : `${v}${suffix}`;
                    const windLabel =
                      snap.windDirectionDeg !== undefined
                        ? `${snap.windDirectionDeg}°${snap.windFrom && snap.windToward ? ` (${snap.windFrom}→${snap.windToward})` : ''}`
                        : 'Unknown';
                    const modelTypeLabel =
                      snap.isTrainedMlModel === undefined
                        ? 'Unknown'
                        : snap.isTrainedMlModel
                          ? 'Trained ML'
                          : 'Heuristic';
                    const experimentLabel =
                      snap.hasLatestExperiment === false
                        ? 'None attached'
                        : snap.experimentId
                          ? snap.experimentId
                          : snap.hasLatestExperiment === undefined
                            ? 'Unknown'
                            : 'None attached';
                    return (
                      <div className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 font-mono text-[11px] sm:grid-cols-3">
                        <div>
                          <span className="text-[#768598]">Preset / Tick: </span>
                          <span className="text-[#eef2f6]">
                            {snap.presetId} · T{snap.tick}
                          </span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Elapsed: </span>
                          <span className="text-[#eef2f6]">{fmt(snap.elapsedMinutes, ' min')}</span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Burning / Burned: </span>
                          <span className="text-[#eef2f6]">
                            {snap.burningCells} / {fmt(snap.burnedCells)}
                          </span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Affected Area: </span>
                          <span className="text-[#eef2f6]">{snap.totalAffectedHa} ha</span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Wind: </span>
                          <span className="text-[#eef2f6]">{windLabel}</span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Speed / Humidity: </span>
                          <span className="text-[#eef2f6]">
                            {fmt(snap.windSpeedKmh, ' km/h')} · {fmt(snap.humidityPct, '%')}
                          </span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Top Sim Risk Index: </span>
                          <span className="text-[#eef2f6]">
                            {fmt(snap.highestCaSectorMeanRisk, '/99')}
                          </span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Top Pred. Risk Score: </span>
                          <span className="text-[#eef2f6]">
                            {fmt(snap.highestPredictiveRegionMeanScore, '/100')}
                          </span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Predictive Model: </span>
                          <span className="text-[#eef2f6]">
                            {snap.predictiveSource} ({modelTypeLabel})
                          </span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Units (tot/act/idle): </span>
                          <span className="text-[#eef2f6]">
                            {fmt(snap.totalUnits)}/{fmt(snap.activeOrEnRouteUnits)}/{fmt(snap.idleUnits)}
                          </span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Water Rem / Spent: </span>
                          <span className="text-[#eef2f6]">
                            {fmt(snap.remainingResourcePct, '%')} / {fmt(snap.waterUnitsConsumed)}
                          </span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Experiment: </span>
                          <span className="text-[#eef2f6]">{experimentLabel}</span>
                        </div>
                        <div>
                          <span className="text-[#768598]">Projected Spread: </span>
                          <span className="text-[#eef2f6]">
                            {snap.projectedSpreadAvailable === undefined
                              ? 'Unknown'
                              : snap.projectedSpreadAvailable
                                ? 'Attached'
                                : 'Not attached'}
                          </span>
                        </div>
                      </div>
                    );
                  })()}
                </details>
              </div>

              {visibleAdaptionLog.sections ? (
                <div className="space-y-4">
                  <div>
                    <h3 className="text-xs font-semibold text-[#eef2f6]">
                      1. Executive Wildfire Situation Summary
                    </h3>
                    <p className="mt-1.5 text-sm leading-relaxed text-[#d1ddd5]">
                      {visibleAdaptionLog.sections.wildfireSituationAnalysis}
                    </p>
                  </div>

                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    <div>
                      <h3 className="text-xs font-semibold text-[#eef2f6]">
                        2. Highest-Risk Regions
                      </h3>
                      <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-[#9aa8b8]">
                        {visibleAdaptionLog.sections.highRiskRegionExplanations.map((item, i) => (
                          <li key={i} className="flex gap-2">
                            <span className="font-mono text-[#f2b154]">{i + 1}.</span>
                            <span>{item}</span>
                          </li>
                        ))}
                      </ul>
                    </div>

                    <div>
                      <h3 className="text-xs font-semibold text-[#eef2f6]">
                        3. Threats to Monitored Infrastructure
                      </h3>
                      <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-[#9aa8b8]">
                        {(visibleAdaptionLog.sections.infrastructureThreats ?? []).length > 0 ? (
                          (visibleAdaptionLog.sections.infrastructureThreats ?? []).map((item, i) => (
                            <li key={i} className="flex gap-2">
                              <span className="font-mono text-[#f87171]">{i + 1}.</span>
                              <span>{item}</span>
                            </li>
                          ))
                        ) : (
                          <li className="text-[#768598]">
                            No separate infrastructure threat breakdown recorded in this older entry.
                          </li>
                        )}
                      </ul>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    <div>
                      <h3 className="text-xs font-semibold text-[#eef2f6]">
                        4. Resource Allocation Recommendations
                      </h3>
                      <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-[#9aa8b8]">
                        {visibleAdaptionLog.sections.resourceDeploymentAssessment.map((item, i) => (
                          <li key={i} className="flex gap-2">
                            <ArrowRight className="mt-0.5 h-3 w-3 shrink-0 text-[#3ec481]" />
                            <span>{item}</span>
                          </li>
                        ))}
                      </ul>
                    </div>

                    <div>
                      <h3 className="text-xs font-semibold text-[#eef2f6]">
                        5. Operational Priorities
                      </h3>
                      <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-[#9aa8b8]">
                        {visibleAdaptionLog.sections.alternativeInterventionRecommendations.map(
                          (item, i) => (
                            <li key={i} className="flex gap-2">
                              <span className="font-mono text-[#3ec481]">{i + 1}.</span>
                              <span>{item}</span>
                            </li>
                          )
                        )}
                      </ul>
                    </div>
                  </div>

                  <div className="border-t border-[#1e2734] pt-3">
                    <h3 className="text-xs font-semibold text-[#eef2f6]">
                      6. Baseline vs. Optimised Performance Explanation
                    </h3>
                    <p className="mt-1.5 text-xs leading-relaxed text-[#d1ddd5]">
                      {visibleAdaptionLog.sections.baselineVsOptimizedExplanation}
                    </p>
                  </div>

                  <div className="border-t border-[#1e2734] pt-3 text-xs leading-relaxed text-[#768598]">
                    <span className="font-medium text-[#9aa8b8]">7. Limitations &amp; Uncertainty: </span>
                    {visibleAdaptionLog.sections.uncertaintyAndLimits}
                  </div>
                </div>
              ) : (
                <div className="py-6 text-center text-xs text-[#9aa8b8]">
                  No analysis response body was generated for this request because fallback mode was disabled and Adaption AI could not return a live response.
                </div>
              )}
            </div>
          ) : visibleLegacyEntry ? (
            <div className="space-y-5">
              <div className="border-b border-[#1e2734] pb-4">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span
                    className={`font-medium ${
                      visibleLegacyEntry.dataOrigin === 'gemini_live' ||
                      visibleLegacyEntry.dataOrigin === 'adaption_live'
                        ? 'text-[#3ec481]'
                        : 'text-[#f2b154]'
                    }`}
                  >
                    {visibleLegacyEntry.dataOrigin === 'gemini_live'
                      ? `External AI Brief · ${visibleLegacyEntry.modelUsed}`
                      : visibleLegacyEntry.dataOrigin === 'adaption_live'
                        ? `Adaption AI (Secondary Route) · ${visibleLegacyEntry.modelUsed}`
                        : visibleLegacyEntry.dataOrigin === 'adaption_fallback'
                          ? `Adaption AI Deterministic Fallback (Non-AI) · ${visibleLegacyEntry.modelUsed}`
                          : 'Non-AI Deterministic Summary · Rule Engine'}
                  </span>
                  <span className="font-mono text-[11px] text-[#768598] tabular-nums">
                    {new Date(visibleLegacyEntry.createdAt).toLocaleString()}
                  </span>
                </div>
                <h2 className="mt-2 text-lg font-semibold text-[#eef2f6]">
                  {visibleLegacyEntry.focusTopic}
                </h2>
                <p className="mt-2 text-sm leading-relaxed text-[#d1ddd5]">
                  {visibleLegacyEntry.executiveSummary}
                </p>

                {visibleLegacyEntry.gridProvenance && (
                  <div className="mt-3 border border-[#2a3831] bg-[#0b0e13] px-3 py-2 text-[11px] text-[#9aa8b8]">
                    <span className="font-mono text-[#eef2f6]">
                      Grid Provenance: {visibleLegacyEntry.gridProvenance.source}
                    </span>{' '}
                    ({visibleLegacyEntry.gridProvenance.isExactLiveClientGrid
                      ? 'Exact active client grid'
                      : 'Server reconstruction — not exact live client grid'})
                    {visibleLegacyEntry.gridProvenance.note && (
                      <span className="block mt-0.5 text-[#768598]">
                        {visibleLegacyEntry.gridProvenance.note}
                      </span>
                    )}
                  </div>
                )}

                {visibleLegacyEntry.validation && (
                  <div className="mt-3 border border-[#2a3831] bg-[#0b0e13] px-3 py-2 text-[11px]">
                    <div className="flex flex-wrap items-center justify-between gap-2 font-mono">
                      <span className="text-[#9aa8b8]">
                        Grounding Check:{' '}
                        <span
                          className={
                            visibleLegacyEntry.validation.status === 'passed'
                              ? 'text-[#3ec481]'
                              : visibleLegacyEntry.validation.status === 'truncated'
                                ? 'text-[#f87171]'
                                : 'text-[#f2b154]'
                          }
                        >
                          {visibleLegacyEntry.validation.status === 'passed'
                            ? 'passed (0 warnings)'
                            : visibleLegacyEntry.validation.status === 'truncated'
                              ? 'truncated (incomplete)'
                              : `warnings (${visibleLegacyEntry.validation.warnings.filter((w) => w.severity === 'warning').length})`}
                        </span>
                      </span>
                      <span className="text-[#768598]">Surface check only · Not a factual guarantee</span>
                    </div>
                    {visibleLegacyEntry.validation.warnings.length > 0 && (
                      <ul className="mt-2 space-y-1 border-t border-[#1e2734] pt-2 text-[#f2b154]">
                        {visibleLegacyEntry.validation.warnings.map((w, idx) => (
                          <li key={`${w.code}-${idx}`} className="font-mono">
                            [{w.code}] {w.message}
                          </li>
                        ))}
                      </ul>
                    )}
                    {visibleLegacyEntry.validation.note && (
                      <p className="mt-1.5 text-[#768598]">{visibleLegacyEntry.validation.note}</p>
                    )}
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
                <div>
                  <h3 className="text-xs font-semibold text-[#eef2f6]">Primary Risk Drivers</h3>
                  <ul className="mt-2 space-y-2 text-xs leading-relaxed text-[#9aa8b8]">
                    {visibleLegacyEntry.riskDrivers.map((item, i) => (
                      <li key={i} className="flex gap-2">
                        <span className="font-mono text-[#f2b154]">{i + 1}.</span>
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                <div>
                  <h3 className="text-xs font-semibold text-[#eef2f6]">
                    Containment Recommendations
                  </h3>
                  <ul className="mt-2 space-y-2 text-xs leading-relaxed text-[#9aa8b8]">
                    {visibleLegacyEntry.containmentRecommendations.map((item, i) => (
                      <li key={i} className="flex gap-2">
                        <span className="font-mono text-[#3ec481]">{i + 1}.</span>
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>

              <div>
                <h3 className="text-xs font-semibold text-[#eef2f6]">Resource Prioritization</h3>
                <ul className="mt-2 space-y-1.5 text-xs leading-relaxed text-[#9aa8b8]">
                  {visibleLegacyEntry.resourcePriorities.map((item, i) => (
                    <li key={i} className="flex gap-2">
                      <ArrowRight className="mt-0.5 h-3 w-3 shrink-0 text-[#3ec481]" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="border-t border-[#1e2734] pt-3 text-xs leading-relaxed text-[#768598]">
                <span className="font-medium text-[#9aa8b8]">Uncertainty &amp; Limits: </span>
                {visibleLegacyEntry.uncertaintyAndLimits}
              </div>
            </div>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center py-12 text-center">
              <h2 className="text-base font-semibold text-[#eef2f6]">
                No Decision Support Analysis Recorded Yet
              </h2>
              <p className="mt-2 max-w-md text-xs leading-relaxed text-[#9aa8b8]">
                {contextDisclosure.emptyStateBody}
              </p>
            </div>
          )}
        </section>
      </div>

      {/* Persisted Adaption AI Request & Provenance Log */}
      <section className="border border-[#222b38] bg-[#10151c]">
        <div className="flex items-center justify-between border-b border-[#222b38] px-5 py-3">
          <h2 className="text-sm font-semibold text-[#eef2f6]">
            Adaption AI Request &amp; Provenance Log ({adaptionLogs.length})
          </h2>
          {adaptionLogs.length > 0 && (
            <button
              type="button"
              onClick={handleClearAdaptionLogs}
              className="inline-flex items-center gap-1 text-xs text-[#9aa8b8] hover:text-[#f87171] cursor-pointer"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Clear Log
            </button>
          )}
        </div>
        {adaptionLogs.length === 0 ? (
          <div className="px-5 py-6 text-xs text-[#768598]">
            Requests dispatched through /api/adaption/analyze are recorded here with request ID,
            payload SHA-256 digest prefix, HTTP status, latency, and live vs. fallback provenance.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[700px] text-left text-xs">
              <thead>
                <tr className="border-b border-[#222b38] text-[11px] text-[#768598]">
                  <th className="px-5 py-2 font-medium">Request ID</th>
                  <th className="py-2 pr-3 font-medium">Status</th>
                  <th className="py-2 pr-3 font-medium">Reported Model</th>
                  <th className="py-2 pr-3 font-medium">Snapshot</th>
                  <th className="py-2 pr-3 font-medium">Latency</th>
                  <th className="px-5 py-2 text-right font-medium">Digest</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2633]">
                {adaptionLogs.map((log) => {
                  const st = statusLabel(log.provenance.status);
                  const selected = activeAdaptionLog?.id === log.id;
                  return (
                    <tr
                      key={log.id}
                      onClick={() => {
                        setSelectedProvider('adaption_ai');
                        setActiveAdaptionLog(log);
                        setActiveLegacyEntry(null);
                      }}
                      className={`cursor-pointer ${selected ? 'bg-[#15201b]' : 'hover:bg-[#161c26]'}`}
                    >
                      <td className="px-5 py-2.5 font-mono text-[#eef2f6]">{log.id}</td>
                      <td className={`py-2.5 pr-3 font-medium ${st.cls}`}>{st.text}</td>
                      <td className="py-2.5 pr-3 font-mono text-[#9aa8b8]">
                        {log.provenance.modelReported ?? 'None'}
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-[11px] text-[#9aa8b8] tabular-nums">
                        {log.contextSnapshot.presetId} · T{log.contextSnapshot.tick} ·{' '}
                        {log.contextSnapshot.burningCells} burn
                        {log.contextSnapshot.experimentId ? ` · ${log.contextSnapshot.experimentId}` : ''}
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-[#9aa8b8] tabular-nums">
                        {log.provenance.latencyMs} ms
                      </td>
                      <td className="px-5 py-2.5 text-right font-mono text-[11px] text-[#768598]">
                        {log.provenance.payloadSha256Prefix}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Preserved Legacy Gemini / Deterministic Brief History */}
      {legacyHistory.length > 0 && (
        <section className="border border-[#222b38] bg-[#10151c]">
          <div className="border-b border-[#222b38] px-5 py-3">
            <h2 className="text-sm font-semibold text-[#eef2f6]">
              Gemini &amp; Rule-Based Brief History ({legacyHistory.length})
            </h2>
          </div>
          <div className="divide-y divide-[#1e2633]">
            {legacyHistory.map((entry) => (
              <button
                key={entry.id}
                type="button"
                onClick={() => {
                  setSelectedProvider(entry.providerId);
                  setActiveLegacyEntry(entry);
                  setActiveAdaptionLog(null);
                }}
                className={`flex w-full items-center justify-between gap-4 px-5 py-3 text-left text-xs transition-colors cursor-pointer ${
                  visibleLegacyEntry?.id === entry.id ? 'bg-[#15201b]' : 'hover:bg-[#161c26]'
                }`}
              >
                <div className="min-w-0">
                  <div className="truncate font-medium text-[#eef2f6]">{entry.focusTopic}</div>
                  <div className="mt-0.5 text-[11px] text-[#768598]">
                    {entry.providerName} · {entry.contextSnapshot.activeCells} burning ·{' '}
                    {entry.contextSnapshot.totalAffectedHa} ha
                  </div>
                </div>
                <div className="shrink-0 font-mono text-[11px] text-[#9aa8b8] tabular-nums">
                  {new Date(entry.createdAt).toLocaleTimeString()}
                </div>
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
