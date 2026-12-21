import { useEffect, useState } from 'react';
import {
  ArrowRight,
  BarChart3,
  Database,
  Download,
  FlaskConical,
  GitCompare,
  History,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';
import { StressTestExplorerPanel } from './StressTestExplorerPanel';
import { PRESET_META } from '../engine/gridInit';
import { serializeScenarioBundleToJson, serializeScenarioHistoryToCsv } from '../envData/exportUtils';
import type { EnvDatasetAsset, OfflineScenarioAsset } from '../envData/types';
import { firelineApi } from '../lib/api';
import {
  serializeExperimentToCsv,
  serializeExperimentToJson,
  serializeMultiSeedToCsv,
  serializeMultiSeedToJson,
  triggerTextDownload,
} from '../optimization/exportUtils';
import type { ExperimentRecord, MultiSeedExperimentRecord } from '../optimization/types';
import type { SimulationMetrics, TerrainPresetId } from '../types/fireline';

interface ScenarioExplorerViewProps {
  livePresetId: TerrainPresetId;
  liveSeed: number;
  liveMetrics: SimulationMetrics;
  onNavigate: (tab: 'simulation' | 'evaluation' | 'envdata') => void;
}

type ExplorerTab = 'scenarios' | 'experiments' | 'multiseed' | 'stress';

const LOCAL_ENV_KEY = 'the_fireline_f3_env_assets_v1';

function fmtPValue(p: number | null): string {
  if (p === null || !Number.isFinite(p)) return 'N/A';
  if (p < 0.0001) return '<0.0001';
  return p.toFixed(4);
}

export function ScenarioExplorerView({
  livePresetId,
  liveSeed,
  liveMetrics,
  onNavigate,
}: ScenarioExplorerViewProps) {
  const [tab, setTab] = useState<ExplorerTab>('scenarios');
  const [loading, setLoading] = useState(true);
  const [datasets, setDatasets] = useState<EnvDatasetAsset[]>([]);
  const [scenarios, setScenarios] = useState<OfflineScenarioAsset[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [multiSeedBatches, setMultiSeedBatches] = useState<MultiSeedExperimentRecord[]>([]);
  const [selectedScenarioId, setSelectedScenarioId] = useState<string | null>(null);
  const [compareScenarioId, setCompareScenarioId] = useState<string | null>(null);
  const [selectedExpId, setSelectedExpId] = useState<string | null>(null);
  const [compareExpId, setCompareExpId] = useState<string | null>(null);
  const [selectedBatchId, setSelectedBatchId] = useState<string | null>(null);
  const [offlineFallback, setOfflineFallback] = useState(false);

  async function refreshAll() {
    setLoading(true);
    let usedLocal = false;
    const [envRes, expRes, msRes] = await Promise.all([
      firelineApi.getEnvDataState().catch(() => null),
      firelineApi.getExperiments().catch(() => null),
      firelineApi.getMultiSeedExperiments().catch(() => null),
    ]);

    if (envRes) {
      setDatasets(envRes.datasets);
      setScenarios(envRes.scenarios);
      if (envRes.scenarios.length > 0 && !selectedScenarioId) {
        setSelectedScenarioId(envRes.scenarios[0].config.id);
      }
    } else {
      usedLocal = true;
      try {
        const raw = window.localStorage.getItem(LOCAL_ENV_KEY);
        if (raw) {
          const parsed = JSON.parse(raw) as {
            datasets?: EnvDatasetAsset[];
            scenarios?: OfflineScenarioAsset[];
          };
          setDatasets(parsed.datasets ?? []);
          setScenarios(parsed.scenarios ?? []);
          if ((parsed.scenarios?.length ?? 0) > 0 && !selectedScenarioId) {
            setSelectedScenarioId(parsed.scenarios![0].config.id);
          }
        }
      } catch {
        // Ignore storage read errors
      }
    }

    if (expRes) {
      setExperiments(expRes.experiments);
      if (expRes.experiments.length > 0 && !selectedExpId) {
        setSelectedExpId(expRes.experiments[0].id);
      }
    }
    if (msRes) {
      setMultiSeedBatches(msRes.multiSeedExperiments);
      if (msRes.multiSeedExperiments.length > 0 && !selectedBatchId) {
        setSelectedBatchId(msRes.multiSeedExperiments[0].id);
      }
    }
    setOfflineFallback(usedLocal);
    setLoading(false);
  }

  useEffect(() => {
    void refreshAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const selectedScenario =
    scenarios.find((s) => s.config.id === selectedScenarioId) ?? scenarios[0] ?? null;
  const compareScenario = compareScenarioId
    ? scenarios.find((s) => s.config.id === compareScenarioId) ?? null
    : null;
  const selectedExp =
    experiments.find((e) => e.id === selectedExpId) ?? experiments[0] ?? null;
  const compareExp = compareExpId
    ? experiments.find((e) => e.id === compareExpId) ?? null
    : null;
  const selectedBatch =
    multiSeedBatches.find((b) => b.id === selectedBatchId) ?? multiSeedBatches[0] ?? null;

  return (
    <div className="space-y-5">
      {/* Live vs Persisted Context Banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 border border-[#213029] bg-[#0f1613] px-4 py-3 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <span className="inline-flex items-center gap-1.5 border border-[#2d9e68]/60 bg-[#11261c] px-2.5 py-1 font-mono text-[#42b87e]">
            <History className="h-3.5 w-3.5" />
            Persisted Archive
          </span>
          <span className="text-[#98aba0]">
            Live Active Session:{' '}
            <strong className="font-mono text-[#e6ece8]">
              {PRESET_META[livePresetId].name} · Seed {liveSeed} · Step {liveMetrics.tick} · {liveMetrics.totalAffectedHa} ha
            </strong>
          </span>
          {offlineFallback && (
            <span className="border border-[#e59834]/50 bg-[#231b0e] px-2 py-0.5 font-mono text-[11px] text-[#f2b154]">
              Local fallback (server unreachable)
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={() => void refreshAll()}
          className="inline-flex items-center gap-1.5 border border-[#213029] bg-[#0b110f] px-3 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] cursor-pointer"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh Archive
        </button>
      </div>

      {/* Category Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#213029] pb-3">
        <div className="flex flex-wrap items-center gap-1 border border-[#213029] bg-[#090e0c] p-1">
          <button
            type="button"
            onClick={() => setTab('scenarios')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium cursor-pointer ${
              tab === 'scenarios' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0] hover:text-[#e6ece8]'
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            Offline Scenarios ({scenarios.length})
          </button>
          <button
            type="button"
            onClick={() => setTab('experiments')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium cursor-pointer ${
              tab === 'experiments' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0] hover:text-[#e6ece8]'
            }`}
          >
            <FlaskConical className="h-3.5 w-3.5" />
            Single-Seed Experiments ({experiments.length})
          </button>
          <button
            type="button"
            onClick={() => setTab('multiseed')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium cursor-pointer ${
              tab === 'multiseed' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0] hover:text-[#e6ece8]'
            }`}
          >
            <BarChart3 className="h-3.5 w-3.5" />
            Multi-Seed Benchmarks ({multiSeedBatches.length})
          </button>
          <button
            type="button"
            onClick={() => setTab('stress')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium cursor-pointer ${
              tab === 'stress' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0] hover:text-[#e6ece8]'
            }`}
          >
            <ShieldAlert className="h-3.5 w-3.5" />
            Stress Tests &amp; Robustness
          </button>
        </div>

        <span className="text-[11px] font-mono text-[#687c71]">
          Records shown below are saved persisted results — never mixed with live run state
        </span>
      </div>

      {/* SAVED OFFLINE SCENARIOS */}
      {tab === 'scenarios' && (
        loading ? (
          <div className="border border-[#213029] bg-[#0f1613] p-6 text-xs text-[#687c71]">
            Loading persisted environmental scenarios...
          </div>
        ) : scenarios.length === 0 ? (
          <div className="border border-[#213029] bg-[#0f1613] p-6 space-y-3 text-xs text-[#98aba0]">
            <p>No saved offline environmental scenarios yet. Import a dataset and save a scenario under Environmental Data.</p>
            <button
              type="button"
              onClick={() => onNavigate('envdata')}
              className="inline-flex items-center gap-1.5 bg-[#2d9e68] px-3 py-1.5 font-medium text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
            >
              Open Environmental Data <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : (
          <div className="grid gap-5 lg:grid-cols-12">
            <aside className="border border-[#213029] bg-[#0f1613] lg:col-span-4">
              <div className="border-b border-[#213029] px-4 py-3 text-xs font-semibold text-[#e6ece8]">
                Saved Scenarios ({scenarios.length})
              </div>
              <div className="divide-y divide-[#1a2620] max-h-[480px] overflow-auto">
                {scenarios.map((sc) => {
                  const active = sc.config.id === selectedScenario?.config.id;
                  return (
                    <button
                      key={sc.config.id}
                      type="button"
                      onClick={() => setSelectedScenarioId(sc.config.id)}
                      className={`w-full px-4 py-3 text-left text-xs transition-colors cursor-pointer ${
                        active ? 'bg-[#15201b]' : 'hover:bg-[#131d19]'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium text-[#e6ece8] truncate">{sc.config.name}</span>
                        <span className="shrink-0 font-mono text-[10px] text-[#42b87e]">
                          {sc.config.scenarioClassification}
                        </span>
                      </div>
                      <div className="mt-0.5 font-mono text-[10px] text-[#687c71] tabular-nums">
                        {PRESET_META[sc.config.presetId].name} · Seed {sc.config.seed} ·{' '}
                        {sc.lastResult ? `${sc.lastResult.finalMetrics.totalAffectedHa} ha` : 'Unrun'}
                      </div>
                    </button>
                  );
                })}
              </div>
            </aside>

            <section className="space-y-4 lg:col-span-8">
              {selectedScenario && (
                <div className="border border-[#213029] bg-[#0f1613] p-5 space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[#1c2822] pb-3">
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className="text-sm font-semibold text-[#e6ece8]">{selectedScenario.config.name}</h2>
                        <span className="border border-[#3b4d44] bg-[#141c18] px-1.5 py-0.5 font-mono text-[10px] text-[#98aba0]">
                          Persisted Record
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-[#687c71]">
                        {selectedScenario.config.id} · Updated {new Date(selectedScenario.config.updatedAt).toLocaleString()}
                      </p>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          const linked = selectedScenario.config.datasetAssetId
                            ? datasets.find((d) => d.id === selectedScenario.config.datasetAssetId) ?? null
                            : null;
                          triggerTextDownload(
                            `${selectedScenario.config.id.toLowerCase()}_bundle.json`,
                            serializeScenarioBundleToJson(selectedScenario, linked),
                            'application/json'
                          );
                        }}
                        className="inline-flex items-center gap-1 border border-[#213029] bg-[#0b110f] px-2.5 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] cursor-pointer"
                      >
                        <Download className="h-3 w-3" /> JSON
                      </button>
                      {selectedScenario.lastResult && (
                        <button
                          type="button"
                          onClick={() =>
                            triggerTextDownload(
                              `${selectedScenario.config.id.toLowerCase()}_history.csv`,
                              serializeScenarioHistoryToCsv(selectedScenario),
                              'text/csv'
                            )
                          }
                          className="inline-flex items-center gap-1 border border-[#213029] bg-[#0b110f] px-2.5 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] cursor-pointer"
                        >
                          <Download className="h-3 w-3" /> CSV
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Optional Compare Picker */}
                  {scenarios.length >= 2 && (
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <GitCompare className="h-3.5 w-3.5 text-[#42b87e]" />
                      <span className="text-[#98aba0]">Compare with:</span>
                      <select
                        value={compareScenarioId ?? ''}
                        onChange={(e) => setCompareScenarioId(e.target.value || null)}
                        className="border border-[#213029] bg-[#090e0c] px-2 py-1 text-xs text-[#e6ece8]"
                      >
                        <option value="">None (single inspection)</option>
                        {scenarios
                          .filter((s) => s.config.id !== selectedScenario.config.id)
                          .map((s) => (
                            <option key={s.config.id} value={s.config.id}>
                              {s.config.name} (Seed {s.config.seed})
                            </option>
                          ))}
                      </select>
                    </div>
                  )}

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono tabular-nums">
                      <thead className="border-b border-[#213029] text-[11px] text-[#687c71]">
                        <tr>
                          <th className="py-2 pr-3 font-sans">Metric / Input</th>
                          <th className="py-2 pr-3 text-[#e6ece8]">{selectedScenario.config.name}</th>
                          {compareScenario && (
                            <th className="py-2 text-[#f2b154]">{compareScenario.config.name}</th>
                          )}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a2620]">
                        <tr>
                          <td className="py-2 pr-3 font-sans text-[#98aba0]">Preset / Seed</td>
                          <td className="py-2 pr-3 text-[#e6ece8]">
                            {PRESET_META[selectedScenario.config.presetId].name} · {selectedScenario.config.seed}
                          </td>
                          {compareScenario && (
                            <td className="py-2 text-[#e6ece8]">
                              {PRESET_META[compareScenario.config.presetId].name} · {compareScenario.config.seed}
                            </td>
                          )}
                        </tr>
                        <tr>
                          <td className="py-2 pr-3 font-sans text-[#98aba0]">Origin / Temporal Mode</td>
                          <td className="py-2 pr-3 text-[#e6ece8]">
                            {selectedScenario.config.scenarioClassification} · {selectedScenario.config.temporalMode}
                          </td>
                          {compareScenario && (
                            <td className="py-2 text-[#e6ece8]">
                              {compareScenario.config.scenarioClassification} · {compareScenario.config.temporalMode}
                            </td>
                          )}
                        </tr>
                        <tr>
                          <td className="py-2 pr-3 font-sans text-[#98aba0]">Wind / RH / Temp</td>
                          <td className="py-2 pr-3 text-[#e6ece8]">
                            {selectedScenario.config.resolvedParams.windSpeedKmh} km/h · {selectedScenario.config.resolvedParams.humidityPct}% · {selectedScenario.config.resolvedParams.temperatureC}°C
                          </td>
                          {compareScenario && (
                            <td className="py-2 text-[#e6ece8]">
                              {compareScenario.config.resolvedParams.windSpeedKmh} km/h · {compareScenario.config.resolvedParams.humidityPct}% · {compareScenario.config.resolvedParams.temperatureC}°C
                            </td>
                          )}
                        </tr>
                        <tr>
                          <td className="py-2 pr-3 font-sans text-[#98aba0]">Affected Area / Checksum</td>
                          <td className="py-2 pr-3 text-[#42b87e]">
                            {selectedScenario.lastResult
                              ? `${selectedScenario.lastResult.finalMetrics.totalAffectedHa} ha · #${selectedScenario.lastResult.finalGridSnapshotChecksum}`
                              : 'Not executed'}
                          </td>
                          {compareScenario && (
                            <td className="py-2 text-[#f2b154]">
                              {compareScenario.lastResult
                                ? `${compareScenario.lastResult.finalMetrics.totalAffectedHa} ha · #${compareScenario.lastResult.finalGridSnapshotChecksum}`
                                : 'Not executed'}
                            </td>
                          )}
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>
          </div>
        )
      )}

      {/* SAVED SINGLE-SEED EXPERIMENTS */}
      {tab === 'experiments' && (
        loading ? (
          <div className="border border-[#213029] bg-[#0f1613] p-6 text-xs text-[#687c71]">
            Loading persisted single-seed experiments...
          </div>
        ) : experiments.length === 0 ? (
          <div className="border border-[#213029] bg-[#0f1613] p-6 space-y-3 text-xs text-[#98aba0]">
            <p>No persisted single-seed experiments found. Run a controlled comparison in Performance Evaluation.</p>
            <button
              type="button"
              onClick={() => onNavigate('evaluation')}
              className="inline-flex items-center gap-1.5 bg-[#2d9e68] px-3 py-1.5 font-medium text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
            >
              Open Performance Evaluation <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : (
          <div className="grid gap-5 lg:grid-cols-12">
            <aside className="border border-[#213029] bg-[#0f1613] lg:col-span-4">
              <div className="border-b border-[#213029] px-4 py-3 text-xs font-semibold text-[#e6ece8]">
                Single-Seed History ({experiments.length})
              </div>
              <div className="divide-y divide-[#1a2620] max-h-[480px] overflow-auto">
                {experiments.map((exp) => (
                  <button
                    key={exp.id}
                    type="button"
                    onClick={() => setSelectedExpId(exp.id)}
                    className={`w-full px-4 py-3 text-left text-xs cursor-pointer ${
                      exp.id === selectedExp?.id ? 'bg-[#15201b]' : 'hover:bg-[#131d19]'
                    }`}
                  >
                    <div className="font-medium text-[#e6ece8] truncate">{exp.config.name}</div>
                    <div className="mt-0.5 font-mono text-[10px] text-[#687c71] tabular-nums">
                      {PRESET_META[exp.config.presetId].name} · Seed {exp.config.seed} · {exp.comparison.overallVerdict}
                    </div>
                  </button>
                ))}
              </div>
            </aside>

            <section className="lg:col-span-8">
              {selectedExp && (
                <div className="border border-[#213029] bg-[#0f1613] p-5 space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-2 border-b border-[#1c2822] pb-3">
                    <div>
                      <h2 className="text-sm font-semibold text-[#e6ece8]">{selectedExp.config.name}</h2>
                      <p className="text-xs text-[#687c71] font-mono">
                        {selectedExp.id} · Seed {selectedExp.config.seed} · {selectedExp.config.durationSteps} steps ·{' '}
                        Verified: {selectedExp.comparison.controlledConditionsVerified ? 'YES' : 'NO'}
                      </p>
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() =>
                          triggerTextDownload(`${selectedExp.id}.csv`, serializeExperimentToCsv(selectedExp), 'text/csv')
                        }
                        className="inline-flex items-center gap-1 border border-[#213029] bg-[#0b110f] px-2.5 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] cursor-pointer"
                      >
                        <Download className="h-3 w-3" /> CSV
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          triggerTextDownload(`${selectedExp.id}.json`, serializeExperimentToJson(selectedExp), 'application/json')
                        }
                        className="inline-flex items-center gap-1 border border-[#213029] bg-[#0b110f] px-2.5 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] cursor-pointer"
                      >
                        <Download className="h-3 w-3" /> JSON
                      </button>
                    </div>
                  </div>

                  {experiments.length >= 2 && (
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <GitCompare className="h-3.5 w-3.5 text-[#42b87e]" />
                      <span className="text-[#98aba0]">Compare summary with:</span>
                      <select
                        value={compareExpId ?? ''}
                        onChange={(e) => setCompareExpId(e.target.value || null)}
                        className="border border-[#213029] bg-[#090e0c] px-2 py-1 text-xs text-[#e6ece8]"
                      >
                        <option value="">None</option>
                        {experiments
                          .filter((e) => e.id !== selectedExp.id)
                          .map((e) => (
                            <option key={e.id} value={e.id}>
                              {e.config.name} (Seed {e.config.seed})
                            </option>
                          ))}
                      </select>
                    </div>
                  )}

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono tabular-nums">
                      <thead className="border-b border-[#213029] text-[11px] text-[#687c71]">
                        <tr>
                          <th className="py-2 pr-3 font-sans">Metric</th>
                          <th className="py-2 pr-3">Base</th>
                          <th className="py-2 pr-3 text-[#42b87e]">Opt</th>
                          <th className="py-2 pr-3">Δ (Opt−Base)</th>
                          {compareExp && <th className="py-2 text-[#f2b154]">Comp Opt</th>}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a2620]">
                        {selectedExp.comparison.comparisons.map((row) => {
                          const cRow = compareExp?.comparison.comparisons.find((c) => c.key === row.key);
                          return (
                            <tr key={row.key}>
                              <td className="py-2 pr-3 font-sans text-[#98aba0]">{row.label}</td>
                              <td className="py-2 pr-3 text-[#e6ece8]">
                                {row.baselineValue ?? 'N/A'} {row.unit}
                              </td>
                              <td className="py-2 pr-3 text-[#42b87e]">
                                {row.optimizedValue ?? 'N/A'} {row.unit}
                              </td>
                              <td className="py-2 pr-3 text-[#98aba0]">
                                {row.delta !== null ? `${row.delta > 0 ? '+' : ''}${row.delta}` : 'N/A'}
                              </td>
                              {compareExp && (
                                <td className="py-2 text-[#f2b154]">
                                  {cRow?.optimizedValue ?? 'N/A'} {row.unit}
                                </td>
                              )}
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>
          </div>
        )
      )}

      {/* SAVED MULTI-SEED BENCHMARKS */}
      {tab === 'multiseed' && (
        loading ? (
          <div className="border border-[#213029] bg-[#0f1613] p-6 text-xs text-[#687c71]">
            Loading persisted multi-seed benchmarks...
          </div>
        ) : multiSeedBatches.length === 0 ? (
          <div className="border border-[#213029] bg-[#0f1613] p-6 space-y-3 text-xs text-[#98aba0]">
            <p>No saved multi-seed benchmark batches found.</p>
            <button
              type="button"
              onClick={() => onNavigate('evaluation')}
              className="inline-flex items-center gap-1.5 bg-[#2d9e68] px-3 py-1.5 font-medium text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
            >
              Run Multi-Seed Batch <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : (
          <div className="grid gap-5 lg:grid-cols-12">
            <aside className="border border-[#213029] bg-[#0f1613] lg:col-span-4">
              <div className="border-b border-[#213029] px-4 py-3 text-xs font-semibold text-[#e6ece8]">
                Multi-Seed Batches ({multiSeedBatches.length})
              </div>
              <div className="divide-y divide-[#1a2620] max-h-[480px] overflow-auto">
                {multiSeedBatches.map((b) => (
                  <button
                    key={b.id}
                    type="button"
                    onClick={() => setSelectedBatchId(b.id)}
                    className={`w-full px-4 py-3 text-left text-xs cursor-pointer ${
                      b.id === selectedBatch?.id ? 'bg-[#15201b]' : 'hover:bg-[#131d19]'
                    }`}
                  >
                    <div className="font-medium text-[#e6ece8] truncate">{b.config.name}</div>
                    <div className="mt-0.5 font-mono text-[10px] text-[#687c71] tabular-nums">
                      {PRESET_META[b.config.baseConfig.presetId].name} · n={b.completedPairs} · Base seed {b.config.baseSeed}
                    </div>
                  </button>
                ))}
              </div>
            </aside>

            <section className="lg:col-span-8">
              {selectedBatch && (
                <div className="border border-[#213029] bg-[#0f1613] p-5 space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-2 border-b border-[#1c2822] pb-3">
                    <div>
                      <h2 className="text-sm font-semibold text-[#e6ece8]">{selectedBatch.config.name}</h2>
                      <p className="text-xs text-[#687c71] font-mono tabular-nums">
                        {selectedBatch.id} · n={selectedBatch.completedPairs} paired seeds · Base {selectedBatch.config.baseSeed} ·{' '}
                        {selectedBatch.overallVerdictCounts.optimized_better} Opt / {selectedBatch.overallVerdictCounts.baseline_better} Base /{' '}
                        {selectedBatch.overallVerdictCounts.equivalent} Eq
                      </p>
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        onClick={() =>
                          triggerTextDownload(`${selectedBatch.id}.csv`, serializeMultiSeedToCsv(selectedBatch), 'text/csv')
                        }
                        className="inline-flex items-center gap-1 border border-[#213029] bg-[#0b110f] px-2.5 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] cursor-pointer"
                      >
                        <Download className="h-3 w-3" /> CSV
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          triggerTextDownload(`${selectedBatch.id}.json`, serializeMultiSeedToJson(selectedBatch), 'application/json')
                        }
                        className="inline-flex items-center gap-1 border border-[#213029] bg-[#0b110f] px-2.5 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] cursor-pointer"
                      >
                        <Download className="h-3 w-3" /> JSON
                      </button>
                    </div>
                  </div>

                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs font-mono tabular-nums">
                      <thead className="border-b border-[#213029] text-[11px] text-[#687c71]">
                        <tr>
                          <th className="py-2 pr-3 font-sans">Metric</th>
                          <th className="py-2 pr-3">Mean Paired Δ</th>
                          <th className="py-2 pr-3">Wilcoxon p</th>
                          <th className="py-2">Sig.</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a2620]">
                        {selectedBatch.metricSummaries.map((ms) => (
                          <tr key={ms.key}>
                            <td className="py-2 pr-3 font-sans text-[#98aba0]">{ms.label}</td>
                            <td
                              className={`py-2 pr-3 ${
                                (ms.meanDiff ?? 0) > 0
                                  ? 'text-[#42b87e]'
                                  : (ms.meanDiff ?? 0) < 0
                                    ? 'text-[#f2b154]'
                                    : 'text-[#98aba0]'
                              }`}
                            >
                              {ms.meanDiff !== null
                                ? `${ms.meanDiff > 0 ? '+' : ''}${ms.meanDiff.toFixed(2)} ${ms.unit}`
                                : 'N/A'}
                            </td>
                            <td className="py-2 pr-3 text-[#e6ece8]">{fmtPValue(ms.wilcoxonTest.pValue)}</td>
                            <td className="py-2 text-[10px]">
                              {ms.wilcoxonTest.pValue !== null && ms.wilcoxonTest.pValue < 0.05 ? (
                                <span className="text-[#42b87e]">p&lt;0.05</span>
                              ) : (
                                <span className="text-[#687c71]">NS</span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </section>
          </div>
        )
      )}

      {/* STAGE F5 STRESS TESTS & ROBUSTNESS */}
      {tab === 'stress' && <StressTestExplorerPanel />}
    </div>
  );
}
