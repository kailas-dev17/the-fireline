import { useEffect, useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  Download,
  FlaskConical,
  Info,
  Layers,
  Play,
  Shuffle,
  Trash2,
} from 'lucide-react';
import { ENV_PARAM_BOUNDS, clampEnvironmentalParams } from '../engine/envParams';
import { PRESET_META, initializeGrid } from '../engine/gridInit';
import { firelineApi } from '../lib/api';
import {
  buildDefaultExperimentConfig,
  buildMultiSeedExperimentConfig,
  deriveBatchSeeds,
  resolveExperimentAgentsForPreset,
  runControlledExperiment,
} from '../optimization/experimentRunner';
import { runMultiSeedExperimentIncremental } from '../optimization/multiSeedRunner';
import {
  serializeExperimentToCsv,
  serializeExperimentToJson,
  triggerTextDownload,
} from '../optimization/exportUtils';
import {
  MULTI_SEED_BATCH_LIMITS,
  OPTIMIZATION_METHODOLOGY_SPEC,
  type ExperimentAgentConfig,
  type ExperimentConfig,
  type ExperimentRecord,
  type MultiSeedExecutionProgress,
  type MultiSeedExperimentRecord,
} from '../optimization/types';
import type { TrainedRandomForestModel } from '../predictive/types';
import type { EnvironmentalParams, GridPoint, TerrainPresetId } from '../types/fireline';
import { BarComparisonMetric, DualSeriesComparisonChart } from './EvaluationCharts';
import { MultiSeedEvaluationPanel } from './MultiSeedEvaluationPanel';

interface PerformanceEvaluationViewProps {
  currentPresetId: TerrainPresetId;
  currentParams: EnvironmentalParams;
  currentIgnition: GridPoint;
  currentSeed: number;
  historicalGrid: number[] | null;
  trainedModel: TrainedRandomForestModel | null;
}

export function PerformanceEvaluationView({
  currentPresetId,
  currentParams,
  currentIgnition,
  currentSeed,
  historicalGrid,
  trainedModel,
}: PerformanceEvaluationViewProps) {
  const [config, setConfig] = useState<ExperimentConfig>(() =>
    buildDefaultExperimentConfig({
      name: `${PRESET_META[currentPresetId].name} Benchmark`,
      presetId: currentPresetId,
      params: currentParams,
      initialIgnition: currentIgnition,
      seed: currentSeed,
      durationSteps: 30,
    })
  );

  const [evalMode, setEvalMode] = useState<'single' | 'multi'>('single');
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [multiSeedBatches, setMultiSeedBatches] = useState<MultiSeedExperimentRecord[]>([]);
  const [selectedMultiSeedId, setSelectedMultiSeedId] = useState<string | null>(null);
  const [pairCount, setPairCount] = useState<number>(MULTI_SEED_BATCH_LIMITS.defaultPairs);
  const [bootstrapResamples, setBootstrapResamples] = useState<number>(
    MULTI_SEED_BATCH_LIMITS.defaultBootstrapResamples
  );
  const [multiSeedProgress, setMultiSeedProgress] =
    useState<MultiSeedExecutionProgress | null>(null);
  const multiSeedAbortRef = useRef<AbortController | null>(null);
  const activeRunLockRef = useRef(false);

  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(true);

  useEffect(() => {
    let active = true;
    Promise.all([
      firelineApi.getExperiments().catch(() => null),
      firelineApi.getMultiSeedExperiments().catch(() => null),
    ])
      .then(([singleRes, multiRes]) => {
        if (!active) return;
        if (singleRes) {
          setExperiments(singleRes.experiments);
          if (singleRes.experiments.length > 0) {
            setSelectedId(singleRes.experiments[0].id);
          }
        }
        if (multiRes) {
          setMultiSeedBatches(multiRes.multiSeedExperiments);
          if (multiRes.multiSeedExperiments.length > 0) {
            setSelectedMultiSeedId(multiRes.multiSeedExperiments[0].id);
          }
        }
      })
      .finally(() => {
        if (active) setLoadingHistory(false);
      });
    return () => {
      active = false;
      multiSeedAbortRef.current?.abort();
    };
  }, []);

  const selectedExperiment =
    experiments.find((e) => e.id === selectedId) ?? experiments[0] ?? null;
  const selectedMultiSeedBatch =
    multiSeedBatches.find((b) => b.id === selectedMultiSeedId) ?? multiSeedBatches[0] ?? null;

  const safePairCount = Math.max(
    MULTI_SEED_BATCH_LIMITS.minPairs,
    Math.min(MULTI_SEED_BATCH_LIMITS.maxPairs, Math.round(pairCount) || 1)
  );
  const previewSeeds = useMemo(
    () => deriveBatchSeeds(config.seed, safePairCount),
    [config.seed, safePairCount]
  );

  const enabledAgentCount = config.agents.filter((a) => a.enabled).length;

  function syncFromLiveSimulation() {
    const grid = initializeGrid(currentPresetId, currentSeed, currentIgnition);
    setConfig((prev) => ({
      ...prev,
      name: `${PRESET_META[currentPresetId].name} Live Snapshot`,
      presetId: currentPresetId,
      params: { ...currentParams },
      initialIgnition: { ...currentIgnition },
      seed: currentSeed,
      agents: resolveExperimentAgentsForPreset(prev.agents, currentPresetId, grid),
    }));
    setStatusNote('Loaded current simulation terrain, weather, ignition, seed, and terrain-valid bases.');
  }

  function updateAgent(id: string, patch: Partial<ExperimentAgentConfig>) {
    setConfig((prev) => ({
      ...prev,
      agents: prev.agents.map((a) => (a.id === id ? { ...a, ...patch } : a)),
    }));
  }

  async function handleRunExperiment() {
    if (activeRunLockRef.current) {
      return;
    }
    if (enabledAgentCount === 0) {
      setErrorMsg('Enable at least one firefighting unit before running an experiment.');
      return;
    }

    activeRunLockRef.current = true;
    const normalizedConfig: ExperimentConfig = {
      ...config,
      params: clampEnvironmentalParams(config.params),
    };
    setConfig(normalizedConfig);

    setErrorMsg(null);
    setStatusNote(null);
    setRunning(true);

    try {
      const res = await firelineApi.runExperiment(normalizedConfig);
      setExperiments(res.experiments);
      setSelectedId(res.experiment.id);
      setStatusNote(
        `Completed controlled run ${res.experiment.id} in ${res.experiment.runtimeMs} ms (saved to server history).`
      );
    } catch {
      // Honest client-side execution fallback if backend call fails
      try {
        const localRecord = runControlledExperiment(normalizedConfig, {
          historicalGrid,
          trainedModel,
        });
        setExperiments((prev) => [localRecord, ...prev]);
        setSelectedId(localRecord.id);
        setStatusNote(
          `Completed controlled run ${localRecord.id} locally in ${localRecord.runtimeMs} ms (backend persistence unavailable).`
        );
      } catch (innerErr) {
        setErrorMsg(
          innerErr instanceof Error ? innerErr.message : 'Controlled experiment execution failed.'
        );
      }
    } finally {
      activeRunLockRef.current = false;
      setRunning(false);
    }
  }

  async function handleRunMultiSeedBatch() {
    if (activeRunLockRef.current) {
      return;
    }
    if (enabledAgentCount === 0) {
      setErrorMsg('Enable at least one firefighting unit before running a multi-seed batch.');
      return;
    }

    activeRunLockRef.current = true;
    const clampedPairCount = Math.max(
      MULTI_SEED_BATCH_LIMITS.minPairs,
      Math.min(MULTI_SEED_BATCH_LIMITS.maxPairs, Math.round(pairCount) || 1)
    );
    const clampedResamples = Math.max(
      MULTI_SEED_BATCH_LIMITS.minBootstrapResamples,
      Math.min(MULTI_SEED_BATCH_LIMITS.maxBootstrapResamples, Math.round(bootstrapResamples) || 1000)
    );
    setPairCount(clampedPairCount);
    setBootstrapResamples(clampedResamples);

    const normalizedConfig: ExperimentConfig = {
      ...config,
      params: clampEnvironmentalParams(config.params),
    };
    setConfig(normalizedConfig);

    const batchConfig = buildMultiSeedExperimentConfig(normalizedConfig, {
      baseSeed: normalizedConfig.seed,
      pairCount: clampedPairCount,
      bootstrapResamples: clampedResamples,
    });

    const controller = new AbortController();
    multiSeedAbortRef.current = controller;

    setEvalMode('multi');
    setErrorMsg(null);
    setStatusNote(null);
    setRunning(true);

    try {
      const outcome = await runMultiSeedExperimentIncremental({
        config: batchConfig,
        historicalGrid,
        trainedModel,
        signal: controller.signal,
        onProgress: (p) => setMultiSeedProgress(p),
      });

      if (outcome.status === 'cancelled' || !outcome.record) {
        setStatusNote(
          `Cancelled multi-seed batch after ${outcome.progress.completedPairs} of ${outcome.progress.totalPairs} pairs.`
        );
        return;
      }

      const completedRecord = outcome.record;
      try {
        const saved = await firelineApi.saveMultiSeedExperiment(completedRecord);
        setMultiSeedBatches(saved.multiSeedExperiments);
        setSelectedMultiSeedId(saved.experiment.id);
        setStatusNote(
          `Completed ${completedRecord.completedPairs}-seed paired batch ${completedRecord.id} in ${completedRecord.runtimeMs} ms (saved to server history).`
        );
      } catch {
        setMultiSeedBatches((prev) => [completedRecord, ...prev]);
        setSelectedMultiSeedId(completedRecord.id);
        setStatusNote(
          `Completed ${completedRecord.completedPairs}-seed paired batch ${completedRecord.id} locally in ${completedRecord.runtimeMs} ms (backend persistence unavailable).`
        );
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : 'Incremental multi-seed batch execution failed.'
      );
    } finally {
      activeRunLockRef.current = false;
      multiSeedAbortRef.current = null;
      setRunning(false);
    }
  }

  function handleCancelMultiSeedBatch() {
    multiSeedAbortRef.current?.abort();
  }

  async function handleDeleteMultiSeedBatch(id: string) {
    try {
      const res = await firelineApi.deleteMultiSeedExperiment(id);
      setMultiSeedBatches(res.multiSeedExperiments);
      if (selectedMultiSeedId === id) {
        setSelectedMultiSeedId(res.multiSeedExperiments[0]?.id ?? null);
      }
    } catch {
      setMultiSeedBatches((prev) => {
        const next = prev.filter((b) => b.id !== id);
        if (selectedMultiSeedId === id) setSelectedMultiSeedId(next[0]?.id ?? null);
        return next;
      });
    }
  }

  async function handleClearMultiSeedBatches() {
    try {
      const res = await firelineApi.clearMultiSeedExperiments();
      setMultiSeedBatches(res.multiSeedExperiments);
      setSelectedMultiSeedId(null);
    } catch {
      setMultiSeedBatches([]);
      setSelectedMultiSeedId(null);
    }
  }

  async function handleDeleteExperiment(id: string) {
    try {
      const res = await firelineApi.deleteExperiment(id);
      setExperiments(res.experiments);
      if (selectedId === id) {
        setSelectedId(res.experiments[0]?.id ?? null);
      }
    } catch {
      setExperiments((prev) => {
        const next = prev.filter((e) => e.id !== id);
        if (selectedId === id) setSelectedId(next[0]?.id ?? null);
        return next;
      });
    }
  }

  async function handleClearAll() {
    try {
      const res = await firelineApi.clearExperiments();
      setExperiments(res.experiments);
      setSelectedId(null);
    } catch {
      setExperiments([]);
      setSelectedId(null);
    }
  }

  function handleExportCsv(record: ExperimentRecord) {
    const csv = serializeExperimentToCsv(record);
    triggerTextDownload(`${record.id}_comparison.csv`, csv, 'text/csv;charset=utf-8');
  }

  function handleExportJson(record: ExperimentRecord) {
    const json = serializeExperimentToJson(record);
    triggerTextDownload(`${record.id}_comparison.json`, json, 'application/json;charset=utf-8');
  }

  const verdictColor = (verdict: ExperimentRecord['comparison']['overallVerdict']) => {
    if (verdict === 'optimized_better') return 'text-[#42b87e] border-[#254938] bg-[#0f1d16]';
    if (verdict === 'baseline_better') return 'text-[#f2b154] border-[#544020] bg-[#1a150b]';
    if (verdict === 'mixed_tradeoffs') return 'text-[#e6ece8] border-[#2d4037] bg-[#121a16]';
    return 'text-[#98aba0] border-[#213029] bg-[#0f1613]';
  };

  return (
    <div className="space-y-6">
      {/* Mode Switcher Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border border-[#213029] bg-[#0b110f] px-4 py-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={running}
            onClick={() => setEvalMode('single')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors disabled:opacity-60 ${
              evalMode === 'single'
                ? 'bg-[#15201b] border border-[#42b87e] text-[#e6ece8]'
                : 'border border-[#213029] bg-[#090e0c] text-[#98aba0] hover:text-[#e6ece8]'
            }`}
          >
            <FlaskConical className="h-3.5 w-3.5 text-[#42b87e]" />
            Single-Seed Pair ({experiments.length})
          </button>
          <button
            type="button"
            disabled={running}
            onClick={() => setEvalMode('multi')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors disabled:opacity-60 ${
              evalMode === 'multi'
                ? 'bg-[#15201b] border border-[#42b87e] text-[#e6ece8]'
                : 'border border-[#213029] bg-[#090e0c] text-[#98aba0] hover:text-[#e6ece8]'
            }`}
          >
            <Layers className="h-3.5 w-3.5 text-[#42b87e]" />
            Multi-Seed Paired Batch ({multiSeedBatches.length})
          </button>
        </div>
        <span className="text-[11px] text-[#687c71]">
          {evalMode === 'single'
            ? 'Inspect single-seed time series, step-by-step charts, and metric deltas'
            : 'Execute 1–30 paired seeds incrementally with CIs, contingency rates, and Wilcoxon tests'}
        </span>
      </div>

      {/* Top Scenario Control & Experiment Launch Panel */}
      <section className="border border-[#213029] bg-[#0f1613] p-5">
        <div className="flex flex-wrap items-start justify-between gap-4 border-b border-[#213029] pb-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <FlaskConical className="h-4 w-4 text-[#42b87e]" />
              <h2 className="font-display text-base font-semibold text-[#e6ece8]">
                Controlled Experiment Configuration
              </h2>
            </div>
            <p className="text-xs text-[#687c71]">
              Runs Baseline (nearest active fire) and Optimised (exact Hungarian risk-aware matching)
              independently from identical initial grids, agents, weather, and random seeds.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={running}
              onClick={syncFromLiveSimulation}
              className="border border-[#213029] bg-[#0b110f] px-3 py-2 text-xs font-medium text-[#98aba0] hover:border-[#2e4238] hover:text-[#e6ece8] disabled:opacity-50 cursor-pointer transition-colors"
            >
              Load Live Sim Settings
            </button>
            {evalMode === 'single' ? (
              <button
                type="button"
                onClick={handleRunExperiment}
                disabled={running || enabledAgentCount === 0}
                className="inline-flex items-center gap-1.5 bg-[#2d9e68] px-4 py-2 text-xs font-semibold text-[#06110b] hover:bg-[#42b87e] disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer transition-colors"
              >
                <Play className="h-3.5 w-3.5" />
                {running ? 'Running Pair...' : 'Run Controlled Experiment'}
              </button>
            ) : (
              <button
                type="button"
                onClick={handleRunMultiSeedBatch}
                disabled={running || enabledAgentCount === 0}
                className="inline-flex items-center gap-1.5 bg-[#2d9e68] px-4 py-2 text-xs font-semibold text-[#06110b] hover:bg-[#42b87e] disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer transition-colors"
              >
                <Play className="h-3.5 w-3.5" />
                {running
                  ? `Running (${multiSeedProgress?.completedPairs ?? 0}/${safePairCount})...`
                  : `Run ${safePairCount}-Seed Paired Batch`}
              </button>
            )}
          </div>
        </div>

        {/* Multi-Seed Batch Settings Row */}
        {evalMode === 'multi' && (
          <div className="mt-4 grid grid-cols-1 gap-4 border-b border-[#1b2822] pb-4 md:grid-cols-3">
            <label className="block space-y-1">
              <span className="text-[11px] text-[#687c71]">
                Paired Seeds ({MULTI_SEED_BATCH_LIMITS.minPairs}–{MULTI_SEED_BATCH_LIMITS.maxPairs})
              </span>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  min={MULTI_SEED_BATCH_LIMITS.minPairs}
                  max={MULTI_SEED_BATCH_LIMITS.maxPairs}
                  disabled={running}
                  value={pairCount}
                  onChange={(e) => {
                    const n = Number(e.target.value);
                    setPairCount(
                      Number.isFinite(n)
                        ? Math.max(
                            MULTI_SEED_BATCH_LIMITS.minPairs,
                            Math.min(MULTI_SEED_BATCH_LIMITS.maxPairs, Math.round(n))
                          )
                        : 1
                    );
                  }}
                  className="w-20 border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums disabled:opacity-50"
                />
                {[5, 10, 20, 30].map((presetN) => (
                  <button
                    key={presetN}
                    type="button"
                    disabled={running}
                    onClick={() => setPairCount(presetN)}
                    className={`border px-2 py-1 font-mono text-[11px] cursor-pointer disabled:opacity-50 ${
                      safePairCount === presetN
                        ? 'border-[#42b87e] bg-[#15201b] text-[#e6ece8]'
                        : 'border-[#213029] bg-[#0b110f] text-[#98aba0] hover:text-[#e6ece8]'
                    }`}
                  >
                    {presetN}
                  </button>
                ))}
              </div>
            </label>

            <label className="block space-y-1">
              <span className="text-[11px] text-[#687c71]">
                Bootstrap Resamples ({MULTI_SEED_BATCH_LIMITS.minBootstrapResamples}–
                {MULTI_SEED_BATCH_LIMITS.maxBootstrapResamples})
              </span>
              <select
                disabled={running}
                value={bootstrapResamples}
                onChange={(e) => setBootstrapResamples(Number(e.target.value))}
                className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 font-mono text-xs text-[#e6ece8] disabled:opacity-50"
              >
                <option value={500}>500 resamples (fast)</option>
                <option value={1000}>1,000 resamples (default)</option>
                <option value={2000}>2,000 resamples</option>
                <option value={5000}>5,000 resamples (high precision)</option>
              </select>
            </label>

            <div className="space-y-1">
              <span className="text-[11px] text-[#687c71]">
                Deterministic Derived Seeds ({previewSeeds.length})
              </span>
              <div className="border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 font-mono text-[11px] text-[#98aba0] truncate">
                {previewSeeds.slice(0, 4).join(', ')}
                {previewSeeds.length > 4 ? `, … (+${previewSeeds.length - 4} more)` : ''}
              </div>
            </div>
          </div>
        )}

        {errorMsg && (
          <div className="mt-4 border border-[#5c2c26] bg-[#1a0f0d] px-3 py-2 text-xs text-[#ef6a56]">
            {errorMsg}
          </div>
        )}
        {statusNote && (
          <div className="mt-4 border border-[#254938] bg-[#0c1a13] px-3 py-2 text-xs text-[#84d8ad]">
            {statusNote}
          </div>
        )}

        {/* Primary Scenario Inputs */}
        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
          <label className="block space-y-1">
            <span className="text-[11px] text-[#687c71]">Scenario Name</span>
            <input
              type="text"
              value={config.name}
              onChange={(e) => setConfig((prev) => ({ ...prev, name: e.target.value }))}
              className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 text-xs text-[#e6ece8] focus:border-[#42b87e] focus:outline-none"
            />
          </label>

          <label className="block space-y-1">
            <span className="text-[11px] text-[#687c71]">Terrain Preset</span>
            <select
              value={config.presetId}
              onChange={(e) => {
                const nextPreset = e.target.value as TerrainPresetId;
                const grid = initializeGrid(nextPreset);
                setConfig((prev) => ({
                  ...prev,
                  presetId: nextPreset,
                  initialIgnition: { ...PRESET_META[nextPreset].defaultIgnition },
                  agents: resolveExperimentAgentsForPreset(prev.agents, nextPreset, grid),
                }));
              }}
              className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 text-xs text-[#e6ece8] focus:border-[#42b87e] focus:outline-none"
            >
              {(Object.keys(PRESET_META) as TerrainPresetId[]).map((id) => (
                <option key={id} value={id}>
                  {PRESET_META[id].name}
                </option>
              ))}
            </select>
          </label>

          <label className="block space-y-1">
            <span className="text-[11px] text-[#687c71]">
              Simulation Duration ({config.durationSteps * 10} min / {(config.durationSteps / 6).toFixed(1)} h)
            </span>
            <select
              value={config.durationSteps}
              onChange={(e) =>
                setConfig((prev) => ({ ...prev, durationSteps: Number(e.target.value) }))
              }
              className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 font-mono text-xs text-[#e6ece8] focus:border-[#42b87e] focus:outline-none"
            >
              <option value={12}>12 steps (2.0 h)</option>
              <option value={18}>18 steps (3.0 h)</option>
              <option value={24}>24 steps (4.0 h)</option>
              <option value={30}>30 steps (5.0 h)</option>
              <option value={36}>36 steps (6.0 h)</option>
              <option value={48}>48 steps (8.0 h)</option>
              <option value={72}>72 steps (12.0 h)</option>
            </select>
          </label>

          <div className="space-y-1">
            <span className="text-[11px] text-[#687c71]">Random Seed (Reproducible)</span>
            <div className="flex gap-1.5">
              <input
                type="number"
                value={config.seed}
                onChange={(e) =>
                  setConfig((prev) => ({ ...prev, seed: Number(e.target.value) || 1 }))
                }
                className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums focus:border-[#42b87e] focus:outline-none"
              />
              <button
                type="button"
                onClick={() =>
                  setConfig((prev) => ({
                    ...prev,
                    seed: Math.floor(1000 + Math.random() * 998000),
                  }))
                }
                className="border border-[#213029] bg-[#0b110f] px-2 text-[#98aba0] hover:text-[#e6ece8] cursor-pointer"
                title="Generate new random seed"
                aria-label="Generate new random seed"
              >
                <Shuffle className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>

        {/* Environmental & Ignition Inputs */}
        <div className="mt-4 grid grid-cols-2 gap-3 border-t border-[#1b2822] pt-4 sm:grid-cols-3 lg:grid-cols-6">
          <label className="block space-y-1">
            <span className="text-[11px] text-[#687c71]">Ignition X (0–63)</span>
            <input
              type="number"
              min={0}
              max={63}
              value={config.initialIgnition.x}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  initialIgnition: {
                    ...prev.initialIgnition,
                    x: Math.max(0, Math.min(63, Number(e.target.value) || 0)),
                  },
                }))
              }
              className="w-full border border-[#213029] bg-[#090e0c] px-2 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-[11px] text-[#687c71]">Ignition Y (0–63)</span>
            <input
              type="number"
              min={0}
              max={63}
              value={config.initialIgnition.y}
              onChange={(e) =>
                setConfig((prev) => ({
                  ...prev,
                  initialIgnition: {
                    ...prev.initialIgnition,
                    y: Math.max(0, Math.min(63, Number(e.target.value) || 0)),
                  },
                }))
              }
              className="w-full border border-[#213029] bg-[#090e0c] px-2 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-[11px] text-[#687c71]">
              Wind Speed ({ENV_PARAM_BOUNDS.windSpeedKmh.min}–{ENV_PARAM_BOUNDS.windSpeedKmh.max} km/h)
            </span>
            <input
              type="number"
              min={ENV_PARAM_BOUNDS.windSpeedKmh.min}
              max={ENV_PARAM_BOUNDS.windSpeedKmh.max}
              step={ENV_PARAM_BOUNDS.windSpeedKmh.step}
              value={config.params.windSpeedKmh}
              onChange={(e) => {
                const raw = Number(e.target.value);
                setConfig((prev) => ({
                  ...prev,
                  params: { ...prev.params, windSpeedKmh: Number.isFinite(raw) ? raw : ENV_PARAM_BOUNDS.windSpeedKmh.min },
                }));
              }}
              onBlur={() =>
                setConfig((prev) => ({ ...prev, params: clampEnvironmentalParams(prev.params) }))
              }
              className="w-full border border-[#213029] bg-[#090e0c] px-2 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-[11px] text-[#687c71]">
              Wind From ({ENV_PARAM_BOUNDS.windDirectionDeg.min}–{ENV_PARAM_BOUNDS.windDirectionDeg.max}°)
            </span>
            <input
              type="number"
              min={ENV_PARAM_BOUNDS.windDirectionDeg.min}
              max={ENV_PARAM_BOUNDS.windDirectionDeg.max}
              step={ENV_PARAM_BOUNDS.windDirectionDeg.step}
              value={config.params.windDirectionDeg}
              onChange={(e) => {
                const raw = Number(e.target.value);
                setConfig((prev) => ({
                  ...prev,
                  params: { ...prev.params, windDirectionDeg: Number.isFinite(raw) ? raw : ENV_PARAM_BOUNDS.windDirectionDeg.min },
                }));
              }}
              onBlur={() =>
                setConfig((prev) => ({ ...prev, params: clampEnvironmentalParams(prev.params) }))
              }
              className="w-full border border-[#213029] bg-[#090e0c] px-2 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-[11px] text-[#687c71]">
              Humidity ({ENV_PARAM_BOUNDS.humidityPct.min}–{ENV_PARAM_BOUNDS.humidityPct.max}%)
            </span>
            <input
              type="number"
              min={ENV_PARAM_BOUNDS.humidityPct.min}
              max={ENV_PARAM_BOUNDS.humidityPct.max}
              step={ENV_PARAM_BOUNDS.humidityPct.step}
              value={config.params.humidityPct}
              onChange={(e) => {
                const raw = Number(e.target.value);
                setConfig((prev) => ({
                  ...prev,
                  params: { ...prev.params, humidityPct: Number.isFinite(raw) ? raw : ENV_PARAM_BOUNDS.humidityPct.min },
                }));
              }}
              onBlur={() =>
                setConfig((prev) => ({ ...prev, params: clampEnvironmentalParams(prev.params) }))
              }
              className="w-full border border-[#213029] bg-[#090e0c] px-2 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums"
            />
          </label>
          <label className="block space-y-1">
            <span className="text-[11px] text-[#687c71]">
              Temp ({ENV_PARAM_BOUNDS.temperatureC.min}–{ENV_PARAM_BOUNDS.temperatureC.max} °C)
            </span>
            <input
              type="number"
              min={ENV_PARAM_BOUNDS.temperatureC.min}
              max={ENV_PARAM_BOUNDS.temperatureC.max}
              step={ENV_PARAM_BOUNDS.temperatureC.step}
              value={config.params.temperatureC}
              onChange={(e) => {
                const raw = Number(e.target.value);
                setConfig((prev) => ({
                  ...prev,
                  params: { ...prev.params, temperatureC: Number.isFinite(raw) ? raw : ENV_PARAM_BOUNDS.temperatureC.min },
                }));
              }}
              onBlur={() =>
                setConfig((prev) => ({ ...prev, params: clampEnvironmentalParams(prev.params) }))
              }
              className="w-full border border-[#213029] bg-[#090e0c] px-2 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums"
            />
          </label>
        </div>

        {/* Configurable Agent Roster */}
        <div className="mt-4 border-t border-[#1b2822] pt-4">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#e6ece8]">
              Agent Configuration ({enabledAgentCount} enabled — identical across both runs)
            </span>
            <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-[#687c71]">
              <span>Min target spacing: {config.minTargetSpacing} cells</span>
              <label className="inline-flex items-center gap-1.5">
                <span>Reassign threshold (%):</span>
                <input
                  type="number"
                  min={0}
                  max={100}
                  value={config.reassignmentThresholdPct}
                  onChange={(e) => {
                    const num = Number(e.target.value);
                    const nextVal = Number.isFinite(num)
                      ? Math.max(0, Math.min(100, Math.round(num * 10) / 10))
                      : 20;
                    setConfig((prev) => ({
                      ...prev,
                      reassignmentThresholdPct: nextVal,
                    }));
                  }}
                  className="w-14 border border-[#213029] bg-[#090e0c] px-1.5 py-0.5 font-mono text-[11px] text-[#e6ece8] tabular-nums"
                />
              </label>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] text-left text-xs">
              <thead>
                <tr className="border-b border-[#213029] text-[11px] text-[#687c71]">
                  <th className="py-1.5 pr-3 font-medium">Include</th>
                  <th className="py-1.5 pr-3 font-medium">Unit</th>
                  <th className="py-1.5 pr-3 font-medium">Start (X, Y)</th>
                  <th className="py-1.5 pr-3 font-medium">Speed (cells/step)</th>
                  <th className="py-1.5 pr-3 font-medium">Water Cap</th>
                  <th className="py-1.5 pr-3 font-medium">Range (cells)</th>
                  <th className="py-1.5 pr-3 font-medium">Cooldown (steps)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#16211c]">
                {config.agents.map((ag) => (
                  <tr key={ag.id} className={ag.enabled ? 'text-[#e6ece8]' : 'text-[#52655b]'}>
                    <td className="py-1.5 pr-3">
                      <input
                        type="checkbox"
                        checked={ag.enabled}
                        onChange={(e) => updateAgent(ag.id, { enabled: e.target.checked })}
                        className="accent-[#42b87e] cursor-pointer"
                        aria-label={`Include ${ag.callsign}`}
                      />
                    </td>
                    <td className="py-1.5 pr-3 font-medium">
                      {ag.callsign} <span className="font-mono text-[10px] text-[#687c71]">({ag.id})</span>
                    </td>
                    <td className="py-1.5 pr-3 font-mono tabular-nums text-[11px]">
                      ({ag.startPosition.x}, {ag.startPosition.y})
                    </td>
                    <td className="py-1.5 pr-3">
                      <input
                        type="number"
                        min={1}
                        max={25}
                        value={ag.movementSpeed}
                        disabled={!ag.enabled}
                        onChange={(e) =>
                          updateAgent(ag.id, { movementSpeed: Math.max(1, Number(e.target.value) || 1) })
                        }
                        className="w-16 border border-[#213029] bg-[#090e0c] px-1.5 py-0.5 font-mono text-xs tabular-nums disabled:opacity-40"
                      />
                    </td>
                    <td className="py-1.5 pr-3">
                      <input
                        type="number"
                        min={0}
                        max={400}
                        value={ag.waterCapacity}
                        disabled={!ag.enabled}
                        onChange={(e) =>
                          updateAgent(ag.id, { waterCapacity: Math.max(0, Number(e.target.value) || 0) })
                        }
                        className="w-20 border border-[#213029] bg-[#090e0c] px-1.5 py-0.5 font-mono text-xs tabular-nums disabled:opacity-40"
                      />
                    </td>
                    <td className="py-1.5 pr-3">
                      <input
                        type="number"
                        min={1}
                        max={8}
                        step={0.1}
                        value={ag.operationalRange}
                        disabled={!ag.enabled}
                        onChange={(e) =>
                          updateAgent(ag.id, { operationalRange: Math.max(1, Number(e.target.value) || 1) })
                        }
                        className="w-16 border border-[#213029] bg-[#090e0c] px-1.5 py-0.5 font-mono text-xs tabular-nums disabled:opacity-40"
                      />
                    </td>
                    <td className="py-1.5 pr-3">
                      <input
                        type="number"
                        min={0}
                        max={6}
                        value={ag.cooldownDuration}
                        disabled={!ag.enabled}
                        onChange={(e) =>
                          updateAgent(ag.id, { cooldownDuration: Math.max(0, Number(e.target.value) || 0) })
                        }
                        className="w-16 border border-[#213029] bg-[#090e0c] px-1.5 py-0.5 font-mono text-xs tabular-nums disabled:opacity-40"
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Active Evaluation View: Multi-Seed or Single-Seed */}
      {evalMode === 'multi' ? (
        <MultiSeedEvaluationPanel
          progress={multiSeedProgress}
          onCancelBatch={handleCancelMultiSeedBatch}
          batches={multiSeedBatches}
          selectedBatch={selectedMultiSeedBatch}
          loadingHistory={loadingHistory}
          onSelectBatch={setSelectedMultiSeedId}
          onDeleteBatch={handleDeleteMultiSeedBatch}
          onClearBatches={handleClearMultiSeedBatches}
        />
      ) : (
        <>
          {/* Active Experiment Evaluation Results */}
          {!selectedExperiment ? (
        <section className="border border-[#213029] bg-[#0f1613] p-10 text-center">
          <FlaskConical className="mx-auto mb-3 h-7 w-7 text-[#42b87e]/60" />
          <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
            {loadingHistory ? 'Loading experiment history...' : 'No controlled experiments recorded yet'}
          </h3>
          <p className="mx-auto mt-1 max-w-md text-xs text-[#687c71]">
            Configure your scenario parameters above and click Run Controlled Experiment to generate
            real Baseline vs. Optimised comparison metrics and charts.
          </p>
        </section>
      ) : (
        <>
          {/* Summary Banner */}
          <section className={`border p-5 ${verdictColor(selectedExperiment.comparison.overallVerdict)}`}>
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
                  <span className="font-semibold text-[#e6ece8]">{selectedExperiment.config.name}</span>
                  <span className="text-[#687c71]">· {selectedExperiment.id}</span>
                  <span className="text-[#687c71]">· Seed {selectedExperiment.config.seed}</span>
                  <span className="text-[#687c71]">
                    · {PRESET_META[selectedExperiment.config.presetId].name}
                  </span>
                  <span className="text-[#687c71]">
                    · Ign ({selectedExperiment.config.initialIgnition.x}, {selectedExperiment.config.initialIgnition.y})
                  </span>
                </div>
                <p className="text-sm font-medium">{selectedExperiment.comparison.verdictExplanation}</p>
                <div className="flex flex-wrap items-center gap-4 text-[11px] text-[#98aba0]">
                  <span className="inline-flex items-center gap-1">
                    <CheckCircle2 className="h-3.5 w-3.5 text-[#42b87e]" />
                    Controlled conditions verified:{' '}
                    {selectedExperiment.comparison.controlledConditionsVerified ? 'YES' : 'NO'}
                  </span>
                  <span>
                    Duration: {selectedExperiment.config.durationSteps} steps (
                    {selectedExperiment.config.durationSteps * 10} min)
                  </span>
                  <span>Origin: Synthetic Controlled Simulation</span>
                  <span>Compute: {selectedExperiment.runtimeMs} ms</span>
                </div>
              </div>

              <div className="flex shrink-0 items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleExportCsv(selectedExperiment)}
                  className="inline-flex items-center gap-1.5 border border-[#2e4238] bg-[#0b110f] px-3 py-1.5 text-xs font-medium text-[#e6ece8] hover:border-[#42b87e] cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export CSV
                </button>
                <button
                  type="button"
                  onClick={() => handleExportJson(selectedExperiment)}
                  className="inline-flex items-center gap-1.5 border border-[#2e4238] bg-[#0b110f] px-3 py-1.5 text-xs font-medium text-[#e6ece8] hover:border-[#42b87e] cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export JSON
                </button>
              </div>
            </div>
          </section>

          {/* 4-Chart Comparison Grid */}
          <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="border border-[#213029] bg-[#0f1613] p-5">
              <h3 className="mb-3 font-display text-sm font-semibold text-[#e6ece8]">
                Burned-Area Comparison (ha)
              </h3>
              <DualSeriesComparisonChart
                baseline={selectedExperiment.baseline}
                optimized={selectedExperiment.optimized}
                metric="burnedArea"
              />
            </div>

            <div className="border border-[#213029] bg-[#0f1613] p-5">
              <h3 className="mb-3 font-display text-sm font-semibold text-[#e6ece8]">
                Water / Resource Consumption (units)
              </h3>
              <DualSeriesComparisonChart
                baseline={selectedExperiment.baseline}
                optimized={selectedExperiment.optimized}
                metric="waterConsumed"
              />
            </div>

            <div className="border border-[#213029] bg-[#0f1613] p-5">
              <BarComparisonMetric
                title="Time to Active-Fire Containment (0 burning cells)"
                unit="min"
                baselineValue={selectedExperiment.baseline.metrics.timeToContainmentMin}
                optimizedValue={selectedExperiment.optimized.metrics.timeToContainmentMin}
                maxHint={selectedExperiment.config.durationSteps * 10}
                nullLabel="Not contained within window"
              />
            </div>

            <div className="border border-[#213029] bg-[#0f1613] p-5">
              <BarComparisonMetric
                title="Total Travel Distance"
                unit="km"
                baselineValue={selectedExperiment.baseline.metrics.totalTravelDistanceKm}
                optimizedValue={selectedExperiment.optimized.metrics.totalTravelDistanceKm}
              />
            </div>
          </section>

          {/* Side-by-Side 8-Metric Comparison Table */}
          <section className="border border-[#213029] bg-[#0f1613] p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
                Quantitative Comparison Metrics
              </h3>
              <span className="text-[11px] text-[#687c71]">
                Relative improvement is positive when Optimised outperforms Baseline (N/A if denominator is 0 or uncontained).
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] text-left text-xs">
                <thead>
                  <tr className="border-b border-[#213029] text-[11px] text-[#687c71]">
                    <th className="py-2 pr-4 font-medium">Metric</th>
                    <th className="py-2 pr-4 font-medium">Baseline (Nearest)</th>
                    <th className="py-2 pr-4 font-medium">Optimised (Hungarian)</th>
                    <th className="py-2 pr-4 font-medium">Delta (Opt − Base)</th>
                    <th className="py-2 pr-4 font-medium">Rel. Improvement</th>
                    <th className="py-2 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#16211c]">
                  {selectedExperiment.comparison.comparisons.map((row) => (
                    <tr key={row.key} className="text-[#e6ece8]">
                      <td className="py-2.5 pr-4 font-medium">{row.label}</td>
                      <td className="py-2.5 pr-4 font-mono tabular-nums text-[#e59834]">
                        {row.baselineValue !== null ? `${row.baselineValue} ${row.unit}` : 'N/A'}
                      </td>
                      <td className="py-2.5 pr-4 font-mono tabular-nums text-[#42b87e]">
                        {row.optimizedValue !== null ? `${row.optimizedValue} ${row.unit}` : 'N/A'}
                      </td>
                      <td className="py-2.5 pr-4 font-mono tabular-nums text-[#98aba0]">
                        {row.delta !== null
                          ? `${row.delta > 0 ? '+' : ''}${row.delta} ${row.unit}`
                          : 'N/A'}
                      </td>
                      <td className="py-2.5 pr-4 font-mono tabular-nums">
                        {row.relativeImprovementPct !== null
                          ? `${row.relativeImprovementPct > 0 ? '+' : ''}${row.relativeImprovementPct}%`
                          : 'N/A'}
                      </td>
                      <td className="py-2.5 font-mono text-[11px] capitalize">
                        <span
                          className={
                            row.interpretation === 'improved'
                              ? 'text-[#42b87e]'
                              : row.interpretation === 'worsened'
                                ? 'text-[#ef6a56]'
                                : 'text-[#687c71]'
                          }
                        >
                          {row.interpretation.replace('_', ' ')}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {/* Experiment History */}
      <section className="border border-[#213029] bg-[#0f1613] p-5">
        <div className="mb-3 flex items-center justify-between gap-2">
          <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
            Previous Experiment Results ({experiments.length})
          </h3>
          {experiments.length > 0 && (
            <button
              type="button"
              onClick={handleClearAll}
              className="text-xs text-[#98aba0] hover:text-[#ef6a56] cursor-pointer"
            >
              Clear All
            </button>
          )}
        </div>

        {experiments.length === 0 ? (
          <p className="text-xs text-[#687c71]">
            Saved controlled experiment runs will appear here for reload and export.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[700px] text-left text-xs">
              <thead>
                <tr className="border-b border-[#213029] text-[11px] text-[#687c71]">
                  <th className="py-2 pr-3 font-medium">Scenario</th>
                  <th className="py-2 pr-3 font-medium">Preset / Seed</th>
                  <th className="py-2 pr-3 font-medium">Burned (Base → Opt)</th>
                  <th className="py-2 pr-3 font-medium">Water (Base → Opt)</th>
                  <th className="py-2 pr-3 font-medium">Verdict</th>
                  <th className="py-2 text-right font-medium">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#16211c]">
                {experiments.map((exp) => {
                  const active = selectedExperiment?.id === exp.id;
                  return (
                    <tr
                      key={exp.id}
                      className={active ? 'bg-[#15201b]' : 'hover:bg-[#111a16]'}
                    >
                      <td className="py-2 pr-3">
                        <button
                          type="button"
                          onClick={() => setSelectedId(exp.id)}
                          className="text-left font-medium text-[#e6ece8] hover:text-[#42b87e] cursor-pointer"
                        >
                          {exp.config.name}
                        </button>
                        <div className="font-mono text-[10px] text-[#687c71]">
                          {exp.id} · {new Date(exp.createdAt).toLocaleTimeString()}
                        </div>
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px] text-[#98aba0] tabular-nums">
                        {PRESET_META[exp.config.presetId].name} · {exp.config.seed}
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px] tabular-nums">
                        <span className="text-[#e59834]">{exp.baseline.metrics.totalBurnedAreaHa}</span>
                        {' → '}
                        <span className="text-[#42b87e]">{exp.optimized.metrics.totalBurnedAreaHa}</span> ha
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px] tabular-nums">
                        <span className="text-[#e59834]">{exp.baseline.metrics.totalWaterConsumed}</span>
                        {' → '}
                        <span className="text-[#42b87e]">{exp.optimized.metrics.totalWaterConsumed}</span> u
                      </td>
                      <td className="py-2 pr-3 font-mono text-[11px] capitalize text-[#98aba0]">
                        {exp.comparison.overallVerdict.replace('_', ' ')}
                      </td>
                      <td className="py-2 text-right">
                        <div className="inline-flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => handleExportCsv(exp)}
                            className="text-[#98aba0] hover:text-[#e6ece8] cursor-pointer"
                            title="Export CSV"
                          >
                            CSV
                          </button>
                          <button
                            type="button"
                            onClick={() => handleExportJson(exp)}
                            className="text-[#98aba0] hover:text-[#e6ece8] cursor-pointer"
                            title="Export JSON"
                          >
                            JSON
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDeleteExperiment(exp.id)}
                            className="text-[#687c71] hover:text-[#ef6a56] cursor-pointer"
                            title="Delete experiment"
                            aria-label={`Delete ${exp.id}`}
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
        </>
      )}

      {/* Scientific Transparency & Methodology */}
      <section className="border border-[#213029] bg-[#0c1210] p-5">
        <div className="mb-3 flex items-center gap-2">
          <Info className="h-4 w-4 text-[#f2b154]" />
          <h3 className="font-display text-sm font-semibold text-[#e6ece8]">
            {OPTIMIZATION_METHODOLOGY_SPEC.title}
          </h3>
        </div>
        <p className="mb-4 text-xs text-[#98aba0]">
          All metrics on this page come exclusively from simulated controlled runs of the 64 × 64
          cellular automaton and agent engine. They are not real-world wildfire observations, and
          no improvements are claimed beyond the exact measured output of each experiment.
        </p>

        <div className="grid grid-cols-1 gap-4 text-xs lg:grid-cols-2">
          <div className="space-y-3 border border-[#1d2b24] bg-[#0f1613] p-4">
            <div>
              <h4 className="font-medium text-[#e6ece8]">Optimisation Objective</h4>
              <p className="mt-1 font-mono text-[11px] leading-relaxed text-[#98aba0]">
                {OPTIMIZATION_METHODOLOGY_SPEC.objectiveFunction}
              </p>
            </div>
            <div>
              <h4 className="font-medium text-[#e6ece8]">Baseline Methodology</h4>
              <p className="mt-1 text-[#98aba0]">
                {OPTIMIZATION_METHODOLOGY_SPEC.baselineMethodology}
              </p>
            </div>
            <div>
              <h4 className="font-medium text-[#e6ece8]">Controlled Evaluation Protocol</h4>
              <p className="mt-1 text-[#98aba0]">
                {OPTIMIZATION_METHODOLOGY_SPEC.evaluationMethodology}
              </p>
            </div>
          </div>

          <div className="space-y-3 border border-[#1d2b24] bg-[#0f1613] p-4">
            <div>
              <h4 className="font-medium text-[#e6ece8]">Constraints</h4>
              <ul className="mt-1 list-disc space-y-1 pl-4 text-[#98aba0]">
                {OPTIMIZATION_METHODOLOGY_SPEC.constraints.map((c, idx) => (
                  <li key={idx}>{c}</li>
                ))}
              </ul>
            </div>
            <div>
              <h4 className="font-medium text-[#e6ece8]">Assumptions</h4>
              <ul className="mt-1 list-disc space-y-1 pl-4 text-[#98aba0]">
                {OPTIMIZATION_METHODOLOGY_SPEC.assumptions.map((a, idx) => (
                  <li key={idx}>{a}</li>
                ))}
              </ul>
            </div>
            <div>
              <h4 className="font-medium text-[#e6ece8]">Limitations</h4>
              <ul className="mt-1 list-disc space-y-1 pl-4 text-[#98aba0]">
                {OPTIMIZATION_METHODOLOGY_SPEC.limitations.map((l, idx) => (
                  <li key={idx}>{l}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
