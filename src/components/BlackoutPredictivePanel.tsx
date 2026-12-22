import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Crosshair,
  Info,
  Layers,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { firelineApi } from '../lib/api.ts';
import type {
  BlackoutCatalogScenarioItem,
  BlackoutIntelligenceCatalogResponse,
  BlackoutIntelligenceCellResponse,
  BlackoutIntelligenceCheckpointResponse,
  ForecastHorizonMinutes,
} from '../blackout/b34ViewTypes.ts';
import {
  BlackoutGridCanvas,
  type BlackoutGridLayer,
  type BlackoutSelectedCell,
} from './BlackoutGridCanvas.tsx';

export interface BlackoutPredictivePanelProps {
  /** Optional preloaded catalog response (primarily for deterministic testing / SSR). */
  initialCatalog?: BlackoutIntelligenceCatalogResponse | null;
  /** Optional preloaded checkpoint response (primarily for deterministic testing / SSR). */
  initialCheckpoint?: BlackoutIntelligenceCheckpointResponse | null;
  /** Optional preloaded cell detail response (primarily for deterministic testing / SSR). */
  initialCellDetail?: BlackoutIntelligenceCellResponse | null;
  /** Optional initial catalog error message (primarily for deterministic testing / SSR). */
  initialError?: string | null;
}

type AnalysisStageTab = 'b3_current' | 'b4_forecast';
type B3LayerChoice =
  | 'b3_burning'
  | 'b3_affected'
  | 'b3_previously_affected'
  | 'state_classification'
  | 'observation_status'
  | 'b3_uncertainty';
type B4MetricChoice = 'new_affected' | 'cumulative_affected' | 'active_burning' | 'uncertainty';

const B3_LAYER_OPTIONS: ReadonlyArray<{ id: B3LayerChoice; label: string }> = [
  { id: 'b3_burning', label: 'Active Burning' },
  { id: 'b3_affected', label: 'Cumulative Affected' },
  { id: 'b3_previously_affected', label: 'Previously Affected' },
  { id: 'state_classification', label: 'State Classification' },
  { id: 'observation_status', label: 'Observation Status' },
  { id: 'b3_uncertainty', label: 'Uncertainty' },
];

const B4_METRIC_OPTIONS: ReadonlyArray<{ id: B4MetricChoice; label: string }> = [
  { id: 'new_affected', label: 'Newly Affected' },
  { id: 'cumulative_affected', label: 'Cumulative Affected' },
  { id: 'active_burning', label: 'Est. Active Burning' },
  { id: 'uncertainty', label: 'Forecast Uncertainty' },
];

export const MAX_FRONTEND_CHECKPOINT_CACHE = 12;
export const MAX_FRONTEND_CELL_CACHE = 64;

export function getBoundedCacheEntry<T>(cache: Map<string, T>, key: string): T | undefined {
  if (!cache.has(key)) return undefined;
  const val = cache.get(key)!;
  // Refresh LRU recency order
  cache.delete(key);
  cache.set(key, val);
  return val;
}

export function setBoundedCacheEntry<T>(
  cache: Map<string, T>,
  key: string,
  value: T,
  maxEntries: number
): void {
  if (cache.has(key)) {
    cache.delete(key);
  }
  cache.set(key, value);
  while (cache.size > maxEntries) {
    const oldestKey = cache.keys().next().value;
    if (oldestKey === undefined) break;
    cache.delete(oldestKey);
  }
}

export function resolveScopedCheckpoint(
  checkpoint: BlackoutIntelligenceCheckpointResponse | null,
  selectedScenarioId: string | null,
  selectedCutoffStep: number | null
): BlackoutIntelligenceCheckpointResponse | null {
  if (!checkpoint || !selectedScenarioId || selectedCutoffStep === null) return null;
  if (
    checkpoint.scenarioId !== selectedScenarioId ||
    checkpoint.cutoffStep !== selectedCutoffStep
  ) {
    return null;
  }
  return checkpoint;
}

export function resolveScopedCellDetail(
  cellDetail: BlackoutIntelligenceCellResponse | null,
  selectedScenarioId: string | null,
  selectedCutoffStep: number | null
): BlackoutIntelligenceCellResponse | null {
  if (!cellDetail || !selectedScenarioId || selectedCutoffStep === null) return null;
  if (
    cellDetail.scenarioId !== selectedScenarioId ||
    cellDetail.cutoffStep !== selectedCutoffStep
  ) {
    return null;
  }
  return cellDetail;
}

export function resolveActiveCanvasLayer(
  stageTab: AnalysisStageTab,
  b3Layer: B3LayerChoice,
  b4Metric: B4MetricChoice,
  horizon: ForecastHorizonMinutes
): BlackoutGridLayer {
  if (stageTab === 'b3_current') {
    return b3Layer;
  }
  switch (b4Metric) {
    case 'new_affected':
      return horizon === 30 ? 'b4_new_30m' : 'b4_new_60m';
    case 'cumulative_affected':
      return horizon === 30 ? 'b4_affected_30m' : 'b4_affected_60m';
    case 'active_burning':
      return horizon === 30 ? 'b4_burning_30m' : 'b4_burning_60m';
    case 'uncertainty':
      return horizon === 30 ? 'b4_uncertainty_30m' : 'b4_uncertainty_60m';
  }
}

function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return 'Unavailable';
  return `${(v * 100).toFixed(digits)}%`;
}

function fmtNum(v: number | null | undefined, digits = 2, unit = ''): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return 'Unavailable';
  return unit ? `${v.toFixed(digits)} ${unit}` : v.toFixed(digits);
}

function formatStateLabel(state: string): string {
  switch (state) {
    case 'active_burning':
      return 'Active Burning';
    case 'previously_affected':
      return 'Previously Affected';
    case 'unaffected':
      return 'Unaffected';
    case 'unknown_insufficient_evidence':
      return 'Unknown / Insufficient Evidence';
    default:
      return state.replace(/_/g, ' ');
  }
}

function formatReasonLabel(reason: string): string {
  return reason.replace(/_/g, ' ');
}

function formatScenarioRole(scenario: BlackoutCatalogScenarioItem): string {
  if (scenario.isCalibrationScenario) {
    return 'Calibration (CAL01)';
  }
  return 'Blind Evaluation (No Ground Truth)';
}

function defaultCheckpointForScenario(scenario: BlackoutCatalogScenarioItem | null): number | null {
  if (!scenario || scenario.checkpoints.length === 0) return null;
  // Choose middle checkpoint (e.g. step 42) when available so fire dynamics are immediately visible
  const midIdx = Math.floor(scenario.checkpoints.length / 2);
  return scenario.checkpoints[midIdx]?.cutoffStep ?? scenario.checkpoints[0].cutoffStep;
}

export function BlackoutPredictivePanel({
  initialCatalog = null,
  initialCheckpoint = null,
  initialCellDetail = null,
  initialError = null,
}: BlackoutPredictivePanelProps) {
  // Catalog state
  const [catalog, setCatalog] = useState<BlackoutIntelligenceCatalogResponse | null>(initialCatalog);
  const [catalogLoading, setCatalogLoading] = useState<boolean>(!initialCatalog && !initialError);
  const [catalogError, setCatalogError] = useState<string | null>(initialError);
  const [catalogElapsedSec, setCatalogElapsedSec] = useState<number>(0);

  // Selected scenario & checkpoint
  const [selectedScenarioId, setSelectedScenarioId] = useState<string | null>(() => {
    if (initialCheckpoint) return initialCheckpoint.scenarioId;
    if (initialCatalog && initialCatalog.scenarios.length > 0) {
      return initialCatalog.scenarios[0].scenarioId;
    }
    return null;
  });
  const [selectedCutoffStep, setSelectedCutoffStep] = useState<number | null>(() => {
    if (initialCheckpoint) return initialCheckpoint.cutoffStep;
    if (initialCatalog && initialCatalog.scenarios.length > 0) {
      return defaultCheckpointForScenario(initialCatalog.scenarios[0]);
    }
    return null;
  });

  // Checkpoint bundle state & client-side session cache (prevents redundant network requests)
  const checkpointCacheRef = useRef<Map<string, BlackoutIntelligenceCheckpointResponse>>(
    new Map(
      initialCheckpoint
        ? [[`${initialCheckpoint.scenarioId}::${initialCheckpoint.cutoffStep}`, initialCheckpoint]]
        : []
    )
  );
  const checkpointReqSeqRef = useRef<number>(0);
  const [checkpoint, setCheckpoint] = useState<BlackoutIntelligenceCheckpointResponse | null>(
    initialCheckpoint
  );
  const [checkpointLoading, setCheckpointLoading] = useState<boolean>(false);
  const [checkpointError, setCheckpointError] = useState<string | null>(null);

  // Layer & overlay controls (clearly separated B3 Current vs B4 Spread Forecast)
  const [stageTab, setStageTab] = useState<AnalysisStageTab>('b3_current');
  const [b3Layer, setB3Layer] = useState<B3LayerChoice>('b3_burning');
  const [b4Metric, setB4Metric] = useState<B4MetricChoice>('new_affected');
  const [forecastHorizon, setForecastHorizon] = useState<ForecastHorizonMinutes>(60);
  const [showB3Perimeter, setShowB3Perimeter] = useState<boolean>(true);
  const [showB4Perimeter30m, setShowB4Perimeter30m] = useState<boolean>(true);
  const [showB4Perimeter60m, setShowB4Perimeter60m] = useState<boolean>(true);
  const [showWind, setShowWind] = useState<boolean>(true);
  const [showGridLines, setShowGridLines] = useState<boolean>(true);

  // Interactive cell inspection state & cache (never refetches checkpoint on cell click)
  const cellCacheRef = useRef<Map<string, BlackoutIntelligenceCellResponse>>(
    new Map(
      initialCellDetail
        ? [
            [
              `${initialCellDetail.scenarioId}::${initialCellDetail.cutoffStep}::${initialCellDetail.coordinate.x}::${initialCellDetail.coordinate.y}`,
              initialCellDetail,
            ],
          ]
        : []
    )
  );
  const cellReqSeqRef = useRef<number>(0);
  const [selectedCell, setSelectedCell] = useState<BlackoutSelectedCell | null>(() =>
    initialCellDetail
      ? {
          x: initialCellDetail.coordinate.x,
          y: initialCellDetail.coordinate.y,
          index: initialCellDetail.coordinate.index,
        }
      : null
  );
  const [cellDetail, setCellDetail] = useState<BlackoutIntelligenceCellResponse | null>(
    initialCellDetail
  );
  const [cellLoading, setCellLoading] = useState<boolean>(false);
  const [cellError, setCellError] = useState<string | null>(null);

  // Elapsed timer during cold worker initialization (~20-25s on first catalog request)
  useEffect(() => {
    if (!catalogLoading) {
      setCatalogElapsedSec(0);
      return;
    }
    const started = Date.now();
    const timer = window.setInterval(() => {
      setCatalogElapsedSec(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [catalogLoading]);

  const loadCatalog = useCallback(async () => {
    setCatalogLoading(true);
    setCatalogError(null);
    try {
      const res = await firelineApi.getBlackoutIntelligenceCatalog();
      setCatalog(res);
      if (res.scenarios.length > 0) {
        const firstScenario =
          res.scenarios.find((s) => s.scenarioId === 'CAL01') ?? res.scenarios[0];
        setSelectedScenarioId((prev) =>
          prev && res.scenarios.some((s) => s.scenarioId === prev)
            ? prev
            : firstScenario.scenarioId
        );
        setSelectedCutoffStep((prev) => {
          const targetSc =
            (selectedScenarioId &&
              res.scenarios.find((s) => s.scenarioId === selectedScenarioId)) ||
            firstScenario;
          if (
            prev !== null &&
            targetSc.checkpoints.some((cp) => cp.cutoffStep === prev)
          ) {
            return prev;
          }
          return defaultCheckpointForScenario(targetSc);
        });
      }
    } catch (err) {
      setCatalogError(
        err instanceof Error
          ? err.message
          : 'Failed to load THE BLACKOUT intelligence catalog.'
      );
    } finally {
      setCatalogLoading(false);
    }
  }, [selectedScenarioId]);

  // Initial catalog load on mount (skipped if preloaded via props)
  useEffect(() => {
    if (initialCatalog || initialError) return;
    void loadCatalog();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const selectedScenario = useMemo<BlackoutCatalogScenarioItem | null>(() => {
    if (!catalog || !selectedScenarioId) return null;
    return catalog.scenarios.find((s) => s.scenarioId === selectedScenarioId) ?? null;
  }, [catalog, selectedScenarioId]);

  const loadCheckpoint = useCallback(
    async (scenarioId: string, cutoffStep: number, forceRefresh = false) => {
      // Always advance sequence BEFORE cache check so any earlier slow fetch cannot overwrite a cached hit
      const seq = ++checkpointReqSeqRef.current;
      const key = `${scenarioId}::${cutoffStep}`;
      const cached = getBoundedCacheEntry(checkpointCacheRef.current, key);
      if (cached && !forceRefresh) {
        setCheckpoint(cached);
        setCheckpointError(null);
        setCheckpointLoading(false);
        return;
      }

      setCheckpointLoading(true);
      setCheckpointError(null);

      try {
        const res = await firelineApi.getBlackoutCheckpointView(scenarioId, cutoffStep);
        setBoundedCacheEntry(
          checkpointCacheRef.current,
          key,
          res,
          MAX_FRONTEND_CHECKPOINT_CACHE
        );
        if (checkpointReqSeqRef.current === seq) {
          setCheckpoint(res);
        }
      } catch (err) {
        if (checkpointReqSeqRef.current === seq) {
          setCheckpointError(
            err instanceof Error
              ? err.message
              : `Failed to load checkpoint (${scenarioId}, step ${cutoffStep}).`
          );
        }
      } finally {
        if (checkpointReqSeqRef.current === seq) {
          setCheckpointLoading(false);
        }
      }
    },
    []
  );

  // Load checkpoint whenever scenario or cutoff changes
  useEffect(() => {
    if (!catalog || !selectedScenarioId || selectedCutoffStep === null) return;
    void loadCheckpoint(selectedScenarioId, selectedCutoffStep);
  }, [catalog, selectedScenarioId, selectedCutoffStep, loadCheckpoint]);

  const handleSelectScenario = (scenarioId: string) => {
    if (scenarioId === selectedScenarioId) return;
    const sc = catalog?.scenarios.find((s) => s.scenarioId === scenarioId) ?? null;
    // Invalidate any in-flight cell query from the previous scenario
    cellReqSeqRef.current += 1;
    setSelectedScenarioId(scenarioId);
    setSelectedCutoffStep(defaultCheckpointForScenario(sc));
    setSelectedCell(null);
    setCellDetail(null);
    setCellLoading(false);
    setCellError(null);
  };

  const handleSelectCheckpoint = (cutoffStep: number) => {
    if (cutoffStep === selectedCutoffStep) return;
    // Invalidate any in-flight cell query from the previous checkpoint
    cellReqSeqRef.current += 1;
    setSelectedCutoffStep(cutoffStep);
    setSelectedCell(null);
    setCellDetail(null);
    setCellLoading(false);
    setCellError(null);
  };

  const fetchCellDetail = useCallback(
    async (
      scenarioId: string,
      cutoffStep: number,
      cell: BlackoutSelectedCell,
      forceRefresh = false
    ) => {
      // Always advance sequence BEFORE cache check so an earlier slow fetch cannot overwrite a cached hit
      const seq = ++cellReqSeqRef.current;
      const key = `${scenarioId}::${cutoffStep}::${cell.x}::${cell.y}`;
      const cached = getBoundedCacheEntry(cellCacheRef.current, key);
      if (cached && !forceRefresh) {
        setCellDetail(cached);
        setCellError(null);
        setCellLoading(false);
        return;
      }

      setCellLoading(true);
      setCellError(null);
      try {
        const res = await firelineApi.getBlackoutCellDetail(
          scenarioId,
          cutoffStep,
          cell.x,
          cell.y
        );
        setBoundedCacheEntry(cellCacheRef.current, key, res, MAX_FRONTEND_CELL_CACHE);
        if (cellReqSeqRef.current === seq) {
          setCellDetail(res);
        }
      } catch (err) {
        if (cellReqSeqRef.current === seq) {
          setCellError(
            err instanceof Error
              ? err.message
              : `Failed to inspect cell (${cell.x}, ${cell.y}).`
          );
        }
      } finally {
        if (cellReqSeqRef.current === seq) {
          setCellLoading(false);
        }
      }
    },
    []
  );

  const handleCellSelect = useCallback(
    (cell: BlackoutSelectedCell) => {
      if (!selectedScenarioId || selectedCutoffStep === null) return;
      setSelectedCell(cell);
      void fetchCellDetail(selectedScenarioId, selectedCutoffStep, cell);
    },
    [selectedScenarioId, selectedCutoffStep, fetchCellDetail]
  );

  const activeCanvasLayer = useMemo(
    () => resolveActiveCanvasLayer(stageTab, b3Layer, b4Metric, forecastHorizon),
    [stageTab, b3Layer, b4Metric, forecastHorizon]
  );

  const perimeterOverlayOptions = useMemo(
    () => ({
      b3Current: showB3Perimeter,
      b4Predicted30m: showB4Perimeter30m,
      b4Predicted60m: showB4Perimeter60m,
    }),
    [showB3Perimeter, showB4Perimeter30m, showB4Perimeter60m]
  );

  // Strictly scope displayed checkpoint & cell detail to active selection so switching scenarios
  // can never transiently or asynchronously display stale cross-scenario data
  const visibleCheckpoint = useMemo(
    () => resolveScopedCheckpoint(checkpoint, selectedScenarioId, selectedCutoffStep),
    [checkpoint, selectedScenarioId, selectedCutoffStep]
  );
  const visibleCellDetail = useMemo(
    () => resolveScopedCellDetail(cellDetail, selectedScenarioId, selectedCutoffStep),
    [cellDetail, selectedScenarioId, selectedCutoffStep]
  );

  // ---------------------------------------------------------------------------
  // Loading / Error / Empty Catalog States
  // ---------------------------------------------------------------------------

  if (catalogLoading) {
    return (
      <div className="space-y-5" aria-busy="true" aria-live="polite">
        <div className="cmd-panel rounded-sm p-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-base font-semibold tracking-tight text-[#eef2f6]">
                Initializing BLACKOUT B3/B4 Intelligence Engine
              </h2>
              <p className="mt-1 max-w-3xl text-xs leading-relaxed text-[#9aa8b8]">
                The background worker thread is loading THE BLACKOUT local sensor datasets and
                calibrating the Stage B3 hidden-state reconstruction and Stage B4 spread forecast
                models exclusively on CAL01. First-time initialization typically takes ~20–25
                seconds; subsequent scenario and checkpoint switches are cached and sub-second.
              </p>
            </div>
            <div className="font-mono text-xs text-[#fb923c] tabular-nums">
              Elapsed {catalogElapsedSec}s
            </div>
          </div>

          <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-3">
            <div className="h-20 animate-pulse rounded-sm border border-[#1e2734] bg-[#0b0e13]" />
            <div className="h-20 animate-pulse rounded-sm border border-[#1e2734] bg-[#0b0e13]" />
            <div className="h-20 animate-pulse rounded-sm border border-[#1e2734] bg-[#0b0e13]" />
          </div>
          <div className="mt-4 h-72 animate-pulse rounded-sm border border-[#1e2734] bg-[#0b0e13]" />
        </div>
      </div>
    );
  }

  if (catalogError) {
    return (
      <div className="rounded-sm border border-[#dc2626]/45 bg-[#180d0e] p-6">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#f87171]" />
          <div className="flex-1">
            <h2 className="font-display text-base font-semibold text-[#eef2f6]">
              BLACKOUT Intelligence Unavailable
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-[#fca5a5]">{catalogError}</p>
            <p className="mt-2 text-[11px] text-[#9aa8b8]">
              The existing FIRELINE Risk Map, Dataset, and Random Forest tabs remain unaffected.
            </p>
            <button
              type="button"
              onClick={() => void loadCatalog()}
              className="mt-4 inline-flex items-center gap-1.5 rounded-sm border border-[#323f52] bg-[#161c26] px-3 py-1.5 text-xs font-medium text-[#eef2f6] transition-colors hover:border-[#f97316]/60 hover:bg-[#1e2633] cursor-pointer"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry Catalog Load
            </button>
          </div>
        </div>
      </div>
    );
  }

  if (!catalog || catalog.scenarios.length === 0) {
    return (
      <div className="cmd-panel rounded-sm p-6 text-xs text-[#9aa8b8]">
        <h2 className="font-display text-base font-semibold text-[#eef2f6]">No BLACKOUT Scenarios Available</h2>
        <p className="mt-1">
          The BLACKOUT intelligence catalog returned no scenarios. Verify that the local dataset
          files are present and retry.
        </p>
        <button
          type="button"
          onClick={() => void loadCatalog()}
          className="mt-3 inline-flex items-center gap-1.5 rounded-sm border border-[#323f52] bg-[#161c26] px-3 py-1.5 text-xs font-medium text-[#eef2f6] transition-colors hover:border-[#f97316]/60 hover:bg-[#1e2633] cursor-pointer"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Reload Catalog
        </button>
      </div>
    );
  }

  const activeB4PerimeterCount =
    visibleCheckpoint && forecastHorizon === 30
      ? visibleCheckpoint.b4.visualization.predictedPerimeter30m.predictedAffectedCellCount
      : visibleCheckpoint
        ? visibleCheckpoint.b4.visualization.predictedPerimeter60m.predictedAffectedCellCount
        : 0;

  const activeB4PerimeterEdgeCount =
    visibleCheckpoint && forecastHorizon === 30
      ? visibleCheckpoint.b4.visualization.predictedPerimeter30m.predictedAffectedPerimeterIndices.length
      : visibleCheckpoint
        ? visibleCheckpoint.b4.visualization.predictedPerimeter60m.predictedAffectedPerimeterIndices.length
        : 0;

  return (
    <div className="space-y-5">
      {/* Honest BLACKOUT Scope & Blind Isolation Banner */}
      <div
        className={`flex flex-wrap items-start justify-between gap-3 rounded-sm border px-4 py-3 text-xs ${
          selectedScenario?.isBlindScenario
            ? 'border-[#e59834]/35 bg-[#17120a] text-[#f2d092]'
            : 'border-[#28a366]/35 bg-[#0c1612] text-[#c3e9d6]'
        }`}
      >
        <div className="flex max-w-4xl items-start gap-2.5">
          {selectedScenario?.isBlindScenario ? (
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#f2b154]" />
          ) : (
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-[#3ec481]" />
          )}
          <div>
            <div
              className={`font-semibold tracking-tight ${
                selectedScenario?.isBlindScenario ? 'text-[#f2b154]' : 'text-[#3ec481]'
              }`}
            >
              {selectedScenario?.isBlindScenario
                ? `Blind Evaluation Scenario (${selectedScenario.scenarioId}) — No Ground Truth Accessible`
                : `Calibration Scenario (CAL01) — CAL01-Only Calibrated Probabilistic B3/B4 Models`}
            </div>
            <p className="mt-0.5 leading-relaxed opacity-90">
              {selectedScenario?.isBlindScenario
                ? `Ground truth for ${selectedScenario.scenarioId} is strictly isolated and never accessed, evaluated, or used for calibration. All displayed layers represent historical causal sensor-based reconstruction (B3) and spread forecasts (B4) computed strictly from packets with available_step <= cutoff_step.`
                : 'Stage B3 hidden-state reconstruction and Stage B4 30m/60m spread forecasts are calibrated exclusively on CAL01 using leave-one-checkpoint-out validation. Completely independent from the FIRELINE heuristic baseline and Random Forest.'}
            </p>
          </div>
        </div>
        <div className="shrink-0 font-mono text-[11px] opacity-85 tabular-nums">
          B3 {catalog.models.b3.version} · B4 {catalog.models.b4.version}
        </div>
      </div>

      {/* Scenario & Checkpoint Selector Bar */}
      <section className="cmd-panel rounded-sm p-4">
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Scenario selector */}
          <div className="lg:col-span-5">
            <div className="mb-2 flex items-baseline justify-between">
              <h2 className="text-xs font-semibold tracking-wide text-[#eef2f6]">BLACKOUT Scenario</h2>
              <span className="font-mono text-[10px] text-[#768598]">
                {catalog.scenarios.length} scenarios · blind truth isolated
              </span>
            </div>
            <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-3">
              {catalog.scenarios.map((sc) => {
                const active = sc.scenarioId === selectedScenarioId;
                return (
                  <button
                    key={sc.scenarioId}
                    type="button"
                    aria-pressed={active}
                    onClick={() => handleSelectScenario(sc.scenarioId)}
                    className={`rounded-sm border px-3 py-2 text-left transition-colors cursor-pointer ${
                      active
                        ? 'border-[#f97316]/65 bg-[#f97316]/12 text-[#eef2f6]'
                        : 'border-[#222b38] bg-[#0b0e13] text-[#9aa8b8] hover:border-[#323f52] hover:text-[#eef2f6]'
                    }`}
                  >
                    <div className={`font-mono text-xs font-semibold ${active ? 'text-[#fb923c]' : ''}`}>
                      {sc.scenarioId}
                    </div>
                    <div className="mt-0.5 text-[10px] text-[#9aa8b8]">
                      {sc.isCalibrationScenario ? 'Calibration' : 'Blind · No Truth'}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Checkpoint selector */}
          <div className="lg:col-span-7">
            <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-xs font-semibold tracking-wide text-[#eef2f6]">
                Historical Checkpoint Cutoff
                {selectedScenario ? ` — ${formatScenarioRole(selectedScenario)}` : ''}
              </h2>
              <span className="font-mono text-[10px] text-[#768598] tabular-nums">
                Causal eligibility: available_step &lt;= cutoff_step
              </span>
            </div>
            {selectedScenario && selectedScenario.checkpoints.length > 0 ? (
              <div className="flex flex-wrap items-center gap-1.5">
                {selectedScenario.checkpoints.map((cp) => {
                  const active = cp.cutoffStep === selectedCutoffStep;
                  return (
                    <button
                      key={cp.cutoffStep}
                      type="button"
                      aria-pressed={active}
                      onClick={() => handleSelectCheckpoint(cp.cutoffStep)}
                      className={`rounded-sm border px-3 py-1.5 text-left font-mono text-xs tabular-nums transition-colors cursor-pointer ${
                        active
                          ? 'border-[#f97316]/65 bg-[#f97316]/12 text-[#eef2f6]'
                          : 'border-[#222b38] bg-[#0b0e13] text-[#9aa8b8] hover:border-[#323f52] hover:text-[#eef2f6]'
                      }`}
                    >
                      <div className={active ? 'font-semibold text-[#fb923c]' : ''}>
                        Step {cp.cutoffStep}
                      </div>
                      <div className="text-[10px] text-[#768598]">
                        {cp.cutoffMinute !== null ? `${cp.cutoffMinute} min` : 'min n/a'} · +30m→
                        {cp.targetStep30m} · +60m→{cp.targetStep60m}
                      </div>
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="rounded-sm border border-[#222b38] bg-[#0b0e13] px-3 py-2 text-xs text-[#768598]">
                No checkpoints available for the selected scenario.
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Checkpoint Error Banner */}
      {checkpointError && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-sm border border-[#dc2626]/45 bg-[#180d0e] px-4 py-3 text-xs text-[#f87171]">
          <span>{checkpointError}</span>
          {selectedScenarioId && selectedCutoffStep !== null && (
            <button
              type="button"
              onClick={() => void loadCheckpoint(selectedScenarioId, selectedCutoffStep, true)}
              className="inline-flex items-center gap-1.5 rounded-sm border border-[#dc2626]/50 bg-[#2a1214] px-3 py-1 text-xs font-medium text-[#eef2f6] transition-colors hover:bg-[#3a181b] cursor-pointer"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry Checkpoint
            </button>
          )}
        </div>
      )}

      {/* Stage Selector (B3 Current Fire State vs B4 Spread Forecast) + Layer/Overlay Controls */}
      <section className="cmd-panel rounded-sm p-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1e2734] pb-3">
          {/* Primary B3 vs B4 Mode Switch */}
          <div className="flex flex-wrap items-center gap-1 rounded-sm border border-[#222b38] bg-[#0b0e13] p-1">
            <button
              type="button"
              aria-pressed={stageTab === 'b3_current'}
              onClick={() => setStageTab('b3_current')}
              className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                stageTab === 'b3_current'
                  ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                  : 'text-[#9aa8b8] hover:bg-[#161c26] hover:text-[#eef2f6]'
              }`}
            >
              B3 Current Fire State (At Cutoff)
            </button>
            <button
              type="button"
              aria-pressed={stageTab === 'b4_forecast'}
              onClick={() => setStageTab('b4_forecast')}
              className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                stageTab === 'b4_forecast'
                  ? 'bg-[#38bdf8]/16 text-[#38bdf8] ring-1 ring-inset ring-[#38bdf8]/40'
                  : 'text-[#9aa8b8] hover:bg-[#161c26] hover:text-[#eef2f6]'
              }`}
            >
              B4 Spread Forecast (+30m / +60m)
            </button>
          </div>

          {/* Forecast Horizon Selector (only in B4 mode) */}
          {stageTab === 'b4_forecast' && (
            <div className="flex items-center gap-2">
              <span className="text-[11px] text-[#9aa8b8]">Forecast Horizon:</span>
              <div className="flex items-center gap-1 rounded-sm border border-[#222b38] bg-[#0b0e13] p-1">
                <button
                  type="button"
                  aria-pressed={forecastHorizon === 30}
                  onClick={() => setForecastHorizon(30)}
                  className={`rounded-sm px-2.5 py-1 font-mono text-xs tabular-nums transition-colors cursor-pointer ${
                    forecastHorizon === 30
                      ? 'bg-[#38bdf8]/16 text-[#38bdf8] ring-1 ring-inset ring-[#38bdf8]/40'
                      : 'text-[#9aa8b8] hover:text-[#eef2f6]'
                  }`}
                >
                  +30 min
                </button>
                <button
                  type="button"
                  aria-pressed={forecastHorizon === 60}
                  onClick={() => setForecastHorizon(60)}
                  className={`rounded-sm px-2.5 py-1 font-mono text-xs tabular-nums transition-colors cursor-pointer ${
                    forecastHorizon === 60
                      ? 'bg-[#38bdf8]/16 text-[#38bdf8] ring-1 ring-inset ring-[#38bdf8]/40'
                      : 'text-[#9aa8b8] hover:text-[#eef2f6]'
                  }`}
                >
                  +60 min
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Sub-Layer Picker & Overlay Toggles */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 inline-flex items-center gap-1 text-[11px] text-[#768598]">
              <Layers className="h-3.5 w-3.5" />
              Layer:
            </span>
            {stageTab === 'b3_current'
              ? B3_LAYER_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={b3Layer === opt.id}
                    onClick={() => setB3Layer(opt.id)}
                    className={`rounded-sm border px-2.5 py-1 text-xs whitespace-nowrap transition-colors cursor-pointer ${
                      b3Layer === opt.id
                        ? 'border-[#f97316]/60 bg-[#f97316]/12 text-[#eef2f6]'
                        : 'border-[#222b38] bg-[#0b0e13] text-[#9aa8b8] hover:border-[#323f52] hover:text-[#eef2f6]'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))
              : B4_METRIC_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={b4Metric === opt.id}
                    onClick={() => setB4Metric(opt.id)}
                    className={`rounded-sm border px-2.5 py-1 text-xs whitespace-nowrap transition-colors cursor-pointer ${
                      b4Metric === opt.id
                        ? 'border-[#38bdf8]/60 bg-[#38bdf8]/12 text-[#eef2f6]'
                        : 'border-[#222b38] bg-[#0b0e13] text-[#9aa8b8] hover:border-[#323f52] hover:text-[#eef2f6]'
                    }`}
                  >
                    {opt.label} (+{forecastHorizon}m)
                  </button>
                ))}
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            <span className="mr-0.5 text-[#768598]">Overlays:</span>
            <button
              type="button"
              aria-pressed={showB3Perimeter}
              onClick={() => setShowB3Perimeter((v) => !v)}
              className={`rounded-sm border px-2 py-1 whitespace-nowrap transition-colors cursor-pointer ${
                showB3Perimeter
                  ? 'border-[#ffe494]/55 bg-[#1c180f] text-[#ffe494]'
                  : 'border-[#222b38] bg-[#0b0e13] text-[#768598] hover:text-[#9aa8b8]'
              }`}
            >
              B3 Perimeter
            </button>
            <button
              type="button"
              aria-pressed={showB4Perimeter30m}
              onClick={() => setShowB4Perimeter30m((v) => !v)}
              className={`rounded-sm border px-2 py-1 whitespace-nowrap transition-colors cursor-pointer ${
                showB4Perimeter30m
                  ? 'border-[#f59e0b]/55 bg-[#1d150b] text-[#f59e0b]'
                  : 'border-[#222b38] bg-[#0b0e13] text-[#768598] hover:text-[#9aa8b8]'
              }`}
            >
              +30m Perimeter
            </button>
            <button
              type="button"
              aria-pressed={showB4Perimeter60m}
              onClick={() => setShowB4Perimeter60m((v) => !v)}
              className={`rounded-sm border px-2 py-1 whitespace-nowrap transition-colors cursor-pointer ${
                showB4Perimeter60m
                  ? 'border-[#38bdf8]/55 bg-[#0c1a24] text-[#38bdf8]'
                  : 'border-[#222b38] bg-[#0b0e13] text-[#768598] hover:text-[#9aa8b8]'
              }`}
            >
              +60m Perimeter
            </button>
            <button
              type="button"
              aria-pressed={showWind}
              onClick={() => setShowWind((v) => !v)}
              className={`rounded-sm border px-2 py-1 whitespace-nowrap transition-colors cursor-pointer ${
                showWind
                  ? 'border-[#323f52] bg-[#161c26] text-[#eef2f6]'
                  : 'border-[#222b38] bg-[#0b0e13] text-[#768598] hover:text-[#9aa8b8]'
              }`}
            >
              Wind
            </button>
            <button
              type="button"
              aria-pressed={showGridLines}
              onClick={() => setShowGridLines((v) => !v)}
              className={`rounded-sm border px-2 py-1 whitespace-nowrap transition-colors cursor-pointer ${
                showGridLines
                  ? 'border-[#323f52] bg-[#161c26] text-[#eef2f6]'
                  : 'border-[#222b38] bg-[#0b0e13] text-[#768598] hover:text-[#9aa8b8]'
              }`}
            >
              Grid
            </button>
          </div>
        </div>

        {/* Mandatory B4 Active-Burning Validation Disclosure */}
        {stageTab === 'b4_forecast' && (
          <div className="mt-3 flex items-start gap-2 rounded-sm border border-[#e59834]/30 bg-[#17120a] px-3 py-2 text-[11px] leading-relaxed text-[#f2d092]">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#f2b154]" />
            <span>
              <strong>Validation Note:</strong> B4 active-burning probability estimates at +30 min
              and +60 min are not directly validated against corresponding 30m/60m active-burning
              ground truth (those columns are absent from <span className="font-mono">calibration_truth.csv</span>
              ). Newly affected and cumulative affected probabilities at +30m/+60m are validated on
              CAL01 LOCO-CV, while active-burning continuation is causally validated across 120-minute
              CAL01 checkpoint pairs.
            </span>
          </div>
        )}
      </section>

      {/* Checkpoint Summary KPI Strip (B3 Current vs B4 Forecast) */}
      {visibleCheckpoint && stageTab === 'b3_current' && (
        <div className="cmd-kpi-strip grid grid-cols-2 divide-y divide-[#222b38] rounded-sm md:grid-cols-5 md:divide-x md:divide-y-0">
          <div className="p-4">
            <div className="text-[11px] text-[#9aa8b8]">B3 Expected Active Burning</div>
            <div className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[#f87171] tabular-nums">
              {visibleCheckpoint.b3.summary.expectedBurningAreaCells.toFixed(1)}
              <span className="ml-1 text-xs font-normal text-[#9aa8b8]">ha</span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-[#768598] tabular-nums">
              {visibleCheckpoint.b3.summary.activeBurningCells} classified cells
            </div>
          </div>
          <div className="p-4">
            <div className="text-[11px] text-[#9aa8b8]">B3 Cumulative Affected</div>
            <div className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[#fb923c] tabular-nums">
              {visibleCheckpoint.b3.summary.expectedAffectedAreaCells.toFixed(1)}
              <span className="ml-1 text-xs font-normal text-[#9aa8b8]">ha</span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-[#768598] tabular-nums">
              {visibleCheckpoint.b3.summary.previouslyAffectedCells} previously affected
            </div>
          </div>
          <div className="p-4">
            <div className="text-[11px] text-[#9aa8b8]">Unknown / Insufficient</div>
            <div className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[#b4a5d6] tabular-nums">
              {visibleCheckpoint.b3.summary.unknownInsufficientEvidenceCells}
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-[#768598] tabular-nums">
              hatched on map
            </div>
          </div>
          <div className="p-4">
            <div className="text-[11px] text-[#9aa8b8]">Direct vs Inferred Cells</div>
            <div className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[#3ec481] tabular-nums">
              {visibleCheckpoint.b3.summary.directlyObservedCells}
              <span className="text-xs font-normal text-[#768598]">
                {' '}
                / {visibleCheckpoint.b3.summary.spatiallyInferredCells}
              </span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-[#768598] tabular-nums">
              {((visibleCheckpoint.b3.summary.directlyObservedCells / visibleCheckpoint.b3.summary.totalCells) * 100).toFixed(1)}% directly observed
            </div>
          </div>
          <div className="p-4">
            <div className="text-[11px] text-[#9aa8b8]">B3 Mean Uncertainty</div>
            <div className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[#eef2f6] tabular-nums">
              {visibleCheckpoint.b3.summary.meanUncertainty.toFixed(3)}
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-[#768598] tabular-nums">
              Obs {visibleCheckpoint.b3.summary.meanUncertaintyObserved.toFixed(2)} · Inf{' '}
              {visibleCheckpoint.b3.summary.meanUncertaintyInferred.toFixed(2)}
            </div>
          </div>
        </div>
      )}

      {visibleCheckpoint && stageTab === 'b4_forecast' && (
        <div className="cmd-kpi-strip grid grid-cols-2 divide-y divide-[#222b38] rounded-sm md:grid-cols-5 md:divide-x md:divide-y-0">
          <div className="p-4">
            <div className="text-[11px] text-[#9aa8b8]">
              B4 Newly Affected (+{forecastHorizon}m)
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[#38bdf8] tabular-nums">
              {(forecastHorizon === 30
                ? visibleCheckpoint.b4.summary.expectedNewlyAffectedArea30mCells
                : visibleCheckpoint.b4.summary.expectedNewlyAffectedArea60mCells
              ).toFixed(1)}
              <span className="ml-1 text-xs font-normal text-[#9aa8b8]">ha</span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-[#768598] tabular-nums">
              {forecastHorizon === 30
                ? visibleCheckpoint.b4.summary.predictedNewlyAffectedCells30m
                : visibleCheckpoint.b4.summary.predictedNewlyAffectedCells60m}{' '}
              cells above threshold
            </div>
          </div>
          <div className="p-4">
            <div className="text-[11px] text-[#9aa8b8]">
              Expected Cumulative (+{forecastHorizon}m)
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[#fb923c] tabular-nums">
              {(forecastHorizon === 30
                ? visibleCheckpoint.b4.summary.expectedAffectedArea30mCells
                : visibleCheckpoint.b4.summary.expectedAffectedArea60mCells
              ).toFixed(1)}
              <span className="ml-1 text-xs font-normal text-[#9aa8b8]">ha</span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-[#768598] tabular-nums">
              Target step {forecastHorizon === 30 ? visibleCheckpoint.targetStep30m : visibleCheckpoint.targetStep60m}
            </div>
          </div>
          <div className="p-4">
            <div className="text-[11px] text-[#9aa8b8]">
              Est. Active Burning (+{forecastHorizon}m)
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[#f87171] tabular-nums">
              {(forecastHorizon === 30
                ? visibleCheckpoint.b4.summary.expectedBurningArea30mCells
                : visibleCheckpoint.b4.summary.expectedBurningArea60mCells
              ).toFixed(1)}
              <span className="ml-1 text-xs font-normal text-[#9aa8b8]">ha</span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-[#f2d092]">
              No direct {forecastHorizon}m burn truth
            </div>
          </div>
          <div className="p-4">
            <div className="text-[11px] text-[#9aa8b8]">
              Predicted Perimeter (+{forecastHorizon}m)
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[#eef2f6] tabular-nums">
              {activeB4PerimeterCount}
              <span className="ml-1 text-xs font-normal text-[#9aa8b8]">ha</span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-[#768598] tabular-nums">
              {activeB4PerimeterEdgeCount} boundary cells
            </div>
          </div>
          <div className="p-4">
            <div className="text-[11px] text-[#9aa8b8]">
              Forecast Uncertainty (+{forecastHorizon}m)
            </div>
            <div className="mt-1 font-mono text-2xl font-semibold tracking-tight text-[#b4a5d6] tabular-nums">
              {(forecastHorizon === 30
                ? visibleCheckpoint.b4.summary.meanUncertainty30m
                : visibleCheckpoint.b4.summary.meanUncertainty60m
              ).toFixed(3)}
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-[#768598] tabular-nums">
              Mean conf{' '}
              {(forecastHorizon === 30
                ? visibleCheckpoint.b4.summary.meanConfidence30m
                : visibleCheckpoint.b4.summary.meanConfidence60m
              ).toFixed(3)}
            </div>
          </div>
        </div>
      )}

      {/* Main Split Stage: North-Up BlackoutGridCanvas (Left) + Interactive Cell Inspector (Right) */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <section className="rounded-sm border border-[#283445] bg-[#0c1118] p-5 shadow-[0_14px_40px_-20px_rgba(0,0,0,0.85)] xl:col-span-7">
          <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2 border-b border-[#1e2734] pb-3">
            <div>
              <h2 className="font-display text-base font-semibold tracking-tight text-[#eef2f6]">
                {stageTab === 'b3_current'
                  ? 'Stage B3 — Current Fire State Reconstruction'
                  : `Stage B4 — Probabilistic Spread Forecast (+${forecastHorizon} min)`}
              </h2>
              <p className="text-xs text-[#768598]">
                Dedicated North-Up Cartesian canvas (separate from synthetic FIRELINE FireGridCanvas)
                · Click any cell to query Stage II cell detail
              </p>
            </div>
            {checkpointLoading && (
              <span className="font-mono text-[11px] text-[#fb923c]">Loading checkpoint…</span>
            )}
          </div>

          <BlackoutGridCanvas
            layer={activeCanvasLayer}
            checkpoint={visibleCheckpoint}
            selectedCell={selectedCell}
            onCellSelect={handleCellSelect}
            showPerimeter={perimeterOverlayOptions}
            showWind={showWind}
            showGridLines={showGridLines}
          />
        </section>

        {/* Interactive Cell Inspector (powered strictly by firelineApi.getBlackoutCellDetail) */}
        <section className="cmd-panel flex flex-col rounded-sm p-5 xl:col-span-5">
          <div className="mb-3.5 flex items-center justify-between gap-2 border-b border-[#1e2734] pb-3">
            <div>
              <h2 className="font-display flex items-center gap-1.5 text-base font-semibold tracking-tight text-[#eef2f6]">
                <Crosshair className="h-4 w-4 text-[#fb923c]" />
                BLACKOUT Cell Inspector
              </h2>
              <p className="text-xs text-[#768598]">
                On-demand cell query via <span className="font-mono">/api/blackout/intelligence/cell</span>
              </p>
            </div>
            {selectedCell && (
              <div className="text-right font-mono text-xs text-[#eef2f6] tabular-nums">
                <div>C{selectedCell.index}</div>
                <div className="text-[10px] text-[#9aa8b8]">
                  ({selectedCell.x}, {selectedCell.y})
                </div>
              </div>
            )}
          </div>

          {!selectedCell ? (
            <div className="flex flex-1 flex-col items-center justify-center py-12 text-center text-xs text-[#9aa8b8]">
              <Crosshair className="h-6 w-6 text-[#768598]" />
              <p className="mt-2 max-w-xs leading-relaxed">
                Click any cell on the North-Up BLACKOUT grid—or select a vulnerable or
                high-uncertainty perimeter zone below—to inspect exact B3 current-state and B4
                30m/60m forecast evidence.
              </p>
            </div>
          ) : cellLoading ? (
            <div className="space-y-3 py-6" aria-busy="true">
              <div className="font-mono text-xs text-[#fb923c]">
                Loading cell C{selectedCell.index} ({selectedCell.x}, {selectedCell.y})…
              </div>
              <div className="h-16 animate-pulse rounded-sm border border-[#1e2734] bg-[#0b0e13]" />
              <div className="h-24 animate-pulse rounded-sm border border-[#1e2734] bg-[#0b0e13]" />
              <div className="h-20 animate-pulse rounded-sm border border-[#1e2734] bg-[#0b0e13]" />
            </div>
          ) : cellError ? (
            <div className="rounded-sm border border-[#dc2626]/45 bg-[#180d0e] p-4 text-xs text-[#f87171]">
              <div className="font-semibold">Cell inspection failed</div>
              <p className="mt-1 text-[#fca5a5]">{cellError}</p>
              {selectedScenarioId && selectedCutoffStep !== null && (
                <button
                  type="button"
                  onClick={() =>
                    void fetchCellDetail(selectedScenarioId, selectedCutoffStep, selectedCell, true)
                  }
                  className="mt-3 inline-flex items-center gap-1.5 rounded-sm border border-[#dc2626]/50 bg-[#2a1214] px-3 py-1 text-xs font-medium text-[#eef2f6] transition-colors hover:bg-[#3a181b] cursor-pointer"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Retry Cell Query
                </button>
              )}
            </div>
          ) : visibleCellDetail ? (
            <div className="space-y-4 text-xs">
              {/* Coordinate & B3 Classification Header */}
              <div className="grid grid-cols-2 gap-2 rounded-sm border border-[#1e2734] bg-[#0b0e13] p-3 font-mono tabular-nums">
                <div>
                  <div className="text-[10px] text-[#768598]">Cell &amp; Quadrant</div>
                  <div className="mt-0.5 text-sm font-semibold text-[#eef2f6]">
                    {visibleCellDetail.coordinate.cellId} · {visibleCellDetail.coordinate.quadrant}
                  </div>
                  <div className="text-[10px] text-[#9aa8b8]">
                    x={visibleCellDetail.coordinate.x}, y={visibleCellDetail.coordinate.y} (idx{' '}
                    {visibleCellDetail.coordinate.index})
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-[10px] text-[#768598]">B3 State Classification</div>
                  <div className="mt-0.5 text-xs font-semibold text-[#eef2f6]">
                    {formatStateLabel(visibleCellDetail.currentState.stateClassification)}
                  </div>
                  <div className="text-[10px] text-[#9aa8b8]">
                    {visibleCellDetail.currentState.observationStatus === 'directly_observed'
                      ? 'Directly observed'
                      : 'Spatially inferred'}
                  </div>
                </div>
              </div>

              {/* B3 Current Probabilities */}
              <div>
                <h3 className="mb-1.5 text-[11px] font-semibold tracking-wide text-[#9aa8b8]">
                  B3 Current State (Step {visibleCellDetail.cutoffStep})
                </h3>
                <div className="grid grid-cols-2 gap-2 font-mono tabular-nums">
                  <div className="rounded-sm border border-[#1e2734] bg-[#0b0e13] px-3 py-2">
                    <div className="text-[10px] text-[#768598]">Active Burning Prob.</div>
                    <div className="mt-0.5 text-sm font-semibold text-[#f87171]">
                      {fmtPct(visibleCellDetail.currentState.burningProbability)}
                    </div>
                  </div>
                  <div className="rounded-sm border border-[#1e2734] bg-[#0b0e13] px-3 py-2">
                    <div className="text-[10px] text-[#768598]">Cumulative Affected</div>
                    <div className="mt-0.5 text-sm font-semibold text-[#fb923c]">
                      {fmtPct(visibleCellDetail.currentState.affectedProbability)}
                    </div>
                  </div>
                  <div className="rounded-sm border border-[#1e2734] bg-[#0b0e13] px-3 py-2">
                    <div className="text-[10px] text-[#768598]">Previously Affected</div>
                    <div className="mt-0.5 text-sm text-[#eef2f6]">
                      {fmtPct(visibleCellDetail.currentState.previouslyAffectedProbability)}
                    </div>
                  </div>
                  <div className="rounded-sm border border-[#1e2734] bg-[#0b0e13] px-3 py-2">
                    <div className="text-[10px] text-[#768598]">Uncertainty / Conf.</div>
                    <div className="mt-0.5 text-sm text-[#b4a5d6]">
                      {visibleCellDetail.currentState.uncertainty.toFixed(3)}
                      <span className="text-[10px] text-[#768598]">
                        {' '}
                        / {visibleCellDetail.currentState.confidence.toFixed(2)}
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* B4 30m & 60m Forecast Table */}
              <div>
                <div className="mb-1.5 flex items-baseline justify-between">
                  <h3 className="text-[11px] font-semibold tracking-wide text-[#9aa8b8]">
                    B4 Probabilistic Spread Forecast
                  </h3>
                  <span className="text-[10px] text-[#f2d092]">
                    *Active burn unvalidated at 30m/60m
                  </span>
                </div>
                <table className="w-full overflow-hidden rounded-sm border border-[#1e2734] bg-[#0b0e13] text-left font-mono text-[11px] tabular-nums">
                  <thead>
                    <tr className="border-b border-[#1e2734] bg-[#10151c] text-[#768598]">
                      <th className="px-2.5 py-1.5 font-sans font-medium">Target</th>
                      <th className="px-2.5 py-1.5 text-right font-medium">+30m (Step {visibleCellDetail.targetStep30m})</th>
                      <th className="px-2.5 py-1.5 text-right font-medium">+60m (Step {visibleCellDetail.targetStep60m})</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a222e]">
                    <tr>
                      <td className="px-2.5 py-1.5 font-sans text-[#9aa8b8]">Newly Affected</td>
                      <td className="px-2.5 py-1.5 text-right text-[#38bdf8]">
                        {fmtPct(visibleCellDetail.spreadForecast.newlyAffectedProbability30m)}
                      </td>
                      <td className="px-2.5 py-1.5 text-right text-[#38bdf8]">
                        {fmtPct(visibleCellDetail.spreadForecast.newlyAffectedProbability60m)}
                      </td>
                    </tr>
                    <tr>
                      <td className="px-2.5 py-1.5 font-sans text-[#9aa8b8]">Expected Cumulative</td>
                      <td className="px-2.5 py-1.5 text-right text-[#fb923c]">
                        {fmtPct(visibleCellDetail.spreadForecast.expectedAffectedProbability30m)}
                      </td>
                      <td className="px-2.5 py-1.5 text-right text-[#fb923c]">
                        {fmtPct(visibleCellDetail.spreadForecast.expectedAffectedProbability60m)}
                      </td>
                    </tr>
                    <tr>
                      <td className="px-2.5 py-1.5 font-sans text-[#9aa8b8]">Est. Active Burning*</td>
                      <td className="px-2.5 py-1.5 text-right text-[#f87171]">
                        {fmtPct(visibleCellDetail.spreadForecast.burningProbability30m)}
                      </td>
                      <td className="px-2.5 py-1.5 text-right text-[#f87171]">
                        {fmtPct(visibleCellDetail.spreadForecast.burningProbability60m)}
                      </td>
                    </tr>
                    <tr>
                      <td className="px-2.5 py-1.5 font-sans text-[#9aa8b8]">Uncertainty</td>
                      <td className="px-2.5 py-1.5 text-right text-[#b4a5d6]">
                        {visibleCellDetail.spreadForecast.uncertainty30m.toFixed(3)}
                      </td>
                      <td className="px-2.5 py-1.5 text-right text-[#b4a5d6]">
                        {visibleCellDetail.spreadForecast.uncertainty60m.toFixed(3)}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              {/* Contributing Sensor & Physical Evidence */}
              <div>
                <h3 className="mb-1.5 text-[11px] font-semibold tracking-wide text-[#9aa8b8]">
                  Contributing Evidence (Causal Window)
                </h3>
                <div className="grid grid-cols-2 gap-x-4 gap-y-1 rounded-sm border border-[#1e2734] bg-[#0b0e13] px-3 py-2 text-[11px]">
                  <div className="flex justify-between py-0.5">
                    <span className="text-[#768598]">Direct Thermal</span>
                    <span className="font-mono text-[#eef2f6] tabular-nums">
                      {fmtNum(visibleCellDetail.currentState.directFusedThermalPct, 1, '%')}
                    </span>
                  </div>
                  <div className="flex justify-between py-0.5">
                    <span className="text-[#768598]">Peak Hist. Thermal</span>
                    <span className="font-mono text-[#eef2f6] tabular-nums">
                      {fmtNum(visibleCellDetail.currentState.historicalPeakThermalPct, 1, '%')}
                    </span>
                  </div>
                  <div className="flex justify-between py-0.5">
                    <span className="text-[#768598]">Dist. Active Front</span>
                    <span className="font-mono text-[#eef2f6] tabular-nums">
                      {visibleCellDetail.spreadForecast.contributingEvidence.distanceToActiveFrontCells.toFixed(1)} cells
                    </span>
                  </div>
                  <div className="flex justify-between py-0.5">
                    <span className="text-[#768598]">Eligible Packets</span>
                    <span className="font-mono text-[#eef2f6] tabular-nums">
                      {visibleCellDetail.currentState.contributingObservationIds.length}
                    </span>
                  </div>
                  <div className="flex justify-between py-0.5">
                    <span className="text-[#768598]">Wind Speed</span>
                    <span className="font-mono text-[#eef2f6] tabular-nums">
                      {fmtNum(visibleCellDetail.spreadForecast.contributingEvidence.windSpeedMs, 1, 'm/s')}
                    </span>
                  </div>
                  <div className="flex justify-between py-0.5">
                    <span className="text-[#768598]">Wind From</span>
                    <span className="font-mono text-[#eef2f6] tabular-nums">
                      {fmtNum(visibleCellDetail.spreadForecast.contributingEvidence.windFromDeg, 0, '°')}
                    </span>
                  </div>
                  <div className="flex justify-between py-0.5">
                    <span className="text-[#768598]">Temp / RH</span>
                    <span className="font-mono text-[#eef2f6] tabular-nums">
                      {fmtNum(visibleCellDetail.spreadForecast.contributingEvidence.temperatureC, 1, '°C')} ·{' '}
                      {fmtNum(visibleCellDetail.spreadForecast.contributingEvidence.humidityPct, 0, '%')}
                    </span>
                  </div>
                  <div className="flex justify-between py-0.5">
                    <span className="text-[#768598]">B4 60m Phys Prior</span>
                    <span className="font-mono text-[#eef2f6] tabular-nums">
                      {fmtPct(visibleCellDetail.spreadForecast.contributingEvidence.physicsNewAffected60Prior)}
                    </span>
                  </div>
                </div>
              </div>

              {/* Low-Confidence Reasons */}
              {(visibleCellDetail.currentState.lowConfidenceReasons.length > 0 ||
                visibleCellDetail.spreadForecast.lowConfidenceReasons.length > 0) && (
                <div className="border-t border-[#1e2734] pt-2.5 text-[11px]">
                  <div className="font-semibold text-[#9aa8b8]">Low-Confidence Drivers</div>
                  {visibleCellDetail.currentState.lowConfidenceReasons.length > 0 && (
                    <div className="mt-1 text-[#c9d4e0]">
                      <span className="text-[#768598]">B3: </span>
                      {visibleCellDetail.currentState.lowConfidenceReasons
                        .map(formatReasonLabel)
                        .join(' · ')}
                    </div>
                  )}
                  {visibleCellDetail.spreadForecast.lowConfidenceReasons.length > 0 && (
                    <div className="mt-1 text-[#c9d4e0]">
                      <span className="text-[#768598]">B4: </span>
                      {visibleCellDetail.spreadForecast.lowConfidenceReasons
                        .map(formatReasonLabel)
                        .join(' · ')}
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : null}
        </section>
      </div>

      {/* Operational Interpretation (Model-Derived Summaries Only) */}
      {visibleCheckpoint && (
        <div className="space-y-5">
          <div className="cmd-panel rounded-sm px-5 py-3.5">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="font-display text-sm font-semibold tracking-tight text-[#eef2f6]">
                Operational Interpretation — Model-Derived Spatial Summaries
              </h2>
              <span className="font-mono text-[10px] text-[#9aa8b8]">
                Asset registry: Not supplied · Terrain/fuel raster: Not supplied
              </span>
            </div>
            <p className="mt-1 text-xs leading-relaxed text-[#9aa8b8]">
              All quadrant totals, vulnerable cells, and high-uncertainty perimeter zones below are
              derived solely from calibrated B3/B4 probabilities over THE BLACKOUT 64×64 Cartesian
              grid. They are not independently verified real-world hazard zones, and FIRELINE
              synthetic preset assets are deliberately excluded.
            </p>
          </div>

          {/* 4 Cartesian Quadrant Summaries */}
          <section className="cmd-panel overflow-hidden rounded-sm">
            <div className="border-b border-[#222b38] px-5 py-3">
              <h3 className="font-display text-sm font-semibold tracking-tight text-[#eef2f6]">
                Cartesian Quadrant Summaries (+x East, +y North)
              </h3>
              <p className="text-[11px] text-[#768598]">
                NW (x 0–31, y 32–63) · NE (x 32–63, y 32–63) · SW (x 0–31, y 0–31) · SE (x 32–63, y 0–31)
              </p>
            </div>
            <div className="grid grid-cols-1 divide-y divide-[#222b38] md:grid-cols-2 md:divide-x lg:grid-cols-4 lg:divide-y-0">
              {visibleCheckpoint.b4.quadrantSummaries.map((q) => (
                <div key={q.quadrant} className="p-4 text-xs">
                  <div className="flex items-baseline justify-between">
                    <span className="font-mono text-sm font-semibold text-[#eef2f6]">
                      {q.quadrant} Quadrant
                    </span>
                    <span className="font-mono text-[10px] text-[#768598] tabular-nums">
                      x[{q.xRange[0]}..{q.xRange[1]}] y[{q.yRange[0]}..{q.yRange[1]}]
                    </span>
                  </div>
                  <div className="mt-2.5 space-y-1 font-mono text-[11px] tabular-nums">
                    <div className="flex justify-between">
                      <span className="font-sans text-[#9aa8b8]">Current Burning</span>
                      <span className="text-[#f87171]">{q.expectedCurrentBurningHa.toFixed(1)} ha</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="font-sans text-[#9aa8b8]">New +30m / +60m</span>
                      <span className="text-[#38bdf8]">
                        {q.expectedNewlyAffected30mHa.toFixed(1)} / {q.expectedNewlyAffected60mHa.toFixed(1)} ha
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="font-sans text-[#9aa8b8]">Max P(new 60m)</span>
                      <span className="text-[#eef2f6]">{fmtPct(q.maxNewlyAffected60mProb)}</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="font-sans text-[#9aa8b8]">Mean Unc. 60m</span>
                      <span className="text-[#b4a5d6]">{q.meanUncertainty60m.toFixed(3)}</span>
                    </div>
                    <div className="flex justify-between border-t border-[#1e2734] pt-1 text-[10px] text-[#768598]">
                      <span className="font-sans">Direct / Inferred / Unk</span>
                      <span>
                        {q.directlyObservedCells} / {q.spatiallyInferredCells} / {q.unknownStateCells}
                      </span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* B4 Vulnerable Zones + High-Uncertainty Perimeter Zones */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <section className="cmd-panel overflow-hidden rounded-sm">
              <div className="border-b border-[#222b38] px-5 py-3">
                <h3 className="font-display text-sm font-semibold tracking-tight text-[#eef2f6]">
                  B4 Model-Derived Vulnerable Propagation Zones
                </h3>
                <p className="text-[11px] text-[#768598]">
                  Highest spatially spaced +60m newly-affected probability cells (click to inspect)
                </p>
              </div>
              {visibleCheckpoint.b4.vulnerableZones.length === 0 ? (
                <div className="p-5 text-xs text-[#768598]">
                  No cells exceed the vulnerable-zone reporting threshold at this checkpoint.
                </div>
              ) : (
                <div className="divide-y divide-[#1e2734]">
                  {visibleCheckpoint.b4.vulnerableZones.map((z) => {
                    const isSel = selectedCell?.index === z.cellIndex;
                    return (
                      <button
                        key={z.cellId}
                        type="button"
                        onClick={() =>
                          handleCellSelect({ x: z.x, y: z.y, index: z.cellIndex })
                        }
                        className={`flex w-full items-center justify-between gap-3 px-5 py-2.5 text-left text-xs transition-colors cursor-pointer ${
                          isSel
                            ? 'bg-[#f97316]/12 ring-1 ring-inset ring-[#f97316]/35'
                            : 'hover:bg-[#161c26]'
                        }`}
                      >
                        <div>
                          <div className="font-mono text-[#eef2f6] tabular-nums">
                            {z.cellId} ({z.x}, {z.y}) · {z.quadrant}
                          </div>
                          <div className="text-[11px] text-[#768598]">
                            {z.distanceToActiveFrontCells.toFixed(1)} cells from front ·{' '}
                            {z.currentObservationStatus === 'directly_observed'
                              ? 'Direct obs'
                              : 'Spatially inferred'}{' '}
                            · Unc 60m {z.uncertainty60m.toFixed(2)}
                          </div>
                        </div>
                        <div className="text-right font-mono tabular-nums">
                          <div className="font-semibold text-[#38bdf8]">
                            60m {fmtPct(z.newlyAffectedProbability60m)}
                          </div>
                          <div className="text-[10px] text-[#9aa8b8]">
                            30m {fmtPct(z.newlyAffectedProbability30m)}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </section>

            <section className="cmd-panel overflow-hidden rounded-sm">
              <div className="border-b border-[#222b38] px-5 py-3">
                <h3 className="font-display text-sm font-semibold tracking-tight text-[#eef2f6]">
                  High-Uncertainty Perimeter Zones
                </h3>
                <p className="text-[11px] text-[#768598]">
                  Perimeter cells with highest reconstruction/forecast uncertainty (click to inspect)
                </p>
              </div>
              {visibleCheckpoint.b4.highUncertaintyPerimeterZones.length === 0 ? (
                <div className="p-5 text-xs text-[#768598]">
                  No perimeter cells exceed the high-uncertainty reporting threshold at this
                  checkpoint.
                </div>
              ) : (
                <div className="divide-y divide-[#1e2734]">
                  {visibleCheckpoint.b4.highUncertaintyPerimeterZones.map((hz) => {
                    const isSel = selectedCell?.index === hz.cellIndex;
                    return (
                      <button
                        key={hz.cellId}
                        type="button"
                        onClick={() =>
                          handleCellSelect({ x: hz.x, y: hz.y, index: hz.cellIndex })
                        }
                        className={`flex w-full items-center justify-between gap-3 px-5 py-2.5 text-left text-xs transition-colors cursor-pointer ${
                          isSel
                            ? 'bg-[#f97316]/12 ring-1 ring-inset ring-[#f97316]/35'
                            : 'hover:bg-[#161c26]'
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="font-mono text-[#eef2f6] tabular-nums">
                            {hz.cellId} ({hz.x}, {hz.y}) · {hz.quadrant}
                          </div>
                          <div className="truncate text-[11px] text-[#768598]">
                            {hz.lowConfidenceReasons.length > 0
                              ? hz.lowConfidenceReasons.slice(0, 2).map(formatReasonLabel).join(' · ')
                              : formatStateLabel(hz.currentState)}
                          </div>
                        </div>
                        <div className="shrink-0 text-right font-mono tabular-nums">
                          <div className="font-semibold text-[#b4a5d6]">
                            Unc 60m {hz.uncertainty60m.toFixed(2)}
                          </div>
                          <div className="text-[10px] text-[#9aa8b8]">
                            Now {hz.currentUncertainty.toFixed(2)} · 30m {hz.uncertainty30m.toFixed(2)}
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </section>
          </div>
        </div>
      )}

      {/* Scientific Provenance, Temporal Causality & Limitations Disclosure */}
      <section className="cmd-panel rounded-sm p-5 text-xs text-[#9aa8b8]">
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[#1e2734] pb-3">
          <h2 className="font-display text-sm font-semibold tracking-tight text-[#eef2f6]">
            Scientific Provenance, Temporal Causality &amp; Limitations
          </h2>
          {visibleCheckpoint && (
            <span className="font-mono text-[10px] text-[#3ec481] tabular-nums">
              {visibleCheckpoint.temporalIntegrity.enforcedRule} · Excluded late:{' '}
              {visibleCheckpoint.temporalIntegrity.excludedLateThermalCount} thermal,{' '}
              {visibleCheckpoint.temporalIntegrity.excludedLateWeatherCount} weather · Blind truth
              accessed: {String(visibleCheckpoint.provenance.blindGroundTruthAccessed)}
            </span>
          )}
        </div>

        <div className="mt-3 grid grid-cols-1 gap-4 lg:grid-cols-12">
          <ul className="space-y-1.5 leading-relaxed lg:col-span-8">
            <li>
              • <strong className="text-[#eef2f6]">CAL01-only calibration:</strong> CAL01 is the
              sole calibration scenario used to fit and cross-validate Stage B3 and Stage B4 models.
            </li>
            <li>
              • <strong className="text-[#eef2f6]">Strict blind-scenario isolation:</strong> BLIND01
              and BLIND02 have no accessible ground truth and are never used for model calibration,
              threshold selection, or accuracy reporting.
            </li>
            <li>
              • <strong className="text-[#eef2f6]">Causal packet eligibility:</strong> Every
              checkpoint reconstruction and forecast strictly enforces{' '}
              <span className="font-mono text-[#eef2f6]">available_step &lt;= cutoff_step</span>,
              excluding delayed or future observations that arrive after the checkpoint.
            </li>
            <li>
              • <strong className="text-[#eef2f6]">Historical reconstruction, not live forecasting:</strong>{' '}
              This dashboard renders historical sensor-based reconstruction and probabilistic
              spread estimates at a selected dataset checkpoint; it is not live operational wildfire
              forecasting.
            </li>
            <li>
              • <strong className="text-[#eef2f6]">Unobserved physical layers:</strong> No terrain
              elevation raster, fuel/vegetation map, road network, or matching real-world asset
              registry is supplied with THE BLACKOUT dataset.
            </li>
            <li>
              • <strong className="text-[#eef2f6]">Active-burning horizon caveat:</strong> B4
              active-burning estimates at +30 min and +60 min lack direct corresponding 30m/60m
              ground-truth validation columns in <span className="font-mono">calibration_truth.csv</span>.
            </li>
            <li>
              • <strong className="text-[#eef2f6]">External generalisation:</strong> Predictive
              performance has not been established on independent real-world wildfire events.
            </li>
          </ul>

          <div className="rounded-sm border border-[#1e2734] bg-[#0b0e13] p-3.5 font-mono text-[11px] tabular-nums lg:col-span-4">
            <div className="font-sans text-xs font-semibold text-[#eef2f6]">
              CAL01 LOCO-CV Reference Only
            </div>
            <p className="mt-1 font-sans text-[10px] leading-relaxed text-[#768598]">
              Pooled leave-one-checkpoint-out metrics on CAL01 only (not blind accuracy).
            </p>
            <div className="mt-2.5 space-y-1.5">
              <div className="flex justify-between">
                <span className="font-sans text-[#9aa8b8]">B3 Burning F1 / Brier</span>
                <span className="text-[#eef2f6]">
                  {catalog.cal01ValidationSummary.b3.burningPooledLoco.f1Score.toFixed(3)} /{' '}
                  {catalog.cal01ValidationSummary.b3.burningPooledLoco.brierScore.toFixed(4)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="font-sans text-[#9aa8b8]">B3 Affected F1 / Brier</span>
                <span className="text-[#eef2f6]">
                  {catalog.cal01ValidationSummary.b3.affectedPooledLoco.f1Score.toFixed(3)} /{' '}
                  {catalog.cal01ValidationSummary.b3.affectedPooledLoco.brierScore.toFixed(4)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="font-sans text-[#9aa8b8]">B4 New 30m F1 / Brier</span>
                <span className="text-[#eef2f6]">
                  {catalog.cal01ValidationSummary.b4.newAffected30mPooledLoco.f1Score.toFixed(3)} /{' '}
                  {catalog.cal01ValidationSummary.b4.newAffected30mPooledLoco.brierScore.toFixed(4)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="font-sans text-[#9aa8b8]">B4 New 60m F1 / Brier</span>
                <span className="text-[#eef2f6]">
                  {catalog.cal01ValidationSummary.b4.newAffected60mPooledLoco.f1Score.toFixed(3)} /{' '}
                  {catalog.cal01ValidationSummary.b4.newAffected60mPooledLoco.brierScore.toFixed(4)}
                </span>
              </div>
              <div className="flex justify-between border-t border-[#1e2734] pt-1.5 text-[10px] text-[#768598]">
                <span className="font-sans">Direct 30m/60m Burn Truth</span>
                <span>false</span>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
