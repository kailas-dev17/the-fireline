/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Database,
  Flame,
  FlaskConical,
  History,
  LayoutDashboard,
  Lightbulb,
  Menu,
  Pause,
  Play,
  Radar,
  ShieldAlert,
  Truck,
  X,
} from 'lucide-react';
import { AIIntelligenceView } from './components/AIIntelligenceView';
import { BlackoutEvaluationView } from './components/BlackoutEvaluationView';
import { DecisionIntelligenceView } from './components/DecisionIntelligenceView';
import { CommandCenterView } from './components/CommandCenterView';
import { EnvironmentalDataView } from './components/EnvironmentalDataView';
import type { GridInteractionTool } from './components/FireGridCanvas';
import { MultiAgentView } from './components/MultiAgentView';
import { PerformanceEvaluationView } from './components/PerformanceEvaluationView';
import { PredictiveView } from './components/PredictiveView';
import { ResourcesView } from './components/ResourcesView';
import { ScenarioExplorerView } from './components/ScenarioExplorerView';
import { SimulationView } from './components/SimulationView';
import {
  assignAgentManualTarget,
  computeCoordinationMetrics,
  createDefaultFleet,
  createInitialAgentSystemState,
  reinitializeAgentSystemForRun,
  releaseAgentToAuto,
  resolveFleetBasesForGrid,
  sendAgentToRefill,
  stepAgentCoordination,
  unitIdsMatch,
} from './agents/agentEngine';
import {
  hasPersistedRunProgress,
  migrateToCanonicalFleet,
  resetFleetForNewRun,
} from './agents/fleetModel';
import type { AgentSystemState, FirefightingAgent } from './agents/types';
import {
  VEGETATION_META,
  advanceSimulationState,
  applyInitialIgnition,
  clampEnvironmentalParams,
  computeIgnitionRiskField,
  computeProjectedEnvelopes,
  computeSectorRiskSummaries,
  computeSimulationMetrics,
  createInitialSimulationState,
  idx,
  resetSimulationState,
  type SimulationStateSnapshot,
} from './engine/simulationEngine';
import { firelineApi } from './lib/api';
import { extractGridFeatures } from './predictive/featureEngineering';
import { predictGridRisk } from './predictive/riskPredictor';
import type {
  DatasetQualityReport,
  TrainedRandomForestModel,
} from './predictive/types';
import {
  CellState,
  type EnvironmentalParams,
  type FirefightingUnit,
  type GridPoint,
  type IncidentSeverity,
  type TerrainPresetId,
  type WildfireIncident,
} from './types/fireline';

type NavTabId = 'command' | 'simulation' | 'predictive' | 'resources' | 'agents' | 'evaluation' | 'blackout_eval' | 'envdata' | 'explorer' | 'decision' | 'ai';

type NavGroupId = 'operations' | 'intelligence' | 'evaluation';

const NAV_GROUPS: { id: NavGroupId; label: string }[] = [
  { id: 'operations', label: 'Operations' },
  { id: 'intelligence', label: 'Intelligence' },
  { id: 'evaluation', label: 'Evaluation & Data' },
];

const NAV_ITEMS: { id: NavTabId; group: NavGroupId; label: string; subtitle: string; icon: typeof LayoutDashboard }[] = [
  {
    id: 'command',
    group: 'operations',
    label: 'Command Center',
    subtitle: 'Operational overview of active wildfire incidents, risk exposure, and unit readiness',
    icon: LayoutDashboard,
  },
  {
    id: 'simulation',
    group: 'operations',
    label: 'Wildfire Simulation',
    subtitle: 'Probabilistic 64 × 64 cellular automata engine (100 m cells · 40.96 km² · 10 min/step)',
    icon: Flame,
  },
  {
    id: 'resources',
    group: 'operations',
    label: 'Resource Management',
    subtitle: 'Unit positioning, suppression coverage, and dispatch coordination across sectors',
    icon: Truck,
  },
  {
    id: 'agents',
    group: 'operations',
    label: 'Agent Coordination',
    subtitle: 'Autonomous multi-agent A* routing, target allocation, and live fire suppression',
    icon: Radar,
  },
  {
    id: 'predictive',
    group: 'intelligence',
    label: 'Predictive Intelligence',
    subtitle: 'Ignition risk mapping, vulnerable sectors, and illustrative propagation lookahead envelopes',
    icon: ShieldAlert,
  },
  {
    id: 'decision',
    group: 'intelligence',
    label: 'Decision Intelligence',
    subtitle: 'Explainable allocation reasons, evidence-backed recommendations, and strategy trade-off analysis',
    icon: Lightbulb,
  },
  {
    id: 'ai',
    group: 'intelligence',
    label: 'AI Intelligence',
    subtitle: 'Modular analysis console built for Adaption AI integration and server-side briefing',
    icon: BrainCircuit,
  },
  {
    id: 'blackout_eval',
    group: 'evaluation',
    label: 'BLACKOUT Evaluation',
    subtitle: 'Unified Stage B5 scientific evaluation: baselines, calibration, robustness, uncertainty, and sensitivity',
    icon: FlaskConical,
  },
  {
    id: 'evaluation',
    group: 'evaluation',
    label: 'Performance Evaluation',
    subtitle: 'Controlled Baseline vs. Hungarian Optimised resource allocation benchmarking and export',
    icon: BarChart3,
  },
  {
    id: 'envdata',
    group: 'evaluation',
    label: 'Environmental Data',
    subtitle: 'Offline dataset ingestion, quality validation, provenance tracking, and reproducible scenario simulation',
    icon: Database,
  },
  {
    id: 'explorer',
    group: 'evaluation',
    label: 'Scenario Explorer',
    subtitle: 'Persisted offline scenarios, historical experiment comparisons, and saved multi-seed benchmarks',
    icon: History,
  },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTabId>('command');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [simState, setSimState] = useState<SimulationStateSnapshot>(() =>
    createInitialSimulationState({ presetId: 'cedar_ridge' })
  );
  const [timelineFrames, setTimelineFrames] = useState<
    Array<{ sim: SimulationStateSnapshot; agents: AgentSystemState }>
  >([]);
  const [timelineCursor, setTimelineCursor] = useState<number>(-1);
  const [speedMs, setSpeedMs] = useState(360);

  const [incidents, setIncidents] = useState<WildfireIncident[]>([]);
  const [agentState, setAgentState] = useState<AgentSystemState>(() =>
    createInitialAgentSystemState(
      simState.seed,
      undefined,
      createDefaultFleet(simState.presetId, simState.grid)
    )
  );
  const units: FirefightingUnit[] = agentState.agents;
  const [trainedModel, setTrainedModel] = useState<TrainedRandomForestModel | null>(null);
  const [datasetReport, setDatasetReport] = useState<DatasetQualityReport | null>(null);
  const [historicalGrid, setHistoricalGrid] = useState<number[] | null>(null);
  const [apiNotice, setApiNotice] = useState<string | null>(null);
  const [loadingInitial, setLoadingInitial] = useState(true);

  const syncTimeoutRef = useRef<number | null>(null);

  const { grid, params, tick, prevAffectedHa, presetId, seed, lifecycle, history } = simState;
  const isRunning = lifecycle === 'running';
  const isPaused = lifecycle === 'paused';

  const riskField = useMemo(() => computeIgnitionRiskField(grid, params), [grid, params]);
  const metrics = useMemo(
    () => computeSimulationMetrics(grid, params, tick, prevAffectedHa, riskField),
    [grid, params, tick, prevAffectedHa, riskField]
  );
  const sectors = useMemo(() => computeSectorRiskSummaries(grid, riskField), [grid, riskField]);
  const { envelopeGrid, summaries: envelopeSummaries } = useMemo(
    () => computeProjectedEnvelopes(grid, params, undefined, tick),
    [grid, params, tick]
  );

  // Live feature engineering & risk prediction (updates reactively with simulation & weather changes)
  const engineeredFeatures = useMemo(
    () => extractGridFeatures(grid, params, historicalGrid),
    [grid, params, historicalGrid]
  );
  const predictionSummary = useMemo(
    () =>
      predictGridRisk(grid, engineeredFeatures.vectors, trainedModel, {
        ambientTemperatureC: params.temperatureC,
      }),
    [grid, engineeredFeatures.vectors, trainedModel, params.temperatureC]
  );

  // Load initial backend state
  useEffect(() => {
    let active = true;
    firelineApi
      .getOverview()
      .then((data) => {
        if (!active) return;
        setIncidents(data.incidents);
        const loadedPreset = data.presetId ?? simState.presetId;
        const safeParams = data.params ? clampEnvironmentalParams(data.params) : simState.params;
        const loadedSim =
          loadedPreset !== simState.presetId
            ? createInitialSimulationState({ presetId: loadedPreset, params: safeParams })
            : { ...simState, params: safeParams };
        if (Array.isArray(data.resources) && data.resources.length > 0) {
          const { fleet: rawFleet } = migrateToCanonicalFleet(data.resources);
          const persistedTick = data.metrics?.tick ?? 0;
          const persistedEvents = data.agentCoordination?.recentEvents ?? [];
          const persistedTargets = data.agentCoordination?.priorityTargets ?? [];
          const shouldResetRunState = hasPersistedRunProgress(
            rawFleet,
            persistedTick,
            persistedEvents.length
          );
          const fleet = shouldResetRunState
            ? resetFleetForNewRun(rawFleet, {
                presetId: loadedPreset,
                grid: loadedSim.grid,
              })
            : resolveFleetBasesForGrid(rawFleet, loadedSim.grid, {
                presetId: loadedPreset,
                repositionUnits: false,
              });
          const nextPriorityTargets = shouldResetRunState ? [] : persistedTargets;
          const nextRecentEvents = shouldResetRunState ? [] : persistedEvents;
          setAgentState((prev) => ({
            ...createInitialAgentSystemState(
              data.agentCoordination?.seed ?? prev.config.seed,
              data.agentCoordination
                ? {
                    autonomousEnabled: data.agentCoordination.autonomousEnabled,
                    seed: data.agentCoordination.seed,
                    minTargetSpacing: data.agentCoordination.minTargetSpacing,
                    refillThresholdPct: data.agentCoordination.refillThresholdPct,
                    refillRatePerStep: data.agentCoordination.refillRatePerStep,
                    reassignmentThresholdPct: data.agentCoordination.reassignmentThresholdPct,
                  }
                : prev.config,
              fleet
            ),
            priorityTargets: nextPriorityTargets,
            recentEvents: nextRecentEvents,
            metrics: computeCoordinationMetrics(fleet, nextPriorityTargets),
          }));
        }
        setSimState((prev) => {
          const nextParams = data.params ? clampEnvironmentalParams(data.params) : prev.params;
          if (data.presetId && data.presetId !== prev.presetId) {
            return createInitialSimulationState({ presetId: data.presetId, params: nextParams });
          }
          return { ...prev, params: nextParams };
        });
        setApiNotice(null);
      })
      .catch((err) => {
        if (!active) return;
        setApiNotice(
          err instanceof Error
            ? `Backend sync unavailable (${err.message}). Running local simulation only.`
            : 'Backend sync unavailable. Running local simulation only.'
        );
      })
      .finally(() => {
        if (active) setLoadingInitial(false);
      });

    firelineApi
      .getPredictiveState()
      .then((pData) => {
        if (!active) return;
        setTrainedModel(pData.model);
        setDatasetReport(pData.datasetReport);
        setHistoricalGrid(pData.historicalGrid);
      })
      .catch(() => {
        // Predictive state remains in clean heuristic baseline if unavailable
      });
    return () => {
      active = false;
    };
  }, []);

  // Debounced sync to Express backend whenever key simulation metrics/params change
  useEffect(() => {
    if (loadingInitial) return;
    if (syncTimeoutRef.current !== null) {
      window.clearTimeout(syncTimeoutRef.current);
    }
    syncTimeoutRef.current = window.setTimeout(() => {
      firelineApi
        .syncSimulation({
          presetId,
          params,
          metrics,
          resources: agentState.agents,
          agentCoordination: {
            autonomousEnabled: agentState.config.autonomousEnabled,
            seed: agentState.config.seed,
            minTargetSpacing: agentState.config.minTargetSpacing,
            refillThresholdPct: agentState.config.refillThresholdPct,
            refillRatePerStep: agentState.config.refillRatePerStep,
            reassignmentThresholdPct: agentState.config.reassignmentThresholdPct,
            priorityTargets: agentState.priorityTargets.slice(0, 24),
            recentEvents: agentState.recentEvents.slice(0, 40),
          },
        })
        .catch(() => {
          // Keep UI smooth if sync temporarily drops
        });
      setIncidents((prev) =>
        prev.map((inc) =>
          inc.dataOrigin === 'simulation_live'
            ? {
                ...inc,
                areaHa: metrics.totalAffectedHa,
                containmentPct: metrics.containmentEstimatePct,
                status: metrics.burningCells === 0 ? 'contained' : 'active',
              }
            : inc
        )
      );
    }, 650);

    return () => {
      if (syncTimeoutRef.current !== null) {
        window.clearTimeout(syncTimeoutRef.current);
      }
    };
  }, [presetId, params, metrics, agentState, loadingInitial]);

  const handleStep = useCallback(() => {
    // If operator stepped backward through recorded history, step forward along recorded frames first
    if (timelineCursor >= 0 && timelineCursor < timelineFrames.length - 1) {
      const nextIdx = timelineCursor + 1;
      const frame = timelineFrames[nextIdx];
      setTimelineCursor(nextIdx);
      setSimState(frame.sim);
      setAgentState(frame.agents);
      return;
    }

    // Record current frame before advancing (ring-capped at 60 snapshots)
    const snapshotBefore = { sim: simState, agents: agentState };

    // 1. Advance probabilistic wildfire propagation by one 10-minute step (zero passive suppression)
    const steppedSim = advanceSimulationState(simState);
    // 2. Recompute live predictive features & risk classification on the updated grid
    const steppedFeatures = extractGridFeatures(steppedSim.grid, steppedSim.params, historicalGrid);
    const steppedPred = predictGridRisk(steppedSim.grid, steppedFeatures.vectors, trainedModel, {
      ambientTemperatureC: steppedSim.params.temperatureC,
    });
    // 3. Step autonomous multi-agent coordination (A* move -> allocate -> real suppression on grid)
    const { nextAgentState, nextGrid } = stepAgentCoordination({
      agentState,
      grid: steppedSim.grid,
      params: steppedSim.params,
      prediction: steppedPred,
      featureVectors: steppedFeatures.vectors,
      tick: steppedSim.tick,
    });

    const nextSimState: SimulationStateSnapshot = {
      ...steppedSim,
      grid: nextGrid,
      lifecycle:
        nextGrid.states.some((s) => s === CellState.Burning)
          ? steppedSim.lifecycle
          : 'completed',
    };

    const base =
      timelineFrames.length === 0
        ? [snapshotBefore]
        : timelineFrames.slice(0, timelineCursor >= 0 ? timelineCursor + 1 : timelineFrames.length);
    const nextList = [...base, { sim: nextSimState, agents: nextAgentState }].slice(-60);
    setTimelineFrames(nextList);
    setTimelineCursor(nextList.length - 1);
    setAgentState(nextAgentState);
    setSimState(nextSimState);
  }, [simState, historicalGrid, trainedModel, agentState, timelineCursor, timelineFrames]);

  const handleStepBack = useCallback(() => {
    if (timelineFrames.length <= 1 || timelineCursor <= 0) return;
    const prevIdx = timelineCursor - 1;
    const frame = timelineFrames[prevIdx];
    setTimelineCursor(prevIdx);
    setSimState({ ...frame.sim, lifecycle: 'paused' });
    setAgentState(frame.agents);
  }, [timelineFrames, timelineCursor]);

  const handleScrubHistory = useCallback(
    (index: number) => {
      if (index < 0 || index >= timelineFrames.length) return;
      const frame = timelineFrames[index];
      setTimelineCursor(index);
      setSimState({ ...frame.sim, lifecycle: 'paused' });
      setAgentState(frame.agents);
    },
    [timelineFrames]
  );

  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(() => {
      handleStep();
    }, speedMs);
    return () => window.clearInterval(id);
  }, [isRunning, speedMs, handleStep]);

  const handleStartOrResume = useCallback(() => {
    if (lifecycle === 'completed') {
      setTimelineFrames([]);
      setTimelineCursor(-1);
    }
    setSimState((prev) => {
      if (prev.lifecycle === 'completed') {
        const fresh = resetSimulationState(prev);
        setAgentState((aPrev) =>
          reinitializeAgentSystemForRun(aPrev, {
            seed: fresh.seed,
            presetId: fresh.presetId,
            previousPresetId: prev.presetId,
            grid: fresh.grid,
          })
        );
        return { ...fresh, lifecycle: 'running' };
      }
      return { ...prev, lifecycle: 'running' };
    });
  }, [lifecycle]);

  const handlePause = useCallback(() => {
    setSimState((prev) => (prev.lifecycle === 'running' ? { ...prev, lifecycle: 'paused' } : prev));
  }, []);

  const handleReset = useCallback(() => {
    setTimelineFrames([]);
    setTimelineCursor(-1);
    setSimState((prev) => {
      const fresh = resetSimulationState(prev);
      setAgentState((aPrev) =>
        reinitializeAgentSystemForRun(aPrev, {
          seed: fresh.seed,
          presetId: fresh.presetId,
          previousPresetId: prev.presetId,
          grid: fresh.grid,
        })
      );
      return fresh;
    });
  }, []);

  const handleChangePreset = useCallback((nextPreset: TerrainPresetId) => {
    setTimelineFrames([]);
    setTimelineCursor(-1);
    setSimState((prev) => {
      const fresh = resetSimulationState(prev, { presetId: nextPreset });
      setAgentState((aPrev) =>
        reinitializeAgentSystemForRun(aPrev, {
          seed: fresh.seed,
          presetId: fresh.presetId,
          previousPresetId: prev.presetId,
          grid: fresh.grid,
        })
      );
      return fresh;
    });
  }, []);

  const handleChangeSeed = useCallback((nextSeed: number) => {
    setTimelineFrames([]);
    setTimelineCursor(-1);
    setSimState((prev) => {
      const fresh = resetSimulationState(prev, { seed: nextSeed });
      setAgentState((aPrev) =>
        reinitializeAgentSystemForRun(aPrev, {
          seed: fresh.seed,
          presetId: fresh.presetId,
          previousPresetId: prev.presetId,
          grid: fresh.grid,
        })
      );
      return fresh;
    });
  }, []);

  const handleSetInitialIgnition = useCallback((pt: GridPoint) => {
    setTimelineFrames([]);
    setTimelineCursor(-1);
    setSimState((prev) => {
      const fresh = applyInitialIgnition(prev, pt);
      setAgentState((aPrev) =>
        reinitializeAgentSystemForRun(aPrev, {
          seed: fresh.seed,
          presetId: fresh.presetId,
          previousPresetId: prev.presetId,
          grid: fresh.grid,
        })
      );
      return fresh;
    });
  }, []);

  const handleToggleAutonomousAgents = useCallback((enabled: boolean) => {
    setAgentState((prev) => ({
      ...prev,
      config: { ...prev.config, autonomousEnabled: enabled },
    }));
  }, []);

  const handleManualDeployAgent = useCallback(
    (agentId: string, target: GridPoint) => {
      setAgentState((prev) => assignAgentManualTarget(prev, simState.grid, agentId, target, simState.tick));
    },
    [simState.grid, simState.tick]
  );

  const handleSendAgentRefill = useCallback(
    (agentId: string) => {
      setAgentState((prev) => sendAgentToRefill(prev, simState.grid, agentId));
    },
    [simState.grid]
  );

  const handleReleaseAgentAuto = useCallback((agentId: string) => {
    setAgentState((prev) => releaseAgentToAuto(prev, agentId));
  }, []);

  const handleUpdateAgentConfig = useCallback(
    (
      agentId: string,
      patch: Partial<Pick<FirefightingAgent, 'movementSpeed' | 'waterCapacity' | 'operationalRange' | 'cooldownDuration'>>
    ) => {
      setAgentState((prev) => {
        const agents = prev.agents.map((a) => {
          if (!unitIdsMatch(a.id, agentId)) return a;
          const nextCap = patch.waterCapacity ?? a.waterCapacity;
          return {
            ...a,
            ...patch,
            remainingResources: Math.min(a.remainingResources, nextCap > 0 ? nextCap : 0),
          };
        });
        return {
          ...prev,
          agents,
          metrics: computeCoordinationMetrics(agents, prev.priorityTargets),
        };
      });
    },
    []
  );

  const handleChangeParams = useCallback((nextParams: EnvironmentalParams) => {
    setSimState((prev) => ({ ...prev, params: clampEnvironmentalParams(nextParams) }));
  }, []);

  const handleApplyEnvScenario = useCallback(
    (payload: {
      presetId: TerrainPresetId;
      seed: number;
      initialIgnition: GridPoint;
      params: EnvironmentalParams;
    }) => {
      const safeParams = clampEnvironmentalParams(payload.params);
      setTimelineFrames([]);
      setTimelineCursor(-1);
      setSimState((prev) => {
        const reset = resetSimulationState(prev, {
          presetId: payload.presetId,
          seed: payload.seed,
        });
        const fresh = applyInitialIgnition({ ...reset, params: safeParams }, payload.initialIgnition);
        setAgentState((aPrev) =>
          reinitializeAgentSystemForRun(aPrev, {
            seed: fresh.seed,
            presetId: fresh.presetId,
            previousPresetId: prev.presetId,
            grid: fresh.grid,
          })
        );
        return fresh;
      });
      setActiveTab('simulation');
    },
    []
  );

  async function handleDeployUnit(unitId: string, target: GridPoint) {
    setAgentState((prev) =>
      assignAgentManualTarget(prev, simState.grid, unitId, target, simState.tick, 'INC-2401')
    );
    try {
      await firelineApi.deployUnit(unitId, target.x, target.y, 'INC-2401');
    } catch {
      // Local A* assignment remains active and debounced sync will reconcile
    }
  }

  async function handleRecallUnit(unitId: string) {
    setAgentState((prev) => sendAgentToRefill(prev, simState.grid, unitId));
    try {
      await firelineApi.recallUnit(unitId);
    } catch {
      // Local refill routing remains active and debounced sync will reconcile
    }
  }

  function handleCellAction(pt: GridPoint, tool: GridInteractionTool, deployUnitId?: string) {
    if (tool === 'deploy' && deployUnitId) {
      void handleDeployUnit(deployUnitId, pt);
      return;
    }

    setSimState((prev) => {
      const i = idx(pt.x, pt.y);
      if (prev.grid.states[i] === CellState.Water) return prev;
      const states = prev.grid.states.slice();
      const burnTimer = prev.grid.burnTimer.slice();

      if (tool === 'ignite') {
        if (VEGETATION_META[prev.grid.vegetation[i]].flammability <= 0.01) {
          return prev;
        }
        states[i] = CellState.Burning;
        burnTimer[i] = VEGETATION_META[prev.grid.vegetation[i]].burnSteps;
      } else if (tool === 'firebreak') {
        states[i] = CellState.Firebreak;
        burnTimer[i] = 0;
      } else if (tool === 'clear_break' && states[i] === CellState.Firebreak) {
        states[i] = CellState.Unburned;
        burnTimer[i] = 0;
      }
      return {
        ...prev,
        lifecycle: prev.lifecycle === 'completed' && tool === 'ignite' ? 'paused' : prev.lifecycle,
        grid: { ...prev.grid, states, burnTimer },
      };
    });
  }

  async function handleCreateIncident(payload: {
    name: string;
    sector: string;
    severity: IncidentSeverity;
    notes: string;
  }) {
    const res = await firelineApi.createIncident(payload);
    setIncidents((prev) => [res.incident, ...prev]);
  }

  async function handleUpdateIncidentStatus(id: string, status: WildfireIncident['status']) {
    const patch = status === 'contained' ? { status, containmentPct: 100 } : { status };
    const res = await firelineApi.updateIncident(id, patch);
    setIncidents((prev) => prev.map((i) => (i.id === id ? res.incident : i)));
  }

  const activeNav = NAV_ITEMS.find((n) => n.id === activeTab) ?? NAV_ITEMS[0];

  return (
    <div className="flex min-h-screen bg-[#07090c] text-[#eef2f6]">
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/75 backdrop-blur-[1px] lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Left Sidebar Navigation */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-64 shrink-0 flex-col border-r border-[#222b38] bg-[#0b0e13] transition-transform duration-200 ease-out lg:sticky lg:top-0 lg:h-screen lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-[#222b38] px-4">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-sm border border-[#f97316]/35 bg-[linear-gradient(135deg,rgba(249,115,22,0.22),rgba(234,88,12,0.06))]">
              <svg
                viewBox="0 0 24 24"
                className="h-4 w-4 text-[#fb923c]"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M12 2.5c1.8 3.2 5.5 5.4 5.5 10a5.5 5.5 0 1 1-11 0c0-2 1-3.8 2.2-5 .3 1.4 1.1 2.2 2 2.5-.2-3 .5-5.3 1.3-7.5Z" />
                <path d="M12 19a2.3 2.3 0 0 0 2.3-2.3c0-1.4-1.1-2.5-2.3-3.7-1.2 1.2-2.3 2.3-2.3 3.7A2.3 2.3 0 0 0 12 19Z" />
              </svg>
            </div>
            <div className="min-w-0">
              <div className="font-display text-[15px] font-bold tracking-tight text-[#eef2f6] whitespace-nowrap">
                THE FIRELINE
              </div>
              <div className="truncate text-[11px] text-[#768598]">Wildfire Command Platform</div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="rounded-sm p-1 text-[#9aa8b8] hover:bg-[#161c26] hover:text-[#eef2f6] lg:hidden cursor-pointer"
            aria-label="Close navigation menu"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-5" aria-label="Primary navigation">
          {NAV_GROUPS.map((group) => {
            const items = NAV_ITEMS.filter((item) => item.group === group.id);
            return (
              <div key={group.id} className="space-y-0.5">
                <div className="px-2.5 pb-1.5 text-[11px] font-medium tracking-wide text-[#768598]">
                  {group.label}
                </div>
                {items.map((item) => {
                  const Icon = item.icon;
                  const active = activeTab === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      aria-current={active ? 'page' : undefined}
                      onClick={() => {
                        setActiveTab(item.id);
                        setMobileMenuOpen(false);
                      }}
                      className={`group flex w-full items-center gap-2.5 rounded-sm border px-2.5 py-2 text-left text-[13px] font-medium transition-colors duration-150 whitespace-nowrap cursor-pointer ${
                        active
                          ? 'border-[#f97316]/35 bg-[#f97316]/12 text-[#eef2f6]'
                          : 'border-transparent text-[#9aa8b8] hover:bg-[#141922] hover:text-[#eef2f6]'
                      }`}
                    >
                      <Icon
                        className={`h-4 w-4 shrink-0 transition-colors duration-150 ${
                          active
                            ? 'text-[#fb923c]'
                            : 'text-[#768598] group-hover:text-[#9aa8b8]'
                        }`}
                      />
                      <span className="truncate">{item.label}</span>
                    </button>
                  );
                })}
              </div>
            );
          })}
        </nav>

        <div className="border-t border-[#222b38] bg-[#080b0f] p-4 text-[11px] text-[#768598] space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span>Grid Scale</span>
            <span className="font-mono text-[#c5d0dc] tabular-nums">64×64 (40.96 km²)</span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span>Step Interval</span>
            <span className="font-mono text-[#c5d0dc] tabular-nums">10 min / step</span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span>Active Model</span>
            <span className="font-mono text-[#3ec481]">Probabilistic CA</span>
          </div>
          <div className="flex items-center justify-between gap-2">
            <span>External AI</span>
            <span className="font-mono text-[#38bdf8]">Adaption Ready</span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-4 border-b border-[#222b38] bg-[#07090c]/92 px-4 backdrop-blur-md sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-sm border border-[#222b38] bg-[#10151c] p-1.5 text-[#9aa8b8] hover:border-[#323f52] hover:text-[#eef2f6] lg:hidden cursor-pointer"
              aria-label="Open navigation menu"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div className="min-w-0">
              <h1 className="truncate font-display text-lg font-semibold tracking-tight text-[#eef2f6]">
                {activeNav.label}
              </h1>
              <p className="hidden truncate text-xs text-[#768598] sm:block">{activeNav.subtitle}</p>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <span className="hidden items-center gap-1.5 font-mono text-xs text-[#9aa8b8] tabular-nums md:inline-flex">
              <Activity className={`h-3.5 w-3.5 ${isRunning ? 'text-[#f87171]' : 'text-[#768598]'}`} />
              Step {metrics.tick} · {metrics.elapsedMinutes}m · {metrics.burningCells} active
            </span>
            {isRunning ? (
              <button
                type="button"
                onClick={handlePause}
                className="inline-flex items-center gap-1.5 rounded-sm bg-[#e59834] px-3.5 py-2 text-xs font-semibold text-[#0b0e13] shadow-sm hover:bg-[#f2b154] whitespace-nowrap shrink-0 cursor-pointer transition-colors duration-150"
              >
                <Pause className="h-3.5 w-3.5" />
                Pause Sim
              </button>
            ) : (
              <button
                type="button"
                onClick={handleStartOrResume}
                className="inline-flex items-center gap-1.5 rounded-sm bg-[#f97316] px-3.5 py-2 text-xs font-semibold text-[#0b0e13] shadow-sm hover:bg-[#fb923c] whitespace-nowrap shrink-0 cursor-pointer transition-colors duration-150"
              >
                <Play className="h-3.5 w-3.5" />
                {isPaused ? 'Resume Sim' : 'Start Sim'}
              </button>
            )}
          </div>
        </header>

        <main className="flex-1 px-4 py-5 sm:px-6 sm:py-6">
          <div className="mx-auto max-w-[1400px]">
            {apiNotice && (
              <div className="mb-5 rounded-sm border border-[#e59834]/35 bg-[#1a140c] px-4 py-2.5 text-xs text-[#f2d093]">
                {apiNotice}
              </div>
            )}

            {activeTab === 'command' && (
              <CommandCenterView
                grid={grid}
                riskField={riskField}
                params={params}
                metrics={metrics}
                history={history}
                incidents={incidents}
                units={units}
                sectors={sectors}
                onNavigate={(tab) => setActiveTab(tab)}
                onCreateIncident={handleCreateIncident}
                onUpdateIncidentStatus={handleUpdateIncidentStatus}
              />
            )}

            {activeTab === 'simulation' && (
              <SimulationView
                grid={grid}
                riskField={riskField}
                riskClassGrid={predictionSummary.riskClassGrid}
                envelopeGrid={envelopeGrid}
                params={params}
                metrics={metrics}
                units={units}
                predictionSummary={predictionSummary}
                featureVectors={engineeredFeatures.vectors}
                presetId={presetId}
                seed={seed}
                lifecycle={lifecycle}
                speedMs={speedMs}
                canStepBack={timelineFrames.length > 1 && timelineCursor > 0}
                canStepForwardHistory={timelineCursor >= 0 && timelineCursor < timelineFrames.length - 1}
                historyFrameCount={timelineFrames.length}
                historyCursor={Math.max(0, timelineCursor)}
                onStartOrResume={handleStartOrResume}
                onPause={handlePause}
                onStep={handleStep}
                onStepBack={handleStepBack}
                onScrubHistory={handleScrubHistory}
                onReset={handleReset}
                onChangePreset={handleChangePreset}
                onChangeSeed={handleChangeSeed}
                onSetInitialIgnition={handleSetInitialIgnition}
                onChangeParams={handleChangeParams}
                onChangeSpeed={setSpeedMs}
                onCellAction={handleCellAction}
              />
            )}

            {activeTab === 'predictive' && (
              <PredictiveView
                grid={grid}
                riskField={riskField}
                envelopeGrid={envelopeGrid}
                envelopeSummaries={envelopeSummaries}
                params={params}
                metrics={metrics}
                units={units}
                featureVectors={engineeredFeatures.vectors}
                predictionSummary={predictionSummary}
                trainedModel={trainedModel}
                datasetReport={datasetReport}
                onPredictiveStateChange={(next) => {
                  if ('model' in next) setTrainedModel(next.model ?? null);
                  if ('datasetReport' in next) setDatasetReport(next.datasetReport ?? null);
                  if ('historicalGrid' in next) setHistoricalGrid(next.historicalGrid ?? null);
                }}
              />
            )}

            {activeTab === 'resources' && (
              <ResourcesView
                grid={grid}
                riskField={riskField}
                params={params}
                units={units}
                coordinationMetrics={agentState.metrics}
                priorityTargets={agentState.priorityTargets}
                onDeployUnit={handleDeployUnit}
                onRecallUnit={handleRecallUnit}
              />
            )}

            {activeTab === 'agents' && (
              <MultiAgentView
                grid={grid}
                riskField={riskField}
                riskClassGrid={predictionSummary.riskClassGrid}
                params={params}
                metrics={metrics}
                lifecycle={lifecycle}
                agentState={agentState}
                onStartOrResume={handleStartOrResume}
                onPause={handlePause}
                onStep={handleStep}
                onReset={handleReset}
                onToggleAutonomous={handleToggleAutonomousAgents}
                onManualDeploy={handleManualDeployAgent}
                onSendToRefill={handleSendAgentRefill}
                onReleaseToAuto={handleReleaseAgentAuto}
                onUpdateAgentConfig={handleUpdateAgentConfig}
              />
            )}

            {activeTab === 'evaluation' && (
              <PerformanceEvaluationView
                currentPresetId={presetId}
                currentParams={params}
                currentIgnition={grid.initialIgnition}
                currentSeed={seed}
                historicalGrid={historicalGrid}
                trainedModel={trainedModel}
              />
            )}

            {activeTab === 'blackout_eval' && <BlackoutEvaluationView />}

            {activeTab === 'envdata' && (
              <EnvironmentalDataView
                currentPresetId={presetId}
                currentParams={params}
                currentSeed={seed}
                currentIgnition={grid.initialIgnition}
                onApplyToLiveSim={handleApplyEnvScenario}
              />
            )}

            {activeTab === 'explorer' && (
              <ScenarioExplorerView
                livePresetId={presetId}
                liveSeed={seed}
                liveMetrics={metrics}
                onNavigate={(tab) => setActiveTab(tab)}
              />
            )}

            {activeTab === 'decision' && (
              <DecisionIntelligenceView
                presetId={presetId}
                seed={seed}
                grid={grid}
                metrics={metrics}
                agentState={agentState}
                predictionSummary={predictionSummary}
                featureVectors={engineeredFeatures.vectors}
                envelopeGrid={envelopeGrid}
                onNavigate={(tab) => setActiveTab(tab)}
              />
            )}

            {activeTab === 'ai' && (
              <AIIntelligenceView
                presetId={presetId}
                seed={seed}
                metrics={metrics}
                params={params}
                sectors={sectors}
                predictionSummary={predictionSummary}
                trainedModel={trainedModel}
                datasetReport={datasetReport}
                agentState={agentState}
                grid={grid}
                historicalGrid={historicalGrid}
              />
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
