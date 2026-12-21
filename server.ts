import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import {
  PRESET_META,
  buildPredictiveReport,
  computeIgnitionRiskField,
  computeSectorRiskSummaries,
  computeSimulationMetrics,
  generateTerrainGrid,
} from './src/engine/simulationEngine.ts';
import { executeAdaptionAnalysis, getAdaptionStatus } from './server/adaptionClient.ts';
import { adaptionLogStore } from './server/adaptionLogStore.ts';
import { getRegisteredProviders, runAIAnalysis } from './server/aiAdapters.ts';
import { envDataStore } from './server/envDataStore.ts';
import { createEnvDataRouter } from './server/envDataRoutes.ts';
import { createStressTestRouter } from './server/stressTestRoutes.ts';
import { stressTestStore } from './server/stressTestStore.ts';
import { createDecisionIntelRouter } from './server/decisionIntelRoutes.ts';
import { experimentStore } from './server/experimentStore.ts';
import { predictiveStore } from './server/predictiveStore.ts';
import { stateStore } from './server/stateStore.ts';
import type { AdaptionWildfireContext } from './src/types/adaption.ts';
import { createMultiSeedRouter } from './server/multiSeedRoutes.ts';
import {
  buildDefaultExperimentConfig,
  runControlledExperiment,
} from './src/optimization/experimentRunner.ts';
import {
  OPTIMIZATION_METHODOLOGY_SPEC,
  type ExperimentConfig,
  type ExperimentRecord,
} from './src/optimization/types.ts';
import {
  DEFAULT_COORDINATION_CONFIG,
  computeCoordinationMetrics,
} from './src/agents/agentEngine.ts';
import { buildAdaptionContextPayload } from './src/lib/adaptionContext.ts';
import { extractGridFeatures } from './src/predictive/featureEngineering.ts';
import { parseRawDataset, preprocessDataset } from './src/predictive/preprocessing.ts';
import { trainRandomForestModel } from './src/predictive/randomForest.ts';
import { predictGridRisk } from './src/predictive/riskPredictor.ts';
import type {
  MissingValueStrategy,
  RandomForestConfig,
} from './src/predictive/types.ts';
import type {
  AIProviderId,
  EnvironmentalParams,
  FirefightingUnit,
  PersistedAgentCoordinationSummary,
  SectorRiskSummary,
  SimulationMetrics,
  TerrainPresetId,
  WildfireIncident,
} from './src/types/fireline.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const app = express();

app.use(express.json({ limit: '10mb' }));

// Health check
app.get('/api/health', (_req, res) => {
  res.json({
    status: 'ok',
    service: 'the-fireline-backend',
    timestamp: new Date().toISOString(),
  });
});

// Aggregated command center overview
app.get('/api/overview', (_req, res) => {
  const st = stateStore.getState();
  const baseGrid = generateTerrainGrid(st.presetId);
  const risk = computeIgnitionRiskField(baseGrid, st.params);
  const highRiskSectors = computeSectorRiskSummaries(baseGrid, risk);

  res.json({
    incidents: st.incidents,
    resources: st.resources,
    agentCoordination: st.agentCoordination,
    metrics: st.lastSimulationMetrics,
    params: st.params,
    presetId: st.presetId,
    highRiskSectors,
    lastUpdatedAt: st.lastUpdatedAt,
    dataNotice:
      'Spatial spread metrics reflect the built-in heuristic 64×64 cellular automaton demonstration model. Secondary watch incidents are illustrative records.',
  });
});

// Sync live simulation parameters/metrics and canonical fleet state from client runner
app.post('/api/simulation/sync', (req, res) => {
  const body = req.body as {
    presetId?: TerrainPresetId;
    params?: EnvironmentalParams;
    metrics?: SimulationMetrics;
    resources?: FirefightingUnit[];
    agentCoordination?: PersistedAgentCoordinationSummary;
  };
  const updated = stateStore.updateSimulationSync({
    presetId: body.presetId,
    params: body.params,
    metrics: body.metrics,
    resources: body.resources,
    agentCoordination: body.agentCoordination,
  });
  res.json({
    ok: true,
    lastUpdatedAt: updated.lastUpdatedAt,
    metrics: updated.lastSimulationMetrics,
  });
});

// Reset server demo records
app.post('/api/simulation/reset-store', (_req, res) => {
  const reset = stateStore.resetDemoState();
  res.json({ ok: true, state: reset });
});

// Incidents CRUD
app.get('/api/incidents', (_req, res) => {
  res.json({ incidents: stateStore.getState().incidents });
});

app.post('/api/incidents', (req, res) => {
  const body = req.body as Partial<WildfireIncident>;
  if (!body.name || typeof body.name !== 'string') {
    res.status(400).json({ error: 'Incident name is required.' });
    return;
  }
  const inc: WildfireIncident = {
    id: `INC-${Math.floor(2500 + Math.random() * 700)}`,
    name: body.name.trim().slice(0, 80),
    sector: (body.sector ?? 'NW Highland Timber').trim(),
    status: body.status ?? 'monitoring',
    severity: body.severity ?? 'moderate',
    ignitionCell: body.ignitionCell ?? { x: 20, y: 20 },
    areaHa: Number(body.areaHa ?? 1),
    containmentPct: Number(body.containmentPct ?? 0),
    detectedAt: new Date().toISOString(),
    notes: (body.notes ?? 'Operator-logged incident watch item.').trim(),
    dataOrigin: 'illustrative_scenario',
  };
  stateStore.addIncident(inc);
  res.status(201).json({ incident: inc });
});

app.patch('/api/incidents/:id', (req, res) => {
  const patch = req.body as Partial<WildfireIncident>;
  const allowed: Partial<WildfireIncident> = {};
  if (patch.status) allowed.status = patch.status;
  if (patch.severity) allowed.severity = patch.severity;
  if (typeof patch.containmentPct === 'number') {
    allowed.containmentPct = Math.max(0, Math.min(100, Math.round(patch.containmentPct)));
  }
  if (typeof patch.notes === 'string') allowed.notes = patch.notes.slice(0, 400);

  const updated = stateStore.updateIncident(req.params.id, allowed);
  if (!updated) {
    res.status(404).json({ error: 'Incident not found.' });
    return;
  }
  res.json({ incident: updated });
});

// Resources
app.get('/api/resources', (_req, res) => {
  res.json({ resources: stateStore.getState().resources });
});

app.post('/api/resources/:id/deploy', (req, res) => {
  const { targetX, targetY, incidentId } = req.body as {
    targetX?: number;
    targetY?: number;
    incidentId?: string | null;
  };
  if (typeof targetX !== 'number' || typeof targetY !== 'number') {
    res.status(400).json({ error: 'Valid numeric targetX and targetY coordinates (0–63) are required.' });
    return;
  }
  const updated = stateStore.deployUnit(req.params.id, { targetX, targetY, incidentId });
  if (!updated) {
    res.status(404).json({ error: 'Firefighting unit not found.' });
    return;
  }
  res.json({ unit: updated });
});

app.post('/api/resources/:id/recall', (req, res) => {
  const updated = stateStore.recallUnit(req.params.id);
  if (!updated) {
    res.status(404).json({ error: 'Firefighting unit not found.' });
    return;
  }
  res.json({ unit: updated });
});

// Predictive report (server computes fresh deterministic report for current preset/params)
app.get('/api/predictions', (_req, res) => {
  const st = stateStore.getState();
  const grid = generateTerrainGrid(st.presetId);
  const report = buildPredictiveReport(grid, st.params);
  res.json(report);
});

// Predictive Wildfire Intelligence — Dataset Ingestion, Preprocessing & Random Forest ML
app.get('/api/predictive/state', (_req, res) => {
  const pState = predictiveStore.getState();
  res.json({
    model: pState.model,
    datasetReport: pState.datasetReport,
    historicalGrid: pState.historicalGrid,
    lastUpdatedAt: pState.lastUpdatedAt,
  });
});

app.post('/api/predictive/dataset', (req, res) => {
  try {
    const body = req.body as {
      content?: string;
      format?: 'csv' | 'json';
      sourceName?: string;
      missingValueStrategy?: MissingValueStrategy;
      dataClassification?: 'user_uploaded' | 'synthetic_template_demo' | 'unknown';
    };

    if (!body.content || typeof body.content !== 'string') {
      res.status(400).json({ error: 'Dataset content string (CSV or JSON) is required.' });
      return;
    }

    const format = body.format === 'json' ? 'json' : 'csv';
    const rawRows = parseRawDataset(body.content, format);
    const preprocessed = preprocessDataset({
      rawRows,
      sourceName: (body.sourceName ?? `uploaded_dataset.${format}`).slice(0, 120),
      format,
      missingValueStrategy: body.missingValueStrategy === 'reject_row' ? 'reject_row' : 'impute_median',
      dataClassification:
        body.dataClassification === 'synthetic_template_demo' ||
        body.dataClassification === 'user_uploaded'
          ? body.dataClassification
          : 'unknown',
    });

    const saved = predictiveStore.saveDataset(preprocessed.report, preprocessed.records);
    res.json({
      ok: true,
      datasetReport: saved.datasetReport,
      historicalGrid: saved.historicalGrid,
      lastUpdatedAt: saved.lastUpdatedAt,
    });
  } catch (err) {
    res.status(400).json({
      error: err instanceof Error ? err.message : 'Unable to parse or preprocess dataset.',
    });
  }
});

app.post('/api/predictive/train', (req, res) => {
  try {
    const pState = predictiveStore.getState();
    if (!pState.datasetReport || pState.preparedRecords.length === 0) {
      res.status(400).json({
        error: 'Upload and preprocess a labelled CSV or JSON dataset before training a Random Forest model.',
      });
      return;
    }

    const body = req.body as { config?: Partial<RandomForestConfig> };
    const model = trainRandomForestModel({
      records: pState.preparedRecords,
      datasetSourceName: pState.datasetReport.sourceName,
      datasetClassification: pState.datasetReport.dataClassification,
      config: body.config,
    });

    const saved = predictiveStore.saveModel(model);
    res.json({
      ok: true,
      model: saved.model,
      lastUpdatedAt: saved.lastUpdatedAt,
    });
  } catch (err) {
    res.status(400).json({
      error: err instanceof Error ? err.message : 'Random Forest training failed.',
    });
  }
});

app.delete('/api/predictive/model', (_req, res) => {
  const saved = predictiveStore.clearModel();
  res.json({ ok: true, model: saved.model, lastUpdatedAt: saved.lastUpdatedAt });
});

app.delete('/api/predictive/dataset', (_req, res) => {
  const saved = predictiveStore.clearDatasetAndModel();
  res.json({
    ok: true,
    model: saved.model,
    datasetReport: saved.datasetReport,
    historicalGrid: saved.historicalGrid,
  });
});

// Multi-Agent Coordination server diagnostic / planning endpoint (strictly read-only)
app.get('/api/agents/spec', async (_req, res) => {
  const { AGENT_MODEL_SPEC } = await import('./src/agents/types.ts');
  const {
    PRESET_STATIONS,
    createDefaultAgents,
    resolveFleetBasesForGrid,
  } = await import('./src/agents/agentEngine.ts');
  const st = stateStore.getState();
  const activePreset = st.presetId;
  const activeSeed = st.agentCoordination?.seed;
  const grid = generateTerrainGrid(activePreset, activeSeed);
  const defaultAgents = createDefaultAgents(activePreset, grid);
  const activeFleet = resolveFleetBasesForGrid(
    st.resources.map((u) => ({
      ...u,
      position: { ...u.position },
      basePosition: { ...u.basePosition },
      path: u.path.map((p) => ({ ...p })),
      assignedTarget: u.assignedTarget ? { ...u.assignedTarget } : null,
    })),
    grid,
    { presetId: activePreset, repositionUnits: false }
  );
  res.json({
    spec: AGENT_MODEL_SPEC,
    presetId: activePreset,
    seed: grid.seed,
    stations: PRESET_STATIONS[activePreset],
    defaultAgents,
    activeFleet,
  });
});

// Resource Optimisation & Performance Evaluation endpoints (strictly read-only)
app.get('/api/experiments/spec', (_req, res) => {
  const st = stateStore.getState();
  const activePreset = st.presetId;
  const activeSeed = st.agentCoordination?.seed ?? PRESET_META[activePreset].defaultSeed;
  res.json({
    spec: OPTIMIZATION_METHODOLOGY_SPEC,
    presetId: activePreset,
    defaultConfig: buildDefaultExperimentConfig({
      name: `${PRESET_META[activePreset].name} Controlled Benchmark`,
      presetId: activePreset,
      seed: activeSeed,
      params: st.params,
    }),
  });
});

app.get('/api/experiments', (_req, res) => {
  const store = experimentStore.list();
  res.json({
    experiments: store.experiments,
    lastUpdatedAt: store.lastUpdatedAt,
  });
});

app.post('/api/experiments', (req, res) => {
  try {
    const body = req.body as { config?: ExperimentConfig; record?: ExperimentRecord };

    if (body.config && typeof body.config === 'object') {
      if (!Array.isArray(body.config.agents) || body.config.agents.filter((a) => a.enabled).length === 0) {
        res.status(400).json({ error: 'At least one firefighting agent must be enabled to run an experiment.' });
        return;
      }
      const pState = predictiveStore.getState();
      const record = runControlledExperiment(body.config, {
        historicalGrid: pState.historicalGrid,
        trainedModel: pState.model,
      });
      const updated = experimentStore.add(record);
      res.status(201).json({
        ok: true,
        experiment: record,
        experiments: updated.experiments,
        lastUpdatedAt: updated.lastUpdatedAt,
      });
      return;
    }

    if (body.record && typeof body.record === 'object' && typeof body.record.id === 'string') {
      const updated = experimentStore.add(body.record);
      res.status(201).json({
        ok: true,
        experiment: body.record,
        experiments: updated.experiments,
        lastUpdatedAt: updated.lastUpdatedAt,
      });
      return;
    }

    res.status(400).json({ error: 'Provide a valid experiment config to execute or completed record to save.' });
  } catch (err) {
    res.status(400).json({
      error: err instanceof Error ? err.message : 'Unable to execute controlled experiment.',
    });
  }
});

// Multi-seed paired batch experiment persistence endpoints (registered before /:id)
app.use('/api/experiments/multi-seed', createMultiSeedRouter(experimentStore));

// Stage F3 Environmental Data & Offline Scenario asset endpoints
app.use('/api/env-data', createEnvDataRouter(envDataStore));

// Stage F5 Scenario Stress Testing & Robustness endpoints
app.use('/api/stress-tests', createStressTestRouter(stressTestStore, predictiveStore));

// Stage F6 Explainable Decision Intelligence read-only evidence endpoint
app.use('/api/decision-intel', createDecisionIntelRouter(experimentStore, stressTestStore));

app.delete('/api/experiments/:id', (req, res) => {
  const result = experimentStore.remove(req.params.id);
  if (!result.deleted) {
    res.status(404).json({ error: 'Experiment record not found.' });
    return;
  }
  res.json({
    ok: true,
    experiments: result.state.experiments,
    lastUpdatedAt: result.state.lastUpdatedAt,
  });
});

app.delete('/api/experiments', (_req, res) => {
  const cleared = experimentStore.clear();
  res.json({
    ok: true,
    experiments: cleared.experiments,
    lastUpdatedAt: cleared.lastUpdatedAt,
  });
});

// Modular Adaption AI Integration endpoints (credentials strictly server-side)
app.get('/api/adaption/status', (_req, res) => {
  res.json({
    status: getAdaptionStatus(),
    logsCount: adaptionLogStore.list().logs.length,
  });
});

app.get('/api/adaption/logs', (_req, res) => {
  const store = adaptionLogStore.list();
  res.json({
    logs: store.logs,
    lastUpdatedAt: store.lastUpdatedAt,
  });
});

app.post('/api/adaption/analyze', async (req, res) => {
  const body = req.body as {
    context?: AdaptionWildfireContext;
    allowFallback?: boolean;
  };

  if (
    !body.context ||
    typeof body.context !== 'object' ||
    !body.context.simulation ||
    !body.context.predictive ||
    !body.context.multiAgent ||
    !body.context.optimizationAndEvaluation
  ) {
    res.status(400).json({
      error:
        'Structured wildfire context containing simulation, predictive, multiAgent, and optimizationAndEvaluation sections is required.',
    });
    return;
  }

  const sanitizedContext: AdaptionWildfireContext = {
    ...body.context,
    schemaVersion: '1.0',
    focusTopic:
      typeof body.context.focusTopic === 'string' && body.context.focusTopic.trim().length > 0
        ? body.context.focusTopic.trim().slice(0, 300)
        : 'Wildfire situation assessment and containment strategy',
  };

  const allowFallback = body.allowFallback !== false;
  const result = await executeAdaptionAnalysis({
    context: sanitizedContext,
    allowFallback,
  });

  const saved = adaptionLogStore.add(result.logEntry);

  if (!result.ok) {
    const httpStatus =
      result.errorCode === 'ADAPTION_NOT_CONFIGURED'
        ? 503
        : result.errorCode === 'ADAPTION_RATE_LIMITED'
          ? 429
          : result.errorCode === 'ADAPTION_TIMEOUT'
            ? 504
            : 502;
    res.status(httpStatus).json({
      ok: false,
      errorCode: result.errorCode,
      errorMessage: result.errorMessage,
      logEntry: result.logEntry,
      logs: saved.logs,
    });
    return;
  }

  res.json({
    ok: true,
    logEntry: result.logEntry,
    logs: saved.logs,
  });
});

app.delete('/api/adaption/logs', (_req, res) => {
  const cleared = adaptionLogStore.clear();
  res.json({
    ok: true,
    logs: cleared.logs,
    lastUpdatedAt: cleared.lastUpdatedAt,
  });
});

// Modular AI Intelligence endpoints
app.get('/api/ai/providers', (_req, res) => {
  res.json({
    providers: getRegisteredProviders(),
    history: stateStore.getState().aiHistory,
  });
});

app.get('/api/ai/history', (_req, res) => {
  res.json({ history: stateStore.getState().aiHistory });
});

app.post('/api/ai/analyze', async (req, res) => {
  const body = req.body as {
    providerId?: AIProviderId;
    focusTopic?: string;
    metrics?: SimulationMetrics;
    params?: EnvironmentalParams;
    sectors?: SectorRiskSummary[];
    allowFallback?: boolean;
  };

  const st = stateStore.getState();
  const providerId: AIProviderId = body.providerId ?? 'deterministic_brief';
  const focusTopic = (body.focusTopic ?? 'Active perimeter containment & downwind risk').trim().slice(0, 200);

  // Limitation: PersistedAppState does not store live client cell arrays or custom seeds,
  // so this route regenerates the preset's default-seed terrain grid rather than guaranteeing
  // cell-for-cell equivalence with an active client run.
  const baseGrid = generateTerrainGrid(st.presetId);
  const params = body.params ?? st.params;
  const risk = computeIgnitionRiskField(baseGrid, params);
  const sectors = body.sectors ?? computeSectorRiskSummaries(baseGrid, risk);
  const metrics = body.metrics ?? computeSimulationMetrics(baseGrid, params, st.lastSimulationMetrics.tick, 0, risk);

  let adaptionContext: AdaptionWildfireContext | undefined;
  if (providerId === 'adaption_ai') {
    const pState = predictiveStore.getState();
    const { vectors } = extractGridFeatures(baseGrid, params, pState.historicalGrid);
    const predictionSummary = predictGridRisk(baseGrid, vectors, pState.model);
    const latestExperiment = experimentStore.list().experiments[0] ?? null;
    const coord = st.agentCoordination;
    const agentConfig = {
      ...DEFAULT_COORDINATION_CONFIG,
      ...(coord
        ? {
            autonomousEnabled: coord.autonomousEnabled,
            seed: coord.seed,
            minTargetSpacing: coord.minTargetSpacing,
            refillThresholdPct: coord.refillThresholdPct,
            refillRatePerStep: coord.refillRatePerStep,
            reassignmentThresholdPct:
              coord.reassignmentThresholdPct ?? DEFAULT_COORDINATION_CONFIG.reassignmentThresholdPct,
          }
        : {}),
    };
    const agentState = {
      agents: st.resources,
      priorityTargets: coord?.priorityTargets ?? [],
      recentEvents: coord?.recentEvents ?? [],
      metrics: computeCoordinationMetrics(st.resources, coord?.priorityTargets ?? []),
      config: agentConfig,
    };

    adaptionContext = buildAdaptionContextPayload({
      focusTopic,
      presetId: st.presetId,
      seed: baseGrid.seed,
      params,
      metrics,
      sectors,
      predictionSummary,
      trainedModel: pState.model,
      datasetReport: pState.datasetReport,
      agentState,
      latestExperiment,
      grid: baseGrid,
      historicalGrid: pState.historicalGrid,
      gridProvenance: {
        source: 'server_default_seed_reconstruction',
        isExactLiveClientGrid: false,
        note: 'Reconstructed on the server using the preset default seed because live client cell arrays and custom seeds are not stored; cell-level state may differ from the active client simulation.',
      },
    });
  }

  const result = await runAIAnalysis({
    providerId,
    focusTopic,
    metrics,
    params,
    sectors,
    units: st.resources,
    adaptionContext,
    allowFallback: body.allowFallback === true,
  });

  if (!result.ok) {
    const status =
      result.errorCode === 'ADAPTION_NOT_CONFIGURED' || result.errorCode === 'GEMINI_KEY_MISSING'
        ? 503
        : result.errorCode === 'ADAPTION_RATE_LIMITED'
          ? 429
          : result.errorCode === 'ADAPTION_TIMEOUT'
            ? 504
            : 502;
    res.status(status).json(result);
    return;
  }

  if (result.entry) {
    stateStore.addAIAnalysis(result.entry);
  }
  res.json(result);
});

async function startServer() {
  const isProd = process.env.NODE_ENV === 'production';

  if (isProd) {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`THE FIRELINE server running on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start THE FIRELINE server:', err);
  process.exit(1);
});
