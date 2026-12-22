import type {
  AdaptionRequestLogEntry,
  AdaptionStatusSnapshot,
  AdaptionWildfireContext,
} from '../types/adaption';
import type {
  EnvDatasetAsset,
  OfflineScenarioAsset,
} from '../envData/types';
import type {
  ExperimentConfig,
  ExperimentRecord,
  MultiSeedExperimentRecord,
} from '../optimization/types';
import type {
  StressScenarioCategory,
  StressTestBatchRecord,
} from '../stressTesting/types';
import type { PersistedEvidencePayload } from '../decisionIntel/types';
import type {
  B5ExecutionStatus,
  B5UnifiedEvaluationBundle,
} from '../blackout/b5Types';
import type {
  BlackoutIntelligenceApiError,
  BlackoutIntelligenceCatalogResponse,
  BlackoutIntelligenceCellResponse,
  BlackoutIntelligenceCheckpointResponse,
} from '../blackout/b34ViewTypes';
import type {
  DatasetQualityReport,
  MissingValueStrategy,
  RandomForestConfig,
  TrainedRandomForestModel,
} from '../predictive/types';
import type {
  AIAnalysisEntry,
  AIProviderId,
  AIProviderInfo,
  EnvironmentalParams,
  FirefightingUnit,
  FirelineOverviewResponse,
  PersistedAgentCoordinationSummary,
  PredictiveReport,
  SectorRiskSummary,
  SimulationMetrics,
  TerrainPresetId,
  WildfireIncident,
} from '../types/fireline';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    ...init,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error((data as { errorMessage?: string; error?: string }).errorMessage ?? (data as { error?: string }).error ?? `Request failed (${res.status})`) as Error & {
      status?: number;
      payload?: unknown;
    };
    err.status = res.status;
    err.payload = data;
    throw err;
  }
  return data as T;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function createBlackoutApiError(
  message: string,
  status: number,
  code?: string,
  payload?: unknown
): BlackoutIntelligenceApiError {
  const err = new Error(message) as BlackoutIntelligenceApiError;
  err.status = status;
  if (code) {
    err.code = code;
  }
  err.payload = payload;
  return err;
}

function validateCatalogResponse(data: unknown): data is BlackoutIntelligenceCatalogResponse {
  if (!isRecord(data)) return false;
  return (
    data.ok === true &&
    data.datasetAvailable === true &&
    isRecord(data.coordinateConvention) &&
    Array.isArray(data.scenarios) &&
    Array.isArray(data.sensorSources) &&
    isRecord(data.models) &&
    isRecord(data.models.b3) &&
    isRecord(data.models.b4) &&
    isRecord(data.cal01ValidationSummary) &&
    isRecord(data.provenance) &&
    isRecord(data.workerMetadata)
  );
}

function validateCheckpointResponse(
  data: unknown
): data is BlackoutIntelligenceCheckpointResponse {
  if (!isRecord(data)) return false;
  return (
    data.ok === true &&
    typeof data.scenarioId === 'string' &&
    typeof data.cutoffStep === 'number' &&
    isRecord(data.coordinateConvention) &&
    isRecord(data.weatherAtCutoff) &&
    isRecord(data.b3) &&
    isRecord(data.b3.summary) &&
    isRecord(data.b3.visualization) &&
    isRecord(data.b3.previouslyAffectedHeatmap) &&
    Array.isArray(data.b3.stateClassificationGrid) &&
    isRecord(data.b3.stateClassificationLegend) &&
    isRecord(data.b4) &&
    isRecord(data.b4.summary) &&
    isRecord(data.b4.visualization) &&
    Array.isArray(data.b4.vulnerableZones) &&
    Array.isArray(data.b4.quadrantSummaries) &&
    Array.isArray(data.b4.highUncertaintyPerimeterZones) &&
    isRecord(data.temporalIntegrity) &&
    isRecord(data.provenance) &&
    isRecord(data.cache)
  );
}

function validateCellResponse(data: unknown): data is BlackoutIntelligenceCellResponse {
  if (!isRecord(data)) return false;
  return (
    data.ok === true &&
    typeof data.scenarioId === 'string' &&
    typeof data.cutoffStep === 'number' &&
    isRecord(data.coordinate) &&
    typeof data.coordinate.x === 'number' &&
    typeof data.coordinate.y === 'number' &&
    typeof data.coordinate.index === 'number' &&
    isRecord(data.currentState) &&
    isRecord(data.spreadForecast) &&
    isRecord(data.temporalIntegrity) &&
    isRecord(data.provenance) &&
    isRecord(data.cache)
  );
}

async function requestBlackoutIntelligenceJson<T>(
  url: string,
  validator: (data: unknown) => data is T,
  endpointLabel: string
): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
  });

  if (!res.ok) {
    const errorPayload = await res.json().catch(() => null);
    const errorObj = isRecord(errorPayload) ? errorPayload : null;
    const message =
      (typeof errorObj?.errorMessage === 'string' && errorObj.errorMessage) ||
      (typeof errorObj?.error === 'string' && errorObj.error) ||
      `BLACKOUT intelligence ${endpointLabel} request failed (${res.status})`;
    const code = typeof errorObj?.code === 'string' ? errorObj.code : undefined;
    throw createBlackoutApiError(message, res.status, code, errorPayload ?? {});
  }

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw createBlackoutApiError(
      `Malformed JSON response from BLACKOUT intelligence ${endpointLabel} endpoint.`,
      res.status,
      'MALFORMED_RESPONSE'
    );
  }

  if (isRecord(data) && data.ok === false) {
    const message =
      (typeof data.errorMessage === 'string' && data.errorMessage) ||
      (typeof data.error === 'string' && data.error) ||
      `BLACKOUT intelligence ${endpointLabel} returned an error payload.`;
    const code = typeof data.code === 'string' ? data.code : 'INTERNAL_ERROR';
    throw createBlackoutApiError(message, res.status, code, data);
  }

  if (!validator(data)) {
    throw createBlackoutApiError(
      `Malformed or incomplete response payload from BLACKOUT intelligence ${endpointLabel} endpoint.`,
      res.status,
      'MALFORMED_RESPONSE',
      data
    );
  }

  return data;
}

export const firelineApi = {
  getOverview: () => requestJson<FirelineOverviewResponse>('/api/overview'),

  syncSimulation: (payload: {
    presetId?: TerrainPresetId;
    params?: EnvironmentalParams;
    metrics?: SimulationMetrics;
    resources?: FirefightingUnit[];
    agentCoordination?: PersistedAgentCoordinationSummary;
  }) =>
    requestJson<{ ok: boolean; lastUpdatedAt: string }>('/api/simulation/sync', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  resetStore: () =>
    requestJson<{ ok: boolean }>('/api/simulation/reset-store', { method: 'POST' }),

  createIncident: (payload: Partial<WildfireIncident>) =>
    requestJson<{ incident: WildfireIncident }>('/api/incidents', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  updateIncident: (id: string, patch: Partial<WildfireIncident>) =>
    requestJson<{ incident: WildfireIncident }>(`/api/incidents/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),

  deployUnit: (id: string, targetX: number, targetY: number, incidentId?: string) =>
    requestJson<{ unit: FirefightingUnit }>(`/api/resources/${encodeURIComponent(id)}/deploy`, {
      method: 'POST',
      body: JSON.stringify({ targetX, targetY, incidentId }),
    }),

  recallUnit: (id: string) =>
    requestJson<{ unit: FirefightingUnit }>(`/api/resources/${encodeURIComponent(id)}/recall`, {
      method: 'POST',
      body: JSON.stringify({}),
    }),

  getPredictions: () => requestJson<PredictiveReport>('/api/predictions'),

  getPredictiveState: () =>
    requestJson<{
      model: TrainedRandomForestModel | null;
      datasetReport: DatasetQualityReport | null;
      historicalGrid: number[] | null;
      lastUpdatedAt: string;
    }>('/api/predictive/state'),

  uploadPredictiveDataset: (payload: {
    content: string;
    format: 'csv' | 'json';
    sourceName: string;
    missingValueStrategy: MissingValueStrategy;
    dataClassification?: 'user_uploaded' | 'synthetic_template_demo' | 'blackout_cal01_calibration' | 'unknown';
  }) =>
    requestJson<{
      ok: boolean;
      datasetReport: DatasetQualityReport;
      historicalGrid: number[] | null;
      lastUpdatedAt: string;
    }>('/api/predictive/dataset', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  trainRandomForest: (config: Partial<RandomForestConfig>) =>
    requestJson<{
      ok: boolean;
      model: TrainedRandomForestModel;
      lastUpdatedAt: string;
    }>('/api/predictive/train', {
      method: 'POST',
      body: JSON.stringify({ config }),
    }),

  trainCal01RandomForest: (payload?: {
    config?: Partial<RandomForestConfig>;
    classWeighting?: 'none' | 'inverse_frequency_balanced';
  }) =>
    requestJson<{
      ok: boolean;
      model: TrainedRandomForestModel;
      datasetReport: DatasetQualityReport;
      durationMs: number;
      lastUpdatedAt: string;
    }>('/api/predictive/train-cal01', {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
    }),

  clearPredictiveModel: () =>
    requestJson<{ ok: boolean }>('/api/predictive/model', { method: 'DELETE' }),

  clearPredictiveDataset: () =>
    requestJson<{ ok: boolean }>('/api/predictive/dataset', { method: 'DELETE' }),

  getAIProviders: () =>
    requestJson<{ providers: AIProviderInfo[]; history: AIAnalysisEntry[] }>('/api/ai/providers'),

  runAIAnalysis: (payload: {
    providerId: AIProviderId;
    focusTopic: string;
    metrics: SimulationMetrics;
    params: EnvironmentalParams;
    sectors: SectorRiskSummary[];
  }) =>
    requestJson<{
      ok: boolean;
      entry?: AIAnalysisEntry;
      errorCode?: string;
      errorMessage?: string;
      adapterContract?: {
        targetProvider: string;
        expectedEndpoint: string;
        envVarExpected: string;
        samplePayload: Record<string, unknown>;
      };
    }>('/api/ai/analyze', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getExperiments: () =>
    requestJson<{
      experiments: ExperimentRecord[];
      lastUpdatedAt: string;
    }>('/api/experiments'),

  runExperiment: (config: ExperimentConfig) =>
    requestJson<{
      ok: boolean;
      experiment: ExperimentRecord;
      experiments: ExperimentRecord[];
      lastUpdatedAt: string;
    }>('/api/experiments', {
      method: 'POST',
      body: JSON.stringify({ config }),
    }),

  deleteExperiment: (id: string) =>
    requestJson<{
      ok: boolean;
      experiments: ExperimentRecord[];
      lastUpdatedAt: string;
    }>(`/api/experiments/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  clearExperiments: () =>
    requestJson<{
      ok: boolean;
      experiments: ExperimentRecord[];
      lastUpdatedAt: string;
    }>('/api/experiments', { method: 'DELETE' }),

  getMultiSeedExperiments: () =>
    requestJson<{
      multiSeedExperiments: MultiSeedExperimentRecord[];
      lastUpdatedAt: string;
    }>('/api/experiments/multi-seed'),

  saveMultiSeedExperiment: (record: MultiSeedExperimentRecord) =>
    requestJson<{
      ok: boolean;
      experiment: MultiSeedExperimentRecord;
      multiSeedExperiments: MultiSeedExperimentRecord[];
      lastUpdatedAt: string;
    }>('/api/experiments/multi-seed', {
      method: 'POST',
      body: JSON.stringify({ record }),
    }),

  deleteMultiSeedExperiment: (id: string) =>
    requestJson<{
      ok: boolean;
      multiSeedExperiments: MultiSeedExperimentRecord[];
      lastUpdatedAt: string;
    }>(`/api/experiments/multi-seed/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  clearMultiSeedExperiments: () =>
    requestJson<{
      ok: boolean;
      multiSeedExperiments: MultiSeedExperimentRecord[];
      lastUpdatedAt: string;
    }>('/api/experiments/multi-seed', { method: 'DELETE' }),

  getAdaptionStatus: () =>
    requestJson<{
      status: AdaptionStatusSnapshot;
      logsCount: number;
    }>('/api/adaption/status'),

  getAdaptionLogs: () =>
    requestJson<{
      logs: AdaptionRequestLogEntry[];
      lastUpdatedAt: string;
    }>('/api/adaption/logs'),

  runAdaptionAnalysis: (payload: {
    context: AdaptionWildfireContext;
    allowFallback: boolean;
  }) =>
    requestJson<{
      ok: boolean;
      logEntry: AdaptionRequestLogEntry;
      logs: AdaptionRequestLogEntry[];
      errorCode?: string;
      errorMessage?: string;
    }>('/api/adaption/analyze', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  clearAdaptionLogs: () =>
    requestJson<{
      ok: boolean;
      logs: AdaptionRequestLogEntry[];
      lastUpdatedAt: string;
    }>('/api/adaption/logs', { method: 'DELETE' }),

  getEnvDataState: () =>
    requestJson<{
      schemaVersion: number;
      datasets: EnvDatasetAsset[];
      scenarios: OfflineScenarioAsset[];
      lastUpdatedAt: string;
    }>('/api/env-data'),

  saveEnvDataset: (dataset: EnvDatasetAsset) =>
    requestJson<{
      ok: boolean;
      dataset: EnvDatasetAsset;
      datasets: EnvDatasetAsset[];
      lastUpdatedAt: string;
    }>('/api/env-data/datasets', {
      method: 'POST',
      body: JSON.stringify({ dataset }),
    }),

  deleteEnvDataset: (id: string) =>
    requestJson<{
      ok: boolean;
      datasets: EnvDatasetAsset[];
      lastUpdatedAt: string;
    }>(`/api/env-data/datasets/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  saveEnvScenario: (scenario: OfflineScenarioAsset) =>
    requestJson<{
      ok: boolean;
      scenario: OfflineScenarioAsset;
      scenarios: OfflineScenarioAsset[];
      lastUpdatedAt: string;
    }>('/api/env-data/scenarios', {
      method: 'POST',
      body: JSON.stringify({ scenario }),
    }),

  runEnvScenario: (id: string) =>
    requestJson<{
      ok: boolean;
      scenario: OfflineScenarioAsset;
      scenarios: OfflineScenarioAsset[];
      lastUpdatedAt: string;
    }>(`/api/env-data/scenarios/${encodeURIComponent(id)}/run`, { method: 'POST' }),

  deleteEnvScenario: (id: string) =>
    requestJson<{
      ok: boolean;
      scenarios: OfflineScenarioAsset[];
      lastUpdatedAt: string;
    }>(`/api/env-data/scenarios/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  getStressTests: () =>
    requestJson<{
      schemaVersion: number;
      batches: StressTestBatchRecord[];
      lastUpdatedAt: string;
      catalog: Array<{
        id: string;
        name: string;
        category: StressScenarioCategory;
        presetId: TerrainPresetId;
        fleetPreset: string;
        description: string;
      }>;
    }>('/api/stress-tests'),

  runStressSuite: (payload: {
    suiteType: StressScenarioCategory | 'full_suite';
    pairCount?: number;
    durationSteps?: number;
    name?: string;
  }) =>
    requestJson<{
      ok: boolean;
      batch: StressTestBatchRecord;
      batches: StressTestBatchRecord[];
      lastUpdatedAt: string;
    }>('/api/stress-tests/run', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  deleteStressBatch: (id: string) =>
    requestJson<{
      ok: boolean;
      batches: StressTestBatchRecord[];
      lastUpdatedAt: string;
    }>(`/api/stress-tests/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  getDecisionEvidence: () =>
    requestJson<PersistedEvidencePayload>('/api/decision-intel/evidence'),

  getBlackoutB5Status: () =>
    requestJson<{
      ok: boolean;
      datasetPresent: boolean;
      status: B5ExecutionStatus;
      runId: string | null;
      errorMessage: string | null;
      lastRunAtIso: string | null;
      durationMs: number | null;
      hasCachedResult: boolean;
    }>('/api/blackout/b5/status'),

  getBlackoutB5Evaluation: () =>
    requestJson<{
      ok: boolean;
      evaluation: B5UnifiedEvaluationBundle;
    }>('/api/blackout/b5/evaluation'),

  runBlackoutB5Evaluation: () =>
    requestJson<{
      ok: boolean;
      evaluation: B5UnifiedEvaluationBundle;
    }>('/api/blackout/b5/run', {
      method: 'POST',
      body: JSON.stringify({}),
    }),

  getBlackoutIntelligenceCatalog: (): Promise<BlackoutIntelligenceCatalogResponse> =>
    requestBlackoutIntelligenceJson<BlackoutIntelligenceCatalogResponse>(
      '/api/blackout/intelligence/catalog',
      validateCatalogResponse,
      'catalog'
    ),

  getBlackoutCheckpointView: (
    scenarioId: string,
    cutoffStep: number
  ): Promise<BlackoutIntelligenceCheckpointResponse> => {
    const params = new URLSearchParams({
      scenarioId,
      cutoffStep: String(cutoffStep),
    });
    return requestBlackoutIntelligenceJson<BlackoutIntelligenceCheckpointResponse>(
      `/api/blackout/intelligence/checkpoint?${params.toString()}`,
      validateCheckpointResponse,
      'checkpoint'
    );
  },

  getBlackoutCellDetail: (
    scenarioId: string,
    cutoffStep: number,
    x: number,
    y: number
  ): Promise<BlackoutIntelligenceCellResponse> => {
    const params = new URLSearchParams({
      scenarioId,
      cutoffStep: String(cutoffStep),
      x: String(x),
      y: String(y),
    });
    return requestBlackoutIntelligenceJson<BlackoutIntelligenceCellResponse>(
      `/api/blackout/intelligence/cell?${params.toString()}`,
      validateCellResponse,
      'cell'
    );
  },
};
