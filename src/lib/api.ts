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
    dataClassification?: 'user_uploaded' | 'synthetic_template_demo' | 'unknown';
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
};
