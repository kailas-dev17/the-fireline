import { parentPort, workerData } from 'node:worker_threads';
import { trainCal01Phase3LeakageFreeModel } from '../src/predictive/blackoutCalibrationTrainer.ts';
import type {
  DatasetQualityReport,
  FeatureNormalizationStat,
  RandomForestConfig,
  TrainedRandomForestModel,
} from '../src/predictive/types.ts';

export interface Cal01TrainingWorkerInput {
  config?: Partial<RandomForestConfig>;
  classWeighting?: 'none' | 'inverse_frequency_balanced';
  legacyPhase2Model?: TrainedRandomForestModel | null;
}

export type Cal01TrainingWorkerOutput =
  | {
      ok: true;
      model: TrainedRandomForestModel;
      datasetReport: DatasetQualityReport;
      durationMs: number;
    }
  | {
      ok: false;
      error: string;
    };

function buildDatasetSummaryReport(
  model: TrainedRandomForestModel,
  excludedLateThermalTotal: number,
  excludedLateWeatherTotal: number
): DatasetQualityReport {
  const report = model.cal01Report!;
  const featureStats: FeatureNormalizationStat[] = model.featureNames.map(
    (f) => model.normalizationStats[f]
  );
  const fwd3 = report.forwardThreeWay;

  return {
    sourceName: model.datasetSourceName,
    format: 'csv',
    uploadedAt: model.trainedAt,
    dataClassification: 'blackout_cal01_calibration',
    missingValueStrategy: 'impute_median',
    totalRows: report.cohortSize,
    validRows: report.cohortSize,
    repairedRows: 0,
    rejectedRows: 0,
    duplicateRows: 0,
    outlierRows: featureStats.reduce((sum, s) => sum + (s?.outlierCount ?? 0), 0),
    labelledRows: report.cohortSize,
    unlabelledRows: 0,
    hasHistoricalColumn: false,
    hasCoordinateColumns: true,
    classDistribution: report.classDistribution,
    featureStats,
    issuesSample: [],
    totalIssuesCount: 0,
    canTrainModel: true,
    readinessNotes: [
      `Built ${report.cohortSize.toLocaleString()} causal CAL01 unburned burnable rows across checkpoints ${report.checkpoints.join(', ')} using Phase 3 leakage-free nested B2/B3/B4 calibration.`,
      `Enforced available_step <= cutoff_step (excluded ${excludedLateThermalTotal.toLocaleString()} late thermal and ${excludedLateWeatherTotal.toLocaleString()} late weather packet checks).`,
      `Dataset fingerprint: ${report.datasetFingerprint ? report.datasetFingerprint.slice(0, 16) : 'unavailable'} · Unique restricted B2/B3 fits: ${report.nestedPipelineStats?.uniqueRestrictedB2B3Fits ?? 'N/A'} · B4 fits: ${report.nestedPipelineStats?.uniqueRestrictedB4Fits ?? 'N/A'}.`,
      fwd3
        ? `Forward-only 3-way split: train [${fwd3.trainCheckpoints.join(', ')}] (telemetry ≤ ${fwd3.maxCalibrationTelemetryStep}) → val [${fwd3.validationCheckpoint}] selected rule "${fwd3.selectedDecisionRule}" → untouched test [${fwd3.testCheckpoint}].`
        : 'Forward-only validation split recorded in CAL01 report.',
      'Trained on 6 causal weather + B3 fire-front features only. Terrain, vegetation, moisture, and history rasters are unavailable in BLACKOUT.',
      'CRITICAL has 0 training examples and remains reserved for the deterministic active-burning rule at inference.',
      'Raw 12,520 training rows are intentionally not persisted into predictive-state.json; re-run Phase 3 training to rebuild deterministically.',
    ],
  };
}

if (parentPort) {
  const start = Date.now();
  try {
    const input = (workerData ?? {}) as Cal01TrainingWorkerInput;
    const trained = trainCal01Phase3LeakageFreeModel({
      config: input.config,
      classWeighting: input.classWeighting,
      legacyPhase2Model: input.legacyPhase2Model ?? null,
    });
    const datasetReport = buildDatasetSummaryReport(
      trained.model,
      trained.excludedLateThermalTotal,
      trained.excludedLateWeatherTotal
    );

    const payload: Cal01TrainingWorkerOutput = {
      ok: true,
      model: trained.model,
      datasetReport,
      durationMs: Date.now() - start,
    };
    parentPort.postMessage(payload);
  } catch (err) {
    const payload: Cal01TrainingWorkerOutput = {
      ok: false,
      error: err instanceof Error ? err.message : 'CAL01 Phase 3 Random Forest worker failed.',
    };
    parentPort.postMessage(payload);
  }
}
