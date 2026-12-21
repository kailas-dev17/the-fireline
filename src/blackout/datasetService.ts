import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { getEligibleObservations, ingestBlackoutDataset } from './ingestion.ts';
import {
  BLACKOUT_DATASET_FILES,
  type BlackoutDatasetBundle,
  type BlackoutFileKey,
  type BlackoutProvenance,
  type BlackoutQualityReport,
  type BlackoutRawFileMap,
  type CalibrationTruthRecord,
  type CheckpointRecord,
  type EligibleObservationsResult,
  type ScenarioCatalogRecord,
  type SensorSourceRecord,
} from './types.ts';

export const DEFAULT_BLACKOUT_DIR = path.resolve(process.cwd(), 'datasets', 'blackout');

export interface BlackoutDatasetService {
  readonly dataset: BlackoutDatasetBundle;
  getProvenance(): BlackoutProvenance;
  getQualityReport(): BlackoutQualityReport;
  getSensorSources(): SensorSourceRecord[];
  getScenarios(): ScenarioCatalogRecord[];
  getScenario(scenarioId: string): ScenarioCatalogRecord | undefined;
  getCheckpoints(scenarioId?: string): CheckpointRecord[];
  getCalibrationTruth(scenarioId?: string, cutoffStep?: number): CalibrationTruthRecord[];
  getEligibleObservations(scenarioId: string, cutoffStep: number): EligibleObservationsResult;
}

export function createBlackoutDatasetService(
  bundle: BlackoutDatasetBundle
): BlackoutDatasetService {
  return {
    dataset: bundle,
    getProvenance: () => bundle.provenance,
    getQualityReport: () => bundle.qualityReport,
    getSensorSources: () => bundle.sensorSources,
    getScenarios: () => bundle.scenarios,
    getScenario: (scenarioId: string) =>
      bundle.scenarios.find((s) => s.scenario_id === scenarioId),
    getCheckpoints: (scenarioId?: string) =>
      scenarioId
        ? bundle.checkpoints.filter((c) => c.scenario_id === scenarioId)
        : bundle.checkpoints,
    getCalibrationTruth: (scenarioId?: string, cutoffStep?: number) =>
      bundle.calibrationTruth.filter((t) => {
        if (scenarioId !== undefined && t.scenario_id !== scenarioId) return false;
        if (cutoffStep !== undefined && t.cutoff_step !== cutoffStep) return false;
        return true;
      }),
    getEligibleObservations: (scenarioId: string, cutoffStep: number) =>
      getEligibleObservations(bundle, scenarioId, cutoffStep),
  };
}

/**
 * Loads and validates all six supplied BLACKOUT CSV files from a local directory.
 * Strictly offline (no network requests). Fails loudly with missing filenames if
 * the supplied directory or any required CSV is absent — never fabricates data.
 */
export function loadBlackoutDatasetFromDir(
  dirPath: string = DEFAULT_BLACKOUT_DIR,
  options?: { loadedAtIso?: string | null }
): BlackoutDatasetService {
  if (!fs.existsSync(dirPath)) {
    throw new Error(
      `BLACKOUT dataset directory not found: ${dirPath}. Place the six supplied CSV files (${Object.values(BLACKOUT_DATASET_FILES).join(', ')}) under datasets/blackout/.`
    );
  }

  const keys = Object.keys(BLACKOUT_DATASET_FILES) as BlackoutFileKey[];
  const missingFiles: string[] = [];
  for (const key of keys) {
    const filePath = path.join(dirPath, BLACKOUT_DATASET_FILES[key]);
    if (!fs.existsSync(filePath)) {
      missingFiles.push(BLACKOUT_DATASET_FILES[key]);
    }
  }
  if (missingFiles.length > 0) {
    throw new Error(
      `Missing required BLACKOUT CSV file(s) in ${dirPath}: ${missingFiles.join(', ')}.`
    );
  }

  const rawFiles = {} as BlackoutRawFileMap;
  const fileHashes: Partial<Record<BlackoutFileKey, string>> = {};
  for (const key of keys) {
    const filePath = path.join(dirPath, BLACKOUT_DATASET_FILES[key]);
    const content = fs.readFileSync(filePath, 'utf8');
    rawFiles[key] = content;
    fileHashes[key] = crypto.createHash('sha256').update(content, 'utf8').digest('hex');
  }

  const bundle = ingestBlackoutDataset(rawFiles, {
    sourceDirectory: dirPath,
    dataOrigin: 'supplied_local_csv',
    loadedAtIso: options?.loadedAtIso ?? null,
    fileHashes,
  });

  return createBlackoutDatasetService(bundle);
}

/**
 * In-memory offline loader (useful for tests and browser uploads without filesystem I/O).
 */
export function loadBlackoutDatasetFromContents(
  rawFiles: BlackoutRawFileMap,
  options?: { loadedAtIso?: string | null }
): BlackoutDatasetService {
  const fileHashes: Partial<Record<BlackoutFileKey, string>> = {};
  for (const key of Object.keys(BLACKOUT_DATASET_FILES) as BlackoutFileKey[]) {
    fileHashes[key] = crypto.createHash('sha256').update(rawFiles[key], 'utf8').digest('hex');
  }
  const bundle = ingestBlackoutDataset(rawFiles, {
    sourceDirectory: null,
    dataOrigin: 'in_memory_input',
    loadedAtIso: options?.loadedAtIso ?? null,
    fileHashes,
  });
  return createBlackoutDatasetService(bundle);
}
