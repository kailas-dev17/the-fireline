import { Router } from 'express';
import { PRESET_META } from '../src/engine/gridInit.ts';
import {
  parseEnvDataset,
  validateAndCleanEnvDataset,
} from '../src/envData/ingestion.ts';
import { resolveScenarioInputsFromDataset } from '../src/envData/mapping.ts';
import { runOfflineScenarioSimulation } from '../src/envData/offlineRunner.ts';
import type {
  EnvDatasetAsset,
  EnvOriginClassification,
  EnvResolvedScenarioInputs,
  OfflineScenarioAsset,
} from '../src/envData/types.ts';
import {
  EnvDataStorageLimitError,
  MAX_ENV_DATASET_BYTES,
  type EnvDataStore,
} from './envDataStore.ts';

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

const VALID_ORIGINS: ReadonlySet<Exclude<EnvOriginClassification, 'missing'>> = new Set([
  'observed',
  'synthetic',
  'derived',
  'estimated_imputed',
  'unknown',
]);

export function createEnvDataRouter(store: EnvDataStore): Router {
  const router = Router();

  router.get('/', (_req, res) => {
    const state = store.list();
    res.json({
      schemaVersion: state.schemaVersion,
      datasets: state.datasets,
      scenarios: state.scenarios,
      lastUpdatedAt: state.lastUpdatedAt,
    });
  });

  router.post('/datasets', (req, res) => {
    try {
      const body = isRecord(req.body) ? req.body : {};
      const dataset = body.dataset;
      if (!isRecord(dataset)) {
        res.status(400).json({ error: 'Valid dataset object is required.' });
        return;
      }
      if (typeof dataset.id !== 'string' || dataset.id.trim().length === 0) {
        res.status(400).json({ error: 'dataset.id must be a non-empty string.' });
        return;
      }
      if (typeof dataset.rawContent !== 'string' || dataset.rawContent.trim().length === 0) {
        res.status(400).json({ error: 'dataset.rawContent must be a non-empty string.' });
        return;
      }
      if (Buffer.byteLength(dataset.rawContent, 'utf8') > MAX_ENV_DATASET_BYTES) {
        res.status(413).json({
          error: `Dataset exceeds ${(MAX_ENV_DATASET_BYTES / 1_000_000).toFixed(0)} MB limit for local asset storage.`,
        });
        return;
      }
      const format = dataset.format === 'json' ? 'json' : dataset.format === 'csv' ? 'csv' : null;
      if (!format) {
        res.status(400).json({ error: 'dataset.format must be "csv" or "json".' });
        return;
      }
      const origin = VALID_ORIGINS.has(dataset.originClassification as Exclude<EnvOriginClassification, 'missing'>)
        ? (dataset.originClassification as Exclude<EnvOriginClassification, 'missing'>)
        : 'unknown';

      // Re-parse & validate server-side to guarantee integrity & prevent fabricated quality reports
      const parsed = parseEnvDataset({
        content: dataset.rawContent,
        format,
        sourceName:
          typeof dataset.originalFilename === 'string' && dataset.originalFilename.trim()
            ? dataset.originalFilename.trim().slice(0, 140)
            : `dataset.${format}`,
        datasetId: dataset.id.trim().slice(0, 80),
        importedAtIso:
          typeof dataset.importedAtIso === 'string' && Number.isFinite(Date.parse(dataset.importedAtIso))
            ? dataset.importedAtIso
            : new Date().toISOString(),
      });
      const mappings = Array.isArray(dataset.mappingConfig)
        ? (dataset.mappingConfig as EnvDatasetAsset['mappingConfig'])
        : parsed.suggestedMappings;
      const missingValuePolicy =
        dataset.missingValuePolicy === 'impute_median' ? 'impute_median' : 'flag_only';
      const validated = validateAndCleanEnvDataset({
        parsed,
        mappings,
        missingValuePolicy,
        originClassification: origin,
        sourceDescription:
          typeof dataset.sourceDescription === 'string'
            ? dataset.sourceDescription.slice(0, 300)
            : undefined,
      });

      const asset: EnvDatasetAsset = {
        id: parsed.datasetId,
        name:
          typeof dataset.name === 'string' && dataset.name.trim()
            ? dataset.name.trim().slice(0, 120)
            : parsed.sourceName,
        originalFilename: parsed.sourceName,
        format,
        sourceDescription: validated.provenance.sourceDescription,
        originClassification: origin,
        importedAtIso: parsed.importedAtIso,
        rawContent: dataset.rawContent,
        recordCount: validated.records.length,
        mappingConfig: mappings,
        missingValuePolicy,
        qualityReport: validated.qualityReport,
        provenance: validated.provenance,
      };

      const next = store.upsertDataset(asset);
      res.status(201).json({
        ok: true,
        dataset: asset,
        datasets: next.datasets,
        lastUpdatedAt: next.lastUpdatedAt,
      });
    } catch (err) {
      if (err instanceof EnvDataStorageLimitError) {
        res.status(err.statusCode).json({
          code: err.code,
          error: err.message,
        });
        return;
      }
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Unable to save environmental dataset asset.',
      });
    }
  });

  router.delete('/datasets/:id', (req, res) => {
    const result = store.removeDataset(req.params.id);
    if (!result.deleted) {
      res.status(404).json({ error: 'Environmental dataset asset not found.' });
      return;
    }
    res.json({
      ok: true,
      datasets: result.state.datasets,
      lastUpdatedAt: result.state.lastUpdatedAt,
    });
  });

  router.post('/scenarios', (req, res) => {
    try {
      const body = isRecord(req.body) ? req.body : {};
      const scenario = body.scenario;
      if (!isRecord(scenario) || !isRecord(scenario.config)) {
        res.status(400).json({ error: 'Valid scenario asset with config is required.' });
        return;
      }
      const cfg = scenario.config;
      if (typeof cfg.id !== 'string' || cfg.id.trim().length === 0) {
        res.status(400).json({ error: 'scenario.config.id is required.' });
        return;
      }
      if (typeof cfg.name !== 'string' || cfg.name.trim().length === 0) {
        res.status(400).json({ error: 'scenario.config.name is required.' });
        return;
      }
      if (
        typeof cfg.presetId !== 'string' ||
        !Object.prototype.hasOwnProperty.call(PRESET_META, cfg.presetId)
      ) {
        res.status(400).json({ error: 'scenario.config.presetId must match a valid preset.' });
        return;
      }
      if (typeof cfg.seed !== 'number' || !Number.isFinite(cfg.seed)) {
        res.status(400).json({ error: 'scenario.config.seed must be a finite number.' });
        return;
      }
      if (
        typeof cfg.durationSteps !== 'number' ||
        !Number.isInteger(cfg.durationSteps) ||
        cfg.durationSteps < 1 ||
        cfg.durationSteps > 90
      ) {
        res.status(400).json({ error: 'scenario.config.durationSteps must be an integer between 1 and 90.' });
        return;
      }

      const asset = scenario as unknown as OfflineScenarioAsset;
      const next = store.upsertScenario(asset);
      res.status(201).json({
        ok: true,
        scenario: asset,
        scenarios: next.scenarios,
        lastUpdatedAt: next.lastUpdatedAt,
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Unable to save offline scenario asset.',
      });
    }
  });

  router.post('/scenarios/:id/run', (req, res) => {
    try {
      const existing = store.getScenario(req.params.id);
      if (!existing) {
        res.status(404).json({ error: 'Offline scenario not found.' });
        return;
      }
      const datasetAsset = existing.config.datasetAssetId
        ? store.getDataset(existing.config.datasetAssetId)
        : null;
      let resolvedInputs: EnvResolvedScenarioInputs | null = null;
      if (datasetAsset) {
        const parsed = parseEnvDataset({
          content: datasetAsset.rawContent,
          format: datasetAsset.format,
          sourceName: datasetAsset.originalFilename,
          datasetId: datasetAsset.id,
          importedAtIso: datasetAsset.importedAtIso,
        });
        const validated = validateAndCleanEnvDataset({
          parsed,
          mappings: existing.config.mappingConfig,
          missingValuePolicy: existing.config.missingValuePolicy,
          originClassification: datasetAsset.originClassification,
          sourceDescription: datasetAsset.sourceDescription,
        });
        resolvedInputs = resolveScenarioInputsFromDataset({
          dataset: validated,
          mappings: existing.config.mappingConfig,
          presetId: existing.config.presetId,
          seed: existing.config.seed,
          baseParams: existing.config.baseParams,
          aggregationStrategy: existing.config.aggregationStrategy,
          deriveMoistureFromPrecipitation: existing.config.deriveMoistureFromPrecipitation,
          deriveElevationOffset: existing.config.deriveElevationOffset,
        });
      }

      const result = runOfflineScenarioSimulation({
        config: existing.config,
        resolvedInputs,
      });
      const updatedAsset: OfflineScenarioAsset = {
        config: { ...existing.config, updatedAt: new Date().toISOString() },
        lastResult: result,
      };
      const next = store.upsertScenario(updatedAsset);
      res.json({
        ok: true,
        scenario: updatedAsset,
        scenarios: next.scenarios,
        lastUpdatedAt: next.lastUpdatedAt,
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Offline scenario execution failed.',
      });
    }
  });

  router.delete('/scenarios/:id', (req, res) => {
    const result = store.removeScenario(req.params.id);
    if (!result.deleted) {
      res.status(404).json({ error: 'Offline scenario asset not found.' });
      return;
    }
    res.json({
      ok: true,
      scenarios: result.state.scenarios,
      lastUpdatedAt: result.state.lastUpdatedAt,
    });
  });

  return router;
}
