import { Router } from 'express';
import {
  buildEnvironmentalStressScenarios,
  buildIgnitionRobustnessScenarios,
  buildPredictiveEvalScenarios,
  buildResourceFleetScenarios,
  getAllBuiltInStressScenarios,
} from '../src/stressTesting/scenarios.ts';
import { runStressSuite } from '../src/stressTesting/stressRunner.ts';
import type { StressScenarioCategory, StressTestBatchRecord } from '../src/stressTesting/types.ts';
import type { predictiveStore as predictiveStoreSingleton } from './predictiveStore.ts';
import type { StressTestStore } from './stressTestStore.ts';

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

const VALID_SUITES: ReadonlySet<StressScenarioCategory | 'full_suite'> = new Set([
  'environmental',
  'ignition_pattern',
  'resource_fleet',
  'predictive_eval',
  'full_suite',
]);

export function createStressTestRouter(
  store: StressTestStore,
  predictiveStore?: typeof predictiveStoreSingleton
): Router {
  const router = Router();

  router.get('/', (_req, res) => {
    const state = store.list();
    res.json({
      schemaVersion: state.schemaVersion,
      batches: state.batches,
      lastUpdatedAt: state.lastUpdatedAt,
      catalog: getAllBuiltInStressScenarios().map((s) => ({
        id: s.id,
        name: s.name,
        category: s.category,
        presetId: s.presetId,
        fleetPreset: s.fleetPreset,
        description: s.description,
      })),
    });
  });

  router.post('/run', (req, res) => {
    try {
      const body = isRecord(req.body) ? req.body : {};
      const suiteType = VALID_SUITES.has(body.suiteType as StressScenarioCategory | 'full_suite')
        ? (body.suiteType as StressScenarioCategory | 'full_suite')
        : 'environmental';

      const pairCount =
        typeof body.pairCount === 'number' && Number.isFinite(body.pairCount)
          ? Math.max(1, Math.min(10, Math.round(body.pairCount)))
          : 3;
      const durationSteps =
        typeof body.durationSteps === 'number' && Number.isFinite(body.durationSteps)
          ? Math.max(5, Math.min(40, Math.round(body.durationSteps)))
          : 20;

      const scenarios =
        suiteType === 'environmental'
          ? buildEnvironmentalStressScenarios()
          : suiteType === 'ignition_pattern'
            ? buildIgnitionRobustnessScenarios()
            : suiteType === 'resource_fleet'
              ? buildResourceFleetScenarios()
              : suiteType === 'predictive_eval'
                ? buildPredictiveEvalScenarios()
                : getAllBuiltInStressScenarios();

      const labelMap: Record<typeof suiteType, string> = {
        environmental: 'Environmental Stress Suite (7 Scenarios)',
        ignition_pattern: 'Ignition & Fire-Pattern Suite (7 Scenarios)',
        resource_fleet: 'Fleet Composition & Scarcity Suite (6 Fleets)',
        predictive_eval: 'Predictive Model Synthetic Evaluation (3 Presets)',
        full_suite: 'Full Stage F5 Stress Suite (23 Scenarios)',
      };

      const pState = predictiveStore?.getState();
      const batch = runStressSuite({
        name:
          typeof body.name === 'string' && body.name.trim()
            ? body.name.trim().slice(0, 120)
            : labelMap[suiteType],
        suiteType,
        scenarios,
        pairCountOverride: pairCount,
        durationStepsOverride: durationSteps,
        historicalGrid: pState?.historicalGrid ?? null,
        trainedModel: pState?.model ?? null,
      });

      const next = store.add(batch);
      res.status(201).json({
        ok: true,
        batch,
        batches: next.batches,
        lastUpdatedAt: next.lastUpdatedAt,
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Stress-test suite execution failed.',
      });
    }
  });

  router.post('/', (req, res) => {
    try {
      const body = isRecord(req.body) ? req.body : {};
      const batch = body.batch;
      if (
        !isRecord(batch) ||
        typeof batch.id !== 'string' ||
        batch.id.trim().length === 0 ||
        !Array.isArray(batch.runs)
      ) {
        res.status(400).json({ error: 'Valid stress-test batch with id and runs array is required.' });
        return;
      }
      const next = store.add(batch as unknown as StressTestBatchRecord);
      res.status(201).json({
        ok: true,
        batch,
        batches: next.batches,
        lastUpdatedAt: next.lastUpdatedAt,
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Failed to save stress-test batch.',
      });
    }
  });

  router.delete('/:id', (req, res) => {
    const result = store.remove(req.params.id);
    if (!result.deleted) {
      res.status(404).json({ error: 'Stress-test batch not found.' });
      return;
    }
    res.json({
      ok: true,
      batches: result.state.batches,
      lastUpdatedAt: result.state.lastUpdatedAt,
    });
  });

  return router;
}
