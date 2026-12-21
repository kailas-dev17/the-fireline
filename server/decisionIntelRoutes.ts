import { Router } from 'express';
import type { ExperimentStore } from './experimentStore.ts';
import type { StressTestStore } from './stressTestStore.ts';

export function createDecisionIntelRouter(
  experimentStore: ExperimentStore,
  stressTestStore: StressTestStore
): Router {
  const router = Router();

  router.get('/evidence', (_req, res) => {
    const expState = experimentStore.list();
    const stressState = stressTestStore.list();
    const latestTs =
      expState.lastUpdatedAt >= stressState.lastUpdatedAt
        ? expState.lastUpdatedAt
        : stressState.lastUpdatedAt;

    res.json({
      multiSeedExperiments: expState.multiSeedExperiments,
      stressBatches: stressState.batches,
      lastUpdatedAt: latestTs,
    });
  });

  return router;
}
