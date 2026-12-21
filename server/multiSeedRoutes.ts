import { Router } from 'express';
import { PRESET_META } from '../src/engine/gridInit.ts';
import {
  MULTI_SEED_BATCH_LIMITS,
  type ExperimentComparisonSummary,
  type MultiSeedExperimentRecord,
  type MultiSeedPairStrategySnapshot,
} from '../src/optimization/types.ts';
import type { ExperimentStore } from './experimentStore.ts';

const VALID_VERDICTS: ReadonlySet<ExperimentComparisonSummary['overallVerdict']> = new Set([
  'optimized_better',
  'baseline_better',
  'mixed_tradeoffs',
  'equivalent',
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isNonNegInt(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0;
}

function isOptionalFiniteNumber(value: unknown): boolean {
  return value === undefined || isFiniteNumber(value);
}

function isValidStrategySnapshot(value: unknown): value is MultiSeedPairStrategySnapshot {
  if (!isRecord(value)) return false;
  const numericFields: (keyof MultiSeedPairStrategySnapshot)[] = [
    'totalBurnedAreaHa',
    'finalBurnedAreaHa',
    'totalWaterConsumed',
    'totalTravelDistanceKm',
    'successfulSuppressions',
    'uncontainedActiveFires',
    'finalTick',
  ];
  for (const field of numericFields) {
    if (!isFiniteNumber(value[field])) return false;
  }
  const optionalNumericFields: (keyof MultiSeedPairStrategySnapshot)[] = [
    'averageResponseTimeMin',
    'totalWaterRefilled',
    'totalAvailableCapacity',
    'resourceUtilizationPct',
    'tankTurnoverRatio',
    'successfulSuppressionRatePct',
    'duplicateAssignments',
    'meanUnattendedThreats',
    'agentWorkloadBalancePct',
    'resourceAllocationEfficiency',
  ];
  for (const field of optionalNumericFields) {
    if (!isOptionalFiniteNumber(value[field])) return false;
  }
  if (typeof value.contained !== 'boolean') return false;
  if (value.timeToContainmentMin !== null && !isFiniteNumber(value.timeToContainmentMin)) {
    return false;
  }
  return true;
}

function isValidMetricSummaryShape(value: unknown, expectedPairCount: number): boolean {
  if (!isRecord(value)) return false;
  if (typeof value.key !== 'string' || typeof value.label !== 'string' || typeof value.unit !== 'string') {
    return false;
  }
  if (typeof value.higherIsBetter !== 'boolean') return false;
  if (value.signConvention !== 'positive_means_optimized_better') return false;
  if (value.pairCount !== expectedPairCount) return false;
  if (!isNonNegInt(value.validPairCount) || !isNonNegInt(value.excludedPairsCount)) return false;
  if (typeof value.insufficientData !== 'boolean') return false;
  if (
    !isRecord(value.baselineStats) ||
    !isRecord(value.optimizedStats) ||
    !isRecord(value.diffStats) ||
    !isRecord(value.outcomes) ||
    !isRecord(value.meanDiffCI95) ||
    !isRecord(value.medianDiffCI95) ||
    !isRecord(value.wilcoxonTest)
  ) {
    return false;
  }
  if (
    !isNonNegInt(value.outcomes.wins) ||
    !isNonNegInt(value.outcomes.losses) ||
    !isNonNegInt(value.outcomes.ties)
  ) {
    return false;
  }
  return true;
}

export function validateCompletedMultiSeedRecord(
  raw: unknown
): { ok: true; record: MultiSeedExperimentRecord } | { ok: false; error: string } {
  const fail = (error: string) => ({ ok: false as const, error });

  if (!isRecord(raw)) {
    return fail('Request record must be a non-null JSON object.');
  }
  if (typeof raw.id !== 'string' || raw.id.trim().length === 0) {
    return fail('Valid non-empty string record.id is required.');
  }
  if (typeof raw.createdAt !== 'string' || !Number.isFinite(Date.parse(raw.createdAt))) {
    return fail('Valid ISO timestamp record.createdAt is required.');
  }
  if (!isFiniteNumber(raw.runtimeMs) || raw.runtimeMs < 0) {
    return fail('Valid non-negative finite record.runtimeMs is required.');
  }
  if (raw.dataOrigin !== 'controlled_simulation') {
    return fail("record.dataOrigin must equal 'controlled_simulation'.");
  }
  if (typeof raw.allControlledConditionsVerified !== 'boolean') {
    return fail('record.allControlledConditionsVerified must be a boolean.');
  }

  // Config & baseConfig validation
  if (!isRecord(raw.config)) {
    return fail('record.config is required.');
  }
  const cfg = raw.config;
  if (typeof cfg.name !== 'string' || cfg.name.trim().length === 0) {
    return fail('record.config.name must be a non-empty string.');
  }
  if (!isFiniteNumber(cfg.baseSeed)) {
    return fail('record.config.baseSeed must be a finite number.');
  }
  const pairCount = cfg.pairCount;
  if (
    typeof pairCount !== 'number' ||
    !Number.isInteger(pairCount) ||
    pairCount < MULTI_SEED_BATCH_LIMITS.minPairs ||
    pairCount > MULTI_SEED_BATCH_LIMITS.maxPairs
  ) {
    return fail(
      `record.config.pairCount must be an integer between ${MULTI_SEED_BATCH_LIMITS.minPairs} and ${MULTI_SEED_BATCH_LIMITS.maxPairs}.`
    );
  }
  if (
    typeof cfg.bootstrapResamples !== 'number' ||
    !Number.isInteger(cfg.bootstrapResamples) ||
    cfg.bootstrapResamples < MULTI_SEED_BATCH_LIMITS.minBootstrapResamples ||
    cfg.bootstrapResamples > MULTI_SEED_BATCH_LIMITS.maxBootstrapResamples
  ) {
    return fail(
      `record.config.bootstrapResamples must be an integer between ${MULTI_SEED_BATCH_LIMITS.minBootstrapResamples} and ${MULTI_SEED_BATCH_LIMITS.maxBootstrapResamples}.`
    );
  }
  if (!isRecord(cfg.baseConfig)) {
    return fail('record.config.baseConfig is required.');
  }
  const baseCfg = cfg.baseConfig;
  if (
    typeof baseCfg.presetId !== 'string' ||
    !Object.prototype.hasOwnProperty.call(PRESET_META, baseCfg.presetId)
  ) {
    return fail('record.config.baseConfig.presetId must match a valid PRESET_META key.');
  }
  if (!isFiniteNumber(baseCfg.seed) || !Number.isInteger(baseCfg.durationSteps) || (baseCfg.durationSteps as number) < 1) {
    return fail('record.config.baseConfig requires valid numeric seed and positive integer durationSteps.');
  }
  if (
    !isRecord(baseCfg.params) ||
    !isRecord(baseCfg.initialIgnition) ||
    !isFiniteNumber(baseCfg.initialIgnition.x) ||
    !isFiniteNumber(baseCfg.initialIgnition.y) ||
    !Array.isArray(baseCfg.agents)
  ) {
    return fail('record.config.baseConfig requires valid params, initialIgnition, and agents array.');
  }

  // Completeness checks against actual arrays (never trust completedPairs alone)
  if (!Number.isInteger(raw.completedPairs) || raw.completedPairs !== pairCount) {
    return fail(`Incomplete batch: completedPairs (${String(raw.completedPairs)}) must equal config.pairCount (${pairCount}).`);
  }
  if (!Array.isArray(raw.derivedSeeds) || raw.derivedSeeds.length !== pairCount) {
    return fail(`derivedSeeds.length must equal config.pairCount (${pairCount}).`);
  }
  for (const s of raw.derivedSeeds) {
    if (typeof s !== 'number' || !Number.isInteger(s) || s < 1) {
      return fail('All entries in derivedSeeds must be positive integers.');
    }
  }
  if (!Array.isArray(raw.pairSummaries) || raw.pairSummaries.length !== pairCount) {
    return fail(`Incomplete batch: pairSummaries.length must equal config.pairCount (${pairCount}).`);
  }
  for (const p of raw.pairSummaries) {
    if (
      !isRecord(p) ||
      !isNonNegInt(p.pairIndex) ||
      !isFiniteNumber(p.seed) ||
      typeof p.controlledConditionsVerified !== 'boolean' ||
      typeof p.overallVerdict !== 'string' ||
      !VALID_VERDICTS.has(p.overallVerdict as ExperimentComparisonSummary['overallVerdict']) ||
      !isValidStrategySnapshot(p.baseline) ||
      !isValidStrategySnapshot(p.optimized)
    ) {
      return fail('Each pairSummaries entry must contain valid indices, seeds, verdicts, and strategy snapshots.');
    }
  }

  if (!Array.isArray(raw.metricSummaries) || raw.metricSummaries.length === 0) {
    return fail('record.metricSummaries must be a non-empty array.');
  }
  for (const m of raw.metricSummaries) {
    if (!isValidMetricSummaryShape(m, pairCount)) {
      return fail('Each metricSummaries entry must be structurally valid and match config.pairCount.');
    }
  }
  if (raw.coordinationMetricSummaries !== undefined) {
    if (!Array.isArray(raw.coordinationMetricSummaries)) {
      return fail('record.coordinationMetricSummaries must be an array when provided.');
    }
    for (const m of raw.coordinationMetricSummaries) {
      if (!isValidMetricSummaryShape(m, pairCount)) {
        return fail('Each coordinationMetricSummaries entry must be structurally valid and match config.pairCount.');
      }
    }
  }

  // Containment contingency validation
  if (!isRecord(raw.containmentContingency)) {
    return fail('record.containmentContingency is required.');
  }
  const cc = raw.containmentContingency;
  if (
    cc.completedPairs !== pairCount ||
    !isNonNegInt(cc.bothContained) ||
    !isNonNegInt(cc.optimizedOnlyContained) ||
    !isNonNegInt(cc.baselineOnlyContained) ||
    !isNonNegInt(cc.neitherContained) ||
    !isNonNegInt(cc.baselineContainedCount) ||
    !isNonNegInt(cc.optimizedContainedCount)
  ) {
    return fail('record.containmentContingency contains invalid or incomplete counts.');
  }
  if (
    cc.bothContained + cc.optimizedOnlyContained + cc.baselineOnlyContained + cc.neitherContained !==
    pairCount
  ) {
    return fail('record.containmentContingency outcome counts must sum to config.pairCount.');
  }
  if (!isValidMetricSummaryShape(cc.commonContainedTimeMetric, pairCount)) {
    return fail('record.containmentContingency.commonContainedTimeMetric is invalid.');
  }

  // Overall verdict counts validation
  if (!isRecord(raw.overallVerdictCounts)) {
    return fail('record.overallVerdictCounts is required.');
  }
  const vc = raw.overallVerdictCounts;
  let verdictSum = 0;
  for (const verdictKey of VALID_VERDICTS) {
    const count = vc[verdictKey];
    if (!isNonNegInt(count)) {
      return fail(`record.overallVerdictCounts.${verdictKey} must be a finite non-negative integer.`);
    }
    verdictSum += count;
  }
  if (verdictSum !== pairCount) {
    return fail(`record.overallVerdictCounts sum (${verdictSum}) must equal config.pairCount (${pairCount}).`);
  }

  // Methodology validation
  if (
    !isRecord(raw.methodology) ||
    typeof raw.methodology.seedDerivation !== 'string' ||
    typeof raw.methodology.signConvention !== 'string' ||
    typeof raw.methodology.statisticalTests !== 'string' ||
    typeof raw.methodology.censoringPolicy !== 'string' ||
    !Array.isArray(raw.methodology.limitations)
  ) {
    return fail('record.methodology must contain all required provenance fields.');
  }

  return { ok: true, record: raw as unknown as MultiSeedExperimentRecord };
}

export function createMultiSeedRouter(
  store: Pick<ExperimentStore, 'listMultiSeed' | 'addMultiSeed' | 'removeMultiSeed' | 'clearMultiSeed'>
): Router {
  const router = Router();

  router.get('/', (_req, res) => {
    res.json(store.listMultiSeed());
  });

  router.post('/', (req, res) => {
    try {
      const body = isRecord(req.body) ? req.body : {};
      const validation = validateCompletedMultiSeedRecord(body.record);
      if (!validation.ok) {
        res.status(400).json({ error: validation.error });
        return;
      }

      const updated = store.addMultiSeed(validation.record);
      res.status(201).json({
        ok: true,
        experiment: validation.record,
        ...updated,
      });
    } catch (err) {
      res.status(400).json({
        error: err instanceof Error ? err.message : 'Unable to save multi-seed experiment record.',
      });
    }
  });

  router.delete('/:id', (req, res) => {
    const result = store.removeMultiSeed(req.params.id);
    if (!result.deleted) {
      res.status(404).json({ error: 'Multi-seed experiment record not found.' });
      return;
    }
    res.json({
      ok: true,
      multiSeedExperiments: result.multiSeedExperiments,
      lastUpdatedAt: result.lastUpdatedAt,
    });
  });

  router.delete('/', (_req, res) => {
    const cleared = store.clearMultiSeed();
    res.json({
      ok: true,
      ...cleared,
    });
  });

  return router;
}
