import type { TrainedRandomForestModel } from '../predictive/types.ts';
import { runControlledExperiment } from './experimentRunner.ts';
import {
  aggregateMultiSeedResults,
  buildMultiSeedExperimentConfig,
  deriveBatchSeeds,
  extractMultiSeedPairSummary,
  validateMultiSeedPairCount,
} from './multiSeedStats.ts';
import type {
  ExperimentConfig,
  ExperimentRecord,
  MultiSeedExecutionProgress,
  MultiSeedExperimentConfig,
  MultiSeedExperimentRecord,
  MultiSeedPairSummary,
} from './types.ts';

export interface RunMultiSeedIncrementalOptions {
  config: MultiSeedExperimentConfig;
  historicalGrid?: number[] | null;
  trainedModel?: TrainedRandomForestModel | null;
  signal?: AbortSignal;
  onProgress?: (progress: MultiSeedExecutionProgress) => void;
  /** Async yield between paired seeds to keep UI responsive; defaults to macrotask tick. */
  yieldBetweenPairs?: () => Promise<void>;
  /** Optional runner override for deterministic unit testing; defaults to runControlledExperiment. */
  runSinglePair?: (
    pairConfig: ExperimentConfig,
    options?: {
      historicalGrid?: number[] | null;
      trainedModel?: TrainedRandomForestModel | null;
    }
  ) => ExperimentRecord;
}

export interface RunMultiSeedIncrementalResult {
  status: 'completed' | 'cancelled';
  progress: MultiSeedExecutionProgress;
  record: MultiSeedExperimentRecord | null;
}

function defaultYield(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

/**
 * Executes a paired multi-seed experiment incrementally, one seed pair at a time.
 *
 * Guarantees:
 * - Pair count is validated strictly within [1, 30].
 * - Derived seeds come from `deriveBatchSeeds(config.baseSeed, config.pairCount)`.
 * - Each pair runs through `runControlledExperiment` with identical initial conditions
 *   between baseline and optimized strategies.
 * - Yields cleanly between pairs so callers receive live incremental progress and can cancel.
 */
export async function runMultiSeedExperimentIncremental(
  options: RunMultiSeedIncrementalOptions
): Promise<RunMultiSeedIncrementalResult> {
  const startMs = Date.now();
  const normalizedConfig = buildMultiSeedExperimentConfig(options.config.baseConfig, {
    name: options.config.name,
    baseSeed: options.config.baseSeed,
    pairCount: validateMultiSeedPairCount(options.config.pairCount),
    bootstrapResamples: options.config.bootstrapResamples,
  });

  const derivedSeeds = deriveBatchSeeds(normalizedConfig.baseSeed, normalizedConfig.pairCount);
  const totalPairs = derivedSeeds.length;
  const yieldFn = options.yieldBetweenPairs ?? defaultYield;
  const executePair = options.runSinglePair ?? runControlledExperiment;
  const partialSummaries: MultiSeedPairSummary[] = [];

  const emit = (
    status: MultiSeedExecutionProgress['status'],
    completedPairs: number,
    currentPairNumber: number,
    currentSeed: number | null,
    errorMessage?: string
  ): MultiSeedExecutionProgress => {
    const progressPct =
      totalPairs > 0 ? Math.round((completedPairs / totalPairs) * 100) : 0;
    const snapshot: MultiSeedExecutionProgress = {
      status,
      totalPairs,
      completedPairs,
      currentPairNumber,
      currentSeed,
      progressPct,
      derivedSeeds: [...derivedSeeds],
      partialSummaries: [...partialSummaries],
      ...(errorMessage ? { errorMessage } : {}),
    };
    options.onProgress?.(snapshot);
    return snapshot;
  };

  try {
    emit('running', 0, 1, derivedSeeds[0] ?? null);

    for (let i = 0; i < totalPairs; i++) {
      if (options.signal?.aborted) {
        const cancelledProgress = emit('cancelled', i, i + 1, derivedSeeds[i]);
        return { status: 'cancelled', progress: cancelledProgress, record: null };
      }

      const seed = derivedSeeds[i];
      emit('running', i, i + 1, seed);

      // Yield before running the synchronous single-seed controlled pair so UI paints progress
      await yieldFn();

      if (options.signal?.aborted) {
        const cancelledProgress = emit('cancelled', i, i + 1, seed);
        return { status: 'cancelled', progress: cancelledProgress, record: null };
      }

      const pairRecord = executePair(
        {
          ...normalizedConfig.baseConfig,
          seed,
          name: `${normalizedConfig.name} [Seed ${i + 1}/${totalPairs}]`,
        },
        {
          historicalGrid: options.historicalGrid ?? null,
          trainedModel: options.trainedModel ?? null,
        }
      );

      const summary = extractMultiSeedPairSummary(pairRecord, i);
      partialSummaries.push(summary);

      const completed = i + 1;
      const nextPair = completed < totalPairs ? completed + 1 : totalPairs;
      const nextSeed = completed < totalPairs ? derivedSeeds[completed] : null;
      emit('running', completed, nextPair, nextSeed);
    }

    const runtimeMs = Math.max(1, Date.now() - startMs);
    const record = aggregateMultiSeedResults({
      config: normalizedConfig,
      derivedSeeds,
      pairSummaries: partialSummaries,
      runtimeMs,
    });

    const finalProgress = emit('completed', totalPairs, totalPairs, null);
    return { status: 'completed', progress: finalProgress, record };
  } catch (err) {
    const message =
      err instanceof Error ? err.message : 'Incremental multi-seed batch execution failed.';
    emit(
      'error',
      partialSummaries.length,
      Math.min(totalPairs, partialSummaries.length + 1),
      derivedSeeds[partialSummaries.length] ?? null,
      message
    );
    throw err;
  }
}
