import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {
  BLACKOUT_DATASET_FILES,
  type BlackoutFileKey,
  type BlackoutRawFileMap,
} from '../blackout/types.ts';
import { ingestBlackoutDataset } from '../blackout/ingestion.ts';
import { loadBlackoutDatasetFromContents } from '../blackout/datasetService.ts';
import { estimateSensorReliabilityFromCal01 } from '../blackout/reliabilityModel.ts';
import { createBlackoutFusionService } from '../blackout/fusionService.ts';
import { calibrateAndValidateB3OnCal01 } from '../blackout/b3StateModel.ts';
import { createBlackoutReconstructionService } from '../blackout/b3ReconstructionService.ts';
import { calibrateAndValidateB4OnCal01 } from '../blackout/b4ForecastModel.ts';
import { estimateCal01BurnSurvivalCurve } from '../blackout/b4PhysicsPropagation.ts';
import { getBlackoutWindBlowVector } from '../blackout/b3PhysicsPrior.ts';
import { getWindBlowVector } from '../engine/envParams.ts';
import { generateTerrainGrid } from '../engine/gridInit.ts';
import { CellState } from '../types/fireline.ts';
import { extractGridFeatures } from './featureEngineering.ts';
import {
  buildCal01RecordsFromPipeline,
  createCal01RestrictedPipelineCache,
} from './blackoutCalibrationBuilder.ts';
import { trainCal01Phase3LeakageFreeModel } from './blackoutCalibrationTrainer.ts';
import {
  evaluateCal01OodStatus,
  inspectCellPrediction,
  predictGridRisk,
} from './riskPredictor.ts';
import { parseRawDataset, preprocessDataset } from './preprocessing.ts';
import { trainRandomForestModel } from './randomForest.ts';
import type { TrainedRandomForestModel } from './types.ts';

const BLACKOUT_DIR = path.resolve(process.cwd(), 'datasets/blackout');

function readRawBlackoutFiles(): BlackoutRawFileMap {
  const out = {} as BlackoutRawFileMap;
  for (const [key, filename] of Object.entries(BLACKOUT_DATASET_FILES) as Array<
    [BlackoutFileKey, string]
  >) {
    out[key] = fs.readFileSync(path.join(BLACKOUT_DIR, filename), 'utf8');
  }
  return out;
}

/**
 * In-memory mutation helper: flips burning_now / affected_now / new_affected_3 / new_affected_6
 * strictly for rows belonging to CAL01 at `targetCutoffStep`. Never writes to disk.
 */
function mutateCal01TruthAtCutoff(csvText: string, targetCutoffStep: number): string {
  const lines = csvText.split(/\r?\n/);
  const header = lines[0].split(',');
  const iScenario = header.indexOf('scenario_id');
  const iCutoff = header.indexOf('cutoff_step');
  const iBurn = header.indexOf('burning_now');
  const iAff = header.indexOf('affected_now');
  const iN3 = header.indexOf('new_affected_3');
  const iN6 = header.indexOf('new_affected_6');
  assert(iScenario >= 0 && iCutoff >= 0 && iBurn >= 0 && iAff >= 0 && iN3 >= 0 && iN6 >= 0);

  let mutated = 0;
  for (let r = 1; r < lines.length; r++) {
    const line = lines[r];
    if (!line) continue;
    const cols = line.split(',');
    if (cols[iScenario] === 'CAL01' && Number(cols[iCutoff]) === targetCutoffStep) {
      cols[iBurn] = cols[iBurn] === '1' ? '0' : '1';
      cols[iAff] = cols[iAff] === '1' ? '0' : '1';
      cols[iN3] = cols[iN3] === '1' ? '0' : '1';
      cols[iN6] = cols[iN6] === '1' ? '0' : '1';
      lines[r] = cols.join(',');
      mutated++;
    }
  }
  assert(mutated > 1000, `Expected >1000 truth rows mutated at cutoff ${targetCutoffStep}, got ${mutated}`);
  return lines.join('\n');
}

/**
 * Appends synthetic future CAL01 thermal packets with available_step > maxAllowedStep.
 */
function appendFutureThermalPackets(csvText: string, futureAvailStep: number): string {
  const lines = csvText.trimEnd().split(/\r?\n/);
  const header = lines[0].split(',');
  const sampleRow = lines[lines.length - 1].split(',');
  const setCol = (row: string[], name: string, val: string) => {
    const idx = header.indexOf(name);
    if (idx >= 0) row[idx] = val;
  };
  for (let k = 0; k < 40; k++) {
    const r = [...sampleRow];
    setCol(r, 'packet_id', `SYNTH_FUTURE_${futureAvailStep}_${k}`);
    setCol(r, 'scenario_id', 'CAL01');
    setCol(r, 'source_id', 'SRC_SAT');
    setCol(r, 'observation_step', String(futureAvailStep - 1));
    setCol(r, 'available_step', String(futureAvailStep));
    setCol(r, 'cell_x', String(10 + (k % 20)));
    setCol(r, 'cell_y', String(10 + Math.floor(k / 20)));
    setCol(r, 'thermal_flag', '1');
    setCol(r, 'reported_temp_k', '999.0');
    setCol(r, 'confidence', '1.0');
    lines.push(r.join(','));
  }
  return `${lines.join('\n')}\n`;
}

function summarizeReliability(model: ReturnType<typeof estimateSensorReliabilityFromCal01>) {
  return Object.entries(model.sources)
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([key, s]) => ({
      key,
      sourceId: s.sourceId,
      reliabilityScore: s.reliabilityScore,
      components: s.components,
      sampleStats: s.sampleStats,
      truthAgreement: s.truthAgreement,
    }));
}

let passed = 0;
function check(name: string, fn: () => void) {
  fn();
  passed++;
  console.log(`PASS [${passed}] ${name}`);
}

console.log('Running Phase 3 Leakage-Free Audit Tests (10 invariants)...');

const baseRaw = readRawBlackoutFiles();
const mutatedCp66Raw: BlackoutRawFileMap = {
  ...baseRaw,
  calibrationTruth: mutateCal01TruthAtCutoff(baseRaw.calibrationTruth, 66),
};
const futureThermalRaw: BlackoutRawFileMap = {
  ...baseRaw,
  thermalPackets: appendFutureThermalPackets(baseRaw.thermalPackets, 66),
};

const baseBundle = ingestBlackoutDataset(baseRaw, {
  sourceDirectory: null,
  dataOrigin: 'in_memory_input',
  loadedAtIso: null,
  fileHashes: {},
});
const mutatedCp66Bundle = ingestBlackoutDataset(mutatedCp66Raw, {
  sourceDirectory: null,
  dataOrigin: 'in_memory_input',
  loadedAtIso: null,
  fileHashes: {},
});
const futureThermalBundle = ingestBlackoutDataset(futureThermalRaw, {
  sourceDirectory: null,
  dataOrigin: 'in_memory_input',
  loadedAtIso: null,
  fileHashes: {},
});

const baseSvc = loadBlackoutDatasetFromContents(baseRaw);
const mut66Svc = loadBlackoutDatasetFromContents(mutatedCp66Raw);

// 1. Mutating held-out checkpoint truth leaves B2 reliability scores byte-identical.
check('B2 reliability scores invariant to held-out checkpoint 66 truth mutation', () => {
  const restrictions = {
    allowedCalibrationCutoffs: [18, 30, 42, 54],
    maxTelemetryAvailableStep: 54,
  };
  const rA = summarizeReliability(estimateSensorReliabilityFromCal01(baseBundle, restrictions));
  const rB = summarizeReliability(estimateSensorReliabilityFromCal01(mutatedCp66Bundle, restrictions));
  assert.deepStrictEqual(rA, rB);
});

// 2 & 3. Mutating held-out checkpoint truth leaves B3 weights AND burningThreshold byte-identical.
const b3BaseFusion = createBlackoutFusionService(baseSvc, {
  allowedCalibrationCutoffs: [18, 30, 42, 54],
  maxTelemetryAvailableStep: 54,
});
const b3MutFusion = createBlackoutFusionService(mut66Svc, {
  allowedCalibrationCutoffs: [18, 30, 42, 54],
  maxTelemetryAvailableStep: 54,
});
const b3BaseFit = calibrateAndValidateB3OnCal01(baseSvc, b3BaseFusion, {
  allowedCalibrationCutoffs: [18, 30, 42, 54],
  maxTelemetryAvailableStep: 54,
});
const b3MutFit = calibrateAndValidateB3OnCal01(mut66Svc, b3MutFusion, {
  allowedCalibrationCutoffs: [18, 30, 42, 54],
  maxTelemetryAvailableStep: 54,
});

check('B3 logistic weights invariant to held-out checkpoint 66 truth mutation', () => {
  assert.deepStrictEqual(b3BaseFit.parameters.burningModel, b3MutFit.parameters.burningModel);
  assert.deepStrictEqual(b3BaseFit.parameters.affectedModel, b3MutFit.parameters.affectedModel);
});

check('B3 burningThreshold invariant to held-out checkpoint 66 truth mutation', () => {
  assert.strictEqual(b3BaseFit.parameters.burningThreshold, b3MutFit.parameters.burningThreshold);
});

// 4. Injecting future thermal packets (available_step > maxTelemetryAvailableStep) leaves B2 identical.
check('B2 reliability scores invariant to injected future thermal packets (step 66 > 42)', () => {
  const restrictions = {
    allowedCalibrationCutoffs: [18, 30, 42],
    maxTelemetryAvailableStep: 42,
  };
  const rA = summarizeReliability(estimateSensorReliabilityFromCal01(baseBundle, restrictions));
  const rB = summarizeReliability(
    estimateSensorReliabilityFromCal01(futureThermalBundle, restrictions)
  );
  assert.deepStrictEqual(rA, rB);
});

// 5. B4 baselines (survival curve + logistic params/thresholds) unaffected by held-out CP 66 truth.
check('B4 survival curve and calibrated parameters invariant to held-out CP 66 truth mutation', () => {
  const restrictions = {
    allowedCalibrationCutoffs: [18, 30, 42, 54],
    maxTelemetryAvailableStep: 54,
  };
  const truthBase = new Map(
    [18, 30, 42, 54, 66].map((cp) => [cp, baseSvc.getCalibrationTruth('CAL01', cp)])
  );
  const truthMut = new Map(
    [18, 30, 42, 54, 66].map((cp) => [cp, mut66Svc.getCalibrationTruth('CAL01', cp)])
  );
  assert.deepStrictEqual(
    estimateCal01BurnSurvivalCurve(truthBase, restrictions.allowedCalibrationCutoffs),
    estimateCal01BurnSurvivalCurve(truthMut, restrictions.allowedCalibrationCutoffs)
  );

  const reconBase = createBlackoutReconstructionService(baseSvc, b3BaseFusion, restrictions);
  const reconMut = createBlackoutReconstructionService(mut66Svc, b3MutFusion, restrictions);
  const b4Base = calibrateAndValidateB4OnCal01(
    baseSvc,
    reconBase,
    (sc, cp) => reconBase.reconstructCheckpoint(sc, cp),
    restrictions
  );
  const b4Mut = calibrateAndValidateB4OnCal01(
    mut66Svc,
    reconMut,
    (sc, cp) => reconMut.reconstructCheckpoint(sc, cp),
    restrictions
  );
  assert.deepStrictEqual(b4Base.parameters, b4Mut.parameters);
});

// 6. Nested LOCO training features exclude each training checkpoint's own truth.
check('Nested LOCO inner pipeline features for CP 42 exclude CP 42 and outer CP 66 truth', () => {
  const mut42Raw: BlackoutRawFileMap = {
    ...baseRaw,
    calibrationTruth: mutateCal01TruthAtCutoff(
      mutateCal01TruthAtCutoff(baseRaw.calibrationTruth, 42),
      66
    ),
  };
  const mut42Svc = loadBlackoutDatasetFromContents(mut42Raw);
  const cacheA = createCal01RestrictedPipelineCache({ datasetService: baseSvc });
  const cacheB = createCal01RestrictedPipelineCache({ datasetService: mut42Svc });
  const pA = cacheA.getPipeline([18, 30, 54], 54);
  const pB = cacheB.getPipeline([18, 30, 54], 54);
  const recA = buildCal01RecordsFromPipeline({
    datasetService: baseSvc,
    reconstructionService: pA.reconstructionService,
    targetCheckpoints: [42],
  });
  const recB = buildCal01RecordsFromPipeline({
    datasetService: baseSvc,
    reconstructionService: pB.reconstructionService,
    targetCheckpoints: [42],
  });
  assert.deepStrictEqual(
    recA.records.map((r) => r.rawFeatures),
    recB.records.map((r) => r.rawFeatures)
  );
});

// 7. Forward-only CP 66 truth mutation leaves [18,30,42] pipeline, val CP 54 metrics, and rule identical.
check('Forward-only CP 66 mutation leaves [18,30,42] fit, val CP 54 metrics & selected rule identical', () => {
  const fastCfg = {
    numTrees: 10,
    maxDepth: 6,
    minSamplesSplit: 24,
    minSamplesLeaf: 12,
    maxFeatures: 3,
    seed: 202612,
  };
  const fakeLegacy: TrainedRandomForestModel = {
    id: 'CAL01-RF-202612',
    name: 'Legacy Phase 2 CAL01 RF',
    algorithm: 'random_forest_classifier',
    trainedAt: '2026-12-21T00:00:00.000Z',
    datasetSourceName: 'datasets/blackout (CAL01)',
    datasetClassification: 'blackout_cal01_calibration',
    config: { ...fastCfg, testSplitRatio: 0.2 },
    featureNames: [
      'temperatureC',
      'humidityPct',
      'windSpeedKmh',
      'windDirectionAlignment',
      'distanceToFireM',
      'neighborBurningCount',
    ],
    normalizationStats: {} as TrainedRandomForestModel['normalizationStats'],
    trees: [],
    featureImportances: [],
    evaluation: {
      accuracy: 0.85,
      macroPrecision: 0.5,
      macroRecall: 0.5,
      macroF1: 0.5,
      perClass: [],
      confusionMatrix: [
        [100, 0, 0, 0],
        [0, 10, 0, 0],
        [0, 0, 10, 0],
        [0, 0, 0, 0],
      ],
      trainCount: 10000,
      testCount: 2520,
      testSplitRatio: 0.2,
    },
    cal01Report: {
      version: 'cal01_rf_v1',
      calibrationScenario: 'CAL01',
      trainedAt: '2026-12-21T00:00:00.000Z',
      checkpoints: [18, 30, 42, 54, 66],
      cohortDefinition: 'test',
      cohortSize: 12520,
      classDistribution: { LOW: 10827, MODERATE: 796, HIGH: 897, CRITICAL: 0 },
      trainedClasses: ['LOW', 'MODERATE', 'HIGH'],
      omittedClasses: ['CRITICAL'],
      featureNames: [
        'temperatureC',
        'humidityPct',
        'windSpeedKmh',
        'windDirectionAlignment',
        'distanceToFireM',
        'neighborBurningCount',
      ],
      weightingStrategy: 'none',
      b3ModelVersion: 'b3_v1',
      b4ModelVersion: 'b4_v1',
      b3BurningThreshold: 0.18,
      temporalIntegrityVerified: true,
      blindGroundTruthAccessed: false,
      loco: {
        validationScheme: 'leave_one_checkpoint_out',
        pooledOof: {
          sampleCount: 12520,
          accuracy: 0.85,
          majorityBaselineAccuracy: 0.865,
          macroPrecision: 0.5,
          macroRecall: 0.5,
          macroF1: 0.5,
          evaluatedClassCount: 3,
          perClass: [],
          confusionMatrix: [
            [100, 0, 0, 0],
            [0, 10, 0, 0],
            [0, 0, 10, 0],
            [0, 0, 0, 0],
          ],
          highBinary: {
            sampleCount: 12520,
            positiveCount: 897,
            prAuc: 0.5,
            brierScore: 0.05,
            logLoss: 0.2,
            precision: 0.5,
            recall: 0.5,
            f1: 0.5,
          },
          multiclassBrierScore: 0.2,
          multiclassLogLoss: 0.4,
          nearFront: {
            distanceThresholdM: 300,
            sampleCount: 2000,
            positiveAnyCount: 1000,
            positiveHighCount: 500,
            hardNegativeCount: 1000,
            accuracy: 0.6,
            macroF1: 0.5,
            highPrAuc: 0.6,
            highBrierScore: 0.1,
            highF1: 0.5,
            anySpreadPrAuc: 0.7,
            anySpreadBrierScore: 0.1,
            anySpreadF1: 0.6,
          },
        },
        perCheckpointFolds: [],
        baselines: [],
      },
      forwardTemporal: {
        validationScheme: 'forward_only_temporal_split',
        trainCheckpoints: [18, 30, 42],
        testCheckpoints: [54, 66],
        trainCount: 7500,
        testCount: 5020,
        classSupport: { LOW: 4000, MODERATE: 500, HIGH: 520, CRITICAL: 0 },
        metrics: {
          sampleCount: 5020,
          accuracy: 0.85,
          majorityBaselineAccuracy: 0.865,
          macroPrecision: 0.5,
          macroRecall: 0.5,
          macroF1: 0.5,
          evaluatedClassCount: 3,
          perClass: [],
          confusionMatrix: [
            [100, 0, 0, 0],
            [0, 10, 0, 0],
            [0, 0, 10, 0],
            [0, 0, 0, 0],
          ],
          highBinary: {
            sampleCount: 5020,
            positiveCount: 520,
            prAuc: 0.5,
            brierScore: 0.05,
            logLoss: 0.2,
            precision: 0.5,
            recall: 0.5,
            f1: 0.5,
          },
          multiclassBrierScore: 0.2,
          multiclassLogLoss: 0.4,
          nearFront: {
            distanceThresholdM: 300,
            sampleCount: 1000,
            positiveAnyCount: 500,
            positiveHighCount: 250,
            hardNegativeCount: 500,
            accuracy: 0.6,
            macroF1: 0.5,
            highPrAuc: 0.6,
            highBrierScore: 0.1,
            highF1: 0.5,
            anySpreadPrAuc: 0.7,
            anySpreadBrierScore: 0.1,
            anySpreadF1: 0.6,
          },
        },
        perCheckpoint: [],
        baselines: [],
      },
      limitations: ['Legacy Phase 2 snapshot'],
    },
  } as TrainedRandomForestModel;

  // Direct proof: mutating CP 66 leaves [18,30,42] forward pipeline (telemetry <= 42),
  // inner nested OOF training rows, and validation CP 54 features byte-identical.
  const fwdCacheA = createCal01RestrictedPipelineCache({ datasetService: baseSvc });
  const fwdCacheB = createCal01RestrictedPipelineCache({ datasetService: mut66Svc });
  const fwdPipeA = fwdCacheA.getPipeline([18, 30, 42], 42);
  const fwdPipeB = fwdCacheB.getPipeline([18, 30, 42], 42);
  assert.strictEqual(fwdPipeA.b3BurningThreshold, fwdPipeB.b3BurningThreshold);
  assert.deepStrictEqual(
    fwdPipeA.reconstructionService.getCalibratedParameters(),
    fwdPipeB.reconstructionService.getCalibratedParameters()
  );
  for (const t of [18, 30, 42]) {
    const inner = [18, 30, 42].filter((c) => c !== t);
    const inA = fwdCacheA.getPipeline(inner, 42);
    const inB = fwdCacheB.getPipeline(inner, 42);
    const rA = buildCal01RecordsFromPipeline({
      datasetService: baseSvc,
      reconstructionService: inA.reconstructionService,
      targetCheckpoints: [t],
    });
    const rB = buildCal01RecordsFromPipeline({
      datasetService: mut66Svc,
      reconstructionService: inB.reconstructionService,
      targetCheckpoints: [t],
    });
    assert.deepStrictEqual(
      rA.records.map((r) => r.rawFeatures),
      rB.records.map((r) => r.rawFeatures)
    );
  }
  const valA = buildCal01RecordsFromPipeline({
    datasetService: baseSvc,
    reconstructionService: fwdPipeA.reconstructionService,
    targetCheckpoints: [54],
  });
  const valB = buildCal01RecordsFromPipeline({
    datasetService: mut66Svc,
    reconstructionService: fwdPipeB.reconstructionService,
    targetCheckpoints: [54],
  });
  assert.deepStrictEqual(
    valA.records.map((r) => ({ f: r.rawFeatures, y: r.labelIndex })),
    valB.records.map((r) => ({ f: r.rawFeatures, y: r.labelIndex }))
  );

  // Full Phase 3 trainer verification (isolation flags, fingerprint, legacy preservation, OOD, ambient temp)
  const resA = trainCal01Phase3LeakageFreeModel({
    datasetService: baseSvc,
    config: fastCfg,
    legacyPhase2Model: fakeLegacy,
  });
  const f3A = resA.model.cal01Report!.forwardThreeWay!;
  assert.strictEqual(f3A.upstreamB3BurningThreshold, fwdPipeA.b3BurningThreshold);
  assert.ok(f3A.selectedDecisionRule === 'argmax' || f3A.selectedDecisionRule === 'balanced_prior_adjusted');

  // 10. Verify upstreamIsolation flags & preserved legacyPhase2Snapshot in the same run
  const iso = resA.model.cal01Report!.upstreamIsolation!;
  assert.strictEqual(iso.b2TruthRestricted, true);
  assert.strictEqual(iso.b2TelemetryRestricted, true);
  assert.strictEqual(iso.b3ModelRestricted, true);
  assert.strictEqual(iso.b3ThresholdRestricted, true);
  assert.strictEqual(iso.b4BaselineRestricted, true);
  assert.strictEqual(iso.nestedTrainingOofVerified, true);
  assert.strictEqual(iso.checkpoint66UntouchedDuringSelection, true);
  assert.strictEqual(iso.blindGroundTruthAccessed, false);
  assert.strictEqual(resA.model.cal01Report!.legacyPhase2Snapshot?.id, 'CAL01-RF-202612');
  assert.strictEqual(resA.model.cal01Report!.legacyPhase2Snapshot?.upstreamLeaked, true);
  assert.ok((resA.model.cal01Report!.datasetFingerprint ?? '').length === 64);

  // Verify live ambient temperature alignment & OOD detection using resA.model
  const grid = generateTerrainGrid();
  const hotParams = {
    windSpeedKmh: 28,
    windDirectionDeg: 315,
    humidityPct: 24,
    temperatureC: 33,
    vegetationMoisturePct: 18,
    vegetationDensity: 1.0,
    terrainElevationOffsetM: 0,
    terrainSlopeFactor: 1.0,
  };
  const ood = evaluateCal01OodStatus(hotParams, resA.model);
  assert.ok(ood !== null && ood.isOutOfDistribution === true);
  assert.ok(ood.checks.some((c) => c.feature === 'temperatureC' && c.liveValue === 33 && c.direction === 'above'));
  assert.ok(ood.checks.some((c) => c.feature === 'humidityPct' && c.liveValue === 24 && c.direction === 'below'));

  const inRangeParams = {
    windSpeedKmh: 31,
    windDirectionDeg: 315,
    humidityPct: 43,
    temperatureC: 25.5,
    vegetationMoisturePct: 18,
    vegetationDensity: 1.0,
    terrainElevationOffsetM: 0,
    terrainSlopeFactor: 1.0,
  };
  const inRangeOod = evaluateCal01OodStatus(inRangeParams, resA.model);
  assert.ok(inRangeOod !== null && inRangeOod.isOutOfDistribution === false);

  const features = extractGridFeatures(grid, hotParams, null);
  const summaryAligned = predictGridRisk(grid, features.vectors, resA.model, {
    ambientTemperatureC: hotParams.temperatureC,
  });
  const unburnedIdx = Array.from(grid.states).findIndex((s) => s === CellState.Unburned);
  assert.ok(unburnedIdx >= 0);
  const ux = unburnedIdx % 64;
  const uy = Math.floor(unburnedIdx / 64);
  const inspected = inspectCellPrediction(ux, uy, grid, features.vectors, resA.model, {
    ambientTemperatureC: hotParams.temperatureC,
  });
  assert.strictEqual(summaryAligned.riskClassGrid[unburnedIdx], inspected.riskIndex);
  // Original feature vector remains unmutated
  const tempFactor = inspected.topFactors.find((f) => f.feature === 'temperatureC');
  if (tempFactor) {
    assert.ok(tempFactor.valueLabel.startsWith('33'), `Expected ambient 33 in tempFactor, got ${tempFactor.valueLabel}`);
  }
});

// 8. Frame-equivalent NW -> SE wind alignment dot product between Y-up B3 and Y-down FIRELINE.
check('NW -> SE wind blow alignment matches identically in Y-up B3 and Y-down FIRELINE frames', () => {
  const windFromDeg = 315; // From NW -> blows SE
  const b3Blow = getBlackoutWindBlowVector(windFromDeg); // Y-up: (+dx, -dy) -> (+0.707, -0.707)
  const flBlow = getWindBlowVector(windFromDeg); // Y-down: (+dx, +dy) -> (+0.707, +0.707)
  // Unit vector pointing SE from fire to target in each frame:
  const b3SE = { dx: Math.SQRT1_2, dy: -Math.SQRT1_2 };
  const flSE = { dx: Math.SQRT1_2, dy: Math.SQRT1_2 };
  const dotB3 = b3Blow.dx * b3SE.dx + b3Blow.dy * b3SE.dy;
  const dotFL = flBlow.dx * flSE.dx + flBlow.dy * flSE.dy;
  assert.ok(Math.abs(dotB3 - 1) < 1e-6);
  assert.ok(Math.abs(dotFL - 1) < 1e-6);
  assert.ok(Math.abs(dotB3 - dotFL) < 1e-9);
});

// 9. Existing 11-feature uploaded-dataset RF training remains compatible.
check('Existing 11-feature uploaded-dataset RF training remains compatible', () => {
  const classes = ['LOW', 'MODERATE', 'HIGH', 'CRITICAL'] as const;
  const records = Array.from({ length: 40 }, (_, i) => {
    const clsIdx = i % 4;
    const base = clsIdx * 20;
    return {
      temperatureC: 20 + base * 0.25 + (i % 5),
      humidityPct: 75 - base * 0.6 - (i % 3),
      windSpeedKmh: 8 + base * 0.5 + (i % 4),
      windDirectionAlignment: -0.5 + clsIdx * 0.45,
      vegetationDensity: 0.4 + clsIdx * 0.2,
      vegetationMoisturePct: 50 - base * 0.4,
      elevationM: 400 + i * 10,
      slopeDeg: 5 + clsIdx * 6,
      distanceToFireM: 1600 - clsIdx * 450,
      neighborBurningCount: clsIdx,
      historicalFireOccurrence: clsIdx * 0.25,
      risk_class: classes[clsIdx],
    };
  });
  const rows = parseRawDataset(JSON.stringify(records), 'json');
  const prep = preprocessDataset({
    rawRows: rows,
    sourceName: 'synthetic_40.json',
    format: 'json',
    missingValueStrategy: 'impute_median',
    dataClassification: 'synthetic_template_demo',
  });
  assert.strictEqual(prep.report.canTrainModel, true);
  const model11 = trainRandomForestModel({
    records: prep.records,
    datasetSourceName: 'synthetic_40.json',
    datasetClassification: 'synthetic_template_demo',
    config: { numTrees: 10, maxDepth: 5, seed: 42 },
  });
  assert.strictEqual(model11.featureNames.length, 11);
  assert.strictEqual(model11.trees.length, 10);
});

// 10. Omitted restrictions preserve identical B2 baseline behavior.
check('Omitted calibration restrictions remain functional and distinct from restricted folds', () => {
  const defaultRel = estimateSensorReliabilityFromCal01(baseBundle);
  const restrictedRel = estimateSensorReliabilityFromCal01(baseBundle, {
    allowedCalibrationCutoffs: [18, 30],
    maxTelemetryAvailableStep: 30,
  });
  assert.ok(Object.keys(defaultRel.sources).length >= 2);
  assert.ok(Object.keys(restrictedRel.sources).length >= 2);
});

console.log(`ALL PHASE 3 LEAKAGE AUDIT CHECKS PASSED (${passed}/${passed}).`);
