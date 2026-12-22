/**
 * Stage II Contract & Typed API Client Verification Tests
 *
 * Verifies:
 * 1. Exact compile-time & runtime structural parity between Stage I backend types
 *    (server/blackoutIntelligenceWorker.ts) and frontend contracts (src/blackout/b34ViewTypes.ts).
 * 2. Exact API paths and URL query parameter encoding for catalog, checkpoint, and cell endpoints.
 * 3. Successful response handling with realistic Stage I shapes, preserving nullable fields as null.
 * 4. HTTP 400, 404, 503, and 500 error handling with status, error code, message, and payload preservation.
 * 5. Missing, non-JSON, `{ ok: false }`, and incomplete/malformed 200 response rejection.
 * 6. Live round-trip compatibility against the real Stage I Express router + persistent worker
 *    (CAL01 + BLIND01 catalog, checkpoint, cell, and real 400/404 errors).
 * 7. Non-interference with existing FIRELINE API methods.
 */

import assert from 'node:assert/strict';
import http from 'node:http';
import express from 'express';
import { firelineApi } from '../lib/api.ts';
import {
  BLACKOUT_STATE_CLASSIFICATION_CODES,
  BLACKOUT_STATE_CLASSIFICATION_LEGEND,
  type B4VulnerableZoneItem,
  type BlackoutCartesianQuadrantSummary,
  type BlackoutIntelligenceApiError,
  type BlackoutIntelligenceCacheMetadata,
  type BlackoutIntelligenceCatalogResponse,
  type BlackoutIntelligenceCellResponse,
  type BlackoutIntelligenceCheckpointResponse,
  type HighUncertaintyPerimeterZone,
} from './b34ViewTypes.ts';
import {
  STATE_CLASSIFICATION_CODES as WORKER_STATE_CODES,
  STATE_CLASSIFICATION_LEGEND as WORKER_STATE_LEGEND,
  type B4VulnerableZoneItem as WorkerVulnerableZoneItem,
  type BlackoutCartesianQuadrantSummary as WorkerQuadrantSummary,
  type BlackoutIntelligenceCacheMetadata as WorkerCacheMetadata,
  type BlackoutIntelligenceCatalogPayload as WorkerCatalogPayload,
  type BlackoutIntelligenceCellPayload as WorkerCellPayload,
  type BlackoutIntelligenceCheckpointPayload as WorkerCheckpointPayload,
  type HighUncertaintyPerimeterZone as WorkerHighUncertaintyZone,
} from '../../server/blackoutIntelligenceWorker.ts';
import { createBlackoutIntelligenceController } from '../../server/blackoutIntelligenceRoutes.ts';

// ---------------------------------------------------------------------------
// Compile-time Bidirectional Structural Parity Proofs (checked by tsc --noEmit)
// ---------------------------------------------------------------------------
type IsExact<A, B> = [A] extends [B] ? ([B] extends [A] ? true : false) : false;
type AssertTrue<T extends true> = T;

type _ExactCatalog = AssertTrue<
  IsExact<{ ok: true } & WorkerCatalogPayload, BlackoutIntelligenceCatalogResponse>
>;
type _ExactCheckpoint = AssertTrue<
  IsExact<{ ok: true } & WorkerCheckpointPayload, BlackoutIntelligenceCheckpointResponse>
>;
type _ExactCell = AssertTrue<
  IsExact<{ ok: true } & WorkerCellPayload, BlackoutIntelligenceCellResponse>
>;
type _ExactCache = AssertTrue<
  IsExact<WorkerCacheMetadata, BlackoutIntelligenceCacheMetadata>
>;
type _ExactVulnZone = AssertTrue<
  IsExact<WorkerVulnerableZoneItem, B4VulnerableZoneItem>
>;
type _ExactQuadrant = AssertTrue<
  IsExact<WorkerQuadrantSummary, BlackoutCartesianQuadrantSummary>
>;
type _ExactHighUncZone = AssertTrue<
  IsExact<WorkerHighUncertaintyZone, HighUncertaintyPerimeterZone>
>;

// Keep type assertions referenced so strict unused checks never complain
const _typeParityProofs: [
  _ExactCatalog,
  _ExactCheckpoint,
  _ExactCell,
  _ExactCache,
  _ExactVulnZone,
  _ExactQuadrant,
  _ExactHighUncZone,
] = [true, true, true, true, true, true, true];
void _typeParityProofs;

// ---------------------------------------------------------------------------
// Realistic Stage I Fixtures (strictly derived from real Stage I responses,
// with explicit null fields preserved rather than fabricated zeros)
// ---------------------------------------------------------------------------

function makeMetricFixture() {
  return {
    sampleCount: 4096,
    positiveCount: 120,
    predictedPositiveCount: 118,
    brierScore: 0.0124,
    logLoss: 0.0489,
    precision: 0.89,
    recall: 0.875,
    f1Score: 0.8824,
    iou: 0.7896,
    expectedCalibrationError: 0.0081,
  };
}

function makeCatalogFixture(): BlackoutIntelligenceCatalogResponse {
  return {
    ok: true,
    datasetAvailable: true,
    coordinateConvention: {
      gridSize: 64,
      totalCells: 4096,
      cellMeters: 100,
      minutesPerStep: 10,
      indexFormula: 'y * 64 + x',
      xAxis: 'east_increasing',
      yAxis: 'north_increasing',
      note: 'THE BLACKOUT uses Cartesian coordinates (+x East, +y North), distinct from FIRELINE synthetic screen-space (+y South).',
    },
    scenarios: [
      {
        scenarioId: 'CAL01',
        split: 'calibration',
        isCalibrationScenario: true,
        isBlindScenario: false,
        groundTruthAccessible: false,
        initialStep: 0,
        lastTruthStep: 66,
        initialIgnitionCell: 'C2015',
        initialIgnitionCoord: { cellId: 'C2015', index: 2015, x: 31, y: 31 },
        checkpoints: [
          {
            cutoffStep: 42,
            cutoffMinute: 420,
            horizon30mSteps: 3,
            horizon60mSteps: 6,
            targetStep30m: 45,
            targetStep60m: 48,
          },
        ],
      },
      {
        scenarioId: 'BLIND01',
        split: 'blind',
        isCalibrationScenario: false,
        isBlindScenario: true,
        groundTruthAccessible: false,
        initialStep: 0,
        lastTruthStep: null,
        initialIgnitionCell: 'C1820',
        initialIgnitionCoord: null,
        checkpoints: [
          {
            cutoffStep: 42,
            cutoffMinute: null,
            horizon30mSteps: 3,
            horizon60mSteps: 6,
            targetStep30m: 45,
            targetStep60m: 48,
          },
        ],
      },
    ],
    sensorSources: [
      {
        row: 2,
        source_id: 'SAT_IR',
        sensor_type: 'satellite_thermal',
        thermal_units: 'pct',
        description: 'Orbital IR pass',
        normalizedThermalUnit: 'pct',
        valid: true,
      },
    ],
    models: {
      b3: {
        version: 'b3_phys_obs_logistic_v1',
        methodology: 'cal01_calibrated_hidden_state_logistic_plus_physics_prior',
        calibrationScenario: 'CAL01',
        validationScheme: 'leave_one_checkpoint_out_cv',
        checkpointsEvaluated: [18, 30, 42, 54, 66],
        burningThreshold: 0.42,
        affectedThreshold: 0.48,
        unknownUncertaintyThreshold: 0.65,
      },
      b4: {
        version: 'b4_phys_cohort_logistic_v1',
        methodology: 'cal01_calibrated_causal_spread_logistic_plus_survival_curve',
        calibrationScenario: 'CAL01',
        validationScheme: 'leave_one_checkpoint_out_cv',
        checkpointsEvaluated: [18, 30, 42, 54, 66],
        newAffected30Threshold: 0.35,
        newAffected60Threshold: 0.38,
        burning30Threshold: 0.4,
        burning60Threshold: 0.4,
        meanBurnDurationSteps: 6.2,
      },
    },
    cal01ValidationSummary: {
      calibrationScenario: 'CAL01',
      validationScopeNote: 'CAL01 leave-one-checkpoint-out CV only.',
      b3: {
        burningPooledLoco: makeMetricFixture(),
        affectedPooledLoco: makeMetricFixture(),
      },
      b4: {
        newAffected30mPooledLoco: makeMetricFixture(),
        newAffected60mPooledLoco: makeMetricFixture(),
        cumulativeAffected30mPooledLoco: makeMetricFixture(),
        cumulativeAffected60mPooledLoco: makeMetricFixture(),
        activeBurning120mCausalValidation: {
          evaluatedPairs: [{ fromCutoffStep: 30, toTargetStep: 42 }],
          overall: makeMetricFixture(),
          note: 'Direct 120m active burning validation.',
        },
        directActiveBurningTruthAt30m60m: false,
      },
    },
    provenance: {
      datasetName: 'THE BLACKOUT',
      dataOrigin: 'supplied_local_csv',
      sourceDirectory: null,
      offlineCapable: true,
      fileHashes: {
        sensorSources: 'hash1',
        scenarioCatalog: 'hash2',
        checkpoints: 'hash3',
        thermalPackets: 'hash4',
        weatherPackets: 'hash5',
        calibrationTruth: 'hash6',
      },
      blindScenariosIsolated: ['BLIND01', 'BLIND02'],
      blindGroundTruthAccessed: false,
      assetRegistryAvailable: false,
      terrainRasterAvailable: false,
      limitations: ['No direct 30m/60m active burning truth in calibration_truth.csv.'],
    },
    workerMetadata: {
      initializedInWorker: true,
      initDurationMs: 21000,
      maxCacheEntries: 6,
    },
  };
}

function makeHeatmapFixture(label: string) {
  return {
    width: 64,
    height: 64,
    values: new Array<number>(4096).fill(0),
    min: 0,
    max: 0.91,
    label,
    unit: 'probability',
  };
}

function makeWeatherVariableFixture(
  variable: 'temp_c' | 'humidity_pct' | 'wind_speed_ms' | 'wind_from_deg',
  unit: 'C' | 'pct' | 'm/s' | 'deg',
  fusedValue: number | null
) {
  return {
    variable,
    unit,
    fusedValue,
    evidenceState: fusedValue === null ? ('insufficient_evidence' as const) : ('fused' as const),
    observationCount: fusedValue === null ? 0 : 4,
    uniqueStationCount: fusedValue === null ? 0 : 2,
    rejectedCount: 1,
    missingCount: fusedValue === null ? 2 : 0,
    duplicateCount: 0,
    anomalyCandidateCount: 0,
    confidence: fusedValue === null ? 0.1 : 0.85,
    uncertainty: fusedValue === null ? 0.9 : 0.15,
    spread: null,
    circularResultantLength: null,
    freshness: {
      latestEventStep: fusedValue === null ? null : 42,
      earliestEventStep: fusedValue === null ? null : 40,
      minAgeSteps: fusedValue === null ? null : 0,
      weightedMeanAgeSteps: fusedValue === null ? null : 1,
      meanLatencySteps: fusedValue === null ? null : 0.5,
      freshnessScore: fusedValue === null ? 0 : 0.92,
    },
    anomalyPacketIds: [],
    contributingStationIds: fusedValue === null ? [] : ['WX1', 'WX2'],
    rejectedPackets: [],
  };
}

function makeCheckpointFixture(): BlackoutIntelligenceCheckpointResponse {
  return {
    ok: true,
    scenarioId: 'BLIND01',
    split: 'blind',
    isBlindScenario: true,
    cutoffStep: 42,
    cutoffMinute: null,
    horizon30mSteps: 3,
    horizon60mSteps: 6,
    targetStep30m: 45,
    targetStep60m: 48,
    initialIgnitionCell: 'C2015',
    coordinateConvention: {
      gridSize: 64,
      totalCells: 4096,
      indexFormula: 'y * 64 + x',
      xAxis: 'east_increasing',
      yAxis: 'north_increasing',
    },
    weatherAtCutoff: {
      scenarioId: 'BLIND01',
      cutoffStep: 42,
      temperature: makeWeatherVariableFixture('temp_c', 'C', 32.4),
      humidity: makeWeatherVariableFixture('humidity_pct', 'pct', 19.2),
      windSpeed: makeWeatherVariableFixture('wind_speed_ms', 'm/s', 7.8),
      windDirection: makeWeatherVariableFixture('wind_from_deg', 'deg', null),
      totalEligiblePackets: 44,
      uniquePackets: 42,
      duplicatePackets: 2,
      overallConfidence: 0.72,
      overallUncertainty: 0.28,
      notes: ['Wind direction unavailable at cutoff due to sentinel filtering.'],
    },
    b3: {
      summary: {
        totalCells: 4096,
        directlyObservedCells: 912,
        spatiallyInferredCells: 3184,
        activeBurningCells: 64,
        previouslyAffectedCells: 185,
        unaffectedCells: 3820,
        unknownInsufficientEvidenceCells: 27,
        expectedBurningAreaCells: 61.4,
        expectedAffectedAreaCells: 251.2,
        meanConfidence: 0.88,
        meanUncertainty: 0.12,
        meanUncertaintyObserved: 0.08,
        meanUncertaintyInferred: 0.14,
      },
      visualization: {
        scenarioId: 'BLIND01',
        cutoffStep: 42,
        cutoffMinute: null,
        burningProbabilityHeatmap: makeHeatmapFixture('Burning Prob'),
        affectedProbabilityHeatmap: makeHeatmapFixture('Affected Prob'),
        uncertaintyHeatmap: makeHeatmapFixture('Uncertainty'),
        observedVsInferredMap: {
          width: 64,
          height: 64,
          codes: new Array<number>(4096).fill(0),
          observedCount: 912,
          inferredCount: 3184,
          legend: { 0: 'inferred', 1: 'observed_stale', 2: 'observed_reliable' },
        },
        perimeter: {
          activeBurningPerimeterCellIds: ['C2015'],
          activeBurningPerimeterIndices: [2015],
          affectedPerimeterCellIds: ['C2015'],
          affectedPerimeterIndices: [2015],
          activeBurningCellCount: 64,
          affectedCellCount: 249,
        },
        stateCounts: {
          unaffected: 3820,
          active_burning: 64,
          previously_affected: 185,
          unknown_insufficient_evidence: 27,
        },
      },
      previouslyAffectedHeatmap: makeHeatmapFixture('Reconstructed Previously Affected Probability'),
      stateClassificationGrid: new Array<number>(4096).fill(0),
      stateClassificationLegend: { ...BLACKOUT_STATE_CLASSIFICATION_LEGEND },
    },
    b4: {
      summary: {
        totalCells: 4096,
        directlyObservedCells: 912,
        spatiallyInferredCells: 3184,
        expectedCurrentBurningAreaCells: 61.4,
        expectedCurrentAffectedAreaCells: 251.2,
        expectedBurningArea30mCells: 58.1,
        expectedBurningArea60mCells: 54.0,
        expectedNewlyAffectedArea30mCells: 42.3,
        expectedNewlyAffectedArea60mCells: 89.7,
        expectedAffectedArea30mCells: 293.5,
        expectedAffectedArea60mCells: 340.9,
        predictedBurningCells30m: 56,
        predictedBurningCells60m: 52,
        predictedNewlyAffectedCells30m: 41,
        predictedNewlyAffectedCells60m: 86,
        meanConfidence30m: 0.84,
        meanUncertainty30m: 0.16,
        meanConfidence60m: 0.79,
        meanUncertainty60m: 0.21,
        dominantWindBlowVectorCartesian: null,
        dominantSpreadBearingDeg: null,
      },
      visualization: {
        scenarioId: 'BLIND01',
        cutoffStep: 42,
        cutoffMinute: null,
        targetStep30m: 45,
        targetStep60m: 48,
        burning30mHeatmap: makeHeatmapFixture('B30'),
        burning60mHeatmap: makeHeatmapFixture('B60'),
        newlyAffected30mHeatmap: makeHeatmapFixture('N30'),
        newlyAffected60mHeatmap: makeHeatmapFixture('N60'),
        expectedAffected30mHeatmap: makeHeatmapFixture('E30'),
        expectedAffected60mHeatmap: makeHeatmapFixture('E60'),
        uncertainty30mHeatmap: makeHeatmapFixture('U30'),
        uncertainty60mHeatmap: makeHeatmapFixture('U60'),
        predictedPerimeter30m: {
          horizonMinutes: 30,
          predictedBurningPerimeterCellIds: ['C2016'],
          predictedBurningPerimeterIndices: [2016],
          predictedAffectedPerimeterCellIds: ['C2016'],
          predictedAffectedPerimeterIndices: [2016],
          newlyAffectedZoneCellIds: ['C2016'],
          newlyAffectedZoneIndices: [2016],
          predictedBurningCellCount: 56,
          predictedAffectedCellCount: 290,
          newlyAffectedCellCount: 41,
        },
        predictedPerimeter60m: {
          horizonMinutes: 60,
          predictedBurningPerimeterCellIds: ['C2017'],
          predictedBurningPerimeterIndices: [2017],
          predictedAffectedPerimeterCellIds: ['C2017'],
          predictedAffectedPerimeterIndices: [2017],
          newlyAffectedZoneCellIds: ['C2017'],
          newlyAffectedZoneIndices: [2017],
          predictedBurningCellCount: 52,
          predictedAffectedCellCount: 335,
          newlyAffectedCellCount: 86,
        },
        currentVsForecastComparison: {
          scenarioId: 'BLIND01',
          cutoffStep: 42,
          targetStep30m: 45,
          targetStep60m: 48,
          burningDelta30mGrid: new Array<number>(4096).fill(0),
          burningDelta60mGrid: new Array<number>(4096).fill(0),
          affectedDelta30mGrid: new Array<number>(4096).fill(0),
          affectedDelta60mGrid: new Array<number>(4096).fill(0),
          uncertaintyDelta30mGrid: new Array<number>(4096).fill(0),
          uncertaintyDelta60mGrid: new Array<number>(4096).fill(0),
          expectedExpansionCells30m: 42.3,
          expectedExpansionCells60m: 89.7,
          expectedBurnoutCells30m: 15.1,
          expectedBurnoutCells60m: 31.2,
          dominantSpreadBearingDeg: null,
        },
      },
      vulnerableZones: [
        {
          cellId: 'C2080',
          cellIndex: 2080,
          x: 32,
          y: 32,
          quadrant: 'NE',
          newlyAffectedProbability30m: 0.48,
          newlyAffectedProbability60m: 0.74,
          expectedAffectedProbability60m: 0.79,
          burningProbability60m: 0.52,
          uncertainty30m: 0.31,
          uncertainty60m: 0.39,
          currentState: 'unaffected',
          currentObservationStatus: 'spatially_inferred',
          distanceToActiveFrontCells: 2,
          dominantSpreadBearingDeg: null,
          windAlignmentScore: 0,
        },
      ],
      quadrantSummaries: [
        {
          quadrant: 'NW',
          label: 'Northwest Quadrant (Cartesian +y North)',
          xRange: [0, 31],
          yRange: [32, 63],
          coordinateConvention: 'cartesian_plus_x_east_plus_y_north',
          cellCount: 1024,
          expectedCurrentBurningHa: 12.1,
          expectedCurrentAffectedHa: 45.2,
          expectedNewlyAffected30mHa: 8.4,
          expectedNewlyAffected60mHa: 17.6,
          expectedCumulativeAffected60mHa: 62.8,
          maxNewlyAffected60mProb: 0.68,
          meanUncertainty60m: 0.22,
          unknownStateCells: 4,
          directlyObservedCells: 210,
          spatiallyInferredCells: 814,
        },
      ],
      highUncertaintyPerimeterZones: [
        {
          cellId: 'C2080',
          cellIndex: 2080,
          x: 32,
          y: 32,
          quadrant: 'NE',
          currentUncertainty: 0.34,
          uncertainty30m: 0.39,
          uncertainty60m: 0.48,
          newlyAffectedProbability60m: 0.74,
          burningProbability60m: 0.52,
          currentState: 'unknown_insufficient_evidence',
          currentObservationStatus: 'spatially_inferred',
          lowConfidenceReasons: ['unobserved_current_state', 'missing_weather_variables'],
        },
      ],
    },
    temporalIntegrity: {
      enforcedRule: 'available_step <= cutoff_step',
      excludedLateThermalCount: 9222,
      excludedLateWeatherCount: 623,
      maxIncludedAvailableStep: null,
      verifiedNoLeakage: true,
    },
    provenance: {
      datasetName: 'THE BLACKOUT',
      dataOrigin: 'supplied_local_csv',
      sourceDirectory: null,
      offlineCapable: true,
      calibrationScenario: 'CAL01',
      b3ModelVersion: 'b3_phys_obs_logistic_v1',
      b4ModelVersion: 'b4_phys_cohort_logistic_v1',
      blindGroundTruthAccessed: false,
      assetRegistryAvailable: false,
      terrainRasterAvailable: false,
      b3CalibrationCaveat: 'Calibrated exclusively on CAL01.',
      b4CalibrationCaveat: 'Calibrated exclusively on CAL01.',
    },
    cache: {
      hit: false,
      cacheSize: 1,
      maxCacheEntries: 6,
      cacheHits: 0,
      cacheMisses: 1,
      cacheEvictions: 0,
    },
  };
}

function makeCellFixture(): BlackoutIntelligenceCellResponse {
  const checkpoint = makeCheckpointFixture();
  return {
    ok: true,
    scenarioId: 'BLIND01',
    split: 'blind',
    isBlindScenario: true,
    cutoffStep: 42,
    cutoffMinute: null,
    targetStep30m: 45,
    targetStep60m: 48,
    coordinate: {
      x: 32,
      y: 32,
      index: 2080,
      cellId: 'C2080',
      quadrant: 'NE',
      indexFormula: 'y * 64 + x',
      xAxis: 'east_increasing',
      yAxis: 'north_increasing',
    },
    currentState: {
      cellId: 'C2080',
      cellIndex: 2080,
      x: 32,
      y: 32,
      burningProbability: 0.05,
      affectedProbability: 0.08,
      previouslyAffectedProbability: 0.03,
      stateClassification: 'unaffected',
      confidence: 0.66,
      uncertainty: 0.34,
      observationStatus: 'spatially_inferred',
      directFusedThermalPct: null,
      recentThermalPct: null,
      historicalPeakThermalPct: null,
      contributingObservationIds: [],
      environmentalEvidence: {
        windSpeedMs: 7.8,
        windFromDeg: null,
        windBlowVectorCartesian: null,
        temperatureC: 32.4,
        humidityPct: 19.2,
        atmosphericSpreadIndex: 0.71,
        upwindNeighborFireSupport: 0.42,
        neighborAffectedSupport: 0.51,
        physicsBurningPrior: 0.09,
        physicsAffectedPrior: 0.12,
        estimatedArrivalStep: null,
        distanceFromIgnitionCells: 1.41,
      },
      reconstructionMethod: 'b3_phys_obs_logistic_v1',
      lowConfidenceReasons: ['unobserved_cell', 'low_weather_directional_consensus'],
    },
    spreadForecast: {
      cellId: 'C2080',
      cellIndex: 2080,
      x: 32,
      y: 32,
      currentState: 'unaffected',
      currentBurningProbability: 0.05,
      currentAffectedProbability: 0.08,
      currentObservationStatus: 'spatially_inferred',
      burningProbability30m: 0.34,
      burningProbability60m: 0.52,
      newlyAffectedProbability30m: 0.48,
      newlyAffectedProbability60m: 0.74,
      expectedAffectedProbability30m: 0.56,
      expectedAffectedProbability60m: 0.79,
      confidence30m: 0.61,
      uncertainty30m: 0.39,
      confidence60m: 0.52,
      uncertainty60m: 0.48,
      confidence: 0.565,
      uncertainty: 0.435,
      predictedSpreadDirection: {
        blowVectorCartesian: null,
        dominantSpreadBearingDeg: null,
        localFrontAdvanceVector: { dx: 0.7071, dy: 0.7071 },
        windAlignmentScore: 0,
      },
      contributingEvidence: {
        currentBurningProbability: 0.05,
        currentAffectedProbability: 0.08,
        currentObservationStatus: 'spatially_inferred',
        currentUncertainty: 0.34,
        directFusedThermalPct: null,
        windSpeedMs: 7.8,
        windFromDeg: null,
        temperatureC: 32.4,
        humidityPct: 19.2,
        atmosphericSpreadIndex: 0.71,
        fuelMoistureProxyPct: 11.4,
        physicsNewAffected30Prior: 0.41,
        physicsNewAffected60Prior: 0.69,
        physicsBurning30Prior: 0.31,
        physicsBurning60Prior: 0.49,
        upwindActiveFireExposure30: 0.44,
        upwindActiveFireExposure60: 0.62,
        distanceToActiveFrontCells: 2,
        contributingObservationIds: [],
      },
      lowConfidenceReasons: ['unobserved_current_state', 'missing_weather_variables'],
      forecastMethod: 'b4_phys_cohort_logistic_v1',
    },
    temporalIntegrity: checkpoint.temporalIntegrity,
    provenance: checkpoint.provenance,
    cache: {
      hit: true,
      cacheSize: 1,
      maxCacheEntries: 6,
      cacheHits: 1,
      cacheMisses: 1,
      cacheEvictions: 0,
    },
  };
}

// ---------------------------------------------------------------------------
// Test Harness
// ---------------------------------------------------------------------------

interface TestResult {
  name: string;
  passed: boolean;
  error?: unknown;
}

const results: TestResult[] = [];
const realFetch = globalThis.fetch;

async function withMockFetch(
  handler: (url: string, init?: RequestInit) => Promise<Response> | Response,
  fn: () => Promise<void>
): Promise<void> {
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url =
      typeof input === 'string'
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;
    return handler(url, init);
  }) as typeof fetch;

  try {
    await fn();
  } finally {
    globalThis.fetch = realFetch;
  }
}

async function runTest(name: string, fn: () => Promise<void> | void): Promise<void> {
  try {
    await fn();
    results.push({ name, passed: true });
    console.log(`PASS  ${name}`);
  } catch (error) {
    results.push({ name, passed: false, error });
    console.error(`FAIL  ${name}`);
    console.error(error);
  }
}

async function startLiveStage1Server(): Promise<{
  baseUrl: string;
  close: () => Promise<void>;
}> {
  const controller = createBlackoutIntelligenceController({ maxCacheEntries: 4 });
  const app = express();
  app.use('/api/blackout/intelligence', controller.router);
  const server = http.createServer(app);
  server.keepAliveTimeout = 60_000;
  await new Promise<void>((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve());
  });
  const addr = server.address();
  if (!addr || typeof addr === 'string') {
    throw new Error('Failed to bind ephemeral port for Stage II live contract test');
  }
  return {
    baseUrl: `http://127.0.0.1:${addr.port}`,
    close: async () => {
      await controller.dispose();
      await new Promise<void>((resolve, reject) =>
        server.close((err) => (err ? reject(err) : resolve()))
      );
    },
  };
}

async function main(): Promise<void> {
  // 1. Runtime parity of state classification constants & compile-time type proofs
  await runTest(
    '1. State classification codes/legend match Stage I worker constants exactly',
    () => {
      assert.deepEqual(BLACKOUT_STATE_CLASSIFICATION_CODES, WORKER_STATE_CODES);
      assert.deepEqual(BLACKOUT_STATE_CLASSIFICATION_LEGEND, WORKER_STATE_LEGEND);
    }
  );

  // 2. Exact API paths and URL query parameter encoding
  await runTest(
    '2. API paths and query parameter encoding match Stage I endpoints',
    async () => {
      const capturedUrls: string[] = [];
      await withMockFetch(
        (url) => {
          capturedUrls.push(url);
          if (url.startsWith('/api/blackout/intelligence/catalog')) {
            return new Response(JSON.stringify(makeCatalogFixture()), { status: 200 });
          }
          if (url.startsWith('/api/blackout/intelligence/checkpoint')) {
            return new Response(JSON.stringify(makeCheckpointFixture()), { status: 200 });
          }
          return new Response(JSON.stringify(makeCellFixture()), { status: 200 });
        },
        async () => {
          await firelineApi.getBlackoutIntelligenceCatalog();
          await firelineApi.getBlackoutCheckpointView('CAL01', 42);
          await firelineApi.getBlackoutCheckpointView('BLIND 01&x=1/2', 48);
          await firelineApi.getBlackoutCellDetail('BLIND01', 42, 32, 32);
        }
      );

      assert.equal(capturedUrls[0], '/api/blackout/intelligence/catalog');
      assert.equal(
        capturedUrls[1],
        '/api/blackout/intelligence/checkpoint?scenarioId=CAL01&cutoffStep=42'
      );

      const encodedUrl = new URL(capturedUrls[2], 'http://localhost');
      assert.equal(encodedUrl.pathname, '/api/blackout/intelligence/checkpoint');
      assert.equal(encodedUrl.searchParams.get('scenarioId'), 'BLIND 01&x=1/2');
      assert.equal(encodedUrl.searchParams.get('cutoffStep'), '48');
      assert.ok(!capturedUrls[2].includes('BLIND 01&x=1/2'), 'Raw unencoded characters must not appear');

      assert.equal(
        capturedUrls[3],
        '/api/blackout/intelligence/cell?scenarioId=BLIND01&cutoffStep=42&x=32&y=32'
      );
    }
  );

  // 3. Successful catalog, checkpoint, and cell-detail responses preserve nullable fields
  await runTest(
    '3. Successful catalog, checkpoint, and cell-detail responses preserve exact types and null fields',
    async () => {
      const catalogFixture = makeCatalogFixture();
      const checkpointFixture = makeCheckpointFixture();
      const cellFixture = makeCellFixture();

      await withMockFetch(
        (url) => {
          if (url.includes('/catalog')) {
            return new Response(JSON.stringify(catalogFixture), { status: 200 });
          }
          if (url.includes('/checkpoint')) {
            return new Response(JSON.stringify(checkpointFixture), { status: 200 });
          }
          return new Response(JSON.stringify(cellFixture), { status: 200 });
        },
        async () => {
          const catalog = await firelineApi.getBlackoutIntelligenceCatalog();
          assert.equal(catalog.ok, true);
          assert.equal(catalog.datasetAvailable, true);
          assert.equal(catalog.scenarios[1].isBlindScenario, true);
          assert.equal(catalog.scenarios[1].lastTruthStep, null);
          assert.equal(catalog.scenarios[1].initialIgnitionCoord, null);
          assert.equal(catalog.scenarios[1].checkpoints[0].cutoffMinute, null);
          assert.equal(catalog.provenance.blindGroundTruthAccessed, false);
          assert.equal(catalog.provenance.sourceDirectory, null);

          const checkpoint = await firelineApi.getBlackoutCheckpointView('BLIND01', 42);
          assert.equal(checkpoint.ok, true);
          assert.equal(checkpoint.cutoffMinute, null);
          assert.equal(checkpoint.weatherAtCutoff.windDirection.fusedValue, null);
          assert.equal(checkpoint.b4.summary.dominantSpreadBearingDeg, null);
          assert.equal(checkpoint.b4.vulnerableZones[0].dominantSpreadBearingDeg, null);
          assert.equal(checkpoint.temporalIntegrity.maxIncludedAvailableStep, null);
          assert.equal(checkpoint.b3.stateClassificationGrid.length, 4096);
          assert.equal(checkpoint.b3.previouslyAffectedHeatmap.values.length, 4096);

          const cell = await firelineApi.getBlackoutCellDetail('BLIND01', 42, 32, 32);
          assert.equal(cell.ok, true);
          assert.equal(cell.coordinate.index, 32 * 64 + 32);
          assert.equal(cell.coordinate.quadrant, 'NE');
          assert.equal(cell.currentState.directFusedThermalPct, null);
          assert.equal(cell.currentState.environmentalEvidence.windFromDeg, null);
          assert.equal(cell.spreadForecast.predictedSpreadDirection.dominantSpreadBearingDeg, null);
          assert.equal(cell.spreadForecast.contributingEvidence.directFusedThermalPct, null);
        }
      );
    }
  );

  // 4. HTTP 400, 404, 503, and 500 error handling
  await runTest(
    '4. HTTP 400, 404, 503, and 500 responses preserve status, code, message, and payload',
    async () => {
      const errorCases: Array<{
        status: number;
        body: string;
        expectedCode: string | undefined;
        expectedMessageSubstring: string;
        call: () => Promise<unknown>;
      }> = [
        {
          status: 400,
          body: JSON.stringify({
            ok: false,
            code: 'INVALID_PARAMETER',
            error: 'Query parameter "x" must be between 0 and 63 (received 99).',
          }),
          expectedCode: 'INVALID_PARAMETER',
          expectedMessageSubstring: 'between 0 and 63',
          call: () => firelineApi.getBlackoutCellDetail('CAL01', 42, 99, 10),
        },
        {
          status: 404,
          body: JSON.stringify({
            ok: false,
            code: 'NOT_FOUND',
            error: 'Unknown BLACKOUT scenarioId "NOPE".',
          }),
          expectedCode: 'NOT_FOUND',
          expectedMessageSubstring: 'Unknown BLACKOUT scenarioId',
          call: () => firelineApi.getBlackoutCheckpointView('NOPE', 42),
        },
        {
          status: 503,
          body: JSON.stringify({
            ok: false,
            code: 'DATASET_UNAVAILABLE',
            error: 'BLACKOUT dataset directory not found.',
          }),
          expectedCode: 'DATASET_UNAVAILABLE',
          expectedMessageSubstring: 'dataset directory not found',
          call: () => firelineApi.getBlackoutIntelligenceCatalog(),
        },
        {
          status: 500,
          body: JSON.stringify({
            ok: false,
            code: 'WORKER_ERROR',
            error: 'BLACKOUT intelligence worker exited unexpectedly with code 1.',
          }),
          expectedCode: 'WORKER_ERROR',
          expectedMessageSubstring: 'worker exited unexpectedly',
          call: () => firelineApi.getBlackoutCheckpointView('CAL01', 42),
        },
        {
          status: 500,
          body: '<html>Internal Server Error</html>',
          expectedCode: undefined,
          expectedMessageSubstring: '500',
          call: () => firelineApi.getBlackoutIntelligenceCatalog(),
        },
      ];

      for (const tc of errorCases) {
        await withMockFetch(
          () =>
            new Response(tc.body, {
              status: tc.status,
              headers: { 'Content-Type': 'application/json' },
            }),
          async () => {
            let caught: BlackoutIntelligenceApiError | null = null;
            try {
              await tc.call();
            } catch (err) {
              caught = err as BlackoutIntelligenceApiError;
            }
            assert.ok(caught instanceof Error, `Expected error for HTTP ${tc.status}`);
            assert.equal(caught.status, tc.status);
            assert.equal(caught.code, tc.expectedCode);
            assert.ok(
              caught.message.includes(tc.expectedMessageSubstring),
              `Expected "${caught.message}" to include "${tc.expectedMessageSubstring}"`
            );
            assert.ok(caught.payload !== undefined);
          }
        );
      }
    }
  );

  // 5. Malformed, non-JSON, `{ ok: false }`, and incomplete 200 response handling
  await runTest(
    '5. Missing, non-JSON, { ok: false }, and incomplete 200 payloads are rejected cleanly',
    async () => {
      const malformedCases: Array<{
        label: string;
        body: string;
        expectedCode: string;
        call: () => Promise<unknown>;
      }> = [
        {
          label: 'non-JSON HTML body on 200',
          body: '<!doctype html><html><body>Unexpected proxy page</body></html>',
          expectedCode: 'MALFORMED_RESPONSE',
          call: () => firelineApi.getBlackoutIntelligenceCatalog(),
        },
        {
          label: 'empty JSON object on catalog',
          body: JSON.stringify({}),
          expectedCode: 'MALFORMED_RESPONSE',
          call: () => firelineApi.getBlackoutIntelligenceCatalog(),
        },
        {
          label: '200 response with ok: false payload',
          body: JSON.stringify({
            ok: false,
            code: 'INTERNAL_ERROR',
            error: 'Unexpected payload failure',
          }),
          expectedCode: 'INTERNAL_ERROR',
          call: () => firelineApi.getBlackoutCheckpointView('CAL01', 42),
        },
        {
          label: 'catalog missing models.b4',
          body: JSON.stringify({
            ...makeCatalogFixture(),
            models: { b3: makeCatalogFixture().models.b3 },
          }),
          expectedCode: 'MALFORMED_RESPONSE',
          call: () => firelineApi.getBlackoutIntelligenceCatalog(),
        },
        {
          label: 'checkpoint missing b3.stateClassificationGrid',
          body: JSON.stringify({
            ...makeCheckpointFixture(),
            b3: {
              ...makeCheckpointFixture().b3,
              stateClassificationGrid: undefined,
            },
          }),
          expectedCode: 'MALFORMED_RESPONSE',
          call: () => firelineApi.getBlackoutCheckpointView('BLIND01', 42),
        },
        {
          label: 'cell missing spreadForecast',
          body: JSON.stringify({
            ...makeCellFixture(),
            spreadForecast: null,
          }),
          expectedCode: 'MALFORMED_RESPONSE',
          call: () => firelineApi.getBlackoutCellDetail('BLIND01', 42, 32, 32),
        },
      ];

      for (const tc of malformedCases) {
        await withMockFetch(
          () =>
            new Response(tc.body, {
              status: 200,
              headers: { 'Content-Type': 'application/json' },
            }),
          async () => {
            let caught: BlackoutIntelligenceApiError | null = null;
            try {
              await tc.call();
            } catch (err) {
              caught = err as BlackoutIntelligenceApiError;
            }
            assert.ok(caught instanceof Error, `Expected rejection for "${tc.label}"`);
            assert.equal(caught.status, 200, `Expected status 200 for "${tc.label}"`);
            assert.equal(caught.code, tc.expectedCode, `Unexpected code for "${tc.label}"`);
          }
        );
      }
    }
  );

  // 6. Live round-trip against the real Stage I Express router + persistent worker
  await runTest(
    '6. Live Stage I Express router responses satisfy Stage II client validators and contracts',
    async () => {
      const liveServer = await startLiveStage1Server();
      try {
        await withMockFetch(
          (url, init) => realFetch(`${liveServer.baseUrl}${url}`, init),
          async () => {
            const catalog = await firelineApi.getBlackoutIntelligenceCatalog();
            assert.equal(catalog.ok, true);
            assert.equal(catalog.datasetAvailable, true);
            assert.equal(catalog.coordinateConvention.indexFormula, 'y * 64 + x');
            assert.equal(catalog.coordinateConvention.xAxis, 'east_increasing');
            assert.equal(catalog.coordinateConvention.yAxis, 'north_increasing');
            assert.deepEqual(
              catalog.scenarios.map((s) => s.scenarioId).sort(),
              ['BLIND01', 'BLIND02', 'CAL01']
            );
            assert.equal(catalog.provenance.blindGroundTruthAccessed, false);
            assert.equal(catalog.workerMetadata.initializedInWorker, true);

            const cal42 = await firelineApi.getBlackoutCheckpointView('CAL01', 42);
            assert.equal(cal42.ok, true);
            assert.equal(cal42.isBlindScenario, false);
            assert.equal(cal42.b3.stateClassificationGrid.length, 4096);
            assert.equal(cal42.b3.previouslyAffectedHeatmap.values.length, 4096);
            assert.equal(cal42.b4.quadrantSummaries.length, 4);
            assert.equal(cal42.temporalIntegrity.verifiedNoLeakage, true);
            assert.equal(cal42.provenance.blindGroundTruthAccessed, false);

            const blind42 = await firelineApi.getBlackoutCheckpointView('BLIND01', 42);
            assert.equal(blind42.ok, true);
            assert.equal(blind42.isBlindScenario, true);
            assert.equal(blind42.provenance.blindGroundTruthAccessed, false);
            assert.equal(blind42.temporalIntegrity.verifiedNoLeakage, true);

            const cell = await firelineApi.getBlackoutCellDetail('CAL01', 42, 31, 31);
            assert.equal(cell.ok, true);
            assert.equal(cell.coordinate.x, 31);
            assert.equal(cell.coordinate.y, 31);
            assert.equal(cell.coordinate.index, 2015);
            assert.equal(cell.coordinate.cellId, 'C2015');
            assert.equal(cell.coordinate.quadrant, 'SW');
            assert.equal(cell.cache.hit, true);

            // Real 400 and 404 responses through firelineApi
            await assert.rejects(
              () => firelineApi.getBlackoutCellDetail('CAL01', 42, 64, 0),
              (err: BlackoutIntelligenceApiError) =>
                err.status === 400 && err.code === 'INVALID_PARAMETER'
            );
            await assert.rejects(
              () => firelineApi.getBlackoutCheckpointView('UNKNOWN_SCENARIO', 42),
              (err: BlackoutIntelligenceApiError) =>
                err.status === 404 && err.code === 'NOT_FOUND'
            );
          }
        );
      } finally {
        await liveServer.close();
      }
    }
  );

  // 7. Non-interference with existing FIRELINE API methods
  await runTest(
    '7. Existing FIRELINE API methods remain unaffected',
    async () => {
      const seen: string[] = [];
      await withMockFetch(
        (url) => {
          seen.push(url);
          if (url === '/api/blackout/b5/status') {
            return new Response(
              JSON.stringify({
                ok: true,
                datasetPresent: true,
                status: 'idle',
                runId: null,
                errorMessage: null,
                lastRunAtIso: null,
                durationMs: null,
                hasCachedResult: false,
              }),
              { status: 200 }
            );
          }
          return new Response(JSON.stringify({ ok: true }), { status: 200 });
        },
        async () => {
          const b5Status = await firelineApi.getBlackoutB5Status();
          assert.equal(b5Status.ok, true);
          assert.equal(b5Status.status, 'idle');
          const reset = await firelineApi.resetStore();
          assert.equal(reset.ok, true);
        }
      );
      assert.deepEqual(seen, ['/api/blackout/b5/status', '/api/simulation/reset-store']);
    }
  );

  const failed = results.filter((r) => !r.passed);
  console.log(
    `\nStage II BLACKOUT contract & API client tests: ${results.length - failed.length} passed, ${failed.length} failed.`
  );
  if (failed.length > 0) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
