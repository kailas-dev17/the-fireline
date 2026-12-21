import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  DEFAULT_BLACKOUT_DIR,
  loadBlackoutDatasetFromContents,
  loadBlackoutDatasetFromDir,
} from './datasetService.ts';
import { formatCellIdFromCoords } from './cellMapping.ts';
import { createBlackoutFusionService } from './fusionService.ts';
import { createBlackoutReconstructionService } from './b3ReconstructionService.ts';
import {
  estimateCal01BurnSurvivalCurve,
  propagateForwardWildfirePhysics,
} from './b4PhysicsPropagation.ts';
import { forecastCellsFromCalibratedModel } from './b4ForecastModel.ts';
import { createBlackoutForecastService } from './b4ForecastService.ts';
import type { BlackoutRawFileMap } from './types.ts';
import type { WeatherFusionResult } from './b2Types.ts';
import type { ReconstructedCellEstimate, ReconstructedCheckpointBundle } from './b3Types.ts';
import type { ForecastCheckpointBundle } from './b4Types.ts';

interface TestCase {
  name: string;
  fn: () => void;
}

const tests: TestCase[] = [];
function test(name: string, fn: () => void): void {
  tests.push({ name, fn });
}

function makeSyntheticWeatherFusion(options: {
  windSpeedMs: number | null;
  windFromDeg: number | null;
  temperatureC: number | null;
  humidityPct: number | null;
  dirResultant?: number | null;
}): WeatherFusionResult {
  const mkVar = (
    variable: WeatherFusionResult['windSpeed']['variable'],
    unit: 'C' | 'pct' | 'm/s' | 'deg',
    val: number | null,
    res: number | null = null
  ) => ({
    variable,
    unit,
    fusedValue: val,
    evidenceState: val !== null ? ('fused' as const) : ('insufficient_evidence' as const),
    observationCount: val !== null ? 4 : 0,
    uniqueStationCount: val !== null ? 2 : 0,
    rejectedCount: 0,
    missingCount: val !== null ? 0 : 2,
    duplicateCount: 0,
    anomalyCandidateCount: 0,
    confidence: val !== null ? 0.85 : 0.1,
    uncertainty: val !== null ? 0.15 : 0.9,
    spread: val !== null ? 0.4 : null,
    circularResultantLength: res,
    freshness: {
      latestEventStep: val !== null ? 24 : null,
      earliestEventStep: val !== null ? 24 : null,
      minAgeSteps: val !== null ? 0 : null,
      weightedMeanAgeSteps: val !== null ? 0 : null,
      meanLatencySteps: val !== null ? 0 : null,
      freshnessScore: val !== null ? 1 : 0,
    },
    anomalyPacketIds: [],
    contributingStationIds: val !== null ? ['ST_1', 'ST_2'] : [],
    rejectedPackets: [],
  });

  return {
    scenarioId: 'SYN',
    cutoffStep: 24,
    temperature: mkVar('temp_c', 'C', options.temperatureC),
    humidity: mkVar('humidity_pct', 'pct', options.humidityPct),
    windSpeed: mkVar('wind_speed_ms', 'm/s', options.windSpeedMs),
    windDirection: mkVar(
      'wind_from_deg',
      'deg',
      options.windFromDeg,
      options.dirResultant ?? (options.windFromDeg !== null ? 0.95 : null)
    ),
    totalEligiblePackets: options.windSpeedMs !== null ? 4 : 2,
    uniquePackets: options.windSpeedMs !== null ? 4 : 2,
    duplicatePackets: 0,
    overallConfidence: options.windSpeedMs !== null ? 0.85 : 0.2,
    overallUncertainty: options.windSpeedMs !== null ? 0.15 : 0.8,
    notes: [],
  };
}

function makeSyntheticReconstructedBundle(options: {
  cutoffStep?: number;
  fireCenter?: { x: number; y: number } | null;
  interiorRadius?: number;
  ringRadius?: number;
  weather: WeatherFusionResult;
  unobservedCells?: Set<number>;
  conflictCells?: Set<number>;
}): ReconstructedCheckpointBundle {
  const cutoffStep = options.cutoffStep ?? 24;
  const cells: ReconstructedCellEstimate[] = new Array(4096);
  const fc = options.fireCenter ?? null;
  const intR = options.interiorRadius ?? 2.2;
  const ringR = options.ringRadius ?? 4.2;

  let obsCount = 0;
  let infCount = 0;
  let expBurn = 0;
  let expAff = 0;

  for (let y = 0; y < 64; y++) {
    for (let x = 0; x < 64; x++) {
      const i = y * 64 + x;
      const cellId = formatCellIdFromCoords(x, y);
      const isUnobs = options.unobservedCells?.has(i) ?? false;
      const isConflict = options.conflictCells?.has(i) ?? false;

      let pAff = 0;
      let pBurn = 0;
      let estArr: number | null = null;
      let state: ReconstructedCellEstimate['stateClassification'] = 'unaffected';

      if (fc !== null) {
        const d = Math.hypot(x - fc.x, y - fc.y);
        if (d <= intR) {
          // Already burned-out interior
          pAff = 0.98;
          pBurn = 0.02;
          estArr = Math.max(0, cutoffStep - 10);
          state = 'previously_affected';
        } else if (d <= ringR) {
          // Active burning perimeter ring
          pAff = 0.92;
          pBurn = 0.78;
          estArr = Math.max(0, cutoffStep - 2);
          state = 'active_burning';
        } else {
          pAff = 0.01;
          pBurn = 0.0;
          state = isUnobs ? 'unknown_insufficient_evidence' : 'unaffected';
        }
      }

      if (isUnobs) infCount++;
      else obsCount++;
      expBurn += pBurn;
      expAff += pAff;

      const unc = isUnobs ? 0.82 : isConflict ? 0.68 : 0.16;
      const reasons: ReconstructedCellEstimate['lowConfidenceReasons'] = [];
      if (isUnobs) reasons.push('unobserved_cell');
      if (isConflict) reasons.push('sensor_conflict');

      cells[i] = {
        cellId,
        cellIndex: i,
        x,
        y,
        burningProbability: pBurn,
        affectedProbability: pAff,
        previouslyAffectedProbability: Math.max(0, pAff - pBurn),
        stateClassification: state,
        confidence: 1 - unc,
        uncertainty: unc,
        observationStatus: isUnobs ? 'spatially_inferred' : 'directly_observed',
        directFusedThermalPct: isUnobs ? null : pBurn > 0.5 ? 78 : 12,
        recentThermalPct: isUnobs ? null : pBurn > 0.5 ? 78 : 12,
        historicalPeakThermalPct: isUnobs ? null : pAff > 0.5 ? 85 : 14,
        contributingObservationIds: isUnobs ? [] : [`OBS_${cellId}`],
        environmentalEvidence: {
          windSpeedMs: options.weather.windSpeed.fusedValue,
          windFromDeg: options.weather.windDirection.fusedValue,
          windBlowVectorCartesian: null,
          temperatureC: options.weather.temperature.fusedValue,
          humidityPct: options.weather.humidity.fusedValue,
          atmosphericSpreadIndex: 1.0,
          upwindNeighborFireSupport: 0,
          neighborAffectedSupport: 0,
          physicsBurningPrior: pBurn,
          physicsAffectedPrior: pAff,
          estimatedArrivalStep: estArr,
          distanceFromIgnitionCells: fc ? Math.hypot(x - fc.x, y - fc.y) : 32,
        },
        reconstructionMethod: 'synthetic_test_fixture',
        lowConfidenceReasons: reasons,
      };
    }
  }

  return {
    scenarioId: 'SYN',
    cutoffStep,
    cutoffMinute: cutoffStep * 10,
    initialIgnitionCell: 'C2015',
    calibrationScenario: 'CAL01',
    cells,
    summary: {
      totalCells: 4096,
      directlyObservedCells: obsCount,
      spatiallyInferredCells: infCount,
      activeBurningCells: cells.filter((c) => c.stateClassification === 'active_burning').length,
      previouslyAffectedCells: cells.filter((c) => c.stateClassification === 'previously_affected')
        .length,
      unaffectedCells: cells.filter((c) => c.stateClassification === 'unaffected').length,
      unknownInsufficientEvidenceCells: cells.filter(
        (c) => c.stateClassification === 'unknown_insufficient_evidence'
      ).length,
      expectedBurningAreaCells: expBurn,
      expectedAffectedAreaCells: expAff,
      meanConfidence: 0.8,
      meanUncertainty: 0.2,
      meanUncertaintyObserved: 0.18,
      meanUncertaintyInferred: 0.82,
    },
    weatherAtCutoff: options.weather,
    temporalIntegrity: {
      enforcedRule: 'available_step <= cutoff_step',
      excludedLateThermalCount: 0,
      excludedLateWeatherCount: 0,
      maxIncludedAvailableStep: cutoffStep,
      verifiedNoLeakage: true,
    },
    provenance: {
      datasetName: 'THE BLACKOUT',
      dataOrigin: 'in_memory_input',
      sourceDirectory: null,
      offlineCapable: true,
      blindGroundTruthAccessed: false,
      calibrationModelVersion: 'b3_test',
      calibrationCaveat: 'synthetic fixture',
    },
  };
}

/**
 * Builds a compact, self-contained synthetic BLACKOUT dataset (CAL01, BLIND01, BLIND02)
 * for fast deterministic unit testing of leakage, isolation, and reproducibility.
 */
function buildSyntheticB4Dataset(options?: {
  injectFutureBlind01Burst?: boolean;
  perturbBlind02Thermal?: boolean;
}): BlackoutRawFileMap {
  const sensorSources = [
    'source_id,sensor_type,thermal_units,description',
    'DRONE_A,drone,pct,High reliability drone',
    'DRONE_B,drone,pct,Medium reliability drone',
    'SAT_A,satellite,fraction_or_pct,Coarse satellite',
    'GROUND_A,ground,pct,Ground sensor',
  ].join('\n');

  const scenarioCatalog = [
    'scenario_id,split,initial_step,last_truth_step,initial_ignition_cell',
    'CAL01,calibration,0,36,C2015',
    'BLIND01,blind,0,36,C2015',
    'BLIND02,blind,0,36,C2015',
  ].join('\n');

  const checkpoints = [
    'scenario_id,cutoff_step,cutoff_minute,forecast_horizon_steps_1,forecast_horizon_steps_2',
    'CAL01,12,120,3,6',
    'CAL01,24,240,3,6',
    'BLIND01,12,120,3,6',
    'BLIND01,24,240,3,6',
    'BLIND02,12,120,3,6',
    'BLIND02,24,240,3,6',
  ].join('\n');

  // Wind blowing North (+y): wind_from_deg = 180
  const wxRows = [
    'scenario_id,packet_id,station_id,event_step,available_step,x_m,y_m,wind_speed,speed_unit,wind_from_deg,temp_c,humidity_pct',
  ];
  let wxSeq = 1;
  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    for (let step = 0; step <= 24; step += 2) {
      wxRows.push(
        `${sc},WX_${wxSeq++},ST_N,${step},${step},3200,3200,11.0,m/s,180,30,30`
      );
    }
  }
  if (options?.injectFutureBlind01Burst) {
    // Future weather reversal with event_step <= 24 but available_step = 28 (> 24)
    wxRows.push(`BLIND01,WX_FUTURE_1,ST_N,24,28,3200,3200,25.0,m/s,0,42,10`);
  }

  // Truth for CAL01 at cutoffs 12 and 24 with expanding circular-northward fire from (31, 31)
  const truthRows = [
    'scenario_id,cutoff_step,cell_id,burning_now,affected_now,new_affected_3,new_affected_6,burnable',
  ];
  const isAffAt = (x: number, y: number, step: number): boolean => {
    const dx = x - 31;
    const dy = (y - 31) - step * 0.08;
    return Math.hypot(dx, dy) <= step * 0.28 + 1.1;
  };
  for (const cutoff of [12, 24]) {
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const cid = formatCellIdFromCoords(x, y);
        const affNow = isAffAt(x, y, cutoff);
        const affPrev = isAffAt(x, y, Math.max(0, cutoff - 5));
        const burnNow = affNow && !affPrev;
        const aff3 = isAffAt(x, y, cutoff + 3);
        const aff6 = isAffAt(x, y, cutoff + 6);
        const new3 = !affNow && aff3 ? 1 : 0;
        const new6 = !affNow && aff6 ? 1 : 0;
        truthRows.push(
          `CAL01,${cutoff},${cid},${burnNow ? 1 : 0},${affNow ? 1 : 0},${new3},${new6},1`
        );
      }
    }
  }

  const thRows = [
    'scenario_id,packet_id,source_id,cell_id,event_step,available_step,thermal_value,thermal_unit,quality_hint',
  ];
  let pSeq = 1;
  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    for (let step = 4; step <= 24; step += 4) {
      for (let y = 20; y <= 46; y += 2) {
        for (let x = 20; x <= 44; x += 2) {
          const cid = formatCellIdFromCoords(x, y);
          const aff = isAffAt(x, y, step);
          const prev = isAffAt(x, y, Math.max(0, step - 5));
          const burning = aff && !prev;
          let val = burning ? 82 : aff ? 35 : 8;
          if (sc === 'BLIND02' && options?.perturbBlind02Thermal && x >= 35 && y >= 35) {
            val = 95;
          }
          thRows.push(`${sc},P_${pSeq++},DRONE_A,${cid},${step},${step},${val},pct,0.9`);
        }
      }
    }
  }

  if (options?.injectFutureBlind01Burst) {
    // Late packets with event_step = 23 <= 24, but available_step = 26 > 24 (MUST be excluded!)
    for (let y = 40; y <= 48; y++) {
      for (let x = 28; x <= 36; x++) {
        const cid = formatCellIdFromCoords(x, y);
        thRows.push(`BLIND01,P_LATE_${pSeq++},DRONE_A,${cid},23,26,99,pct,0.99`);
      }
    }
  }

  return {
    sensorSources,
    scenarioCatalog,
    checkpoints,
    thermalPackets: thRows.join('\n'),
    weatherPackets: wxRows.join('\n'),
    calibrationTruth: truthRows.join('\n'),
  };
}

function assertBundleInvariants(bundle: ForecastCheckpointBundle): void {
  assert.equal(bundle.cells.length, 4096, 'Forecast must cover all 4,096 cells');
  assert.equal(bundle.temporalIntegrity.verifiedNoLeakage, true, 'Must verify zero leakage');
  assert.equal(bundle.provenance.blindGroundTruthAccessed, false, 'Blind truth never accessed');

  for (const c of bundle.cells) {
    // Probability bounds [0, 1]
    assert.ok(c.burningProbability30m >= 0 && c.burningProbability30m <= 1);
    assert.ok(c.burningProbability60m >= 0 && c.burningProbability60m <= 1);
    assert.ok(c.newlyAffectedProbability30m >= 0 && c.newlyAffectedProbability30m <= 1);
    assert.ok(c.newlyAffectedProbability60m >= 0 && c.newlyAffectedProbability60m <= 1);
    assert.ok(c.expectedAffectedProbability30m >= 0 && c.expectedAffectedProbability30m <= 1);
    assert.ok(c.expectedAffectedProbability60m >= 0 && c.expectedAffectedProbability60m <= 1);
    assert.ok(c.confidence30m >= 0 && c.confidence30m <= 1);
    assert.ok(c.uncertainty30m >= 0 && c.uncertainty30m <= 1);
    assert.ok(c.confidence60m >= 0 && c.confidence60m <= 1);
    assert.ok(c.uncertainty60m >= 0 && c.uncertainty60m <= 1);

    // Newly affected monotonicity & already-affected exclusion
    assert.ok(
      c.newlyAffectedProbability30m <= c.newlyAffectedProbability60m + 1e-6,
      `Monotonicity violated at ${c.cellId}: 30m=${c.newlyAffectedProbability30m} > 60m=${c.newlyAffectedProbability60m}`
    );
    assert.ok(
      c.newlyAffectedProbability60m <= 1 - c.currentAffectedProbability + 1e-3,
      `Already-affected cap violated at ${c.cellId}: new60=${c.newlyAffectedProbability60m}, curAff=${c.currentAffectedProbability}`
    );

    // Cumulative affected monotonicity & active burning <= cumulative affected
    assert.ok(c.expectedAffectedProbability30m >= c.currentAffectedProbability - 1e-6);
    assert.ok(c.expectedAffectedProbability60m >= c.expectedAffectedProbability30m - 1e-6);
    assert.ok(c.burningProbability30m <= c.expectedAffectedProbability30m + 1e-6);
    assert.ok(c.burningProbability60m <= c.expectedAffectedProbability60m + 1e-6);

    // Horizon uncertainty monotonicity
    assert.ok(c.uncertainty60m >= c.uncertainty30m - 1e-6);
  }
}

// =========================================================================
// Synthetic Unit & Edge-Case Tests
// =========================================================================

// Obtain calibrated parameters once on compact synthetic dataset for physics/scenario unit tests
const baseSyntheticService = createBlackoutForecastService(
  loadBlackoutDatasetFromContents(buildSyntheticB4Dataset())
);
const baseParams = baseSyntheticService.getCalibratedParameters();

test('1. No-fire scenario predicts zero active burning and zero newly affected area', () => {
  const wx = makeSyntheticWeatherFusion({
    windSpeedMs: 10,
    windFromDeg: 270,
    temperatureC: 30,
    humidityPct: 30,
  });
  const b3NoFire = makeSyntheticReconstructedBundle({
    fireCenter: null,
    weather: wx,
  });
  const res = forecastCellsFromCalibratedModel({ b3Bundle: b3NoFire, parameters: baseParams });

  assert.equal(res.summary.expectedBurningArea30mCells, 0);
  assert.equal(res.summary.expectedBurningArea60mCells, 0);
  assert.equal(res.summary.expectedNewlyAffectedArea30mCells, 0);
  assert.equal(res.summary.expectedNewlyAffectedArea60mCells, 0);
  for (const c of res.cells) {
    assert.equal(c.burningProbability30m, 0);
    assert.equal(c.burningProbability60m, 0);
    assert.equal(c.newlyAffectedProbability30m, 0);
    assert.equal(c.newlyAffectedProbability60m, 0);
  }
});

test('2. Strong directional wind elongates predicted spread downwind vs upwind', () => {
  // wind_from_deg = 270 (West wind) => blows TOWARD East (+x, bearing 90 deg)
  const wxEastBlow = makeSyntheticWeatherFusion({
    windSpeedMs: 18,
    windFromDeg: 270,
    temperatureC: 32,
    humidityPct: 24,
  });
  const b3 = makeSyntheticReconstructedBundle({
    fireCenter: { x: 31, y: 31 },
    interiorRadius: 2.0,
    ringRadius: 4.0,
    weather: wxEastBlow,
  });

  const prop = propagateForwardWildfirePhysics({
    cells: b3.cells,
    weather: wxEastBlow,
    cutoffStep: 24,
    survivalCurve: baseParams.survivalCurve,
  });
  const fc = forecastCellsFromCalibratedModel({ b3Bundle: b3, parameters: baseParams });

  assert.ok(
    Math.abs((fc.summary.dominantSpreadBearingDeg ?? 0) - 90) < 1,
    `Expected East spread bearing (~90°), got ${fc.summary.dominantSpreadBearingDeg}`
  );

  // Compare equidistant downwind East cell (38, 31) vs upwind West cell (24, 31)
  const downwindIdx = 31 * 64 + 38;
  const upwindIdx = 31 * 64 + 24;

  assert.ok(
    prop.physicsNewAffected6[downwindIdx] > prop.physicsNewAffected6[upwindIdx] * 1.8,
    `Downwind physics prior (${prop.physicsNewAffected6[downwindIdx]}) must strongly exceed upwind (${prop.physicsNewAffected6[upwindIdx]})`
  );
  assert.ok(
    fc.cells[downwindIdx].newlyAffectedProbability60m >
      fc.cells[upwindIdx].newlyAffectedProbability60m,
    `Downwind 60m newly affected (${fc.cells[downwindIdx].newlyAffectedProbability60m}) must exceed upwind (${fc.cells[upwindIdx].newlyAffectedProbability60m})`
  );
  assert.ok(
    fc.cells[downwindIdx].burningProbability60m > fc.cells[upwindIdx].burningProbability60m,
    `Downwind 60m active burning must exceed upwind`
  );
});

test('3. High moisture strongly damps predicted spread compared to hot dry conditions', () => {
  const dryWx = makeSyntheticWeatherFusion({
    windSpeedMs: 12,
    windFromDeg: 180,
    temperatureC: 38,
    humidityPct: 16,
  });
  const wetWx = makeSyntheticWeatherFusion({
    windSpeedMs: 12,
    windFromDeg: 180,
    temperatureC: 12,
    humidityPct: 92,
  });

  const b3Dry = makeSyntheticReconstructedBundle({
    fireCenter: { x: 31, y: 31 },
    weather: dryWx,
  });
  const b3Wet = makeSyntheticReconstructedBundle({
    fireCenter: { x: 31, y: 31 },
    weather: wetWx,
  });

  const fcDry = forecastCellsFromCalibratedModel({ b3Bundle: b3Dry, parameters: baseParams });
  const fcWet = forecastCellsFromCalibratedModel({ b3Bundle: b3Wet, parameters: baseParams });

  assert.ok(
    fcDry.propagation.weather.atmosphericSpreadIndex >
      fcWet.propagation.weather.atmosphericSpreadIndex * 2.0,
    'Dry atmospheric spread index must be much higher than high-moisture index'
  );
  assert.ok(
    fcWet.summary.expectedNewlyAffectedArea30mCells <
      fcDry.summary.expectedNewlyAffectedArea30mCells * 0.75,
    `High-moisture 30m expansion (${fcWet.summary.expectedNewlyAffectedArea30mCells}) must be substantially lower than dry (${fcDry.summary.expectedNewlyAffectedArea30mCells})`
  );
  assert.ok(
    fcWet.summary.expectedNewlyAffectedArea60mCells <
      fcDry.summary.expectedNewlyAffectedArea60mCells * 0.75,
    `High-moisture 60m expansion (${fcWet.summary.expectedNewlyAffectedArea60mCells}) must be substantially lower than dry (${fcDry.summary.expectedNewlyAffectedArea60mCells})`
  );
});

test('4. Missing observations and missing weather elevate uncertainty with explicit reasons', () => {
  const missingWx = makeSyntheticWeatherFusion({
    windSpeedMs: null,
    windFromDeg: null,
    temperatureC: null,
    humidityPct: null,
  });
  const goodWx = makeSyntheticWeatherFusion({
    windSpeedMs: 9,
    windFromDeg: 180,
    temperatureC: 26,
    humidityPct: 44,
  });

  const targetIdx = 37 * 64 + 31; // just ahead of north perimeter
  const b3Missing = makeSyntheticReconstructedBundle({
    fireCenter: { x: 31, y: 31 },
    weather: missingWx,
    unobservedCells: new Set([targetIdx]),
  });
  const b3Good = makeSyntheticReconstructedBundle({
    fireCenter: { x: 31, y: 31 },
    weather: goodWx,
  });

  const fcMissing = forecastCellsFromCalibratedModel({
    b3Bundle: b3Missing,
    parameters: baseParams,
  });
  const fcGood = forecastCellsFromCalibratedModel({ b3Bundle: b3Good, parameters: baseParams });

  const cMissing = fcMissing.cells[targetIdx];
  const cGood = fcGood.cells[targetIdx];

  assert.ok(
    cMissing.uncertainty30m > cGood.uncertainty30m,
    'Unobserved cell with missing weather must carry higher 30m uncertainty'
  );
  assert.ok(
    cMissing.uncertainty60m > cGood.uncertainty60m,
    'Unobserved cell with missing weather must carry higher 60m uncertainty'
  );
  assert.ok(cMissing.lowConfidenceReasons.includes('unobserved_current_state'));
  assert.ok(cMissing.lowConfidenceReasons.includes('missing_weather_variables'));
});

test('5. Conflicting sensor evidence propagates elevated uncertainty into forecasts', () => {
  const wx = makeSyntheticWeatherFusion({
    windSpeedMs: 10,
    windFromDeg: 180,
    temperatureC: 28,
    humidityPct: 38,
  });
  const conflictIdx = 36 * 64 + 31;
  const consensusIdx = 36 * 64 + 32;

  const b3 = makeSyntheticReconstructedBundle({
    fireCenter: { x: 31, y: 31 },
    weather: wx,
    conflictCells: new Set([conflictIdx]),
  });
  const fc = forecastCellsFromCalibratedModel({ b3Bundle: b3, parameters: baseParams });

  assert.ok(fc.cells[conflictIdx].lowConfidenceReasons.includes('sensor_conflict_at_cutoff'));
  assert.ok(
    fc.cells[conflictIdx].uncertainty30m > fc.cells[consensusIdx].uncertainty30m,
    'Conflicting-sensor cell must carry higher forecast uncertainty than neighboring consensus cell'
  );
});

test('6. Already-affected cells are excluded from newly affected and active burning cools down over 30m -> 60m', () => {
  const wx = makeSyntheticWeatherFusion({
    windSpeedMs: 10,
    windFromDeg: 180,
    temperatureC: 28,
    humidityPct: 38,
  });
  const b3 = makeSyntheticReconstructedBundle({
    fireCenter: { x: 31, y: 31 },
    interiorRadius: 2.0,
    ringRadius: 4.0,
    weather: wx,
  });
  const fc = forecastCellsFromCalibratedModel({ b3Bundle: b3, parameters: baseParams });

  // Burned-out interior cell (31, 31): affectedProb = 0.98, burningProb = 0.02
  const interior = fc.cells[31 * 64 + 31];
  assert.ok(
    interior.newlyAffectedProbability30m <= 0.025,
    `Already affected interior cell must not be newly affected at 30m (got ${interior.newlyAffectedProbability30m})`
  );
  assert.ok(
    interior.newlyAffectedProbability60m <= 0.025,
    `Already affected interior cell must not be newly affected at 60m (got ${interior.newlyAffectedProbability60m})`
  );
  assert.ok(
    interior.burningProbability60m <= 0.03,
    `Burned-out interior cell must remain low active burning at 60m (got ${interior.burningProbability60m})`
  );

  // Currently burning front cell (31, 34): burningProb = 0.78, affectedProb = 0.92
  const activeFront = fc.cells[34 * 64 + 31];
  assert.ok(
    activeFront.burningProbability60m < activeFront.burningProbability30m &&
      activeFront.burningProbability30m < activeFront.currentBurningProbability,
    `Active front cell must cool down over time: cur=${activeFront.currentBurningProbability}, 30m=${activeFront.burningProbability30m}, 60m=${activeFront.burningProbability60m}`
  );
  assert.ok(
    activeFront.expectedAffectedProbability60m >= activeFront.currentAffectedProbability,
    'Cumulative affected must stay high even as active burning cools down'
  );
});

test('7. 30-minute vs 60-minute separation and monotonicity hold strictly across all 4,096 cells', () => {
  const bundle = baseSyntheticService.forecastCheckpoint('BLIND01', 24);
  assertBundleInvariants(bundle);

  assert.ok(
    bundle.summary.expectedNewlyAffectedArea60mCells >
      bundle.summary.expectedNewlyAffectedArea30mCells,
    '60-minute expected newly affected area must strictly exceed 30-minute area when fire is active'
  );
  assert.ok(
    bundle.summary.meanUncertainty60m > bundle.summary.meanUncertainty30m,
    '60-minute mean forecast uncertainty must exceed 30-minute uncertainty'
  );
});

test('8. Strict temporal leakage prevention: future available_step > cutoff_step packets cannot alter forecast', () => {
  const cleanDs = loadBlackoutDatasetFromContents(buildSyntheticB4Dataset());
  const leakedDs = loadBlackoutDatasetFromContents(
    buildSyntheticB4Dataset({ injectFutureBlind01Burst: true })
  );

  const cleanSvc = createBlackoutForecastService(cleanDs);
  const leakedSvc = createBlackoutForecastService(leakedDs);

  const fClean = cleanSvc.forecastCheckpoint('BLIND01', 24);
  const fLeaked = leakedSvc.forecastCheckpoint('BLIND01', 24);

  assert.ok(
    fLeaked.temporalIntegrity.excludedLateThermalCount > 0,
    'Late thermal packets must be recorded as excluded'
  );
  assert.ok(
    fLeaked.temporalIntegrity.excludedLateWeatherCount > 0,
    'Late weather packets must be recorded as excluded'
  );
  assert.equal(fLeaked.temporalIntegrity.verifiedNoLeakage, true);

  for (let i = 0; i < 4096; i++) {
    assert.equal(fLeaked.cells[i].burningProbability30m, fClean.cells[i].burningProbability30m);
    assert.equal(fLeaked.cells[i].burningProbability60m, fClean.cells[i].burningProbability60m);
    assert.equal(
      fLeaked.cells[i].newlyAffectedProbability30m,
      fClean.cells[i].newlyAffectedProbability30m
    );
    assert.equal(
      fLeaked.cells[i].newlyAffectedProbability60m,
      fClean.cells[i].newlyAffectedProbability60m
    );
  }
});

test('9. Scenario isolation and deterministic reproducibility hold exactly', () => {
  const rawA = buildSyntheticB4Dataset();
  const rawB = buildSyntheticB4Dataset({ perturbBlind02Thermal: true });

  const svcA1 = createBlackoutForecastService(loadBlackoutDatasetFromContents(rawA));
  const svcA2 = createBlackoutForecastService(loadBlackoutDatasetFromContents(rawA));
  const svcB = createBlackoutForecastService(loadBlackoutDatasetFromContents(rawB));

  // Deterministic reproducibility
  assert.deepEqual(svcA1.getCalibratedParameters(), svcA2.getCalibratedParameters());
  assert.deepEqual(
    svcA1.forecastCheckpoint('BLIND01', 24).summary,
    svcA2.forecastCheckpoint('BLIND01', 24).summary
  );

  // Scenario isolation: perturbing BLIND02 must not change CAL01 parameters or BLIND01 forecast
  assert.deepEqual(svcA1.getCalibratedParameters(), svcB.getCalibratedParameters());
  const b1FromA = svcA1.forecastCheckpoint('BLIND01', 24);
  const b1FromB = svcB.forecastCheckpoint('BLIND01', 24);
  assert.deepEqual(b1FromA.summary, b1FromB.summary);
  for (let i = 0; i < 4096; i++) {
    assert.equal(b1FromA.cells[i].newlyAffectedProbability60m, b1FromB.cells[i].newlyAffectedProbability60m);
    assert.equal(b1FromA.cells[i].burningProbability60m, b1FromB.cells[i].burningProbability60m);
  }
});

// =========================================================================
// Real THE BLACKOUT Dataset Integration & Validation Tests
// =========================================================================

if (fs.existsSync(DEFAULT_BLACKOUT_DIR)) {
  const realDs = loadBlackoutDatasetFromDir(DEFAULT_BLACKOUT_DIR);
  const realFusion = createBlackoutFusionService(realDs);
  const realRecon = createBlackoutReconstructionService(realDs, realFusion);
  const realForecast = createBlackoutForecastService(realDs, realFusion, realRecon);

  test('10. Real BLACKOUT CAL01 LOCO-CV validation computes calibrated 30m/60m metrics and empirical survival', () => {
    const rep = realForecast.getValidationReport();
    assert.equal(rep.calibrationScenario, 'CAL01');
    assert.equal(rep.validationScheme, 'leave_one_checkpoint_out_cv');
    assert.deepEqual(rep.checkpointsEvaluated, [18, 30, 42, 54, 66]);
    assert.equal(rep.perCheckpointFolds.length, 5);
    assert.equal(rep.newAffected30mPooledLoco.overall.sampleCount, 20480);
    assert.equal(rep.newAffected60mPooledLoco.overall.sampleCount, 20480);

    // Well-calibrated probabilities on held-out CAL01 checkpoints
    assert.ok(rep.newAffected30mPooledLoco.overall.brierScore < 0.05);
    assert.ok(rep.newAffected60mPooledLoco.overall.brierScore < 0.08);
    assert.ok(rep.newAffected30mPooledLoco.overall.expectedCalibrationError < 0.03);
    assert.ok(rep.newAffected60mPooledLoco.overall.expectedCalibrationError < 0.03);
    assert.ok(rep.cumulativeAffected30mPooledLoco.overall.f1Score > 0.75);
    assert.ok(rep.cumulativeAffected60mPooledLoco.overall.f1Score > 0.75);

    // Honest disclosure that calibration_truth.csv has no burning_3 / burning_6 columns
    assert.equal(rep.activeBurningHorizonDiagnostics.directTruthAvailableAt30m60m, false);
    assert.equal(rep.activeBurning120mCausalValidation.evaluatedPairs.length, 4);
    assert.ok(rep.empiricalBurnSurvivalCurve.meanBurnDurationSteps > 4 && rep.empiricalBurnSurvivalCurve.meanBurnDurationSteps < 7.5);
    assert.ok(rep.limitations.length >= 4);
  });

  test('11. Real BLACKOUT blind and calibration forecasts satisfy all invariants across all 15 checkpoints', () => {
    const all = realForecast.forecastAllCheckpoints();
    assert.equal(all.length, 15);

    for (const bundle of all) {
      assertBundleInvariants(bundle);
      assert.equal(bundle.horizon30mSteps, 3);
      assert.equal(bundle.horizon60mSteps, 6);
      assert.equal(bundle.targetStep30m, bundle.cutoffStep + 3);
      assert.equal(bundle.targetStep60m, bundle.cutoffStep + 6);
      assert.ok(
        bundle.summary.expectedNewlyAffectedArea60mCells >
          bundle.summary.expectedNewlyAffectedArea30mCells,
        `(${bundle.scenarioId}, ${bundle.cutoffStep}) expected 60m expansion must exceed 30m expansion`
      );
      assert.ok(
        bundle.summary.meanUncertainty60m > bundle.summary.meanUncertainty30m,
        `(${bundle.scenarioId}, ${bundle.cutoffStep}) 60m mean uncertainty must exceed 30m uncertainty`
      );
    }
  });

  test('12. Real BLACKOUT Stage B4 visualization payload generates complete heatmaps, perimeters, and comparisons', () => {
    const viz = realForecast.getVisualizationPayload('BLIND01', 42);
    assert.equal(viz.scenarioId, 'BLIND01');
    assert.equal(viz.cutoffStep, 42);
    assert.equal(viz.targetStep30m, 45);
    assert.equal(viz.targetStep60m, 48);

    assert.equal(viz.burning30mHeatmap.values.length, 4096);
    assert.equal(viz.burning60mHeatmap.values.length, 4096);
    assert.equal(viz.newlyAffected30mHeatmap.values.length, 4096);
    assert.equal(viz.newlyAffected60mHeatmap.values.length, 4096);
    assert.equal(viz.expectedAffected30mHeatmap.values.length, 4096);
    assert.equal(viz.expectedAffected60mHeatmap.values.length, 4096);
    assert.equal(viz.uncertainty30mHeatmap.values.length, 4096);
    assert.equal(viz.uncertainty60mHeatmap.values.length, 4096);

    assert.ok(viz.predictedPerimeter30m.predictedAffectedPerimeterIndices.length > 0);
    assert.ok(viz.predictedPerimeter60m.predictedAffectedPerimeterIndices.length > 0);
    assert.equal(viz.currentVsForecastComparison.burningDelta30mGrid.length, 4096);
    assert.equal(viz.currentVsForecastComparison.affectedDelta60mGrid.length, 4096);
    assert.ok(
      viz.currentVsForecastComparison.expectedExpansionCells60m >
        viz.currentVsForecastComparison.expectedExpansionCells30m
    );
  });
}

// Sanity test for survival curve estimator on empty map fallback
test('13. Empirical burn survival estimator falls back cleanly on sparse calibration maps', () => {
  const emptyCurve = estimateCal01BurnSurvivalCurve(new Map());
  assert.ok(emptyCurve.meanBurnDurationSteps > 4 && emptyCurve.meanBurnDurationSteps < 7.5);
  assert.ok(emptyCurve.survivalAge0to2 >= emptyCurve.survivalAge3to5);
  assert.ok(emptyCurve.survivalAge3to5 >= emptyCurve.survivalAge6to8);
  assert.ok(emptyCurve.survivalAge6to8 >= emptyCurve.survivalAge9Plus);
});

let passed = 0;
let failed = 0;
for (const tc of tests) {
  try {
    tc.fn();
    console.log(`PASS: ${tc.name}`);
    passed++;
  } catch (err) {
    console.error(`FAIL: ${tc.name}`);
    console.error(err);
    failed++;
  }
}

console.log(`\nStage B4 tests summary: ${passed} passed, ${failed} failed.`);
if (failed > 0) {
  process.exit(1);
}
