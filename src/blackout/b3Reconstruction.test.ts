import assert from 'node:assert/strict';
import {
  DEFAULT_BLACKOUT_DIR,
  buildPhysicsAndSpatialPrior,
  createBlackoutFusionService,
  createBlackoutReconstructionService,
  getBlackoutWindBlowVector,
  loadBlackoutDatasetFromContents,
  loadBlackoutDatasetFromDir,
  parseCellId,
  type BlackoutRawFileMap,
} from './index.ts';

let passed = 0;
let failed = 0;

function test(name: string, fn: () => void): void {
  try {
    fn();
    console.log(`PASS: ${name}`);
    passed++;
  } catch (err) {
    console.error(`FAIL: ${name}`);
    console.error(err);
    failed++;
  }
}

/**
 * Controlled synthetic B3 fixture with expanding ring truth on CAL01 (cutoffs 12 and 24)
 * plus BLIND01 / BLIND02 scenarios to test every required Stage B3 invariant cleanly:
 * - Completely unobserved cells (inside boundary -> unknown/high uncertainty; far away -> low prob, higher unc than direct cool)
 * - Single-source vs corroborated multi-source observations
 * - Conflicting observations
 * - Neighbouring fire evidence & wind influence (verified Cartesian +y=North blow vector)
 * - Previously affected but inactive cells (cooled down interior vs active perimeter)
 * - Temporal leakage prevention (available_step > cutoff_step strictly excluded)
 * - Scenario isolation & CAL01-only calibration (mutating BLIND01/02 does not alter parameters or validation)
 * - Deterministic reconstruction & uncertainty propagation
 */
function buildB3SyntheticFixture(options?: {
  windFromDeg?: number;
  mutateBlind?: boolean;
}): BlackoutRawFileMap {
  const windDeg = options?.windFromDeg ?? 180; // blows FROM South -> TOWARD North (+y in BLACKOUT Cartesian)

  const sensorSources =
    'source_id,sensor_type,thermal_units,description\n' +
    'DRONE_A,mobile infrared,fraction or pct,Reliable UAV\n' +
    'DRONE_B,mobile infrared,fraction or pct,Noisy UAV\n' +
    'SAT_A,remote infrared,fraction or pct,Satellite\n' +
    'GROUND_A,fixed heat nodes,fraction or pct,Ground anchor\n';

  const scenarioCatalog =
    'scenario_id,split,initial_step,last_truth_step,initial_ignition_cell\n' +
    'CAL01,calibration,0,30,C2015\n' +
    'BLIND01,blind,0,30,C2015\n' +
    'BLIND02,blind,0,30,C2015\n';

  const cpRows = [
    'scenario_id,cutoff_step,cutoff_minute,forecast_horizon_steps_1,forecast_horizon_steps_2',
  ];
  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    for (const step of [6, 12, 18, 24, 30]) {
      cpRows.push(`${sc},${step},${step * 10},3,6`);
    }
  }
  const checkpoints = cpRows.join('\n') + '\n';

  const ignX = 31;
  const ignY = 31;

  const truthRows: string[] = [
    'scenario_id,cutoff_step,cell_id,burning_now,affected_now,new_affected_3,new_affected_6,burnable',
  ];
  const thermalRows: string[] = [
    'scenario_id,packet_id,source_id,cell_id,event_step,available_step,thermal_value,thermal_unit,quality_hint',
  ];
  let pktSeq = 1;

  // Generate physically coherent CAL01 truth for cutoffs 12 and 24 (expanding fire ring from C2015)
  const truthSpecs = [
    { step: 12, outerR: 6.5, innerR: 2.5 },
    { step: 24, outerR: 12.5, innerR: 7.5 },
  ];

  for (const spec of truthSpecs) {
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const ci = y * 64 + x;
        const cid = `C${String(ci).padStart(4, '0')}`;
        const d = Math.hypot(x - ignX, y - ignY);
        const aff = d <= spec.outerR ? 1 : 0;
        const burn = d <= spec.outerR && d >= spec.innerR ? 1 : 0;
        truthRows.push(`CAL01,${spec.step},${cid},${burn},${aff},0,0,1`);

        // Sample deterministic sparse observations on ~35% of cells so both observed & unobserved cells exist
        if ((x * 7 + y * 13 + spec.step) % 3 === 0) {
          // Leave dedicated probe cells clean so each unit test controls their exact packets
          if (
            cid === 'C2335' ||
            cid === 'C0000' ||
            cid === 'C0001' ||
            cid === 'C0002' ||
            cid === 'C0003' ||
            cid === 'C2015' ||
            cid === 'C2655' ||
            cid === 'C1375' ||
            cid === 'C2025'
          ) {
            continue;
          }
          const val = burn === 1 ? 82 : aff === 1 ? 26 : 6;
          thermalRows.push(
            `CAL01,CAL-T${pktSeq++},DRONE_A,${cid},${spec.step},${spec.step},${val},pct,0.88`
          );
          if (aff === 1 && burn === 0) {
            // Historical peak earlier when the front passed through interior cells!
            const earlierStep = Math.max(1, spec.step - 8);
            thermalRows.push(
              `CAL01,CAL-T${pktSeq++},GROUND_A,${cid},${earlierStep},${earlierStep},85,pct,0.9`
            );
          }
        }
      }
    }
  }

  // Specific test probes on CAL01 at cutoff=24:
  // 1) C2015 (31,31) — previously affected interior (burned hot at step 2, now cool 12% at step 24)
  thermalRows.push(`CAL01,PROBE-IGN-PEAK,GROUND_A,C2015,2,2,90,pct,0.92`);
  thermalRows.push(`CAL01,PROBE-IGN-COOL,DRONE_A,C2015,24,24,12,pct,0.9`);

  // 2) Single-source cell vs corroborated multi-source cell at same radial distance (radius 10)
  // C2655 = (31, 41) -> single source; C1375 = (31, 21) -> 3 agreeing sources
  thermalRows.push(`CAL01,PROBE-SINGLE,SAT_A,C2655,24,24,78,pct,0.85`);
  thermalRows.push(`CAL01,PROBE-MULTI-1,DRONE_A,C1375,24,24,78,pct,0.9`);
  thermalRows.push(`CAL01,PROBE-MULTI-2,GROUND_A,C1375,24,24,80,pct,0.9`);
  thermalRows.push(`CAL01,PROBE-MULTI-3,SAT_A,C1375,24,24,79,pct,0.88`);

  // 3) Conflicting cell C2025 = (41, 31) at radius 10: DRONE_A=80 vs DRONE_B=5
  thermalRows.push(`CAL01,PROBE-CONF-1,DRONE_A,C2025,24,24,80,pct,0.9`);
  thermalRows.push(`CAL01,PROBE-CONF-2,DRONE_B,C2025,24,24,5,pct,0.9`);

  // 4) Late packet at far cell C0001 (event_step=24, available_step=28 > 24) -> MUST be excluded at cutoff=24
  thermalRows.push(`CAL01,PROBE-LATE,GROUND_A,C0001,24,28,95,pct,0.99`);

  // BLIND01 isolated observation at far cell C0002 (must NEVER leak into CAL01)
  thermalRows.push(
    `BLIND01,BL1-T1,DRONE_A,C0002,24,24,${options?.mutateBlind ? 4 : 92},pct,0.9`
  );
  // BLIND02 isolated observation at C0003
  thermalRows.push(
    `BLIND02,BL2-T1,GROUND_A,C0003,24,24,${options?.mutateBlind ? 8 : 88},pct,0.9`
  );

  // Weather packets for CAL01, BLIND01, BLIND02 across steps 0..24
  const weatherRows: string[] = [
    'scenario_id,packet_id,station_id,event_step,available_step,x_m,y_m,wind_speed,speed_unit,wind_from_deg,temp_c,humidity_pct',
  ];
  let wxSeq = 1;
  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    for (let s = 0; s <= 24; s += 3) {
      weatherRows.push(
        `${sc},WX-${sc}-${wxSeq++},S01,${s},${s},2000,2000,11,m/s,${windDeg},30,30`
      );
      weatherRows.push(
        `${sc},WX-${sc}-${wxSeq++},S02,${s},${s},4000,4000,12,m/s,${windDeg},31,28`
      );
    }
    // Late weather packet arriving after cutoff 24 (event=24, available=29)
    weatherRows.push(`${sc},WX-${sc}-LATE,S03,24,29,3000,3000,20,m/s,${(windDeg + 180) % 360},45,10`);
  }

  return {
    sensorSources,
    scenarioCatalog,
    checkpoints,
    thermalPackets: thermalRows.join('\n') + '\n',
    weatherPackets: weatherRows.join('\n') + '\n',
    calibrationTruth: truthRows.join('\n') + '\n',
  };
}

const synDs = loadBlackoutDatasetFromContents(buildB3SyntheticFixture(), {
  loadedAtIso: '2026-12-21T07:15:00.000Z',
});
const synB3 = createBlackoutReconstructionService(synDs);
const synRec24 = synB3.reconstructCheckpoint('CAL01', 24);

test('1. Completely unobserved cells are flagged as spatially_inferred and preserve epistemic uncertainty', () => {
  const farUnobs = synB3.getReconstructedCell('CAL01', 24, 'C0000');
  const nearUnobs = synB3.getReconstructedCell('CAL01', 12, 'C2335'); // (31, 36), 5 cells from ignition

  assert.equal(farUnobs.observationStatus, 'spatially_inferred');
  assert.equal(farUnobs.directFusedThermalPct, null);
  assert.equal(farUnobs.contributingObservationIds.length, 0);
  assert.ok(farUnobs.lowConfidenceReasons.includes('unobserved_cell'));
  assert.ok(farUnobs.uncertainty >= 0.2);

  assert.equal(nearUnobs.observationStatus, 'spatially_inferred');
  assert.ok(nearUnobs.lowConfidenceReasons.includes('unobserved_cell'));
  assert.ok(
    nearUnobs.uncertainty > farUnobs.uncertainty,
    `Near-front unobserved cell (${nearUnobs.uncertainty}) should have higher uncertainty than far unobserved cell (${farUnobs.uncertainty})`
  );
});

test('2. Single-source vs multi-source observations propagate confidence and uncertainty properly', () => {
  const single = synB3.getReconstructedCell('CAL01', 24, 'C2655');
  const multi = synB3.getReconstructedCell('CAL01', 24, 'C1375');

  assert.equal(single.observationStatus, 'directly_observed');
  assert.equal(multi.observationStatus, 'directly_observed');
  assert.ok(single.lowConfidenceReasons.includes('single_source_only'));
  assert.ok(!multi.lowConfidenceReasons.includes('single_source_only'));
  assert.ok(
    multi.confidence > single.confidence,
    `Expected multi-source confidence (${multi.confidence}) > single-source (${single.confidence})`
  );
  assert.ok(multi.uncertainty < single.uncertainty);
});

test('3. Conflicting observations trigger sensor_conflict reason and elevate uncertainty over agreeing multi-source', () => {
  const conflict = synB3.getReconstructedCell('CAL01', 24, 'C2025');
  const agreeing = synB3.getReconstructedCell('CAL01', 24, 'C1375');

  assert.ok(conflict.lowConfidenceReasons.includes('sensor_conflict'));
  assert.ok(
    conflict.uncertainty > agreeing.uncertainty,
    `Conflicting cell uncertainty (${conflict.uncertainty}) must exceed agreeing multi-source uncertainty (${agreeing.uncertainty})`
  );
});

test('4. Neighbouring fire evidence and wind direction bias anisotropic reconstruction downwind', () => {
  // Verify BLACKOUT Cartesian wind blow vector: FROM South (180°) blows TOWARD North (+y)
  const blowNorth = getBlackoutWindBlowVector(180);
  assert.ok(Math.abs(blowNorth.dx) < 1e-6 && Math.abs(blowNorth.dy - 1) < 1e-6);

  // Compare physics spread prior under South wind (blowing +y North) vs North wind (blowing -y South)
  const southWindDs = loadBlackoutDatasetFromContents(buildB3SyntheticFixture({ windFromDeg: 180 }));
  const northWindDs = loadBlackoutDatasetFromContents(buildB3SyntheticFixture({ windFromDeg: 0 }));

  const southPrior = buildPhysicsAndSpatialPrior({
    initialIgnitionCoord: parseCellId('C2015')!,
    eligibleThermalPackets: [],
    eligibleWeatherPackets: southWindDs.getEligibleObservations('BLIND01', 18).weatherPackets,
    cutoffStep: 18,
    reliabilityModel: createBlackoutFusionService(southWindDs).getReliabilityModel(),
  });
  const northPrior = buildPhysicsAndSpatialPrior({
    initialIgnitionCoord: parseCellId('C2015')!,
    eligibleThermalPackets: [],
    eligibleWeatherPackets: northWindDs.getEligibleObservations('BLIND01', 18).weatherPackets,
    cutoffStep: 18,
    reliabilityModel: createBlackoutFusionService(northWindDs).getReliabilityModel(),
  });

  // Cell 8 north of ignition: (31, 39) -> index 39*64 + 31 = 2527
  // Cell 8 south of ignition: (31, 23) -> index 23*64 + 31 = 1503
  const northCellIdx = 39 * 64 + 31;
  const southCellIdx = 23 * 64 + 31;

  assert.ok(
    southPrior.physicsAffectedPrior[northCellIdx] > southPrior.physicsAffectedPrior[southCellIdx],
    'Southerly wind (blowing North +y) must favor northward fire spread'
  );
  assert.ok(
    northPrior.physicsAffectedPrior[southCellIdx] > northPrior.physicsAffectedPrior[northCellIdx],
    'Northerly wind (blowing South -y) must favor southward fire spread'
  );
});

test('5. Previously affected but inactive interior cell (C2015 at step 24) is distinguished from active burning', () => {
  const ignCell = synB3.getReconstructedCell('CAL01', 24, 'C2015');
  assert.equal(ignCell.historicalPeakThermalPct, 90);
  assert.equal(ignCell.recentThermalPct, 12);
  assert.ok(
    ignCell.affectedProbability >= ignCell.burningProbability,
    'Physical invariant: affectedProbability >= burningProbability'
  );
  assert.equal(ignCell.stateClassification, 'previously_affected');
  assert.ok(ignCell.previouslyAffectedProbability > 0.3);
});

test('6. Temporal leakage prevention excludes late packets (available_step > cutoff_step)', () => {
  const lateProbe = synB3.getReconstructedCell('CAL01', 24, 'C0001');
  assert.equal(lateProbe.observationStatus, 'spatially_inferred');
  assert.equal(lateProbe.directFusedThermalPct, null);
  assert.ok(!lateProbe.contributingObservationIds.includes('PROBE-LATE'));
  assert.equal(synRec24.temporalIntegrity.verifiedNoLeakage, true);
  assert.equal(synRec24.temporalIntegrity.excludedLateThermalCount, 1);
  assert.equal(synRec24.temporalIntegrity.excludedLateWeatherCount, 1);
  assert.ok(
    synRec24.temporalIntegrity.maxIncludedAvailableStep !== null &&
      synRec24.temporalIntegrity.maxIncludedAvailableStep <= 24
  );
});

test('7. Scenario isolation and CAL01-only calibration remain strictly invariant to BLIND mutations', () => {
  // BLIND01 observation on C0002 must NOT appear in CAL01 or BLIND02
  assert.equal(synB3.getReconstructedCell('CAL01', 24, 'C0002').observationStatus, 'spatially_inferred');
  assert.equal(synB3.getReconstructedCell('BLIND01', 24, 'C0002').observationStatus, 'directly_observed');
  assert.equal(synB3.getReconstructedCell('BLIND02', 24, 'C0002').observationStatus, 'spatially_inferred');
  assert.equal(synB3.getReconstructedCell('BLIND02', 24, 'C0003').observationStatus, 'directly_observed');

  // Mutating BLIND01/BLIND02 packets must yield identical calibrated parameters & CAL01 validation
  const mutatedDs = loadBlackoutDatasetFromContents(
    buildB3SyntheticFixture({ mutateBlind: true }),
    { loadedAtIso: '2026-12-21T07:15:00.000Z' }
  );
  const mutatedB3 = createBlackoutReconstructionService(mutatedDs);
  assert.deepEqual(synB3.getCalibratedParameters(), mutatedB3.getCalibratedParameters());
  assert.deepEqual(synB3.getValidationReport(), mutatedB3.getValidationReport());
});

test('8. Deterministic reconstruction yields byte-identical JSON across independent invocations', () => {
  const a = createBlackoutReconstructionService(synDs).reconstructCheckpoint('BLIND01', 24);
  const b = createBlackoutReconstructionService(synDs).reconstructCheckpoint('BLIND01', 24);
  assert.equal(JSON.stringify(a), JSON.stringify(b));
});

test('9. Visualization data interface and checkpoint comparison produce consistent 64×64 payloads', () => {
  const viz12 = synB3.getVisualizationPayload('CAL01', 12);
  const viz24 = synB3.getVisualizationPayload('CAL01', 24);
  const cmp = synB3.compareCheckpoints('CAL01', 12, 24);

  assert.equal(viz24.burningProbabilityHeatmap.values.length, 4096);
  assert.equal(viz24.affectedProbabilityHeatmap.values.length, 4096);
  assert.equal(viz24.uncertaintyHeatmap.values.length, 4096);
  assert.equal(viz24.observedVsInferredMap.codes.length, 4096);
  assert.equal(
    viz24.observedVsInferredMap.observedCount + viz24.observedVsInferredMap.inferredCount,
    4096
  );
  assert.ok(viz24.perimeter.affectedPerimeterIndices.length > 0);
  assert.equal(cmp.burningProbDeltaGrid.length, 4096);
  assert.equal(cmp.affectedProbDeltaGrid.length, 4096);
  assert.ok(viz24.perimeter.affectedCellCount > viz12.perimeter.affectedCellCount);
});

// ================= REAL BLACKOUT DATASET TESTS =================

const realDs = loadBlackoutDatasetFromDir(DEFAULT_BLACKOUT_DIR, {
  loadedAtIso: '2026-12-21T07:15:00.000Z',
});
const realB3 = createBlackoutReconstructionService(realDs);

test('10. Real BLACKOUT CAL01 leave-one-checkpoint-out CV runs offline with valid metrics & observed/inferred split', () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = (() => {
    throw new Error('Network access forbidden during offline B3 reconstruction!');
  }) as unknown as typeof fetch;
  try {
    const val = realB3.getValidationReport();
    assert.equal(val.calibrationScenario, 'CAL01');
    assert.equal(val.validationScheme, 'leave_one_checkpoint_out_cv');
    assert.deepEqual(val.checkpointsEvaluated, [18, 30, 42, 54, 66]);
    assert.equal(val.perCheckpointFolds.length, 5);
    assert.equal(val.burningPooledLoco.overall.sampleCount, 20480);
    assert.equal(val.affectedPooledLoco.overall.sampleCount, 20480);
    assert.equal(
      val.affectedPooledLoco.directlyObserved.sampleCount +
        val.affectedPooledLoco.spatiallyInferred.sampleCount,
      20480
    );

    // Every held-out fold trained on the OTHER 4 checkpoints (strict checkpoint separation)
    for (const fold of val.perCheckpointFolds) {
      assert.equal(fold.trainingCutoffs.length, 4);
      assert.ok(!fold.trainingCutoffs.includes(fold.heldOutCutoffStep));
    }

    // Sanity check genuine predictive skill on held-out CAL01 checkpoints
    assert.ok(val.affectedPooledLoco.overall.f1Score > 0.75);
    assert.ok(val.affectedPooledLoco.overall.brierScore < 0.12);
    assert.ok(val.burningPooledLoco.overall.brierScore < 0.08);
    assert.ok(val.burningPooledLoco.overall.expectedCalibrationError < 0.05);
    assert.ok(val.limitations.length >= 3);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('11. Real BLACKOUT reconstructs all 15 checkpoints (CAL01, BLIND01, BLIND02) with zero leakage & physical invariants', () => {
  const all = realB3.reconstructAllCheckpoints();
  assert.equal(all.length, 15);

  for (const r of all) {
    assert.equal(r.cells.length, 4096);
    assert.equal(r.calibrationScenario, 'CAL01');
    assert.equal(r.temporalIntegrity.verifiedNoLeakage, true);
    assert.equal(r.provenance.blindGroundTruthAccessed, false);
    assert.ok(r.summary.unknownInsufficientEvidenceCells > 0);
    assert.equal(
      r.summary.activeBurningCells +
        r.summary.previouslyAffectedCells +
        r.summary.unaffectedCells +
        r.summary.unknownInsufficientEvidenceCells,
      4096
    );
    assert.equal(
      r.summary.directlyObservedCells + r.summary.spatiallyInferredCells,
      4096
    );
    for (const c of r.cells) {
      assert.ok(c.burningProbability >= 0 && c.burningProbability <= 1);
      assert.ok(c.affectedProbability >= c.burningProbability);
      assert.ok(c.confidence >= 0 && c.confidence <= 1);
      assert.ok(c.uncertainty >= 0 && c.uncertainty <= 1);
    }
  }

  // Verify blind checkpoint comparison works cleanly
  const cmpBlind = realB3.compareCheckpoints('BLIND01', 18, 66);
  assert.ok(cmpBlind.newlyClassifiedAffectedCount > 500);
});

test('12. Real BLACKOUT B3 reconstruction is 100% deterministic on BLIND02@54', () => {
  const r1 = realB3.reconstructCheckpoint('BLIND02', 54);
  const r2 = createBlackoutReconstructionService(realDs).reconstructCheckpoint('BLIND02', 54);
  assert.equal(JSON.stringify(r1), JSON.stringify(r2));
});

console.log(`Stage B3 Tests Complete: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
