import assert from 'node:assert/strict';
import {
  DEFAULT_BLACKOUT_DIR,
  createBlackoutFusionService,
  estimateSensorReliabilityFromCal01,
  fuseCircularWindDirection,
  loadBlackoutDatasetFromContents,
  loadBlackoutDatasetFromDir,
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
 * Controlled synthetic B2 unit-test fixture exercising:
 * - CAL01 reliability calibration where DRONE_A & GROUND_A are accurate while DRONE_B is noisy/unreliable
 * - Conflicting sensor observations on the same cell
 * - Missing measurements (preserved without zero-coercion)
 * - Duplicate packet IDs (counted once, never double-weighted)
 * - Invalid/sentinel (-999) and extreme wind-speed spike (95 m/s) readings
 * - Delayed observations (fresh vs stale vs late excluded)
 * - Circular wind direction wrap-around (350° & 10° -> 0°) and opposing winds (0° & 180°)
 * - Single-source vs corroborated multi-source observations
 * - Unobserved cells (no_observations) vs insufficient_evidence vs no_fire_evidence
 * - Strict scenario isolation across CAL01, BLIND01, BLIND02
 */
function buildB2SyntheticFixture(options?: { mutateBlind?: boolean }): BlackoutRawFileMap {
  const sensorSources =
    'source_id,sensor_type,thermal_units,description\n' +
    'DRONE_A,mobile infrared,fraction or pct,Reliable UAV thermal\n' +
    'DRONE_B,mobile infrared,fraction or pct,Noisy UAV thermal\n' +
    'SAT_A,remote infrared,fraction or pct,Satellite thermal\n' +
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

  const thermalRows: string[] = [
    'scenario_id,packet_id,source_id,cell_id,event_step,available_step,thermal_value,thermal_unit,quality_hint',
  ];

  // Calibration packets in CAL01 (at cutoff=6) so DRONE_A & GROUND_A score high and DRONE_B scores low
  for (let i = 0; i < 12; i++) {
    const burnCell = `C000${i < 10 ? i : ''}`; // handled below cleanly
    void burnCell;
  }
  for (let i = 0; i < 10; i++) {
    const bCell = `C${String(100 + i).padStart(4, '0')}`; // burning_now = 1 at step 6
    const cCell = `C${String(200 + i).padStart(4, '0')}`; // cool (affected_now = 0) at step 6
    // DRONE_A: accurate on burning (85%) and cool (5%)
    thermalRows.push(`CAL01,CA-DA-B${i},DRONE_A,${bCell},6,6,85,pct,0.9`);
    thermalRows.push(`CAL01,CA-DA-C${i},DRONE_A,${cCell},6,6,0.05,fraction,0.9`);
    // GROUND_A: accurate on burning (82%) and cool (6%)
    thermalRows.push(`CAL01,CA-GA-B${i},GROUND_A,${bCell},6,6,82,pct,0.88`);
    thermalRows.push(`CAL01,CA-GA-C${i},GROUND_A,${cCell},6,6,6,pct,0.88`);
    // SAT_A: good accuracy
    thermalRows.push(`CAL01,CA-SA-B${i},SAT_A,${bCell},6,6,0.8,fraction,0.85`);
    thermalRows.push(`CAL01,CA-SA-C${i},SAT_A,${cCell},6,6,8,pct,0.85`);
    // DRONE_B: frequent false positives on cool (75%) and false negatives on burning (15%) + -999 artifacts
    thermalRows.push(
      `CAL01,CA-DB-B${i},DRONE_B,${bCell},6,6,${i < 5 ? 15 : 70},pct,0.95`
    );
    thermalRows.push(
      `CAL01,CA-DB-C${i},DRONE_B,${cCell},6,6,${i < 5 ? 75 : -999},pct,0.95`
    );
  }

  // Test cells in CAL01 at cutoff=18:
  // C0500: Conflicting 3-sensor cell: DRONE_A=80, GROUND_A=82, DRONE_B=10 (outlier!)
  thermalRows.push('CAL01,CONF-1,DRONE_A,C0500,18,18,80,pct,0.9');
  thermalRows.push('CAL01,CONF-2,GROUND_A,C0500,18,18,82,pct,0.9');
  thermalRows.push('CAL01,CONF-3,DRONE_B,C0500,18,18,10,pct,0.99');

  // C0501: Missing measurement ONLY (must be insufficient_evidence, NOT no_fire_evidence, NOT 0%)
  thermalRows.push('CAL01,MISS-1,DRONE_A,C0501,18,18,,pct,0.9');

  // C0502: Duplicate packet IDs (DUP-1 repeated 4 times at 90% vs 1 distinct packet at 30%)
  thermalRows.push('CAL01,DUP-1,DRONE_A,C0502,18,18,90,pct,0.9');
  thermalRows.push('CAL01,DUP-1,DRONE_A,C0502,18,18,90,pct,0.9');
  thermalRows.push('CAL01,DUP-1,DRONE_A,C0502,18,18,90,pct,0.9');
  thermalRows.push('CAL01,DUP-1,DRONE_A,C0502,18,18,90,pct,0.9');
  thermalRows.push('CAL01,DUP-2,DRONE_A,C0502,18,18,30,pct,0.9');

  // C0503: Invalid sentinel (-999) + out-of-range (190%) + 1 valid (62%)
  thermalRows.push('CAL01,INV-1,DRONE_B,C0503,18,18,-999,pct,0.95');
  thermalRows.push('CAL01,INV-2,SAT_A,C0503,18,18,190,pct,0.85');
  thermalRows.push('CAL01,INV-3,GROUND_A,C0503,18,18,62,pct,0.9');

  // C0504: Delayed observation: stale event_step=4 (cool 5%) vs fresh event_step=18 (hot 84%)
  // Plus a LATE packet (event_step=18, available_step=21 > 18) that MUST be excluded at cutoff=18
  thermalRows.push('CAL01,DEL-STALE,DRONE_A,C0504,4,6,5,pct,0.9');
  thermalRows.push('CAL01,DEL-FRESH,DRONE_A,C0504,18,18,84,pct,0.9');
  thermalRows.push('CAL01,DEL-LATE,GROUND_A,C0504,18,21,2,pct,0.99');

  // C0505: Single-source reliable fresh cool observation -> no_fire_evidence
  thermalRows.push('CAL01,SINGLE-COOL,DRONE_A,C0505,18,18,4,pct,0.9');

  // C0506: Multi-source corroborated cool observation -> higher confidence than single-source C0505
  thermalRows.push('CAL01,MULTI-COOL-1,DRONE_A,C0506,18,18,4,pct,0.9');
  thermalRows.push('CAL01,MULTI-COOL-2,GROUND_A,C0506,18,18,5,pct,0.9');
  thermalRows.push('CAL01,MULTI-COOL-3,SAT_A,C0506,18,18,4.5,pct,0.9');

  // C0507: Very stale cool observation (event_step=0 at cutoff=24 -> age 24 > 18) -> insufficient_evidence
  thermalRows.push('CAL01,VERY-STALE,DRONE_A,C0507,0,0,2,pct,0.95');

  // C0508: NEVER observed -> no_observations (fusedThermalPct === null)

  // BLIND01 isolated observation on C0508 (must NEVER leak into CAL01!)
  thermalRows.push(
    `BLIND01,BL1-1,DRONE_A,C0508,18,18,${options?.mutateBlind ? 12 : 91},pct,0.9`
  );
  // BLIND02 isolated observation on C0509
  thermalRows.push(
    `BLIND02,BL2-1,SAT_A,C0509,18,18,${options?.mutateBlind ? 5 : 77},pct,0.9`
  );

  const weatherRows: string[] = [
    'scenario_id,packet_id,station_id,event_step,available_step,x_m,y_m,wind_speed,speed_unit,wind_from_deg,temp_c,humidity_pct',
    // CAL01 cutoff=18: circular wrap 350° and 10° -> mean 0°; normal winds ~10 m/s; plus a 95 m/s spike + -999 temp + duplicate
    'CAL01,WX-1,S01,18,18,1000,1000,10,m/s,350,28,40',
    'CAL01,WX-2,S02,18,18,2000,2000,36,km/h,10,30,42',
    'CAL01,WX-2,S02,18,18,2000,2000,36,km/h,10,30,42', // duplicate
    'CAL01,WX-3,S03,18,18,3000,3000,9.5,m/s,355,29,41',
    'CAL01,WX-4,S04,18,18,4000,4000,10.5,m/s,5,28.5,39',
    // Wind-speed extreme spike (95 m/s) + valid temp/rh/dir
    'CAL01,WX-SPIKE,S05,18,18,5000,1000,95,m/s,0,29,40',
    // Partially corrupted packet: -999 wind_from_deg and -999 temp_c, but valid humidity 43% and wind 10 m/s
    'CAL01,WX-PARTIAL,S06,18,18,1500,3500,10,m/s,-999,-999,43',
    // Late weather packet (event=18, available=22 > 18) with extreme temp 55°C -> MUST be excluded at cutoff=18
    'CAL01,WX-LATE,S07,18,22,2500,2500,25,m/s,180,55,10',
    // BLIND01 opposing wind directions (0° and 180°) + missing humidity
    'BLIND01,BWX-1,S01,18,18,1000,1000,8,m/s,0,25,',
    'BLIND01,BWX-2,S02,18,18,2000,2000,8,m/s,180,25,',
  ];

  const truthRows: string[] = [
    'scenario_id,cutoff_step,cell_id,burning_now,affected_now,new_affected_3,new_affected_6,burnable',
  ];
  for (let i = 0; i < 10; i++) {
    const bCell = `C${String(100 + i).padStart(4, '0')}`;
    const cCell = `C${String(200 + i).padStart(4, '0')}`;
    truthRows.push(`CAL01,6,${bCell},1,1,0,0,1`);
    truthRows.push(`CAL01,6,${cCell},0,0,0,0,1`);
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

const synService = loadBlackoutDatasetFromContents(buildB2SyntheticFixture(), {
  loadedAtIso: '2026-12-21T07:00:00.000Z',
});
const synFusion = createBlackoutFusionService(synService);
const synCal18 = synFusion.fuseCheckpoint('CAL01', 18);

test('1. CAL01 reliability model ranks accurate sources above noisy DRONE_B and flags uncalibrated quality_hint', () => {
  const rel = synFusion.getReliabilityModel();
  assert.equal(rel.calibrationScenario, 'CAL01');
  assert.ok(rel.sources.DRONE_A.reliabilityScore > rel.sources.DRONE_B.reliabilityScore);
  assert.ok(rel.sources.GROUND_A.reliabilityScore > rel.sources.DRONE_B.reliabilityScore);
  assert.equal(rel.sources.DRONE_B.qualityHintIsCalibratedProbability, false);
  // DRONE_B sent high quality_hint (0.95) even on -999 invalid packets
  assert.equal(rel.sources.DRONE_B.sampleStats.meanQualityHintInvalid, 0.95);
});

test('2. Conflicting sensor observations downweight rogue outlier and flag conflict + higher uncertainty', () => {
  const c500 = synFusion.getFusedCell('CAL01', 18, 'C0500');
  assert.equal(c500.observationCount, 3);
  assert.equal(c500.conflict.hasConflict, true);
  assert.ok(c500.conflict.spreadPct >= 70);
  assert.ok(c500.conflict.outlierPacketIds.includes('CONF-3'));
  assert.ok(c500.conflict.conflictingSources.includes('DRONE_B'));
  // Robust Huber fusion + higher DRONE_A/GROUND_A reliability keeps estimate close to ~80%, NOT dragged down to 57%
  assert.ok(c500.fusedThermalPct! > 70, `Expected > 70%, got ${c500.fusedThermalPct}`);
  assert.ok(c500.fusedThermalPct! > c500.rawWeightedMeanPct!);
  assert.equal(c500.evidenceState, 'strong_fire_evidence');
});

test('3. Missing observations are NOT replaced with zero and map to insufficient_evidence (not no_fire_evidence)', () => {
  const c501 = synFusion.getFusedCell('CAL01', 18, 'C0501');
  assert.equal(c501.fusedThermalPct, null);
  assert.equal(c501.observationCount, 0);
  assert.equal(c501.missingMeasurementCount, 1);
  assert.equal(c501.evidenceState, 'insufficient_evidence');
  assert.equal(c501.confidence, 0);
  assert.equal(c501.uncertainty, 1);
  assert.ok(
    c501.provenance.rejectedPackets.some((r) => r.reasons.includes('missing_measurement'))
  );
});

test('4. Duplicate packet IDs are deduplicated and never double-counted in thermal fusion', () => {
  const c502 = synFusion.getFusedCell('CAL01', 18, 'C0502');
  assert.equal(c502.totalEligiblePacketCount, 5);
  assert.equal(c502.duplicatePacketCount, 3);
  assert.equal(c502.observationCount, 2); // 1 unique DUP-1 (90%) + 1 unique DUP-2 (30%)
  // Without deduplication, mean would be (4*90 + 30)/5 = 78%; with deduplication, exact midpoint = 60%
  assert.ok(Math.abs(c502.fusedThermalPct! - 60) < 1e-3, `Expected 60%, got ${c502.fusedThermalPct}`);
});

test('5. Invalid sentinels (-999) and extreme values (190%, 95 m/s wind spike) are rejected with provenance', () => {
  const c503 = synFusion.getFusedCell('CAL01', 18, 'C0503');
  assert.equal(c503.observationCount, 1);
  assert.equal(c503.rejectedPacketCount, 2);
  assert.equal(c503.fusedThermalPct, 62);
  assert.ok(
    c503.provenance.rejectedPackets.some(
      (r) => r.packetId === 'INV-1' && r.reasons.includes('sentinel_value')
    )
  );
  assert.ok(
    c503.provenance.rejectedPackets.some(
      (r) => r.packetId === 'INV-2' && r.reasons.includes('invalid_value_range')
    )
  );

  // Weather 95 m/s spike must be flagged as anomaly candidate and excluded from nominal fused wind speed (~10 m/s)
  const wx = synCal18.weather;
  assert.equal(wx.windSpeed.anomalyCandidateCount, 1);
  assert.deepEqual(wx.windSpeed.anomalyPacketIds, ['WX-SPIKE']);
  assert.ok(
    wx.windSpeed.fusedValue !== null && Math.abs(wx.windSpeed.fusedValue - 10) < 0.5,
    `Expected ~10 m/s, got ${wx.windSpeed.fusedValue}`
  );
  // Partially corrupted packet WX-PARTIAL rejected for temp (-999) & dir (-999) but retained for humidity (43%)
  assert.ok(wx.humidity.contributingStationIds.includes('S06'));
  assert.ok(
    wx.temperature.rejectedPackets.some(
      (r) => r.packetId === 'WX-PARTIAL' && r.reasons.includes('sentinel_value')
    )
  );
});

test('6. Delayed observations decay freshness while late packets (available_step > cutoff) are excluded', () => {
  const c504 = synFusion.getFusedCell('CAL01', 18, 'C0504');
  // DEL-LATE (available_step=21 > 18) MUST be excluded; DEL-FRESH (age=0) strongly dominates DEL-STALE (age=14)
  assert.equal(c504.observationCount, 2);
  assert.ok(!c504.provenance.contributingPacketIds.includes('DEL-LATE'));
  assert.ok(c504.fusedThermalPct! > 70, `Expected fresh reading to dominate, got ${c504.fusedThermalPct}`);
  assert.equal(synCal18.temporalIntegrity.excludedLateThermalCount, 1);
  assert.equal(synCal18.temporalIntegrity.excludedLateWeatherCount, 1);
  assert.equal(synCal18.temporalIntegrity.verifiedNoLeakage, true);

  // Very stale cell (event_step=0 at cutoff=24) must be classified as insufficient_evidence, NOT no_fire_evidence
  const c507At24 = synFusion.getFusedCell('CAL01', 24, 'C0507');
  assert.equal(c507At24.evidenceState, 'insufficient_evidence');
  assert.equal(c507At24.freshness.minAgeSteps, 24);
});

test('7. Circular wind direction averages 350° & 10° to 0° (not 180°) and detects opposing winds', () => {
  const wxDir = synCal18.weather.windDirection;
  assert.equal(wxDir.evidenceState, 'fused');
  // 350°, 10°, 355°, 5°, 0° -> circular mean = 0° with high resultant length R > 0.99
  assert.ok(
    wxDir.fusedValue !== null && (wxDir.fusedValue < 1 || wxDir.fusedValue > 359),
    `Expected circular mean ~0°, got ${wxDir.fusedValue}`
  );
  assert.ok((wxDir.circularResultantLength ?? 0) > 0.99);

  // Direct test on opposing winds (0° and 180°) in BLIND01@18 -> R ~ 0, low confidence, insufficient_evidence
  const blind18 = synFusion.fuseCheckpoint('BLIND01', 18);
  assert.ok((blind18.weather.windDirection.circularResultantLength ?? 1) < 1e-3);
  assert.equal(blind18.weather.windDirection.evidenceState, 'insufficient_evidence');
  assert.equal(blind18.weather.windDirection.confidence, 0);
  // Missing humidity in BLIND01@18 preserved as null without zero-coercion
  assert.equal(blind18.weather.humidity.fusedValue, null);
  assert.equal(blind18.weather.humidity.missingCount, 2);
  assert.equal(blind18.weather.humidity.evidenceState, 'insufficient_evidence');

  // Direct helper unit check: 350° + 10° => exact 0°
  const direct = fuseCircularWindDirection(
    [
      { packetId: 'A', stationId: 'S1', value: 350, weight: 1, eventStep: 10, eventAgeSteps: 0, arrivalLatencySteps: 0, freshness: 1 },
      { packetId: 'B', stationId: 'S2', value: 10, weight: 1, eventStep: 10, eventAgeSteps: 0, arrivalLatencySteps: 0, freshness: 1 },
    ],
    0,
    0,
    0,
    []
  );
  assert.equal(direct.fusedValue, 0);
});

test('8. Single-source vs multi-source observations and no-observation cells are clearly distinguished', () => {
  const single = synFusion.getFusedCell('CAL01', 18, 'C0505');
  const multi = synFusion.getFusedCell('CAL01', 18, 'C0506');
  const unobs = synFusion.getFusedCell('CAL01', 18, 'C0508');

  assert.equal(single.evidenceState, 'no_fire_evidence');
  assert.equal(multi.evidenceState, 'no_fire_evidence');
  assert.equal(single.contributingSources.length, 1);
  assert.equal(multi.contributingSources.length, 3);
  assert.ok(multi.confidence > single.confidence);
  assert.ok(multi.uncertainty < single.uncertainty);

  assert.equal(unobs.evidenceState, 'no_observations');
  assert.equal(unobs.fusedThermalPct, null);
  assert.equal(unobs.observationCount, 0);
  assert.equal(unobs.confidence, 0);
  assert.equal(unobs.uncertainty, 1);
});

test('9. Scenario isolation and CAL01-only reliability calibration are strictly enforced', () => {
  // C0508 has a packet in BLIND01 (91%), must stay unobserved in CAL01
  assert.equal(synFusion.getFusedCell('CAL01', 18, 'C0508').observationCount, 0);
  assert.equal(synFusion.getFusedCell('BLIND01', 18, 'C0508').fusedThermalPct, 91);
  assert.equal(synFusion.getFusedCell('BLIND02', 18, 'C0508').observationCount, 0);
  assert.equal(synFusion.getFusedCell('BLIND02', 18, 'C0509').fusedThermalPct, 77);

  // Mutating BLIND01 and BLIND02 packets MUST produce a byte-identical CAL01 reliability model
  const mutatedSvc = loadBlackoutDatasetFromContents(
    buildB2SyntheticFixture({ mutateBlind: true }),
    { loadedAtIso: '2026-12-21T07:00:00.000Z' }
  );
  const relOrig = estimateSensorReliabilityFromCal01(synService.dataset);
  const relMutated = estimateSensorReliabilityFromCal01(mutatedSvc.dataset);
  // Ignore fileHashes which change because thermalPackets text changed
  assert.deepEqual(relOrig.sources, relMutated.sources);
});

test('10. Deterministic reproducibility produces byte-identical B2 fusion output', () => {
  const runA = createBlackoutFusionService(synService).fuseCheckpoint('CAL01', 18);
  const runB = createBlackoutFusionService(synService).fuseCheckpoint('CAL01', 18);
  assert.equal(JSON.stringify(runA), JSON.stringify(runB));
});

// ================= REAL BLACKOUT DATASET TESTS =================

const realDsSvc = loadBlackoutDatasetFromDir(DEFAULT_BLACKOUT_DIR, {
  loadedAtIso: '2026-12-21T07:00:00.000Z',
});
const realFusion = createBlackoutFusionService(realDsSvc);

test('11. Real BLACKOUT CAL01 reliability model runs offline and identifies DRONE_B as least reliable', () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = (() => {
    throw new Error('Network access forbidden during offline B2 fusion!');
  }) as unknown as typeof fetch;
  try {
    const rel = realFusion.getReliabilityModel();
    assert.equal(rel.calibrationScenario, 'CAL01');
    assert.deepEqual(rel.calibratedCutoffs, [18, 30, 42, 54, 66]);
    assert.deepEqual(Object.keys(rel.sources).sort(), ['DRONE_A', 'DRONE_B', 'GROUND_A', 'SAT_A']);

    // Empirically on CAL01, DRONE_B has the highest FP (21.5%) and FN (41.5%) rates -> lowest reliability
    assert.ok(rel.sources.DRONE_B.reliabilityScore < rel.sources.DRONE_A.reliabilityScore);
    assert.ok(rel.sources.DRONE_B.reliabilityScore < rel.sources.GROUND_A.reliabilityScore);
    assert.ok(rel.sources.DRONE_B.reliabilityScore < rel.sources.SAT_A.reliabilityScore);

    // Every source explicitly marks quality_hint as uncalibrated
    for (const prof of Object.values(rel.sources)) {
      assert.equal(prof.qualityHintIsCalibratedProbability, false);
      assert.ok(prof.reliabilityScore >= 0.15 && prof.reliabilityScore <= 0.98);
    }
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('12. Real BLACKOUT fuses all 15 checkpoints with zero leakage, spike rejection, and full 4,096-cell output', () => {
  const allFused = realFusion.fuseAllCheckpoints();
  assert.equal(allFused.length, 15);

  for (const cp of allFused) {
    assert.equal(cp.calibrationScenario, 'CAL01');
    assert.equal(cp.thermalByCell.length, 4096);
    assert.equal(cp.temporalIntegrity.verifiedNoLeakage, true);
    assert.equal(cp.provenance.blindGroundTruthAccessed, false);
    assert.ok(
      cp.temporalIntegrity.maxIncludedAvailableStep !== null &&
        cp.temporalIntegrity.maxIncludedAvailableStep <= cp.cutoffStep
    );
    assert.ok(cp.temporalIntegrity.excludedLateThermalCount > 0);
    assert.ok(cp.temporalIntegrity.excludedLateWeatherCount > 0);

    // Real weather dataset contains extreme wind-speed spikes (55 m/s & 95 m/s) caught as anomaly candidates
    assert.ok(cp.weather.windSpeed.anomalyCandidateCount > 0);
    assert.ok(
      cp.weather.windSpeed.fusedValue !== null &&
        cp.weather.windSpeed.fusedValue > 3 &&
        cp.weather.windSpeed.fusedValue < 20,
      `Expected realistic fused wind speed in ${cp.scenarioId}@${cp.cutoffStep}, got ${cp.weather.windSpeed.fusedValue}`
    );
    assert.ok(
      cp.weather.temperature.fusedValue !== null &&
        cp.weather.temperature.fusedValue > 15 &&
        cp.weather.temperature.fusedValue < 40
    );
    assert.ok(
      cp.weather.humidity.fusedValue !== null &&
        cp.weather.humidity.fusedValue > 15 &&
        cp.weather.humidity.fusedValue < 80
    );
    assert.ok(
      cp.weather.windDirection.fusedValue !== null &&
        cp.weather.windDirection.fusedValue >= 0 &&
        cp.weather.windDirection.fusedValue < 360
    );

    // Sum of cell evidence categories equals 4,096
    const s = cp.thermalSummary;
    assert.equal(
      s.unobservedCellCount +
        s.insufficientEvidenceCellCount +
        s.noFireEvidenceCellCount +
        s.ambiguousCellCount +
        s.elevatedThermalCellCount +
        s.strongFireCellCount,
      4096
    );
  }
});

test('13. Real BLACKOUT B2 fusion is 100% deterministic on BLIND01@42', () => {
  const a = realFusion.fuseCheckpoint('BLIND01', 42);
  const b = createBlackoutFusionService(realDsSvc).fuseCheckpoint('BLIND01', 42);
  assert.equal(JSON.stringify(a), JSON.stringify(b));
});

console.log(`Stage B2 Tests Complete: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
