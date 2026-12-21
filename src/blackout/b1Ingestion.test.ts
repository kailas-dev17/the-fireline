import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { idx } from '../engine/gridInit.ts';
import {
  BLACKOUT_DATASET_FILES,
  BLACKOUT_DOMAIN_METERS,
  DEFAULT_BLACKOUT_DIR,
  formatCellIdFromCoords,
  getEligibleObservations,
  ingestBlackoutDataset,
  loadBlackoutDatasetFromContents,
  loadBlackoutDatasetFromDir,
  normalizeBlackoutWindDirection,
  parseCellId,
  validateWeatherStationCoords,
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
 * Explicitly synthetic B1 unit-test fixture (NOT real supplied Ooty Hacks datasets).
 * Exercises BOM, CRLF, RFC-4180 quoted descriptions, fraction/pct, m/s & km/h,
 * -999 sentinel wind bearing, missing thermal measurement, duplicate packet_id,
 * delayed/late packets, invalid temporal order, invalid coords, and 3 scenarios × 5 checkpoints.
 */
function buildSyntheticFixture(): BlackoutRawFileMap {
  const sensorSources =
    '\uFEFFsource_id,sensor_type,thermal_units,description\r\n' +
    'SAT_IR,satellite,fraction,"Orbital IR pass, ""low-res"" swath"\r\n' +
    'DRONE_TH,drone,pct,"Tactical UAV, high-res thermal"\r\n' +
    'TOWER_CAM,ground,pct,Ridge optical/thermal tower\r\n';

  const scenarioCatalog =
    'scenario_id,split,initial_step,last_truth_step,initial_ignition_cell\r\n' +
    'CAL01,calibration,0,18,C0064\r\n' +
    'BLIND01,blind,0,18,C0001\r\n' +
    'BLIND02,blind,0,18,C4095\r\n';

  const checkpointRows: string[] = [
    'scenario_id,cutoff_step,cutoff_minute,forecast_horizon_steps_1,forecast_horizon_steps_2',
  ];
  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    for (const step of [3, 6, 9, 12, 15]) {
      checkpointRows.push(`${sc},${step},${step * 10},3,6`);
    }
  }
  const checkpoints = checkpointRows.join('\r\n') + '\r\n';

  const thermalPackets =
    'scenario_id,packet_id,source_id,cell_id,event_step,available_step,thermal_value,thermal_unit,quality_hint\n' +
    // On-time fraction -> pct (0.65 -> 65%)
    'CAL01,TH-001,SAT_IR,C0000,1,1,0.65,fraction,nominal\n' +
    // Delayed but arrives BY cutoff=3 (event=1, available=3 -> 80%)
    'CAL01,TH-002,DRONE_TH,C0001,1,3,80,pct,nominal\n' +
    // LATE packet: event_step=2 (<=3), available_step=5 (>3) -> MUST BE EXCLUDED at cutoff=3
    'CAL01,TH-003,SAT_IR,C0064,2,5,0.42,fraction,delayed\n' +
    // Missing measurement at available_step=2
    'CAL01,TH-004,TOWER_CAM,C0002,2,2,,pct,dropout\n' +
    // Duplicate packet_id TH-001 arriving at available_step=3
    'CAL01,TH-001,SAT_IR,C0000,1,3,0.66,fraction,retransmit\n' +
    // Impossible temporal order (available_step < event_step)
    'CAL01,TH-005,DRONE_TH,C0003,4,2,55,pct,corrupt_clock\n' +
    // Other scenario packet at available_step=1 (MUST NOT leak into CAL01)
    'BLIND01,TH-101,SAT_IR,C0010,1,1,0.9,fraction,nominal\n' +
    // Other scenario packet BLIND02
    'BLIND02,TH-201,DRONE_TH,C4095,2,3,72.5,pct,nominal\n';

  const weatherPackets =
    'scenario_id,packet_id,station_id,event_step,available_step,x_m,y_m,wind_speed,speed_unit,wind_from_deg,temp_c,humidity_pct\n' +
    // Valid m/s
    'CAL01,WX-001,ST1,1,1,1200,2400,10,m/s,360,31.5,24\n' +
    // Valid km/h -> m/s (36 km/h == 10 m/s), negative bearing -45 -> 315 deg
    'CAL01,WX-002,ST1,2,3,6400,0,36,km/h,-45,33,22\n' +
    // Sentinel wind direction -999 (MUST NOT normalize)
    'CAL01,WX-003,ST2,2,2,500,500,5,m/s,-999,29,30\n' +
    // Late weather packet (event=1, available=6)
    'CAL01,WX-004,ST1,1,6,1200,2400,12,m/s,180,34,19\n' +
    // Out-of-domain weather coordinates (x_m = 6500 > 6400)
    'CAL01,WX-005,ST3,1,2,6500,100,4,m/s,90,30,25\n' +
    // Blind scenario weather packet
    'BLIND01,WX-101,ST1,1,2,1000,1000,7.2,km/h,90,32,21\n';

  const calibrationTruth =
    'scenario_id,cutoff_step,cell_id,burning_now,affected_now,new_affected_3,new_affected_6,burnable\n' +
    'CAL01,3,C0000,1,1,0,0,1\n' +
    'CAL01,3,C0064,0,0,1,1,1\n' +
    'CAL01,6,C4095,0,0,0,0,0\n';

  return {
    sensorSources,
    scenarioCatalog,
    checkpoints,
    thermalPackets,
    weatherPackets,
    calibrationTruth,
  };
}

const fixture = buildSyntheticFixture();
const loaded = loadBlackoutDatasetFromContents(fixture, {
  loadedAtIso: '2026-12-21T06:00:00.000Z',
});
const ds = loaded.dataset;

test('1. All six CSV files load from local directory without network (and missing dir fails loudly)', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'blackout-b1-'));
  try {
    for (const [key, filename] of Object.entries(BLACKOUT_DATASET_FILES)) {
      fs.writeFileSync(
        path.join(tmpDir, filename),
        fixture[key as keyof BlackoutRawFileMap],
        'utf8'
      );
    }
    const diskService = loadBlackoutDatasetFromDir(tmpDir, {
      loadedAtIso: '2026-12-21T06:00:00.000Z',
    });
    assert.equal(diskService.getProvenance().dataOrigin, 'supplied_local_csv');
    assert.equal(diskService.getProvenance().offlineCapable, true);
    assert.equal(diskService.getSensorSources().length, 3);
    assert.match(diskService.getSensorSources()[0].description, /"low-res"/);
    assert.ok(diskService.getProvenance().fileHashes.thermalPackets?.length === 64);

    assert.throws(
      () => loadBlackoutDatasetFromDir(path.join(tmpDir, 'does-not-exist')),
      /not found/i
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('2. Correct record counts across all six tables and total quality report', () => {
  assert.equal(ds.sensorSources.length, 3);
  assert.equal(ds.scenarios.length, 3);
  assert.equal(ds.checkpoints.length, 15);
  assert.equal(ds.thermalPackets.length, 8);
  assert.equal(ds.weatherPackets.length, 6);
  assert.equal(ds.calibrationTruth.length, 3);
  assert.equal(ds.qualityReport.totalRecords, 38);
  assert.equal(
    ds.qualityReport.validRecords + ds.qualityReport.invalidRecords,
    ds.qualityReport.totalRecords
  );
  assert.equal(ds.qualityReport.perSourcePacketCounts.SAT_IR, 4);
  assert.equal(ds.qualityReport.perSourcePacketCounts.DRONE_TH, 3);
  assert.equal(ds.qualityReport.perSourcePacketCounts.TOWER_CAM, 1);
  assert.deepEqual(ds.qualityReport.perScenarioPacketCounts.CAL01, {
    thermal: 6,
    weather: 5,
    total: 11,
  });
});

test('3. Schema validation catches missing headers, column mismatches, unknown refs & unclosed quotes', () => {
  const bad = {
    ...fixture,
    sensorSources: 'source_id,sensor_type\nSAT_IR,satellite\n',
    thermalPackets:
      'scenario_id,packet_id,source_id,cell_id,event_step,available_step,thermal_value,thermal_unit,quality_hint\n' +
      'UNKNOWN_SC,TH-BAD,NO_SRC,C9999,1,1,0.5,fraction,"unclosed\n',
  };
  const parsed = ingestBlackoutDataset(bad);
  const codes = new Set(parsed.qualityReport.issues.map((i) => i.code));
  assert.ok(codes.has('missing_required_header'));
  assert.ok(codes.has('unknown_scenario_ref'));
  assert.ok(codes.has('unknown_source_ref'));
  assert.ok(codes.has('invalid_cell_id'));
  assert.ok(codes.has('csv_parse_error'));
});

test('4. Thermal fraction and percentage conversion preserves raw values and units', () => {
  const th1 = ds.thermalPackets.find((p) => p.packet_id === 'TH-001' && p.available_step === 1)!;
  const th2 = ds.thermalPackets.find((p) => p.packet_id === 'TH-002')!;
  assert.equal(th1.thermal_value, 0.65);
  assert.equal(th1.thermal_unit_raw, 'fraction');
  assert.equal(th1.normalizedThermalPct, 65);
  assert.equal(th1.normalizedThermalUnit, 'pct');

  assert.equal(th2.thermal_value, 80);
  assert.equal(th2.thermal_unit_raw, 'pct');
  assert.equal(th2.normalizedThermalPct, 80);
});

test('5. Wind speed m/s and km/h convert accurately to canonical m/s', () => {
  const wx1 = ds.weatherPackets.find((p) => p.packet_id === 'WX-001')!;
  const wx2 = ds.weatherPackets.find((p) => p.packet_id === 'WX-002')!;
  assert.equal(wx1.wind_speed, 10);
  assert.equal(wx1.speed_unit_raw, 'm/s');
  assert.equal(wx1.normalizedWindSpeedMs, 10);
  assert.equal(wx1.normalizedWindSpeedUnit, 'm/s');

  assert.equal(wx2.wind_speed, 36);
  assert.equal(wx2.speed_unit_raw, 'km/h');
  assert.ok(Math.abs((wx2.normalizedWindSpeedMs ?? 0) - 10) < 1e-9);
});

test('6. Wind direction normalizes valid bearings to [0, 360) and flags -999 sentinel', () => {
  const wx1 = ds.weatherPackets.find((p) => p.packet_id === 'WX-001')!;
  const wx2 = ds.weatherPackets.find((p) => p.packet_id === 'WX-002')!;
  const wx3 = ds.weatherPackets.find((p) => p.packet_id === 'WX-003')!;

  assert.equal(wx1.normalizedWindFromDeg, 0); // 360 -> 0
  assert.equal(wx2.normalizedWindFromDeg, 315); // -45 -> 315

  assert.equal(wx3.wind_from_deg, -999);
  assert.equal(wx3.normalizedWindFromDeg, null);
  assert.equal(wx3.windDirectionSentinel, true);
  assert.equal(wx3.windDirectionInvalid, true);
  assert.equal(wx3.valid, false);

  assert.equal(normalizeBlackoutWindDirection(999).isSentinel, true);
  assert.equal(normalizeBlackoutWindDirection(999).value, null);
  assert.equal(normalizeBlackoutWindDirection(1200).isInvalid, true);
});

test('7. Missing thermal measurements are preserved and flagged without silent zero-coercion', () => {
  const th4 = ds.thermalPackets.find((p) => p.packet_id === 'TH-004')!;
  assert.equal(th4.isMissingMeasurement, true);
  assert.equal(th4.thermal_value, null);
  assert.equal(th4.normalizedThermalPct, null);
  assert.ok(ds.qualityReport.issues.some((i) => i.code === 'missing_measurement' && i.row === th4.row));
});

test('8. Duplicate packet IDs are detected and recorded', () => {
  const dups = ds.thermalPackets.filter((p) => p.isDuplicatePacketId);
  assert.equal(dups.length, 1);
  assert.equal(dups[0].packet_id, 'TH-001');
  assert.equal(dups[0].available_step, 3);
  assert.ok(ds.qualityReport.duplicateRecords >= 1);
});

test('9. Strict available_step filtering never substitutes event_step and excludes invalid clocks', () => {
  const elig = loaded.getEligibleObservations('CAL01', 3);
  const thermalIds = elig.thermalPackets.map((p) => `${p.packet_id}@${p.available_step}`);
  assert.ok(thermalIds.includes('TH-001@1'));
  assert.ok(thermalIds.includes('TH-002@3')); // delayed but arrived by cutoff
  assert.ok(thermalIds.includes('TH-004@2'));
  assert.ok(thermalIds.includes('TH-001@3')); // duplicate preserved and counted
  assert.ok(!thermalIds.some((id) => id.startsWith('TH-003'))); // late packet excluded
  assert.ok(!thermalIds.some((id) => id.startsWith('TH-005'))); // invalid clock excluded
  assert.equal(elig.thermalSummary.excludedInvalidTemporalCount, 1);
  assert.equal(elig.thermalSummary.delayedEligibleCount, 2); // TH-002 and retransmit TH-001
  assert.equal(elig.thermalSummary.missingMeasurementCount, 1);
  assert.equal(elig.thermalSummary.duplicatePacketIdCount, 1);
});

test('10. Late packets remain strictly excluded even when event_step <= cutoff_step', () => {
  const at3 = getEligibleObservations(ds, 'CAL01', 3);
  assert.equal(at3.excludedLateThermalPackets.length, 1);
  assert.equal(at3.excludedLateThermalPackets[0].packet_id, 'TH-003');
  assert.equal(at3.excludedLateThermalPackets[0].event_step, 2);
  assert.equal(at3.excludedLateThermalPackets[0].available_step, 5);

  assert.equal(at3.excludedLateWeatherPackets.length, 1);
  assert.equal(at3.excludedLateWeatherPackets[0].packet_id, 'WX-004');
  assert.equal(at3.excludedLateWeatherPackets[0].event_step, 1);
  assert.equal(at3.excludedLateWeatherPackets[0].available_step, 6);

  // At cutoff=6, both become eligible
  const at6 = getEligibleObservations(ds, 'CAL01', 6);
  assert.equal(at6.excludedLateThermalPackets.length, 0);
  assert.equal(at6.excludedLateWeatherPackets.length, 0);
  assert.ok(at6.thermalPackets.some((p) => p.packet_id === 'TH-003'));
  assert.ok(at6.weatherPackets.some((p) => p.packet_id === 'WX-004'));
});

test('11. Strict cross-scenario isolation prevents leakage between CAL01, BLIND01, BLIND02', () => {
  const cal = loaded.getEligibleObservations('CAL01', 15);
  assert.ok(cal.thermalPackets.every((p) => p.scenario_id === 'CAL01'));
  assert.ok(cal.weatherPackets.every((p) => p.scenario_id === 'CAL01'));

  const b1 = loaded.getEligibleObservations('BLIND01', 15);
  assert.equal(b1.thermalPackets.length, 1);
  assert.equal(b1.thermalPackets[0].packet_id, 'TH-101');
  assert.equal(b1.weatherPackets.length, 1);
  assert.equal(b1.weatherPackets[0].packet_id, 'WX-101');

  const b2 = loaded.getEligibleObservations('BLIND02', 15);
  assert.equal(b2.thermalPackets.length, 1);
  assert.equal(b2.thermalPackets[0].packet_id, 'TH-201');
  assert.equal(b2.weatherPackets.length, 0);
});

test('12. Checkpoint validation enforces 5 checkpoints per primary scenario and 3/6-step horizons (30/60 min)', () => {
  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    const cps = loaded.getCheckpoints(sc);
    assert.equal(cps.length, 5);
    for (const cp of cps) {
      assert.equal(cp.forecast_horizon_steps_1, 3);
      assert.equal(cp.forecast_horizon_steps_2, 6);
      assert.equal(cp.forecastHorizonMinutes1, 30);
      assert.equal(cp.forecastHorizonMinutes2, 60);
      assert.equal(cp.valid, true);
    }
  }
  assert.equal(ds.qualityReport.perCheckpointEligibility.length, 15);

  const badCp = ingestBlackoutDataset({
    ...fixture,
    checkpoints: fixture.checkpoints.replace('CAL01,15,150,3,6\r\n', 'CAL01,15,140,2,5\r\n'),
  });
  const badCodes = new Set(badCp.qualityReport.issues.map((i) => i.code));
  assert.ok(badCodes.has('checkpoint_validation_mismatch'));
  assert.ok(badCodes.has('horizon_validation_mismatch'));
});

test('13. Cell-ID mapping matches THE FIRELINE row-major idx(x, y) = y * 64 + x convention', () => {
  const c0 = parseCellId('C0000')!;
  const c1 = parseCellId('C0001')!;
  const c63 = parseCellId('C0063')!;
  const c64 = parseCellId('C0064')!;
  const c4095 = parseCellId('C4095')!;

  assert.deepEqual(c0, { cellId: 'C0000', index: 0, x: 0, y: 0 });
  assert.deepEqual(c1, { cellId: 'C0001', index: 1, x: 1, y: 0 });
  assert.deepEqual(c63, { cellId: 'C0063', index: 63, x: 63, y: 0 });
  assert.deepEqual(c64, { cellId: 'C0064', index: 64, x: 0, y: 1 });
  assert.deepEqual(c4095, { cellId: 'C4095', index: 4095, x: 63, y: 63 });

  for (const c of [c0, c1, c63, c64, c4095]) {
    assert.equal(idx(c.x, c.y), c.index);
    assert.equal(formatCellIdFromCoords(c.x, c.y), c.cellId);
  }
  assert.equal(parseCellId('C4096'), null);
  assert.equal(parseCellId('C00'), null);
  assert.equal(parseCellId('INVALID'), null);
});

test('14. Weather station coordinates validated strictly against 6,400 m × 6,400 m domain', () => {
  assert.equal(BLACKOUT_DOMAIN_METERS, 6400);
  assert.equal(validateWeatherStationCoords(0, 0).valid, true);
  assert.equal(validateWeatherStationCoords(6400, 6400).valid, true);
  assert.equal(validateWeatherStationCoords(-1, 500).valid, false);
  assert.equal(validateWeatherStationCoords(6401, 500).valid, false);
  assert.equal(validateWeatherStationCoords(500, null).valid, false);

  const wx5 = ds.weatherPackets.find((p) => p.packet_id === 'WX-005')!;
  assert.equal(wx5.coordinatesValid, false);
  assert.equal(wx5.valid, false);
  assert.ok(ds.qualityReport.invalidCoordinates >= 1);
});

test('15. Repeated ingestion is 100% deterministic (byte-identical JSON output)', () => {
  const runA = loadBlackoutDatasetFromContents(fixture, {
    loadedAtIso: '2026-12-21T06:00:00.000Z',
  }).dataset;
  const runB = loadBlackoutDatasetFromContents(fixture, {
    loadedAtIso: '2026-12-21T06:00:00.000Z',
  }).dataset;
  assert.equal(JSON.stringify(runA), JSON.stringify(runB));
});

test('16. Offline operation succeeds with global fetch blocked', () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = (() => {
    throw new Error('Network access forbidden during offline B1 ingestion!');
  }) as unknown as typeof fetch;
  try {
    const offline = loadBlackoutDatasetFromContents(fixture, {
      loadedAtIso: '2026-12-21T06:00:00.000Z',
    });
    assert.equal(offline.getScenarios().length, 3);
    assert.equal(offline.getEligibleObservations('CAL01', 3).totalEligibleCount, 8);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('17. Real BLACKOUT dataset loads offline from datasets/blackout/ with exact record counts', () => {
  assert.equal(
    fs.existsSync(DEFAULT_BLACKOUT_DIR),
    true,
    `Expected real BLACKOUT CSV directory at ${DEFAULT_BLACKOUT_DIR}`
  );
  const origFetch = globalThis.fetch;
  globalThis.fetch = (() => {
    throw new Error('Network access forbidden during real BLACKOUT dataset loading!');
  }) as unknown as typeof fetch;
  try {
    const realSvc = loadBlackoutDatasetFromDir(DEFAULT_BLACKOUT_DIR, {
      loadedAtIso: '2026-12-21T06:50:00.000Z',
    });
    const r = realSvc.dataset;
    assert.equal(r.provenance.dataOrigin, 'supplied_local_csv');
    assert.equal(r.provenance.offlineCapable, true);

    assert.equal(r.thermalPackets.length, 60533);
    assert.equal(r.weatherPackets.length, 4087);
    assert.equal(r.calibrationTruth.length, 20480);
    assert.equal(r.checkpoints.length, 15);
    assert.equal(r.scenarios.length, 3);
    assert.equal(r.sensorSources.length, 4);
    assert.equal(r.qualityReport.totalRecords, 85122);
    assert.equal(
      r.qualityReport.validRecords + r.qualityReport.invalidRecords,
      r.qualityReport.totalRecords
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});

const realService = loadBlackoutDatasetFromDir(DEFAULT_BLACKOUT_DIR, {
  loadedAtIso: '2026-12-21T06:50:00.000Z',
});
const realDs = realService.dataset;

test('18. Real BLACKOUT scenario catalog and sensor source references validate cleanly', () => {
  assert.equal(realDs.qualityReport.perFile.sensorSources.validRecordCount, 4);
  assert.equal(realDs.qualityReport.perFile.sensorSources.invalidRecordCount, 0);
  assert.equal(realDs.qualityReport.perFile.scenarioCatalog.validRecordCount, 3);
  assert.equal(realDs.qualityReport.perFile.scenarioCatalog.invalidRecordCount, 0);
  assert.equal(realDs.qualityReport.perFile.calibrationTruth.validRecordCount, 20480);

  const sourceIds = new Set(realDs.sensorSources.map((s) => s.source_id));
  assert.deepEqual(sourceIds, new Set(['DRONE_A', 'DRONE_B', 'SAT_A', 'GROUND_A']));
  for (const s of realDs.sensorSources) {
    assert.equal(s.normalizedThermalUnit, 'fraction_or_pct');
  }

  const refIssues = realDs.qualityReport.issues.filter(
    (i) => i.code === 'unknown_scenario_ref' || i.code === 'unknown_source_ref'
  );
  assert.equal(refIssues.length, 0);
});

test('19. Real BLACKOUT 15 checkpoints and 30/60-min horizons validate across CAL01, BLIND01, BLIND02', () => {
  assert.equal(realDs.qualityReport.perFile.checkpoints.validRecordCount, 15);
  assert.equal(realDs.qualityReport.perFile.checkpoints.invalidRecordCount, 0);
  assert.equal(realDs.qualityReport.perCheckpointEligibility.length, 15);

  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    const cps = realService.getCheckpoints(sc);
    assert.equal(cps.length, 5);
    assert.deepEqual(
      cps.map((c) => c.cutoff_step),
      [18, 30, 42, 54, 66]
    );
    for (const cp of cps) {
      assert.equal(cp.cutoff_minute, cp.cutoff_step! * 10);
      assert.equal(cp.forecast_horizon_steps_1, 3);
      assert.equal(cp.forecast_horizon_steps_2, 6);
      assert.equal(cp.forecastHorizonMinutes1, 30);
      assert.equal(cp.forecastHorizonMinutes2, 60);
    }
  }
});

test('20. Real BLACKOUT maintains strict isolation across CAL01, BLIND01, BLIND02 and hides blind ground truth', () => {
  assert.equal(realService.getCalibrationTruth('CAL01').length, 20480);
  assert.equal(realService.getCalibrationTruth('BLIND01').length, 0);
  assert.equal(realService.getCalibrationTruth('BLIND02').length, 0);

  for (const sc of ['CAL01', 'BLIND01', 'BLIND02']) {
    for (const cp of realService.getCheckpoints(sc)) {
      const elig = realService.getEligibleObservations(sc, cp.cutoff_step!);
      assert.ok(elig.thermalPackets.every((p) => p.scenario_id === sc));
      assert.ok(elig.weatherPackets.every((p) => p.scenario_id === sc));
      assert.ok(elig.excludedLateThermalPackets.every((p) => p.scenario_id === sc));
      assert.ok(elig.excludedLateWeatherPackets.every((p) => p.scenario_id === sc));
    }
  }
});

test('21. Real BLACKOUT temporal eligibility enforces available_step <= cutoff_step with zero leakage', () => {
  let totalLateWithPastEvent = 0;
  for (const cp of realDs.checkpoints) {
    const cutoff = cp.cutoff_step!;
    const elig = realService.getEligibleObservations(cp.scenario_id, cutoff);

    // Zero leakage: every eligible packet MUST satisfy available_step <= cutoff
    for (const p of elig.thermalPackets) {
      assert.ok(p.available_step !== null && p.available_step <= cutoff);
    }
    for (const p of elig.weatherPackets) {
      assert.ok(p.available_step !== null && p.available_step <= cutoff);
    }

    // Every excluded late packet MUST satisfy available_step > cutoff
    for (const p of elig.excludedLateThermalPackets) {
      assert.ok(p.available_step !== null && p.available_step > cutoff);
      if (p.event_step !== null && p.event_step <= cutoff) totalLateWithPastEvent++;
    }
    for (const p of elig.excludedLateWeatherPackets) {
      assert.ok(p.available_step !== null && p.available_step > cutoff);
      if (p.event_step !== null && p.event_step <= cutoff) totalLateWithPastEvent++;
    }
  }
  // Real dataset must actually contain late-arriving packets whose event_step <= cutoff_step
  assert.ok(totalLateWithPastEvent > 0);
});

test('22. Real BLACKOUT cell IDs and weather coordinates map cleanly to the 64×64 grid and 6,400 m domain', () => {
  assert.equal(realDs.qualityReport.invalidCoordinates, 0);
  for (const sc of realDs.scenarios) {
    assert.deepEqual(sc.initialIgnitionCoord, { cellId: 'C2015', index: 2015, x: 31, y: 31 });
    assert.equal(idx(sc.initialIgnitionCoord!.x, sc.initialIgnitionCoord!.y), 2015);
  }
  assert.ok(realDs.thermalPackets.every((p) => p.cellCoord !== null && idx(p.cellCoord.x, p.cellCoord.y) === p.cellCoord.index));
  assert.ok(realDs.calibrationTruth.every((t) => t.cellCoord !== null && idx(t.cellCoord.x, t.cellCoord.y) === t.cellCoord.index));
  assert.ok(realDs.weatherPackets.every((w) => w.coordinatesValid));
});

test('23. Real BLACKOUT unit normalization preserves original raw values/units and flags sentinels', () => {
  const fracSample = realDs.thermalPackets.find(
    (p) => p.valid && p.thermal_unit_raw === 'fraction' && p.thermal_value !== null
  )!;
  assert.equal(fracSample.thermal_unit_raw, 'fraction');
  assert.equal(fracSample.normalizedThermalUnit, 'pct');
  assert.ok(Math.abs(fracSample.normalizedThermalPct! - fracSample.thermal_value! * 100) < 1e-9);

  const kmhSample = realDs.weatherPackets.find(
    (p) => p.valid && p.speed_unit_raw === 'km/h' && p.wind_speed !== null
  )!;
  assert.equal(kmhSample.speed_unit_raw, 'km/h');
  assert.equal(kmhSample.normalizedWindSpeedUnit, 'm/s');
  assert.ok(Math.abs(kmhSample.normalizedWindSpeedMs! - kmhSample.wind_speed! / 3.6) < 1e-9);

  // Sentinel values in real dataset are flagged and NOT silently coerced
  const dirSentinel = realDs.weatherPackets.find((w) => w.wind_from_deg === -999)!;
  assert.equal(dirSentinel.windDirectionSentinel, true);
  assert.equal(dirSentinel.normalizedWindFromDeg, null);
  assert.equal(dirSentinel.valid, false);

  const tempSentinel = realDs.weatherPackets.find((w) => w.temp_c === -999)!;
  assert.equal(tempSentinel.valid, false);
});

test('24. Real BLACKOUT quality report detects duplicates, missing values, invalid measurements, and delayed packets', () => {
  const qr = realDs.qualityReport;
  assert.equal(qr.duplicateRecords, 1525); // 1,354 thermal + 171 weather
  assert.equal(qr.missingValues, 2698); // 1,977 thermal + 721 weather field blanks
  assert.equal(qr.delayedObservations, 49507); // 46,716 thermal + 2,791 weather
  assert.equal(qr.invalidTimestamps, 0);
  assert.equal(qr.invalidCoordinates, 0);
  assert.equal(qr.perFile.thermalPackets.invalidRecordCount, 3168);
  assert.ok(qr.perFile.weatherPackets.invalidRecordCount > 350);
});

console.log(
  `\nSupplied datasets/blackout/ present on disk: ${fs.existsSync(DEFAULT_BLACKOUT_DIR)}`
);
console.log(`Stage B1 Tests Complete: ${passed} passed, ${failed} failed.`);
if (failed > 0) process.exit(1);
