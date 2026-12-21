import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { createDefaultFleet } from '../agents/agentEngine.ts';
import type { FirefightingAgent, PriorityTarget } from '../agents/types.ts';
import { createInitialSimulationState, idx } from '../engine/simulationEngine.ts';
import { getMonitoredAssetsForPreset } from '../engine/gridInit.ts';
import type { MultiSeedMetricSummary } from '../optimization/types.ts';
import { CellState, GRID_SIZE } from '../types/fireline.ts';
import {
  ALL_EXTENDED_LAYERS,
  buildAgentClusterOffsets,
  buildAllocationExplanations,
  classifyAgentOperationalBadge,
  classifyMultiSeedOutcome,
  computeActiveFirePerimeter,
  computeThreatenedAssetsIntelligence,
  computeWorkloadDistribution,
  getEffectiveCellHumidityPct,
  getEffectiveCellMoisturePct,
  getEffectiveCellSlopeDeg,
  getEnvironmentalLayerMeta,
} from './operationalIntelligence.ts';

let passed = 0;

function runTest(name: string, fn: () => void) {
  fn();
  passed++;
  console.log(`PASS: ${name}`);
}

const TEMPLATE_SIM = createInitialSimulationState({ presetId: 'cedar_ridge', seed: 42 });
const TEMPLATE_AGENT: FirefightingAgent = createDefaultFleet('cedar_ridge', TEMPLATE_SIM.grid)[0];

function makeAgent(overrides: Partial<FirefightingAgent> = {}): FirefightingAgent {
  return {
    ...TEMPLATE_AGENT,
    id: 'ENG-1',
    callsign: 'Engine 1',
    type: 'engine',
    status: 'idle',
    position: { x: 10, y: 10 },
    basePosition: { x: 8, y: 8 },
    path: [],
    assignedTarget: null,
    manualOverride: false,
    waterCapacity: 100,
    remainingResources: 100,
    movementSpeed: 4,
    operationalRange: 2,
    cooldownDuration: 1,
    cooldownRemaining: 0,
    suppressionsCount: 0,
    interventionsCount: 0,
    totalDistanceCells: 0,
    totalResourcesConsumed: 0,
    totalResourcesRefilled: 0,
    ...overrides,
  };
}

function makeMetricSummary(
  mean: number | null,
  pValue: number | null,
  n: number
): MultiSeedMetricSummary {
  return {
    key: 'totalBurnedAreaHa',
    label: 'Total Burned Area',
    unit: 'ha',
    higherIsBetter: false,
    signConvention: 'positive_means_optimized_better',
    pairCount: n,
    validPairCount: n,
    excludedPairsCount: 0,
    baselineStats: { count: n, mean: 100, median: 100, min: 90, max: 110, q1: 98, q3: 102, iqr: 4 },
    optimizedStats: { count: n, mean: 90, median: 90, min: 80, max: 100, q1: 88, q3: 92, iqr: 4 },
    diffStats: {
      count: n,
      mean,
      median: mean,
      min: mean !== null ? mean - 2 : null,
      max: mean !== null ? mean + 2 : null,
      q1: mean !== null ? mean - 0.5 : null,
      q3: mean !== null ? mean + 0.5 : null,
      iqr: 1,
    },
    meanDiff: mean,
    medianDiff: mean,
    diffIqr: 1,
    outcomes: { wins: n, losses: 0, ties: 0, tieTolerance: 0.01 },
    medianRelativeImprovementPct: 10,
    relativeImprovementEligibleCount: n,
    relativeImprovementExcludedCount: 0,
    meanDiffCI95: {
      method: 'paired_t',
      estimateName: 'mean_diff',
      confidenceLevel: 0.95,
      sampleSize: n,
      estimate: mean,
      lower: mean !== null ? mean - 1 : null,
      upper: mean !== null ? mean + 1 : null,
      sufficientData: n >= 2,
      smallSampleWarning: n < 10,
      note: 'test',
    },
    medianDiffCI95: {
      method: 'bootstrap_percentile',
      estimateName: 'median_diff',
      confidenceLevel: 0.95,
      sampleSize: n,
      estimate: mean,
      lower: mean !== null ? mean - 1 : null,
      upper: mean !== null ? mean + 1 : null,
      sufficientData: n >= 2,
      smallSampleWarning: n < 10,
      note: 'test',
    },
    wilcoxonTest: {
      test: 'wilcoxon_signed_rank',
      alternative: 'two_sided',
      method: n >= 2 ? 'normal_approx_with_ties' : 'insufficient_data',
      totalPairs: n,
      effectiveSampleSize: n,
      zeroDifferencesExcluded: 0,
      tiesPresent: false,
      statisticWPlus: 100,
      statisticWMinus: 5,
      statisticW: 5,
      pValue,
      significantAtAlpha05: pValue !== null ? pValue < 0.05 : null,
      sufficientData: n >= 2,
      smallSampleWarning: n < 10,
      syntheticSeedWarning: 'test',
      note: 'test',
    },
    insufficientData: n < 2,
  };
}

runTest('computeActiveFirePerimeter identifies only burning edge cells', () => {
  const sim = createInitialSimulationState({ presetId: 'cedar_ridge', seed: 42 });
  const states = new Array<number>(GRID_SIZE * GRID_SIZE).fill(CellState.Unburned);
  // 3x3 solid burning block from (20,20) to (22,22)
  for (let y = 20; y <= 22; y++) {
    for (let x = 20; x <= 22; x++) {
      states[idx(x, y)] = CellState.Burning;
    }
  }
  const { mask, cells } = computeActiveFirePerimeter({ ...sim.grid, states });
  assert.equal(cells.length, 8, '3x3 burning block should have 8 perimeter cells');
  assert.equal(mask[idx(21, 21)], 0, 'Interior burning cell must not be marked perimeter');
  assert.equal(mask[idx(20, 20)], 1, 'Corner burning cell must be marked perimeter');
  assert.equal(mask[idx(19, 20)], 0, 'Non-burning neighbor must not be marked perimeter');
});

runTest('getEnvironmentalLayerMeta covers all 10 layers and reflects imported dataset origin', () => {
  const sim = createInitialSimulationState({ presetId: 'cedar_ridge', seed: 42 });
  assert.equal(ALL_EXTENDED_LAYERS.length, 10);

  for (const layer of ALL_EXTENDED_LAYERS) {
    const meta = getEnvironmentalLayerMeta(layer, sim.params, sim.grid);
    assert.equal(meta.id, layer);
    assert.ok(meta.label.length > 0, `Layer ${layer} missing label`);
    assert.ok(meta.unit.length > 0, `Layer ${layer} missing unit`);
    assert.ok(meta.originLabel.length > 0, `Layer ${layer} missing originLabel`);
    assert.ok(meta.dataSourceNote.length > 0, `Layer ${layer} missing dataSourceNote`);
  }

  const importedGrid = {
    ...sim.grid,
    sourceProvider: {
      id: 'imported_csv',
      name: 'Uploaded Station CSV',
      isRealDataset: true,
      notes: 'test',
    },
  };
  assert.equal(getEnvironmentalLayerMeta('elevation', sim.params, sim.grid).origin, 'synthetic');
  assert.equal(getEnvironmentalLayerMeta('elevation', sim.params, importedGrid).origin, 'observed');
  assert.equal(getEnvironmentalLayerMeta('moisture', sim.params, importedGrid).origin, 'mixed');
  assert.equal(getEnvironmentalLayerMeta('fuel', sim.params, importedGrid).origin, 'mixed');

  const h = getEffectiveCellHumidityPct(sim.grid, sim.params, 10, 10);
  const m = getEffectiveCellMoisturePct(sim.grid, sim.params, 10, 10);
  const s = getEffectiveCellSlopeDeg(sim.grid, 10, 10);
  assert.ok(h >= 5 && h <= 95);
  assert.ok(m >= 4 && m <= 95);
  assert.ok(Number.isFinite(s) && s >= 0);
});

runTest('computeThreatenedAssetsIntelligence scores preset assets accurately and handles omitted optional inputs', () => {
  const sim = createInitialSimulationState({ presetId: 'cedar_ridge', seed: 42 });
  const expectedAssets = getMonitoredAssetsForPreset('cedar_ridge');
  assert.equal(expectedAssets.length, 7, 'Expected 7 preset monitored assets');

  // Force one burning cell right next to the first asset
  const targetAsset = expectedAssets[0];
  const states = new Array<number>(GRID_SIZE * GRID_SIZE).fill(CellState.Unburned);
  const fireX = Math.min(GRID_SIZE - 1, targetAsset.gridCell.x + 2);
  const fireY = targetAsset.gridCell.y;
  states[idx(fireX, fireY)] = CellState.Burning;
  const gridWithFire = { ...sim.grid, states };

  const intel = computeThreatenedAssetsIntelligence(gridWithFire);
  assert.equal(intel.length, 7);
  for (const row of intel) {
    assert.equal(row.isRealWorldCoordinate, false, 'Must never invent real-world coordinates');
    assert.equal(row.dataOrigin, 'synthetic_preset_asset');
    assert.equal(row.predictedRiskScore, null);
    assert.equal(row.envelopeBand, 0);
  }

  const matched = intel.find((r) => r.asset.id === targetAsset.id);
  assert.ok(matched, 'Target asset must be present');
  assert.equal(matched.distanceToFireM, Math.abs(fireX - targetAsset.gridCell.x) * 100);
  assert.equal(matched.threatLevel, 'critical');

  // Verify ecological assets are included
  assert.ok(intel.some((r) => r.category === 'ecological'));
  assert.ok(intel.some((r) => r.category === 'wildlife'));
  assert.ok(intel.some((r) => r.category === 'settlement'));
});

runTest('classifyAgentOperationalBadge distinguishes all 8 operational states', () => {
  assert.equal(classifyAgentOperationalBadge(makeAgent({ status: 'idle' })).badge, 'available');
  assert.equal(classifyAgentOperationalBadge(makeAgent({ status: 'en_route' })).badge, 'en_route');
  assert.equal(classifyAgentOperationalBadge(makeAgent({ status: 'suppressing' })).badge, 'suppressing');
  assert.equal(classifyAgentOperationalBadge(makeAgent({ status: 'refilling' })).badge, 'refilling');
  assert.equal(classifyAgentOperationalBadge(makeAgent({ status: 'cooldown' })).badge, 'cooldown');
  assert.equal(classifyAgentOperationalBadge(makeAgent({ status: 'offline' })).badge, 'offline');
  assert.equal(
    classifyAgentOperationalBadge(
      makeAgent({
        status: 'en_route',
        assignedTarget: {
          x: 20,
          y: 20,
          priorityScore: 80,
          riskClass: 'HIGH',
          reason: 'Reassigned to WUI flank',
          assignedAtTick: 5,
          initialDispatchTick: 2,
          reassignmentCount: 2,
        },
      })
    ).badge,
    'reassigned'
  );
  assert.equal(
    classifyAgentOperationalBadge(makeAgent({ type: 'recon_drone', status: 'en_route', waterCapacity: 0 })).badge,
    'recon'
  );
});

runTest('buildAgentClusterOffsets returns zero for solo units and distinct offsets for co-located units', () => {
  const offsets = buildAgentClusterOffsets(
    [
      { id: 'A', position: { x: 5, y: 5 } },
      { id: 'B', position: { x: 10, y: 10 } },
      { id: 'C', position: { x: 10, y: 10 } },
      { id: 'D', position: { x: 10, y: 10 } },
    ],
    8
  );
  assert.deepEqual(offsets.get('A'), { dx: 0, dy: 0 });
  const b = offsets.get('B')!;
  const c = offsets.get('C')!;
  const d = offsets.get('D')!;
  assert.ok(b.dx !== 0 || b.dy !== 0);
  assert.notDeepEqual(b, c);
  assert.notDeepEqual(c, d);
  assert.notDeepEqual(b, d);
});

runTest('buildAllocationExplanations grounds strictly in assignedTarget and priorityTargets', () => {
  const priorityTargets: PriorityTarget[] = [
    {
      x: 30,
      y: 30,
      priorityScore: 91,
      riskClass: 'CRITICAL',
      assetThreatBonus: 22,
      distanceToFireM: 200,
      isBurning: true,
      reason: 'Active flank threatening WUI settlement',
      assignedAgentId: 'ENG-1',
    },
  ];
  const agents = [
    makeAgent({
      id: 'ENG-1',
      callsign: 'Engine 1',
      status: 'en_route',
      path: [{ x: 20, y: 20 }, { x: 25, y: 25 }],
      assignedTarget: {
        x: 30,
        y: 30,
        priorityScore: 91,
        riskClass: 'CRITICAL',
        reason: 'Active flank threatening WUI settlement',
        assignedAtTick: 4,
        initialDispatchTick: 1,
        reassignmentCount: 1,
        previousTarget: { x: 18, y: 18 },
      },
    }),
    makeAgent({
      id: 'ENG-2',
      callsign: 'Engine 2',
      status: 'en_route',
      assignedTarget: {
        x: 45,
        y: 45,
        priorityScore: 60,
        riskClass: 'HIGH',
        reason: 'Manual operator deployment',
        assignedAtTick: 3,
      },
      manualOverride: true,
    }),
    makeAgent({ id: 'ENG-3', assignedTarget: null }),
  ];

  const ex = buildAllocationExplanations(agents, priorityTargets);
  assert.equal(ex.length, 2, 'Unassigned agent must be excluded');
  assert.equal(ex[0].agentId, 'ENG-1', 'Sorted descending by priorityScore');
  assert.equal(ex[0].mode, 'autonomous_hungarian');
  assert.equal(ex[0].assetThreatBonus, 22);
  assert.equal(ex[0].distanceToFireM, 200);
  assert.equal(ex[0].reassignmentCount, 1);
  assert.deepEqual(ex[0].previousTarget, { x: 18, y: 18 });

  assert.equal(ex[1].agentId, 'ENG-2');
  assert.equal(ex[1].mode, 'manual_override');
  assert.equal(ex[1].assetThreatBonus, null, 'Missing matching priorityTarget must yield null, never fabricate');
  assert.equal(ex[1].distanceToFireM, null);
});

runTest('computeWorkloadDistribution computes consistent shares and handles zero-consumption fleets', () => {
  const zeroFleet = computeWorkloadDistribution([makeAgent({ id: 'A' }), makeAgent({ id: 'B' })]);
  assert.equal(zeroFleet[0].shareOfWaterPct, 0);
  assert.equal(zeroFleet[0].shareOfSuppressionsPct, 0);

  const active = computeWorkloadDistribution([
    makeAgent({ id: 'A', totalResourcesConsumed: 75, totalResourcesRefilled: 50, suppressionsCount: 3, totalDistanceCells: 12 }),
    makeAgent({ id: 'B', totalResourcesConsumed: 25, totalResourcesRefilled: 0, suppressionsCount: 1, totalDistanceCells: 8 }),
  ]);
  assert.equal(active[0].shareOfWaterPct, 75);
  assert.equal(active[1].shareOfWaterPct, 25);
  assert.equal(active[0].shareOfSuppressionsPct, 75);
  assert.equal(active[1].shareOfSuppressionsPct, 25);
  assert.equal(active[0].distanceKm, 1.2);
  assert.equal(active[0].waterRefilled, 50);
});

runTest('classifyMultiSeedOutcome separates significant favored, significant trade-off, descriptive, and insufficient data', () => {
  assert.equal(classifyMultiSeedOutcome(makeMetricSummary(8.5, 0.0002, 30)).evidenceClass, 'sig_opt_favored');
  assert.equal(classifyMultiSeedOutcome(makeMetricSummary(-4.2, 0.01, 30)).evidenceClass, 'sig_base_favored');
  assert.equal(classifyMultiSeedOutcome(makeMetricSummary(1.5, 0.24, 30)).evidenceClass, 'descriptive_only');
  assert.equal(classifyMultiSeedOutcome(makeMetricSummary(5.0, null, 1)).evidenceClass, 'insufficient_data');
});

runTest('performance: perimeter + threatened assets + cluster offsets + workload on 64x64 grid & 20 agents < 50ms', () => {
  const sim = createInitialSimulationState({ presetId: 'mesa_canyon', seed: 123 });
  const baseFleet = createDefaultFleet('mesa_canyon', sim.grid);
  const fleet20: FirefightingAgent[] = Array.from({ length: 20 }, (_, i) => ({
    ...baseFleet[i % baseFleet.length],
    id: `UNIT-${i + 1}`,
    position: { x: 10 + (i % 5), y: 10 + Math.floor(i / 10) },
  }));

  const t0 = performance.now();
  const perim = computeActiveFirePerimeter(sim.grid);
  const assets = computeThreatenedAssetsIntelligence(sim.grid);
  const offsets = buildAgentClusterOffsets(fleet20);
  const workload = computeWorkloadDistribution(fleet20);
  const dt = performance.now() - t0;

  assert.ok(perim.cells.length > 0);
  assert.equal(assets.length, 7);
  assert.equal(offsets.size, 20);
  assert.equal(workload.length, 20);
  assert.ok(dt < 50, `Expected <50ms, got ${dt.toFixed(2)}ms`);
  console.log(`  (64x64 + 20 agents computed in ${dt.toFixed(2)} ms)`);
});

console.log(`\nAll ${passed} F4 operational intelligence tests passed.`);
