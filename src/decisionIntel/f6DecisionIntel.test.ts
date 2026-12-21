import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import type { FirefightingAgent, PriorityTarget } from '../agents/types.ts';
import { createDefaultFleet } from '../agents/fleetModel.ts';
import type { MultiSeedExperimentRecord } from '../optimization/types.ts';
import type { GridPredictionSummary } from '../predictive/types.ts';
import type { StressTestBatchRecord } from '../stressTesting/types.ts';
import type { SimulationMetrics } from '../types/fireline.ts';
import type { ThreatenedAssetIntel } from '../visualization/operationalIntelligence.ts';
import {
  analyzeStrategyEvidence,
  buildDecisionIntelligenceReport,
  buildExplainableAllocations,
  buildExplainableRiskSummary,
  generateOperationalRecommendations,
} from './engine.ts';
import {
  serializeDecisionReportToCsv,
  serializeDecisionReportToJson,
} from './exportUtils.ts';
import type { OperationalRecommendation } from './types.ts';

const REPO_ROOT = process.cwd();
const EXP_STORE_PATH = path.join(REPO_ROOT, '.data', 'experiments-store.json');
const STRESS_STORE_PATH = path.join(REPO_ROOT, '.data', 'stress-tests-store.json');

function loadRealStores(): {
  multiSeedExperiments: MultiSeedExperimentRecord[];
  stressBatches: StressTestBatchRecord[];
} {
  const expRaw = JSON.parse(fs.readFileSync(EXP_STORE_PATH, 'utf8'));
  const stressRaw = JSON.parse(fs.readFileSync(STRESS_STORE_PATH, 'utf8'));
  return {
    multiSeedExperiments: expRaw.multiSeedExperiments ?? [],
    stressBatches: stressRaw.batches ?? [],
  };
}

function makeMetrics(overrides: Partial<SimulationMetrics> = {}): SimulationMetrics {
  return {
    tick: 12,
    elapsedMinutes: 120,
    unburnedCells: 3980,
    burningCells: 35,
    burnedCells: 60,
    firebreakCells: 10,
    waterCells: 11,
    burnedAreaHa: 60,
    totalAffectedHa: 95,
    burnedAreaKm2: 0.6,
    activePerimeterCells: 18,
    spreadRateHaPerHr: 24,
    containmentEstimatePct: 22,
    meanIgnitionRisk: 42,
    highRiskCellsCount: 420,
    maxRiskCell: { x: 20, y: 20, risk: 94 },
    ...overrides,
  };
}

function makePredictionSummary(
  overrides: Partial<GridPredictionSummary> = {}
): GridPredictionSummary {
  return {
    modelOrigin: 'heuristic_baseline',
    modelName: 'Heuristic Baseline Risk Predictor',
    modelId: null,
    trainedAt: null,
    riskClassGrid: new Uint8Array(4096),
    riskScoreGrid: new Float32Array(4096),
    classCounts: { LOW: 1800, MODERATE: 1200, HIGH: 700, CRITICAL: 396 },
    classPercentages: { LOW: 43.9, MODERATE: 29.3, HIGH: 17.1, CRITICAL: 9.7 },
    topContributingFactors: [
      { feature: 'vegetationDensity', label: 'Fuel Density', importancePct: 28 },
      { feature: 'windSpeedKmh', label: 'Wind Speed', importancePct: 22 },
      { feature: 'vegetationMoisturePct', label: 'Fuel Moisture', importancePct: 18 },
    ],
    highestRiskRegions: [],
    vulnerableZones: [],
    ...overrides,
  };
}

function makeThreatenedAsset(
  overrides: Partial<ThreatenedAssetIntel> = {}
): ThreatenedAssetIntel {
  return {
    asset: {
      id: 'asset-eco-1',
      name: 'Cedar Reserve',
      assetType: 'Ecological Reserve',
      category: 'ecological',
      gridCell: { x: 24, y: 20 },
    },
    category: 'ecological',
    distanceToFireM: 300,
    nearestFireCell: { x: 21, y: 20 },
    envelopeBand: 1,
    predictedRiskScore: 78,
    threatLevel: 'critical',
    dataOrigin: 'synthetic_preset_asset',
    isRealWorldCoordinate: false,
    ...overrides,
  };
}

function assertAllSevenRecommendationFields(rec: OperationalRecommendation): void {
  assert.ok(rec.recommendation.trim().length > 0, `${rec.id}: recommendation empty`);
  assert.ok(rec.supportingEvidence.trim().length > 0, `${rec.id}: supportingEvidence empty`);
  assert.ok(Array.isArray(rec.relevantMetrics) && rec.relevantMetrics.length > 0, `${rec.id}: relevantMetrics empty`);
  assert.ok(rec.expectedBenefitOrTradeoff.trim().length > 0, `${rec.id}: expectedBenefitOrTradeoff empty`);
  assert.ok(
    ['high', 'moderate', 'low', 'insufficient'].includes(rec.confidence),
    `${rec.id}: invalid confidence ${rec.confidence}`
  );
  assert.ok(
    [
      'observed_simulation',
      'derived_metric',
      'synthetic_benchmark',
      'heuristic_recommendation',
      'insufficient_evidence',
    ].includes(rec.provenance),
    `${rec.id}: invalid provenance ${rec.provenance}`
  );
  assert.ok(
    Array.isArray(rec.invalidationConditions) && rec.invalidationConditions.length > 0,
    `${rec.id}: invalidationConditions empty`
  );
  assert.ok(Array.isArray(rec.evidenceLinks) && rec.evidenceLinks.length > 0, `${rec.id}: evidenceLinks empty`);
}

let passed = 0;
let failed = 0;

function runTest(name: string, fn: () => void): void {
  try {
    fn();
    passed++;
    console.log(`PASS: ${name}`);
  } catch (err) {
    failed++;
    console.error(`FAIL: ${name}`);
    console.error(err);
  }
}

const realStores = loadRealStores();

// 1. Evidence retrieval from real persisted F1/F2 & F5 stores + empty-store handling
runTest('1. Persisted evidence retrieval and empty-store handling', () => {
  assert.equal(realStores.multiSeedExperiments.length, 3, 'Expected 3 persisted F1/F2 30-seed benchmarks');
  assert.equal(realStores.stressBatches.length, 4, 'Expected 4 persisted F5 stress suites');

  const analysisReal = analyzeStrategyEvidence(
    realStores.multiSeedExperiments,
    realStores.stressBatches
  );
  assert.equal(analysisReal.hasSufficientEvidence, true);
  assert.equal(analysisReal.totalMultiSeedBatches, 3);
  assert.ok(analysisReal.totalStressScenarios >= 20, 'Expected >=20 stress scenarios');
  assert.equal(
    analysisReal.findings.length,
    analysisReal.totalMultiSeedBatches + analysisReal.totalStressScenarios
  );

  const analysisEmpty = analyzeStrategyEvidence([], []);
  assert.equal(analysisEmpty.hasSufficientEvidence, false);
  assert.equal(analysisEmpty.findings.length, 0);
  assert.equal(analysisEmpty.keyPatterns.length, 1);
  assert.equal(analysisEmpty.keyPatterns[0].code, 'insufficient_benchmark_data');
  assert.equal(analysisEmpty.keyPatterns[0].provenance, 'insufficient_evidence');
});

// 2. Baseline vs optimised comparison & cross-benchmark patterns
runTest('2. Baseline vs optimised comparison classifications and key patterns', () => {
  const analysis = analyzeStrategyEvidence(
    realStores.multiSeedExperiments,
    realStores.stressBatches
  );

  // Every finding must have a valid classification and synthetic_benchmark provenance
  for (const f of analysis.findings) {
    assert.ok(
      [
        'optimized_better',
        'baseline_better',
        'negligible_or_tied',
        'mixed_tradeoffs',
        'insufficient_data',
      ].includes(f.classification),
      `Unexpected classification for ${f.id}: ${f.classification}`
    );
    assert.equal(f.provenance, 'synthetic_benchmark');
  }

  // Counts sum accurately
  const sumCounts =
    analysis.optimizedAdvantageCount +
    analysis.baselineAdvantageCount +
    analysis.negligibleCount +
    analysis.mixedCount +
    analysis.findings.filter((f) => f.classification === 'insufficient_data').length;
  assert.equal(sumCounts, analysis.findings.length);

  // Key patterns grounded in real stress suites
  const patternCodes = new Set(analysis.keyPatterns.map((p) => p.code));
  assert.ok(patternCodes.has('fleet_scarcity_convergence'), 'Expected fleet_scarcity_convergence pattern');
  assert.ok(patternCodes.has('aerial_capacity_effect'), 'Expected aerial_capacity_effect pattern');
  assert.ok(patternCodes.has('ecological_settlement_outcome'), 'Expected ecological_settlement_outcome pattern');

  // Verify synthetic classification handles baseline_better and negligible_or_tied accurately
  const fakeBatch = structuredClone(realStores.multiSeedExperiments[0]);
  fakeBatch.id = 'MS-SYN-BASE-WIN';
  const burn = fakeBatch.metricSummaries.find((m) => m.key === 'totalBurnedAreaHa')!;
  burn.medianDiff = -12.5;
  burn.meanDiff = -11.0;
  burn.wilcoxonTest.pValue = 0.001;
  const tiedBatch = structuredClone(realStores.multiSeedExperiments[0]);
  tiedBatch.id = 'MS-SYN-TIED';
  const burnTied = tiedBatch.metricSummaries.find((m) => m.key === 'totalBurnedAreaHa')!;
  burnTied.medianDiff = 0.1;
  burnTied.meanDiff = 0.1;
  burnTied.wilcoxonTest.pValue = 0.85;
  tiedBatch.containmentContingency.baselineContainedCount = 10;
  tiedBatch.containmentContingency.optimizedContainedCount = 10;

  const synAnalysis = analyzeStrategyEvidence([fakeBatch, tiedBatch], []);
  assert.equal(
    synAnalysis.findings.find((f) => f.sourceId === 'MS-SYN-BASE-WIN')?.classification,
    'baseline_better'
  );
  assert.equal(
    synAnalysis.findings.find((f) => f.sourceId === 'MS-SYN-TIED')?.classification,
    'negligible_or_tied'
  );
});

// 3. Resource scarcity recommendation
runTest('3. Resource scarcity recommendation triggers with critical severity and all 7 fields', () => {
  const fleet = createDefaultFleet('cedar_ridge').filter(
    (a) => a.type === 'engine'
  ).slice(0, 1);
  fleet[0].remainingResources = 20;
  fleet[0].waterCapacity = 100;

  const strategyAnalysis = analyzeStrategyEvidence(
    realStores.multiSeedExperiments,
    realStores.stressBatches
  );
  const riskExplanation = buildExplainableRiskSummary(makePredictionSummary(), realStores.stressBatches);

  const recs = generateOperationalRecommendations({
    metrics: makeMetrics({ burningCells: 45 }),
    agents: fleet,
    threatenedAssets: [],
    strategyAnalysis,
    riskExplanation,
    unattendedThreats: 22,
    reassignmentThresholdPct: 20,
    stressBatches: realStores.stressBatches,
  });

  const scarce = recs.find((r) => r.id === 'rec-fleet-scarcity');
  assert.ok(scarce, 'Expected rec-fleet-scarcity');
  assert.equal(scarce.severity, 'critical');
  assert.equal(scarce.confidence, 'high');
  assert.equal(scarce.provenance, 'synthetic_benchmark');
  assertAllSevenRecommendationFields(scarce);
  assert.ok(
    scarce.evidenceLinks.some((l) => l.sourceId === 'fleet_severe_scarcity'),
    'Expected evidence link to fleet_severe_scarcity'
  );
});

// 4. Reassignment churn warning (live + persisted)
runTest('4. Reassignment churn warning triggers from live churn and persisted F5 evidence', () => {
  const fleet = createDefaultFleet('cedar_ridge');
  fleet[0].status = 'en_route';
  fleet[0].assignedTarget = {
    x: 20,
    y: 22,
    priorityScore: 84,
    riskClass: 'CRITICAL',
    reason: 'Head flank protection',
    assignedAtTick: 8,
    initialDispatchTick: 3,
    reassignmentCount: 3,
    previousTarget: { x: 18, y: 20 },
  };

  // Live-only (no stress evidence) -> low confidence, heuristic provenance
  const emptyStrategy = analyzeStrategyEvidence([], []);
  const risk = buildExplainableRiskSummary(makePredictionSummary(), []);
  const recsLiveOnly = generateOperationalRecommendations({
    metrics: makeMetrics(),
    agents: fleet,
    threatenedAssets: [],
    strategyAnalysis: emptyStrategy,
    riskExplanation: risk,
    unattendedThreats: 5,
    reassignmentThresholdPct: 20,
    stressBatches: [],
  });
  const liveChurn = recsLiveOnly.find((r) => r.id === 'rec-reassignment-churn');
  assert.ok(liveChurn, 'Expected live reassignment churn warning');
  assert.equal(liveChurn.severity, 'warning');
  assert.equal(liveChurn.confidence, 'low');
  assert.equal(liveChurn.provenance, 'heuristic_recommendation');
  assertAllSevenRecommendationFields(liveChurn);

  // Persisted + live churn synthetic verification
  const realStrategy = analyzeStrategyEvidence(
    realStores.multiSeedExperiments,
    realStores.stressBatches
  );
  const churnPattern = realStrategy.keyPatterns.find((p) => p.code === 'reassignment_churn_link');
  const recsWithStore = generateOperationalRecommendations({
    metrics: makeMetrics(),
    agents: fleet,
    threatenedAssets: [],
    strategyAnalysis: realStrategy,
    riskExplanation: buildExplainableRiskSummary(makePredictionSummary(), realStores.stressBatches),
    unattendedThreats: 5,
    reassignmentThresholdPct: 20,
    stressBatches: realStores.stressBatches,
  });
  const storeChurn = recsWithStore.find((r) => r.id === 'rec-reassignment-churn');
  assert.ok(storeChurn);
  assert.equal(storeChurn.confidence, churnPattern ? 'high' : 'low');
  assertAllSevenRecommendationFields(storeChurn);
});

// 5. Unreachable-target / aerial reachability warning
runTest('5. Aerial reachability recommendation cites persisted fleet/barrier evidence', () => {
  const groundOnly = createDefaultFleet('cedar_ridge').filter(
    (a) => a.type === 'engine' || a.type === 'hotshot_crew'
  );
  const strategy = analyzeStrategyEvidence(
    realStores.multiSeedExperiments,
    realStores.stressBatches
  );
  const risk = buildExplainableRiskSummary(makePredictionSummary(), realStores.stressBatches);
  const recs = generateOperationalRecommendations({
    metrics: makeMetrics(),
    agents: groundOnly,
    threatenedAssets: [],
    strategyAnalysis: strategy,
    riskExplanation: risk,
    unattendedThreats: 10,
    reassignmentThresholdPct: 20,
    stressBatches: realStores.stressBatches,
  });
  const aerial = recs.find((r) => r.id === 'rec-aerial-reachability');
  assert.ok(aerial, 'Expected rec-aerial-reachability');
  assertAllSevenRecommendationFields(aerial);
  assert.equal(aerial.provenance, 'synthetic_benchmark');
  assert.ok(
    aerial.evidenceLinks.some((l) => l.sourceId === 'fleet_aerial_heavy' || l.sourceId === 'live-map')
  );
});

// 6. Ecological & settlement threat prioritisation recommendation
runTest('6. Ecological and settlement asset protection recommendation', () => {
  const fleet = createDefaultFleet('cedar_ridge');
  const ecoAsset = makeThreatenedAsset({ threatLevel: 'critical', distanceToFireM: 200 });
  const strategy = analyzeStrategyEvidence([], []);
  const risk = buildExplainableRiskSummary(makePredictionSummary(), []);

  const recs = generateOperationalRecommendations({
    metrics: makeMetrics(),
    agents: fleet,
    threatenedAssets: [ecoAsset],
    strategyAnalysis: strategy,
    riskExplanation: risk,
    unattendedThreats: 4,
    reassignmentThresholdPct: 20,
    stressBatches: [],
  });
  const assetRec = recs.find((r) => r.id === 'rec-asset-priority');
  assert.ok(assetRec, 'Expected rec-asset-priority');
  assert.equal(assetRec.severity, 'critical');
  assert.equal(assetRec.provenance, 'observed_simulation');
  assert.equal(assetRec.confidence, 'moderate');
  assertAllSevenRecommendationFields(assetRec);
  assert.ok(assetRec.supportingEvidence.includes('Cedar Reserve'));
});

// 7. Risk saturation detection (live + persisted)
runTest('7. Risk saturation detection works for live >=50% and persisted extreme stress run', () => {
  const saturatedPred = makePredictionSummary({
    classCounts: { LOW: 500, MODERATE: 500, HIGH: 1500, CRITICAL: 1596 },
    classPercentages: { LOW: 12.2, MODERATE: 12.2, HIGH: 36.6, CRITICAL: 39.0 },
  });
  const liveSat = buildExplainableRiskSummary(saturatedPred, []);
  assert.equal(liveSat.saturationWarningActive, true);
  assert.equal(liveSat.isUncalibrated, true);
  assert.ok(liveSat.saturationWarningMessage?.includes('75.6%'));
  assert.equal(liveSat.stressSaturationEvidenceId, null);

  const nonSatLive = makePredictionSummary({
    classPercentages: { LOW: 60, MODERATE: 25, HIGH: 10, CRITICAL: 5 },
  });
  const archiveSat = buildExplainableRiskSummary(nonSatLive, realStores.stressBatches);
  assert.equal(archiveSat.saturationWarningActive, true);
  assert.ok(archiveSat.stressSaturationEvidenceId, 'Expected stress saturation evidence ID from real F5 store');
});

// 8. Missing-data / insufficient-evidence handling
runTest('8. Missing prediction summary and empty benchmarks never fabricate evidence', () => {
  const riskNull = buildExplainableRiskSummary(null, []);
  assert.equal(riskNull.provenance, 'insufficient_evidence');
  assert.equal(riskNull.topFactors.length, 0);
  assert.equal(riskNull.classificationThresholds.length, 0);
  assert.equal(riskNull.saturationWarningActive, false);

  const report = buildDecisionIntelligenceReport({
    presetId: 'cedar_ridge',
    seed: 42,
    metrics: makeMetrics({ burningCells: 0 }),
    agents: createDefaultFleet('cedar_ridge'),
    priorityTargets: [],
    threatenedAssets: [],
    predictionSummary: null,
    unattendedThreats: 0,
    duplicateAssignments: 0,
    averageResponseTimeMin: 0,
    reassignmentThresholdPct: 20,
    multiSeedBatches: [],
    stressBatches: [],
    generatedAtIso: '2026-12-21T12:00:00.000Z',
  });

  assert.equal(report.evidenceInventory.hasPersistedBenchmarks, false);
  const gap = report.recommendations.find((r) => r.id === 'rec-evidence-gap');
  assert.ok(gap, 'Expected rec-evidence-gap');
  assert.equal(gap.confidence, 'insufficient');
  assert.equal(gap.provenance, 'insufficient_evidence');
  assertAllSevenRecommendationFields(gap);
});

// 9. Recorded vs reconstructed vs notRecordedDisclosure separation
runTest('9. Explainable allocation separates recorded inputs, reconstructed context, and legacy omissions', () => {
  const fleet = createDefaultFleet('cedar_ridge');
  // Modern unit with initialDispatchTick
  fleet[0].status = 'en_route';
  fleet[0].path = [{ x: 18, y: 18 }, { x: 19, y: 19 }, { x: 20, y: 20 }];
  fleet[0].assignedTarget = {
    x: 20,
    y: 20,
    priorityScore: 88,
    riskClass: 'CRITICAL',
    reason: 'Direct head attack',
    assignedAtTick: 6,
    initialDispatchTick: 2,
    reassignmentCount: 1,
    previousTarget: { x: 17, y: 17 },
  };
  // Legacy unit omitting initialDispatchTick
  const legacyUnit: FirefightingAgent = {
    ...fleet[1],
    status: 'en_route',
    path: [{ x: 22, y: 22 }],
    assignedTarget: {
      x: 22,
      y: 22,
      priorityScore: 72,
      riskClass: 'HIGH',
      reason: 'Legacy dispatch',
      assignedAtTick: 5,
    },
  };
  fleet[1] = legacyUnit;

  const targets: PriorityTarget[] = [
    {
      x: 20,
      y: 20,
      priorityScore: 88,
      riskClass: 'CRITICAL',
      isBurning: true,
      distanceToFireM: 0,
      assetThreatBonus: 25,
      reason: 'Direct head attack',
      assignedAgentId: fleet[0].id,
    },
    {
      x: 30,
      y: 30,
      priorityScore: 65,
      riskClass: 'HIGH',
      isBurning: true,
      distanceToFireM: 0,
      assetThreatBonus: 0,
      reason: 'Unassigned flank',
      assignedAgentId: null,
    },
  ];

  const explanations = buildExplainableAllocations(fleet, targets, [makeThreatenedAsset()]);
  assert.equal(explanations.length, 2);
  // Sorted descending by priority score
  assert.equal(explanations[0].agentId, fleet[0].id);
  assert.equal(explanations[0].recordedDecisionInputs.initialDispatchTick, 2);
  assert.equal(explanations[0].reconstructedContext.competingUnassignedTargets, 1);
  assert.equal(explanations[0].reconstructedContext.matchedPriorityAssetBonus, 25);
  assert.equal(explanations[0].reconstructedContext.nearestAssetName, 'Cedar Reserve');
  assert.ok(
    explanations[0].notRecordedDisclosure.some((d) => d.includes('cost matrix')),
    'Expected disclosure of missing Hungarian cost matrix'
  );
  assert.ok(
    !explanations[0].notRecordedDisclosure.some((d) => d.includes('initialDispatchTick')),
    'Modern unit should not trigger legacy initialDispatchTick omission'
  );

  // Legacy unit check
  assert.equal(explanations[1].agentId, legacyUnit.id);
  assert.equal(explanations[1].recordedDecisionInputs.initialDispatchTick, null);
  assert.ok(
    explanations[1].notRecordedDisclosure.some((d) => d.includes('initialDispatchTick')),
    'Legacy unit must explicitly disclose omitted initialDispatchTick'
  );
});

// 10. Deterministic recommendation generation
runTest('10. Report generation is byte-identical across repeated calls with identical inputs', () => {
  const fleet = createDefaultFleet('cedar_ridge');
  const pred = makePredictionSummary();
  const assets = [makeThreatenedAsset()];
  const input = {
    presetId: 'cedar_ridge' as const,
    seed: 104729,
    metrics: makeMetrics(),
    agents: fleet,
    priorityTargets: [],
    threatenedAssets: assets,
    predictionSummary: pred,
    unattendedThreats: 8,
    duplicateAssignments: 1,
    averageResponseTimeMin: 30,
    reassignmentThresholdPct: 20,
    multiSeedBatches: realStores.multiSeedExperiments,
    stressBatches: realStores.stressBatches,
    generatedAtIso: '2026-12-21T12:00:00.000Z',
  };

  const r1 = buildDecisionIntelligenceReport(input);
  const r2 = buildDecisionIntelligenceReport(input);
  assert.equal(JSON.stringify(r1), JSON.stringify(r2));
  for (const rec of r1.recommendations) {
    assertAllSevenRecommendationFields(rec);
  }
});

// 11. Export correctness (JSON schema + CSV formula injection neutralization)
runTest('11. JSON and CSV exports preserve provenance/IDs and neutralize formula injection', () => {
  const evilAsset = makeThreatenedAsset({
    asset: {
      id: 'asset-evil',
      name: '=SUM(A1:A10)',
      assetType: 'Settlement',
      category: 'settlement',
      gridCell: { x: 24, y: 20 },
    },
  });
  const report = buildDecisionIntelligenceReport({
    presetId: 'cedar_ridge',
    seed: 104729,
    metrics: makeMetrics(),
    agents: createDefaultFleet('cedar_ridge'),
    priorityTargets: [],
    threatenedAssets: [evilAsset],
    predictionSummary: makePredictionSummary(),
    unattendedThreats: 8,
    duplicateAssignments: 1,
    averageResponseTimeMin: 30,
    reassignmentThresholdPct: 20,
    multiSeedBatches: realStores.multiSeedExperiments,
    stressBatches: realStores.stressBatches,
    generatedAtIso: '2026-12-21T12:00:00.000Z',
  });

  const jsonStr = serializeDecisionReportToJson(report);
  const parsed = JSON.parse(jsonStr);
  assert.equal(parsed.schemaVersion, 'the_fireline_f6_decision_intel_v1');
  assert.equal(parsed.exportedAt, '2026-12-21T12:00:00.000Z');
  assert.equal(parsed.evidenceInventory.multiSeedBatchesCount, 3);
  assert.ok(parsed.strategyAnalysis.findings.some((f: { sourceId: string }) => f.sourceId === 'fleet_severe_scarcity'));

  const csvStr = serializeDecisionReportToCsv(report);
  assert.ok(csvStr.includes('META,schema,the_fireline_f6_decision_intel_v1'));
  assert.ok(csvStr.includes('META,data_origin,synthetic_simulation_and_benchmarks'));
  assert.ok(csvStr.includes('MSEXP-MXXA4J4Z-28T5-30-1'), 'CSV must preserve real benchmark ID');
  assert.ok(csvStr.includes('fleet_severe_scarcity'), 'CSV must preserve stress scenario ID');

  // Direct formula-injection test on a recommendation text starting with '='
  const injectedReport = structuredClone(report);
  injectedReport.recommendations[0].recommendation = '=CMD|"/C calc"!A0';
  const injectedCsv = serializeDecisionReportToCsv(injectedReport);
  assert.ok(
    injectedCsv.includes(`"'=CMD`),
    'CSV must neutralize leading "=" formula injection'
  );
  assert.ok(!injectedCsv.includes(',=CMD'), 'Unescaped formula cell must not appear in CSV');
});

console.log(`\nStage F6 Tests Complete: ${passed} passed, ${failed} failed.`);
if (failed > 0) {
  process.exit(1);
}
