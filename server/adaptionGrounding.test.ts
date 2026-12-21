import assert from 'assert';
import { DEFAULT_COORDINATION_CONFIG, computeCoordinationMetrics } from '../src/agents/agentEngine.ts';
import { DEFAULT_ENV_PARAMS } from '../src/engine/envParams.ts';
import {
  computeIgnitionRiskField,
  computeSectorRiskSummaries,
  computeSimulationMetrics,
  generateTerrainGrid,
} from '../src/engine/simulationEngine.ts';
import { buildAdaptionContextPayload } from '../src/lib/adaptionContext.ts';
import { extractGridFeatures } from '../src/predictive/featureEngineering.ts';
import { parseRawDataset, preprocessDataset } from '../src/predictive/preprocessing.ts';
import { trainRandomForestModel } from '../src/predictive/randomForest.ts';
import { predictGridRisk } from '../src/predictive/riskPredictor.ts';
import type { AdaptionAnalysisSections, AdaptionWildfireContext } from '../src/types/adaption.ts';
import {
  buildDeterministicFallbackSections,
  buildResponsesInput,
  buildResponsesInstructions,
  executeAdaptionAnalysis,
  validateAdaptionGrounding,
} from './adaptionClient.ts';

function buildFixtureBase() {
  const grid = generateTerrainGrid('cedar_ridge');
  const params = { ...DEFAULT_ENV_PARAMS };
  const risk = computeIgnitionRiskField(grid, params);
  const sectors = computeSectorRiskSummaries(grid, risk);
  const metrics = computeSimulationMetrics(grid, params, 6, 4, risk);
  const agentState = {
    agents: [],
    priorityTargets: [
      {
        x: 34,
        y: 30,
        priorityScore: 84,
        riskClass: 'HIGH' as const,
        isBurning: false,
        distanceToFireM: 220,
        assetThreatBonus: 12,
        reason: 'Downwind flank',
        assignedAgentId: null,
      },
    ],
    recentEvents: [],
    metrics: computeCoordinationMetrics([], []),
    config: { ...DEFAULT_COORDINATION_CONFIG },
  };
  return { grid, params, sectors, metrics, agentState };
}

function buildTrainedSyntheticModel() {
  // Synthetic 24-row CSV fixture for unit-testing RF metadata serialization (not real-world validation)
  const header =
    'x,y,temperatureC,humidityPct,windSpeedKmh,windDirectionAlignment,vegetationDensity,vegetationMoisturePct,elevationM,slopeDeg,distanceToFireM,neighborBurningCount,historicalFireOccurrence,risk_class';
  const classes = ['LOW', 'MODERATE', 'HIGH', 'CRITICAL'] as const;
  const rows: string[] = [header];
  for (let i = 0; i < 24; i++) {
    const cls = classes[i % 4];
    const band = i % 4;
    rows.push(
      `${10 + i},${12 + (i % 10)},${18 + band * 7 + (i % 3)},${70 - band * 17},${8 + band * 11},${(-0.6 + band * 0.5).toFixed(2)},${(0.3 + band * 0.25).toFixed(2)},${48 - band * 11},${300 + band * 180 + i * 5},${4 + band * 6},${2400 - band * 700 - i * 10},${band},${(0.05 + band * 0.22).toFixed(2)},${cls}`
    );
  }
  const rawRows = parseRawDataset(rows.join('\n'), 'csv');
  const preprocessed = preprocessDataset({
    rawRows,
    sourceName: 'synthetic_test_fixture.csv',
    format: 'csv',
    missingValueStrategy: 'impute_median',
    dataClassification: 'synthetic_template_demo',
  });
  const model = trainRandomForestModel({
    records: preprocessed.records,
    datasetSourceName: preprocessed.report.sourceName,
    datasetClassification: preprocessed.report.dataClassification,
    config: { numTrees: 10, maxDepth: 5, seed: 202612 },
  });
  return { model, report: preprocessed.report };
}

function buildCleanSections(context: AdaptionWildfireContext): AdaptionAnalysisSections {
  const { burningCells, burnedCells, totalAffectedHa } = context.simulation.metrics;
  const isRf = context.predictive.modelSource === 'trained_random_forest';
  return {
    wildfireSituationAnalysis: `At step ${context.simulation.tick}, there are ${burningCells} currently burning cell(s), ${burnedCells} already burned cell(s), and ${totalAffectedHa} total affected ha. Geometric perimeter protection estimate is ${context.simulation.metrics.containmentEstimatePct}%, which is not an operational containment forecast; no projected spread envelopes are attached.`,
    highRiskRegionExplanations: [
      isRf
        ? `Trained Random Forest uses Forest-Averaged Leaf Class Proportions (uncalibrated model outputs, not real-world wildfire probabilities) with argMax4 class selection and 0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL scoring; heuristic 32/52/72 thresholds do not apply. Factors use in-sample training Gini MDI.`
        : `Heuristic baseline (not a trained Random Forest or trained ML model; no accuracy or F1 metrics exist) uses static baseline weights with thresholds MODERATE >= 32, HIGH >= 52, CRITICAL >= 72 on an uncalibrated 0-100 scale, separate from the 0-99 CA Simulation Ignition-Risk Index.`,
    ],
    infrastructureThreats: [
      `Monitored assets are scored on the uncalibrated 0-100 predictive model risk score scale, not calibrated ignition probabilities.`,
    ],
    resourceDeploymentAssessment: [
      `${context.multiAgent.totalUnits} configured firefighting unit(s): 0 idle unit(s), ${context.multiAgent.remainingResourcePct}% total water capacity remaining, ${context.multiAgent.totalResourceConsumption} water units spent.`,
    ],
    alternativeInterventionRecommendations: [
      `Position indirect containment lines downwind toward SE; cannot project future burned hectares because projected spread is not attached.`,
    ],
    baselineVsOptimizedExplanation:
      'No controlled Baseline vs. Optimised experiment is attached; no performance comparison or superiority claim can be made.',
    uncertaintyAndLimits:
      'All spatial terrain and environmental inputs are synthetic/procedurally generated for demonstration and are not live satellite or weather-station observations; missing historical fire data defaults to 0 and must not be interpreted as verified zero-fire history.',
  };
}

async function runTests() {
  const { grid, params, sectors, metrics, agentState } = buildFixtureBase();

  // 1. Heuristic baseline payload + prompt + input + fallback
  const { vectors: heuristicVectors } = extractGridFeatures(grid, params, null);
  const heuristicSummary = predictGridRisk(grid, heuristicVectors, null);
  const heuristicContext = buildAdaptionContextPayload({
    focusTopic: 'Heuristic test',
    presetId: grid.presetId,
    seed: grid.seed,
    params,
    metrics,
    sectors,
    predictionSummary: heuristicSummary,
    trainedModel: null,
    datasetReport: null,
    agentState,
    latestExperiment: null,
    grid,
    historicalGrid: null,
  });

  assert.strictEqual(heuristicContext.predictive.modelSource, 'heuristic_baseline');
  assert.strictEqual(heuristicContext.predictive.factorMethodology, 'heuristic_weights');
  assert.strictEqual(heuristicContext.predictive.trainCount, undefined);
  assert.strictEqual(heuristicContext.predictive.testCount, undefined);
  assert.strictEqual(heuristicContext.predictive.datasetClassification, undefined);
  assert.strictEqual(heuristicContext.environmentalProvenance?.externalObservationsIntegrated, false);
  assert.strictEqual(heuristicContext.environmentalProvenance?.historicalFireData.present, false);

  const instructions = buildResponsesInstructions();
  assert.ok(!/predictive probabilities/i.test(instructions), 'Must not refer to predictive probabilities');
  assert.ok(instructions.includes('Forest-Averaged Leaf Class Proportions'));
  assert.ok(instructions.includes('argMax4'));
  assert.ok(instructions.includes('0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL'));
  assert.ok(instructions.includes('CA Simulation Ignition-Risk Index'));
  assert.ok(instructions.includes('Suppression Target Priority'));
  assert.ok(instructions.includes('Geometric Perimeter Protection Estimate'));
  assert.ok(instructions.includes('NEVER apply heuristic thresholds of 32, 52, or 72 to trained RF predictions'));

  const heuristicInput = buildResponsesInput(heuristicContext);
  assert.ok(heuristicInput.includes('thresholds MODERATE >= 32, HIGH >= 52, CRITICAL >= 72 apply ONLY to heuristic_baseline'));
  assert.ok(heuristicInput.includes('heuristic_weights'));
  assert.ok(heuristicInput.includes('externalObservationsIntegrated=false'));
  assert.ok(heuristicInput.includes('present=false'));

  const heuristicFallback = buildDeterministicFallbackSections(heuristicContext, 'test fallback');
  assert.ok(heuristicFallback.highRiskRegionExplanations.some((s) => s.includes('Static heuristic baseline weights')));
  assert.ok(heuristicFallback.highRiskRegionExplanations.some((s) => s.includes('MODERATE ≥ 32, HIGH ≥ 52, CRITICAL ≥ 72')));

  // 2. Trained RF payload + metadata + input + fallback (confirming no 32/52/72 applied to RF)
  const { model: trainedModel, report: datasetReport } = buildTrainedSyntheticModel();
  const rfSummary = predictGridRisk(grid, heuristicVectors, trainedModel);
  const rfContext = buildAdaptionContextPayload({
    focusTopic: 'Trained RF test',
    presetId: grid.presetId,
    seed: grid.seed,
    params,
    metrics,
    sectors,
    predictionSummary: rfSummary,
    trainedModel,
    datasetReport,
    agentState,
    latestExperiment: null,
    grid,
    historicalGrid: null,
  });

  assert.strictEqual(rfContext.predictive.modelSource, 'trained_random_forest');
  assert.strictEqual(rfContext.predictive.factorMethodology, 'rf_mdi_in_sample_gini');
  assert.strictEqual(rfContext.predictive.datasetClassification, 'synthetic_template_demo');
  assert.strictEqual(rfContext.predictive.validationMethod, 'row_level_random_stratified');
  assert.strictEqual(rfContext.predictive.preprocessingScope, 'train_only');
  assert.strictEqual(rfContext.predictive.trainCount, trainedModel.evaluation.trainCount);
  assert.strictEqual(rfContext.predictive.testCount, trainedModel.evaluation.testCount);
  assert.strictEqual(rfContext.predictive.evaluatedClassCount, trainedModel.evaluation.evaluatedClassCount);
  assert.deepStrictEqual(rfContext.predictive.missingTestClasses, trainedModel.evaluation.missingTestClasses);
  assert.ok(Array.isArray(rfContext.predictive.evaluationWarnings));
  assert.ok(rfContext.predictive.evaluationWarnings.some((w) => w.code === 'synthetic_dataset'));

  const rfInput = buildResponsesInput(rfContext);
  assert.ok(rfInput.includes('Forest-Averaged Leaf Class Proportions'));
  assert.ok(rfInput.includes('NEVER apply heuristic thresholds 32/52/72'));
  assert.ok(!rfInput.includes('apply ONLY to heuristic_baseline'));
  assert.ok(rfInput.includes('rf_mdi_in_sample_gini'));
  assert.ok(rfInput.includes(`datasetClassification=${trainedModel.datasetClassification}`));
  assert.ok(rfInput.includes(`held-out test`));
  assert.ok(rfInput.includes('synthetic_dataset'));

  const rfFallback = buildDeterministicFallbackSections(rfContext, 'test fallback');
  assert.ok(rfFallback.highRiskRegionExplanations.some((s) => s.includes('Forest-Averaged Leaf Class Proportions')));
  assert.ok(rfFallback.highRiskRegionExplanations.some((s) => s.includes('heuristic 32/52/72 thresholds do not apply')));
  assert.ok(rfFallback.highRiskRegionExplanations.some((s) => s.includes('In-sample training Gini MDI factors')));
  assert.ok(rfFallback.highRiskRegionExplanations.some((s) => s.includes(`held-out testCount=${trainedModel.evaluation.testCount}`)));
  assert.ok(rfFallback.highRiskRegionExplanations.some((s) => s.includes('classification: synthetic_template_demo')));

  // 3. Secondary route reconstructed-grid provenance
  const reconstructedContext = buildAdaptionContextPayload({
    focusTopic: 'Secondary route test',
    presetId: grid.presetId,
    seed: grid.seed,
    params,
    metrics,
    sectors,
    predictionSummary: rfSummary,
    trainedModel,
    datasetReport,
    agentState,
    latestExperiment: null,
    grid,
    historicalGrid: null,
    gridProvenance: {
      source: 'server_default_seed_reconstruction',
      isExactLiveClientGrid: false,
      note: 'Reconstructed on server with preset default seed.',
    },
  });
  assert.strictEqual(
    reconstructedContext.simulation.gridProvenance?.source,
    'server_default_seed_reconstruction'
  );
  assert.strictEqual(reconstructedContext.simulation.gridProvenance?.isExactLiveClientGrid, false);
  const reconstructedInput = buildResponsesInput(reconstructedContext);
  assert.ok(reconstructedInput.includes('server_default_seed_reconstruction'));
  assert.ok(reconstructedInput.includes('isExactLiveClientGrid=false'));
  const reconstructedFallback = buildDeterministicFallbackSections(reconstructedContext, 'offline');
  assert.ok(reconstructedFallback.uncertaintyAndLimits.includes('server-side default-seed reconstruction'));

  // 4. Grounding validator: legitimate disclaimers must NOT trigger new warning codes
  const cleanHeuristic = validateAdaptionGrounding(buildCleanSections(heuristicContext), heuristicContext);
  assert.strictEqual(cleanHeuristic.warnings.length, 0, `Unexpected warnings: ${JSON.stringify(cleanHeuristic.warnings)}`);
  const cleanRf = validateAdaptionGrounding(buildCleanSections(rfContext), rfContext);
  assert.strictEqual(cleanRf.warnings.length, 0, `Unexpected warnings: ${JSON.stringify(cleanRf.warnings)}`);

  // 5. Trigger all 4 new validation warning codes
  const badModelSections = buildCleanSections(heuristicContext);
  badModelSections.highRiskRegionExplanations = [
    'The trained Random Forest classifier achieves test accuracy 91.2% on this terrain.',
  ];
  const modelWarn = validateAdaptionGrounding(badModelSections, heuristicContext);
  assert.ok(modelWarn.warnings.some((w) => w.code === 'MODEL_PROVENANCE_MISMATCH'));

  const badProbSections = buildCleanSections(rfContext);
  badProbSections.infrastructureThreats = [
    'The substation has a 78% real-world probability of ignition based on calibrated wildfire probabilities.',
  ];
  const probWarn = validateAdaptionGrounding(badProbSections, rfContext);
  assert.ok(probWarn.warnings.some((w) => w.code === 'UNCALIBRATED_PROBABILITY_CLAIM'));

  const badSpreadSections = buildCleanSections(rfContext);
  badSpreadSections.wildfireSituationAnalysis +=
    ' The fire is projected to burn 420 ha within 3 hours.';
  const spreadWarn = validateAdaptionGrounding(badSpreadSections, rfContext);
  assert.ok(spreadWarn.warnings.some((w) => w.code === 'PROJECTED_SPREAD_UNSUPPORTED'));

  const badExtObsSections = buildCleanSections(rfContext);
  badExtObsSections.wildfireSituationAnalysis +=
    ' Based on live satellite observations and measured weather-station readings.';
  const extWarn = validateAdaptionGrounding(badExtObsSections, rfContext);
  assert.ok(extWarn.warnings.some((w) => w.code === 'EXTERNAL_OBSERVATION_UNSUPPORTED'));

  const badZeroHistSections = buildCleanSections(rfContext);
  badZeroHistSections.uncertaintyAndLimits +=
    ' The dataset establishes a verified zero-fire history across the domain.';
  const zeroHistWarn = validateAdaptionGrounding(badZeroHistSections, rfContext);
  assert.ok(zeroHistWarn.warnings.some((w) => w.code === 'EXTERNAL_OBSERVATION_UNSUPPORTED'));

  // 6. Verify warnings do NOT mutate or suppress live AI response text in executeAdaptionAnalysis
  const prevKey = process.env.ADAPTION_API_KEY;
  const prevFetch = globalThis.fetch;
  try {
    process.env.ADAPTION_API_KEY = 'test-adaption-key-12345';
    const rawSections: AdaptionAnalysisSections = {
      ...buildCleanSections(heuristicContext),
      highRiskRegionExplanations: [
        'Trained Random Forest model predicts 82% calibrated wildfire probabilities in NW sector.',
      ],
      wildfireSituationAnalysis: `${buildCleanSections(heuristicContext).wildfireSituationAnalysis} Based on live satellite imagery, the fire will burn 500 ha within 2 hours.`,
    };
    globalThis.fetch = (async () =>
      ({
        ok: true,
        status: 200,
        text: async () =>
          JSON.stringify({
            id: 'resp_test_1',
            model: 'qwen3.5-397b',
            status: 'completed',
            output_text: JSON.stringify(rawSections),
          }),
      }) as Response) as typeof fetch;

    const liveResult = await executeAdaptionAnalysis({
      context: heuristicContext,
      allowFallback: false,
    });
    assert.strictEqual(liveResult.ok, true);
    assert.strictEqual(liveResult.logEntry.validation?.status, 'passed_with_warnings');
    const codes = new Set(liveResult.logEntry.validation?.warnings.map((w) => w.code));
    assert.ok(codes.has('MODEL_PROVENANCE_MISMATCH'));
    assert.ok(codes.has('UNCALIBRATED_PROBABILITY_CLAIM'));
    assert.ok(codes.has('PROJECTED_SPREAD_UNSUPPORTED'));
    assert.ok(codes.has('EXTERNAL_OBSERVATION_UNSUPPORTED'));
    // Exact original AI text preserved without rewriting or suppression
    assert.strictEqual(
      liveResult.logEntry.sections?.wildfireSituationAnalysis,
      rawSections.wildfireSituationAnalysis
    );
    assert.deepStrictEqual(
      liveResult.logEntry.sections?.highRiskRegionExplanations,
      rawSections.highRiskRegionExplanations
    );
  } finally {
    globalThis.fetch = prevFetch;
    if (prevKey === undefined) delete process.env.ADAPTION_API_KEY;
    else process.env.ADAPTION_API_KEY = prevKey;
  }

  console.log('ALL STAGE E3.7 ADAPTION GROUNDING TESTS PASSED');
}

void runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
