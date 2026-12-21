import assert from 'assert';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { DEFAULT_COORDINATION_CONFIG, computeCoordinationMetrics } from '../src/agents/agentEngine.ts';
import { createDefaultFleet } from '../src/agents/fleetModel.ts';
import {
  AIIntelligenceView,
  getProviderContextDisclosure,
  isLegacyEntryVisibleForProvider,
} from '../src/components/AIIntelligenceView.tsx';
import { DEFAULT_ENV_PARAMS } from '../src/engine/envParams.ts';
import {
  computeIgnitionRiskField,
  computeSectorRiskSummaries,
  computeSimulationMetrics,
  generateTerrainGrid,
} from '../src/engine/simulationEngine.ts';
import { buildAdaptionContextPayload } from '../src/lib/adaptionContext.ts';
import { extractGridFeatures } from '../src/predictive/featureEngineering.ts';
import { predictGridRisk } from '../src/predictive/riskPredictor.ts';
import type { AIAnalysisEntry, TerrainPresetId } from '../src/types/fireline.ts';
import {
  buildGeminiPromptPayload,
  buildGeminiSystemInstruction,
  runAIAnalysis,
  validateGeminiGrounding,
} from './aiAdapters.ts';

function buildScenario(presetId: TerrainPresetId = 'cedar_ridge') {
  const grid = generateTerrainGrid(presetId);
  const params = {
    ...DEFAULT_ENV_PARAMS,
    windDirectionDeg: 315,
    windSpeedKmh: 34,
    humidityPct: 21,
    vegetationMoisturePct: 18,
    terrainElevationOffsetM: 120,
  };
  const risk = computeIgnitionRiskField(grid, params);
  const sectors = computeSectorRiskSummaries(grid, risk);
  const metrics = {
    ...computeSimulationMetrics(grid, params, 8, 4, risk),
    spreadRateHaPerHr: 12.5,
  };
  const units = createDefaultFleet(presetId, grid);
  const agentState = {
    agents: units,
    priorityTargets: [],
    recentEvents: [],
    metrics: computeCoordinationMetrics(units, []),
    config: { ...DEFAULT_COORDINATION_CONFIG },
  };
  return { grid, params, sectors, metrics, units, agentState };
}

async function runTests() {
  const { grid, params, sectors, metrics, units, agentState } = buildScenario('cedar_ridge');

  // 1. Gemini payload fields & system instruction grounding
  const payload = buildGeminiPromptPayload({
    focusTopic: 'Containment assessment',
    metrics,
    params,
    sectors,
    units,
  });
  assert.strictEqual(payload.environment.vegetationMoisturePct, 18);
  assert.strictEqual(payload.environment.terrainElevationOffsetM, 120);
  assert.strictEqual(payload.environment.windFrom, 'NW');
  assert.strictEqual(payload.environment.windTo, 'SE');
  assert.strictEqual(payload.environment.windSpeedKmh, 34);
  assert.strictEqual(payload.environment.humidityPct, 21);

  const sysInst = buildGeminiSystemInstruction();
  assert.ok(/synthetic/i.test(sysInst));
  assert.ok(/scenario-configured/i.test(sysInst));
  assert.ok(/wind blows FROM/i.test(sysInst));
  assert.ok(/windTo/i.test(sysInst));
  assert.ok(/0–99 heuristic scale/i.test(sysInst));
  assert.ok(/Geometric Perimeter Protection Estimate/i.test(sysInst));
  assert.ok(/Predictive ML outputs.*NOT supplied/i.test(sysInst));
  assert.ok(/Do NOT claim live satellite/i.test(sysInst));
  assert.ok(/Do NOT invent projected spread timelines/i.test(sysInst));

  // 2. Gemini validation: legitimate negated disclaimers must NOT trigger warnings
  const cleanGeminiParsed = {
    executiveSummary: `At tick ${metrics.tick}, the grid records ${metrics.burningCells} currently burning cell(s), ${metrics.burnedCells} already burned cell(s), and ${metrics.totalAffectedHa} total affected ha with ${metrics.containmentEstimatePct}% Geometric Perimeter Protection Estimate (not operational fireline containment).`,
    riskDrivers: [
      `Sector meanRisk values represent 0-99 CA Simulation Ignition-Risk Indices and are not calibrated ignition probabilities or real-world ignition probabilities.`,
      `Wind blows from NW toward SE with scenario-configured weather rather than live weather-station observations.`,
    ],
    containmentRecommendations: [
      `Reinforce perimeter edges toward SE; cannot project future spread because projected spread envelopes are not supplied.`,
    ],
    resourcePriorities: [
      `${units.length} total units (${units.filter((u) => u.status === 'idle').length} idle units) with 100% total water capacity remaining.`,
    ],
    uncertaintyAndLimits:
      'All terrain, vegetation, fuel, moisture, water, and WUI layers are synthetic and procedurally generated, and weather inputs are scenario-configured rather than live satellite or RAWS observations. Predictive ML outputs and experiment benchmarks are not supplied.',
  };
  const cleanReport = validateGeminiGrounding(cleanGeminiParsed, {
    metrics,
    params,
    sectors,
    units,
  });
  assert.strictEqual(cleanReport.status, 'passed');
  assert.strictEqual(cleanReport.warnings.length, 0, `Unexpected warnings: ${JSON.stringify(cleanReport.warnings)}`);
  assert.ok(cleanReport.note && /do not guarantee factual/i.test(cleanReport.note));

  // 3. Gemini validation: trigger every required warning category + numeric mismatches
  const badGeminiParsed = {
    executiveSummary: `There are 999 burning cells, 888 burned cells, and 777.5 total affected ha. Fire is expected to spread 600 ha within 3 hours.`,
    riskDrivers: [
      `High sector risk reflects an 82% probability of ignition and calibrated wildfire probability based on live satellite imagery and RAWS telemetry.`,
    ],
    containmentRecommendations: ['Construct line immediately.'],
    resourcePriorities: [
      `99 configured units with 44 idle units and 12% total water capacity remaining.`,
    ],
    uncertaintyAndLimits: 'Standard operational guidance applies.', // missing synthetic disclosure
  };

  const badReport = validateGeminiGrounding(badGeminiParsed, {
    metrics,
    params,
    sectors,
    units,
  });
  assert.strictEqual(badReport.status, 'passed_with_warnings');
  const codes = new Set(badReport.warnings.map((w) => w.code));
  assert.ok(codes.has('MISSING_SYNTHETIC_DISCLOSURE'), 'Missing MISSING_SYNTHETIC_DISCLOSURE');
  assert.ok(codes.has('UNCALIBRATED_PROBABILITY_CLAIM'), 'Missing UNCALIBRATED_PROBABILITY_CLAIM');
  assert.ok(codes.has('EXTERNAL_OBSERVATION_UNSUPPORTED'), 'Missing EXTERNAL_OBSERVATION_UNSUPPORTED');
  assert.ok(codes.has('PROJECTED_SPREAD_UNSUPPORTED'), 'Missing PROJECTED_SPREAD_UNSUPPORTED');
  assert.ok(codes.has('BURNING_CELLS_MISMATCH'), 'Missing BURNING_CELLS_MISMATCH');
  assert.ok(codes.has('BURNED_CELLS_MISMATCH'), 'Missing BURNED_CELLS_MISMATCH');
  assert.ok(codes.has('AFFECTED_HA_MISMATCH'), 'Missing AFFECTED_HA_MISMATCH');
  assert.ok(codes.has('UNITS_COUNT_MISMATCH'), 'Missing UNITS_COUNT_MISMATCH');
  assert.ok(codes.has('WATER_PCT_MISMATCH'), 'Missing WATER_PCT_MISMATCH');

  // 4. Preserve original Gemini response text verbatim through runAIAnalysis when warnings occur
  let capturedCreateArgs: Record<string, unknown> | undefined;
  const geminiResult = await runAIAnalysis({
    providerId: 'gemini_server',
    focusTopic: 'Preservation check',
    metrics,
    params,
    sectors,
    units,
    geminiClient: {
      interactions: {
        create: async (args) => {
          capturedCreateArgs = args;
          return { output_text: JSON.stringify(badGeminiParsed) };
        },
      },
    },
  });
  assert.strictEqual(geminiResult.ok, true);
  if (!capturedCreateArgs) {
    throw new Error('Expected geminiClient.interactions.create to be called');
  }
  const createInputText = String((capturedCreateArgs as Record<string, unknown>).input);
  assert.ok(createInputText.includes('"vegetationMoisturePct": 18'));
  assert.ok(createInputText.includes('"terrainElevationOffsetM": 120'));
  assert.strictEqual(geminiResult.entry?.executiveSummary, badGeminiParsed.executiveSummary);
  assert.deepStrictEqual(geminiResult.entry?.riskDrivers, badGeminiParsed.riskDrivers);
  assert.deepStrictEqual(
    geminiResult.entry?.containmentRecommendations,
    badGeminiParsed.containmentRecommendations
  );
  assert.deepStrictEqual(geminiResult.entry?.resourcePriorities, badGeminiParsed.resourcePriorities);
  assert.strictEqual(geminiResult.entry?.uncertaintyAndLimits, badGeminiParsed.uncertaintyAndLimits);
  assert.strictEqual(geminiResult.entry?.validation?.status, 'passed_with_warnings');
  assert.ok((geminiResult.entry?.validation?.warnings.length ?? 0) >= 8);

  // 5. Secondary Adaption route preserves validation, gridProvenance, and dataOrigin
  const { vectors } = extractGridFeatures(grid, params, null);
  const predictionSummary = predictGridRisk(grid, vectors, null);
  const reconstructedContext = buildAdaptionContextPayload({
    focusTopic: 'Secondary Adaption preservation',
    presetId: 'cedar_ridge',
    seed: grid.seed,
    params,
    metrics,
    sectors,
    predictionSummary,
    trainedModel: null,
    datasetReport: null,
    agentState,
    latestExperiment: null,
    grid,
    historicalGrid: null,
    gridProvenance: {
      source: 'server_default_seed_reconstruction',
      isExactLiveClientGrid: false,
      note: 'Server default-seed grid reconstruction.',
    },
  });

  // 5a. Fallback path preserves validation + gridProvenance + adaption_fallback
  const prevUrl = process.env.ADAPTION_API_URL;
  const prevKey = process.env.ADAPTION_API_KEY;
  delete process.env.ADAPTION_API_URL;
  delete process.env.ADAPTION_API_KEY;

  const secondaryFallback = await runAIAnalysis({
    providerId: 'adaption_ai',
    focusTopic: 'Secondary Adaption fallback test',
    metrics,
    params,
    sectors,
    units,
    adaptionContext: reconstructedContext,
    allowFallback: true,
  });
  assert.strictEqual(secondaryFallback.ok, true);
  assert.strictEqual(secondaryFallback.entry?.dataOrigin, 'adaption_fallback');
  assert.strictEqual(
    secondaryFallback.entry?.gridProvenance?.source,
    'server_default_seed_reconstruction'
  );
  assert.strictEqual(secondaryFallback.entry?.gridProvenance?.isExactLiveClientGrid, false);
  assert.strictEqual(secondaryFallback.entry?.validation, null);

  // 5b. Live mocked Adaption response with warnings preserves warnings + gridProvenance + adaption_live
  process.env.ADAPTION_API_URL = 'https://api.prod.adaptionlabs.ai/api/v1/responses';
  process.env.ADAPTION_API_KEY = 'test-key-for-unit-test';
  const originalFetch = globalThis.fetch;
  try {
    globalThis.fetch = (async () =>
      new Response(
        JSON.stringify({
          id: 'resp_test_1',
          model: 'qwen3.5-397b',
          status: 'completed',
          output_text: JSON.stringify({
            wildfireSituationAnalysis: 'There are 999 burning cells on the grid.',
            highRiskRegionExplanations: ['Trained Random Forest test accuracy is 94%.'],
            infrastructureThreats: ['Asset exposure noted.'],
            resourceDeploymentAssessment: ['Units staged cleanly.'],
            alternativeInterventionRecommendations: ['Hold flanks.'],
            baselineVsOptimizedExplanation: 'Optimized beat baseline by 20%.',
            uncertaintyAndLimits: 'Synthetic demonstration terrain and scenario weather only.',
          }),
        }),
        { status: 200, headers: { 'content-type': 'application/json' } }
      )) as typeof fetch;

    const secondaryLive = await runAIAnalysis({
      providerId: 'adaption_ai',
      focusTopic: 'Secondary Adaption live test',
      metrics,
      params,
      sectors,
      units,
      adaptionContext: reconstructedContext,
      allowFallback: false,
    });
    assert.strictEqual(secondaryLive.ok, true);
    assert.strictEqual(secondaryLive.entry?.dataOrigin, 'adaption_live');
    assert.strictEqual(
      secondaryLive.entry?.gridProvenance?.source,
      'server_default_seed_reconstruction'
    );
    assert.strictEqual(secondaryLive.entry?.validation?.status, 'passed_with_warnings');
    const secCodes = new Set(secondaryLive.entry?.validation?.warnings.map((w) => w.code));
    assert.ok(secCodes.has('BURNING_CELLS_MISMATCH'));
    assert.ok(secCodes.has('MODEL_PROVENANCE_MISMATCH'));
    assert.ok(secCodes.has('EXPERIMENT_UNSUPPORTED_PERCENTAGE'));
  } finally {
    globalThis.fetch = originalFetch;
    if (prevUrl !== undefined) process.env.ADAPTION_API_URL = prevUrl;
    else delete process.env.ADAPTION_API_URL;
    if (prevKey !== undefined) process.env.ADAPTION_API_KEY = prevKey;
    else delete process.env.ADAPTION_API_KEY;
  }

  // 6. Deterministic brief wording across all presets & no invented pine/chaparral/chemical retardant
  for (const preset of ['cedar_ridge', 'mesa_canyon', 'delta_basin'] as const) {
    const s = buildScenario(preset);
    const brief = await runAIAnalysis({
      providerId: 'deterministic_brief',
      focusTopic: `Brief test for ${preset}`,
      metrics: s.metrics,
      params: s.params,
      sectors: s.sectors,
      units: s.units,
    });
    assert.strictEqual(brief.ok, true);
    const e = brief.entry!;
    assert.strictEqual(e.dataOrigin, 'deterministic_summary');
    assert.ok(
      e.executiveSummary.includes('Geometric Perimeter Protection Estimate — not operational containment'),
      `Missing containment wording for ${preset}`
    );
    assert.ok(!/perimeter containment estimate/i.test(e.executiveSummary));
    assert.ok(
      e.riskDrivers.some((d) => d.includes('/99') && d.includes('CA Simulation Ignition-Risk Index')),
      `Missing /99 CA Ignition-Risk Index wording for ${preset}`
    );
    assert.ok(!e.riskDrivers.some((d) => d.includes('/100')), `Unexpected /100 in ${preset}`);
    assert.ok(
      e.riskDrivers.some((d) => d.includes(`${s.params.vegetationMoisturePct}%`)),
      `Missing vegetationMoisturePct for ${preset}`
    );
    const allBriefText = [
      e.executiveSummary,
      ...e.riskDrivers,
      ...e.containmentRecommendations,
      ...e.resourcePriorities,
      e.uncertaintyAndLimits,
    ].join(' ');
    assert.ok(!/\bpine\b|\bchaparral\b/i.test(allBriefText), `Invented pine/chaparral in ${preset}`);
    assert.ok(
      !/\baerial retardant\b|\bchemical retardant\b|\bretardant capacity\b/i.test(allBriefText),
      `Invented retardant wording in ${preset}`
    );
    assert.ok(allBriefText.includes('waterCapacity'), `Expected waterCapacity terminology in ${preset}`);
    assert.ok(/synthetic\/procedurally generated/i.test(e.uncertaintyAndLimits));
    assert.ok(/scenario-configured/i.test(e.uncertaintyAndLimits));
  }

  // 7. Provider-specific UI disclosures & strict isolation helper + React SSR check
  const adDisc = getProviderContextDisclosure('adaption_ai');
  const gemDisc = getProviderContextDisclosure('gemini_server');
  const detDisc = getProviderContextDisclosure('deterministic_brief');

  assert.ok(adDisc.boxTitle.includes('Structured 5-Module Context'));
  assert.ok(gemDisc.boxTitle.includes('Gemini') && !gemDisc.boxTitle.includes('5-Module'));
  assert.ok(
    gemDisc.scopeNote.includes('Predictive ML outputs, experiment benchmarks, and the full 5-module Adaption context are not attached')
  );
  assert.ok(detDisc.boxTitle.includes('Non-AI'));
  assert.ok(
    detDisc.scopeNote.includes('Does not run an AI model or independently analyse predictive ML outputs or experiment benchmarks')
  );

  const geminiEntrySample: AIAnalysisEntry = geminiResult.entry!;
  assert.strictEqual(isLegacyEntryVisibleForProvider(geminiEntrySample, 'gemini_server'), true);
  assert.strictEqual(isLegacyEntryVisibleForProvider(geminiEntrySample, 'deterministic_brief'), false);
  assert.strictEqual(isLegacyEntryVisibleForProvider(geminiEntrySample, 'adaption_ai'), false);

  const html = renderToStaticMarkup(
    React.createElement(AIIntelligenceView, {
      presetId: 'cedar_ridge',
      seed: grid.seed,
      metrics,
      params,
      sectors,
      predictionSummary,
      trainedModel: null,
      datasetReport: null,
      agentState,
      grid,
      historicalGrid: null,
    })
  );
  assert.ok(html.includes('Structured 5-Module Context Attached'));
  assert.ok(html.includes('Adaption AI analyzes synthetic terrain'));

  console.log('ALL STAGE E3.8b CROSS-PATHWAY GROUNDING & DISCLOSURE TESTS PASSED');
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
