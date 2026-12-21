import { GoogleGenAI } from '@google/genai';
import crypto from 'crypto';
import type {
  AIAnalysisEntry,
  AIEntryValidationReport,
  AIEntryValidationWarning,
  AIProviderId,
  AIProviderInfo,
  EnvironmentalParams,
  FirefightingUnit,
  SectorRiskSummary,
  SimulationMetrics,
} from '../src/types/fireline.ts';
import { getUnitWaterPct } from '../src/agents/fleetModel.ts';
import type { AdaptionWildfireContext } from '../src/types/adaption.ts';
import { executeAdaptionAnalysis, getAdaptionStatus } from './adaptionClient.ts';
import { adaptionLogStore } from './adaptionLogStore.ts';
import { findUnnegatedSentenceMatch, isNegatedPrefix, parseNumericToken, splitSentences } from './groundingUtils.ts';

export interface GeminiClientLike {
  interactions: {
    create: (params: Record<string, unknown>) => Promise<{ output_text?: string | null }>;
  };
}

export interface AnalysisRequestInput {
  providerId: AIProviderId;
  focusTopic: string;
  metrics: SimulationMetrics;
  params: EnvironmentalParams;
  sectors: SectorRiskSummary[];
  units: FirefightingUnit[];
  adaptionContext?: AdaptionWildfireContext;
  allowFallback?: boolean;
  geminiClient?: GeminiClientLike;
}

export interface AIAdapterResult {
  ok: boolean;
  entry?: AIAnalysisEntry;
  errorCode?: string;
  errorMessage?: string;
  adapterContract?: {
    targetProvider: string;
    expectedEndpoint: string;
    envVarExpected: string;
    samplePayload: Record<string, unknown>;
  };
}

let cachedGeminiClient: GoogleGenAI | null = null;
function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY' || apiKey.trim().length < 10) {
    return null;
  }
  if (!cachedGeminiClient) {
    cachedGeminiClient = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedGeminiClient;
}

export function getRegisteredProviders(): AIProviderInfo[] {
  const geminiReady = getGeminiClient() !== null;
  const adaptionStatus = getAdaptionStatus();

  return [
    {
      id: 'adaption_ai',
      name: 'Adaption AI Decision Support',
      status: adaptionStatus.configured ? 'connected' : 'not_configured',
      modelLabel: adaptionStatus.configuredModelEnv
        ? `${adaptionStatus.configuredModelEnv} (env)`
        : adaptionStatus.configured
          ? 'Configured external model (reported per response)'
          : 'Unconfigured (fallback ready)',
      description:
        'Dedicated server-side adapter accepting structured outputs from simulation, predictive intelligence, multi-agent coordination, optimisation, and evaluation.',
      dataClassification: adaptionStatus.configured ? 'external_llm' : 'future_adapter',
      capabilities: [
        'Wildfire situation & high-risk explanations',
        'Resource deployment & alternative recommendations',
        'Baseline vs. Optimised evaluation analysis',
      ],
      adapterContractNote: adaptionStatus.statusNote,
    },
    {
      id: 'gemini_server',
      name: 'Gemini Analytical Brief',
      status: geminiReady ? 'connected' : 'not_configured',
      modelLabel: 'gemini-helium (server-side)',
      description:
        'Generates structured operational containment briefs from the live 64×64 simulation snapshot via server-side @google/genai.',
      dataClassification: 'external_llm',
      capabilities: [
        'Structured risk driver synthesis',
        'Tactical containment line prioritization',
        'Explicit uncertainty & model limit reporting',
      ],
      adapterContractNote: geminiReady
        ? 'Server-side API key detected. Calls use Interactions API with store: false.'
        : 'Server-side GEMINI_API_KEY is not configured in this environment.',
    },
    {
      id: 'deterministic_brief',
      name: 'Rule-Based Metric Summary (Non-AI)',
      status: 'local_rule_based',
      modelLabel: 'Deterministic Threshold Engine',
      description:
        'Produces a transparent, reproducible checklist directly from numeric simulation thresholds without calling any external AI model.',
      dataClassification: 'non_ai_heuristic',
      capabilities: [
        'Zero external API latency',
        'Reproducible threshold diagnostics',
        'Clear fallback when LLM providers are offline',
      ],
      adapterContractNote:
        'Always available. Explicitly labeled as non-AI deterministic logic derived from live simulation metrics.',
    },
  ];
}

function compassLabel(deg: number): string {
  const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  const i = Math.round(((deg % 360) + 360) % 360 / 45) % 8;
  return dirs[i];
}

function findFirstUnnegatedCapture(texts: string[], patterns: RegExp[]): string | null {
  for (const block of texts) {
    for (const sentence of splitSentences(block)) {
      for (const pattern of patterns) {
        const flags = pattern.flags.includes('g') ? pattern.flags : `${pattern.flags}g`;
        const re = new RegExp(pattern.source, flags);
        let m: RegExpExecArray | null;
        while ((m = re.exec(sentence)) !== null) {
          if (m[1] !== undefined && !isNegatedPrefix(sentence, m.index)) {
            return m[1];
          }
        }
      }
    }
  }
  return null;
}

function computeFleetWaterRemainingPct(units: FirefightingUnit[]): number {
  let totalRemaining = 0;
  let totalCapacity = 0;
  for (const u of units) {
    if (u.waterCapacity > 0 && u.status !== 'offline') {
      totalRemaining += u.remainingResources;
      totalCapacity += u.waterCapacity;
    }
  }
  return totalCapacity > 0 ? Math.round((totalRemaining / totalCapacity) * 100) : 100;
}

export function buildGeminiPromptPayload(input: {
  focusTopic: string;
  metrics: SimulationMetrics;
  params: EnvironmentalParams;
  sectors: SectorRiskSummary[];
  units: FirefightingUnit[];
}) {
  const { focusTopic, metrics, params, sectors, units } = input;
  const windFrom = compassLabel(params.windDirectionDeg);
  const windTo = compassLabel((params.windDirectionDeg + 180) % 360);

  return {
    focusTopic,
    gridScale: '64x64 cells (100m x 100m per cell, 4096 hectares total)',
    environment: {
      windFrom,
      windTo,
      windDirectionDeg: params.windDirectionDeg,
      windSpeedKmh: params.windSpeedKmh,
      humidityPct: params.humidityPct,
      temperatureC: params.temperatureC,
      vegetationDensity: params.vegetationDensity,
      vegetationMoisturePct: params.vegetationMoisturePct,
      terrainElevationOffsetM: params.terrainElevationOffsetM,
      terrainSlopeFactor: params.terrainSlopeFactor,
    },
    simulationMetrics: metrics,
    sectorSummaries: sectors,
    units: units.map((u) => ({
      callsign: u.callsign,
      type: u.type,
      status: u.status,
      position: u.position,
      waterCapacityPct: getUnitWaterPct(u),
    })),
  };
}

export function buildGeminiSystemInstruction(): string {
  return [
    'You are an analytical wildfire containment advisor interpreting a snapshot from a simplified 64x64 cellular automaton DEMONSTRATION simulation. Be crisp, factual, and scientifically honest.',
    'STRICT PROVENANCE & INTERPRETATION RULES:',
    '1. SYNTHETIC LAYERS: Terrain elevation, vegetation, fuel load, baseline fuel moisture, water, and WUI layers are synthetic and procedurally generated — not real GIS, DEM, or field survey data.',
    '2. SCENARIO WEATHER: Weather parameters (windDirectionDeg, windSpeedKmh, humidityPct, temperatureC) and vegetation/terrain sliders (vegetationDensity, vegetationMoisturePct, terrainElevationOffsetM, terrainSlopeFactor) are scenario-configured simulation inputs, not live observations.',
    '3. WIND CONVENTION: windDirectionDeg / windFrom is the direction the wind blows FROM; the corresponding downwind spread direction is windTo.',
    '4. CA IGNITION-RISK SCALE: Sector meanRisk, peakRisk, and simulation meanIgnitionRisk values are Cellular Automaton (CA) Simulation Ignition-Risk Indices on a 0–99 heuristic scale — NEVER describe them as calibrated or real-world ignition probabilities.',
    '5. CONTAINMENT ESTIMATE: containmentEstimatePct is a Geometric Perimeter Protection Estimate (Water/Firebreak barrier edges vs. open unburned combustible edges, excluding Burned interior cells), NOT operational fireline containment.',
    '6. SCOPE BOUNDARY: Only simulation metrics, scenario environment parameters, sector summaries, and unit status (using abstract waterCapacityPct, not modeled chemical retardant) are supplied here. Predictive ML outputs, historical fire datasets, projected spread envelopes, and Baseline vs. Optimised experiment benchmarks are NOT supplied to this provider.',
    '7. NO UNSUPPORTED CLAIMS: Do NOT claim live satellite, MODIS/VIIRS, weather-station, RAWS, LiDAR, or field sensor observations without supporting data. Do NOT invent projected spread timelines, containment ETAs, or projected burned hectares/areas when projected spread data is unavailable. Cite only numbers present in the supplied snapshot JSON.',
    '8. MANDATORY UNCERTAINTY DISCLOSURE: Always acknowledge in uncertaintyAndLimits that terrain, vegetation, fuel, moisture, water, and WUI inputs are synthetic/procedurally generated and weather is scenario-configured for a heuristic demonstration grid rather than calibrated Rothermel/FARSITE operational predictions.',
    'Return concise JSON matching the schema.',
  ].join('\n');
}

export function validateGeminiGrounding(
  parsed: {
    executiveSummary: string;
    riskDrivers: string[];
    containmentRecommendations: string[];
    resourcePriorities: string[];
    uncertaintyAndLimits: string;
  },
  context: {
    metrics: SimulationMetrics;
    params: EnvironmentalParams;
    sectors: SectorRiskSummary[];
    units: FirefightingUnit[];
  }
): AIEntryValidationReport {
  const warnings: AIEntryValidationWarning[] = [];

  const allSections: Array<{ section: string; texts: string[] }> = [
    { section: 'executiveSummary', texts: [parsed.executiveSummary] },
    { section: 'riskDrivers', texts: parsed.riskDrivers ?? [] },
    { section: 'containmentRecommendations', texts: parsed.containmentRecommendations ?? [] },
    { section: 'resourcePriorities', texts: parsed.resourcePriorities ?? [] },
    { section: 'uncertaintyAndLimits', texts: [parsed.uncertaintyAndLimits] },
  ];

  // 1. Missing synthetic/procedural data disclosure
  const hasSyntheticDisclosure = /\b(?:synthetic|procedur(?:al|ally)\s+generated|procedural)\b/i.test(
    parsed.uncertaintyAndLimits ?? ''
  );
  if (!hasSyntheticDisclosure) {
    warnings.push({
      code: 'MISSING_SYNTHETIC_DISCLOSURE',
      section: 'uncertaintyAndLimits',
      severity: 'warning',
      message:
        'uncertaintyAndLimits did not explicitly disclose that the demonstration simulation uses synthetic/procedurally generated inputs.',
    });
  }

  // 2. Unsupported calibrated or real-world wildfire probability claims
  for (const entry of allSections) {
    const probClaim =
      findUnnegatedSentenceMatch(
        entry.texts,
        /\b(?:calibrated\s+(?:wildfire\s+|ignition\s+|fire\s+)?probabilit(?:y|ies)|real[- ]world\s+(?:wildfire\s+)?ignition\s+probabilit(?:y|ies)|true\s+(?:ignition\s+|wildfire\s+)?probabilit(?:y|ies)|calibrated\s+likelihoods?|operational\s+ignition\s+probabilit(?:y|ies))\b/i
      ) ??
      findUnnegatedSentenceMatch(
        entry.texts,
        /\b\d+(?:\.\d+)?\s*%\s+(?:real[- ]world\s+)?(?:probability|chance|likelihood)\s+of\s+(?:ignition|wildfire|burning)\b/i
      );
    if (probClaim) {
      warnings.push({
        code: 'UNCALIBRATED_PROBABILITY_CLAIM',
        section: entry.section,
        severity: 'warning',
        message: `${entry.section} characterizes outputs as calibrated or real-world ignition probabilities ("${probClaim}"), whereas the CA Simulation Ignition-Risk Index is an uncalibrated 0–99 heuristic index.`,
        expected: 'Uncalibrated 0–99 CA Simulation Ignition-Risk Index',
        observed: probClaim,
      });
      break;
    }
  }

  // 3. Unsupported live external observation claims
  for (const entry of allSections) {
    const extClaim =
      findUnnegatedSentenceMatch(
        entry.texts,
        /\b(?:live|real[- ]time|actual|observed|measured)\s+(?:satellite|MODIS|VIIRS|weather[- ]station|weather|RAWS|anemometer|DEM|LiDAR|field|ground[- ]sensor)\s+(?:data|observations?|readings?|imagery|measurements?|telemetry)\b/i
      ) ??
      findUnnegatedSentenceMatch(
        entry.texts,
        /\b(?:derived\s+from|sourced\s+from|based\s+on|using)\s+(?:live\s+)?(?:satellite|MODIS|VIIRS|weather[- ]station|RAWS|field)\s+(?:observations?|data|readings?|imagery)\b/i
      );
    if (extClaim) {
      warnings.push({
        code: 'EXTERNAL_OBSERVATION_UNSUPPORTED',
        section: entry.section,
        severity: 'warning',
        message: `${entry.section} claims live or external sensor/satellite/weather-station observations ("${extClaim}"), which are not supplied to Gemini.`,
        expected: 'Synthetic/procedural spatial layers and scenario-configured weather',
        observed: extClaim,
      });
      break;
    }
  }

  // 4. Unsupported future spread projections (projected spread envelopes are not supplied to Gemini)
  const analyticalSections = allSections.filter((s) => s.section !== 'uncertaintyAndLimits');
  for (const entry of analyticalSections) {
    const spreadClaim =
      findUnnegatedSentenceMatch(
        entry.texts,
        /\b(?:will|expected\s+to|projected\s+to|forecast(?:ed)?\s+to|predicted\s+to)\s+(?:burn|spread|reach|expand|grow|consume|impact)\b[^.?!]{0,55}\b(?:\d+(?:\.\d+)?\s*(?:ha|hectares?|km|cells?|hours?|hrs?|minutes?|min\b)|within\s+\d+)/i
      ) ??
      findUnnegatedSentenceMatch(
        entry.texts,
        /\b(?:projected\s+(?:burned\s+area|spread|footprint)|containment\s+ETA|estimated\s+time\s+to\s+containment)\b[^.?!]{0,35}\b\d+(?:\.\d+)?\s*(?:ha|hectares?|km|cells?|hours?|hrs?|minutes?|min\b)/i
      );
    if (spreadClaim) {
      warnings.push({
        code: 'PROJECTED_SPREAD_UNSUPPORTED',
        section: entry.section,
        severity: 'warning',
        message: `${entry.section} states a future spread timeline or projected area ("${spreadClaim}") when projected spread envelopes are not supplied to Gemini.`,
        expected: 'No projected future spread hectares or ETAs',
        observed: spreadClaim,
      });
      break;
    }
  }

  // 5. Numeric consistency against supplied simulation & fleet snapshot
  const simTexts = [parsed.executiveSummary, ...(parsed.riskDrivers ?? [])];
  const burningRaw = findFirstUnnegatedCapture(simTexts, [
    /\b(\d+(?:,\d+)*)\s+(?:currently\s+|active\s+)?burning\s+cell(?:s|\(s\))?\b/i,
    /\bburningCells\s*[:=]\s*(\d+(?:,\d+)*)\b/i,
  ]);
  if (burningRaw !== null) {
    const observed = parseNumericToken(burningRaw);
    if (observed !== context.metrics.burningCells) {
      warnings.push({
        code: 'BURNING_CELLS_MISMATCH',
        section: 'executiveSummary',
        severity: 'warning',
        message: `Reported burning cell count (${observed}) does not match supplied snapshot (${context.metrics.burningCells}).`,
        expected: String(context.metrics.burningCells),
        observed: String(observed),
      });
    }
  }

  const burnedRaw = findFirstUnnegatedCapture(simTexts, [
    /\b(\d+(?:,\d+)*)\s+(?:already\s+)?burned\s+cell(?:s|\(s\))?\b/i,
    /\bburnedCells\s*[:=]\s*(\d+(?:,\d+)*)\b/i,
  ]);
  if (burnedRaw !== null) {
    const observed = parseNumericToken(burnedRaw);
    if (observed !== context.metrics.burnedCells) {
      warnings.push({
        code: 'BURNED_CELLS_MISMATCH',
        section: 'executiveSummary',
        severity: 'warning',
        message: `Reported burned cell count (${observed}) does not match supplied snapshot (${context.metrics.burnedCells}).`,
        expected: String(context.metrics.burnedCells),
        observed: String(observed),
      });
    }
  }

  const affectedRaw = findFirstUnnegatedCapture(simTexts, [
    /\b(\d+(?:,\d+)*(?:\.\d+)?)\s+(?:total\s+)?affected\s+(?:ha|hectares?)\b/i,
    /\btotalAffectedHa\s*[:=]\s*(\d+(?:,\d+)*(?:\.\d+)?)\b/i,
  ]);
  if (affectedRaw !== null) {
    const observed = parseNumericToken(affectedRaw);
    if (Math.abs(observed - context.metrics.totalAffectedHa) > 0.15) {
      warnings.push({
        code: 'AFFECTED_HA_MISMATCH',
        section: 'executiveSummary',
        severity: 'warning',
        message: `Reported total affected hectares (${observed}) does not match supplied snapshot (${context.metrics.totalAffectedHa}).`,
        expected: String(context.metrics.totalAffectedHa),
        observed: String(observed),
      });
    }
  }

  const fleetTexts = [...(parsed.resourcePriorities ?? []), parsed.executiveSummary];
  const totalUnitsRaw = findFirstUnnegatedCapture(fleetTexts, [
    /\b(\d+)\s+(?:configured|total)\s+(?:firefighting\s+)?unit(?:s|\(s\))?\b/i,
  ]);
  if (totalUnitsRaw !== null) {
    const observed = parseNumericToken(totalUnitsRaw);
    if (observed !== context.units.length) {
      warnings.push({
        code: 'UNITS_COUNT_MISMATCH',
        section: 'resourcePriorities',
        severity: 'warning',
        message: `Reported total unit count (${observed}) does not match supplied fleet snapshot (${context.units.length}).`,
        expected: String(context.units.length),
        observed: String(observed),
      });
    }
  }

  const idleUnitsCount = context.units.filter((u) => u.status === 'idle').length;
  const idleUnitsRaw = findFirstUnnegatedCapture(fleetTexts, [
    /\b(\d+)\s+(?:idle|available)\s+(?:firefighting\s+)?unit(?:s|\(s\))?\b/i,
  ]);
  if (idleUnitsRaw !== null) {
    const observed = parseNumericToken(idleUnitsRaw);
    if (observed !== idleUnitsCount) {
      warnings.push({
        code: 'UNITS_COUNT_MISMATCH',
        section: 'resourcePriorities',
        severity: 'warning',
        message: `Reported idle/available unit count (${observed}) does not match supplied fleet snapshot (${idleUnitsCount}).`,
        expected: String(idleUnitsCount),
        observed: String(observed),
      });
    }
  }

  const expectedWaterPct = computeFleetWaterRemainingPct(context.units);
  const waterPctRaw = findFirstUnnegatedCapture(fleetTexts, [
    /\b(\d+(?:\.\d+)?)\s*%\s+(?:total\s+)?(?:water|resource)(?:\s+capacity)?\s+remaining\b/i,
    /\bremaining\s+(?:water|resource)(?:\s+capacity)?\s*[:=]\s*(\d+(?:\.\d+)?)\s*%/i,
  ]);
  if (waterPctRaw !== null) {
    const observed = parseNumericToken(waterPctRaw);
    if (Math.abs(observed - expectedWaterPct) > 1.0) {
      warnings.push({
        code: 'WATER_PCT_MISMATCH',
        section: 'resourcePriorities',
        severity: 'warning',
        message: `Reported remaining water capacity (${observed}%) does not match supplied fleet snapshot (${expectedWaterPct}%).`,
        expected: `${expectedWaterPct}%`,
        observed: `${observed}%`,
      });
    }
  }

  const hasWarning = warnings.some((w) => w.severity === 'warning');
  return {
    status: hasWarning ? 'passed_with_warnings' : 'passed',
    isComplete: true,
    wasTruncated: false,
    extractedFromProse: false,
    warnings,
    checkedAt: new Date().toISOString(),
    note: 'Automated surface-consistency checks compare selected claims against the attached Gemini snapshot only; warnings are informational and do not guarantee factual or scientific correctness.',
  };
}

export async function runAIAnalysis(input: AnalysisRequestInput): Promise<AIAdapterResult> {
  const { providerId, focusTopic, metrics, params, sectors, units } = input;
  const windFrom = compassLabel(params.windDirectionDeg);
  const windTo = compassLabel((params.windDirectionDeg + 180) % 360);

  if (providerId === 'adaption_ai') {
    if (!input.adaptionContext) {
      return {
        ok: false,
        errorCode: 'ADAPTION_CONTEXT_MISSING',
        errorMessage: 'Structured 5-module AdaptionWildfireContext is required for Adaption AI inference.',
      };
    }

    const result = await executeAdaptionAnalysis({
      context: input.adaptionContext,
      allowFallback: input.allowFallback === true,
    });
    adaptionLogStore.add(result.logEntry);

    if (!result.ok || !result.logEntry.sections) {
      return {
        ok: false,
        errorCode: result.errorCode ?? 'ADAPTION_REQUEST_FAILED',
        errorMessage: result.errorMessage ?? 'Adaption AI inference did not succeed.',
      };
    }

    const { provenance, sections } = result.logEntry;
    return {
      ok: true,
      entry: {
        id: provenance.requestId,
        providerId: 'adaption_ai',
        providerName: provenance.isLiveAdaptionResponse
          ? 'Adaption AI Decision Support'
          : 'Adaption AI Deterministic Fallback (Non-AI)',
        createdAt: provenance.timestamp,
        focusTopic,
        dataOrigin: provenance.isLiveAdaptionResponse ? 'adaption_live' : 'adaption_fallback',
        modelUsed: provenance.isLiveAdaptionResponse
          ? provenance.modelReported ?? provenance.configuredModelEnv ?? 'qwen3.5-397b'
          : 'deterministic-fallback-v1',
        executiveSummary: sections.wildfireSituationAnalysis,
        riskDrivers: [
          ...sections.highRiskRegionExplanations,
          ...(sections.infrastructureThreats ?? []),
        ],
        containmentRecommendations: sections.alternativeInterventionRecommendations,
        resourcePriorities: sections.resourceDeploymentAssessment,
        uncertaintyAndLimits: sections.uncertaintyAndLimits,
        validation: result.logEntry.validation ?? null,
        gridProvenance: input.adaptionContext.simulation.gridProvenance ?? null,
        contextSnapshot: {
          tick: metrics.tick,
          activeCells: metrics.burningCells,
          totalAffectedHa: metrics.totalAffectedHa,
          windDirectionDeg: params.windDirectionDeg,
          windSpeedKmh: params.windSpeedKmh,
          humidityPct: params.humidityPct,
        },
      },
    };
  }

  if (providerId === 'deterministic_brief') {
    const sortedSectors = [...sectors].sort((a, b) => b.meanRisk - a.meanRisk);
    const topSector = sortedSectors[0];
    const availableUnits = units.filter((u) => u.status === 'idle');
    const deployedUnits = units.filter((u) => u.status === 'suppressing' || u.status === 'en_route');

    const riskDrivers: string[] = [];
    if (params.windSpeedKmh >= 25) {
      riskDrivers.push(
        `Sustained ${params.windSpeedKmh} km/h wind from ${windFrom} toward ${windTo} accelerates downwind ember contact in the heuristic CA model.`
      );
    } else {
      riskDrivers.push(
        `Moderate ${params.windSpeedKmh} km/h wind from ${windFrom} toward ${windTo} keeps directional spread bias relatively contained.`
      );
    }
    if (params.humidityPct <= 30) {
      riskDrivers.push(
        `Low scenario-configured relative humidity (${params.humidityPct}%) and baseline fuel moisture (${params.vegetationMoisturePct}%) provide limited moisture damping across active vegetation/fuel cells.`
      );
    } else {
      riskDrivers.push(
        `Scenario-configured relative humidity (${params.humidityPct}%) and baseline fuel moisture (${params.vegetationMoisturePct}%) apply moderate moisture damping to unburned vegetation/fuel cell ignition rates.`
      );
    }
    if (topSector) {
      riskDrivers.push(
        `${topSector.sector} shows the highest CA Simulation Ignition-Risk Index (${topSector.meanRisk}/99, heuristic scale — not a real-world ignition probability) with ${topSector.highRiskCells} high-risk cells.`
      );
    }

    const recommendations: string[] = [
      `Prioritize indirect firebreak reinforcement downwind toward ${windTo} ahead of the ${metrics.activePerimeterCells}-cell active perimeter.`,
      `Preserve non-burnable water/barrier cells on the synthetic 64×64 grid and link exposed flanks with manual containment lines.`,
    ];
    if (metrics.spreadRateHaPerHr >= 8) {
      recommendations.push(
        `Current simulated expansion (${metrics.spreadRateHaPerHr} ha/hr) warrants concentrating available suppression water capacity (waterCapacity) along the leading ${windTo} flank.`
      );
    }

    const resourcePriorities: string[] = [
      `${deployedUnits.length} unit(s) currently deployed; ${availableUnits.length} unit(s) available for immediate repositioning.`,
    ];
    if (availableUnits.length > 0) {
      resourcePriorities.push(
        `Consider deploying ${availableUnits.slice(0, 2).map((u) => u.callsign).join(' and ')} to buffer ${topSector?.sector ?? 'the downwind quadrant'}.`
      );
    }

    return {
      ok: true,
      entry: {
        id: `BRIEF-${crypto.randomUUID().slice(0, 8)}`,
        providerId: 'deterministic_brief',
        providerName: 'Rule-Based Metric Summary (Non-AI)',
        createdAt: new Date().toISOString(),
        focusTopic,
        dataOrigin: 'deterministic_summary',
        modelUsed: 'threshold-rules-v1',
        executiveSummary: `At tick ${metrics.tick} (${metrics.elapsedMinutes} simulated min), the 64×64 demonstration grid records ${metrics.burningCells} active burning cells and ${metrics.totalAffectedHa} total affected hectares (${metrics.containmentEstimatePct}% Geometric Perimeter Protection Estimate — not operational containment). Highest CA Simulation Ignition-Risk Index exposure sits in ${topSector?.sector ?? 'the active sector'}.`,
        riskDrivers,
        containmentRecommendations: recommendations,
        resourcePriorities,
        uncertaintyAndLimits:
          'This summary was generated by deterministic threshold rules (not an AI model) from a simplified experimental cellular automaton demonstration. Spatial terrain, vegetation, fuel, moisture, water, and WUI layers are synthetic/procedurally generated, weather inputs are scenario-configured (not live observations), and neither predictive ML scores nor controlled experiment benchmarks are evaluated here.',
        contextSnapshot: {
          tick: metrics.tick,
          activeCells: metrics.burningCells,
          totalAffectedHa: metrics.totalAffectedHa,
          windDirectionDeg: params.windDirectionDeg,
          windSpeedKmh: params.windSpeedKmh,
          humidityPct: params.humidityPct,
        },
      },
    };
  }

  // Real server-side Gemini integration via Interactions API
  const ai = input.geminiClient ?? getGeminiClient();
  if (!ai) {
    return {
      ok: false,
      errorCode: 'GEMINI_KEY_MISSING',
      errorMessage:
        'GEMINI_API_KEY is not configured on the server. Add it in Settings > Secrets, or run the Rule-Based Metric Summary to inspect live telemetry.',
    };
  }

  try {
    const promptPayload = buildGeminiPromptPayload({
      focusTopic,
      metrics,
      params,
      sectors,
      units,
    });

    const interaction = await ai.interactions.create({
      model: 'gemini-helium',
      store: false,
      system_instruction: buildGeminiSystemInstruction(),
      input: `Analyze this wildfire simulation snapshot and focus on: "${focusTopic}".\n\nSnapshot JSON:\n${JSON.stringify(promptPayload, null, 2)}`,
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: {
          type: 'object',
          properties: {
            executiveSummary: { type: 'string' },
            riskDrivers: { type: 'array', items: { type: 'string' } },
            containmentRecommendations: { type: 'array', items: { type: 'string' } },
            resourcePriorities: { type: 'array', items: { type: 'string' } },
            uncertaintyAndLimits: { type: 'string' },
          },
          required: [
            'executiveSummary',
            'riskDrivers',
            'containmentRecommendations',
            'resourcePriorities',
            'uncertaintyAndLimits',
          ],
        },
      },
    });

    const rawText = interaction.output_text?.trim();
    if (!rawText) {
      return {
        ok: false,
        errorCode: 'EMPTY_RESPONSE',
        errorMessage: 'Gemini returned an empty response for this analysis request.',
      };
    }

    const parsed = JSON.parse(rawText) as {
      executiveSummary: string;
      riskDrivers: string[];
      containmentRecommendations: string[];
      resourcePriorities: string[];
      uncertaintyAndLimits: string;
    };

    const validation = validateGeminiGrounding(parsed, {
      metrics,
      params,
      sectors,
      units,
    });

    return {
      ok: true,
      entry: {
        id: `GEM-${crypto.randomUUID().slice(0, 8)}`,
        providerId: 'gemini_server',
        providerName: 'Gemini Analytical Brief',
        createdAt: new Date().toISOString(),
        focusTopic,
        dataOrigin: 'gemini_live',
        modelUsed: 'gemini-helium',
        executiveSummary: parsed.executiveSummary,
        riskDrivers: parsed.riskDrivers ?? [],
        containmentRecommendations: parsed.containmentRecommendations ?? [],
        resourcePriorities: parsed.resourcePriorities ?? [],
        uncertaintyAndLimits: parsed.uncertaintyAndLimits,
        validation,
        contextSnapshot: {
          tick: metrics.tick,
          activeCells: metrics.burningCells,
          totalAffectedHa: metrics.totalAffectedHa,
          windDirectionDeg: params.windDirectionDeg,
          windSpeedKmh: params.windSpeedKmh,
          humidityPct: params.humidityPct,
        },
      },
    };
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Unknown upstream AI error';
    return {
      ok: false,
      errorCode: 'GEMINI_REQUEST_FAILED',
      errorMessage: `Gemini analysis request failed: ${message}`,
    };
  }
}
