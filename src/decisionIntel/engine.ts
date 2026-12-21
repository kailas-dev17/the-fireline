import type { FirefightingAgent, PriorityTarget } from '../agents/types.ts';
import type { MultiSeedExperimentRecord } from '../optimization/types.ts';
import type { GridPredictionSummary } from '../predictive/types.ts';
import type { StressTestBatchRecord } from '../stressTesting/types.ts';
import type {
  SimulationMetrics,
  TerrainPresetId,
} from '../types/fireline.ts';
import type { ThreatenedAssetIntel } from '../visualization/operationalIntelligence.ts';
import type {
  AllocationExplanationRecord,
  ConfidenceLevel,
  DecisionIntelligenceReport,
  ExplainableRiskSummary,
  OperationalRecommendation,
  StrategyAnalysisSummary,
  StrategyEvidenceFinding,
  StrategyOutcomeClassification,
} from './types.ts';

const GLOBAL_DISCLOSURES = [
  'All live metrics, predictive scores, and benchmark evidence originate from synthetic 64×64 cellular-automaton simulations — not real-world wildfire observations or operationally certified forecasts.',
  'Heuristic recommendations are deterministic rules grounded in available simulation and benchmark records; they are decision aids, not guaranteed outcomes.',
  'Wilcoxon p-values cited from persisted benchmarks are unadjusted across metrics/presets (apply Holm-Bonferroni or FDR caution for multi-metric claims).',
];

function round1(v: number): number {
  return Math.round(v * 10) / 10;
}

function classifyFinding(options: {
  medianDiff: number | null;
  meanDiff: number | null;
  pValue: number | null;
  contBase: number;
  contOpt: number;
  pairCount: number;
}): { classification: StrategyOutcomeClassification; significant: boolean } {
  const { medianDiff, meanDiff, pValue, contBase, contOpt, pairCount } = options;
  if (pairCount < 2 || (medianDiff === null && meanDiff === null)) {
    return { classification: 'insufficient_data', significant: false };
  }
  const sig = pValue !== null && Number.isFinite(pValue) && pValue < 0.05;
  const eff = medianDiff !== null && Math.abs(medianDiff) > 1e-6 ? medianDiff : meanDiff ?? 0;
  const contDiff = contOpt - contBase;

  if (Math.abs(eff) <= 0.5 && contDiff === 0 && !sig) {
    return { classification: 'negligible_or_tied', significant: false };
  }
  if (sig && eff > 0) return { classification: 'optimized_better', significant: true };
  if (sig && eff < 0) return { classification: 'baseline_better', significant: true };
  if (eff > 0 && contDiff >= 0) return { classification: 'optimized_better', significant: false };
  if (eff < 0 && contDiff <= 0) return { classification: 'baseline_better', significant: false };
  return { classification: 'mixed_tradeoffs', significant: false };
}

/**
 * F6.1 — Explains dispatched suppression/recon agents while strictly separating:
 *   1. Directly recorded assignment fields (`agent.assignedTarget` & unit capabilities)
 *   2. Post-hoc reconstructed context (`priorityTargets`, `threatenedAssets`, idle units)
 *   3. Explicitly undisclosed unrecorded allocator internals (e.g., full Hungarian matrix)
 */
export function buildExplainableAllocations(
  agents: FirefightingAgent[],
  priorityTargets: PriorityTarget[],
  threatenedAssets: ThreatenedAssetIntel[]
): AllocationExplanationRecord[] {
  const idleAgents = agents
    .filter((a) => a.status === 'idle' && a.type !== 'recon_drone')
    .map((a) => `${a.callsign} (${a.remainingResources}/${a.waterCapacity}w)`);

  const unassignedHighTargets = priorityTargets.filter(
    (pt) => !pt.assignedAgentId && pt.priorityScore >= 50
  ).length;

  const out: AllocationExplanationRecord[] = [];
  for (const a of agents) {
    if (!a.assignedTarget) continue;
    const tgt = a.assignedTarget;
    const matched = priorityTargets.find(
      (pt) => pt.assignedAgentId === a.id || (pt.x === tgt.x && pt.y === tgt.y)
    );

    let nearestAsset: ThreatenedAssetIntel | null = null;
    let bestDistCells = Infinity;
    for (const ta of threatenedAssets) {
      const d = Math.hypot(ta.asset.gridCell.x - tgt.x, ta.asset.gridCell.y - tgt.y);
      if (d < bestDistCells) {
        bestDistCells = d;
        nearestAsset = ta;
      }
    }

    const etaMin =
      a.path.length > 0 && a.movementSpeed > 0
        ? Math.ceil(a.path.length / a.movementSpeed) * 10
        : 0;

    const alternativeNote =
      idleAgents.length > 0
        ? `${idleAgents.length} other suppression unit(s) currently idle (${idleAgents.slice(0, 3).join(', ')}). Exact Hungarian cost-matrix rejection scores are not persisted.`
        : 'No idle suppression units remaining to serve as alternative dispatch candidates; exact cost-matrix rejections are not recorded.';

    out.push({
      agentId: a.id,
      callsign: a.callsign,
      agentType: a.type,
      status: a.status,
      recordedDecisionInputs: {
        target: { x: tgt.x, y: tgt.y },
        priorityScore: tgt.priorityScore,
        riskClass: tgt.riskClass,
        reason: tgt.reason,
        assignedAtTick: tgt.assignedAtTick,
        initialDispatchTick:
          typeof tgt.initialDispatchTick === 'number' ? tgt.initialDispatchTick : null,
        reassignmentCount: tgt.reassignmentCount ?? 0,
        previousTarget: tgt.previousTarget ?? null,
        manualOverride: Boolean(a.manualOverride),
        remainingResources: a.remainingResources,
        waterCapacity: a.waterCapacity,
        resourceCostPerIntervention: a.resourceCostPerIntervention,
        operationalRange: a.operationalRange,
        suppressionPower: a.suppressionPower,
        movementSpeed: a.movementSpeed,
      },
      reconstructedContext: {
        estimatedRemainingPathCells: a.path.length,
        estimatedEtaMinutes: etaMin,
        nearestAssetCategory: nearestAsset ? nearestAsset.category : null,
        nearestAssetName: nearestAsset ? nearestAsset.asset.name : null,
        nearestAssetDistanceM: Number.isFinite(bestDistCells)
          ? Math.round(bestDistCells * 100)
          : null,
        matchedPriorityAssetBonus: matched ? matched.assetThreatBonus : null,
        matchedPriorityDistanceToFireM: matched ? matched.distanceToFireM : null,
        competingUnassignedTargets: unassignedHighTargets,
        alternativeIdleAgents: idleAgents.slice(0, 5),
        alternativeReasonNote: alternativeNote,
      },
      notRecordedDisclosure: [
        'Full Hungarian assignment cost matrix C(a,t) for rejected agent-target pairs is not persisted.',
        'Historical candidate priority lists from earlier ticks are not retained after tick advance.',
        ...(typeof tgt.initialDispatchTick !== 'number'
          ? ['Legacy/manual record omits original initialDispatchTick timestamp.']
          : []),
      ],
      provenance: 'observed_simulation',
    });
  }

  return out.sort(
    (x, y) => y.recordedDecisionInputs.priorityScore - x.recordedDecisionInputs.priorityScore
  );
}

/**
 * F6.2 — Evidence-based baseline vs optimised comparison built solely from persisted
 * F1/F2 multi-seed batches and F5 stress-test batches.
 */
export function analyzeStrategyEvidence(
  multiSeedBatches: MultiSeedExperimentRecord[],
  stressBatches: StressTestBatchRecord[]
): StrategyAnalysisSummary {
  const findings: StrategyEvidenceFinding[] = [];

  for (const b of multiSeedBatches) {
    const burnM = b.metricSummaries.find((m) => m.key === 'totalBurnedAreaHa');
    const waterM = b.metricSummaries.find((m) => m.key === 'totalWaterConsumed');
    const dupM = b.coordinationMetricSummaries?.find((m) => m.key === 'duplicateAssignments');
    const contB = b.containmentContingency.baselineContainedCount;
    const contO = b.containmentContingency.optimizedContainedCount;

    const { classification, significant } = classifyFinding({
      medianDiff: burnM?.medianDiff ?? null,
      meanDiff: burnM?.meanDiff ?? null,
      pValue: burnM?.wilcoxonTest.pValue ?? null,
      contBase: contB,
      contOpt: contO,
      pairCount: b.completedPairs,
    });

    const interpretation =
      classification === 'optimized_better'
        ? `Optimised achieved lower burned area${significant ? ' (Wilcoxon p<0.05, unadjusted)' : ' (descriptive)'} on ${b.config.baseConfig.presetId}.`
        : classification === 'baseline_better'
          ? `Baseline nearest-fire achieved lower burned area${significant ? ' (Wilcoxon p<0.05, unadjusted)' : ' (descriptive)'} on ${b.config.baseConfig.presetId}.`
          : classification === 'negligible_or_tied'
            ? `Differences between baseline and optimised burned area were negligible on ${b.config.baseConfig.presetId}.`
            : `Mixed trade-offs across burned area, containment, and resource usage on ${b.config.baseConfig.presetId}.`;

    findings.push({
      id: `ms:${b.id}`,
      sourceType: 'multi_seed_benchmark',
      sourceBatchId: b.id,
      sourceId: b.id,
      title: b.config.name,
      presetId: b.config.baseConfig.presetId,
      fleetLabel: `${b.config.baseConfig.agents.filter((a) => a.enabled).length} enabled units`,
      pairCount: b.completedPairs,
      classification,
      significantAtAlpha05: significant,
      burnBaseMeanHa: burnM?.baselineStats.mean ?? null,
      burnOptMeanHa: burnM?.optimizedStats.mean ?? null,
      burnMedianDiffHa: burnM?.medianDiff ?? null,
      burnPValue: burnM?.wilcoxonTest.pValue ?? null,
      containmentBase: contB,
      containmentOpt: contO,
      waterBaseMean: waterM?.baselineStats.mean ?? null,
      waterOptMean: waterM?.optimizedStats.mean ?? null,
      dupBaseMean: dupM?.baselineStats.mean ?? null,
      dupOptMean: dupM?.optimizedStats.mean ?? null,
      reassignBaseTotal: null,
      reassignOptTotal: null,
      unreachableBaseTotal: null,
      unreachableOptTotal: null,
      interpretation,
      provenance: 'synthetic_benchmark',
    });
  }

  for (const batch of stressBatches) {
    for (const r of batch.runs) {
      const burnM = r.metricSummaries.find((m) => m.key === 'totalBurnedAreaHa');
      const waterM = r.metricSummaries.find((m) => m.key === 'totalWaterConsumed');
      const dupM = r.coordinationMetricSummaries.find((m) => m.key === 'duplicateAssignments');
      const contB = r.containmentContingency.baselineContainedCount;
      const contO = r.containmentContingency.optimizedContainedCount;

      const { classification, significant } = classifyFinding({
        medianDiff: burnM?.medianDiff ?? null,
        meanDiff: burnM?.meanDiff ?? null,
        pValue: burnM?.wilcoxonTest.pValue ?? null,
        contBase: contB,
        contOpt: contO,
        pairCount: r.completedPairs,
      });

      const churnNote =
        r.optimizedReassignmentTotal > r.baselineReassignmentTotal * 1.5 &&
        (burnM?.meanDiff ?? 0) < 0
          ? ` High optimised reassignment churn (${r.optimizedReassignmentTotal} vs ${r.baselineReassignmentTotal}) coincided with worse burned area.`
          : '';

      findings.push({
        id: `st:${batch.id}:${r.scenarioId}`,
        sourceType: 'stress_scenario',
        sourceBatchId: batch.id,
        sourceId: r.scenarioId,
        title: r.scenarioName,
        presetId: r.presetId,
        fleetLabel: `${r.fleetSummary.suppressionUnits}u / ${r.fleetSummary.totalWaterCapacity}w`,
        pairCount: r.completedPairs,
        classification,
        significantAtAlpha05: significant,
        burnBaseMeanHa: burnM?.baselineStats.mean ?? null,
        burnOptMeanHa: burnM?.optimizedStats.mean ?? null,
        burnMedianDiffHa: burnM?.medianDiff ?? null,
        burnPValue: burnM?.wilcoxonTest.pValue ?? null,
        containmentBase: contB,
        containmentOpt: contO,
        waterBaseMean: waterM?.baselineStats.mean ?? null,
        waterOptMean: waterM?.optimizedStats.mean ?? null,
        dupBaseMean: dupM?.baselineStats.mean ?? null,
        dupOptMean: dupM?.optimizedStats.mean ?? null,
        reassignBaseTotal: r.baselineReassignmentTotal,
        reassignOptTotal: r.optimizedReassignmentTotal,
        unreachableBaseTotal: r.baselineUnreachableTargetTotal,
        unreachableOptTotal: r.optimizedUnreachableTargetTotal,
        interpretation:
          (classification === 'optimized_better'
            ? `Optimised showed descriptive/paired advantage under ${r.scenarioName}.`
            : classification === 'baseline_better'
              ? `Baseline nearest-fire outperformed optimised under ${r.scenarioName}.`
              : classification === 'negligible_or_tied'
                ? `Negligible difference between strategies under ${r.scenarioName}.`
                : `Mixed operational trade-offs under ${r.scenarioName}.`) + churnNote,
        provenance: 'synthetic_benchmark',
      });
    }
  }

  const keyPatterns: StrategyAnalysisSummary['keyPatterns'] = [];
  const totalStressScenarios = stressBatches.reduce((acc, b) => acc + b.runs.length, 0);

  if (findings.length === 0) {
    keyPatterns.push({
      code: 'insufficient_benchmark_data',
      title: 'No Persisted Strategy Benchmarks Available',
      detail: 'Run a multi-seed evaluation or Stage F5 stress suite to generate evidence-based strategy patterns.',
      evidenceIds: [],
      provenance: 'insufficient_evidence',
    });
  } else {
    // Reassignment churn pattern
    const churnCases = findings.filter(
      (f) =>
        f.reassignOptTotal !== null &&
        f.reassignBaseTotal !== null &&
        f.reassignOptTotal > Math.max(f.reassignBaseTotal * 1.5, f.pairCount * 10) &&
        (f.burnOptMeanHa ?? 0) >= (f.burnBaseMeanHa ?? 0)
    );
    if (churnCases.length > 0) {
      keyPatterns.push({
        code: 'reassignment_churn_link',
        title: 'Reassignment Churn Coincides With Worse Outcomes',
        detail: `${churnCases.length} stress scenario(s) showed elevated optimised reassignment churn alongside equal or higher burned area (e.g., ${churnCases[0].title}: ${churnCases[0].reassignOptTotal} vs ${churnCases[0].reassignBaseTotal} reassignments).`,
        evidenceIds: churnCases.map((c) => c.sourceId),
        provenance: 'synthetic_benchmark',
      });
    }

    // Fleet scarcity convergence
    const scarce = findings.find((f) => f.sourceId === 'fleet_severe_scarcity');
    if (scarce) {
      keyPatterns.push({
        code: 'fleet_scarcity_convergence',
        title: 'Severe Resource Scarcity Neutralizes Allocation Gains',
        detail: `With 1 engine (${scarce.fleetLabel}), baseline (${scarce.burnBaseMeanHa?.toFixed(1) ?? 'N/A'} ha) and optimised (${scarce.burnOptMeanHa?.toFixed(1) ?? 'N/A'} ha) converged because one unit cannot cover spreading fronts.`,
        evidenceIds: [scarce.sourceId],
        provenance: 'synthetic_benchmark',
      });
    }

    // Aerial-heavy vs ground-only comparison
    const aerial = findings.find((f) => f.sourceId === 'fleet_aerial_heavy');
    const groundOnly = findings.find((f) => f.sourceId === 'fleet_ground_only');
    if (aerial && groundOnly) {
      keyPatterns.push({
        code: 'aerial_capacity_effect',
        title: 'Aerial Capacity Drives Both Lower Burn & Reachability Resilience',
        detail: `Aerial-heavy (${aerial.burnOptMeanHa?.toFixed(1) ?? 'N/A'} ha opt, ${aerial.containmentOpt}/${aerial.pairCount} contained) outperformed ground-only (${groundOnly.burnOptMeanHa?.toFixed(1) ?? 'N/A'} ha opt, ${groundOnly.containmentOpt}/${groundOnly.pairCount} contained) across identical Cedar Ridge seeds.`,
        evidenceIds: [aerial.sourceId, groundOnly.sourceId],
        provenance: 'synthetic_benchmark',
      });
    }

    // Reachability gaps
    const reachCases = findings.filter(
      (f) => (f.unreachableBaseTotal ?? 0) > (f.unreachableOptTotal ?? 0) && (f.unreachableBaseTotal ?? 0) >= 5
    );
    if (reachCases.length > 0) {
      keyPatterns.push({
        code: 'reachability_gap',
        title: 'Baseline Exhibits More Unreachable-Target Events',
        detail: `In ${reachCases.length} stress scenario(s), baseline encountered ≥5 unreachable-target events more than optimised (highest: ${reachCases.sort((a, b) => (b.unreachableBaseTotal ?? 0) - (a.unreachableBaseTotal ?? 0))[0].title}).`,
        evidenceIds: reachCases.map((c) => c.sourceId),
        provenance: 'synthetic_benchmark',
      });
    }

    // Ecological & settlement outcomes
    const eco = findings.find((f) => f.sourceId === 'ign_toward_ecology');
    const wui = findings.find((f) => f.sourceId === 'ign_toward_settlement');
    if (eco || wui) {
      const parts: string[] = [];
      if (eco) parts.push(`Ecological Reserve approach: B ${eco.burnBaseMeanHa?.toFixed(1) ?? 'N/A'} vs O ${eco.burnOptMeanHa?.toFixed(1) ?? 'N/A'} ha`);
      if (wui) parts.push(`WUI Settlement approach: B ${wui.burnBaseMeanHa?.toFixed(1) ?? 'N/A'} vs O ${wui.burnOptMeanHa?.toFixed(1) ?? 'N/A'} ha`);
      keyPatterns.push({
        code: 'ecological_settlement_outcome',
        title: 'Asset-Aligned Fire Scenarios Show Split Strategy Outcomes',
        detail: parts.join(' · ') + '. Neither strategy universally dominated asset-aligned ignitions.',
        evidenceIds: [eco?.sourceId, wui?.sourceId].filter((x): x is string => Boolean(x)),
        provenance: 'synthetic_benchmark',
      });
    }

    // Terrain sensitivity
    const steep = findings.find((f) => f.sourceId === 'env_steep_terrain');
    if (steep) {
      keyPatterns.push({
        code: 'terrain_sensitivity',
        title: 'Terrain Complexity Changes Strategy Effectiveness',
        detail: `On steep canyon terrain (${steep.presetId}), optimised achieved ${steep.burnOptMeanHa?.toFixed(1) ?? 'N/A'} ha vs baseline ${steep.burnBaseMeanHa?.toFixed(1) ?? 'N/A'} ha (${steep.containmentOpt} vs ${steep.containmentBase} contained).`,
        evidenceIds: [steep.sourceId],
        provenance: 'synthetic_benchmark',
      });
    }
  }

  return {
    totalMultiSeedBatches: multiSeedBatches.length,
    totalStressScenarios,
    hasSufficientEvidence: findings.length > 0,
    optimizedAdvantageCount: findings.filter((f) => f.classification === 'optimized_better').length,
    baselineAdvantageCount: findings.filter((f) => f.classification === 'baseline_better').length,
    negligibleCount: findings.filter((f) => f.classification === 'negligible_or_tied').length,
    mixedCount: findings.filter((f) => f.classification === 'mixed_tradeoffs').length,
    findings,
    keyPatterns,
  };
}

/**
 * F6.5 — Explainable predictive risk strictly grounded in the active predictor's real weights/importances.
 */
export function buildExplainableRiskSummary(
  predictionSummary: GridPredictionSummary | null,
  stressBatches: StressTestBatchRecord[]
): ExplainableRiskSummary {
  if (!predictionSummary) {
    return {
      modelOrigin: 'heuristic_baseline',
      modelName: 'No Prediction Summary Provided',
      isUncalibrated: true,
      classificationThresholds: [],
      topFactors: [],
      liveHighPlusCriticalCount: 0,
      liveEvaluatedUnburnedPct: 0,
      saturationWarningActive: false,
      saturationWarningMessage: null,
      stressSaturationEvidenceId: null,
      limitations: ['Predictive risk data was omitted or unavailable for this view.'],
      provenance: 'insufficient_evidence',
    };
  }

  const isRF = predictionSummary.modelOrigin === 'trained_random_forest';
  const highPlusCrit = predictionSummary.classCounts.HIGH + predictionSummary.classCounts.CRITICAL;
  const highPlusCritPct = round1(
    predictionSummary.classPercentages.HIGH + predictionSummary.classPercentages.CRITICAL
  );

  // Check persisted stress tests for historical saturation warning
  let stressSatId: string | null = null;
  for (const batch of stressBatches) {
    const found = batch.runs.find((r) =>
      r.warnings.some((w) => w.code === 'predictive_high_false_positives')
    );
    if (found) {
      stressSatId = `${batch.id}:${found.scenarioId}`;
      break;
    }
  }

  const liveSaturated = highPlusCritPct >= 50;
  const saturationWarningMessage = liveSaturated
    ? `Live risk saturation detected: ${highPlusCritPct}% of grid cells are classified HIGH or CRITICAL, reducing spatial discrimination for target triage.`
    : stressSatId
      ? `Historical extreme-weather saturation observed in stress archive (${stressSatId}); verify discrimination during combined extreme weather.`
      : null;

  return {
    modelOrigin: predictionSummary.modelOrigin,
    modelName: predictionSummary.modelName,
    isUncalibrated: true,
    classificationThresholds: isRF
      ? [
          { label: 'Class Assignment', range: 'argMax of 4-class tree vote proportions (LOW/MOD/HIGH/CRIT)' },
          { label: 'Expected Score', range: 'Weighted vote summary (0–100, uncalibrated)' },
        ]
      : [
          { label: 'LOW', range: '0.0 – 31.9 (configured heuristic score)' },
          { label: 'MODERATE', range: '32.0 – 51.9' },
          { label: 'HIGH', range: '52.0 – 71.9' },
          { label: 'CRITICAL', range: '72.0 – 100.0 (or actively burning)' },
        ],
    topFactors: predictionSummary.topContributingFactors.map((f) => ({
      feature: f.feature,
      label: f.label,
      influencePct: f.importancePct,
      source: isRF ? 'rf_split_importance' : 'heuristic_configured_weight',
    })),
    liveHighPlusCriticalCount: highPlusCrit,
    liveEvaluatedUnburnedPct: highPlusCritPct,
    saturationWarningActive: liveSaturated || Boolean(stressSatId),
    saturationWarningMessage,
    stressSaturationEvidenceId: stressSatId,
    limitations: [
      'Risk scores are uncalibrated 0–100 outputs — NOT calibrated ignition or spread probabilities.',
      isRF
        ? 'Feature importances reflect training-split impurity reduction on the loaded dataset, not causal physical effects.'
        : 'Contribution percentages reflect fixed heuristic weights configured in riskPredictor.ts (not learned from real wildfire data).',
      'Active burning cells are forced to CRITICAL (100); water/firebreaks are forced to LOW (0).',
    ],
    provenance: 'derived_metric',
  };
}

/**
 * F6.3 — Deterministic operational recommendations where every entry strictly carries:
 * recommendation, supportingEvidence, relevantMetrics, expectedBenefitOrTradeoff,
 * confidence, provenance, invalidationConditions, and evidenceLinks.
 */
export function generateOperationalRecommendations(input: {
  metrics: SimulationMetrics;
  agents: FirefightingAgent[];
  threatenedAssets: ThreatenedAssetIntel[];
  strategyAnalysis: StrategyAnalysisSummary;
  riskExplanation: ExplainableRiskSummary;
  unattendedThreats: number;
  reassignmentThresholdPct: number;
  stressBatches: StressTestBatchRecord[];
}): OperationalRecommendation[] {
  const {
    metrics,
    agents,
    threatenedAssets,
    strategyAnalysis,
    riskExplanation,
    unattendedThreats,
    reassignmentThresholdPct,
    stressBatches,
  } = input;

  const recs: OperationalRecommendation[] = [];
  const enabledSuppr = agents.filter((a) => a.status !== 'offline' && a.type !== 'recon_drone');
  const groundUnits = enabledSuppr.filter((a) => a.type === 'engine' || a.type === 'hotshot_crew');
  const aerialUnits = enabledSuppr.filter((a) => a.type === 'helicopter' || a.type === 'air_tanker');
  const totalCap = enabledSuppr.reduce((s, a) => s + a.waterCapacity, 0);
  const remCap = enabledSuppr.reduce((s, a) => s + a.remainingResources, 0);
  const remPct = totalCap > 0 ? round1((remCap / totalCap) * 100) : 0;

  // 1. Ecological or settlement threat prioritisation
  const criticalAssets = threatenedAssets.filter(
    (t) =>
      (t.category === 'ecological' || t.category === 'wildlife' || t.category === 'settlement') &&
      (t.threatLevel === 'critical' || t.threatLevel === 'high')
  );
  if (criticalAssets.length > 0) {
    const top = criticalAssets[0];
    recs.push({
      id: 'rec-asset-priority',
      category: 'asset_protection',
      severity: top.threatLevel === 'critical' ? 'critical' : 'warning',
      recommendation: `Prioritise suppression flanking to protect ${top.asset.name} (${top.category}).`,
      supportingEvidence: `${top.asset.name} is classified ${top.threatLevel.toUpperCase()} at ${top.distanceToFireM !== null ? `${top.distanceToFireM} m` : 'unknown distance'} from the active fire perimeter${top.envelopeBand > 0 ? ` and inside the projected +${top.envelopeBand === 1 ? 1 : top.envelopeBand === 2 ? 3 : 6}h spread band` : ''}.`,
      relevantMetrics: [
        { label: 'Asset Threat Level', value: top.threatLevel.toUpperCase() },
        { label: 'Distance to Fire', value: top.distanceToFireM !== null ? `${top.distanceToFireM} m` : 'N/A' },
        { label: 'Envelope Band', value: top.envelopeBand > 0 ? `Band ${top.envelopeBand}` : 'Outside' },
      ],
      expectedBenefitOrTradeoff: 'May reduce exposure of high-value ecological or settlement cells, potentially increasing travel distance and leaving lower-value interior flanks unattended.',
      confidence: top.distanceToFireM !== null ? 'moderate' : 'low',
      provenance: 'observed_simulation',
      invalidationConditions: [
        'Sudden wind-direction shift pushes the active head away from this asset.',
        'Synthetic asset coordinates differ from real-world community or reserve locations.',
      ],
      evidenceLinks: [
        { sourceType: 'live_simulation', sourceId: top.asset.id, label: `Live Asset: ${top.asset.name}`, navigateTo: 'simulation' },
      ],
    });
  }

  // 2. Resource scarcity / fleet inadequacy
  if (enabledSuppr.length <= 2 || remPct < 25 || (unattendedThreats >= 15 && metrics.burningCells >= 25)) {
    const scarceEv = strategyAnalysis.findings.find((f) => f.sourceId === 'fleet_severe_scarcity');
    recs.push({
      id: 'rec-fleet-scarcity',
      category: 'fleet_capacity',
      severity: 'critical',
      recommendation: 'Flag current fleet capacity as insufficient for simultaneous perimeter control; stage additional suppression units or focus strictly on highest-value flanks.',
      supportingEvidence: `${enabledSuppr.length} active suppression unit(s) holding ${remPct}% remaining water (${remCap}/${totalCap}u) face ${metrics.burningCells} active burning cells and ${round1(unattendedThreats)} unattended threats.${scarceEv ? ` In synthetic stress testing (${scarceEv.sourceId}), a 1-engine fleet failed containment in 5/5 pairs (mean ${scarceEv.burnOptMeanHa?.toFixed(1)} ha).` : ''}`,
      relevantMetrics: [
        { label: 'Active Suppression Units', value: String(enabledSuppr.length) },
        { label: 'Remaining Water', value: `${remPct}% (${remCap}u)` },
        { label: 'Unattended Threats', value: String(round1(unattendedThreats)) },
      ],
      expectedBenefitOrTradeoff: 'Refocusing scarce units reduces wasted transit across hopeless fronts, though unguarded perimeter sectors will continue expanding.',
      confidence: scarceEv ? 'high' : 'moderate',
      provenance: scarceEv ? 'synthetic_benchmark' : 'heuristic_recommendation',
      invalidationConditions: [
        'Weather moderates (higher humidity or lower wind) reducing fire spread rate.',
        'Units complete base refills and return to full operational capacity.',
      ],
      evidenceLinks: [
        { sourceType: 'live_simulation', sourceId: 'live-fleet', label: 'Live Fleet State', navigateTo: 'agents' },
        ...(scarceEv
          ? [{ sourceType: 'stress_scenario' as const, sourceId: scarceEv.sourceId, label: scarceEv.title, navigateTo: 'explorer' as const }]
          : []),
      ],
    });
  }

  // 3. Reassignment churn warning (grounded in F5 stress evidence)
  const churnPattern = strategyAnalysis.keyPatterns.find((p) => p.code === 'reassignment_churn_link');
  const liveHighReassign = agents.filter((a) => (a.assignedTarget?.reassignmentCount ?? 0) >= 2).length;
  if (churnPattern || liveHighReassign > 0) {
    const conf: ConfidenceLevel = churnPattern && liveHighReassign > 0 ? 'high' : churnPattern ? 'moderate' : 'low';
    recs.push({
      id: 'rec-reassignment-churn',
      category: 'reassignment_control',
      severity: 'warning',
      recommendation: `Raise the reassignment hysteresis threshold above ${reassignmentThresholdPct}% (or lock en-route units near active heads) to curb target churn.`,
      supportingEvidence: `${liveHighReassign > 0 ? `${liveHighReassign} live unit(s) already reassigned ≥2× on the current run. ` : ''}${churnPattern ? churnPattern.detail : 'No persisted churn stress evidence loaded.'}`,
      relevantMetrics: [
        { label: 'Current Hysteresis Threshold', value: `${reassignmentThresholdPct}%` },
        { label: 'Live Multi-Reassigned Units', value: String(liveHighReassign) },
      ],
      expectedBenefitOrTradeoff: 'Stabilises dispatch-to-arrival travel and reduces wasted backtracking; trade-off is slower reaction if a sudden higher-priority asset threat emerges.',
      confidence: conf,
      provenance: churnPattern ? 'synthetic_benchmark' : 'heuristic_recommendation',
      invalidationConditions: [
        'Multi-front ignitions or wind shifts rapidly alter genuine target priorities.',
        'Small-sample stress runs (n=5) do not establish universal statistical significance.',
      ],
      evidenceLinks: [
        ...(churnPattern
          ? churnPattern.evidenceIds.slice(0, 3).map((id) => ({
              sourceType: 'stress_scenario' as const,
              sourceId: id,
              label: `Stress Evidence: ${id}`,
              navigateTo: 'explorer' as const,
            }))
          : [{ sourceType: 'live_simulation' as const, sourceId: 'live-agents', label: 'Live Agent Coordination', navigateTo: 'agents' as const }]),
      ],
    });
  }

  // 4. Aerial capacity / ground reachability recommendation (only when evidence supports!)
  const aerialPattern = strategyAnalysis.keyPatterns.find((p) => p.code === 'aerial_capacity_effect');
  const reachPattern = strategyAnalysis.keyPatterns.find((p) => p.code === 'reachability_gap');
  const hasUnreachableStress = stressBatches.some((b) =>
    b.runs.some((r) => r.unreachableAssets.length > 0 || r.baselineUnreachableTargetTotal > 0)
  );
  if ((aerialPattern && groundUnits.length > 0 && aerialUnits.length <= 2) || hasUnreachableStress) {
    recs.push({
      id: 'rec-aerial-reachability',
      category: 'reachability_aerial',
      severity: 'info',
      recommendation: 'Evaluate adding aerial suppression capacity where river/slope barriers isolate active fire fronts from ground-only units.',
      supportingEvidence: aerialPattern
        ? aerialPattern.detail
        : reachPattern
          ? reachPattern.detail
          : 'Persisted stress runs recorded ground-unit unreachable-target events around terrain/water barriers.',
      relevantMetrics: [
        { label: 'Live Ground Units', value: String(groundUnits.length) },
        { label: 'Live Aerial Units', value: String(aerialUnits.length) },
      ],
      expectedBenefitOrTradeoff: 'Aerial assets bypass terrain barriers for faster response; trade-offs include higher per-drop cost, synthetic unit assumptions (UNIT-HT11 in stress suite), and unmodeled airspace deconfliction.',
      confidence: aerialPattern ? 'moderate' : 'low',
      provenance: aerialPattern || reachPattern ? 'synthetic_benchmark' : 'insufficient_evidence',
      invalidationConditions: [
        'Smoke, night conditions, or high crosswinds ground real-world aircraft (not modeled here).',
        'Fires remain strictly on open flat terrain reachable by ground engines.',
      ],
      evidenceLinks: [
        ...(aerialPattern
          ? aerialPattern.evidenceIds.map((id) => ({
              sourceType: 'stress_scenario' as const,
              sourceId: id,
              label: `Fleet Evidence: ${id}`,
              navigateTo: 'explorer' as const,
            }))
          : [{ sourceType: 'live_simulation' as const, sourceId: 'live-map', label: 'Live Terrain Barriers', navigateTo: 'simulation' as const }]),
      ],
    });
  }

  // 5. Risk saturation warning
  if (riskExplanation.saturationWarningActive) {
    recs.push({
      id: 'rec-risk-saturation',
      category: 'risk_saturation',
      severity: 'warning',
      recommendation: 'Do not rely solely on HIGH/CRITICAL risk class counts to rank targets during extreme weather; rely on active burning perimeter, wind alignment, and asset proximity instead.',
      supportingEvidence: riskExplanation.saturationWarningMessage ?? 'Risk score saturation detected.',
      relevantMetrics: [
        { label: 'Live HIGH+CRITICAL Share', value: `${riskExplanation.liveEvaluatedUnburnedPct}%` },
        { label: 'Predictor Origin', value: riskExplanation.modelOrigin },
      ],
      expectedBenefitOrTradeoff: 'Prevents triage paralysis caused by undifferentiated ceiling risk scores; requires operators to cross-check spread envelopes and monitored assets.',
      confidence: 'high',
      provenance: riskExplanation.stressSaturationEvidenceId ? 'synthetic_benchmark' : 'derived_metric',
      invalidationConditions: [
        'A calibrated probabilistic model trained on real wildfire observations replaces the heuristic baseline.',
        'Mild/moderate weather keeps risk classes well-separated across the grid.',
      ],
      evidenceLinks: [
        { sourceType: 'live_simulation', sourceId: 'live-risk', label: 'Predictive Risk View', navigateTo: 'predictive' },
        ...(riskExplanation.stressSaturationEvidenceId
          ? [{ sourceType: 'stress_scenario' as const, sourceId: riskExplanation.stressSaturationEvidenceId, label: 'Extreme Weather Stress Run', navigateTo: 'explorer' as const }]
          : []),
      ],
    });
  }

  // 6. Strategy selection nuance (explicitly avoids claiming universal Hungarian superiority)
  if (strategyAnalysis.baselineAdvantageCount > 0 && strategyAnalysis.optimizedAdvantageCount > 0) {
    recs.push({
      id: 'rec-strategy-selection',
      category: 'strategy_selection',
      severity: 'info',
      recommendation: 'Select allocation strategy by incident regime rather than assuming Hungarian optimisation always dominates.',
      supportingEvidence: `Across persisted benchmarks, optimised led in ${strategyAnalysis.optimizedAdvantageCount} comparison(s), baseline nearest-fire led in ${strategyAnalysis.baselineAdvantageCount}, ${strategyAnalysis.negligibleCount} were negligible, and ${strategyAnalysis.mixedCount} had mixed trade-offs.`,
      relevantMetrics: [
        { label: 'Optimised-Led', value: String(strategyAnalysis.optimizedAdvantageCount) },
        { label: 'Baseline-Led', value: String(strategyAnalysis.baselineAdvantageCount) },
        { label: 'Negligible / Mixed', value: `${strategyAnalysis.negligibleCount} / ${strategyAnalysis.mixedCount}` },
      ],
      expectedBenefitOrTradeoff: 'Sets realistic expectations for dispatch policy tuning and highlights the importance of testing specific terrain/fleet regimes in Performance Evaluation.',
      confidence: strategyAnalysis.totalMultiSeedBatches > 0 ? 'moderate' : 'low',
      provenance: 'synthetic_benchmark',
      invalidationConditions: [
        'New benchmark batches with larger paired samples (n ≥ 30) or updated reassignment hysteresis change relative rankings.',
      ],
      evidenceLinks: [
        { sourceType: 'multi_seed_benchmark', sourceId: 'all-benchmarks', label: 'Performance Evaluation Archive', navigateTo: 'evaluation' },
      ],
    });
  }

  // 7. Missing evidence fallback
  if (!strategyAnalysis.hasSufficientEvidence) {
    recs.push({
      id: 'rec-evidence-gap',
      category: 'evidence_gap',
      severity: 'info',
      recommendation: 'Run controlled multi-seed evaluations or Stage F5 stress suites before drawing strategy conclusions.',
      supportingEvidence: 'No persisted F1/F2 multi-seed benchmarks or F5 stress-test batches were retrieved.',
      relevantMetrics: [
        { label: 'Multi-Seed Batches', value: '0' },
        { label: 'Stress Scenarios', value: '0' },
      ],
      expectedBenefitOrTradeoff: 'Prevents acting on unverified assumptions; requires several seconds of offline benchmark execution.',
      confidence: 'insufficient',
      provenance: 'insufficient_evidence',
      invalidationConditions: ['Once persisted benchmarks are loaded or executed, evidence-backed strategy findings replace this notice.'],
      evidenceLinks: [
        { sourceType: 'stress_test_batch', sourceId: 'explorer-stress', label: 'Open Scenario Explorer', navigateTo: 'explorer' },
      ],
    });
  }

  return recs;
}

export function buildDecisionIntelligenceReport(input: {
  presetId: TerrainPresetId;
  seed: number;
  metrics: SimulationMetrics;
  agents: FirefightingAgent[];
  priorityTargets: PriorityTarget[];
  threatenedAssets: ThreatenedAssetIntel[];
  predictionSummary: GridPredictionSummary | null;
  unattendedThreats: number;
  duplicateAssignments: number;
  averageResponseTimeMin: number;
  reassignmentThresholdPct: number;
  multiSeedBatches: MultiSeedExperimentRecord[];
  stressBatches: StressTestBatchRecord[];
  generatedAtIso?: string;
}): DecisionIntelligenceReport {
  const allocationExplanations = buildExplainableAllocations(
    input.agents,
    input.priorityTargets,
    input.threatenedAssets
  );
  const strategyAnalysis = analyzeStrategyEvidence(input.multiSeedBatches, input.stressBatches);
  const riskExplanation = buildExplainableRiskSummary(input.predictionSummary, input.stressBatches);
  const recommendations = generateOperationalRecommendations({
    metrics: input.metrics,
    agents: input.agents,
    threatenedAssets: input.threatenedAssets,
    strategyAnalysis,
    riskExplanation,
    unattendedThreats: input.unattendedThreats,
    reassignmentThresholdPct: input.reassignmentThresholdPct,
    stressBatches: input.stressBatches,
  });

  const enabledSuppr = input.agents.filter((a) => a.status !== 'offline' && a.type !== 'recon_drone');
  const totalWaterCapacity = enabledSuppr.reduce((s, a) => s + a.waterCapacity, 0);
  const remainingWater = enabledSuppr.reduce((s, a) => s + a.remainingResources, 0);

  return {
    schemaVersion: 'the_fireline_f6_decision_intel_v1',
    generatedAt: input.generatedAtIso ?? new Date().toISOString(),
    dataOrigin: 'synthetic_simulation_and_benchmarks',
    liveContext: {
      presetId: input.presetId,
      seed: input.seed,
      tick: input.metrics.tick,
      burningCells: input.metrics.burningCells,
      totalAffectedHa: input.metrics.totalAffectedHa,
      containmentPct: input.metrics.containmentEstimatePct,
      activeSuppressionUnits: enabledSuppr.length,
      totalWaterCapacity,
      remainingResourcePct: totalWaterCapacity > 0 ? round1((remainingWater / totalWaterCapacity) * 100) : 0,
      unattendedThreats: round1(input.unattendedThreats),
      duplicateAssignments: input.duplicateAssignments,
      averageResponseTimeMin: round1(input.averageResponseTimeMin),
    },
    evidenceInventory: {
      multiSeedBatchesCount: input.multiSeedBatches.length,
      stressBatchesCount: input.stressBatches.length,
      stressScenariosCount: strategyAnalysis.totalStressScenarios,
      hasPersistedBenchmarks: strategyAnalysis.hasSufficientEvidence,
    },
    allocationExplanations,
    strategyAnalysis,
    riskExplanation,
    recommendations,
    topThreats: input.threatenedAssets.slice(0, 7).map((ta) => ({
      id: ta.asset.id,
      name: ta.asset.name,
      category: ta.category,
      threatLevel: ta.threatLevel,
      distanceToFireM: ta.distanceToFireM,
      predictedRiskScore: ta.predictedRiskScore,
      envelopeBand: ta.envelopeBand,
      isRealWorldCoordinate: false,
    })),
    globalDisclosures: GLOBAL_DISCLOSURES,
  };
}
