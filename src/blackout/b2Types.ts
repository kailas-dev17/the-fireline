import type {
  BlackoutProvenance,
  ThermalPacketRecord,
  WeatherPacketRecord,
} from './types.ts';

export type PacketRejectionReason =
  | 'duplicate_packet_id'
  | 'missing_measurement'
  | 'invalid_value_range'
  | 'sentinel_value'
  | 'invalid_temporal'
  | 'invalid_cell_or_coord'
  | 'extreme_spike_anomaly';

export type ThermalEvidenceState =
  | 'no_observations'
  | 'insufficient_evidence'
  | 'no_fire_evidence'
  | 'ambiguous_or_low_thermal'
  | 'elevated_thermal_evidence'
  | 'strong_fire_evidence';

export type WeatherEvidenceState =
  | 'no_observations'
  | 'insufficient_evidence'
  | 'fused';

export type WeatherVariableKey =
  | 'temp_c'
  | 'humidity_pct'
  | 'wind_speed_ms'
  | 'wind_from_deg';

export interface SourceSampleStats {
  rawPacketCount: number;
  uniquePacketCount: number;
  duplicatePacketCount: number;
  validPacketCount: number;
  invalidPacketCount: number;
  missingMeasurementCount: number;
  delayedPacketCount: number;
  duplicateRate: number;
  invalidRate: number;
  missingRate: number;
  delayedRate: number;
  meanLatencySteps: number;
  maxLatencySteps: number;
  meanQualityHintValid: number | null;
  meanQualityHintInvalid: number | null;
}

export interface SourceTruthAgreementStats {
  recentWindowMatchedCount: number;
  burningSampleCount: number;
  affectedNotBurningSampleCount: number;
  coolSampleCount: number;
  meanThermalWhenBurningPct: number | null;
  meanThermalWhenAffectedOnlyPct: number | null;
  meanThermalWhenCoolPct: number | null;
  falsePositiveRate: number | null; // cool cell (affected_now=0) reported >= 45%
  falseNegativeRate: number | null; // burning cell (burning_now=1) reported < 45%
  separationPct: number | null; // meanBurning - meanCool
  consensusPairCount: number;
  consensusMeanAbsDiffPct: number | null;
  consensusConflictRateGt25: number | null;
}

export interface SourceReliabilityComponents {
  dataIntegrityScore: number; // [0, 1]
  completenessScore: number; // [0, 1]
  timelinessAndDedupScore: number; // [0, 1]
  empiricalTruthAgreementScore: number; // [0, 1]
  interSensorConsensusScore: number; // [0, 1]
}

export interface SourceReliabilityProfile {
  sourceId: string;
  sensorType: string;
  calibrationScenario: 'CAL01';
  sampleStats: SourceSampleStats;
  truthAgreement: SourceTruthAgreementStats;
  components: SourceReliabilityComponents;
  reliabilityScore: number; // [0.15, 0.98]
  qualityHintIsCalibratedProbability: false;
  qualityHintDiagnostics: {
    validVsInvalidHintGap: number | null;
    note: string;
  };
}

export interface SensorReliabilityModel {
  calibrationScenario: 'CAL01';
  calibratedCutoffs: number[];
  sources: Record<string, SourceReliabilityProfile>;
  defaultUnknownSourceReliability: number;
  weights: {
    dataIntegrity: number;
    completeness: number;
    timelinessAndDedup: number;
    empiricalTruthAgreement: number;
    interSensorConsensus: number;
  };
  methodology: string[];
  datasetProvenance: Pick<
    BlackoutProvenance,
    'datasetName' | 'dataOrigin' | 'sourceDirectory' | 'fileHashes'
  >;
}

export interface AssessedThermalPacket {
  packet: ThermalPacketRecord;
  accepted: boolean;
  rejectionReasons: PacketRejectionReason[];
  isDuplicateExcluded: boolean;
  isMissing: boolean;
  isExtremeOrInvalid: boolean;
  eventAgeSteps: number | null; // cutoffStep - event_step
  arrivalLatencySteps: number | null; // available_step - event_step
  temporalFreshness: number; // [0, 1]
  sourceReliability: number; // [0.15, 0.98]
  packetQualityScore: number; // [0, 1], distinct from source reliability
  rawQualityHint: number | null;
  effectiveWeight: number; // sourceReliability * packetQualityScore * temporalFreshness (0 if rejected)
}

export interface CellFreshnessMetrics {
  latestEventStep: number | null;
  earliestEventStep: number | null;
  minAgeSteps: number | null;
  weightedMeanAgeSteps: number | null;
  meanLatencySteps: number | null;
  freshnessScore: number; // [0, 1]
}

export interface CellConflictMetrics {
  hasConflict: boolean;
  spreadPct: number;
  weightedStdPct: number;
  conflictSeverity: number; // [0, 1]
  outlierPacketIds: string[];
  conflictingSources: string[];
}

export interface CellSourceContribution {
  sourceId: string;
  sourceReliability: number;
  observationCount: number;
  meanThermalPct: number;
  maxFreshness: number;
  weightShare: number;
}

export interface RejectedPacketProvenance {
  packetId: string;
  sourceOrStationId: string;
  rawValue: string;
  reasons: PacketRejectionReason[];
}

export interface CellThermalFusionResult {
  cellId: string;
  cellIndex: number;
  x: number;
  y: number;
  fusedThermalPct: number | null;
  rawWeightedMeanPct: number | null;
  evidenceState: ThermalEvidenceState;
  observationCount: number; // usable unique observations
  totalEligiblePacketCount: number;
  rejectedPacketCount: number;
  duplicatePacketCount: number;
  missingMeasurementCount: number;
  contributingSources: string[];
  sourceBreakdown: Record<string, CellSourceContribution>;
  confidence: number; // [0, 1]
  uncertainty: number; // [0, 1]
  freshness: CellFreshnessMetrics;
  conflict: CellConflictMetrics;
  provenance: {
    contributingPacketIds: string[];
    rejectedPackets: RejectedPacketProvenance[];
  };
}

export interface WeatherVariableFusionResult {
  variable: WeatherVariableKey;
  unit: 'C' | 'pct' | 'm/s' | 'deg';
  fusedValue: number | null;
  evidenceState: WeatherEvidenceState;
  observationCount: number;
  uniqueStationCount: number;
  rejectedCount: number;
  missingCount: number;
  duplicateCount: number;
  anomalyCandidateCount: number;
  confidence: number; // [0, 1]
  uncertainty: number; // [0, 1]
  spread: number | null; // weighted std (scalar) or circular std deg (wind_from_deg)
  circularResultantLength: number | null; // R in [0, 1] for wind_from_deg; null otherwise
  freshness: CellFreshnessMetrics;
  anomalyPacketIds: string[];
  contributingStationIds: string[];
  rejectedPackets: RejectedPacketProvenance[];
}

export interface WeatherFusionResult {
  scenarioId: string;
  cutoffStep: number;
  temperature: WeatherVariableFusionResult;
  humidity: WeatherVariableFusionResult;
  windSpeed: WeatherVariableFusionResult;
  windDirection: WeatherVariableFusionResult;
  totalEligiblePackets: number;
  uniquePackets: number;
  duplicatePackets: number;
  overallConfidence: number;
  overallUncertainty: number;
  notes: string[];
}

export interface CheckpointThermalSummary {
  totalCells: number;
  observedCellCount: number;
  unobservedCellCount: number;
  insufficientEvidenceCellCount: number;
  noFireEvidenceCellCount: number;
  ambiguousCellCount: number;
  elevatedThermalCellCount: number;
  strongFireCellCount: number;
  conflictedCellCount: number;
  meanConfidenceObserved: number;
  meanUncertaintyObserved: number;
  totalEligibleThermalPackets: number;
  totalUsableThermalObs: number;
  totalRejectedThermalObs: number;
  totalDuplicateThermalObs: number;
  totalMissingThermalObs: number;
}

export interface CheckpointFusionBundle {
  scenarioId: string;
  cutoffStep: number;
  cutoffMinute: number | null;
  calibrationScenario: 'CAL01';
  sourceReliabilityScores: Record<string, number>;
  thermalByCell: CellThermalFusionResult[];
  thermalSummary: CheckpointThermalSummary;
  weather: WeatherFusionResult;
  temporalIntegrity: {
    enforcedRule: 'available_step <= cutoff_step';
    excludedLateThermalCount: number;
    excludedLateWeatherCount: number;
    excludedInvalidTemporalCount: number;
    maxIncludedAvailableStep: number | null;
    verifiedNoLeakage: boolean;
  };
  provenance: {
    datasetName: 'THE BLACKOUT';
    dataOrigin: BlackoutProvenance['dataOrigin'];
    sourceDirectory: string | null;
    offlineCapable: true;
    blindGroundTruthAccessed: false;
  };
}

export interface AssessedWeatherPacketMeta {
  packet: WeatherPacketRecord;
  isDuplicateExcluded: boolean;
  hasStructuralError: boolean;
  structuralRejectionReasons: PacketRejectionReason[];
  eventAgeSteps: number | null;
  arrivalLatencySteps: number | null;
  temporalFreshness: number;
}
