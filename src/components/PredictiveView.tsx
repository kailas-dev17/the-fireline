import { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BrainCircuit,
  Database,
  Download,
  Info,
  Radar,
  Trash2,
  Upload,
} from 'lucide-react';
import { getMonitoredAssetsForPreset } from '../engine/simulationEngine';
import { buildEvaluationWarnings } from '../predictive/evaluation';
import { buildCsvSchemaTemplate, resolveUploadDatasetClassification } from '../predictive/preprocessing';
import { DEFAULT_RF_CONFIG } from '../predictive/randomForest';
import {
  evaluateCal01OodStatus,
  inspectCellPrediction,
  predictGridRisk,
} from '../predictive/riskPredictor';
import { Cal01ModelReportPanel } from './Cal01ModelReportPanel';
import {
  FEATURE_META,
  RISK_CLASSES,
  RISK_CLASS_COLORS,
  type DatasetClassification,
  type DatasetQualityReport,
  type FeatureVector,
  type GridPredictionSummary,
  type MissingValueStrategy,
  type RandomForestConfig,
  type RiskClass,
  type TrainedRandomForestModel,
} from '../predictive/types';
import { firelineApi } from '../lib/api';
import { degToCompass, formatSimDuration } from '../lib/formatters';
import type {
  EnvironmentalParams,
  FirefightingUnit,
  GridPoint,
  ProjectionEnvelopeSummary,
  SimulationGridData,
  SimulationMetrics,
} from '../types/fireline';
import { FireGridCanvas } from './FireGridCanvas';
import { BlackoutPredictivePanel } from './BlackoutPredictivePanel';

interface PredictiveViewProps {
  grid: SimulationGridData;
  riskField: Float32Array;
  envelopeGrid: Uint8Array;
  envelopeSummaries: ProjectionEnvelopeSummary[];
  params: EnvironmentalParams;
  metrics: SimulationMetrics;
  units: FirefightingUnit[];
  featureVectors: FeatureVector[];
  predictionSummary: GridPredictionSummary;
  trainedModel: TrainedRandomForestModel | null;
  datasetReport: DatasetQualityReport | null;
  onPredictiveStateChange: (next: {
    model?: TrainedRandomForestModel | null;
    datasetReport?: DatasetQualityReport | null;
    historicalGrid?: number[] | null;
  }) => void;
}

type PredictiveSubTab = 'map' | 'dataset' | 'model' | 'blackout';

const CLASS_TEXT_COLOR: Record<RiskClass, string> = {
  LOW: 'text-[#3ec481]',
  MODERATE: 'text-[#eab308]',
  HIGH: 'text-[#f97316]',
  CRITICAL: 'text-[#ef4444]',
};

export function PredictiveView({
  grid,
  riskField,
  envelopeGrid,
  envelopeSummaries,
  params,
  metrics,
  units,
  featureVectors,
  predictionSummary,
  trainedModel,
  datasetReport,
  onPredictiveStateChange,
}: PredictiveViewProps) {
  const [subTab, setSubTab] = useState<PredictiveSubTab>('map');
  const [selectedCell, setSelectedCell] = useState<GridPoint>({
    x: Math.min(63, grid.initialIgnition.x + 2),
    y: Math.min(63, grid.initialIgnition.y + 1),
  });
  const [rightMapMode, setRightMapMode] = useState<'fire' | 'envelope'>('fire');

  // Dataset upload state
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [missingStrategy, setMissingStrategy] = useState<MissingValueStrategy>('impute_median');
  const [uploadOrigin, setUploadOrigin] = useState<DatasetClassification>('unknown');
  const [pasteText, setPasteText] = useState('');
  const [pasteFormat, setPasteFormat] = useState<'csv' | 'json'>('csv');
  const [uploading, setUploading] = useState(false);
  const [datasetError, setDatasetError] = useState<string | null>(null);
  const [datasetMessage, setDatasetMessage] = useState<string | null>(null);

  // Random Forest training state
  const [rfConfig, setRfConfig] = useState<RandomForestConfig>({ ...DEFAULT_RF_CONFIG });
  const [training, setTraining] = useState(false);
  const [trainingCal01, setTrainingCal01] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [trainMessage, setTrainMessage] = useState<string | null>(null);
  const [mapSourceMode, setMapSourceMode] = useState<'active' | 'heuristic'>('active');

  const isTrained = predictionSummary.modelOrigin === 'trained_random_forest' && trainedModel !== null;
  const isCal01Model = isTrained && trainedModel.datasetClassification === 'blackout_cal01_calibration';
  const isPhase3Cal01 =
    isCal01Model &&
    trainedModel.cal01Report?.validationPipelineVersion === 'phase3_leakage_free_nested_v1';
  const showHeuristicComparison = isTrained && mapSourceMode === 'heuristic';

  const oodReport = useMemo(
    () => (isCal01Model ? evaluateCal01OodStatus(params, trainedModel) : null),
    [isCal01Model, params, trainedModel]
  );

  const heuristicComparisonSummary = useMemo(
    () => (showHeuristicComparison ? predictGridRisk(grid, featureVectors, null) : null),
    [showHeuristicComparison, grid, featureVectors]
  );

  const displayedSummary = heuristicComparisonSummary ?? predictionSummary;

  const cellInspection = useMemo(
    () =>
      inspectCellPrediction(
        selectedCell.x,
        selectedCell.y,
        grid,
        featureVectors,
        showHeuristicComparison ? null : trainedModel,
        { ambientTemperatureC: params.temperatureC }
      ),
    [selectedCell, grid, featureVectors, trainedModel, showHeuristicComparison, params.temperatureC]
  );

  async function processUpload(
    content: string,
    format: 'csv' | 'json',
    sourceName: string,
    declaredClassification: DatasetClassification = uploadOrigin
  ) {
    setUploading(true);
    setDatasetError(null);
    setDatasetMessage(null);
    const resolvedClassification = resolveUploadDatasetClassification({
      declaredClassification,
      sourceName,
      content,
    });
    try {
      const res = await firelineApi.uploadPredictiveDataset({
        content,
        format,
        sourceName,
        missingValueStrategy: missingStrategy,
        dataClassification: resolvedClassification,
      });
      onPredictiveStateChange({
        datasetReport: res.datasetReport,
        historicalGrid: res.historicalGrid,
      });
      setDatasetMessage(
        `Processed ${res.datasetReport.totalRows} rows from ${sourceName} (${res.datasetReport.validRows} valid, ${res.datasetReport.repairedRows} repaired, ${res.datasetReport.rejectedRows} rejected · classification: ${res.datasetReport.dataClassification}).`
      );
    } catch (err) {
      setDatasetError(err instanceof Error ? err.message : 'Failed to process dataset.');
    } finally {
      setUploading(false);
    }
  }

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const isJson = file.name.toLowerCase().endsWith('.json');
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      void processUpload(text, isJson ? 'json' : 'csv', file.name, uploadOrigin);
    };
    reader.readAsText(file);
    e.target.value = '';
  }

  function handleDownloadTemplate() {
    const csv = buildCsvSchemaTemplate();
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'fireline_dataset_schema_template.csv';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  async function handleTrainModel() {
    setTraining(true);
    setTrainError(null);
    setTrainMessage(null);
    try {
      const res = await firelineApi.trainRandomForest(rfConfig);
      onPredictiveStateChange({ model: res.model });
      setTrainMessage(
        `Trained ${res.model.name} on ${res.model.evaluation.trainCount} rows and evaluated on ${res.model.evaluation.testCount} held-out test rows (Accuracy ${(res.model.evaluation.accuracy * 100).toFixed(1)}%). Model saved on backend.`
      );
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : 'Training failed.');
    } finally {
      setTraining(false);
    }
  }

  async function handleTrainCal01() {
    setTrainingCal01(true);
    setTrainError(null);
    setTrainMessage(null);
    try {
      const res = await firelineApi.trainCal01RandomForest();
      onPredictiveStateChange({
        model: res.model,
        datasetReport: res.datasetReport,
        historicalGrid: null,
      });
      setMapSourceMode('active');
      const loco = res.model.cal01Report?.loco.pooledOof;
      const fwd3 = res.model.cal01Report?.forwardThreeWay;
      setTrainMessage(
        `Trained ${res.model.name} (${res.model.id}) on ${res.model.cal01Report?.cohortSize.toLocaleString() ?? '12,520'} CAL01 rows in ${(res.durationMs / 1000).toFixed(1)}s. Nested LOCO HIGH PR-AUC ${loco ? loco.highBinary.prAuc.toFixed(3) : 'N/A'}, Macro-F1 ${loco ? (loco.macroF1 * 100).toFixed(1) : 'N/A'}% (3/4 classes)${fwd3 ? `, untouched test CP ${fwd3.testCheckpoint} HIGH PR-AUC ${fwd3.testMetrics.highBinary.prAuc.toFixed(3)}` : ''}. Saved on backend.`
      );
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : 'CAL01 Phase 3 Random Forest training failed.');
    } finally {
      setTrainingCal01(false);
    }
  }

  async function handleClearModel() {
    try {
      await firelineApi.clearPredictiveModel();
      onPredictiveStateChange({ model: null });
      setMapSourceMode('active');
      setTrainMessage('Saved Random Forest model cleared. Reverted to transparent heuristic baseline.');
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : 'Unable to clear model.');
    }
  }

  async function handleClearDataset() {
    try {
      await firelineApi.clearPredictiveDataset();
      onPredictiveStateChange({ model: null, datasetReport: null, historicalGrid: null });
      setDatasetMessage('Uploaded dataset and any trained model cleared.');
    } catch (err) {
      setDatasetError(err instanceof Error ? err.message : 'Unable to clear dataset.');
    }
  }

  const assetRows = getMonitoredAssetsForPreset(grid.presetId).map((asset) => {
    const idx = asset.gridCell.y * grid.size + asset.gridCell.x;
    const rc = RISK_CLASSES[displayedSummary.riskClassGrid[idx] ?? 0];
    const score = Math.round(displayedSummary.riskScoreGrid[idx] ?? 0);
    const dist = Math.round(featureVectors[idx]?.distanceToFireM ?? 0);
    return { ...asset, riskClass: rc, riskScore: score, distanceMeters: dist };
  }).sort((a, b) => b.riskScore - a.riskScore);

  return (
    <div className="space-y-6">
      {/* Honest Model Origin Banner (FIRELINE Heuristic / Random Forest tabs only) */}
      {subTab !== 'blackout' && (
        <div
          className={`flex flex-wrap items-start justify-between gap-3 rounded-sm border px-4 py-3 text-xs ${
            isTrained
              ? 'border-[#28a366]/35 bg-[#0c1612] text-[#c3e9d6]'
              : 'border-[#e59834]/35 bg-[#17120a] text-[#f2d092]'
          }`}
        >
          <div className="flex items-start gap-2.5 max-w-4xl">
            <Info className={`mt-0.5 h-4 w-4 shrink-0 ${isTrained ? 'text-[#3ec481]' : 'text-[#f2b154]'}`} />
            <div>
              <span className={`font-semibold ${isTrained ? 'text-[#3ec481]' : 'text-[#f2b154]'}`}>
                {isPhase3Cal01
                  ? `Random Forest Active — Phase 3 Leakage-Free CAL01 Model (${trainedModel.id})`
                  : isCal01Model
                    ? `Random Forest Active — Legacy Phase 2 CAL01 Model (${trainedModel.id} · Upstream-Leaked)`
                    : isTrained
                      ? `Active Model: ${trainedModel.name} (${
                          trainedModel.datasetClassification === 'user_uploaded'
                            ? 'User-Uploaded · Unverified'
                            : trainedModel.datasetClassification === 'synthetic_template_demo'
                              ? 'Synthetic / Template'
                              : 'Source Unknown'
                        })`
                      : 'Heuristic Baseline Active — No Trained ML Model Loaded'}
              </span>
              <p className="mt-0.5 leading-relaxed opacity-90">
                {isPhase3Cal01
                  ? `Predictions use the Phase 3 nested leakage-free Random Forest trained on ${trainedModel.cal01Report?.cohortSize.toLocaleString() ?? '12,520'} CAL01 unburned burnable rows (Nested LOCO CV: Macro-F1 ${(trainedModel.evaluation.macroF1 * 100).toFixed(1)}% over 3/4 classes, HIGH PR-AUC ${trainedModel.evaluation.highPrAuc?.toFixed(3) ?? 'N/A'}, majority floor ${trainedModel.evaluation.majorityBaselineAccuracy ? (trainedModel.evaluation.majorityBaselineAccuracy * 100).toFixed(1) : '86.5'}%). Uses 6 causal weather + B3 fire-front features with unadjusted ambient temperatureC (${params.temperatureC}°C). CRITICAL is reserved for active-burning cells. Single-scenario calibration does not prove cross-scenario generalization.`
                  : isCal01Model
                    ? `Legacy Phase 2 model (${trainedModel.id}) is active; its previously reported LOCO and forward metrics contained indirect upstream B2/B3 leakage. Run Phase 3 training under the Random Forest Model tab to promote a leakage-free replacement while archiving ${trainedModel.id}.`
                    : isTrained
                      ? `Predictions across all 4,096 cells use the saved Random Forest trained on "${trainedModel.datasetSourceName}" (held-out test accuracy ${(trainedModel.evaluation.accuracy * 100).toFixed(1)}%, Macro F1 ${(trainedModel.evaluation.macroF1 * 100).toFixed(1)}%). Predictive Model Risk Scores (0–100) and Forest-Averaged Leaf Class Proportions are uncalibrated model outputs (not real-world ignition probabilities) and differ from the CA Simulation Ignition-Risk Index (0–99). Spatial grid inputs use synthetic terrain, procedural vegetation/fuel, synthetic baseline moisture, and scenario-configured weather.`
                      : 'Because no labelled training dataset has been loaded and trained yet, the 4-class risk map uses a deterministic Heuristic Baseline (non-ML; HIGH ≥ 52, CRITICAL ≥ 72 on an uncalibrated 0–100 scale, distinct from the CA Simulation Ignition-Risk Index 0–99). Train on the actual BLACKOUT CAL01 calibration dataset (6 causal features, 3 unburned classes) or upload a custom CSV/JSON dataset under the Dataset & Model tabs.'}
              </p>
            </div>
          </div>
          <div className="flex flex-col items-end gap-1.5 shrink-0">
            <div className="font-mono text-[11px] opacity-80 tabular-nums">
              {params.windSpeedKmh} km/h {degToCompass(params.windDirectionDeg)} · {params.humidityPct}% RH · {params.vegetationMoisturePct}% fuel moist.
            </div>
            {!isTrained && (
              <button
                type="button"
                disabled={trainingCal01}
                onClick={() => {
                  setSubTab('model');
                  void handleTrainCal01();
                }}
                className="rounded-sm bg-[#ea580c] px-2.5 py-1 text-[11px] font-medium text-[#fff7ed] hover:bg-[#f97316] disabled:opacity-50 cursor-pointer"
              >
                {trainingCal01 ? 'Training CAL01 RF...' : 'Train RF on CAL01'}
              </button>
            )}
          </div>
        </div>
      )}

      {/* Sub-navigation bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#222b38] pb-3">
        <div className="flex flex-wrap items-center gap-1 rounded-sm border border-[#222b38] bg-[#0b0e13] p-1">
          <button
            type="button"
            onClick={() => setSubTab('map')}
            className={`rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
              subTab === 'map'
                ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                : 'text-[#9aa8b8] hover:bg-[#161c26] hover:text-[#eef2f6]'
            }`}
          >
            Risk Map &amp; Analysis
          </button>
          <button
            type="button"
            onClick={() => setSubTab('dataset')}
            className={`inline-flex items-center gap-1.5 rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
              subTab === 'dataset'
                ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                : 'text-[#9aa8b8] hover:bg-[#161c26] hover:text-[#eef2f6]'
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            Dataset &amp; Quality
          </button>
          <button
            type="button"
            onClick={() => setSubTab('model')}
            className={`inline-flex items-center gap-1.5 rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
              subTab === 'model'
                ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                : 'text-[#9aa8b8] hover:bg-[#161c26] hover:text-[#eef2f6]'
            }`}
          >
            <BrainCircuit className="h-3.5 w-3.5" />
            Random Forest Model
          </button>
          <button
            type="button"
            onClick={() => setSubTab('blackout')}
            className={`inline-flex items-center gap-1.5 rounded-sm px-3 py-1.5 text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
              subTab === 'blackout'
                ? 'bg-[#f97316]/16 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                : 'text-[#9aa8b8] hover:bg-[#161c26] hover:text-[#eef2f6]'
            }`}
          >
            <Radar className="h-3.5 w-3.5" />
            BLACKOUT Intelligence
          </button>
        </div>

        <div className="text-xs font-mono text-[#768598] tabular-nums">
          {subTab === 'blackout'
            ? 'THE BLACKOUT · Historical Sensor Reconstruction (North-Up 64×64)'
            : `Live sync · Step ${metrics.tick} (${formatSimDuration(metrics.elapsedMinutes)}) · 4,096 cells`}
        </div>
      </div>

      {/* TAB 1: RISK MAP & PREDICTIVE ANALYSIS */}
      {subTab === 'map' && (
        <div className="space-y-6">
          {/* Live Non-Clamping Out-of-Distribution Warning Banner for CAL01 RF */}
          {isCal01Model && !showHeuristicComparison && oodReport?.isOutOfDistribution && (
            <div
              role="alert"
              className="flex items-start gap-2.5 rounded-sm border border-[#e59834]/50 bg-[#1c1306] px-4 py-2.5 text-xs text-[#f2d092]"
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#f2b154]" />
              <div className="space-y-0.5">
                <div className="font-semibold text-[#f2b154]">
                  Out-of-Distribution Weather Input (Not Clamped)
                </div>
                <p className="leading-relaxed opacity-95">
                  {oodReport.summary} Predictions continue using raw live ambient weather inputs
                  without clamping; interpret CAL01 RF risk scores cautiously outside the calibration
                  envelope.
                </p>
              </div>
            </div>
          )}

          {/* 4-Class Risk Distribution Strip */}
          <div className="cmd-kpi-strip grid grid-cols-2 divide-y divide-[#222b38] rounded-sm md:grid-cols-4 md:divide-x md:divide-y-0">
            {RISK_CLASSES.map((rc) => (
              <div key={rc} className="p-4">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[#9aa8b8]">{rc} Risk</span>
                  <span className="inline-block h-2.5 w-2.5 rounded-[1px]" style={{ backgroundColor: RISK_CLASS_COLORS[rc] }} />
                </div>
                <div className={`mt-1.5 font-mono text-2xl font-semibold tabular-nums ${CLASS_TEXT_COLOR[rc]}`}>
                  {displayedSummary.classCounts[rc].toLocaleString()}
                </div>
                <div className="mt-1 text-[11px] font-mono text-[#768598] tabular-nums">
                  {displayedSummary.classPercentages[rc]}% · {displayedSummary.classCounts[rc]} ha
                </div>
              </div>
            ))}
          </div>

          {/* Side-by-side live integration: Predicted Risk Map alongside Active Simulation */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            <section className="border border-[#222b38] bg-[#10151c] p-5 xl:col-span-6">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold text-[#eef2f6]">Predictive Model Risk Class Map</h2>
                  <p className="text-xs text-[#768598]">
                    {showHeuristicComparison
                      ? 'Showing retained deterministic Heuristic Baseline (11 engineered features · non-ML)'
                      : isCal01Model
                        ? 'Showing CAL01 Random Forest (6 causal weather + B3 front features · 3 trained classes + active fire)'
                        : 'Click any cell to inspect engineered features & uncalibrated Predictive Model Risk Score (0–100)'}
                  </p>
                </div>
                {isTrained ? (
                  <div className="flex items-center gap-1 rounded-sm border border-[#222b38] bg-[#07090c] p-0.5">
                    <button
                      type="button"
                      onClick={() => setMapSourceMode('active')}
                      className={`rounded-sm px-2 py-1 text-[11px] font-medium cursor-pointer ${
                        !showHeuristicComparison
                          ? 'bg-[#f97316]/18 text-[#fb923c] ring-1 ring-inset ring-[#f97316]/40'
                          : 'text-[#9aa8b8] hover:text-[#eef2f6]'
                      }`}
                    >
                      {isCal01Model ? 'CAL01 RF' : 'Trained RF'}
                    </button>
                    <button
                      type="button"
                      onClick={() => setMapSourceMode('heuristic')}
                      className={`rounded-sm px-2 py-1 text-[11px] font-medium cursor-pointer ${
                        showHeuristicComparison
                          ? 'bg-[#1e2633] text-[#eef2f6]'
                          : 'text-[#9aa8b8] hover:text-[#eef2f6]'
                      }`}
                    >
                      Heuristic Ref.
                    </button>
                  </div>
                ) : (
                  <span className="text-[11px] font-mono text-[#9aa8b8]">
                    Heuristic Baseline (Non-ML)
                  </span>
                )}
              </div>

              <FireGridCanvas
                grid={grid}
                riskField={riskField}
                riskClassGrid={displayedSummary.riskClassGrid}
                params={params}
                units={units}
                layer="risk_class"
                showUnits
                showWindVectors
                showGridLines
                selectedCell={selectedCell}
                onCellInteract={(pt) => setSelectedCell(pt)}
              />

              <div className="mt-3 flex flex-wrap items-center gap-4 text-[11px] text-[#9aa8b8]">
                <span><span className="mr-1.5 inline-block h-2.5 w-2.5 bg-[#28a366]" />LOW</span>
                <span><span className="mr-1.5 inline-block h-2.5 w-2.5 bg-[#eab308]" />MODERATE</span>
                <span><span className="mr-1.5 inline-block h-2.5 w-2.5 bg-[#f97316]" />HIGH</span>
                <span><span className="mr-1.5 inline-block h-2.5 w-2.5 bg-[#dc2626]" />CRITICAL</span>
                <span><span className="mr-1.5 inline-block h-2.5 w-2.5 bg-[#282c2a]" />Burned</span>
              </div>
            </section>

            <section className="border border-[#222b38] bg-[#10151c] p-5 xl:col-span-6">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold text-[#eef2f6]">
                    {rightMapMode === 'fire' ? 'Active Wildfire Simulation' : 'Spread Outlook Envelope'}
                  </h2>
                  <p className="text-xs text-[#768598]">
                    {rightMapMode === 'fire'
                      ? 'Synthetic terrain, river & WUI geometry · Updates live with scenario weather'
                      : 'Experimental simulation projection — not an operational wildfire forecast'}
                  </p>
                </div>
                <div className="flex items-center gap-1 bg-[#07090c] p-1">
                  <button
                    type="button"
                    onClick={() => setRightMapMode('fire')}
                    className={`px-2 py-1 text-[11px] font-medium cursor-pointer ${
                      rightMapMode === 'fire' ? 'bg-[#1e2633] text-[#eef2f6]' : 'text-[#9aa8b8]'
                    }`}
                  >
                    Active Fire
                  </button>
                  <button
                    type="button"
                    onClick={() => setRightMapMode('envelope')}
                    className={`px-2 py-1 text-[11px] font-medium cursor-pointer ${
                      rightMapMode === 'envelope' ? 'bg-[#1e2633] text-[#eef2f6]' : 'text-[#9aa8b8]'
                    }`}
                  >
                    Lookahead
                  </button>
                </div>
              </div>

              <FireGridCanvas
                grid={grid}
                riskField={riskField}
                envelopeGrid={envelopeGrid}
                params={params}
                units={units}
                layer={rightMapMode}
                showUnits
                showWindVectors
                showGridLines
                selectedCell={selectedCell}
                onCellInteract={(pt) => setSelectedCell(pt)}
              />

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#9aa8b8]">
                <span>{metrics.burningCells} active · {metrics.burnedCells} burned · {metrics.spreadRateHaPerHr} ha/hr</span>
                {envelopeSummaries.map((e) => (
                  <span key={e.horizonLabel} className="font-mono tabular-nums text-[#768598]">
                    {e.horizonLabel.split(' ')[0]}: {e.projectedBurnedHa} ha
                  </span>
                ))}
              </div>
            </section>
          </div>

          {/* Cell Risk Factor Inspector + Risk Distribution / Top Factors */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <section className="border border-[#222b38] bg-[#10151c] p-5 lg:col-span-5">
              <div className="mb-3 flex items-center justify-between gap-2 border-b border-[#1e2734] pb-3">
                <div>
                  <h2 className="text-base font-semibold text-[#eef2f6]">
                    Cell Risk Inspector ({cellInspection.x}, {cellInspection.y})
                  </h2>
                  <p className="text-xs text-[#768598]">
                    {(cellInspection.x * 0.1).toFixed(1)} × {(cellInspection.y * 0.1).toFixed(1)} km · 1 hectare
                  </p>
                </div>
                <div className="text-right">
                  <div className={`font-mono text-sm font-bold ${CLASS_TEXT_COLOR[cellInspection.riskClass]}`}>
                    {cellInspection.riskClass}
                  </div>
                  <div
                    className="font-mono text-[11px] text-[#9aa8b8] tabular-nums"
                    title={
                      isTrained
                        ? 'Uncalibrated anchor-weighted score: riskScore = 0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL (Water/Firebreak=0, Burned=5, Burning=100). Class is selected separately via argMax4, so class and score can occasionally diverge near boundaries.'
                        : 'Deterministic heuristic baseline score (0–100) with direct class thresholds (LOW < 32, MODERATE ≥ 32, HIGH ≥ 52, CRITICAL ≥ 72); separate from the trained Random Forest mapping.'
                    }
                  >
                    Pred. Risk Score {cellInspection.riskScore}/100
                  </div>
                  <div className="text-[10px] text-[#768598]">
                    Uncalibrated · {isTrained ? 'Trained RF' : 'Heuristic'}
                  </div>
                </div>
              </div>

              <div className="mb-4 border border-[#1e2734] bg-[#0b0e13] px-3 py-2 text-[11px] leading-relaxed text-[#9aa8b8]">
                {isTrained ? (
                  <>
                    <div className="font-mono text-[10px] text-[#eef2f6]">
                      riskScore = 0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL
                    </div>
                    <p className="mt-1">
                      Uncalibrated anchor-weighted score (overrides: Water/Firebreak 0, Burned 5, Burning 100). Predicted class is independently selected using <span className="font-mono text-[#eef2f6]">{trainedModel.discreteDecisionRule === 'balanced_prior_adjusted' ? 'balanced prior ratio' : 'argMax4'}</span>, so the predicted class and numerical score may occasionally appear inconsistent around class boundaries.
                    </p>
                    {isCal01Model && !showHeuristicComparison && (
                      <p className="mt-1.5 border-t border-[#1e2633] pt-1.5 text-[10px] text-[#38bdf8]">
                        CAL01 RF uses unadjusted ambient temperature ({params.temperatureC}°C) to match CAL01&apos;s globally fused weather rather than the elevation-adjusted value shown below.
                        {oodReport?.isOutOfDistribution
                          ? ' Current weather is outside CAL01 training support (not clamped).'
                          : ''}
                      </p>
                    )}
                  </>
                ) : (
                  <p>
                    Heuristic baseline scoring is a separate deterministic calculation (weighted feature signals with direct score thresholds: MODERATE ≥ 32, HIGH ≥ 52, CRITICAL ≥ 72), distinct from the trained RF mapping (<span className="font-mono text-[#eef2f6]">0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL</span> + <span className="font-mono text-[#eef2f6]">argMax4</span>).
                  </p>
                )}
              </div>

              {isTrained && (
                <div className="mb-4 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-medium text-[#9aa8b8]">Forest-Averaged Leaf Class Proportions</span>
                    <span className="text-[10px] text-[#768598]">Uncalibrated model outputs</span>
                  </div>
                  <div className="grid grid-cols-4 gap-2 text-center font-mono text-[11px] tabular-nums">
                    {RISK_CLASSES.map((rc, i) => (
                      <div key={rc} className="border border-[#1e2734] bg-[#07090c] p-1.5">
                        <div className="text-[#768598]">{rc.slice(0, 3)}</div>
                        <div className={CLASS_TEXT_COLOR[rc]}>
                          {Math.round((cellInspection.classProbs[i] ?? 0) * 100)}%
                        </div>
                      </div>
                    ))}
                  </div>
                  <p className="text-[10px] leading-relaxed text-[#768598]">
                    Each decision tree contributes the empirical class proportions of its reached terminal leaf. The forest averages these proportions across trees. These values are uncalibrated model outputs, not real-world wildfire probabilities.
                  </p>
                </div>
              )}

              <div className="mb-2">
                <h3 className="text-xs font-semibold text-[#eef2f6]">Top Risk Factors (This Cell)</h3>
                <p className="mt-0.5 text-[10px] leading-relaxed text-[#768598]">
                  {isTrained
                    ? 'Illustrative factor attribution: combines global RF MDI importance with heuristic feature-risk signals. Not a local explanation of individual tree decisions.'
                    : 'Illustrative factor attribution: combines static heuristic baseline weights with heuristic feature-risk signals (non-ML).'}
                </p>
              </div>
              <div className="mb-4 space-y-2">
                {cellInspection.topFactors.map((f) => (
                  <div key={f.feature} className="flex items-center justify-between text-xs">
                    <span className="text-[#9aa8b8]">
                      {f.label}{' '}
                      <span className="font-mono text-[#768598]">({f.valueLabel})</span>
                    </span>
                    <span
                      className={`font-mono tabular-nums ${
                        f.direction === 'raises_risk' ? 'text-[#f97316]' : 'text-[#3ec481]'
                      }`}
                    >
                      {f.contributionPct}%
                    </span>
                  </div>
                ))}
              </div>

              <h3 className="mb-2 border-t border-[#1e2734] pt-3 text-xs font-semibold text-[#eef2f6]">
                All 11 Engineered Features
              </h3>
              <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-[11px]">
                {Object.entries(cellInspection.features).map(([k, v]) => {
                  const meta = FEATURE_META[k as keyof FeatureVector];
                  return (
                    <div key={k} className="flex items-center justify-between border-b border-[#161c26] py-1">
                      <span className="text-[#768598] truncate">{meta.label}</span>
                      <span className="font-mono text-[#eef2f6] tabular-nums ml-2">
                        {typeof v === 'number' ? Number(v.toFixed(2)) : v} {meta.unit === 'freq' ? '' : meta.unit}
                      </span>
                    </div>
                  );
                })}
              </div>
            </section>

            <section className="flex flex-col gap-6 lg:col-span-7">
              {/* Top Contributing Environmental Factors */}
              <div className="border border-[#222b38] bg-[#10151c] p-5">
                <div className="mb-3">
                  <div className="flex items-center justify-between gap-2">
                    <h2 className="text-base font-semibold text-[#eef2f6]">Top Contributing Factors</h2>
                    <span className="text-[11px] text-[#768598]">
                      {isTrained ? 'Learned RF MDI Importance (in-sample Gini)' : 'Heuristic Baseline Weights (Non-ML)'}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-[#768598]">
                    {isTrained
                      ? 'Learned RF MDI importance measures training-partition Gini impurity reduction. It is not held-out predictive impact or causal importance. Continuous and correlated features can distort or redistribute importance.'
                      : 'Static hand-crafted weights (summing to 100%) used by the deterministic heuristic baseline.'}
                  </p>
                </div>
                <div className="space-y-2.5">
                  {displayedSummary.topContributingFactors.slice(0, 7).map((entry) => (
                    <div key={entry.feature}>
                      <div className="mb-1 flex items-center justify-between text-xs">
                        <span className="text-[#eef2f6]">{entry.label}</span>
                        <span className="font-mono text-[#9aa8b8] tabular-nums">{entry.importancePct}%</span>
                      </div>
                      <div className="h-1.5 w-full bg-[#1e2633]">
                        <div
                          className="h-full bg-[#3ec481]"
                          style={{ width: `${Math.min(100, entry.importancePct * 2.5)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Highest-Risk Regions */}
              <div className="border border-[#222b38] bg-[#10151c] p-5">
                <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
                  <h2 className="text-base font-semibold text-[#eef2f6]">Highest-Risk Regions</h2>
                  <span className="text-[11px] text-[#768598]">Mean Predictive Model Risk Score (0–100, uncalibrated)</span>
                </div>
                <div className="divide-y divide-[#1e2633]">
                  {displayedSummary.highestRiskRegions.map((reg) => (
                    <div key={reg.sector} className="flex items-center justify-between gap-3 py-2.5 text-xs">
                      <div>
                        <div className="font-medium text-[#eef2f6]">{reg.sector}</div>
                        <div className="text-[11px] text-[#768598] font-mono tabular-nums">
                          {reg.criticalCells} critical · {reg.highCells} high cells
                        </div>
                      </div>
                      <div className="text-right">
                        <div className={`font-mono font-semibold ${CLASS_TEXT_COLOR[reg.dominantClass]}`}>
                          {reg.dominantClass}
                        </div>
                        <div className="font-mono text-[11px] text-[#9aa8b8] tabular-nums">
                          mean {reg.meanScore}/100
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </section>
          </div>

          {/* Vulnerable Propagation Zones + Monitored Assets */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <section className="border border-[#222b38] bg-[#10151c]">
              <div className="border-b border-[#222b38] px-5 py-3.5">
                <h2 className="text-sm font-semibold text-[#eef2f6]">Areas Vulnerable to Future Propagation</h2>
                <p className="text-[11px] text-[#768598]">
                  Highest-scoring unburned cells (Predictive Model Risk Score 0–100, uncalibrated)
                </p>
              </div>
              {displayedSummary.vulnerableZones.length === 0 ? (
                <div className="p-5 text-xs text-[#768598]">
                  No unburned cells are currently flagged as HIGH or CRITICAL under present weather conditions.
                </div>
              ) : (
                <div className="divide-y divide-[#1e2633]">
                  {displayedSummary.vulnerableZones.map((z) => (
                    <button
                      key={`${z.x}-${z.y}`}
                      type="button"
                      onClick={() => setSelectedCell({ x: z.x, y: z.y })}
                      className="flex w-full items-center justify-between px-5 py-3 text-left text-xs hover:bg-[#161c26] cursor-pointer"
                    >
                      <div>
                        <span className="font-mono text-[#eef2f6] tabular-nums">
                          Cell ({z.x}, {z.y})
                        </span>
                        <span className="ml-2 text-[#768598]">
                          {z.distanceToFireM} m from fire · Primary: {z.primaryDriver}
                        </span>
                      </div>
                      <span className={`font-mono font-semibold ${CLASS_TEXT_COLOR[z.riskClass]}`}>
                        {z.riskClass} ({z.riskScore})
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </section>

            <section className="border border-[#222b38] bg-[#10151c]">
              <div className="border-b border-[#222b38] px-5 py-3.5">
                <h2 className="text-sm font-semibold text-[#eef2f6]">Illustrative Asset Exposure</h2>
                <p className="text-[11px] text-[#768598]">
                  Demonstration coordinates evaluated on Predictive Model Risk Score (0–100, uncalibrated)
                </p>
              </div>
              <div className="divide-y divide-[#1e2633]">
                {assetRows.map((a) => (
                  <button
                    key={a.id}
                    type="button"
                    onClick={() => setSelectedCell(a.gridCell)}
                    className="flex w-full items-center justify-between px-5 py-3 text-left text-xs hover:bg-[#161c26] cursor-pointer"
                  >
                    <div>
                      <div className="font-medium text-[#eef2f6]">{a.name}</div>
                      <div className="text-[11px] text-[#768598] font-mono tabular-nums">
                        ({a.gridCell.x}, {a.gridCell.y}) · {a.distanceMeters.toLocaleString()} m
                      </div>
                    </div>
                    <span className={`font-mono font-semibold ${CLASS_TEXT_COLOR[a.riskClass]}`}>
                      {a.riskClass} ({a.riskScore})
                    </span>
                  </button>
                ))}
              </div>
            </section>
          </div>
        </div>
      )}

      {/* TAB 2: DATASET INGESTION & PREPROCESSING PIPELINE */}
      {subTab === 'dataset' && (
        <div className="space-y-6">
          <section className="border border-[#222b38] bg-[#10151c] p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-[#eef2f6]">Upload CSV or JSON Training Dataset</h2>
                <p className="text-xs text-[#768598]">
                  Pipeline validates types, imputes or rejects missing values, flags duplicates &amp; IQR outliers, and never silently drops invalid rows.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleDownloadTemplate}
                  className="inline-flex items-center gap-1.5 border border-[#323f52] bg-[#161c26] px-3 py-1.5 text-xs font-medium text-[#eef2f6] hover:bg-[#1e2633] cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Schema Template CSV
                </button>
                {datasetReport && (
                  <button
                    type="button"
                    onClick={() => void handleClearDataset()}
                    className="inline-flex items-center gap-1.5 border border-[#3d2522] bg-[#1a1110] px-3 py-1.5 text-xs font-medium text-[#f87171] hover:bg-[#261614] cursor-pointer"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    Clear Dataset
                  </button>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="space-y-4 lg:col-span-5">
                <div>
                  <label htmlFor="missing-strategy" className="block text-xs font-medium text-[#9aa8b8]">
                    Missing / Invalid Value Policy
                  </label>
                  <select
                    id="missing-strategy"
                    value={missingStrategy}
                    onChange={(e) => setMissingStrategy(e.target.value as MissingValueStrategy)}
                    className="mt-1.5 w-full border border-[#222b38] bg-[#07090c] px-3 py-2 text-xs text-[#eef2f6]"
                  >
                    <option value="impute_median">Impute with column median (flag row as repaired)</option>
                    <option value="reject_row">Reject row from training (keep in audit log)</option>
                  </select>
                </div>

                <div>
                  <label htmlFor="dataset-origin" className="block text-xs font-medium text-[#9aa8b8]">
                    Dataset Origin Classification
                  </label>
                  <select
                    id="dataset-origin"
                    value={uploadOrigin}
                    onChange={(e) => setUploadOrigin(e.target.value as DatasetClassification)}
                    className="mt-1.5 w-full border border-[#222b38] bg-[#07090c] px-3 py-2 text-xs text-[#eef2f6]"
                  >
                    <option value="unknown">unknown — Source cannot be established (default)</option>
                    <option value="user_uploaded">user_uploaded — External user dataset (not real-world verified)</option>
                    <option value="synthetic_template_demo">synthetic_template_demo — Synthetic or template-derived data</option>
                  </select>
                  <p className="mt-1 text-[10px] text-[#768598]">
                    Built-in schema templates auto-classify as synthetic_template_demo; user_uploaded does not imply scientific validation.
                  </p>
                </div>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".csv,.json,text/csv,application/json"
                  onChange={handleFileChange}
                  className="hidden"
                />
                <button
                  type="button"
                  disabled={uploading}
                  onClick={() => fileInputRef.current?.click()}
                  className="flex w-full flex-col items-center justify-center border border-dashed border-[#323f52] bg-[#07090c] px-5 py-8 text-center hover:bg-[#101815] disabled:opacity-50 cursor-pointer"
                >
                  <Upload className="h-5 w-5 text-[#3ec481]" />
                  <span className="mt-2 text-xs font-medium text-[#eef2f6]">
                    {uploading ? 'Processing dataset...' : 'Select CSV or JSON file'}
                  </span>
                  <span className="mt-1 text-[11px] text-[#768598]">
                    Expected columns: temperatureC, humidityPct, windSpeedKmh, windDirectionAlignment, vegetationDensity, vegetationMoisturePct, elevationM, slopeDeg, distanceToFireM, neighborBurningCount, historicalFireOccurrence (opt), risk_class
                  </span>
                </button>
              </div>

              <div className="flex flex-col space-y-2 lg:col-span-7">
                <div className="flex items-center justify-between">
                  <label htmlFor="paste-dataset" className="text-xs font-medium text-[#9aa8b8]">
                    Or Paste CSV / JSON Payload Directly
                  </label>
                  <select
                    value={pasteFormat}
                    onChange={(e) => setPasteFormat(e.target.value as 'csv' | 'json')}
                    className="border border-[#222b38] bg-[#07090c] px-2 py-1 text-[11px] text-[#eef2f6]"
                  >
                    <option value="csv">CSV</option>
                    <option value="json">JSON</option>
                  </select>
                </div>
                <textarea
                  id="paste-dataset"
                  rows={6}
                  value={pasteText}
                  onChange={(e) => setPasteText(e.target.value)}
                  placeholder="Paste CSV rows with header or a JSON array of records..."
                  className="w-full flex-1 border border-[#222b38] bg-[#07090c] p-3 font-mono text-[11px] text-[#eef2f6] placeholder-[#768598] focus:border-[#3ec481] focus:outline-none"
                />
                <div className="flex justify-end">
                  <button
                    type="button"
                    disabled={uploading || !pasteText.trim()}
                    onClick={() =>
                      void processUpload(pasteText, pasteFormat, `pasted_dataset.${pasteFormat}`, uploadOrigin)
                    }
                    className="bg-[#28a366] px-4 py-2 text-xs font-medium text-[#06110b] hover:bg-[#3ec481] disabled:opacity-45 cursor-pointer"
                  >
                    Preprocess &amp; Audit Data
                  </button>
                </div>
              </div>
            </div>

            {datasetMessage && (
              <div className="mt-4 border border-[#1f6a47] bg-[#0c1612] px-3 py-2 text-xs text-[#c3e9d6]">
                {datasetMessage}
              </div>
            )}
            {datasetError && (
              <div className="mt-4 border border-[#7f1d1d] bg-[#1a100f] px-3 py-2 text-xs text-[#f87171]">
                {datasetError}
              </div>
            )}
          </section>

          {/* Dataset Quality Report */}
          {datasetReport ? (
            <div className="space-y-6">
              <div className="grid grid-cols-2 divide-y divide-[#222b38] border border-[#222b38] bg-[#10151c] md:grid-cols-6 md:divide-x md:divide-y-0">
                <div className="p-4">
                  <div className="text-[11px] text-[#9aa8b8]">Total Rows</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#eef2f6] tabular-nums">{datasetReport.totalRows}</div>
                </div>
                <div className="p-4">
                  <div className="text-[11px] text-[#9aa8b8]">Valid</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#3ec481] tabular-nums">{datasetReport.validRows}</div>
                </div>
                <div className="p-4">
                  <div className="text-[11px] text-[#9aa8b8]">Repaired</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#eab308] tabular-nums">{datasetReport.repairedRows}</div>
                </div>
                <div className="p-4">
                  <div className="text-[11px] text-[#9aa8b8]">Rejected</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#f87171] tabular-nums">{datasetReport.rejectedRows}</div>
                </div>
                <div className="p-4">
                  <div className="text-[11px] text-[#9aa8b8]">Duplicates</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#f97316] tabular-nums">{datasetReport.duplicateRows}</div>
                </div>
                <div className="p-4">
                  <div className="text-[11px] text-[#9aa8b8]">IQR Outliers</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#eef2f6] tabular-nums">{datasetReport.outlierRows}</div>
                </div>
              </div>

              <section className="border border-[#222b38] bg-[#10151c] p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-[#eef2f6]">
                      Quality Summary — {datasetReport.sourceName}
                    </h3>
                    <p className="text-[11px] text-[#768598]">
                      {datasetReport.dataClassification === 'user_uploaded'
                        ? 'user_uploaded — External user dataset (not independently verified as real-world observations)'
                        : datasetReport.dataClassification === 'synthetic_template_demo'
                          ? 'synthetic_template_demo — Synthetic or template-derived dataset (not real-world observations)'
                          : datasetReport.dataClassification === 'blackout_cal01_calibration'
                            ? 'blackout_cal01_calibration — BLACKOUT CAL01 causal cohort (6 features, blind isolated)'
                            : 'unknown — Source cannot be established (do not assume real-world observations)'}{' '}
                      · Missing policy: {datasetReport.missingValueStrategy}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center gap-3 font-mono text-xs tabular-nums">
                    {RISK_CLASSES.map((rc) => (
                      <span key={rc} className={CLASS_TEXT_COLOR[rc]}>
                        {rc}: {datasetReport.classDistribution[rc]}
                      </span>
                    ))}
                  </div>
                </div>
                <ul className="space-y-1 text-xs text-[#9aa8b8]">
                  {datasetReport.readinessNotes.map((n, i) => (
                    <li key={i}>• {n}</li>
                  ))}
                </ul>
              </section>

              {/* Feature stats & normalization table */}
              <section className="border border-[#222b38] bg-[#10151c]">
                <div className="border-b border-[#222b38] px-5 py-3">
                  <h3 className="text-sm font-semibold text-[#eef2f6]">Feature Statistics &amp; Normalization</h3>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[700px] text-left text-xs">
                    <thead>
                      <tr className="border-b border-[#222b38] text-[#768598]">
                        <th className="px-5 py-2.5 font-medium">Feature</th>
                        <th className="px-4 py-2.5 text-right font-medium">Mean</th>
                        <th className="px-4 py-2.5 text-right font-medium">Std</th>
                        <th className="px-4 py-2.5 text-right font-medium">Median</th>
                        <th className="px-4 py-2.5 text-right font-medium">Min – Max</th>
                        <th className="px-4 py-2.5 text-right font-medium">Missing</th>
                        <th className="px-5 py-2.5 text-right font-medium">Outliers</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1e2633] font-mono tabular-nums">
                      {datasetReport.featureStats.map((s) => (
                        <tr key={s.feature} className="hover:bg-[#161c26]">
                          <td className="px-5 py-2 font-sans text-[#eef2f6]">{FEATURE_META[s.feature].label}</td>
                          <td className="px-4 py-2 text-right text-[#eef2f6]">{s.mean.toFixed(2)}</td>
                          <td className="px-4 py-2 text-right text-[#9aa8b8]">{s.std.toFixed(2)}</td>
                          <td className="px-4 py-2 text-right text-[#9aa8b8]">{s.median.toFixed(2)}</td>
                          <td className="px-4 py-2 text-right text-[#768598]">
                            {s.min.toFixed(1)} – {s.max.toFixed(1)}
                          </td>
                          <td className={`px-4 py-2 text-right ${s.missingCount > 0 ? 'text-[#eab308]' : 'text-[#768598]'}`}>
                            {s.missingCount}
                          </td>
                          <td className={`px-5 py-2 text-right ${s.outlierCount > 0 ? 'text-[#f97316]' : 'text-[#768598]'}`}>
                            {s.outlierCount}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              {/* Explicit issue audit log */}
              {datasetReport.issuesSample.length > 0 && (
                <section className="border border-[#222b38] bg-[#10151c]">
                  <div className="border-b border-[#222b38] px-5 py-3 flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-[#eef2f6]">
                      Validation Issue Audit Log ({datasetReport.totalIssuesCount} flagged)
                    </h3>
                    <span className="text-[11px] text-[#768598]">Showing first {datasetReport.issuesSample.length}</span>
                  </div>
                  <div className="max-h-72 overflow-auto">
                    <table className="w-full min-w-[640px] text-left text-xs">
                      <thead>
                        <tr className="border-b border-[#222b38] text-[#768598]">
                          <th className="px-5 py-2 font-medium">Row</th>
                          <th className="px-4 py-2 font-medium">Field</th>
                          <th className="px-4 py-2 font-medium">Issue</th>
                          <th className="px-4 py-2 font-medium">Raw Value</th>
                          <th className="px-5 py-2 font-medium">Action Taken</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1e2633]">
                        {datasetReport.issuesSample.map((iss, i) => (
                          <tr key={i} className="hover:bg-[#161c26]">
                            <td className="px-5 py-2 font-mono text-[#9aa8b8] tabular-nums">#{iss.rowIndex}</td>
                            <td className="px-4 py-2 font-mono text-[#eef2f6]">{iss.field}</td>
                            <td className={`px-4 py-2 ${iss.severity === 'error' ? 'text-[#f87171]' : 'text-[#eab308]'}`}>
                              {iss.type.replace('_', ' ')}
                            </td>
                            <td className="px-4 py-2 font-mono text-[#768598]">{iss.rawValue || 'empty'}</td>
                            <td className="px-5 py-2 text-[#9aa8b8]">{iss.actionTaken}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </div>
          ) : (
            <div className="border border-[#222b38] bg-[#10151c] p-8 text-center text-xs text-[#768598]">
              No dataset uploaded yet. Upload a labelled CSV or JSON file above to inspect its quality report, or download the CSV schema template to inspect the expected column headers.
            </div>
          )}
        </div>
      )}

      {/* TAB 3: RANDOM FOREST TRAINING, EVALUATION & CONFUSION MATRIX */}
      {subTab === 'model' && (
        <div className="space-y-6">
          {/* Dedicated BLACKOUT CAL01 Supervised Random Forest Card */}
          <section className="cmd-panel rounded-sm border-[#283445] p-5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="max-w-3xl">
                <div className="flex items-center gap-2">
                  <h2 className="text-base font-semibold text-[#eef2f6]">
                    BLACKOUT CAL01 Causal Random Forest (Recommended)
                  </h2>
                  {isCal01Model && (
                    <span className="rounded-sm border border-[#28a366]/45 bg-[#28a366]/14 px-2 py-0.5 text-[10px] font-mono uppercase text-[#3ec481]">
                      Active
                    </span>
                  )}
                </div>
                <p className="mt-1 text-xs leading-relaxed text-[#9aa8b8]">
                  Trains a genuine 3-class supervised Random Forest on the actual <span className="font-mono text-[#eef2f6]">CAL01</span> calibration cohort
                  (12,520 unburned burnable rows across checkpoints 18, 30, 42, 54, 66) using <strong className="text-[#eef2f6]">6 causal features</strong> derived strictly from checkpoint-restricted B2 weather and B3 fire-front reconstruction.
                  Phase 3 evaluates via <strong className="text-[#eef2f6]">nested leakage-free LOCO CV</strong> and a <strong className="text-[#eef2f6]">forward-only three-way split</strong> (train [18,30,42] → val [54] → untouched test [66]), preserving any legacy Phase 2 snapshot verbatim.
                  Runs off-thread (~2–4 minutes); blind scenarios remain isolated.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 shrink-0">
                <button
                  type="button"
                  disabled={trainingCal01 || training}
                  onClick={() => void handleTrainCal01()}
                  className="rounded-sm bg-[#ea580c] px-4 py-2 text-xs font-medium text-[#fff7ed] hover:bg-[#f97316] disabled:opacity-50 cursor-pointer"
                >
                  {trainingCal01
                    ? 'Running Phase 3 CAL01 (~2–4m)...'
                    : isPhase3Cal01
                      ? 'Re-run Phase 3 CAL01'
                      : 'Train Phase 3 CAL01'}
                </button>
                {trainedModel && (
                  <button
                    type="button"
                    onClick={() => void handleClearModel()}
                    className="rounded-sm border border-[#3d2522] bg-[#1a1110] px-3 py-2 text-xs font-medium text-[#f87171] hover:bg-[#261614] cursor-pointer"
                  >
                    Clear Model
                  </button>
                )}
              </div>
            </div>
            {trainMessage && (
              <div className="mt-3 rounded-sm border border-[#1f6a47] bg-[#0c1612] p-2.5 text-xs text-[#c3e9d6]">
                {trainMessage}
              </div>
            )}
            {trainError && (
              <div className="mt-3 rounded-sm border border-[#7f1d1d] bg-[#1a100f] p-2.5 text-xs text-[#f87171]">
                {trainError}
              </div>
            )}
          </section>

          {isCal01Model && trainedModel?.cal01Report && (
            <Cal01ModelReportPanel model={trainedModel} />
          )}

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Training configuration */}
            <section className="border border-[#222b38] bg-[#10151c] p-5 lg:col-span-5">
              <h2 className="text-base font-semibold text-[#eef2f6]">Custom Uploaded Dataset Training (11 Features)</h2>
              <p className="mt-1 text-xs text-[#768598]">
                Trains an ensemble of Gini-impurity decision trees on a stratified split of your preprocessed dataset and persists the model on the backend.
              </p>

              <div className="mt-4 space-y-3.5 text-xs">
                <div>
                  <div className="mb-1 flex justify-between">
                    <label htmlFor="rf-trees" className="text-[#9aa8b8]">Trees (Estimators)</label>
                    <span className="font-mono text-[#eef2f6] tabular-nums">{rfConfig.numTrees}</span>
                  </div>
                  <input
                    id="rf-trees"
                    type="range"
                    min={5}
                    max={60}
                    step={5}
                    value={rfConfig.numTrees}
                    onChange={(e) => setRfConfig({ ...rfConfig, numTrees: Number(e.target.value) })}
                    className="fireline-slider"
                  />
                </div>

                <div>
                  <div className="mb-1 flex justify-between">
                    <label htmlFor="rf-depth" className="text-[#9aa8b8]">Max Tree Depth</label>
                    <span className="font-mono text-[#eef2f6] tabular-nums">{rfConfig.maxDepth}</span>
                  </div>
                  <input
                    id="rf-depth"
                    type="range"
                    min={2}
                    max={12}
                    step={1}
                    value={rfConfig.maxDepth}
                    onChange={(e) => setRfConfig({ ...rfConfig, maxDepth: Number(e.target.value) })}
                    className="fireline-slider"
                  />
                </div>

                <div>
                  <div className="mb-1 flex justify-between">
                    <label htmlFor="rf-split" className="text-[#9aa8b8]">Held-out Test Split</label>
                    <span className="font-mono text-[#eef2f6] tabular-nums">{Math.round(rfConfig.testSplitRatio * 100)}%</span>
                  </div>
                  <input
                    id="rf-split"
                    type="range"
                    min={0.15}
                    max={0.4}
                    step={0.05}
                    value={rfConfig.testSplitRatio}
                    onChange={(e) => setRfConfig({ ...rfConfig, testSplitRatio: Number(e.target.value) })}
                    className="fireline-slider"
                  />
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="rf-feats" className="block text-[#9aa8b8] mb-1">Max Features / Split</label>
                    <input
                      id="rf-feats"
                      type="number"
                      min={1}
                      max={11}
                      value={rfConfig.maxFeatures}
                      onChange={(e) => setRfConfig({ ...rfConfig, maxFeatures: Number(e.target.value) || 3 })}
                      className="w-full border border-[#222b38] bg-[#07090c] px-2.5 py-1.5 font-mono text-xs text-[#eef2f6]"
                    />
                  </div>
                  <div>
                    <label htmlFor="rf-seed" className="block text-[#9aa8b8] mb-1">Training Seed</label>
                    <input
                      id="rf-seed"
                      type="number"
                      min={1}
                      value={rfConfig.seed}
                      onChange={(e) => setRfConfig({ ...rfConfig, seed: Number(e.target.value) || 202612 })}
                      className="w-full border border-[#222b38] bg-[#07090c] px-2.5 py-1.5 font-mono text-xs text-[#eef2f6]"
                    />
                  </div>
                </div>
              </div>

              <div className="mt-5 flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={training || !datasetReport?.canTrainModel}
                  onClick={() => void handleTrainModel()}
                  className="flex-1 bg-[#28a366] px-4 py-2 text-xs font-medium text-[#06110b] hover:bg-[#3ec481] disabled:opacity-45 cursor-pointer"
                >
                  {training ? 'Training...' : 'Train & Save Random Forest'}
                </button>
                {trainedModel && (
                  <button
                    type="button"
                    onClick={() => void handleClearModel()}
                    className="border border-[#3d2522] bg-[#1a1110] px-3 py-2 text-xs font-medium text-[#f87171] hover:bg-[#261614] cursor-pointer"
                  >
                    Clear Model
                  </button>
                )}
              </div>

              {!datasetReport?.canTrainModel && (
                <p className="mt-3 text-[11px] text-[#f2b154]">
                  Upload at least 20 unique valid labelled rows across ≥2 risk classes in the Dataset &amp; Quality tab to enable training.
                </p>
              )}

              {trainMessage && (
                <div className="mt-3 border border-[#1f6a47] bg-[#0c1612] p-2.5 text-xs text-[#c3e9d6]">
                  {trainMessage}
                </div>
              )}
              {trainError && (
                <div className="mt-3 border border-[#7f1d1d] bg-[#1a100f] p-2.5 text-xs text-[#f87171]">
                  {trainError}
                </div>
              )}
            </section>

            {/* Evaluation metrics & confusion matrix */}
            <section className="border border-[#222b38] bg-[#10151c] p-5 lg:col-span-7">
              {trainedModel ? (() => {
                const ev = trainedModel.evaluation;
                const evalMeta = buildEvaluationWarnings({
                  testCount: ev.testCount,
                  perClass: ev.perClass,
                  datasetClassification: trainedModel.datasetClassification,
                });
                const missingTestClasses = ev.missingTestClasses ?? evalMeta.missingTestClasses;
                const evaluatedClassCount = ev.evaluatedClassCount ?? evalMeta.evaluatedClassCount;
                const evalWarnings = ev.warnings ?? evalMeta.warnings;
                const classificationLabel =
                  trainedModel.datasetClassification === 'user_uploaded'
                    ? 'user_uploaded — External user dataset (not independently verified as real-world ground truth)'
                    : trainedModel.datasetClassification === 'synthetic_template_demo'
                      ? 'synthetic_template_demo — Synthetic / template data (strong metrics do not prove real-world predictive validity)'
                      : trainedModel.datasetClassification === 'blackout_cal01_calibration'
                        ? 'blackout_cal01_calibration — BLACKOUT CAL01 causal calibration cohort (single scenario, 6 features, blind isolated)'
                        : 'unknown — Source cannot be established (do not assume real-world wildfire observations)';

                return (
                <div className="space-y-5">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1e2734] pb-3">
                    <div>
                      <h2 className="text-base font-semibold text-[#eef2f6]">{trainedModel.name}</h2>
                      <p className="text-xs text-[#768598]">
                        Dataset: {trainedModel.datasetSourceName} · {ev.trainCount} train / {ev.testCount} held-out test rows (scores remain uncalibrated)
                      </p>
                    </div>
                    <span className="font-mono text-[11px] text-[#3ec481]">{trainedModel.id}</span>
                  </div>

                  {/* Validation Methodology & Dataset Provenance Disclosure */}
                  <div className="border border-[#222b38] bg-[#0b0e13] p-3.5 text-xs space-y-2.5">
                    <div className="font-semibold text-[#eef2f6]">
                      {ev.validationMethod === 'leave_one_checkpoint_out'
                        ? 'Validation method: Leave-One-Checkpoint-Out (LOCO) grouped cross-validation.'
                        : 'Validation method: Row-level random stratified train/test split.'}
                    </div>
                    {ev.validationMethod === 'leave_one_checkpoint_out' ? (
                      <div className="grid grid-cols-1 gap-1.5 text-[11px] text-[#9aa8b8] sm:grid-cols-2">
                        <div>• Complete checkpoint holdout per fold</div>
                        <div>• Train-fold-only scaling &amp; class priors</div>
                        <div>• Separate forward-only temporal split</div>
                        <div>• Single scenario (CAL01) — blind isolated</div>
                      </div>
                    ) : (
                      <div className="grid grid-cols-1 gap-1.5 text-[11px] text-[#9aa8b8] sm:grid-cols-2">
                        <div>• No incident-level grouping</div>
                        <div>• No spatial holdout</div>
                        <div>• No temporal holdout</div>
                        <div>• Records may be correlated across train &amp; test</div>
                      </div>
                    )}
                    <p className="text-[11px] text-[#768598]">
                      {ev.validationMethod === 'leave_one_checkpoint_out'
                        ? 'Metrics reflect pooled out-of-fold checkpoint generalization on CAL01 only and do not establish out-of-scenario or blind wildfire validity.'
                        : 'Metrics reflect within-dataset row splitting only and do not establish generalization to independent wildfire incidents or geographically unseen regions.'}
                    </p>
                    <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 border-t border-[#1e2734] pt-2.5 text-[11px] sm:grid-cols-4">
                      <div>
                        <span className="text-[#768598]">Train Records: </span>
                        <span className="font-mono text-[#eef2f6] tabular-nums">{ev.trainCount}</span>
                      </div>
                      <div>
                        <span className="text-[#768598]">Test Records: </span>
                        <span className="font-mono text-[#eef2f6] tabular-nums">
                          {ev.testCount} ({Math.round(ev.testSplitRatio * 100)}%)
                        </span>
                      </div>
                      <div>
                        <span className="text-[#768598]">Missing Test Classes: </span>
                        <span className={`font-mono ${missingTestClasses.length > 0 ? 'text-[#f2b154]' : 'text-[#eef2f6]'}`}>
                          {missingTestClasses.length > 0 ? missingTestClasses.join(', ') : 'None'}
                        </span>
                      </div>
                      <div>
                        <span className="text-[#768598]">Classes Evaluated: </span>
                        <span className="font-mono text-[#eef2f6] tabular-nums">{evaluatedClassCount} / 4</span>
                      </div>
                    </div>
                    <div className="text-[11px]">
                      <span className="text-[#768598]">Dataset Classification: </span>
                      <span className="font-mono text-[#eef2f6]">{classificationLabel}</span>
                    </div>
                    <div className="text-[11px] font-mono text-[#9aa8b8] tabular-nums">
                      <span className="font-sans text-[#768598]">Per-Class Test Support: </span>
                      {ev.perClass.map((c) => `${c.riskClass}: ${c.support}`).join(' · ')}
                    </div>
                  </div>

                  {/* Non-blocking Evaluation Reliability Warnings */}
                  {evalWarnings.length > 0 && (
                    <div className="border border-[#544020] bg-[#171209] p-3.5 text-xs space-y-2">
                      <div className="flex items-center gap-1.5 font-semibold text-[#f2b154]">
                        <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                        Evaluation Reliability Warnings ({evalWarnings.length}) — Non-blocking
                      </div>
                      <ul className="space-y-1.5 text-[11px] leading-relaxed text-[#f2d092]">
                        {evalWarnings.map((w) => (
                          <li key={w.code}>
                            <span className="font-semibold text-[#f2b154]">{w.title}:</span> {w.message}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <div className="border border-[#1e2734] bg-[#07090c] p-3">
                      <div className="text-[11px] text-[#768598]">Accuracy</div>
                      <div className="mt-1 font-mono text-xl font-semibold text-[#eef2f6] tabular-nums">
                        {(ev.accuracy * 100).toFixed(1)}%
                      </div>
                      <div className="mt-0.5 text-[10px] text-[#768598] tabular-nums">n = {ev.testCount} test</div>
                    </div>
                    <div className="border border-[#1e2734] bg-[#07090c] p-3">
                      <div className="text-[11px] text-[#768598]">Macro Precision</div>
                      <div className="mt-1 font-mono text-xl font-semibold text-[#eef2f6] tabular-nums">
                        {(ev.macroPrecision * 100).toFixed(1)}%
                      </div>
                      {missingTestClasses.length > 0 && (
                        <div className="mt-0.5 text-[10px] text-[#f2b154]">
                          {evaluatedClassCount}/4 classes ({missingTestClasses.join(', ')} excl.)
                        </div>
                      )}
                    </div>
                    <div className="border border-[#1e2734] bg-[#07090c] p-3">
                      <div className="text-[11px] text-[#768598]">Macro Recall</div>
                      <div className="mt-1 font-mono text-xl font-semibold text-[#eef2f6] tabular-nums">
                        {(ev.macroRecall * 100).toFixed(1)}%
                      </div>
                      {missingTestClasses.length > 0 && (
                        <div className="mt-0.5 text-[10px] text-[#f2b154]">
                          {evaluatedClassCount}/4 classes ({missingTestClasses.join(', ')} excl.)
                        </div>
                      )}
                    </div>
                    <div className="border border-[#1e2734] bg-[#07090c] p-3">
                      <div className="text-[11px] text-[#768598]">Macro F1</div>
                      <div className="mt-1 font-mono text-xl font-semibold text-[#3ec481] tabular-nums">
                        {(ev.macroF1 * 100).toFixed(1)}%
                      </div>
                      {missingTestClasses.length > 0 && (
                        <div className="mt-0.5 text-[10px] text-[#f2b154]">
                          {evaluatedClassCount}/4 classes ({missingTestClasses.join(', ')} excl.)
                        </div>
                      )}
                    </div>
                  </div>

                  {/* 4×4 Confusion Matrix */}
                  <div>
                    <h3 className="mb-2 text-xs font-semibold text-[#eef2f6]">
                      Confusion Matrix (Rows: Actual · Columns: Predicted)
                    </h3>
                    <div className="overflow-x-auto">
                      <table className="w-full min-w-[380px] border-collapse text-center font-mono text-xs tabular-nums">
                        <thead>
                          <tr>
                            <th className="p-2 text-left text-[#768598] font-sans font-normal">Actual \ Pred</th>
                            {RISK_CLASSES.map((rc) => (
                              <th key={rc} className={`p-2 font-medium ${CLASS_TEXT_COLOR[rc]}`}>
                                {rc.slice(0, 3)}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {RISK_CLASSES.map((rc, rIdx) => (
                            <tr key={rc}>
                              <td className={`border border-[#1e2734] p-2 text-left font-medium ${CLASS_TEXT_COLOR[rc]}`}>
                                {rc}
                              </td>
                              {RISK_CLASSES.map((colRc, cIdx) => {
                                const val = trainedModel.evaluation.confusionMatrix[rIdx][cIdx];
                                const isDiag = rIdx === cIdx;
                                return (
                                  <td
                                    key={colRc}
                                    className={`border border-[#1e2734] p-2 ${
                                      isDiag && val > 0
                                        ? 'bg-[#132c20] text-[#eef2f6] font-semibold'
                                        : val > 0
                                          ? 'bg-[#2a1714] text-[#f87171]'
                                          : 'bg-[#07090c] text-[#768598]'
                                    }`}
                                  >
                                    {val}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  {/* Per-class Precision/Recall/F1 */}
                  <div className="overflow-x-auto">
                    <table className="w-full min-w-[420px] text-left text-xs">
                      <thead>
                        <tr className="border-b border-[#222b38] text-[#768598]">
                          <th className="py-2 font-medium">Class</th>
                          <th className="py-2 text-right font-medium">Precision</th>
                          <th className="py-2 text-right font-medium">Recall</th>
                          <th className="py-2 text-right font-medium">F1-Score</th>
                          <th className="py-2 text-right font-medium">Support</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1e2633] font-mono tabular-nums">
                        {trainedModel.evaluation.perClass.map((cm) => (
                          <tr key={cm.riskClass}>
                            <td className={`py-2 font-sans font-medium ${CLASS_TEXT_COLOR[cm.riskClass]}`}>
                              {cm.riskClass}
                            </td>
                            <td className="py-2 text-right text-[#eef2f6]">{(cm.precision * 100).toFixed(1)}%</td>
                            <td className="py-2 text-right text-[#eef2f6]">{(cm.recall * 100).toFixed(1)}%</td>
                            <td className="py-2 text-right text-[#eef2f6]">{(cm.f1 * 100).toFixed(1)}%</td>
                            <td className="py-2 text-right text-[#9aa8b8]">{cm.support}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
                );
              })() : (
                <div className="flex h-full flex-col items-center justify-center py-12 text-center">
                  <BrainCircuit className="h-7 w-7 text-[#768598]" />
                  <h2 className="mt-3 text-base font-semibold text-[#eef2f6]">No Trained Model Metrics Available</h2>
                  <p className="mt-2 max-w-md text-xs leading-relaxed text-[#9aa8b8]">
                    Validation metrics (accuracy, precision, recall, F1-score, and confusion matrix) are only computed
                    after training the Random Forest on an uploaded labelled dataset. Zero placeholder scores are fabricated.
                  </p>
                </div>
              )}
            </section>
          </div>

          <section className="border border-[#222b38] bg-[#10151c] p-5 text-xs text-[#9aa8b8]">
            <h3 className="font-semibold text-[#eef2f6]">Architecture &amp; Adaption AI Readiness</h3>
            <p className="mt-1.5 leading-relaxed">
              The prediction stack is modularly separated under <span className="font-mono text-[#eef2f6]">src/predictive/</span> (
              <span className="font-mono">preprocessing.ts</span>, <span className="font-mono">featureEngineering.ts</span>,{' '}
              <span className="font-mono">randomForest.ts</span>, <span className="font-mono">evaluation.ts</span>,{' '}
              <span className="font-mono">riskPredictor.ts</span>). Future Adaption AI models can implement{' '}
              <span className="font-mono text-[#eef2f6]">PredictiveModelAdapter</span> to plug directly into the 64 × 64 risk map without changing UI components.
            </p>
          </section>
        </div>
      )}

      {/* TAB 4: BLACKOUT PREDICTIVE INTELLIGENCE (Independent B3/B4 Pipeline) */}
      {subTab === 'blackout' && <BlackoutPredictivePanel />}
    </div>
  );
}
