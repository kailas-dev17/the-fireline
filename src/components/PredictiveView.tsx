import { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BrainCircuit,
  Database,
  Download,
  Info,
  Trash2,
  Upload,
} from 'lucide-react';
import { getMonitoredAssetsForPreset } from '../engine/simulationEngine';
import { buildEvaluationWarnings } from '../predictive/evaluation';
import { buildCsvSchemaTemplate, resolveUploadDatasetClassification } from '../predictive/preprocessing';
import { DEFAULT_RF_CONFIG } from '../predictive/randomForest';
import { inspectCellPrediction } from '../predictive/riskPredictor';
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

type PredictiveSubTab = 'map' | 'dataset' | 'model';

const CLASS_TEXT_COLOR: Record<RiskClass, string> = {
  LOW: 'text-[#42b87e]',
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
  const [trainError, setTrainError] = useState<string | null>(null);
  const [trainMessage, setTrainMessage] = useState<string | null>(null);

  const cellInspection = useMemo(
    () =>
      inspectCellPrediction(
        selectedCell.x,
        selectedCell.y,
        grid,
        featureVectors,
        trainedModel
      ),
    [selectedCell, grid, featureVectors, trainedModel]
  );

  const isTrained = predictionSummary.modelOrigin === 'trained_random_forest' && trainedModel !== null;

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

  async function handleClearModel() {
    try {
      await firelineApi.clearPredictiveModel();
      onPredictiveStateChange({ model: null });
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
    const rc = RISK_CLASSES[predictionSummary.riskClassGrid[idx] ?? 0];
    const score = Math.round(predictionSummary.riskScoreGrid[idx] ?? 0);
    const dist = Math.round(featureVectors[idx]?.distanceToFireM ?? 0);
    return { ...asset, riskClass: rc, riskScore: score, distanceMeters: dist };
  }).sort((a, b) => b.riskScore - a.riskScore);

  return (
    <div className="space-y-6">
      {/* Honest Model Origin Banner */}
      <div
        className={`flex flex-wrap items-start justify-between gap-3 border px-4 py-3 text-xs ${
          isTrained
            ? 'border-[#23543d] bg-[#0e1a14] text-[#c5e8d6]'
            : 'border-[#3a311c] bg-[#14120c] text-[#e0c385]'
        }`}
      >
        <div className="flex items-start gap-2.5 max-w-4xl">
          <Info className={`mt-0.5 h-4 w-4 shrink-0 ${isTrained ? 'text-[#42b87e]' : 'text-[#f2b154]'}`} />
          <div>
            <span className={`font-semibold ${isTrained ? 'text-[#42b87e]' : 'text-[#f2b154]'}`}>
              {isTrained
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
              {isTrained
                ? `Predictions across all 4,096 cells use the saved Random Forest trained on "${trainedModel.datasetSourceName}" (held-out test accuracy ${(trainedModel.evaluation.accuracy * 100).toFixed(1)}%, Macro F1 ${(trainedModel.evaluation.macroF1 * 100).toFixed(1)}%). Predictive Model Risk Scores (0–100) and Forest-Averaged Leaf Class Proportions are uncalibrated model outputs (not real-world ignition probabilities) and differ from the CA Simulation Ignition-Risk Index (0–99). Spatial grid inputs use synthetic terrain, procedural vegetation/fuel, synthetic baseline moisture, and scenario-configured weather.`
                : 'Because no labelled training dataset has been uploaded and trained yet, the 4-class risk map uses a deterministic Heuristic Baseline (non-ML; HIGH ≥ 52, CRITICAL ≥ 72 on an uncalibrated 0–100 scale, distinct from the CA Simulation Ignition-Risk Index 0–99) over synthetic terrain, procedural vegetation/fuel, synthetic baseline moisture, and scenario-configured weather. Upload a CSV/JSON dataset and train the Random Forest classifier under the Dataset and Model tabs to replace it with ML predictions.'}
            </p>
          </div>
        </div>
        <div className="font-mono text-[11px] opacity-80 tabular-nums shrink-0">
          {params.windSpeedKmh} km/h {degToCompass(params.windDirectionDeg)} · {params.humidityPct}% RH · {params.vegetationMoisturePct}% fuel moist.
        </div>
      </div>

      {/* Sub-navigation bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#213029] pb-3">
        <div className="flex flex-wrap items-center gap-1 bg-[#090e0c] p-1 border border-[#213029]">
          <button
            type="button"
            onClick={() => setSubTab('map')}
            className={`px-3 py-1.5 text-xs font-medium whitespace-nowrap cursor-pointer ${
              subTab === 'map' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0] hover:text-[#e6ece8]'
            }`}
          >
            Risk Map &amp; Analysis
          </button>
          <button
            type="button"
            onClick={() => setSubTab('dataset')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium whitespace-nowrap cursor-pointer ${
              subTab === 'dataset' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0] hover:text-[#e6ece8]'
            }`}
          >
            <Database className="h-3.5 w-3.5" />
            Dataset &amp; Quality
          </button>
          <button
            type="button"
            onClick={() => setSubTab('model')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium whitespace-nowrap cursor-pointer ${
              subTab === 'model' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0] hover:text-[#e6ece8]'
            }`}
          >
            <BrainCircuit className="h-3.5 w-3.5" />
            Random Forest Model
          </button>
        </div>

        <div className="text-xs font-mono text-[#687c71] tabular-nums">
          Live sync · Step {metrics.tick} ({formatSimDuration(metrics.elapsedMinutes)}) · 4,096 cells
        </div>
      </div>

      {/* TAB 1: RISK MAP & PREDICTIVE ANALYSIS */}
      {subTab === 'map' && (
        <div className="space-y-6">
          {/* 4-Class Risk Distribution Strip */}
          <div className="grid grid-cols-2 divide-y divide-[#213029] border border-[#213029] bg-[#0f1613] md:grid-cols-4 md:divide-x md:divide-y-0">
            {RISK_CLASSES.map((rc) => (
              <div key={rc} className="p-4">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-[#98aba0]">{rc} Risk</span>
                  <span className="inline-block h-2.5 w-2.5" style={{ backgroundColor: RISK_CLASS_COLORS[rc] }} />
                </div>
                <div className={`mt-1.5 font-mono text-2xl font-semibold tabular-nums ${CLASS_TEXT_COLOR[rc]}`}>
                  {predictionSummary.classCounts[rc].toLocaleString()}
                </div>
                <div className="mt-1 text-[11px] font-mono text-[#687c71] tabular-nums">
                  {predictionSummary.classPercentages[rc]}% · {predictionSummary.classCounts[rc]} ha
                </div>
              </div>
            ))}
          </div>

          {/* Side-by-side live integration: Predicted Risk Map alongside Active Simulation */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            <section className="border border-[#213029] bg-[#0f1613] p-5 xl:col-span-6">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold text-[#e6ece8]">Predictive Model Risk Class Map</h2>
                  <p className="text-xs text-[#687c71]">
                    Click any cell to inspect 11 engineered features &amp; uncalibrated Predictive Model Risk Score (0–100)
                  </p>
                </div>
                <span className="text-[11px] font-mono text-[#98aba0]">
                  {isTrained ? 'Trained RF (Uncalibrated)' : 'Heuristic Baseline (Non-ML)'}
                </span>
              </div>

              <FireGridCanvas
                grid={grid}
                riskField={riskField}
                riskClassGrid={predictionSummary.riskClassGrid}
                params={params}
                units={units}
                layer="risk_class"
                showUnits
                showWindVectors
                showGridLines
                selectedCell={selectedCell}
                onCellInteract={(pt) => setSelectedCell(pt)}
              />

              <div className="mt-3 flex flex-wrap items-center gap-4 text-[11px] text-[#98aba0]">
                <span><span className="mr-1.5 inline-block h-2.5 w-2.5 bg-[#2d9e68]" />LOW</span>
                <span><span className="mr-1.5 inline-block h-2.5 w-2.5 bg-[#eab308]" />MODERATE</span>
                <span><span className="mr-1.5 inline-block h-2.5 w-2.5 bg-[#f97316]" />HIGH</span>
                <span><span className="mr-1.5 inline-block h-2.5 w-2.5 bg-[#dc2626]" />CRITICAL</span>
                <span><span className="mr-1.5 inline-block h-2.5 w-2.5 bg-[#282c2a]" />Burned</span>
              </div>
            </section>

            <section className="border border-[#213029] bg-[#0f1613] p-5 xl:col-span-6">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-base font-semibold text-[#e6ece8]">
                    {rightMapMode === 'fire' ? 'Active Wildfire Simulation' : 'Spread Outlook Envelope'}
                  </h2>
                  <p className="text-xs text-[#687c71]">
                    {rightMapMode === 'fire'
                      ? 'Synthetic terrain, river & WUI geometry · Updates live with scenario weather'
                      : 'Experimental simulation projection — not an operational wildfire forecast'}
                  </p>
                </div>
                <div className="flex items-center gap-1 bg-[#090e0c] p-1">
                  <button
                    type="button"
                    onClick={() => setRightMapMode('fire')}
                    className={`px-2 py-1 text-[11px] font-medium cursor-pointer ${
                      rightMapMode === 'fire' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0]'
                    }`}
                  >
                    Active Fire
                  </button>
                  <button
                    type="button"
                    onClick={() => setRightMapMode('envelope')}
                    className={`px-2 py-1 text-[11px] font-medium cursor-pointer ${
                      rightMapMode === 'envelope' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0]'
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

              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#98aba0]">
                <span>{metrics.burningCells} active · {metrics.burnedCells} burned · {metrics.spreadRateHaPerHr} ha/hr</span>
                {envelopeSummaries.map((e) => (
                  <span key={e.horizonLabel} className="font-mono tabular-nums text-[#687c71]">
                    {e.horizonLabel.split(' ')[0]}: {e.projectedBurnedHa} ha
                  </span>
                ))}
              </div>
            </section>
          </div>

          {/* Cell Risk Factor Inspector + Risk Distribution / Top Factors */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <section className="border border-[#213029] bg-[#0f1613] p-5 lg:col-span-5">
              <div className="mb-3 flex items-center justify-between gap-2 border-b border-[#1c2822] pb-3">
                <div>
                  <h2 className="text-base font-semibold text-[#e6ece8]">
                    Cell Risk Inspector ({cellInspection.x}, {cellInspection.y})
                  </h2>
                  <p className="text-xs text-[#687c71]">
                    {(cellInspection.x * 0.1).toFixed(1)} × {(cellInspection.y * 0.1).toFixed(1)} km · 1 hectare
                  </p>
                </div>
                <div className="text-right">
                  <div className={`font-mono text-sm font-bold ${CLASS_TEXT_COLOR[cellInspection.riskClass]}`}>
                    {cellInspection.riskClass}
                  </div>
                  <div
                    className="font-mono text-[11px] text-[#98aba0] tabular-nums"
                    title={
                      isTrained
                        ? 'Uncalibrated anchor-weighted score: riskScore = 0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL (Water/Firebreak=0, Burned=5, Burning=100). Class is selected separately via argMax4, so class and score can occasionally diverge near boundaries.'
                        : 'Deterministic heuristic baseline score (0–100) with direct class thresholds (LOW < 32, MODERATE ≥ 32, HIGH ≥ 52, CRITICAL ≥ 72); separate from the trained Random Forest mapping.'
                    }
                  >
                    Pred. Risk Score {cellInspection.riskScore}/100
                  </div>
                  <div className="text-[10px] text-[#687c71]">
                    Uncalibrated · {isTrained ? 'Trained RF' : 'Heuristic'}
                  </div>
                </div>
              </div>

              <div className="mb-4 border border-[#1c2822] bg-[#0b110f] px-3 py-2 text-[11px] leading-relaxed text-[#98aba0]">
                {isTrained ? (
                  <>
                    <div className="font-mono text-[10px] text-[#e6ece8]">
                      riskScore = 0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL
                    </div>
                    <p className="mt-1">
                      Uncalibrated anchor-weighted score (overrides: Water/Firebreak 0, Burned 5, Burning 100). Predicted class is independently selected using <span className="font-mono text-[#e6ece8]">argMax4</span>, so the predicted class and numerical score may occasionally appear inconsistent around class boundaries. The heuristic baseline is a separate calculation.
                    </p>
                  </>
                ) : (
                  <p>
                    Heuristic baseline scoring is a separate deterministic calculation (weighted feature signals with direct score thresholds: MODERATE ≥ 32, HIGH ≥ 52, CRITICAL ≥ 72), distinct from the trained RF mapping (<span className="font-mono text-[#e6ece8]">0*pLOW + 38*pMODERATE + 68*pHIGH + 98*pCRITICAL</span> + <span className="font-mono text-[#e6ece8]">argMax4</span>).
                  </p>
                )}
              </div>

              {isTrained && (
                <div className="mb-4 space-y-1.5">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-medium text-[#98aba0]">Forest-Averaged Leaf Class Proportions</span>
                    <span className="text-[10px] text-[#687c71]">Uncalibrated model outputs</span>
                  </div>
                  <div className="grid grid-cols-4 gap-2 text-center font-mono text-[11px] tabular-nums">
                    {RISK_CLASSES.map((rc, i) => (
                      <div key={rc} className="border border-[#1c2822] bg-[#090e0c] p-1.5">
                        <div className="text-[#687c71]">{rc.slice(0, 3)}</div>
                        <div className={CLASS_TEXT_COLOR[rc]}>
                          {Math.round((cellInspection.classProbs[i] ?? 0) * 100)}%
                        </div>
                      </div>
                    ))}
                  </div>
                  <p className="text-[10px] leading-relaxed text-[#687c71]">
                    Each decision tree contributes the empirical class proportions of its reached terminal leaf. The forest averages these proportions across trees. These values are uncalibrated model outputs, not real-world wildfire probabilities.
                  </p>
                </div>
              )}

              <div className="mb-2">
                <h3 className="text-xs font-semibold text-[#e6ece8]">Top Risk Factors (This Cell)</h3>
                <p className="mt-0.5 text-[10px] leading-relaxed text-[#687c71]">
                  {isTrained
                    ? 'Illustrative factor attribution: combines global RF MDI importance with heuristic feature-risk signals. Not a local explanation of individual tree decisions.'
                    : 'Illustrative factor attribution: combines static heuristic baseline weights with heuristic feature-risk signals (non-ML).'}
                </p>
              </div>
              <div className="mb-4 space-y-2">
                {cellInspection.topFactors.map((f) => (
                  <div key={f.feature} className="flex items-center justify-between text-xs">
                    <span className="text-[#98aba0]">
                      {f.label}{' '}
                      <span className="font-mono text-[#687c71]">({f.valueLabel})</span>
                    </span>
                    <span
                      className={`font-mono tabular-nums ${
                        f.direction === 'raises_risk' ? 'text-[#f97316]' : 'text-[#42b87e]'
                      }`}
                    >
                      {f.contributionPct}%
                    </span>
                  </div>
                ))}
              </div>

              <h3 className="mb-2 border-t border-[#1c2822] pt-3 text-xs font-semibold text-[#e6ece8]">
                All 11 Engineered Features
              </h3>
              <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-[11px]">
                {Object.entries(cellInspection.features).map(([k, v]) => {
                  const meta = FEATURE_META[k as keyof FeatureVector];
                  return (
                    <div key={k} className="flex items-center justify-between border-b border-[#141d19] py-1">
                      <span className="text-[#687c71] truncate">{meta.label}</span>
                      <span className="font-mono text-[#e6ece8] tabular-nums ml-2">
                        {typeof v === 'number' ? Number(v.toFixed(2)) : v} {meta.unit === 'freq' ? '' : meta.unit}
                      </span>
                    </div>
                  );
                })}
              </div>
            </section>

            <section className="flex flex-col gap-6 lg:col-span-7">
              {/* Top Contributing Environmental Factors */}
              <div className="border border-[#213029] bg-[#0f1613] p-5">
                <div className="mb-3">
                  <div className="flex items-center justify-between gap-2">
                    <h2 className="text-base font-semibold text-[#e6ece8]">Top Contributing Factors</h2>
                    <span className="text-[11px] text-[#687c71]">
                      {isTrained ? 'Learned RF MDI Importance (in-sample Gini)' : 'Heuristic Baseline Weights (Non-ML)'}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] leading-relaxed text-[#687c71]">
                    {isTrained
                      ? 'Learned RF MDI importance measures training-partition Gini impurity reduction. It is not held-out predictive impact or causal importance. Continuous and correlated features can distort or redistribute importance.'
                      : 'Static hand-crafted weights (summing to 100%) used by the deterministic heuristic baseline.'}
                  </p>
                </div>
                <div className="space-y-2.5">
                  {predictionSummary.topContributingFactors.slice(0, 7).map((entry) => (
                    <div key={entry.feature}>
                      <div className="mb-1 flex items-center justify-between text-xs">
                        <span className="text-[#e6ece8]">{entry.label}</span>
                        <span className="font-mono text-[#98aba0] tabular-nums">{entry.importancePct}%</span>
                      </div>
                      <div className="h-1.5 w-full bg-[#1a2620]">
                        <div
                          className="h-full bg-[#42b87e]"
                          style={{ width: `${Math.min(100, entry.importancePct * 2.5)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Highest-Risk Regions */}
              <div className="border border-[#213029] bg-[#0f1613] p-5">
                <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
                  <h2 className="text-base font-semibold text-[#e6ece8]">Highest-Risk Regions</h2>
                  <span className="text-[11px] text-[#687c71]">Mean Predictive Model Risk Score (0–100, uncalibrated)</span>
                </div>
                <div className="divide-y divide-[#1a2620]">
                  {predictionSummary.highestRiskRegions.map((reg) => (
                    <div key={reg.sector} className="flex items-center justify-between gap-3 py-2.5 text-xs">
                      <div>
                        <div className="font-medium text-[#e6ece8]">{reg.sector}</div>
                        <div className="text-[11px] text-[#687c71] font-mono tabular-nums">
                          {reg.criticalCells} critical · {reg.highCells} high cells
                        </div>
                      </div>
                      <div className="text-right">
                        <div className={`font-mono font-semibold ${CLASS_TEXT_COLOR[reg.dominantClass]}`}>
                          {reg.dominantClass}
                        </div>
                        <div className="font-mono text-[11px] text-[#98aba0] tabular-nums">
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
            <section className="border border-[#213029] bg-[#0f1613]">
              <div className="border-b border-[#213029] px-5 py-3.5">
                <h2 className="text-sm font-semibold text-[#e6ece8]">Areas Vulnerable to Future Propagation</h2>
                <p className="text-[11px] text-[#687c71]">
                  Highest-scoring unburned cells (Predictive Model Risk Score 0–100, uncalibrated)
                </p>
              </div>
              {predictionSummary.vulnerableZones.length === 0 ? (
                <div className="p-5 text-xs text-[#687c71]">
                  No unburned cells are currently flagged as HIGH or CRITICAL under present weather conditions.
                </div>
              ) : (
                <div className="divide-y divide-[#1a2620]">
                  {predictionSummary.vulnerableZones.map((z) => (
                    <button
                      key={`${z.x}-${z.y}`}
                      type="button"
                      onClick={() => setSelectedCell({ x: z.x, y: z.y })}
                      className="flex w-full items-center justify-between px-5 py-3 text-left text-xs hover:bg-[#141d19] cursor-pointer"
                    >
                      <div>
                        <span className="font-mono text-[#e6ece8] tabular-nums">
                          Cell ({z.x}, {z.y})
                        </span>
                        <span className="ml-2 text-[#687c71]">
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

            <section className="border border-[#213029] bg-[#0f1613]">
              <div className="border-b border-[#213029] px-5 py-3.5">
                <h2 className="text-sm font-semibold text-[#e6ece8]">Illustrative Asset Exposure</h2>
                <p className="text-[11px] text-[#687c71]">
                  Demonstration coordinates evaluated on Predictive Model Risk Score (0–100, uncalibrated)
                </p>
              </div>
              <div className="divide-y divide-[#1a2620]">
                {assetRows.map((a) => (
                  <button
                    key={a.id}
                    type="button"
                    onClick={() => setSelectedCell(a.gridCell)}
                    className="flex w-full items-center justify-between px-5 py-3 text-left text-xs hover:bg-[#141d19] cursor-pointer"
                  >
                    <div>
                      <div className="font-medium text-[#e6ece8]">{a.name}</div>
                      <div className="text-[11px] text-[#687c71] font-mono tabular-nums">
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
          <section className="border border-[#213029] bg-[#0f1613] p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-[#e6ece8]">Upload CSV or JSON Training Dataset</h2>
                <p className="text-xs text-[#687c71]">
                  Pipeline validates types, imputes or rejects missing values, flags duplicates &amp; IQR outliers, and never silently drops invalid rows.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleDownloadTemplate}
                  className="inline-flex items-center gap-1.5 border border-[#2e4238] bg-[#141d19] px-3 py-1.5 text-xs font-medium text-[#e6ece8] hover:bg-[#1a2620] cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Schema Template CSV
                </button>
                {datasetReport && (
                  <button
                    type="button"
                    onClick={() => void handleClearDataset()}
                    className="inline-flex items-center gap-1.5 border border-[#3d2522] bg-[#1a1110] px-3 py-1.5 text-xs font-medium text-[#ef6a56] hover:bg-[#261614] cursor-pointer"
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
                  <label htmlFor="missing-strategy" className="block text-xs font-medium text-[#98aba0]">
                    Missing / Invalid Value Policy
                  </label>
                  <select
                    id="missing-strategy"
                    value={missingStrategy}
                    onChange={(e) => setMissingStrategy(e.target.value as MissingValueStrategy)}
                    className="mt-1.5 w-full border border-[#213029] bg-[#090e0c] px-3 py-2 text-xs text-[#e6ece8]"
                  >
                    <option value="impute_median">Impute with column median (flag row as repaired)</option>
                    <option value="reject_row">Reject row from training (keep in audit log)</option>
                  </select>
                </div>

                <div>
                  <label htmlFor="dataset-origin" className="block text-xs font-medium text-[#98aba0]">
                    Dataset Origin Classification
                  </label>
                  <select
                    id="dataset-origin"
                    value={uploadOrigin}
                    onChange={(e) => setUploadOrigin(e.target.value as DatasetClassification)}
                    className="mt-1.5 w-full border border-[#213029] bg-[#090e0c] px-3 py-2 text-xs text-[#e6ece8]"
                  >
                    <option value="unknown">unknown — Source cannot be established (default)</option>
                    <option value="user_uploaded">user_uploaded — External user dataset (not real-world verified)</option>
                    <option value="synthetic_template_demo">synthetic_template_demo — Synthetic or template-derived data</option>
                  </select>
                  <p className="mt-1 text-[10px] text-[#687c71]">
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
                  className="flex w-full flex-col items-center justify-center border border-dashed border-[#2e4238] bg-[#090e0c] px-5 py-8 text-center hover:bg-[#101815] disabled:opacity-50 cursor-pointer"
                >
                  <Upload className="h-5 w-5 text-[#42b87e]" />
                  <span className="mt-2 text-xs font-medium text-[#e6ece8]">
                    {uploading ? 'Processing dataset...' : 'Select CSV or JSON file'}
                  </span>
                  <span className="mt-1 text-[11px] text-[#687c71]">
                    Expected columns: temperatureC, humidityPct, windSpeedKmh, windDirectionAlignment, vegetationDensity, vegetationMoisturePct, elevationM, slopeDeg, distanceToFireM, neighborBurningCount, historicalFireOccurrence (opt), risk_class
                  </span>
                </button>
              </div>

              <div className="flex flex-col space-y-2 lg:col-span-7">
                <div className="flex items-center justify-between">
                  <label htmlFor="paste-dataset" className="text-xs font-medium text-[#98aba0]">
                    Or Paste CSV / JSON Payload Directly
                  </label>
                  <select
                    value={pasteFormat}
                    onChange={(e) => setPasteFormat(e.target.value as 'csv' | 'json')}
                    className="border border-[#213029] bg-[#090e0c] px-2 py-1 text-[11px] text-[#e6ece8]"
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
                  className="w-full flex-1 border border-[#213029] bg-[#090e0c] p-3 font-mono text-[11px] text-[#e6ece8] placeholder-[#687c71] focus:border-[#42b87e] focus:outline-none"
                />
                <div className="flex justify-end">
                  <button
                    type="button"
                    disabled={uploading || !pasteText.trim()}
                    onClick={() =>
                      void processUpload(pasteText, pasteFormat, `pasted_dataset.${pasteFormat}`, uploadOrigin)
                    }
                    className="bg-[#2d9e68] px-4 py-2 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] disabled:opacity-45 cursor-pointer"
                  >
                    Preprocess &amp; Audit Data
                  </button>
                </div>
              </div>
            </div>

            {datasetMessage && (
              <div className="mt-4 border border-[#23543d] bg-[#0e1a14] px-3 py-2 text-xs text-[#c5e8d6]">
                {datasetMessage}
              </div>
            )}
            {datasetError && (
              <div className="mt-4 border border-[#5a2a24] bg-[#1a100f] px-3 py-2 text-xs text-[#ef6a56]">
                {datasetError}
              </div>
            )}
          </section>

          {/* Dataset Quality Report */}
          {datasetReport ? (
            <div className="space-y-6">
              <div className="grid grid-cols-2 divide-y divide-[#213029] border border-[#213029] bg-[#0f1613] md:grid-cols-6 md:divide-x md:divide-y-0">
                <div className="p-4">
                  <div className="text-[11px] text-[#98aba0]">Total Rows</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">{datasetReport.totalRows}</div>
                </div>
                <div className="p-4">
                  <div className="text-[11px] text-[#98aba0]">Valid</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#42b87e] tabular-nums">{datasetReport.validRows}</div>
                </div>
                <div className="p-4">
                  <div className="text-[11px] text-[#98aba0]">Repaired</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#eab308] tabular-nums">{datasetReport.repairedRows}</div>
                </div>
                <div className="p-4">
                  <div className="text-[11px] text-[#98aba0]">Rejected</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#ef6a56] tabular-nums">{datasetReport.rejectedRows}</div>
                </div>
                <div className="p-4">
                  <div className="text-[11px] text-[#98aba0]">Duplicates</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#f97316] tabular-nums">{datasetReport.duplicateRows}</div>
                </div>
                <div className="p-4">
                  <div className="text-[11px] text-[#98aba0]">IQR Outliers</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">{datasetReport.outlierRows}</div>
                </div>
              </div>

              <section className="border border-[#213029] bg-[#0f1613] p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-[#e6ece8]">
                      Quality Summary — {datasetReport.sourceName}
                    </h3>
                    <p className="text-[11px] text-[#687c71]">
                      {datasetReport.dataClassification === 'user_uploaded'
                        ? 'user_uploaded — External user dataset (not independently verified as real-world observations)'
                        : datasetReport.dataClassification === 'synthetic_template_demo'
                          ? 'synthetic_template_demo — Synthetic or template-derived dataset (not real-world observations)'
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
                <ul className="space-y-1 text-xs text-[#98aba0]">
                  {datasetReport.readinessNotes.map((n, i) => (
                    <li key={i}>• {n}</li>
                  ))}
                </ul>
              </section>

              {/* Feature stats & normalization table */}
              <section className="border border-[#213029] bg-[#0f1613]">
                <div className="border-b border-[#213029] px-5 py-3">
                  <h3 className="text-sm font-semibold text-[#e6ece8]">Feature Statistics &amp; Normalization</h3>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full min-w-[700px] text-left text-xs">
                    <thead>
                      <tr className="border-b border-[#213029] text-[#687c71]">
                        <th className="px-5 py-2.5 font-medium">Feature</th>
                        <th className="px-4 py-2.5 text-right font-medium">Mean</th>
                        <th className="px-4 py-2.5 text-right font-medium">Std</th>
                        <th className="px-4 py-2.5 text-right font-medium">Median</th>
                        <th className="px-4 py-2.5 text-right font-medium">Min – Max</th>
                        <th className="px-4 py-2.5 text-right font-medium">Missing</th>
                        <th className="px-5 py-2.5 text-right font-medium">Outliers</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1a2620] font-mono tabular-nums">
                      {datasetReport.featureStats.map((s) => (
                        <tr key={s.feature} className="hover:bg-[#141d19]">
                          <td className="px-5 py-2 font-sans text-[#e6ece8]">{FEATURE_META[s.feature].label}</td>
                          <td className="px-4 py-2 text-right text-[#e6ece8]">{s.mean.toFixed(2)}</td>
                          <td className="px-4 py-2 text-right text-[#98aba0]">{s.std.toFixed(2)}</td>
                          <td className="px-4 py-2 text-right text-[#98aba0]">{s.median.toFixed(2)}</td>
                          <td className="px-4 py-2 text-right text-[#687c71]">
                            {s.min.toFixed(1)} – {s.max.toFixed(1)}
                          </td>
                          <td className={`px-4 py-2 text-right ${s.missingCount > 0 ? 'text-[#eab308]' : 'text-[#687c71]'}`}>
                            {s.missingCount}
                          </td>
                          <td className={`px-5 py-2 text-right ${s.outlierCount > 0 ? 'text-[#f97316]' : 'text-[#687c71]'}`}>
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
                <section className="border border-[#213029] bg-[#0f1613]">
                  <div className="border-b border-[#213029] px-5 py-3 flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-[#e6ece8]">
                      Validation Issue Audit Log ({datasetReport.totalIssuesCount} flagged)
                    </h3>
                    <span className="text-[11px] text-[#687c71]">Showing first {datasetReport.issuesSample.length}</span>
                  </div>
                  <div className="max-h-72 overflow-auto">
                    <table className="w-full min-w-[640px] text-left text-xs">
                      <thead>
                        <tr className="border-b border-[#213029] text-[#687c71]">
                          <th className="px-5 py-2 font-medium">Row</th>
                          <th className="px-4 py-2 font-medium">Field</th>
                          <th className="px-4 py-2 font-medium">Issue</th>
                          <th className="px-4 py-2 font-medium">Raw Value</th>
                          <th className="px-5 py-2 font-medium">Action Taken</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a2620]">
                        {datasetReport.issuesSample.map((iss, i) => (
                          <tr key={i} className="hover:bg-[#141d19]">
                            <td className="px-5 py-2 font-mono text-[#98aba0] tabular-nums">#{iss.rowIndex}</td>
                            <td className="px-4 py-2 font-mono text-[#e6ece8]">{iss.field}</td>
                            <td className={`px-4 py-2 ${iss.severity === 'error' ? 'text-[#ef6a56]' : 'text-[#eab308]'}`}>
                              {iss.type.replace('_', ' ')}
                            </td>
                            <td className="px-4 py-2 font-mono text-[#687c71]">{iss.rawValue || 'empty'}</td>
                            <td className="px-5 py-2 text-[#98aba0]">{iss.actionTaken}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}
            </div>
          ) : (
            <div className="border border-[#213029] bg-[#0f1613] p-8 text-center text-xs text-[#687c71]">
              No dataset uploaded yet. Upload a labelled CSV or JSON file above to inspect its quality report, or download the CSV schema template to inspect the expected column headers.
            </div>
          )}
        </div>
      )}

      {/* TAB 3: RANDOM FOREST TRAINING, EVALUATION & CONFUSION MATRIX */}
      {subTab === 'model' && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Training configuration */}
            <section className="border border-[#213029] bg-[#0f1613] p-5 lg:col-span-5">
              <h2 className="text-base font-semibold text-[#e6ece8]">Random Forest Classifier Training</h2>
              <p className="mt-1 text-xs text-[#687c71]">
                Trains an ensemble of Gini-impurity decision trees on a stratified split of your preprocessed dataset and persists the model on the backend.
              </p>

              <div className="mt-4 space-y-3.5 text-xs">
                <div>
                  <div className="mb-1 flex justify-between">
                    <label htmlFor="rf-trees" className="text-[#98aba0]">Trees (Estimators)</label>
                    <span className="font-mono text-[#e6ece8] tabular-nums">{rfConfig.numTrees}</span>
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
                    <label htmlFor="rf-depth" className="text-[#98aba0]">Max Tree Depth</label>
                    <span className="font-mono text-[#e6ece8] tabular-nums">{rfConfig.maxDepth}</span>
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
                    <label htmlFor="rf-split" className="text-[#98aba0]">Held-out Test Split</label>
                    <span className="font-mono text-[#e6ece8] tabular-nums">{Math.round(rfConfig.testSplitRatio * 100)}%</span>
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
                    <label htmlFor="rf-feats" className="block text-[#98aba0] mb-1">Max Features / Split</label>
                    <input
                      id="rf-feats"
                      type="number"
                      min={1}
                      max={11}
                      value={rfConfig.maxFeatures}
                      onChange={(e) => setRfConfig({ ...rfConfig, maxFeatures: Number(e.target.value) || 3 })}
                      className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 font-mono text-xs text-[#e6ece8]"
                    />
                  </div>
                  <div>
                    <label htmlFor="rf-seed" className="block text-[#98aba0] mb-1">Training Seed</label>
                    <input
                      id="rf-seed"
                      type="number"
                      min={1}
                      value={rfConfig.seed}
                      onChange={(e) => setRfConfig({ ...rfConfig, seed: Number(e.target.value) || 202612 })}
                      className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 font-mono text-xs text-[#e6ece8]"
                    />
                  </div>
                </div>
              </div>

              <div className="mt-5 flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={training || !datasetReport?.canTrainModel}
                  onClick={() => void handleTrainModel()}
                  className="flex-1 bg-[#2d9e68] px-4 py-2 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] disabled:opacity-45 cursor-pointer"
                >
                  {training ? 'Training...' : 'Train & Save Random Forest'}
                </button>
                {trainedModel && (
                  <button
                    type="button"
                    onClick={() => void handleClearModel()}
                    className="border border-[#3d2522] bg-[#1a1110] px-3 py-2 text-xs font-medium text-[#ef6a56] hover:bg-[#261614] cursor-pointer"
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
                <div className="mt-3 border border-[#23543d] bg-[#0e1a14] p-2.5 text-xs text-[#c5e8d6]">
                  {trainMessage}
                </div>
              )}
              {trainError && (
                <div className="mt-3 border border-[#5a2a24] bg-[#1a100f] p-2.5 text-xs text-[#ef6a56]">
                  {trainError}
                </div>
              )}
            </section>

            {/* Evaluation metrics & confusion matrix */}
            <section className="border border-[#213029] bg-[#0f1613] p-5 lg:col-span-7">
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
                      : 'unknown — Source cannot be established (do not assume real-world wildfire observations)';

                return (
                <div className="space-y-5">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1c2822] pb-3">
                    <div>
                      <h2 className="text-base font-semibold text-[#e6ece8]">{trainedModel.name}</h2>
                      <p className="text-xs text-[#687c71]">
                        Dataset: {trainedModel.datasetSourceName} · {ev.trainCount} train / {ev.testCount} held-out test rows (scores remain uncalibrated)
                      </p>
                    </div>
                    <span className="font-mono text-[11px] text-[#42b87e]">{trainedModel.id}</span>
                  </div>

                  {/* Validation Methodology & Dataset Provenance Disclosure */}
                  <div className="border border-[#213029] bg-[#0b110f] p-3.5 text-xs space-y-2.5">
                    <div className="font-semibold text-[#e6ece8]">
                      Validation method: Row-level random stratified train/test split.
                    </div>
                    <div className="grid grid-cols-1 gap-1.5 text-[11px] text-[#98aba0] sm:grid-cols-2">
                      <div>• No incident-level grouping</div>
                      <div>• No spatial holdout</div>
                      <div>• No temporal holdout</div>
                      <div>• Records may be correlated across train &amp; test</div>
                    </div>
                    <p className="text-[11px] text-[#687c71]">
                      Metrics reflect within-dataset row splitting only and do not establish generalization to independent wildfire incidents or geographically unseen regions.
                    </p>
                    <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 border-t border-[#1c2822] pt-2.5 text-[11px] sm:grid-cols-4">
                      <div>
                        <span className="text-[#687c71]">Train Records: </span>
                        <span className="font-mono text-[#e6ece8] tabular-nums">{ev.trainCount}</span>
                      </div>
                      <div>
                        <span className="text-[#687c71]">Test Records: </span>
                        <span className="font-mono text-[#e6ece8] tabular-nums">
                          {ev.testCount} ({Math.round(ev.testSplitRatio * 100)}%)
                        </span>
                      </div>
                      <div>
                        <span className="text-[#687c71]">Missing Test Classes: </span>
                        <span className={`font-mono ${missingTestClasses.length > 0 ? 'text-[#f2b154]' : 'text-[#e6ece8]'}`}>
                          {missingTestClasses.length > 0 ? missingTestClasses.join(', ') : 'None'}
                        </span>
                      </div>
                      <div>
                        <span className="text-[#687c71]">Classes Evaluated: </span>
                        <span className="font-mono text-[#e6ece8] tabular-nums">{evaluatedClassCount} / 4</span>
                      </div>
                    </div>
                    <div className="text-[11px]">
                      <span className="text-[#687c71]">Dataset Classification: </span>
                      <span className="font-mono text-[#e6ece8]">{classificationLabel}</span>
                    </div>
                    <div className="text-[11px] font-mono text-[#98aba0] tabular-nums">
                      <span className="font-sans text-[#687c71]">Per-Class Test Support: </span>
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
                      <ul className="space-y-1.5 text-[11px] leading-relaxed text-[#e0c385]">
                        {evalWarnings.map((w) => (
                          <li key={w.code}>
                            <span className="font-semibold text-[#f2b154]">{w.title}:</span> {w.message}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                    <div className="border border-[#1c2822] bg-[#090e0c] p-3">
                      <div className="text-[11px] text-[#687c71]">Accuracy</div>
                      <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">
                        {(ev.accuracy * 100).toFixed(1)}%
                      </div>
                      <div className="mt-0.5 text-[10px] text-[#687c71] tabular-nums">n = {ev.testCount} test</div>
                    </div>
                    <div className="border border-[#1c2822] bg-[#090e0c] p-3">
                      <div className="text-[11px] text-[#687c71]">Macro Precision</div>
                      <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">
                        {(ev.macroPrecision * 100).toFixed(1)}%
                      </div>
                      {missingTestClasses.length > 0 && (
                        <div className="mt-0.5 text-[10px] text-[#f2b154]">
                          {evaluatedClassCount}/4 classes ({missingTestClasses.join(', ')} excl.)
                        </div>
                      )}
                    </div>
                    <div className="border border-[#1c2822] bg-[#090e0c] p-3">
                      <div className="text-[11px] text-[#687c71]">Macro Recall</div>
                      <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">
                        {(ev.macroRecall * 100).toFixed(1)}%
                      </div>
                      {missingTestClasses.length > 0 && (
                        <div className="mt-0.5 text-[10px] text-[#f2b154]">
                          {evaluatedClassCount}/4 classes ({missingTestClasses.join(', ')} excl.)
                        </div>
                      )}
                    </div>
                    <div className="border border-[#1c2822] bg-[#090e0c] p-3">
                      <div className="text-[11px] text-[#687c71]">Macro F1</div>
                      <div className="mt-1 font-mono text-xl font-semibold text-[#42b87e] tabular-nums">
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
                    <h3 className="mb-2 text-xs font-semibold text-[#e6ece8]">
                      Confusion Matrix (Rows: Actual · Columns: Predicted)
                    </h3>
                    <div className="overflow-x-auto">
                      <table className="w-full min-w-[380px] border-collapse text-center font-mono text-xs tabular-nums">
                        <thead>
                          <tr>
                            <th className="p-2 text-left text-[#687c71] font-sans font-normal">Actual \ Pred</th>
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
                              <td className={`border border-[#1c2822] p-2 text-left font-medium ${CLASS_TEXT_COLOR[rc]}`}>
                                {rc}
                              </td>
                              {RISK_CLASSES.map((colRc, cIdx) => {
                                const val = trainedModel.evaluation.confusionMatrix[rIdx][cIdx];
                                const isDiag = rIdx === cIdx;
                                return (
                                  <td
                                    key={colRc}
                                    className={`border border-[#1c2822] p-2 ${
                                      isDiag && val > 0
                                        ? 'bg-[#132c20] text-[#e6ece8] font-semibold'
                                        : val > 0
                                          ? 'bg-[#2a1714] text-[#ef6a56]'
                                          : 'bg-[#090e0c] text-[#687c71]'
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
                        <tr className="border-b border-[#213029] text-[#687c71]">
                          <th className="py-2 font-medium">Class</th>
                          <th className="py-2 text-right font-medium">Precision</th>
                          <th className="py-2 text-right font-medium">Recall</th>
                          <th className="py-2 text-right font-medium">F1-Score</th>
                          <th className="py-2 text-right font-medium">Support</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1a2620] font-mono tabular-nums">
                        {trainedModel.evaluation.perClass.map((cm) => (
                          <tr key={cm.riskClass}>
                            <td className={`py-2 font-sans font-medium ${CLASS_TEXT_COLOR[cm.riskClass]}`}>
                              {cm.riskClass}
                            </td>
                            <td className="py-2 text-right text-[#e6ece8]">{(cm.precision * 100).toFixed(1)}%</td>
                            <td className="py-2 text-right text-[#e6ece8]">{(cm.recall * 100).toFixed(1)}%</td>
                            <td className="py-2 text-right text-[#e6ece8]">{(cm.f1 * 100).toFixed(1)}%</td>
                            <td className="py-2 text-right text-[#98aba0]">{cm.support}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
                );
              })() : (
                <div className="flex h-full flex-col items-center justify-center py-12 text-center">
                  <BrainCircuit className="h-7 w-7 text-[#687c71]" />
                  <h2 className="mt-3 text-base font-semibold text-[#e6ece8]">No Trained Model Metrics Available</h2>
                  <p className="mt-2 max-w-md text-xs leading-relaxed text-[#98aba0]">
                    Validation metrics (accuracy, precision, recall, F1-score, and confusion matrix) are only computed
                    after training the Random Forest on an uploaded labelled dataset. Zero placeholder scores are fabricated.
                  </p>
                </div>
              )}
            </section>
          </div>

          <section className="border border-[#213029] bg-[#0f1613] p-5 text-xs text-[#98aba0]">
            <h3 className="font-semibold text-[#e6ece8]">Architecture &amp; Adaption AI Readiness</h3>
            <p className="mt-1.5 leading-relaxed">
              The prediction stack is modularly separated under <span className="font-mono text-[#e6ece8]">src/predictive/</span> (
              <span className="font-mono">preprocessing.ts</span>, <span className="font-mono">featureEngineering.ts</span>,{' '}
              <span className="font-mono">randomForest.ts</span>, <span className="font-mono">evaluation.ts</span>,{' '}
              <span className="font-mono">riskPredictor.ts</span>). Future Adaption AI models can implement{' '}
              <span className="font-mono text-[#e6ece8]">PredictiveModelAdapter</span> to plug directly into the 64 × 64 risk map without changing UI components.
            </p>
          </section>
        </div>
      )}
    </div>
  );
}
