import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Download,
  FileJson,
  FileSpreadsheet,
  FlaskConical,
  Layers,
  Play,
  RotateCcw,
  Save,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
  Upload,
  WifiOff,
} from 'lucide-react';
import { clampEnvironmentalParams } from '../engine/envParams';
import { PRESET_META } from '../engine/gridInit';
import {
  serializeCleanedDatasetToCsv,
  serializeCleanedDatasetToJson,
  serializeQualityReportToJson,
  serializeScenarioBundleToJson,
  serializeScenarioHistoryToCsv,
  serializeValidationIssuesToCsv,
} from '../envData/exportUtils';
import { parseEnvDataset, validateAndCleanEnvDataset } from '../envData/ingestion';
import {
  buildSyntheticEnvDemoCsv,
  resolveScenarioInputsFromDataset,
} from '../envData/mapping';
import { runOfflineScenarioSimulation } from '../envData/offlineRunner';
import type {
  EnvAggregationStrategy,
  EnvDatasetAsset,
  EnvDatasetFormat,
  EnvMissingValuePolicy,
  EnvOriginClassification,
  EnvParsedDataset,
  EnvTemporalMode,
  EnvUnit,
  EnvVariableKey,
  EnvVariableMappingRule,
  OfflineScenarioAsset,
  OfflineScenarioConfig,
  OfflineScenarioRunResult,
} from '../envData/types';
import { ENV_VARIABLE_META, UNIT_LABELS } from '../envData/units';
import { firelineApi } from '../lib/api';
import { triggerTextDownload } from '../optimization/exportUtils';
import type {
  EnvironmentalParams,
  GridPoint,
  TerrainPresetId,
} from '../types/fireline';

interface EnvironmentalDataViewProps {
  currentPresetId: TerrainPresetId;
  currentParams: EnvironmentalParams;
  currentSeed: number;
  currentIgnition: GridPoint;
  onApplyToLiveSim: (payload: {
    presetId: TerrainPresetId;
    seed: number;
    initialIgnition: GridPoint;
    params: EnvironmentalParams;
  }) => void;
}

type WorkflowStepId =
  | 'import'
  | 'inspect'
  | 'validate'
  | 'map'
  | 'transform'
  | 'configure'
  | 'run'
  | 'results'
  | 'assets';

const WORKFLOW_STEPS: { id: WorkflowStepId; label: string; short: string }[] = [
  { id: 'import', label: '1. Import Dataset', short: 'Import' },
  { id: 'inspect', label: '2. Inspect Dataset', short: 'Inspect' },
  { id: 'validate', label: '3. Validate Data', short: 'Validate' },
  { id: 'map', label: '4. Map Variables', short: 'Map' },
  { id: 'transform', label: '5. Review Transforms', short: 'Transforms' },
  { id: 'configure', label: '6. Configure Scenario', short: 'Configure' },
  { id: 'run', label: '7. Run Offline', short: 'Run' },
  { id: 'results', label: '8. Inspect Results', short: 'Results' },
  { id: 'assets', label: '9. Save & Export', short: 'Assets' },
];

const LOCAL_STORAGE_KEY = 'the_fireline_f3_env_assets_v1';

const ALL_VAR_KEYS = Object.keys(ENV_VARIABLE_META) as EnvVariableKey[];

function formatOriginBadge(
  classification: 'observed' | 'synthetic' | 'mixed' | 'preset_default' | EnvOriginClassification
): { label: string; cls: string } {
  switch (classification) {
    case 'observed':
      return { label: 'Observed', cls: 'border-[#2d9e68]/60 bg-[#11261c] text-[#42b87e]' };
    case 'synthetic':
      return { label: 'Synthetic', cls: 'border-[#e59834]/60 bg-[#231b0e] text-[#f2b154]' };
    case 'mixed':
      return { label: 'Mixed Origin', cls: 'border-[#5c9bd1]/60 bg-[#111c26] text-[#8bc2f0]' };
    case 'derived':
      return { label: 'Derived', cls: 'border-[#5c9bd1]/60 bg-[#111c26] text-[#8bc2f0]' };
    case 'estimated_imputed':
      return { label: 'Imputed', cls: 'border-[#e59834]/60 bg-[#231b0e] text-[#f2b154]' };
    case 'preset_default':
      return { label: 'Preset Default', cls: 'border-[#3b4d44] bg-[#141c18] text-[#98aba0]' };
    case 'missing':
      return { label: 'Missing / Default', cls: 'border-[#3b4d44] bg-[#141c18] text-[#687c71]' };
    default:
      return { label: 'Unknown Origin', cls: 'border-[#ef6a56]/50 bg-[#241310] text-[#ef6a56]' };
  }
}

function readLocalFallback(): { datasets: EnvDatasetAsset[]; scenarios: OfflineScenarioAsset[] } {
  try {
    const raw = window.localStorage.getItem(LOCAL_STORAGE_KEY);
    if (!raw) return { datasets: [], scenarios: [] };
    const parsed = JSON.parse(raw) as {
      datasets?: EnvDatasetAsset[];
      scenarios?: OfflineScenarioAsset[];
    };
    return {
      datasets: Array.isArray(parsed.datasets) ? parsed.datasets : [],
      scenarios: Array.isArray(parsed.scenarios) ? parsed.scenarios : [],
    };
  } catch {
    return { datasets: [], scenarios: [] };
  }
}

function writeLocalFallback(datasets: EnvDatasetAsset[], scenarios: OfflineScenarioAsset[]) {
  try {
    window.localStorage.setItem(
      LOCAL_STORAGE_KEY,
      JSON.stringify({ datasets, scenarios, savedAt: new Date().toISOString() })
    );
  } catch {
    // Ignore storage quota errors silently
  }
}

function makeScenarioId(): string {
  return `SCEN-${Date.now().toString(36).toUpperCase()}-${Math.floor(Math.random() * 1296)
    .toString(36)
    .toUpperCase()
    .padStart(2, '0')}`;
}

export function EnvironmentalDataView({
  currentPresetId,
  currentParams,
  currentSeed,
  currentIgnition,
  onApplyToLiveSim,
}: EnvironmentalDataViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [step, setStep] = useState<WorkflowStepId>('import');
  const [notice, setNotice] = useState<{ kind: 'ok' | 'warn' | 'err'; text: string } | null>(null);
  const [offlineLocalMode, setOfflineLocalMode] = useState(false);

  // Import inputs
  const [rawContent, setRawContent] = useState('');
  const [sourceName, setSourceName] = useState('environmental_dataset.csv');
  const [formatChoice, setFormatChoice] = useState<'auto' | EnvDatasetFormat>('auto');
  const [originClass, setOriginClass] = useState<Exclude<EnvOriginClassification, 'missing'>>('unknown');
  const [sourceDescription, setSourceDescription] = useState('');

  // Parsed & mapping state
  const [parsedDataset, setParsedDataset] = useState<EnvParsedDataset | null>(null);
  const [activeDatasetId, setActiveDatasetId] = useState<string | null>(null);
  const [mappings, setMappings] = useState<EnvVariableMappingRule[]>([]);
  const [missingPolicy, setMissingPolicy] = useState<EnvMissingValuePolicy>('flag_only');

  // Scenario config
  const [scenarioName, setScenarioName] = useState(`${PRESET_META[currentPresetId].name} Offline Scenario`);
  const [scenarioDesc, setScenarioDesc] = useState(
    'Deterministic offline wildfire simulation scenario derived from imported environmental data.'
  );
  const [presetId, setPresetId] = useState<TerrainPresetId>(currentPresetId);
  const [seed, setSeed] = useState<number>(currentSeed);
  const [durationSteps, setDurationSteps] = useState<number>(30);
  const [ignition, setIgnition] = useState<GridPoint>({ ...currentIgnition });
  const [aggregationStrategy, setAggregationStrategy] = useState<EnvAggregationStrategy>('mean');
  const [temporalMode, setTemporalMode] = useState<EnvTemporalMode>('static_aggregated');
  const [deriveElevationOffset, setDeriveElevationOffset] = useState(true);
  const [deriveMoistureFromPrecipitation, setDeriveMoistureFromPrecipitation] = useState(false);

  // Run results & persisted assets
  const [lastResult, setLastResult] = useState<OfflineScenarioRunResult | null>(null);
  const [activeScenarioId, setActiveScenarioId] = useState<string>(() => makeScenarioId());
  const [savedDatasets, setSavedDatasets] = useState<EnvDatasetAsset[]>([]);
  const [savedScenarios, setSavedScenarios] = useState<OfflineScenarioAsset[]>([]);
  const [loadingAssets, setLoadingAssets] = useState(true);
  const [busyAction, setBusyAction] = useState(false);

  // Load persisted assets from server API, falling back gracefully to localStorage when offline
  useEffect(() => {
    let active = true;
    firelineApi
      .getEnvDataState()
      .then((res) => {
        if (!active) return;
        setSavedDatasets(res.datasets);
        setSavedScenarios(res.scenarios);
        writeLocalFallback(res.datasets, res.scenarios);
        setOfflineLocalMode(false);
      })
      .catch(() => {
        if (!active) return;
        const local = readLocalFallback();
        setSavedDatasets(local.datasets);
        setSavedScenarios(local.scenarios);
        setOfflineLocalMode(true);
      })
      .finally(() => {
        if (active) setLoadingAssets(false);
      });
    return () => {
      active = false;
    };
  }, []);

  // Reactive validation + parameter resolution
  const validatedDataset = useMemo(() => {
    if (!parsedDataset) return null;
    try {
      return validateAndCleanEnvDataset({
        parsed: parsedDataset,
        mappings,
        missingValuePolicy: missingPolicy,
        originClassification: originClass,
        sourceDescription: sourceDescription.trim() || undefined,
      });
    } catch {
      return null;
    }
  }, [parsedDataset, mappings, missingPolicy, originClass, sourceDescription]);

  const resolvedInputs = useMemo(() => {
    if (!validatedDataset) return null;
    try {
      return resolveScenarioInputsFromDataset({
        dataset: validatedDataset,
        mappings,
        presetId,
        seed,
        baseParams: currentParams,
        aggregationStrategy,
        deriveMoistureFromPrecipitation,
        deriveElevationOffset,
      });
    } catch {
      return null;
    }
  }, [
    validatedDataset,
    mappings,
    presetId,
    seed,
    currentParams,
    aggregationStrategy,
    deriveMoistureFromPrecipitation,
    deriveElevationOffset,
  ]);

  const effectiveParams = useMemo(
    () => clampEnvironmentalParams(resolvedInputs?.params ?? currentParams),
    [resolvedInputs, currentParams]
  );

  const effectiveClassification = resolvedInputs?.scenarioClassification ?? 'preset_default';

  function buildScenarioConfigSnapshot(id = activeScenarioId): OfflineScenarioConfig {
    const now = new Date().toISOString();
    const defaultParamSources = Object.fromEntries(
      (Object.keys(currentParams) as Array<keyof EnvironmentalParams>).map((k) => [
        k,
        {
          paramKey: k,
          value: currentParams[k],
          unit: '',
          sourceKind: 'defaulted' as const,
          originClassification: 'missing' as const,
          sourceColumn: null,
          originalUnit: null,
          aggregationUsed: 'preset_default' as const,
          note: 'Preset default (no dataset imported).',
        },
      ])
    ) as OfflineScenarioConfig['paramSources'];

    return {
      id,
      name: scenarioName.trim() || `${PRESET_META[presetId].name} Offline Scenario`,
      description: scenarioDesc.trim(),
      presetId,
      seed,
      durationSteps: Math.max(1, Math.min(90, Math.round(durationSteps))),
      initialIgnition: { ...ignition },
      baseParams: clampEnvironmentalParams(currentParams),
      resolvedParams: effectiveParams,
      datasetAssetId: activeDatasetId,
      datasetName: parsedDataset?.sourceName ?? null,
      mappingConfig: mappings,
      missingValuePolicy: missingPolicy,
      aggregationStrategy,
      temporalMode:
        temporalMode === 'step_sequence' && (resolvedInputs?.temporalSequence.length ?? 0) >= 2
          ? 'step_sequence'
          : 'static_aggregated',
      deriveMoistureFromPrecipitation,
      deriveElevationOffset,
      originClassification: originClass,
      scenarioClassification: effectiveClassification,
      paramSources: resolvedInputs?.paramSources ?? defaultParamSources,
      spatialOverrideCount: resolvedInputs?.spatialOverrides.length ?? 0,
      createdAt: now,
      updatedAt: now,
    };
  }

  function handleParseDataset(override?: {
    content: string;
    name: string;
    fmt: 'auto' | EnvDatasetFormat;
    origin: Exclude<EnvOriginClassification, 'missing'>;
    desc: string;
  }) {
    const text = override?.content ?? rawContent;
    const name = (override?.name ?? sourceName).trim() || 'dataset.csv';
    const fmt = override?.fmt ?? formatChoice;
    const origin = override?.origin ?? originClass;
    const desc = override?.desc ?? sourceDescription;

    if (!text.trim()) {
      setNotice({ kind: 'err', text: 'Paste CSV/JSON data or upload a file before parsing.' });
      return;
    }
    try {
      const parsed = parseEnvDataset({
        content: text,
        format: fmt === 'auto' ? undefined : fmt,
        sourceName: name,
      });
      setParsedDataset(parsed);
      setActiveDatasetId(parsed.datasetId);
      setMappings(parsed.suggestedMappings);
      setSourceName(parsed.sourceName);
      setOriginClass(origin);
      setSourceDescription(desc);
      setLastResult(null);
      setActiveScenarioId(makeScenarioId());
      setNotice({
        kind: 'ok',
        text: `Parsed ${parsed.rawRows.length} record(s) across ${parsed.headers.length} column(s) (${parsed.format.toUpperCase()}). Origin labeled "${origin}".`,
      });
      setStep('inspect');
    } catch (err) {
      setNotice({
        kind: 'err',
        text: err instanceof Error ? err.message : 'Unable to parse dataset.',
      });
    }
  }

  function handleLoadSyntheticDemo() {
    const demoCsv = buildSyntheticEnvDemoCsv();
    const desc =
      'Built-in SYNTHETIC demonstration dataset (6 hourly steps, mixed °F, m/s, fractional moisture, grid coords). Not real-world observations.';
    setRawContent(demoCsv);
    setSourceName('synthetic_demo_multistep.csv');
    setFormatChoice('csv');
    setOriginClass('synthetic');
    setSourceDescription(desc);
    handleParseDataset({
      content: demoCsv,
      name: 'synthetic_demo_multistep.csv',
      fmt: 'csv',
      origin: 'synthetic',
      desc,
    });
  }

  async function handleFileUpload(file: File | null) {
    if (!file) return;
    if (file.size > 5_000_000) {
      setNotice({ kind: 'err', text: 'File exceeds the 5 MB limit for local offline dataset import.' });
      return;
    }
    const text = await file.text();
    const inferredFmt: 'auto' | EnvDatasetFormat = file.name.toLowerCase().endsWith('.json')
      ? 'json'
      : file.name.toLowerCase().endsWith('.csv')
        ? 'csv'
        : 'auto';
    setRawContent(text);
    setSourceName(file.name);
    setFormatChoice(inferredFmt);
    handleParseDataset({
      content: text,
      name: file.name,
      fmt: inferredFmt,
      origin: originClass,
      desc: sourceDescription || `Imported from local file ${file.name}`,
    });
  }

  function handleUpdateMapping(
    column: string,
    patch: Partial<Pick<EnvVariableMappingRule, 'enabled' | 'targetVariable' | 'sourceUnit'>>
  ) {
    setMappings((prev) => {
      const existing = prev.find((m) => m.sourceColumn === column);
      if (!existing) {
        const target = patch.targetVariable ?? 'temperature';
        return [
          ...prev,
          {
            sourceColumn: column,
            targetVariable: target,
            sourceUnit: patch.sourceUnit ?? ENV_VARIABLE_META[target].canonicalUnit,
            enabled: patch.enabled ?? true,
          },
        ];
      }
      return prev.map((m) => {
        if (m.sourceColumn !== column) return m;
        const nextTarget = patch.targetVariable ?? m.targetVariable;
        const allowed = ENV_VARIABLE_META[nextTarget].allowedUnits;
        const nextUnit: EnvUnit =
          patch.sourceUnit && allowed.includes(patch.sourceUnit)
            ? patch.sourceUnit
            : allowed.includes(m.sourceUnit)
              ? m.sourceUnit
              : ENV_VARIABLE_META[nextTarget].canonicalUnit;
        return {
          ...m,
          ...patch,
          targetVariable: nextTarget,
          sourceUnit: nextUnit,
        };
      });
    });
  }

  function handleRunOfflineSimulation() {
    try {
      const config = buildScenarioConfigSnapshot();
      const result = runOfflineScenarioSimulation({
        config,
        resolvedInputs,
      });
      setLastResult(result);
      setNotice({
        kind: 'ok',
        text: `Offline simulation completed in ${result.runtimeMs} ms (Seed ${result.seed}, ${result.finalTick} ticks, Checksum ${result.finalGridSnapshotChecksum}). Zero external AI or network calls.`,
      });
      setStep('results');
    } catch (err) {
      setNotice({
        kind: 'err',
        text: err instanceof Error ? err.message : 'Offline simulation failed.',
      });
    }
  }

  async function handleSaveDatasetAsset() {
    if (!parsedDataset || !validatedDataset) {
      setNotice({ kind: 'warn', text: 'Import and validate a dataset before saving.' });
      return;
    }
    setBusyAction(true);
    const asset: EnvDatasetAsset = {
      id: activeDatasetId ?? parsedDataset.datasetId,
      name: parsedDataset.sourceName,
      originalFilename: parsedDataset.sourceName,
      format: parsedDataset.format,
      sourceDescription: validatedDataset.provenance.sourceDescription,
      originClassification: originClass,
      importedAtIso: parsedDataset.importedAtIso,
      rawContent: parsedDataset.rawContent,
      recordCount: validatedDataset.records.length,
      mappingConfig: mappings,
      missingValuePolicy: missingPolicy,
      qualityReport: validatedDataset.qualityReport,
      provenance: validatedDataset.provenance,
    };

    try {
      const res = await firelineApi.saveEnvDataset(asset);
      setSavedDatasets(res.datasets);
      setActiveDatasetId(res.dataset.id);
      writeLocalFallback(res.datasets, savedScenarios);
      setOfflineLocalMode(false);
      setNotice({ kind: 'ok', text: `Saved dataset asset "${res.dataset.name}" (${res.dataset.id}).` });
    } catch {
      const nextDatasets = [asset, ...savedDatasets.filter((d) => d.id !== asset.id)].slice(0, 20);
      setSavedDatasets(nextDatasets);
      writeLocalFallback(nextDatasets, savedScenarios);
      setOfflineLocalMode(true);
      setNotice({
        kind: 'warn',
        text: `Server unavailable — saved dataset "${asset.name}" locally in browser storage.`,
      });
    } finally {
      setBusyAction(false);
    }
  }

  async function handleSaveScenarioAsset() {
    setBusyAction(true);
    const config = buildScenarioConfigSnapshot();
    const asset: OfflineScenarioAsset = {
      config,
      lastResult: lastResult?.scenarioId === config.id ? lastResult : lastResult
        ? { ...lastResult, scenarioId: config.id }
        : null,
    };

    try {
      const res = await firelineApi.saveEnvScenario(asset);
      setSavedScenarios(res.scenarios);
      writeLocalFallback(savedDatasets, res.scenarios);
      setOfflineLocalMode(false);
      setNotice({ kind: 'ok', text: `Saved offline scenario "${config.name}" (${config.id}).` });
    } catch {
      const nextScenarios = [asset, ...savedScenarios.filter((s) => s.config.id !== asset.config.id)].slice(0, 30);
      setSavedScenarios(nextScenarios);
      writeLocalFallback(savedDatasets, nextScenarios);
      setOfflineLocalMode(true);
      setNotice({
        kind: 'warn',
        text: `Server unavailable — saved scenario "${config.name}" locally in browser storage.`,
      });
    } finally {
      setBusyAction(false);
    }
  }

  async function handleDeleteDataset(id: string) {
    setBusyAction(true);
    try {
      const res = await firelineApi.deleteEnvDataset(id);
      setSavedDatasets(res.datasets);
      writeLocalFallback(res.datasets, savedScenarios);
      setNotice({ kind: 'ok', text: `Deleted dataset ${id}.` });
    } catch {
      const next = savedDatasets.filter((d) => d.id !== id);
      setSavedDatasets(next);
      writeLocalFallback(next, savedScenarios);
      setOfflineLocalMode(true);
      setNotice({ kind: 'warn', text: `Removed dataset ${id} from local browser storage.` });
    } finally {
      setBusyAction(false);
    }
  }

  async function handleDeleteScenario(id: string) {
    setBusyAction(true);
    try {
      const res = await firelineApi.deleteEnvScenario(id);
      setSavedScenarios(res.scenarios);
      writeLocalFallback(savedDatasets, res.scenarios);
      setNotice({ kind: 'ok', text: `Deleted scenario ${id}.` });
    } catch {
      const next = savedScenarios.filter((s) => s.config.id !== id);
      setSavedScenarios(next);
      writeLocalFallback(savedDatasets, next);
      setOfflineLocalMode(true);
      setNotice({ kind: 'warn', text: `Removed scenario ${id} from local browser storage.` });
    } finally {
      setBusyAction(false);
    }
  }

  function handleLoadDatasetAsset(asset: EnvDatasetAsset) {
    try {
      const parsed = parseEnvDataset({
        content: asset.rawContent,
        format: asset.format,
        sourceName: asset.originalFilename,
        datasetId: asset.id,
        importedAtIso: asset.importedAtIso,
      });
      setRawContent(asset.rawContent);
      setSourceName(asset.originalFilename);
      setFormatChoice(asset.format);
      setOriginClass(asset.originClassification);
      setSourceDescription(asset.sourceDescription);
      setParsedDataset(parsed);
      setActiveDatasetId(asset.id);
      setMappings(asset.mappingConfig);
      setMissingPolicy(asset.missingValuePolicy);
      setLastResult(null);
      setNotice({ kind: 'ok', text: `Reloaded dataset "${asset.name}" (${asset.recordCount} records).` });
      setStep('validate');
    } catch (err) {
      setNotice({
        kind: 'err',
        text: err instanceof Error ? err.message : 'Unable to reload dataset asset.',
      });
    }
  }

  function handleRerunScenarioAsset(asset: OfflineScenarioAsset) {
    const linked = asset.config.datasetAssetId
      ? savedDatasets.find((d) => d.id === asset.config.datasetAssetId) ?? null
      : null;

    let resolvedForRun = null;
    if (linked) {
      const parsed = parseEnvDataset({
        content: linked.rawContent,
        format: linked.format,
        sourceName: linked.originalFilename,
        datasetId: linked.id,
        importedAtIso: linked.importedAtIso,
      });
      const validated = validateAndCleanEnvDataset({
        parsed,
        mappings: asset.config.mappingConfig,
        missingValuePolicy: asset.config.missingValuePolicy,
        originClassification: linked.originClassification,
        sourceDescription: linked.sourceDescription,
      });
      resolvedForRun = resolveScenarioInputsFromDataset({
        dataset: validated,
        mappings: asset.config.mappingConfig,
        presetId: asset.config.presetId,
        seed: asset.config.seed,
        baseParams: asset.config.baseParams,
        aggregationStrategy: asset.config.aggregationStrategy,
        deriveMoistureFromPrecipitation: asset.config.deriveMoistureFromPrecipitation,
        deriveElevationOffset: asset.config.deriveElevationOffset,
      });
      setParsedDataset(parsed);
      setActiveDatasetId(linked.id);
      setRawContent(linked.rawContent);
      setOriginClass(linked.originClassification);
      setSourceDescription(linked.sourceDescription);
    }

    const res = runOfflineScenarioSimulation({
      config: asset.config,
      resolvedInputs: resolvedForRun,
    });
    setActiveScenarioId(asset.config.id);
    setScenarioName(asset.config.name);
    setScenarioDesc(asset.config.description);
    setPresetId(asset.config.presetId);
    setSeed(asset.config.seed);
    setDurationSteps(asset.config.durationSteps);
    setIgnition({ ...asset.config.initialIgnition });
    setAggregationStrategy(asset.config.aggregationStrategy);
    setTemporalMode(asset.config.temporalMode);
    setDeriveElevationOffset(asset.config.deriveElevationOffset);
    setDeriveMoistureFromPrecipitation(asset.config.deriveMoistureFromPrecipitation);
    setMappings(asset.config.mappingConfig);
    setMissingPolicy(asset.config.missingValuePolicy);
    setLastResult(res);

    const updated = savedScenarios.map((s) =>
      s.config.id === asset.config.id ? { config: asset.config, lastResult: res } : s
    );
    setSavedScenarios(updated);
    writeLocalFallback(savedDatasets, updated);

    setNotice({
      kind: 'ok',
      text: `Re-ran "${asset.config.name}" offline — Checksum ${res.finalGridSnapshotChecksum} (${res.finalMetrics.totalAffectedHa.toFixed(1)} ha).`,
    });
    setStep('results');
  }

  function handleExportBundle() {
    const config = buildScenarioConfigSnapshot();
    const datasetAsset = activeDatasetId
      ? savedDatasets.find((d) => d.id === activeDatasetId) ?? null
      : null;
    const bundle = serializeScenarioBundleToJson(
      { config, lastResult },
      datasetAsset
    );
    triggerTextDownload(`${config.id.toLowerCase()}_bundle.json`, bundle, 'application/json');
  }

  const originBadge = formatOriginBadge(effectiveClassification);
  const currentPresetMeta = PRESET_META[presetId];
  const datasetCoverage = validatedDataset?.qualityReport.coverage;

  return (
    <div className="space-y-5">
      {/* Top Status & Offline Verification Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 border border-[#213029] bg-[#0f1613] px-4 py-3">
        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          <span className="inline-flex items-center gap-1.5 border border-[#2d9e68]/60 bg-[#11261c] px-2.5 py-1 font-mono text-[#42b87e]">
            <ShieldCheck className="h-3.5 w-3.5" />
            Offline Engine · Zero External AI
          </span>
          <span className={`inline-flex items-center gap-1.5 border px-2.5 py-1 font-mono ${originBadge.cls}`}>
            {originBadge.label}
          </span>
          {offlineLocalMode && (
            <span className="inline-flex items-center gap-1.5 border border-[#e59834]/60 bg-[#231b0e] px-2.5 py-1 font-mono text-[#f2b154]">
              <WifiOff className="h-3.5 w-3.5" />
              Local Browser Storage Mode
            </span>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs text-[#98aba0] font-mono tabular-nums">
          <span>Preset: {currentPresetMeta.name}</span>
          <span className="text-[#3b4d44]">|</span>
          <span>Seed: {seed}</span>
          {parsedDataset && (
            <>
              <span className="text-[#3b4d44]">|</span>
              <span>{parsedDataset.rawRows.length} rows</span>
            </>
          )}
        </div>
      </div>

      {/* Inline Notification */}
      {notice && (
        <div
          className={`flex items-start justify-between gap-3 border px-4 py-2.5 text-xs ${
            notice.kind === 'err'
              ? 'border-[#ef6a56]/50 bg-[#241310] text-[#f59c8d]'
              : notice.kind === 'warn'
                ? 'border-[#e59834]/50 bg-[#231b0e] text-[#f2c478]'
                : 'border-[#2d9e68]/50 bg-[#0e1f17] text-[#84d8ad]'
          }`}
        >
          <span>{notice.text}</span>
          <button
            type="button"
            onClick={() => setNotice(null)}
            className="shrink-0 text-[11px] opacity-80 hover:opacity-100 cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* 9-Stage Workflow Ribbon */}
      <div className="overflow-x-auto border border-[#213029] bg-[#0b110f]">
        <div className="flex min-w-max divide-x divide-[#213029]">
          {WORKFLOW_STEPS.map((s) => {
            const active = step === s.id;
            const disabled =
              (s.id === 'inspect' || s.id === 'validate' || s.id === 'map' || s.id === 'transform') &&
              !parsedDataset;
            return (
              <button
                key={s.id}
                type="button"
                disabled={disabled}
                onClick={() => setStep(s.id)}
                className={`px-3.5 py-2.5 text-xs font-medium whitespace-nowrap transition-colors ${
                  active
                    ? 'bg-[#15201b] text-[#42b87e]'
                    : disabled
                      ? 'text-[#44544c] cursor-not-allowed'
                      : 'text-[#98aba0] hover:bg-[#101815] hover:text-[#e6ece8] cursor-pointer'
                }`}
              >
                <span className="hidden xl:inline">{s.label}</span>
                <span className="xl:hidden">{s.short}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* STEP 1: IMPORT DATASET */}
      {step === 'import' && (
        <div className="grid gap-5 lg:grid-cols-[1.4fr_1fr]">
          <section className="border border-[#213029] bg-[#0f1613] p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[#e6ece8]">Import Environmental Dataset</h2>
                <p className="text-xs text-[#687c71]">
                  Upload or paste CSV / JSON records. Partial datasets are supported and never silently altered.
                </p>
              </div>
              <button
                type="button"
                onClick={handleLoadSyntheticDemo}
                className="inline-flex items-center gap-1.5 border border-[#e59834]/60 bg-[#231b0e] px-3 py-1.5 text-xs font-medium text-[#f2b154] hover:bg-[#2d2312] cursor-pointer"
              >
                <FlaskConical className="h-3.5 w-3.5" />
                Load Synthetic Demo CSV
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,.json,.txt"
                className="hidden"
                onChange={(e) => void handleFileUpload(e.target.files?.[0] ?? null)}
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-2 border border-[#2d9e68]/60 bg-[#15201b] px-3.5 py-2 text-xs font-medium text-[#e6ece8] hover:bg-[#1a2922] cursor-pointer"
              >
                <Upload className="h-3.5 w-3.5 text-[#42b87e]" />
                Upload CSV / JSON File
              </button>
              <span className="text-[11px] text-[#687c71]">Max 5 MB · Processed locally in browser</span>
            </div>

            <div>
              <label className="mb-1.5 block text-[11px] uppercase tracking-wider text-[#687c71]">
                Raw CSV or JSON Content
              </label>
              <textarea
                value={rawContent}
                onChange={(e) => setRawContent(e.target.value)}
                rows={10}
                placeholder={'timestamp,temperature_c,humidity_pct,wind_speed_kmh,wind_direction_deg\n2026-08-14T12:00:00Z,34,18,26,315'}
                className="w-full border border-[#213029] bg-[#090e0c] p-3 font-mono text-xs text-[#e6ece8] placeholder:text-[#44544c] focus:border-[#2d9e68] focus:outline-none"
              />
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => handleParseDataset()}
                className="inline-flex items-center gap-1.5 bg-[#2d9e68] px-4 py-2 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
              >
                <Database className="h-3.5 w-3.5" />
                Parse & Inspect Dataset
              </button>
            </div>
          </section>

          <aside className="border border-[#213029] bg-[#0f1613] p-5 space-y-4">
            <h3 className="text-sm font-semibold text-[#e6ece8]">Dataset Metadata & Provenance</h3>

            <div>
              <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                Filename / Source Label
              </label>
              <input
                type="text"
                value={sourceName}
                onChange={(e) => setSourceName(e.target.value)}
                className="w-full border border-[#213029] bg-[#090e0c] px-3 py-2 font-mono text-xs text-[#e6ece8] focus:border-[#2d9e68] focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                  Format
                </label>
                <select
                  value={formatChoice}
                  onChange={(e) => setFormatChoice(e.target.value as 'auto' | EnvDatasetFormat)}
                  className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-2 text-xs text-[#e6ece8] focus:border-[#2d9e68] focus:outline-none"
                >
                  <option value="auto">Auto-detect</option>
                  <option value="csv">CSV</option>
                  <option value="json">JSON</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                  Data Origin
                </label>
                <select
                  value={originClass}
                  onChange={(e) =>
                    setOriginClass(e.target.value as Exclude<EnvOriginClassification, 'missing'>)
                  }
                  className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-2 text-xs text-[#e6ece8] focus:border-[#2d9e68] focus:outline-none"
                >
                  <option value="unknown">Unknown (unverified)</option>
                  <option value="observed">Observed (real station/field)</option>
                  <option value="synthetic">Synthetic / Demo</option>
                  <option value="derived">Derived</option>
                  <option value="estimated_imputed">Estimated / Imputed</option>
                </select>
              </div>
            </div>

            <div>
              <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                Source Description
              </label>
              <textarea
                value={sourceDescription}
                onChange={(e) => setSourceDescription(e.target.value)}
                rows={3}
                placeholder="Document sensor network, station ID, synthetic generator, or archive citation."
                className="w-full border border-[#213029] bg-[#090e0c] p-2.5 text-xs text-[#e6ece8] placeholder:text-[#44544c] focus:border-[#2d9e68] focus:outline-none"
              />
            </div>

            <div className="border border-[#213029] bg-[#090e0c] p-3 text-[11px] leading-relaxed text-[#98aba0] space-y-1.5">
              <div className="font-semibold text-[#e6ece8]">Supported Variables</div>
              <p>
                Temperature (°C/°F/K), relative humidity (% / 0–1), wind speed (km/h, m/s, mph), wind direction (°),
                precipitation (mm/in), vegetation moisture (% / 0–1), fuel load, elevation (m/ft), slope (° or ×),
                land-cover class, forest density, timestamps, and optional lat/lon or gridX/gridY coordinates.
              </p>
              <p className="text-[#f2b154]">
                Origin transparency: never label synthetic, demo, or unverified files as Observed.
              </p>
            </div>
          </aside>
        </div>
      )}

      {/* STEP 2: INSPECT DATASET */}
      {step === 'inspect' && parsedDataset && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              { k: 'Source', v: parsedDataset.sourceName },
              { k: 'Format', v: parsedDataset.format.toUpperCase() },
              { k: 'Records', v: String(parsedDataset.rawRows.length) },
              { k: 'Columns', v: String(parsedDataset.headers.length) },
            ].map((item) => (
              <div key={item.k} className="border border-[#213029] bg-[#0f1613] p-3.5">
                <div className="text-[11px] uppercase tracking-wider text-[#687c71]">{item.k}</div>
                <div className="mt-1 truncate font-mono text-sm text-[#e6ece8] tabular-nums">{item.v}</div>
              </div>
            ))}
          </div>

          <section className="border border-[#213029] bg-[#0f1613]">
            <div className="flex items-center justify-between border-b border-[#213029] px-4 py-3">
              <h2 className="text-sm font-semibold text-[#e6ece8]">Column Profiles</h2>
              <button
                type="button"
                onClick={() => setStep('validate')}
                className="bg-[#2d9e68] px-3 py-1.5 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
              >
                Next: Validate Data
              </button>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#213029] bg-[#0b110f] text-[11px] uppercase tracking-wider text-[#687c71]">
                  <tr>
                    <th className="px-4 py-2.5">Column</th>
                    <th className="px-3 py-2.5">Type</th>
                    <th className="px-3 py-2.5">Missing</th>
                    <th className="px-3 py-2.5">Distinct</th>
                    <th className="px-3 py-2.5">Unit</th>
                    <th className="px-3 py-2.5">Suggested Mapping</th>
                    <th className="px-3 py-2.5">Samples</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1a2620] font-mono tabular-nums">
                  {parsedDataset.profiles.map((p) => (
                    <tr key={p.column} className="hover:bg-[#131d19]">
                      <td className="px-4 py-2 text-[#e6ece8]">{p.column}</td>
                      <td className="px-3 py-2 text-[#98aba0]">{p.detectedType}</td>
                      <td className="px-3 py-2 text-[#98aba0]">{p.missingPct.toFixed(1)}%</td>
                      <td className="px-3 py-2 text-[#98aba0]">{p.distinctCount}</td>
                      <td className="px-3 py-2 text-[#e6ece8]">
                        {UNIT_LABELS[p.detectedUnit]}
                        {p.unitInconsistent && (
                          <span className="ml-1.5 text-[#ef6a56]">(mixed)</span>
                        )}
                      </td>
                      <td className="px-3 py-2 font-sans">
                        {p.suggestedVariable ? (
                          <span className={p.requiresManualMapping ? 'text-[#f2b154]' : 'text-[#42b87e]'}>
                            {ENV_VARIABLE_META[p.suggestedVariable].label}
                            {p.requiresManualMapping ? ' · confirm' : ''}
                          </span>
                        ) : (
                          <span className="text-[#ef6a56]">Manual mapping required</span>
                        )}
                      </td>
                      <td className="px-3 py-2 text-[#687c71] max-w-[200px] truncate">
                        {p.sampleValues.join(', ')}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="border border-[#213029] bg-[#0f1613]">
            <div className="border-b border-[#213029] px-4 py-3 text-sm font-semibold text-[#e6ece8]">
              Raw Record Preview (first 12 rows)
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-[11px] tabular-nums">
                <thead className="border-b border-[#213029] bg-[#0b110f] text-[#687c71]">
                  <tr>
                    <th className="px-3 py-2">#</th>
                    {parsedDataset.headers.map((h) => (
                      <th key={h} className="px-3 py-2 whitespace-nowrap">{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1a2620]">
                  {parsedDataset.rawRows.slice(0, 12).map((row, i) => (
                    <tr key={i} className="hover:bg-[#131d19]">
                      <td className="px-3 py-1.5 text-[#687c71]">{i + 1}</td>
                      {parsedDataset.headers.map((h) => (
                        <td key={h} className="px-3 py-1.5 text-[#98aba0] whitespace-nowrap">
                          {row[h] ?? ''}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {/* STEP 3: VALIDATE DATA */}
      {step === 'validate' && validatedDataset && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3 border border-[#213029] bg-[#0f1613] px-4 py-3">
            <div className="flex flex-wrap items-center gap-3 text-xs">
              <span className="text-[#98aba0]">Missing-value policy:</span>
              <button
                type="button"
                onClick={() => setMissingPolicy('flag_only')}
                className={`border px-3 py-1 cursor-pointer ${
                  missingPolicy === 'flag_only'
                    ? 'border-[#2d9e68] bg-[#15201b] text-[#42b87e]'
                    : 'border-[#213029] bg-[#090e0c] text-[#98aba0]'
                }`}
              >
                Flag Only (preserve nulls)
              </button>
              <button
                type="button"
                onClick={() => setMissingPolicy('impute_median')}
                className={`border px-3 py-1 cursor-pointer ${
                  missingPolicy === 'impute_median'
                    ? 'border-[#e59834] bg-[#231b0e] text-[#f2b154]'
                    : 'border-[#213029] bg-[#090e0c] text-[#98aba0]'
                }`}
              >
                Impute Column Median (logged)
              </button>
            </div>
            <button
              type="button"
              onClick={() => setStep('map')}
              className="bg-[#2d9e68] px-3 py-1.5 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
            >
              Next: Map Variables
            </button>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {[
              { k: 'Total', v: validatedDataset.qualityReport.totalRecords, cls: 'text-[#e6ece8]' },
              { k: 'Valid', v: validatedDataset.qualityReport.validRecords, cls: 'text-[#42b87e]' },
              { k: 'Repaired', v: validatedDataset.qualityReport.repairedRecords, cls: 'text-[#f2b154]' },
              { k: 'Invalid', v: validatedDataset.qualityReport.invalidRecords, cls: 'text-[#ef6a56]' },
              { k: 'Duplicates', v: validatedDataset.qualityReport.duplicateCount, cls: 'text-[#f2b154]' },
              { k: 'Issues', v: validatedDataset.qualityReport.totalIssuesCount, cls: 'text-[#98aba0]' },
            ].map((item) => (
              <div key={item.k} className="border border-[#213029] bg-[#0f1613] p-3.5">
                <div className="text-[11px] uppercase tracking-wider text-[#687c71]">{item.k}</div>
                <div className={`mt-1 font-mono text-lg font-semibold tabular-nums ${item.cls}`}>
                  {item.v}
                </div>
              </div>
            ))}
          </div>

          {datasetCoverage && (
            <div className="grid gap-3 md:grid-cols-2">
              <div className="border border-[#213029] bg-[#0f1613] p-4 text-xs space-y-1.5">
                <div className="font-semibold text-[#e6ece8]">Spatial Coverage</div>
                <div className="font-mono text-[#98aba0] tabular-nums">
                  Geo coords: {datasetCoverage.spatial.uniqueGeoPoints} unique · Grid coords:{' '}
                  {datasetCoverage.spatial.uniqueGridPoints} unique ·{' '}
                  <span className={datasetCoverage.spatial.sufficient ? 'text-[#42b87e]' : 'text-[#f2b154]'}>
                    {datasetCoverage.spatial.sufficient ? 'Sufficient' : 'Limited / Uniform fallback'}
                  </span>
                </div>
              </div>
              <div className="border border-[#213029] bg-[#0f1613] p-4 text-xs space-y-1.5">
                <div className="font-semibold text-[#e6ece8]">Temporal Coverage</div>
                <div className="font-mono text-[#98aba0] tabular-nums">
                  Valid timestamps: {datasetCoverage.temporal.validTimestampCount} · Span:{' '}
                  {datasetCoverage.temporal.spanHours !== null
                    ? `${datasetCoverage.temporal.spanHours.toFixed(1)} h`
                    : 'N/A'}{' '}
                  ·{' '}
                  <span className={datasetCoverage.temporal.sufficient ? 'text-[#42b87e]' : 'text-[#f2b154]'}>
                    {datasetCoverage.temporal.sufficient ? 'Multi-step capable' : 'Static aggregation'}
                  </span>
                </div>
              </div>
            </div>
          )}

          <section className="border border-[#213029] bg-[#0f1613]">
            <div className="border-b border-[#213029] px-4 py-3 text-sm font-semibold text-[#e6ece8]">
              Validation Issues ({validatedDataset.qualityReport.validationWarnings.length})
            </div>
            {validatedDataset.qualityReport.validationWarnings.length === 0 ? (
              <div className="flex items-center gap-2 p-5 text-xs text-[#42b87e]">
                <CheckCircle2 className="h-4 w-4" />
                Zero validation issues detected across current mappings.
              </div>
            ) : (
              <div className="max-h-96 overflow-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 border-b border-[#213029] bg-[#0b110f] text-[11px] uppercase tracking-wider text-[#687c71]">
                    <tr>
                      <th className="px-3 py-2">Row</th>
                      <th className="px-3 py-2">Column</th>
                      <th className="px-3 py-2">Severity</th>
                      <th className="px-3 py-2">Type</th>
                      <th className="px-3 py-2">Message</th>
                      <th className="px-3 py-2">Action Taken</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2620]">
                    {validatedDataset.qualityReport.validationWarnings.slice(0, 120).map((w, i) => (
                      <tr key={i} className="hover:bg-[#131d19]">
                        <td className="px-3 py-2 font-mono text-[#98aba0] tabular-nums">
                          {w.rowIndex === 0 ? 'ALL' : w.rowIndex}
                        </td>
                        <td className="px-3 py-2 font-mono text-[#e6ece8]">{w.column}</td>
                        <td
                          className={`px-3 py-2 font-mono uppercase text-[10px] ${
                            w.severity === 'error'
                              ? 'text-[#ef6a56]'
                              : w.severity === 'warning'
                                ? 'text-[#f2b154]'
                                : 'text-[#98aba0]'
                          }`}
                        >
                          {w.severity}
                        </td>
                        <td className="px-3 py-2 font-mono text-[#98aba0]">{w.type}</td>
                        <td className="px-3 py-2 text-[#e6ece8]">{w.message}</td>
                        <td className="px-3 py-2 text-[#687c71]">{w.actionTaken}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}

      {/* STEP 4: MAP VARIABLES */}
      {step === 'map' && parsedDataset && (
        <section className="border border-[#213029] bg-[#0f1613]">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#213029] px-4 py-3">
            <div>
              <h2 className="text-sm font-semibold text-[#e6ece8]">Interactive Variable & Unit Mapping</h2>
              <p className="text-xs text-[#687c71]">
                Ambiguous or unknown columns remain disabled until you explicitly map and confirm units.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setStep('transform')}
              className="bg-[#2d9e68] px-3 py-1.5 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
            >
              Next: Review Transforms
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#213029] bg-[#0b110f] text-[11px] uppercase tracking-wider text-[#687c71]">
                <tr>
                  <th className="px-4 py-2.5">Use</th>
                  <th className="px-3 py-2.5">Source Column</th>
                  <th className="px-3 py-2.5">Target Variable</th>
                  <th className="px-3 py-2.5">Source Unit</th>
                  <th className="px-3 py-2.5">Canonical Unit</th>
                  <th className="px-3 py-2.5">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1a2620]">
                {parsedDataset.profiles.map((p) => {
                  const rule = mappings.find((m) => m.sourceColumn === p.column);
                  const target = rule?.targetVariable ?? p.suggestedVariable ?? 'temperature';
                  const allowedUnits = ENV_VARIABLE_META[target].allowedUnits;
                  return (
                    <tr key={p.column} className="hover:bg-[#131d19]">
                      <td className="px-4 py-2.5">
                        <input
                          type="checkbox"
                          checked={Boolean(rule?.enabled)}
                          onChange={(e) =>
                            handleUpdateMapping(p.column, {
                              enabled: e.target.checked,
                              targetVariable: target,
                              sourceUnit: rule?.sourceUnit ?? ENV_VARIABLE_META[target].canonicalUnit,
                            })
                          }
                          className="accent-[#2d9e68] cursor-pointer"
                        />
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[#e6ece8]">{p.column}</td>
                      <td className="px-3 py-2.5">
                        <select
                          value={rule ? rule.targetVariable : ''}
                          onChange={(e) => {
                            const val = e.target.value as EnvVariableKey | '';
                            if (!val) {
                              handleUpdateMapping(p.column, { enabled: false });
                              return;
                            }
                            handleUpdateMapping(p.column, {
                              enabled: true,
                              targetVariable: val,
                              sourceUnit:
                                ENV_VARIABLE_META[val].allowedUnits.includes(p.detectedUnit)
                                  ? p.detectedUnit
                                  : ENV_VARIABLE_META[val].canonicalUnit,
                            });
                          }}
                          className="border border-[#213029] bg-[#090e0c] px-2 py-1 text-xs text-[#e6ece8] focus:border-[#2d9e68] focus:outline-none"
                        >
                          <option value="">-- Unmapped --</option>
                          {ALL_VAR_KEYS.map((k) => (
                            <option key={k} value={k}>
                              {ENV_VARIABLE_META[k].label}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td className="px-3 py-2.5">
                        <select
                          disabled={!rule}
                          value={rule?.sourceUnit ?? 'unknown'}
                          onChange={(e) =>
                            handleUpdateMapping(p.column, {
                              sourceUnit: e.target.value as EnvUnit,
                            })
                          }
                          className="border border-[#213029] bg-[#090e0c] px-2 py-1 font-mono text-xs text-[#e6ece8] disabled:opacity-40 focus:border-[#2d9e68] focus:outline-none"
                        >
                          {allowedUnits.map((u) => (
                            <option key={u} value={u}>
                              {UNIT_LABELS[u]}
                            </option>
                          ))}
                          {!allowedUnits.includes('unknown') && rule?.sourceUnit === 'unknown' && (
                            <option value="unknown">unknown</option>
                          )}
                        </select>
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[#98aba0]">
                        {UNIT_LABELS[ENV_VARIABLE_META[target].canonicalUnit]}
                      </td>
                      <td className="px-3 py-2.5 text-[11px]">
                        {rule?.enabled ? (
                          <span className="text-[#42b87e]">Active</span>
                        ) : p.requiresManualMapping ? (
                          <span className="text-[#f2b154] inline-flex items-center gap-1">
                            <AlertTriangle className="h-3 w-3" /> Manual confirm
                          </span>
                        ) : (
                          <span className="text-[#687c71]">Ignored</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* STEP 5: REVIEW TRANSFORMATIONS & PROVENANCE */}
      {step === 'transform' && resolvedInputs && (
        <div className="space-y-5">
          <section className="border border-[#213029] bg-[#0f1613]">
            <div className="flex items-center justify-between border-b border-[#213029] px-4 py-3">
              <h2 className="text-sm font-semibold text-[#e6ece8]">
                Resolved Simulation Parameters & Provenance
              </h2>
              <button
                type="button"
                onClick={() => setStep('configure')}
                className="bg-[#2d9e68] px-3 py-1.5 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
              >
                Next: Configure Scenario
              </button>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#213029] bg-[#0b110f] text-[11px] uppercase tracking-wider text-[#687c71]">
                  <tr>
                    <th className="px-4 py-2.5">Parameter</th>
                    <th className="px-3 py-2.5">Value</th>
                    <th className="px-3 py-2.5">Source Kind</th>
                    <th className="px-3 py-2.5">Origin</th>
                    <th className="px-3 py-2.5">Source Col</th>
                    <th className="px-3 py-2.5">Note</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1a2620]">
                  {Object.values(resolvedInputs.paramSources).map((entry) => {
                    const b = formatOriginBadge(entry.originClassification);
                    return (
                      <tr key={entry.paramKey} className="hover:bg-[#131d19]">
                        <td className="px-4 py-2 font-mono text-[#e6ece8]">{entry.paramKey}</td>
                        <td className="px-3 py-2 font-mono text-[#e6ece8] tabular-nums">
                          {entry.value} {entry.unit}
                        </td>
                        <td className="px-3 py-2 font-mono text-[#98aba0]">{entry.sourceKind}</td>
                        <td className="px-3 py-2">
                          <span className={`inline-block border px-1.5 py-0.5 font-mono text-[10px] ${b.cls}`}>
                            {b.label}
                          </span>
                        </td>
                        <td className="px-3 py-2 font-mono text-[#98aba0]">
                          {entry.sourceColumn ?? '—'}
                          {entry.originalUnit ? ` (${UNIT_LABELS[entry.originalUnit]})` : ''}
                        </td>
                        <td className="px-3 py-2 text-[#687c71]">{entry.note}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <section className="border border-[#213029] bg-[#0f1613]">
            <div className="border-b border-[#213029] px-4 py-3 text-sm font-semibold text-[#e6ece8]">
              Transformation & Conversion Log ({resolvedInputs.transformations.length})
            </div>
            <div className="max-h-72 overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 border-b border-[#213029] bg-[#0b110f] text-[11px] uppercase tracking-wider text-[#687c71]">
                  <tr>
                    <th className="px-3 py-2">Stage</th>
                    <th className="px-3 py-2">Field</th>
                    <th className="px-3 py-2">Affected</th>
                    <th className="px-3 py-2">Description</th>
                    <th className="px-3 py-2">Example</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1a2620]">
                  {resolvedInputs.transformations.map((t, i) => (
                    <tr key={i} className="hover:bg-[#131d19]">
                      <td className="px-3 py-2 font-mono text-[#42b87e]">{t.stage}</td>
                      <td className="px-3 py-2 font-mono text-[#e6ece8]">{t.field}</td>
                      <td className="px-3 py-2 font-mono text-[#98aba0] tabular-nums">{t.affectedCount}</td>
                      <td className="px-3 py-2 text-[#e6ece8]">{t.description}</td>
                      <td className="px-3 py-2 font-mono text-[#687c71]">
                        {t.exampleBefore && t.exampleAfter ? `${t.exampleBefore} → ${t.exampleAfter}` : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {/* STEP 6: CONFIGURE SCENARIO */}
      {step === 'configure' && (
        <div className="grid gap-5 lg:grid-cols-[1.3fr_1fr]">
          <section className="border border-[#213029] bg-[#0f1613] p-5 space-y-4">
            <div className="flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-[#42b87e]" />
              <h2 className="text-sm font-semibold text-[#e6ece8]">Configure Offline Simulation Scenario</h2>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                  Scenario Name
                </label>
                <input
                  type="text"
                  value={scenarioName}
                  onChange={(e) => setScenarioName(e.target.value)}
                  className="w-full border border-[#213029] bg-[#090e0c] px-3 py-2 text-xs text-[#e6ece8] focus:border-[#2d9e68] focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                  Terrain Preset
                </label>
                <select
                  value={presetId}
                  onChange={(e) => {
                    const next = e.target.value as TerrainPresetId;
                    setPresetId(next);
                    setIgnition({ ...PRESET_META[next].defaultIgnition });
                  }}
                  className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-2 text-xs text-[#e6ece8] focus:border-[#2d9e68] focus:outline-none"
                >
                  {(Object.keys(PRESET_META) as TerrainPresetId[]).map((id) => (
                    <option key={id} value={id}>
                      {PRESET_META[id].name}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                  Deterministic Seed
                </label>
                <input
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value) || 0)}
                  className="w-full border border-[#213029] bg-[#090e0c] px-3 py-2 font-mono text-xs text-[#e6ece8] tabular-nums focus:border-[#2d9e68] focus:outline-none"
                />
              </div>

              <div>
                <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                  Duration (10-min steps, 1–90)
                </label>
                <input
                  type="number"
                  min={1}
                  max={90}
                  value={durationSteps}
                  onChange={(e) => setDurationSteps(Math.max(1, Math.min(90, Number(e.target.value) || 1)))}
                  className="w-full border border-[#213029] bg-[#090e0c] px-3 py-2 font-mono text-xs text-[#e6ece8] tabular-nums focus:border-[#2d9e68] focus:outline-none"
                />
              </div>

              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                    Ignition X
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={63}
                    value={ignition.x}
                    onChange={(e) =>
                      setIgnition((prev) => ({
                        ...prev,
                        x: Math.max(0, Math.min(63, Math.round(Number(e.target.value) || 0))),
                      }))
                    }
                    className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-2 font-mono text-xs text-[#e6ece8] tabular-nums"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                    Ignition Y
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={63}
                    value={ignition.y}
                    onChange={(e) =>
                      setIgnition((prev) => ({
                        ...prev,
                        y: Math.max(0, Math.min(63, Math.round(Number(e.target.value) || 0))),
                      }))
                    }
                    className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-2 font-mono text-xs text-[#e6ece8] tabular-nums"
                  />
                </div>
              </div>

              <div>
                <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                  Multi-Record Aggregation
                </label>
                <select
                  value={aggregationStrategy}
                  onChange={(e) => setAggregationStrategy(e.target.value as EnvAggregationStrategy)}
                  className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-2 text-xs text-[#e6ece8]"
                >
                  <option value="mean">Mean</option>
                  <option value="median">Median</option>
                  <option value="latest">Latest Timestamp</option>
                  <option value="peak_risk">Peak Risk (Hot/Dry/Windy)</option>
                </select>
              </div>

              <div>
                <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                  Temporal Mode
                </label>
                <select
                  value={temporalMode}
                  onChange={(e) => setTemporalMode(e.target.value as EnvTemporalMode)}
                  className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-2 text-xs text-[#e6ece8]"
                >
                  <option value="static_aggregated">Static Aggregated</option>
                  <option
                    value="step_sequence"
                    disabled={(resolvedInputs?.temporalSequence.length ?? 0) < 2}
                  >
                    Step-by-Step Playback ({resolvedInputs?.temporalSequence.length ?? 0} steps)
                  </option>
                </select>
              </div>

              <div className="sm:col-span-2">
                <label className="mb-1 block text-[11px] uppercase tracking-wider text-[#687c71]">
                  Description
                </label>
                <textarea
                  value={scenarioDesc}
                  onChange={(e) => setScenarioDesc(e.target.value)}
                  rows={2}
                  className="w-full border border-[#213029] bg-[#090e0c] p-2.5 text-xs text-[#e6ece8]"
                />
              </div>
            </div>

            <div className="space-y-2 border-t border-[#213029] pt-3 text-xs text-[#98aba0]">
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={deriveElevationOffset}
                  onChange={(e) => setDeriveElevationOffset(e.target.checked)}
                  className="accent-[#2d9e68]"
                />
                Derive terrain elevation offset relative to preset mean elevation
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={deriveMoistureFromPrecipitation}
                  onChange={(e) => setDeriveMoistureFromPrecipitation(e.target.checked)}
                  className="accent-[#2d9e68]"
                />
                Opt-in heuristic: adjust vegetation moisture from precipitation when moisture is missing
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-2">
              <button
                type="button"
                onClick={() =>
                  onApplyToLiveSim({
                    presetId,
                    seed,
                    initialIgnition: ignition,
                    params: effectiveParams,
                  })
                }
                className="inline-flex items-center gap-1.5 border border-[#2d9e68]/60 bg-[#15201b] px-3.5 py-2 text-xs font-medium text-[#e6ece8] hover:bg-[#1b2b24] cursor-pointer"
              >
                <Layers className="h-3.5 w-3.5 text-[#42b87e]" />
                Apply to Live Simulation
              </button>
              <button
                type="button"
                onClick={() => setStep('run')}
                className="bg-[#2d9e68] px-4 py-2 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
              >
                Next: Run Offline Simulation
              </button>
            </div>
          </section>

          <aside className="border border-[#213029] bg-[#0f1613] p-5 space-y-3">
            <h3 className="text-sm font-semibold text-[#e6ece8]">Effective Parameters</h3>
            <div className="divide-y divide-[#1a2620] text-xs font-mono tabular-nums">
              {(Object.keys(effectiveParams) as Array<keyof EnvironmentalParams>).map((k) => {
                const src = resolvedInputs?.paramSources[k];
                return (
                  <div key={k} className="flex items-center justify-between py-2">
                    <span className="text-[#98aba0]">{k}</span>
                    <span className="text-[#e6ece8]">
                      {effectiveParams[k]}
                      {src?.sourceKind === 'supplied' && <span className="ml-1.5 text-[#42b87e]">●</span>}
                      {src?.sourceKind === 'derived' && <span className="ml-1.5 text-[#8bc2f0]">●</span>}
                      {src?.sourceKind === 'estimated_imputed' && <span className="ml-1.5 text-[#f2b154]">●</span>}
                      {(!src || src.sourceKind === 'defaulted') && <span className="ml-1.5 text-[#4b5d53]">○</span>}
                    </span>
                  </div>
                );
              })}
            </div>
            <div className="pt-2 text-[11px] text-[#687c71] space-y-1">
              <div>Spatial overrides queued: {resolvedInputs?.spatialOverrides.length ?? 0} cell(s)</div>
              <div>Temporal sequence length: {resolvedInputs?.temporalSequence.length ?? 0} step(s)</div>
              <div>
                <span className="text-[#42b87e]">●</span> supplied ·{' '}
                <span className="text-[#8bc2f0]">●</span> derived ·{' '}
                <span className="text-[#f2b154]">●</span> imputed ·{' '}
                <span className="text-[#4b5d53]">○</span> default
              </div>
            </div>
          </aside>
        </div>
      )}

      {/* STEP 7: RUN OFFLINE */}
      {step === 'run' && (
        <section className="border border-[#213029] bg-[#0f1613] p-6 space-y-5">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1.5">
              <h2 className="text-base font-semibold text-[#e6ece8]">Execute Offline Wildfire Scenario</h2>
              <p className="max-w-2xl text-xs text-[#98aba0]">
                Runs THE FIRELINE&apos;s deterministic 64 × 64 cellular automaton directly in-browser with zero dependency
                on Gemini, Adaption AI, or external network connectivity.
              </p>
            </div>
            <span className={`border px-2.5 py-1 font-mono text-xs ${originBadge.cls}`}>
              {originBadge.label}
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
            <div className="border border-[#213029] bg-[#090e0c] p-3">
              <div className="text-[#687c71]">Preset</div>
              <div className="mt-1 font-mono text-[#e6ece8]">{currentPresetMeta.name}</div>
            </div>
            <div className="border border-[#213029] bg-[#090e0c] p-3">
              <div className="text-[#687c71]">Seed</div>
              <div className="mt-1 font-mono text-[#e6ece8] tabular-nums">{seed}</div>
            </div>
            <div className="border border-[#213029] bg-[#090e0c] p-3">
              <div className="text-[#687c71]">Duration</div>
              <div className="mt-1 font-mono text-[#e6ece8] tabular-nums">{durationSteps} steps ({durationSteps * 10} min)</div>
            </div>
            <div className="border border-[#213029] bg-[#090e0c] p-3">
              <div className="text-[#687c71]">Temporal Mode</div>
              <div className="mt-1 font-mono text-[#e6ece8]">
                {temporalMode === 'step_sequence' && (resolvedInputs?.temporalSequence.length ?? 0) >= 2
                  ? 'Step Sequence'
                  : 'Static Aggregated'}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handleRunOfflineSimulation}
              className="inline-flex items-center gap-2 bg-[#2d9e68] px-5 py-2.5 text-xs font-semibold text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
            >
              <Play className="h-4 w-4" />
              Run Offline Simulation
            </button>
            <span className="text-[11px] font-mono text-[#42b87e]">
              100% deterministic · Identical seed + inputs yield identical checksum
            </span>
          </div>
        </section>
      )}

      {/* STEP 8: INSPECT RESULTS */}
      {step === 'results' && (
        <div className="space-y-5">
          {!lastResult ? (
            <div className="border border-[#213029] bg-[#0f1613] p-6 text-xs text-[#98aba0]">
              No simulation result yet. Open step 7 to execute an offline scenario run.
            </div>
          ) : (
            <>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                {[
                  { k: 'Final Tick', v: `${lastResult.finalTick} (${lastResult.finalTick * 10}m)` },
                  { k: 'Affected Area', v: `${lastResult.finalMetrics.totalAffectedHa.toFixed(1)} ha` },
                  { k: 'Active Cells', v: String(lastResult.finalMetrics.burningCells) },
                  { k: 'Contained', v: lastResult.finalMetrics.burningCells === 0 ? 'Yes' : 'No' },
                  { k: 'Spatial Overrides', v: String(lastResult.spatialOverridesApplied) },
                  { k: 'Checksum', v: String(lastResult.finalGridSnapshotChecksum) },
                ].map((item) => (
                  <div key={item.k} className="border border-[#213029] bg-[#0f1613] p-3.5">
                    <div className="text-[11px] uppercase tracking-wider text-[#687c71]">{item.k}</div>
                    <div className="mt-1 font-mono text-sm font-semibold text-[#e6ece8] tabular-nums">
                      {item.v}
                    </div>
                  </div>
                ))}
              </div>

              <section className="border border-[#213029] bg-[#0f1613] p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold text-[#e6ece8]">
                      Fire Progression Trajectory ({lastResult.temporalModeUsed})
                    </h2>
                    <p className="text-xs text-[#687c71]">
                      Offline Verified: {String(lastResult.offlineVerified)} · External AI Used:{' '}
                      {String(lastResult.externalAiUsed)} · Runtime: {lastResult.runtimeMs} ms
                    </p>
                  </div>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => setStep('assets')}
                      className="bg-[#2d9e68] px-3 py-1.5 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] cursor-pointer"
                    >
                      Save & Export Assets
                    </button>
                  </div>
                </div>
                <OfflineTrajectoryChart history={lastResult.history} />
              </section>

              <section className="border border-[#213029] bg-[#0f1613] p-4 space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[#98aba0]">
                  Scientific Limitations & Disclosures
                </h3>
                <ul className="list-disc pl-4 text-xs text-[#98aba0] space-y-1">
                  {lastResult.limitations.map((lim, i) => (
                    <li key={i}>{lim}</li>
                  ))}
                </ul>
              </section>
            </>
          )}
        </div>
      )}

      {/* STEP 9: SAVE & EXPORT ASSETS */}
      {step === 'assets' && (
        <div className="space-y-5">
          <div className="grid gap-4 md:grid-cols-2">
            <section className="border border-[#213029] bg-[#0f1613] p-5 space-y-3">
              <h2 className="text-sm font-semibold text-[#e6ece8]">Persist Reusable Assets</h2>
              <p className="text-xs text-[#687c71]">
                Raw dataset content is stored once inside the dataset asset; scenarios reference it by ID to avoid
                redundant copies.
              </p>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={busyAction || !parsedDataset}
                  onClick={() => void handleSaveDatasetAsset()}
                  className="inline-flex items-center gap-1.5 border border-[#2d9e68]/60 bg-[#15201b] px-3.5 py-2 text-xs font-medium text-[#e6ece8] hover:bg-[#1a2922] disabled:opacity-40 cursor-pointer"
                >
                  <Save className="h-3.5 w-3.5 text-[#42b87e]" />
                  Save Dataset Asset
                </button>
                <button
                  type="button"
                  disabled={busyAction}
                  onClick={() => void handleSaveScenarioAsset()}
                  className="inline-flex items-center gap-1.5 bg-[#2d9e68] px-3.5 py-2 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] disabled:opacity-40 cursor-pointer"
                >
                  <Save className="h-3.5 w-3.5" />
                  Save Scenario Asset
                </button>
              </div>
            </section>

            <section className="border border-[#213029] bg-[#0f1613] p-5 space-y-3">
              <h2 className="text-sm font-semibold text-[#e6ece8]">Export Data & Reports</h2>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={handleExportBundle}
                  className="inline-flex items-center gap-1.5 border border-[#213029] bg-[#0b110f] px-3 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] cursor-pointer"
                >
                  <FileJson className="h-3.5 w-3.5 text-[#42b87e]" />
                  Scenario Bundle JSON
                </button>
                <button
                  type="button"
                  disabled={!validatedDataset}
                  onClick={() =>
                    validatedDataset &&
                    triggerTextDownload(
                      `${validatedDataset.datasetId.toLowerCase()}_cleaned.csv`,
                      serializeCleanedDatasetToCsv(validatedDataset),
                      'text/csv'
                    )
                  }
                  className="inline-flex items-center gap-1.5 border border-[#213029] bg-[#0b110f] px-3 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] disabled:opacity-40 cursor-pointer"
                >
                  <FileSpreadsheet className="h-3.5 w-3.5 text-[#42b87e]" />
                  Cleaned CSV
                </button>
                <button
                  type="button"
                  disabled={!validatedDataset}
                  onClick={() =>
                    validatedDataset &&
                    triggerTextDownload(
                      `${validatedDataset.datasetId.toLowerCase()}_cleaned.json`,
                      serializeCleanedDatasetToJson(validatedDataset),
                      'application/json'
                    )
                  }
                  className="inline-flex items-center gap-1.5 border border-[#213029] bg-[#0b110f] px-3 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] disabled:opacity-40 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5 text-[#98aba0]" />
                  Cleaned JSON
                </button>
                <button
                  type="button"
                  disabled={!validatedDataset}
                  onClick={() =>
                    validatedDataset &&
                    triggerTextDownload(
                      `${validatedDataset.datasetId.toLowerCase()}_quality.json`,
                      serializeQualityReportToJson(validatedDataset.qualityReport),
                      'application/json'
                    )
                  }
                  className="inline-flex items-center gap-1.5 border border-[#213029] bg-[#0b110f] px-3 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] disabled:opacity-40 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5 text-[#98aba0]" />
                  Quality JSON
                </button>
                <button
                  type="button"
                  disabled={!validatedDataset}
                  onClick={() =>
                    validatedDataset &&
                    triggerTextDownload(
                      `${validatedDataset.datasetId.toLowerCase()}_issues.csv`,
                      serializeValidationIssuesToCsv(validatedDataset.qualityReport),
                      'text/csv'
                    )
                  }
                  className="inline-flex items-center gap-1.5 border border-[#213029] bg-[#0b110f] px-3 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] disabled:opacity-40 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5 text-[#f2b154]" />
                  Issues CSV
                </button>
                <button
                  type="button"
                  disabled={!lastResult}
                  onClick={() => {
                    if (!lastResult) return;
                    const cfg = buildScenarioConfigSnapshot();
                    triggerTextDownload(
                      `${cfg.id.toLowerCase()}_history.csv`,
                      serializeScenarioHistoryToCsv({ config: cfg, lastResult }),
                      'text/csv'
                    );
                  }}
                  className="inline-flex items-center gap-1.5 border border-[#213029] bg-[#0b110f] px-3 py-1.5 text-xs text-[#e6ece8] hover:border-[#2d9e68] disabled:opacity-40 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5 text-[#42b87e]" />
                  Sim History CSV
                </button>
              </div>
            </section>
          </div>

          <section className="border border-[#213029] bg-[#0f1613]">
            <div className="border-b border-[#213029] px-4 py-3 text-sm font-semibold text-[#e6ece8]">
              Saved Environmental Datasets ({savedDatasets.length})
            </div>
            {loadingAssets ? (
              <div className="p-4 text-xs text-[#687c71]">Loading saved assets...</div>
            ) : savedDatasets.length === 0 ? (
              <div className="p-4 text-xs text-[#687c71]">No saved datasets yet.</div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#213029] bg-[#0b110f] text-[11px] uppercase tracking-wider text-[#687c71]">
                    <tr>
                      <th className="px-4 py-2">Name</th>
                      <th className="px-3 py-2">Origin</th>
                      <th className="px-3 py-2">Rows</th>
                      <th className="px-3 py-2">Format</th>
                      <th className="px-3 py-2 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2620]">
                    {savedDatasets.map((d) => {
                      const b = formatOriginBadge(d.originClassification);
                      return (
                        <tr key={d.id} className="hover:bg-[#131d19]">
                          <td className="px-4 py-2.5 text-[#e6ece8]">
                            <div>{d.name}</div>
                            <div className="font-mono text-[10px] text-[#687c71]">{d.id}</div>
                          </td>
                          <td className="px-3 py-2.5">
                            <span className={`border px-1.5 py-0.5 font-mono text-[10px] ${b.cls}`}>
                              {b.label}
                            </span>
                          </td>
                          <td className="px-3 py-2.5 font-mono text-[#98aba0] tabular-nums">{d.recordCount}</td>
                          <td className="px-3 py-2.5 font-mono uppercase text-[#98aba0]">{d.format}</td>
                          <td className="px-3 py-2.5 text-right whitespace-nowrap space-x-2">
                            <button
                              type="button"
                              onClick={() => handleLoadDatasetAsset(d)}
                              className="inline-flex items-center gap-1 border border-[#2d9e68]/50 px-2 py-1 text-[11px] text-[#42b87e] hover:bg-[#15201b] cursor-pointer"
                            >
                              <RotateCcw className="h-3 w-3" /> Reload
                            </button>
                            <button
                              type="button"
                              onClick={() => void handleDeleteDataset(d.id)}
                              className="inline-flex items-center gap-1 border border-[#ef6a56]/40 px-2 py-1 text-[11px] text-[#ef6a56] hover:bg-[#241310] cursor-pointer"
                            >
                              <Trash2 className="h-3 w-3" /> Delete
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="border border-[#213029] bg-[#0f1613]">
            <div className="border-b border-[#213029] px-4 py-3 text-sm font-semibold text-[#e6ece8]">
              Saved Offline Scenarios ({savedScenarios.length})
            </div>
            {loadingAssets ? (
              <div className="p-4 text-xs text-[#687c71]">Loading saved scenarios...</div>
            ) : savedScenarios.length === 0 ? (
              <div className="p-4 text-xs text-[#687c71]">No saved offline scenarios yet.</div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-[#213029] bg-[#0b110f] text-[11px] uppercase tracking-wider text-[#687c71]">
                    <tr>
                      <th className="px-4 py-2">Scenario</th>
                      <th className="px-3 py-2">Preset / Seed</th>
                      <th className="px-3 py-2">Origin</th>
                      <th className="px-3 py-2">Last Result</th>
                      <th className="px-3 py-2 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1a2620]">
                    {savedScenarios.map((s) => {
                      const b = formatOriginBadge(s.config.scenarioClassification);
                      return (
                        <tr key={s.config.id} className="hover:bg-[#131d19]">
                          <td className="px-4 py-2.5 text-[#e6ece8]">
                            <div>{s.config.name}</div>
                            <div className="font-mono text-[10px] text-[#687c71]">{s.config.id}</div>
                          </td>
                          <td className="px-3 py-2.5 font-mono text-[#98aba0] tabular-nums">
                            {PRESET_META[s.config.presetId].name} · {s.config.seed}
                          </td>
                          <td className="px-3 py-2.5">
                            <span className={`border px-1.5 py-0.5 font-mono text-[10px] ${b.cls}`}>
                              {b.label}
                            </span>
                          </td>
                          <td className="px-3 py-2.5 font-mono text-[#98aba0] tabular-nums">
                            {s.lastResult
                              ? `${s.lastResult.finalMetrics.totalAffectedHa.toFixed(1)} ha · #${s.lastResult.finalGridSnapshotChecksum}`
                              : 'Not run yet'}
                          </td>
                          <td className="px-3 py-2.5 text-right whitespace-nowrap space-x-2">
                            <button
                              type="button"
                              onClick={() => handleRerunScenarioAsset(s)}
                              className="inline-flex items-center gap-1 border border-[#2d9e68]/50 px-2 py-1 text-[11px] text-[#42b87e] hover:bg-[#15201b] cursor-pointer"
                            >
                              <Play className="h-3 w-3" /> Re-run
                            </button>
                            <button
                              type="button"
                              onClick={() => void handleDeleteScenario(s.config.id)}
                              className="inline-flex items-center gap-1 border border-[#ef6a56]/40 px-2 py-1 text-[11px] text-[#ef6a56] hover:bg-[#241310] cursor-pointer"
                            >
                              <Trash2 className="h-3 w-3" /> Delete
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}

function OfflineTrajectoryChart({
  history,
}: {
  history: OfflineScenarioRunResult['history'];
}) {
  if (history.length === 0) {
    return <div className="text-xs text-[#687c71]">No time-series points recorded.</div>;
  }
  const w = 720;
  const h = 190;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 28;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;

  const maxAffected = Math.max(1, ...history.map((p) => p.totalAffectedHa));
  const maxActive = Math.max(1, ...history.map((p) => p.activeCells));
  const maxTick = Math.max(1, history[history.length - 1].tick);

  const affectedPath = history
    .map((p, i) => {
      const x = padL + (p.tick / maxTick) * innerW;
      const y = padT + innerH - (p.totalAffectedHa / maxAffected) * innerH;
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  const activePath = history
    .map((p, i) => {
      const x = padL + (p.tick / maxTick) * innerW;
      const y = padT + innerH - (p.activeCells / maxActive) * innerH;
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <div className="space-y-2">
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full max-w-full bg-[#090e0c] border border-[#213029]">
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const y = padT + innerH * f;
          return (
            <line
              key={f}
              x1={padL}
              y1={y}
              x2={w - padR}
              y2={y}
              stroke="#1a2620"
              strokeWidth={1}
            />
          );
        })}
        <path d={affectedPath} fill="none" stroke="#42b87e" strokeWidth={2} />
        <path d={activePath} fill="none" stroke="#ef6a56" strokeWidth={1.75} strokeDasharray="4 3" />
        <text x={padL - 6} y={padT + 4} textAnchor="end" fill="#687c71" fontSize="10" fontFamily="monospace">
          {maxAffected.toFixed(0)}ha
        </text>
        <text x={padL - 6} y={padT + innerH + 3} textAnchor="end" fill="#687c71" fontSize="10" fontFamily="monospace">
          0
        </text>
        <text x={padL} y={h - 8} fill="#687c71" fontSize="10" fontFamily="monospace">
          t=0
        </text>
        <text x={w - padR} y={h - 8} textAnchor="end" fill="#687c71" fontSize="10" fontFamily="monospace">
          t={maxTick} ({maxTick * 10}m)
        </text>
      </svg>
      <div className="flex flex-wrap gap-4 text-[11px] font-mono text-[#98aba0]">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 bg-[#42b87e]" /> Total Affected Area (max {maxAffected.toFixed(1)} ha)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[#ef6a56]" /> Active Burning Cells (peak {maxActive})
        </span>
      </div>
    </div>
  );
}
