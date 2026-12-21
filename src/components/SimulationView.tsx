import { useEffect, useState } from 'react';
import {
  Crosshair,
  Dices,
  Flame,
  Info,
  Pause,
  Play,
  RotateCcw,
  Shield,
  StepBack,
  StepForward,
} from 'lucide-react';
import {
  ENV_PARAM_BOUNDS,
  PRESET_META,
  SIMULATION_MODEL_SPEC,
  generateRandomSeed,
  getCellSlopeDeg,
  idx,
} from '../engine/simulationEngine';
import { cellStateLabel, degToCompass, formatSimDuration, vegetationLabel } from '../lib/formatters';
import type { FeatureVector, GridPredictionSummary } from '../predictive/types';
import {
  DOMAIN_SQ_KM,
  GRID_SIZE,
  MINUTES_PER_STEP,
  type EnvironmentalParams,
  type FirefightingUnit,
  type GridPoint,
  type SimulationGridData,
  type SimulationLifecycleStatus,
  type SimulationMetrics,
  type TerrainPresetId,
} from '../types/fireline';
import {
  ALL_EXTENDED_LAYERS,
  computeThreatenedAssetsIntelligence,
  getEnvironmentalLayerMeta,
} from '../visualization/operationalIntelligence';
import {
  FireGridCanvas,
  type GridInteractionTool,
  type GridLayerMode,
} from './FireGridCanvas';

interface SimulationViewProps {
  grid: SimulationGridData;
  riskField: Float32Array;
  riskClassGrid: Uint8Array;
  envelopeGrid: Uint8Array;
  params: EnvironmentalParams;
  metrics: SimulationMetrics;
  units: FirefightingUnit[];
  predictionSummary?: GridPredictionSummary | null;
  featureVectors?: FeatureVector[] | null;
  presetId: TerrainPresetId;
  seed: number;
  lifecycle: SimulationLifecycleStatus;
  speedMs: number;
  canStepBack?: boolean;
  canStepForwardHistory?: boolean;
  historyFrameCount?: number;
  historyCursor?: number;
  onStartOrResume: () => void;
  onPause: () => void;
  onStep: () => void;
  onStepBack?: () => void;
  onScrubHistory?: (index: number) => void;
  onReset: () => void;
  onChangePreset: (preset: TerrainPresetId) => void;
  onChangeSeed: (seed: number) => void;
  onSetInitialIgnition: (pt: GridPoint) => void;
  onChangeParams: (next: EnvironmentalParams) => void;
  onChangeSpeed: (ms: number) => void;
  onCellAction: (pt: GridPoint, tool: GridInteractionTool, deployUnitId?: string) => void;
}

export function SimulationView({
  grid,
  riskField,
  riskClassGrid,
  envelopeGrid,
  params,
  metrics,
  units,
  predictionSummary,
  featureVectors,
  presetId,
  seed,
  lifecycle,
  speedMs,
  canStepBack = false,
  canStepForwardHistory = false,
  historyFrameCount = 1,
  historyCursor = 0,
  onStartOrResume,
  onPause,
  onStep,
  onStepBack,
  onScrubHistory,
  onReset,
  onChangePreset,
  onChangeSeed,
  onSetInitialIgnition,
  onChangeParams,
  onChangeSpeed,
  onCellAction,
}: SimulationViewProps) {
  const [layer, setLayer] = useState<GridLayerMode>('fire');
  const [tool, setTool] = useState<GridInteractionTool>('inspect');
  const [showUnits, setShowUnits] = useState(true);
  const [showWindVectors, setShowWindVectors] = useState(true);
  const [showGridLines, setShowGridLines] = useState(true);
  const [showPerimeter, setShowPerimeter] = useState(true);
  const [showEnvelopeOverlay, setShowEnvelopeOverlay] = useState(false);
  const [showAssets, setShowAssets] = useState(true);
  const [selectedCell, setSelectedCell] = useState<GridPoint | null>(grid.initialIgnition);
  const [seedInput, setSeedInput] = useState<string>(String(seed));
  const [ignX, setIgnX] = useState<string>(String(grid.initialIgnition.x));
  const [ignY, setIgnY] = useState<string>(String(grid.initialIgnition.y));
  const [selectedDeployUnitId, setSelectedDeployUnitId] = useState<string>(
    units.find((u) => u.status === 'idle')?.id ?? units[0]?.id ?? ''
  );

  useEffect(() => {
    setSeedInput(String(seed));
  }, [seed]);

  useEffect(() => {
    setIgnX(String(grid.initialIgnition.x));
    setIgnY(String(grid.initialIgnition.y));
  }, [grid.initialIgnition.x, grid.initialIgnition.y]);

  const isRunning = lifecycle === 'running';
  const isPaused = lifecycle === 'paused';
  const selectedIdx = selectedCell ? idx(selectedCell.x, selectedCell.y) : null;
  const layerMeta = getEnvironmentalLayerMeta(layer, params, grid);
  const threatenedAssets = computeThreatenedAssetsIntelligence(
    grid,
    predictionSummary ?? null,
    featureVectors ?? null,
    envelopeGrid
  );

  function handleCanvasInteract(pt: GridPoint, activeTool: GridInteractionTool) {
    setSelectedCell(pt);
    if (activeTool === 'set_ignition') {
      onSetInitialIgnition(pt);
      setTool('inspect');
    } else if (activeTool === 'deploy') {
      onCellAction(pt, activeTool, selectedDeployUnitId);
    } else if (activeTool !== 'inspect') {
      onCellAction(pt, activeTool);
    }
  }

  function handleApplySeed(e: React.FormEvent) {
    e.preventDefault();
    const parsed = parseInt(seedInput, 10);
    if (Number.isFinite(parsed) && parsed > 0) {
      onChangeSeed(parsed);
    }
  }

  function handleApplyIgnition(e: React.FormEvent) {
    e.preventDefault();
    const x = Math.max(0, Math.min(GRID_SIZE - 1, parseInt(ignX, 10) || 0));
    const y = Math.max(0, Math.min(GRID_SIZE - 1, parseInt(ignY, 10) || 0));
    onSetInitialIgnition({ x, y });
    setSelectedCell({ x, y });
  }

  const speedPresets = [
    { label: '1×', ms: 720 },
    { label: '2×', ms: 360 },
    { label: '4×', ms: 180 },
  ];

  return (
    <div className="space-y-5">
      {/* Live Simulation Metrics Strip (all 6 required metrics + 40.96 km² scale) */}
      <div className="grid grid-cols-2 divide-y divide-[#213029] border border-[#213029] bg-[#0f1613] sm:grid-cols-3 lg:grid-cols-6 lg:divide-x lg:divide-y-0">
        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Burning Cells</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#ef6a56] tabular-nums">
            {metrics.burningCells.toLocaleString()}
          </div>
          <div className="text-[11px] text-[#687c71] font-mono tabular-nums">{metrics.activePerimeterCells} perimeter</div>
        </div>

        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Burned Cells</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">
            {metrics.burnedCells.toLocaleString()}
          </div>
          <div className="text-[11px] text-[#687c71] font-mono tabular-nums">{metrics.burnedAreaHa} ha spent</div>
        </div>

        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Unburned Cells</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#42b87e] tabular-nums">
            {metrics.unburnedCells.toLocaleString()}
          </div>
          <div className="text-[11px] text-[#687c71] font-mono tabular-nums">of 4,096 total</div>
        </div>

        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Burned Area</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#f2b154] tabular-nums">
            {metrics.totalAffectedHa}
            <span className="ml-1 text-[11px] font-normal text-[#687c71]">ha</span>
          </div>
          <div className="text-[11px] text-[#687c71] font-mono tabular-nums">
            {metrics.burnedAreaKm2.toFixed(2)} / {DOMAIN_SQ_KM.toFixed(2)} km²
          </div>
        </div>

        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Elapsed Time</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">
            {formatSimDuration(metrics.elapsedMinutes)}
          </div>
          <div className="text-[11px] text-[#687c71] font-mono tabular-nums">
            Step {metrics.tick} ({MINUTES_PER_STEP}m/step)
          </div>
        </div>

        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Propagation Rate</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">
            {metrics.spreadRateHaPerHr}
            <span className="ml-1 text-[11px] font-normal text-[#687c71]">ha/hr</span>
          </div>
          <div className="text-[11px] text-[#687c71] capitalize">{lifecycle}</div>
        </div>
      </div>

      {/* Simulation Controls Ribbon: Start / Pause / Resume / Reset / Step / Speed */}
      <div className="flex flex-wrap items-center justify-between gap-3 border border-[#213029] bg-[#0f1613] px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          {isRunning ? (
            <button
              type="button"
              onClick={onPause}
              className="inline-flex items-center gap-1.5 bg-[#e59834] px-3.5 py-2 text-xs font-medium text-[#0b0e0c] hover:bg-[#f2b154] whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Pause className="h-3.5 w-3.5" />
              Pause
            </button>
          ) : (
            <button
              type="button"
              onClick={onStartOrResume}
              className="inline-flex items-center gap-1.5 bg-[#2d9e68] px-3.5 py-2 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Play className="h-3.5 w-3.5" />
              {isPaused ? 'Resume Simulation' : 'Start Simulation'}
            </button>
          )}

          {onStepBack && (
            <button
              type="button"
              onClick={onStepBack}
              disabled={isRunning || !canStepBack}
              className="inline-flex items-center gap-1.5 border border-[#2e4238] bg-[#141d19] px-3 py-2 text-xs font-medium text-[#e6ece8] hover:bg-[#1a2620] disabled:opacity-35 whitespace-nowrap shrink-0 cursor-pointer"
              title="Step backward through recorded simulation history"
            >
              <StepBack className="h-3.5 w-3.5" />
              Back
            </button>
          )}

          <button
            type="button"
            onClick={onStep}
            disabled={isRunning}
            className="inline-flex items-center gap-1.5 border border-[#2e4238] bg-[#141d19] px-3 py-2 text-xs font-medium text-[#e6ece8] hover:bg-[#1a2620] disabled:opacity-45 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <StepForward className="h-3.5 w-3.5" />
            {canStepForwardHistory ? `Forward (+${MINUTES_PER_STEP}m)` : `Step (+${MINUTES_PER_STEP}m)`}
          </button>

          <button
            type="button"
            onClick={onReset}
            className="inline-flex items-center gap-1.5 border border-[#213029] bg-transparent px-3 py-2 text-xs font-medium text-[#98aba0] hover:bg-[#141d19] hover:text-[#e6ece8] whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 bg-[#090e0c] p-1">
            <span className="px-2 text-[11px] text-[#687c71]">Speed</span>
            {speedPresets.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => onChangeSpeed(p.ms)}
                className={`px-2 py-1 text-[11px] font-mono cursor-pointer ${
                  speedMs === p.ms ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0] hover:text-[#e6ece8]'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>
          <span className="font-mono text-[11px] text-[#687c71] tabular-nums">
            Seed {seed} · Ignition ({grid.initialIgnition.x}, {grid.initialIgnition.y})
          </span>
        </div>
      </div>

      {/* Recorded Timeline Scrubber (when history frames exist) */}
      {historyFrameCount > 1 && onScrubHistory && (
        <div className="flex flex-wrap items-center gap-3 border border-[#213029] bg-[#0b110f] px-4 py-2 text-xs">
          <span className="font-mono text-[11px] text-[#98aba0] shrink-0">
            History Frame {historyCursor + 1}/{historyFrameCount}
          </span>
          <input
            type="range"
            min={0}
            max={historyFrameCount - 1}
            value={historyCursor}
            disabled={isRunning}
            onChange={(e) => onScrubHistory(Number(e.target.value))}
            aria-label="Scrub recorded simulation timeline"
            className="fireline-slider flex-1 min-w-[140px]"
          />
          <span className="font-mono text-[10px] text-[#687c71]">
            {canStepForwardHistory ? 'Viewing past recorded step' : 'At latest live step'}
          </span>
        </div>
      )}

      {/* Main split console: Left parameter rail + Main 64x64 Canvas */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left parameter controls */}
        <aside className="space-y-5 border border-[#213029] bg-[#0f1613] p-5 xl:col-span-4">
          {/* Scenario preset & Random Seed */}
          <div className="space-y-3">
            <div>
              <div className="flex items-center justify-between gap-2">
                <label htmlFor="terrain-preset" className="block text-xs font-medium text-[#98aba0]">
                  Terrain Scenario Preset
                </label>
                <span className="text-[10px] font-mono text-[#687c71]">Synthetic terrain</span>
              </div>
              <select
                id="terrain-preset"
                value={presetId}
                onChange={(e) => onChangePreset(e.target.value as TerrainPresetId)}
                className="mt-1.5 w-full border border-[#213029] bg-[#090e0c] px-3 py-2 text-xs text-[#e6ece8] focus:border-[#42b87e] focus:outline-none"
              >
                {(Object.keys(PRESET_META) as TerrainPresetId[]).map((key) => (
                  <option key={key} value={key}>
                    {PRESET_META[key].name}
                  </option>
                ))}
              </select>
              <p className="mt-1 text-[11px] text-[#687c71]">{PRESET_META[presetId].description}</p>
            </div>

            <form onSubmit={handleApplySeed} className="space-y-1.5">
              <label htmlFor="sim-seed" className="block text-xs font-medium text-[#98aba0]">
                Reproducible Random Seed
              </label>
              <div className="flex items-center gap-1.5">
                <input
                  id="sim-seed"
                  type="number"
                  min={1}
                  max={99999999}
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums focus:border-[#42b87e] focus:outline-none"
                />
                <button
                  type="submit"
                  className="border border-[#2e4238] bg-[#141d19] px-2.5 py-1.5 text-xs font-medium text-[#e6ece8] hover:bg-[#1a2620] whitespace-nowrap cursor-pointer"
                >
                  Apply
                </button>
                <button
                  type="button"
                  onClick={() => onChangeSeed(generateRandomSeed())}
                  title="Generate new random seed"
                  className="inline-flex items-center justify-center border border-[#213029] bg-[#090e0c] p-1.5 text-[#98aba0] hover:bg-[#141d19] hover:text-[#e6ece8] cursor-pointer"
                >
                  <Dices className="h-3.5 w-3.5" />
                </button>
              </div>
            </form>

            {/* Explicit Initial Ignition Location */}
            <form onSubmit={handleApplyIgnition} className="space-y-1.5">
              <div className="flex items-center justify-between">
                <label className="text-xs font-medium text-[#98aba0]">Initial Ignition Cell (0–63)</label>
                <button
                  type="button"
                  onClick={() => setTool('set_ignition')}
                  className="text-[11px] text-[#42b87e] hover:underline cursor-pointer"
                >
                  Pick on map
                </button>
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  min={0}
                  max={GRID_SIZE - 1}
                  value={ignX}
                  onChange={(e) => setIgnX(e.target.value)}
                  aria-label="Initial ignition X coordinate"
                  className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums focus:border-[#42b87e] focus:outline-none"
                />
                <input
                  type="number"
                  min={0}
                  max={GRID_SIZE - 1}
                  value={ignY}
                  onChange={(e) => setIgnY(e.target.value)}
                  aria-label="Initial ignition Y coordinate"
                  className="w-full border border-[#213029] bg-[#090e0c] px-2.5 py-1.5 font-mono text-xs text-[#e6ece8] tabular-nums focus:border-[#42b87e] focus:outline-none"
                />
                <button
                  type="submit"
                  className="border border-[#2e4238] bg-[#141d19] px-2.5 py-1.5 text-xs font-medium text-[#e6ece8] hover:bg-[#1a2620] whitespace-nowrap cursor-pointer"
                >
                  Set
                </button>
              </div>
            </form>
          </div>

          {/* All 8 Environmental Parameters */}
          <div className="border-t border-[#1c2822] pt-4">
            <h3 className="text-xs font-semibold text-[#e6ece8]">Environmental Parameters</h3>
            <p className="mt-1 text-[11px] text-[#687c71]">
              Scenario-configured weather parameters (not live observations). Wind factor saturates at ~57.2 km/h.
            </p>

            <div className="mt-3.5 space-y-3.5">
              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor="wind-speed" className="text-[#98aba0]">Wind Speed</label>
                  <span className="font-mono text-[#e6ece8] tabular-nums">{params.windSpeedKmh} km/h</span>
                </div>
                <input
                  id="wind-speed"
                  type="range"
                  {...ENV_PARAM_BOUNDS.windSpeedKmh}
                  value={params.windSpeedKmh}
                  onChange={(e) => onChangeParams({ ...params, windSpeedKmh: Number(e.target.value) })}
                  className="fireline-slider"
                />
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor="wind-dir" className="text-[#98aba0]">Wind Direction (From)</label>
                  <span className="font-mono text-[#e6ece8] tabular-nums">
                    {params.windDirectionDeg}° ({degToCompass(params.windDirectionDeg)})
                  </span>
                </div>
                <input
                  id="wind-dir"
                  type="range"
                  {...ENV_PARAM_BOUNDS.windDirectionDeg}
                  value={params.windDirectionDeg}
                  onChange={(e) => onChangeParams({ ...params, windDirectionDeg: Number(e.target.value) })}
                  className="fireline-slider"
                />
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor="humidity" className="text-[#98aba0]">Relative Humidity</label>
                  <span className="font-mono text-[#e6ece8] tabular-nums">{params.humidityPct}%</span>
                </div>
                <input
                  id="humidity"
                  type="range"
                  {...ENV_PARAM_BOUNDS.humidityPct}
                  value={params.humidityPct}
                  onChange={(e) => onChangeParams({ ...params, humidityPct: Number(e.target.value) })}
                  className="fireline-slider"
                />
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor="temp-c" className="text-[#98aba0]">Temperature</label>
                  <span className="font-mono text-[#e6ece8] tabular-nums">{params.temperatureC} °C</span>
                </div>
                <input
                  id="temp-c"
                  type="range"
                  {...ENV_PARAM_BOUNDS.temperatureC}
                  value={params.temperatureC}
                  onChange={(e) => onChangeParams({ ...params, temperatureC: Number(e.target.value) })}
                  className="fireline-slider"
                />
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor="veg-density" className="text-[#98aba0]">Vegetation Density</label>
                  <span className="font-mono text-[#e6ece8] tabular-nums">
                    {params.vegetationDensity.toFixed(2)}×
                  </span>
                </div>
                <input
                  id="veg-density"
                  type="range"
                  {...ENV_PARAM_BOUNDS.vegetationDensity}
                  value={params.vegetationDensity}
                  onChange={(e) => onChangeParams({ ...params, vegetationDensity: Number(e.target.value) })}
                  className="fireline-slider"
                />
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor="veg-moisture" className="text-[#98aba0]">Vegetation Moisture</label>
                  <span className="font-mono text-[#e6ece8] tabular-nums">
                    {params.vegetationMoisturePct}%
                  </span>
                </div>
                <input
                  id="veg-moisture"
                  type="range"
                  {...ENV_PARAM_BOUNDS.vegetationMoisturePct}
                  value={params.vegetationMoisturePct}
                  onChange={(e) => onChangeParams({ ...params, vegetationMoisturePct: Number(e.target.value) })}
                  className="fireline-slider"
                />
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor="terrain-elev" className="text-[#98aba0]">Terrain Elevation Offset</label>
                  <span className="font-mono text-[#e6ece8] tabular-nums">
                    {params.terrainElevationOffsetM >= 0 ? '+' : ''}{params.terrainElevationOffsetM} m
                  </span>
                </div>
                <input
                  id="terrain-elev"
                  type="range"
                  {...ENV_PARAM_BOUNDS.terrainElevationOffsetM}
                  value={params.terrainElevationOffsetM}
                  onChange={(e) =>
                    onChangeParams({ ...params, terrainElevationOffsetM: Number(e.target.value) })
                  }
                  className="fireline-slider"
                />
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <label htmlFor="slope-factor" className="text-[#98aba0]">Terrain Slope Factor</label>
                  <span className="font-mono text-[#e6ece8] tabular-nums">
                    {params.terrainSlopeFactor.toFixed(2)}×
                  </span>
                </div>
                <input
                  id="slope-factor"
                  type="range"
                  {...ENV_PARAM_BOUNDS.terrainSlopeFactor}
                  value={params.terrainSlopeFactor}
                  onChange={(e) => onChangeParams({ ...params, terrainSlopeFactor: Number(e.target.value) })}
                  className="fireline-slider"
                />
              </div>
            </div>
          </div>

          {/* Selected Cell Inspector */}
          <div className="border-t border-[#1c2822] pt-4">
            <h3 className="text-xs font-semibold text-[#e6ece8]">Selected Cell Inspector</h3>
            <p className="mt-0.5 text-[10px] text-[#687c71]">
              Synthetic terrain, procedural fuel, synthetic baseline moisture
            </p>
            {selectedCell && selectedIdx !== null ? (
              <div className="mt-2.5 grid grid-cols-2 gap-y-1.5 text-xs">
                <span className="text-[#687c71]">Grid Cell</span>
                <span className="text-right font-mono text-[#e6ece8] tabular-nums">
                  ({selectedCell.x}, {selectedCell.y})
                </span>
                <span className="text-[#687c71]">Area / Coord</span>
                <span className="text-right font-mono text-[#e6ece8] tabular-nums">
                  1 ha · {(selectedCell.x * 0.1).toFixed(1)}, {(selectedCell.y * 0.1).toFixed(1)} km
                </span>
                <span className="text-[#687c71]">Cell State</span>
                <span className="text-right font-medium text-[#e6ece8]">
                  {cellStateLabel(grid.states[selectedIdx])}
                </span>
                <span className="text-[#687c71]">Vegetation</span>
                <span className="text-right text-[#e6ece8]">{vegetationLabel(grid.vegetation[selectedIdx])}</span>
                <span className="text-[#687c71]">Elevation</span>
                <span className="text-right font-mono text-[#e6ece8] tabular-nums">
                  {Math.max(0, grid.elevation[selectedIdx] + params.terrainElevationOffsetM)} m
                </span>
                <span className="text-[#687c71]">Terrain Slope</span>
                <span className="text-right font-mono text-[#e6ece8] tabular-nums">
                  {getCellSlopeDeg(grid.elevation, selectedCell.x, selectedCell.y)}°
                </span>
                <span className="text-[#687c71]">Fuel Load</span>
                <span className="text-right font-mono text-[#e6ece8] tabular-nums">
                  {Math.round(grid.fuelLoad[selectedIdx] * 100)}%
                </span>
                <span className="text-[#687c71]">Local Moisture</span>
                <span className="text-right font-mono text-[#e6ece8] tabular-nums">
                  {Math.round((params.vegetationMoisturePct * 0.72 + grid.moisture[selectedIdx] * 100 * 0.28))}%
                </span>
                <span className="text-[#687c71]">Sim Cell P(ignite)</span>
                <span className="text-right font-mono text-[#f2b154] tabular-nums">
                  {Math.round((grid.lastIgnitionProb[selectedIdx] ?? 0) * 100)}%
                </span>
                <span className="text-[#687c71]">Burn Timer</span>
                <span className="text-right font-mono text-[#e6ece8] tabular-nums">
                  {grid.burnTimer[selectedIdx]} steps ({grid.burnTimer[selectedIdx] * MINUTES_PER_STEP}m)
                </span>
              </div>
            ) : (
              <p className="mt-2 text-xs text-[#687c71]">Click any cell on the 64×64 grid to inspect its values.</p>
            )}
          </div>
        </aside>

        {/* Main 64x64 Canvas Stage */}
        <section className="flex flex-col border border-[#213029] bg-[#0f1613] p-5 xl:col-span-8">
          {/* Layer selector & Interaction tools */}
          <div className="mb-4 flex flex-col gap-3 border-b border-[#1c2822] pb-4 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex flex-wrap items-center gap-1 bg-[#090e0c] p-1">
              {ALL_EXTENDED_LAYERS.map((layerId) => {
                const meta = getEnvironmentalLayerMeta(layerId, params, grid);
                return (
                  <button
                    key={layerId}
                    type="button"
                    onClick={() => setLayer(layerId)}
                    className={`px-2 py-1.5 text-[11px] font-medium whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                      layer === layerId
                        ? 'bg-[#1a2620] text-[#42b87e]'
                        : 'text-[#98aba0] hover:text-[#e6ece8]'
                    }`}
                  >
                    {meta.shortLabel}
                  </button>
                );
              })}
            </div>

            <div className="flex flex-wrap items-center gap-1 bg-[#090e0c] p-1">
              <button
                type="button"
                onClick={() => setTool('inspect')}
                className={`px-2.5 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer ${
                  tool === 'inspect' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0] hover:text-[#e6ece8]'
                }`}
              >
                Inspect
              </button>
              <button
                type="button"
                onClick={() => setTool('set_ignition')}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer ${
                  tool === 'set_ignition' ? 'bg-[#362614] text-[#f2b154]' : 'text-[#98aba0] hover:text-[#e6ece8]'
                }`}
              >
                <Crosshair className="h-3 w-3" />
                Set Origin
              </button>
              <button
                type="button"
                onClick={() => setTool('ignite')}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer ${
                  tool === 'ignite' ? 'bg-[#361814] text-[#ef6a56]' : 'text-[#98aba0] hover:text-[#e6ece8]'
                }`}
              >
                <Flame className="h-3 w-3" />
                Ignite
              </button>
              <button
                type="button"
                onClick={() => setTool('firebreak')}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer ${
                  tool === 'firebreak' ? 'bg-[#182920] text-[#42b87e]' : 'text-[#98aba0] hover:text-[#e6ece8]'
                }`}
              >
                <Shield className="h-3 w-3" />
                Firebreak
              </button>
              <button
                type="button"
                onClick={() => setTool('deploy')}
                className={`px-2.5 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer ${
                  tool === 'deploy' ? 'bg-[#182920] text-[#42b87e]' : 'text-[#98aba0] hover:text-[#e6ece8]'
                }`}
              >
                Deploy Unit
              </button>
            </div>
          </div>

          {tool === 'set_ignition' && (
            <div className="mb-3 border border-[#4a3a1e] bg-[#16120b] px-3 py-2 text-xs text-[#e0c385]">
              Click any unburned cell on the grid to reset the simulation and place the initial ignition origin there.
            </div>
          )}

          {tool === 'deploy' && (
            <div className="mb-3 flex flex-wrap items-center gap-3 bg-[#0c1210] px-3 py-2 text-xs">
              <span className="text-[#98aba0]">Click any grid cell to deploy:</span>
              <select
                value={selectedDeployUnitId}
                onChange={(e) => setSelectedDeployUnitId(e.target.value)}
                className="border border-[#213029] bg-[#0f1613] px-2.5 py-1 text-xs text-[#e6ece8]"
              >
                {units.map((u) => (
                  <option key={u.id} value={u.id}>
                    {u.callsign} ({u.status})
                  </option>
                ))}
              </select>
            </div>
          )}

          {/* Layer Provenance & Units Bar */}
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border border-[#1c2822] bg-[#0b110f] px-3 py-2 text-[11px]">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-[#e6ece8]">{layerMeta.label}</span>
              <span className="font-mono text-[#687c71]">({layerMeta.unit})</span>
              <span
                className={`border px-1.5 py-0.5 font-mono text-[10px] ${
                  layerMeta.origin === 'observed'
                    ? 'border-[#2d9e68]/60 bg-[#11261c] text-[#42b87e]'
                    : layerMeta.origin === 'synthetic'
                      ? 'border-[#e59834]/60 bg-[#231b0e] text-[#f2b154]'
                      : layerMeta.origin === 'mixed'
                        ? 'border-[#5c9bd1]/60 bg-[#111c26] text-[#8bc2f0]'
                        : 'border-[#3b4d44] bg-[#141c18] text-[#98aba0]'
                }`}
              >
                {layerMeta.originLabel}
              </span>
            </div>
            <span className="text-[#687c71]">{layerMeta.dataSourceNote}</span>
          </div>

          {/* Overlay toggles */}
          <div className="mb-4 flex flex-wrap items-center gap-4 text-xs text-[#98aba0]">
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showPerimeter}
                onChange={(e) => setShowPerimeter(e.target.checked)}
                className="accent-[#2d9e68]"
              />
              Fire Perimeter
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showAssets}
                onChange={(e) => setShowAssets(e.target.checked)}
                className="accent-[#2d9e68]"
              />
              Threatened Assets
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showEnvelopeOverlay}
                onChange={(e) => setShowEnvelopeOverlay(e.target.checked)}
                className="accent-[#2d9e68]"
              />
              Spread Envelope
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showWindVectors}
                onChange={(e) => setShowWindVectors(e.target.checked)}
                className="accent-[#2d9e68]"
              />
              Wind Vectors
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showUnits}
                onChange={(e) => setShowUnits(e.target.checked)}
                className="accent-[#2d9e68]"
              />
              Units
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={showGridLines}
                onChange={(e) => setShowGridLines(e.target.checked)}
                className="accent-[#2d9e68]"
              />
              8×8 Grid
            </label>
          </div>

          <div className="flex-1">
            <FireGridCanvas
              grid={grid}
              riskField={riskField}
              riskClassGrid={riskClassGrid}
              envelopeGrid={envelopeGrid}
              params={params}
              units={units}
              monitoredAssets={threatenedAssets}
              layer={layer}
              tool={tool}
              showUnits={showUnits}
              showWindVectors={showWindVectors}
              showGridLines={showGridLines}
              showPerimeter={showPerimeter}
              showEnvelopeOverlay={showEnvelopeOverlay}
              showAssets={showAssets}
              enableZoomPan
              selectedCell={selectedCell}
              onCellInteract={handleCanvasInteract}
            />
          </div>

          {/* Distinct state legend */}
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#1c2822] pt-3 text-[11px] text-[#98aba0]">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              {layer === 'risk_class' && (
                <>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#2d9e68]" />LOW</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#eab308]" />MODERATE</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#f97316]" />HIGH</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#dc2626]" />CRITICAL</span>
                  <span className="text-[#687c71]">· Predictive Model Risk Class (uncalibrated 0–100)</span>
                </>
              )}
              {layer === 'fire' && (
                <>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#1b3d2b]" />Unburned Terrain</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#dc4a38]" />Active Fire</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#363937]" />Burned Terrain</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#5e6b63]" />Firebreak</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#184454]" />Water Barrier</span>
                  <span><span className="mr-1.5 inline-block text-[#ffe096] font-mono">+</span>Origin</span>
                </>
              )}
              {layer === 'risk' && (
                <>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#1b3b28]" />Low (0–34)</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#e59834]" />Elevated (35–67)</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#dc3e30]" />High (68–99; burning 100)</span>
                  <span className="text-[#687c71]">· Simulation Ignition-Risk Index (not real-world prob.)</span>
                </>
              )}
              {layer === 'envelope' && (
                <>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#e87630]" />+1 hr (6 steps)</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#d4a034]" />+3 hr (18 steps)</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#847e3e]" />+6 hr (36 steps)</span>
                  <span className="text-[#687c71]">· Experimental projection</span>
                </>
              )}
              {layer === 'elevation' && (
                <>
                  <span>Low Elevation</span>
                  <span className="inline-block h-2 w-16 bg-gradient-to-r from-[#13241f] to-[#86988a]" />
                  <span>High Ridge (Synthetic terrain · 120 m bands)</span>
                </>
              )}
              {layer === 'vegetation' && (
                <>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#1b3d2b]" />Pine</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#344726]" />Chaparral</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#4a572c]" />Grass</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#2d5239]" />Meadow</span>
                  <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#4f4a45]" />Synthetic WUI</span>
                  <span className="text-[#687c71]">· Procedural fuel</span>
                </>
              )}
              {(layer === 'slope' || layer === 'humidity' || layer === 'moisture' || layer === 'fuel') && (
                <>
                  <span>{layerMeta.minLabel}</span>
                  <span
                    className={`inline-block h-2 w-20 bg-gradient-to-r ${
                      layer === 'slope'
                        ? 'from-[#142c22] via-[#807630] to-[#e05e38]'
                        : layer === 'humidity'
                          ? 'from-[#b25c26] via-[#385c56] to-[#26749e]'
                          : layer === 'moisture'
                            ? 'from-[#a8562a] via-[#627430] to-[#2a9472]'
                            : 'from-[#1c2420] via-[#485e2a] to-[#d49c2c]'
                    }`}
                  />
                  <span>{layerMeta.maxLabel}</span>
                </>
              )}
              {showAssets && (
                <span className="text-[#687c71]">
                  · Diamonds: S=Settlement I=Infra B=Base E=Reserve W=Wildlife
                </span>
              )}
            </div>
            <span className="text-[#687c71]">{SIMULATION_MODEL_SPEC.timeStepLabel}</span>
          </div>
        </section>
      </div>

      {/* Threatened Assets & Ecological Intelligence Panel (F4.3) */}
      <section className="border border-[#213029] bg-[#0f1613]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#213029] px-5 py-3.5">
          <div>
            <h2 className="text-sm font-semibold text-[#e6ece8]">
              Threatened Settlements, Infrastructure &amp; Ecological Assets
            </h2>
            <p className="text-xs text-[#687c71]">
              Distances measured directly on the 64×64 grid (1 cell = 100 m) · Synthetic preset coordinates (not real GIS data)
            </p>
          </div>
          <span className="border border-[#e59834]/50 bg-[#231b0e] px-2 py-0.5 font-mono text-[10px] text-[#f2b154]">
            Simulated Projections Only
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[680px] text-left text-xs">
            <thead>
              <tr className="border-b border-[#213029] bg-[#0b110f] text-[11px] uppercase tracking-wider text-[#687c71]">
                <th className="px-5 py-2.5">Asset</th>
                <th className="px-3 py-2.5">Category</th>
                <th className="px-3 py-2.5">Grid Cell</th>
                <th className="px-3 py-2.5 text-right">Dist. to Fire</th>
                <th className="px-3 py-2.5">Spread Band</th>
                <th className="px-3 py-2.5 text-right">Pred. Risk</th>
                <th className="px-5 py-2.5 text-right">Threat Level</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1a2620] font-mono tabular-nums">
              {threatenedAssets.map((item) => (
                <tr key={item.asset.id} className="hover:bg-[#131d19]">
                  <td className="px-5 py-2 font-sans text-[#e6ece8]">{item.asset.name}</td>
                  <td className="px-3 py-2 capitalize text-[#98aba0]">{item.category}</td>
                  <td className="px-3 py-2 text-[#98aba0]">
                    ({item.asset.gridCell.x}, {item.asset.gridCell.y})
                  </td>
                  <td className="px-3 py-2 text-right text-[#e6ece8]">
                    {item.distanceToFireM !== null ? `${item.distanceToFireM} m` : 'No active fire'}
                  </td>
                  <td className="px-3 py-2 text-[#98aba0]">
                    {item.envelopeBand === 1
                      ? '+1 hr'
                      : item.envelopeBand === 2
                        ? '+3 hr'
                        : item.envelopeBand === 3
                          ? '+6 hr'
                          : 'Outside'}
                  </td>
                  <td className="px-3 py-2 text-right text-[#e6ece8]">
                    {item.predictedRiskScore !== null ? `${item.predictedRiskScore}/100` : 'N/A'}
                  </td>
                  <td className="px-5 py-2 text-right">
                    <span
                      className={`font-semibold uppercase text-[10px] ${
                        item.threatLevel === 'critical'
                          ? 'text-[#ef6a56]'
                          : item.threatLevel === 'high'
                            ? 'text-[#f2b154]'
                            : item.threatLevel === 'elevated'
                              ? 'text-[#eab308]'
                              : item.threatLevel === 'low'
                                ? 'text-[#93c5fd]'
                                : 'text-[#42b87e]'
                      }`}
                    >
                      {item.threatLevel}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Scientific Documentation: Assumptions, Equations & Limitations */}
      <section className="border border-[#213029] bg-[#0f1613] p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Info className="h-4 w-4 text-[#f2b154]" />
            <h2 className="text-sm font-semibold text-[#e6ece8]">
              Model Assumptions, Mathematics &amp; Limitations
            </h2>
          </div>
          <span className="font-mono text-[11px] text-[#f2b154]">
            Research Demonstration Engine · Not Operational Forecast
          </span>
        </div>

        <div className="mb-4 border border-[#1c2822] bg-[#090e0c] px-3.5 py-2.5 font-mono text-[11px] text-[#d1ddd5] overflow-x-auto">
          {SIMULATION_MODEL_SPEC.equation}
        </div>

        <div className="grid grid-cols-1 gap-6 md:grid-cols-3 text-xs leading-relaxed">
          <div>
            <h3 className="mb-2 font-semibold text-[#e6ece8]">Key Assumptions</h3>
            <ul className="space-y-1.5 text-[#98aba0]">
              {SIMULATION_MODEL_SPEC.assumptions.map((item, i) => (
                <li key={i} className="flex gap-2">
                  <span className="font-mono text-[#42b87e]">{i + 1}.</span>
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>

          <div>
            <h3 className="mb-2 font-semibold text-[#e6ece8]">Known Limitations</h3>
            <ul className="space-y-1.5 text-[#98aba0]">
              {SIMULATION_MODEL_SPEC.limitations.map((item, i) => (
                <li key={i} className="flex gap-2">
                  <span className="font-mono text-[#f2b154]">{i + 1}.</span>
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>

          <div>
            <h3 className="mb-2 font-semibold text-[#e6ece8]">Extensible Integration Points</h3>
            <ul className="space-y-1.5 text-[#98aba0]">
              {SIMULATION_MODEL_SPEC.extensionPoints.map((item, i) => (
                <li key={i} className="flex gap-2">
                  <span className="font-mono text-[#687c71]">{i + 1}.</span>
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </section>
    </div>
  );
}
