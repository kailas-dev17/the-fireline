import { useMemo, useState } from 'react';
import {
  Crosshair,
  Droplets,
  Info,
  Pause,
  Play,
  RotateCcw,
  StepForward,
} from 'lucide-react';
import { AGENT_MODEL_SPEC, type AgentSystemState, type FirefightingAgent } from '../agents/types';
import { formatSimDuration, unitTypeGlyph, unitTypeLabel } from '../lib/formatters';
import {
  MINUTES_PER_STEP,
  type EnvironmentalParams,
  type GridPoint,
  type SimulationGridData,
  type SimulationLifecycleStatus,
  type SimulationMetrics,
} from '../types/fireline';
import {
  classifyAgentOperationalBadge,
  computeThreatenedAssetsIntelligence,
} from '../visualization/operationalIntelligence';
import { FireGridCanvas, type GridLayerMode } from './FireGridCanvas';

interface MultiAgentViewProps {
  grid: SimulationGridData;
  riskField: Float32Array;
  riskClassGrid: Uint8Array;
  params: EnvironmentalParams;
  metrics: SimulationMetrics;
  lifecycle: SimulationLifecycleStatus;
  agentState: AgentSystemState;
  onStartOrResume: () => void;
  onPause: () => void;
  onStep: () => void;
  onReset: () => void;
  onToggleAutonomous: (enabled: boolean) => void;
  onManualDeploy: (agentId: string, target: GridPoint) => void;
  onSendToRefill: (agentId: string) => void;
  onReleaseToAuto: (agentId: string) => void;
  onUpdateAgentConfig: (
    agentId: string,
    patch: Partial<Pick<FirefightingAgent, 'movementSpeed' | 'waterCapacity' | 'operationalRange' | 'cooldownDuration'>>
  ) => void;
}

function statusBadgeStyle(agent: FirefightingAgent): string {
  const b = classifyAgentOperationalBadge(agent);
  switch (b.badge) {
    case 'suppressing':
      return 'text-[#ef6a56]';
    case 'reassigned':
      return 'text-[#fbbf24]';
    case 'en_route':
      return 'text-[#f2b154]';
    case 'cooldown':
      return 'text-[#98aba0]';
    case 'refilling':
      return 'text-[#60a5fa]';
    case 'recon':
      return 'text-[#7dd3fc]';
    case 'available':
      return 'text-[#42b87e]';
    default:
      return 'text-[#687c71]';
  }
}

export function MultiAgentView({
  grid,
  riskField,
  riskClassGrid,
  params,
  metrics,
  lifecycle,
  agentState,
  onStartOrResume,
  onPause,
  onStep,
  onReset,
  onToggleAutonomous,
  onManualDeploy,
  onSendToRefill,
  onReleaseToAuto,
  onUpdateAgentConfig,
}: MultiAgentViewProps) {
  const [selectedAgentId, setSelectedAgentId] = useState<string>(agentState.agents[0]?.id ?? '');
  const [deployMode, setDeployMode] = useState(false);
  const [layer, setLayer] = useState<GridLayerMode>('fire');
  const [showPaths, setShowPaths] = useState(true);
  const [showTargets, setShowTargets] = useState(true);

  const selectedAgent =
    agentState.agents.find((a) => a.id === selectedAgentId) ?? agentState.agents[0] ?? null;
  const isRunning = lifecycle === 'running';
  const m = agentState.metrics;
  const monitoredAssets = useMemo(() => computeThreatenedAssetsIntelligence(grid), [grid]);

  function handleMapClick(pt: GridPoint) {
    if (!deployMode || !selectedAgent) return;
    onManualDeploy(selectedAgent.id, pt);
    setDeployMode(false);
  }

  return (
    <div className="space-y-6">
      {/* Performance Metrics Strip */}
      <div className="grid grid-cols-2 divide-y divide-[#213029] border border-[#213029] bg-[#0f1613] sm:grid-cols-3 lg:grid-cols-6 lg:divide-x lg:divide-y-0">
        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Total Travel Distance</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">
            {m.totalTravelDistanceKm.toFixed(1)}
            <span className="ml-1 text-[11px] font-normal text-[#687c71]">km</span>
          </div>
          <div className="text-[11px] font-mono text-[#687c71] tabular-nums">
            {m.totalTravelDistanceCells} cells moved
          </div>
        </div>

        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Resource Consumption</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#f2b154] tabular-nums">
            {m.totalResourceConsumption}
            <span className="ml-1 text-[11px] font-normal text-[#687c71]">units</span>
          </div>
          <div className="text-[11px] font-mono text-[#687c71] tabular-nums">
            {m.remainingResourcePct}% fleet remaining
          </div>
        </div>

        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Interventions</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">
            {m.interventionsCount}
          </div>
          <div className="text-[11px] font-mono text-[#687c71] tabular-nums">
            {m.activeInterventions} active now
          </div>
        </div>

        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Successful Suppressions</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#42b87e] tabular-nums">
            {m.successfulSuppressions}
          </div>
          <div className="text-[11px] text-[#687c71]">burning cells extinguished</div>
        </div>

        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Unassigned Priority Targets</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#ef6a56] tabular-nums">
            {m.unassignedHighPriorityTargets}
          </div>
          <div className="text-[11px] text-[#687c71]">suppression target priority fronts open</div>
        </div>

        <div className="p-4">
          <div className="text-[11px] text-[#98aba0]">Avg. Response Time</div>
          <div className="mt-1 font-mono text-xl font-semibold text-[#e6ece8] tabular-nums">
            {m.averageResponseTimeMin.toFixed(1)}
            <span className="ml-1 text-[11px] font-normal text-[#687c71]">min</span>
          </div>
          <div className="text-[11px] font-mono text-[#687c71] tabular-nums">
            {formatSimDuration(metrics.elapsedMinutes)} elapsed
          </div>
        </div>
      </div>

      {/* Coordination & Resource Efficiency Metrics Strip */}
      <div className="grid grid-cols-2 divide-y divide-[#213029] border border-[#213029] bg-[#0c1210] sm:grid-cols-3 lg:grid-cols-6 lg:divide-x lg:divide-y-0">
        <div className="px-4 py-3">
          <div className="text-[11px] text-[#98aba0]">Resource Utilisation</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#f2b154] tabular-nums">
            {m.resourceUtilizationPct.toFixed(1)}
            <span className="ml-0.5 text-[11px] font-normal text-[#687c71]">%</span>
          </div>
          <div className="text-[10px] text-[#687c71]">
            incl. refills{m.tankTurnoverRatio !== undefined ? ` · ${m.tankTurnoverRatio.toFixed(2)}× turnover` : ''}
          </div>
        </div>

        <div className="px-4 py-3">
          <div className="text-[11px] text-[#98aba0]">Suppression Success Rate</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#42b87e] tabular-nums">
            {m.successfulSuppressionRatePct.toFixed(1)}
            <span className="ml-0.5 text-[11px] font-normal text-[#687c71]">%</span>
          </div>
          <div className="text-[10px] text-[#687c71]">extinguishing interventions</div>
        </div>

        <div className="px-4 py-3">
          <div className="text-[11px] text-[#98aba0]">Duplicate Assignments</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#e6ece8] tabular-nums">
            {m.duplicateAssignments}
          </div>
          <div className="text-[10px] text-[#687c71]">active cell overlaps now</div>
        </div>

        <div className="px-4 py-3">
          <div className="text-[11px] text-[#98aba0]">Unattended Threats</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#ef6a56] tabular-nums">
            {m.unattendedThreats}
          </div>
          <div className="text-[10px] text-[#687c71]">uncovered burning cells</div>
        </div>

        <div className="px-4 py-3">
          <div className="text-[11px] text-[#98aba0]">Workload Balance</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#e6ece8] tabular-nums">
            {m.agentWorkloadBalancePct.toFixed(1)}
            <span className="ml-0.5 text-[11px] font-normal text-[#687c71]">%</span>
          </div>
          <div className="text-[10px] text-[#687c71]">Jain fairness across units</div>
        </div>

        <div className="px-4 py-3">
          <div className="text-[11px] text-[#98aba0]">Allocation Efficiency</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#84d8ad] tabular-nums">
            {m.resourceAllocationEfficiency.toFixed(2)}
            <span className="ml-1 text-[10px] font-normal text-[#687c71]">cells/100u</span>
          </div>
          <div className="text-[10px] text-[#687c71]">extinguished per 100 water</div>
        </div>
      </div>

      {/* Control Ribbon */}
      <div className="flex flex-wrap items-center justify-between gap-3 border border-[#213029] bg-[#0f1613] px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          {isRunning ? (
            <button
              type="button"
              onClick={onPause}
              className="inline-flex items-center gap-1.5 bg-[#e59834] px-3.5 py-2 text-xs font-medium text-[#0b0e0c] hover:bg-[#f2b154] whitespace-nowrap cursor-pointer"
            >
              <Pause className="h-3.5 w-3.5" />
              Pause
            </button>
          ) : (
            <button
              type="button"
              onClick={onStartOrResume}
              className="inline-flex items-center gap-1.5 bg-[#2d9e68] px-3.5 py-2 text-xs font-medium text-[#06110b] hover:bg-[#42b87e] whitespace-nowrap cursor-pointer"
            >
              <Play className="h-3.5 w-3.5" />
              {lifecycle === 'paused' ? 'Resume' : 'Start Coordinated Run'}
            </button>
          )}

          <button
            type="button"
            disabled={isRunning}
            onClick={onStep}
            className="inline-flex items-center gap-1.5 border border-[#2e4238] bg-[#141d19] px-3 py-2 text-xs font-medium text-[#e6ece8] hover:bg-[#1a2620] disabled:opacity-45 whitespace-nowrap cursor-pointer"
          >
            <StepForward className="h-3.5 w-3.5" />
            Step (+{MINUTES_PER_STEP}m)
          </button>

          <button
            type="button"
            onClick={onReset}
            className="inline-flex items-center gap-1.5 border border-[#213029] bg-transparent px-3 py-2 text-xs font-medium text-[#98aba0] hover:bg-[#141d19] hover:text-[#e6ece8] whitespace-nowrap cursor-pointer"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs">
          <label className="inline-flex cursor-pointer items-center gap-2 text-[#e6ece8]">
            <input
              type="checkbox"
              checked={agentState.config.autonomousEnabled}
              onChange={(e) => onToggleAutonomous(e.target.checked)}
              className="accent-[#2d9e68]"
            />
            Autonomous Target Allocation
          </label>
          <span className="font-mono text-[11px] text-[#687c71] tabular-nums">
            Seed {agentState.config.seed} · {metrics.burningCells} active burning
          </span>
        </div>
      </div>

      {/* Main Split: 64x64 Coordination Map + Agent Roster / Config */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <section className="border border-[#213029] bg-[#0f1613] p-5 xl:col-span-6">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-[#e6ece8]">Live Coordination Map</h2>
              <p className="text-xs text-[#687c71]">
                {deployMode && selectedAgent
                  ? `Click any cell to deploy ${selectedAgent.callsign} via A* pathfinding`
                  : 'Dashed lines show A* paths · Circles mark Suppression Target Priority fronts (0–100 allocation score)'}
              </p>
            </div>
            <div className="flex items-center gap-1 bg-[#090e0c] p-1">
              <button
                type="button"
                onClick={() => setLayer('fire')}
                className={`px-2 py-1 text-[11px] font-medium cursor-pointer ${
                  layer === 'fire' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0]'
                }`}
              >
                Fire State
              </button>
              <button
                type="button"
                onClick={() => setLayer('risk_class')}
                className={`px-2 py-1 text-[11px] font-medium cursor-pointer ${
                  layer === 'risk_class' ? 'bg-[#1a2620] text-[#e6ece8]' : 'text-[#98aba0]'
                }`}
              >
                Pred. Risk Class
              </button>
            </div>
          </div>

          <div className="mb-3 flex flex-wrap items-center justify-between gap-3 text-xs text-[#98aba0]">
            <div className="flex flex-wrap items-center gap-4">
              <label className="inline-flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={showPaths}
                  onChange={(e) => setShowPaths(e.target.checked)}
                  className="accent-[#2d9e68]"
                />
                A* Paths
              </label>
              <label className="inline-flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={showTargets}
                  onChange={(e) => setShowTargets(e.target.checked)}
                  className="accent-[#2d9e68]"
                />
                Suppression Target Priority
              </label>
            </div>

            {selectedAgent && (
              <button
                type="button"
                onClick={() => setDeployMode((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium cursor-pointer ${
                  deployMode
                    ? 'bg-[#e59834] text-[#090e0c]'
                    : 'bg-[#2d9e68] text-[#06110b] hover:bg-[#42b87e]'
                }`}
              >
                <Crosshair className="h-3.5 w-3.5" />
                {deployMode ? 'Cancel Manual Deploy' : `Deploy ${selectedAgent.callsign}`}
              </button>
            )}
          </div>

          <FireGridCanvas
            grid={grid}
            riskField={riskField}
            riskClassGrid={riskClassGrid}
            params={params}
            units={agentState.agents}
            agents={agentState.agents}
            priorityTargets={agentState.priorityTargets}
            monitoredAssets={monitoredAssets}
            showAgentPaths={showPaths}
            showPriorityTargets={showTargets}
            showPerimeter
            showAssets
            enableZoomPan
            layer={layer}
            tool={deployMode ? 'deploy' : 'inspect'}
            showUnits
            showWindVectors
            showGridLines
            highlightUnitId={selectedAgent?.id ?? null}
            onCellInteract={handleMapClick}
          />
        </section>

        {/* Agent Roster & Configurator */}
        <section className="flex flex-col gap-5 xl:col-span-6">
          <div className="border border-[#213029] bg-[#0f1613]">
            <div className="border-b border-[#213029] px-5 py-3.5">
              <h2 className="text-base font-semibold text-[#e6ece8]">Autonomous Firefighting Agents</h2>
              <p className="text-xs text-[#687c71]">
                {agentState.agents.length} configurable units · Click any row to inspect or adjust parameters
              </p>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[540px] text-left text-xs">
                <thead>
                  <tr className="border-b border-[#213029] text-[#687c71]">
                    <th className="px-4 py-2.5 font-medium">Agent</th>
                    <th className="px-3 py-2.5 font-medium">Status</th>
                    <th className="px-3 py-2.5 font-medium">Pos / Target</th>
                    <th className="px-3 py-2.5 text-right font-medium">Resources</th>
                    <th className="px-3 py-2.5 text-right font-medium">Suppr.</th>
                    <th className="px-4 py-2.5 text-right font-medium">Dist</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1a2620]">
                  {agentState.agents.map((a) => {
                    const selected = a.id === selectedAgent?.id;
                    const resPct =
                      a.waterCapacity > 0 ? Math.round((a.remainingResources / a.waterCapacity) * 100) : 100;
                    return (
                      <tr
                        key={a.id}
                        onClick={() => setSelectedAgentId(a.id)}
                        className={`cursor-pointer transition-colors ${
                          selected ? 'bg-[#16221c]' : 'hover:bg-[#141d19]'
                        }`}
                      >
                        <td className="px-4 py-2.5">
                          <div className="flex items-center gap-2">
                            <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center border border-[#2e4238] bg-[#090e0c] font-mono text-[11px] font-semibold text-[#e6ece8]">
                              {unitTypeGlyph(a.type)}
                            </span>
                            <div>
                              <div className="font-medium text-[#e6ece8]">{a.callsign}</div>
                              <div className="font-mono text-[10px] text-[#687c71]">
                                {a.id} · {unitTypeLabel(a.type)}
                              </div>
                            </div>
                          </div>
                        </td>
                        <td className="px-3 py-2.5">
                          <div className={`font-medium ${statusBadgeStyle(a)}`}>
                            {classifyAgentOperationalBadge(a).label}
                          </div>
                          {a.cooldownRemaining > 0 && (
                            <div className="font-mono text-[10px] text-[#687c71]">
                              cd {a.cooldownRemaining} step
                            </div>
                          )}
                        </td>
                        <td className="px-3 py-2.5 font-mono text-[11px] text-[#98aba0] tabular-nums">
                          ({a.position.x},{a.position.y})
                          {a.assignedTarget ? (
                            <span className="text-[#687c71]">
                              {' '}→ ({a.assignedTarget.x},{a.assignedTarget.y})
                            </span>
                          ) : (
                            <span className="text-[#687c71]"> · none</span>
                          )}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                          {a.waterCapacity > 0 ? (
                            <span className={resPct < 25 ? 'text-[#ef6a56]' : 'text-[#e6ece8]'}>
                              {a.remainingResources}/{a.waterCapacity}
                            </span>
                          ) : (
                            <span className="text-[#687c71]">Recon</span>
                          )}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-[#42b87e] tabular-nums">
                          {a.suppressionsCount}
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono text-[#98aba0] tabular-nums">
                          {(a.totalDistanceCells * 0.1).toFixed(1)} km
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Selected Agent Configuration & Manual Controls */}
          {selectedAgent && (
            <div className="border border-[#213029] bg-[#0f1613] p-5">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#1c2822] pb-3">
                <div>
                  <h3 className="text-sm font-semibold text-[#e6ece8]">
                    {selectedAgent.callsign} ({selectedAgent.id})
                  </h3>
                  <p className="text-[11px] text-[#687c71]">
                    {selectedAgent.assignedTarget
                      ? `${selectedAgent.assignedTarget.reason} · ${selectedAgent.manualOverride ? 'Manual Override' : 'Autonomous'}${
                          (selectedAgent.assignedTarget.reassignmentCount ?? 0) > 0 &&
                          selectedAgent.assignedTarget.previousTarget
                            ? ` · Reassigned ${selectedAgent.assignedTarget.reassignmentCount}× (prev ${selectedAgent.assignedTarget.previousTarget.x},${selectedAgent.assignedTarget.previousTarget.y})`
                            : ''
                        } · Dispatched t=${selectedAgent.assignedTarget.initialDispatchTick ?? selectedAgent.assignedTarget.assignedAtTick}`
                      : 'No target currently assigned'}
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  {selectedAgent.waterCapacity > 0 && (
                    <button
                      type="button"
                      onClick={() => onSendToRefill(selectedAgent.id)}
                      className="inline-flex items-center gap-1 border border-[#2e4238] bg-[#141d19] px-2.5 py-1 text-[11px] text-[#60a5fa] hover:bg-[#1a2620] cursor-pointer"
                    >
                      <Droplets className="h-3 w-3" />
                      Refill at Base
                    </button>
                  )}
                  {selectedAgent.manualOverride && (
                    <button
                      type="button"
                      onClick={() => onReleaseToAuto(selectedAgent.id)}
                      className="border border-[#2e4238] bg-[#141d19] px-2.5 py-1 text-[11px] text-[#42b87e] hover:bg-[#1a2620] cursor-pointer"
                    >
                      Return to Auto
                    </button>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-4 text-xs sm:grid-cols-4">
                <div>
                  <label className="block text-[11px] text-[#687c71]">Speed (cells/step)</label>
                  <input
                    type="number"
                    min={1}
                    max={30}
                    value={selectedAgent.movementSpeed}
                    onChange={(e) =>
                      onUpdateAgentConfig(selectedAgent.id, {
                        movementSpeed: Math.max(1, Math.min(30, Number(e.target.value) || 1)),
                      })
                    }
                    className="mt-1 w-full border border-[#213029] bg-[#090e0c] px-2 py-1 font-mono text-xs text-[#e6ece8]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#687c71]">Range (cells)</label>
                  <input
                    type="number"
                    min={1}
                    max={8}
                    step={0.5}
                    value={selectedAgent.operationalRange}
                    onChange={(e) =>
                      onUpdateAgentConfig(selectedAgent.id, {
                        operationalRange: Math.max(1, Math.min(8, Number(e.target.value) || 1)),
                      })
                    }
                    className="mt-1 w-full border border-[#213029] bg-[#090e0c] px-2 py-1 font-mono text-xs text-[#e6ece8]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#687c71]">Capacity (units)</label>
                  <input
                    type="number"
                    min={0}
                    max={500}
                    step={10}
                    value={selectedAgent.waterCapacity}
                    onChange={(e) =>
                      onUpdateAgentConfig(selectedAgent.id, {
                        waterCapacity: Math.max(0, Math.min(500, Number(e.target.value) || 0)),
                      })
                    }
                    className="mt-1 w-full border border-[#213029] bg-[#090e0c] px-2 py-1 font-mono text-xs text-[#e6ece8]"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#687c71]">Cooldown (steps)</label>
                  <input
                    type="number"
                    min={0}
                    max={6}
                    value={selectedAgent.cooldownDuration}
                    onChange={(e) =>
                      onUpdateAgentConfig(selectedAgent.id, {
                        cooldownDuration: Math.max(0, Math.min(6, Number(e.target.value) || 0)),
                      })
                    }
                    className="mt-1 w-full border border-[#213029] bg-[#090e0c] px-2 py-1 font-mono text-xs text-[#e6ece8]"
                  />
                </div>
              </div>
            </div>
          )}
        </section>
      </div>

      {/* Live Interventions Log */}
      <section className="border border-[#213029] bg-[#0f1613]">
        <div className="border-b border-[#213029] px-5 py-3.5 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-[#e6ece8]">Intervention &amp; Suppression Log</h2>
            <p className="text-[11px] text-[#687c71]">Every entry corresponds to actual grid state mutations and resource deductions</p>
          </div>
          <span className="font-mono text-[11px] text-[#98aba0] tabular-nums">
            {agentState.recentEvents.length} logged
          </span>
        </div>

        {agentState.recentEvents.length === 0 ? (
          <div className="p-6 text-center text-xs text-[#687c71]">
            Start or step the simulation to watch agents plan A* routes, reach priority targets, consume water/retardant, and suppress burning cells.
          </div>
        ) : (
          <div className="max-h-64 overflow-auto">
            <table className="w-full min-w-[640px] text-left text-xs">
              <thead>
                <tr className="border-b border-[#213029] text-[#687c71]">
                  <th className="px-5 py-2 font-medium">Step</th>
                  <th className="px-4 py-2 font-medium">Agent</th>
                  <th className="px-4 py-2 font-medium">Location</th>
                  <th className="px-4 py-2 font-medium">Outcome</th>
                  <th className="px-4 py-2 text-right font-medium">Extinguished</th>
                  <th className="px-5 py-2 text-right font-medium">Resources Used</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1a2620] font-mono tabular-nums">
                {agentState.recentEvents.map((ev) => (
                  <tr key={ev.id} className="hover:bg-[#141d19]">
                    <td className="px-5 py-2 text-[#98aba0]">T+{ev.elapsedMinutes}m</td>
                    <td className="px-4 py-2 font-sans text-[#e6ece8]">{ev.agentCallsign}</td>
                    <td className="px-4 py-2 text-[#98aba0]">({ev.x}, {ev.y})</td>
                    <td className="px-4 py-2 font-sans capitalize text-[#e6ece8]">
                      {ev.outcome.replace('_', ' ')}
                    </td>
                    <td className={`px-4 py-2 text-right ${ev.cellsExtinguished > 0 ? 'text-[#42b87e]' : 'text-[#687c71]'}`}>
                      {ev.cellsExtinguished} / {ev.cellsTargeted}
                    </td>
                    <td className="px-5 py-2 text-right text-[#f2b154]">-{ev.resourcesSpent}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Assumptions & Limitations */}
      <section className="border border-[#213029] bg-[#0f1613] p-5">
        <div className="mb-3 flex items-center gap-2">
          <Info className="h-4 w-4 text-[#f2b154]" />
          <h2 className="text-sm font-semibold text-[#e6ece8]">{AGENT_MODEL_SPEC.title}</h2>
        </div>
        <div className="grid grid-cols-1 gap-6 text-xs leading-relaxed md:grid-cols-2">
          <div>
            <h3 className="mb-2 font-semibold text-[#e6ece8]">Engineering Assumptions</h3>
            <ul className="space-y-1.5 text-[#98aba0]">
              {AGENT_MODEL_SPEC.assumptions.map((item, i) => (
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
              {AGENT_MODEL_SPEC.limitations.map((item, i) => (
                <li key={i} className="flex gap-2">
                  <span className="font-mono text-[#f2b154]">{i + 1}.</span>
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
