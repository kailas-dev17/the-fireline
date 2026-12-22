import { useState } from 'react';
import { Crosshair, RotateCcw } from 'lucide-react';
import type { CoordinationMetrics, PriorityTarget } from '../agents/types';
import { getUnitWaterPct } from '../agents/fleetModel';
import { unitStatusColor, unitTypeGlyph, unitTypeLabel } from '../lib/formatters';
import type {
  EnvironmentalParams,
  FirefightingUnit,
  GridPoint,
  SimulationGridData,
  UnitStatus,
} from '../types/fireline';
import {
  buildAllocationExplanations,
  computeWorkloadDistribution,
} from '../visualization/operationalIntelligence';
import { FireGridCanvas } from './FireGridCanvas';

interface ResourcesViewProps {
  grid: SimulationGridData;
  riskField: Float32Array;
  params: EnvironmentalParams;
  units: FirefightingUnit[];
  coordinationMetrics?: CoordinationMetrics | null;
  priorityTargets?: PriorityTarget[];
  onDeployUnit: (unitId: string, target: GridPoint) => Promise<void>;
  onRecallUnit: (unitId: string) => Promise<void>;
}

export function ResourcesView({
  grid,
  riskField,
  params,
  units,
  coordinationMetrics,
  priorityTargets = [],
  onDeployUnit,
  onRecallUnit,
}: ResourcesViewProps) {
  const [statusFilter, setStatusFilter] = useState<'all' | UnitStatus>('all');
  const [selectedUnitId, setSelectedUnitId] = useState<string>(units[0]?.id ?? '');
  const [deployMode, setDeployMode] = useState(false);
  const [busyUnitId, setBusyUnitId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);

  const filteredUnits =
    statusFilter === 'all' ? units : units.filter((u) => u.status === statusFilter);
  const selectedUnit = units.find((u) => u.id === selectedUnitId) ?? filteredUnits[0] ?? null;

  const counts = {
    all: units.length,
    idle: units.filter((u) => u.status === 'idle').length,
    suppressing: units.filter((u) => u.status === 'suppressing').length,
    en_route: units.filter((u) => u.status === 'en_route').length,
    refilling: units.filter((u) => u.status === 'refilling').length,
    cooldown: units.filter((u) => u.status === 'cooldown').length,
    offline: units.filter((u) => u.status === 'offline').length,
  };

  async function handleMapClick(pt: GridPoint) {
    if (!deployMode || !selectedUnit) return;
    setBusyUnitId(selectedUnit.id);
    setFeedback(null);
    try {
      await onDeployUnit(selectedUnit.id, pt);
      setFeedback(`Dispatched ${selectedUnit.callsign} to (${pt.x}, ${pt.y}) via A* pathfinding.`);
      setDeployMode(false);
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : 'Failed to deploy unit.');
    } finally {
      setBusyUnitId(null);
    }
  }

  async function handleRecall(unit: FirefightingUnit) {
    setBusyUnitId(unit.id);
    setFeedback(null);
    try {
      await onRecallUnit(unit.id);
      setFeedback(
        unit.type === 'recon_drone'
          ? `${unit.callsign} recalled to base.`
          : `${unit.callsign} routed back to base for water/retardant refill.`
      );
    } catch (err) {
      setFeedback(err instanceof Error ? err.message : 'Failed to recall unit.');
    } finally {
      setBusyUnitId(null);
    }
  }

  const totalCrew = units.reduce((acc, u) => acc + u.crewCount, 0);
  const workloadRows = computeWorkloadDistribution(units);
  const explanations = buildAllocationExplanations(units, priorityTargets);
  const totalWaterCap = units.reduce((acc, u) => acc + u.waterCapacity, 0);
  const totalRemaining = units.reduce((acc, u) => acc + u.remainingResources, 0);
  const totalConsumed = units.reduce((acc, u) => acc + u.totalResourcesConsumed, 0);
  const totalRefilled = units.reduce((acc, u) => acc + (u.totalResourcesRefilled ?? 0), 0);

  return (
    <div className="space-y-6">
      {/* Resource summary strip */}
      <div className="grid grid-cols-2 divide-y divide-[#222b38] border border-[#222b38] bg-[#10151c] md:grid-cols-4 md:divide-x md:divide-y-0">
        <div className="p-5">
          <div className="text-xs text-[#9aa8b8]">Idle Units</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-[#3ec481] tabular-nums">{counts.idle}</div>
          <div className="mt-1 text-xs text-[#768598]">Ready for immediate dispatch</div>
        </div>
        <div className="p-5">
          <div className="text-xs text-[#9aa8b8]">Suppressing on Line</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-[#f87171] tabular-nums">{counts.suppressing}</div>
          <div className="mt-1 text-xs text-[#768598]">Actively suppressing nearby cells</div>
        </div>
        <div className="p-5">
          <div className="text-xs text-[#9aa8b8]">En Route / Refilling</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-[#f2b154] tabular-nums">
            {counts.en_route + counts.refilling}
          </div>
          <div className="mt-1 text-xs text-[#768598]">{counts.refilling} refilling at base</div>
        </div>
        <div className="p-5">
          <div className="text-xs text-[#9aa8b8]">Total Personnel</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-[#eef2f6] tabular-nums">{totalCrew}</div>
          <div className="mt-1 text-xs text-[#768598]">{counts.offline} unit(s) offline</div>
        </div>
      </div>

      {/* Consolidated Resource Deployment Intelligence Strip (F4.5) */}
      <div className="grid grid-cols-2 divide-y divide-[#222b38] border border-[#222b38] bg-[#0b0e13] sm:grid-cols-3 lg:grid-cols-6 lg:divide-x lg:divide-y-0">
        <div className="px-4 py-3">
          <div className="text-[11px] text-[#9aa8b8]">Available Water Cap.</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#3ec481] tabular-nums">
            {totalRemaining}/{totalWaterCap}
          </div>
          <div className="text-[10px] text-[#768598]">units remaining in tanks</div>
        </div>
        <div className="px-4 py-3">
          <div className="text-[11px] text-[#9aa8b8]">Cumulative Consumed</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#f2b154] tabular-nums">
            {totalConsumed}
          </div>
          <div className="text-[10px] text-[#768598] font-mono">
            +{totalRefilled} refilled
            {coordinationMetrics?.tankTurnoverRatio !== undefined
              ? ` (${coordinationMetrics.tankTurnoverRatio.toFixed(2)}× turnover)`
              : ''}
          </div>
        </div>
        <div className="px-4 py-3">
          <div className="text-[11px] text-[#9aa8b8]">Avg. Response Time</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#eef2f6] tabular-nums">
            {coordinationMetrics ? `${coordinationMetrics.averageResponseTimeMin.toFixed(1)} min` : '—'}
          </div>
          <div className="text-[10px] text-[#768598]">dispatch → arrival</div>
        </div>
        <div className="px-4 py-3">
          <div className="text-[11px] text-[#9aa8b8]">Suppression Success</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#3ec481] tabular-nums">
            {coordinationMetrics ? `${coordinationMetrics.successfulSuppressions} (${coordinationMetrics.successfulSuppressionRatePct.toFixed(0)}%)` : '0'}
          </div>
          <div className="text-[10px] text-[#768598]">extinguished cells</div>
        </div>
        <div className="px-4 py-3">
          <div className="text-[11px] text-[#9aa8b8]">Duplicate Assignments</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#eef2f6] tabular-nums">
            {coordinationMetrics?.duplicateAssignments ?? 0}
          </div>
          <div className="text-[10px] text-[#768598]">overlapping active cells</div>
        </div>
        <div className="px-4 py-3">
          <div className="text-[11px] text-[#9aa8b8]">Unattended Threats</div>
          <div className="mt-0.5 font-mono text-base font-semibold text-[#f87171] tabular-nums">
            {coordinationMetrics?.unattendedThreats ?? 0}
          </div>
          <div className="text-[10px] text-[#768598]">uncovered burning cells</div>
        </div>
      </div>

      {/* Main split: Tactical map + Deployment roster */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <section className="border border-[#222b38] bg-[#10151c] p-5 xl:col-span-5">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-[#eef2f6]">Unit Positions Map</h2>
              <p className="text-xs text-[#768598]">
                {deployMode && selectedUnit
                  ? `Click any cell to deploy ${selectedUnit.callsign}`
                  : 'Squares indicate units · Rings show suppression radius'}
              </p>
            </div>
            {selectedUnit && selectedUnit.status !== 'offline' && (
              <button
                type="button"
                onClick={() => setDeployMode((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium whitespace-nowrap cursor-pointer ${
                  deployMode
                    ? 'bg-[#e59834] text-[#0b0e0c]'
                    : 'bg-[#28a366] text-[#06110b] hover:bg-[#3ec481]'
                }`}
              >
                <Crosshair className="h-3.5 w-3.5" />
                {deployMode ? 'Cancel Target' : 'Pick Target Cell'}
              </button>
            )}
          </div>

          <FireGridCanvas
            grid={grid}
            riskField={riskField}
            params={params}
            units={units}
            agents={units}
            showAgentPaths
            showPerimeter
            enableZoomPan
            layer="fire"
            tool={deployMode ? 'deploy' : 'inspect'}
            showUnits
            showWindVectors={false}
            showGridLines
            highlightUnitId={selectedUnit?.id ?? null}
            onCellInteract={handleMapClick}
          />

          <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] font-mono text-[#9aa8b8]">
            <span>E Engine</span>
            <span>H Hotshot</span>
            <span>R Helitack</span>
            <span>A Air Tanker</span>
            <span>D Recon Drone</span>
          </div>

          {feedback && (
            <div className="mt-3 border border-[#323f52] bg-[#161c26] px-3 py-2 text-xs text-[#eef2f6]">
              {feedback}
            </div>
          )}
        </section>

        <section className="flex flex-col border border-[#222b38] bg-[#10151c] xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#222b38] px-5 py-4">
            <h2 className="text-base font-semibold text-[#eef2f6]">Resource Roster &amp; Status</h2>
            <div className="flex flex-wrap items-center gap-1 bg-[#07090c] p-1">
              {(
                [
                  { id: 'all', label: `All (${counts.all})` },
                  { id: 'idle', label: `Idle (${counts.idle})` },
                  { id: 'suppressing', label: `Suppressing (${counts.suppressing})` },
                  { id: 'en_route', label: `En Route (${counts.en_route})` },
                  { id: 'refilling', label: `Refilling (${counts.refilling})` },
                ] as { id: 'all' | UnitStatus; label: string }[]
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setStatusFilter(tab.id)}
                  className={`px-2.5 py-1.5 text-xs font-medium whitespace-nowrap cursor-pointer ${
                    statusFilter === tab.id ? 'bg-[#1e2633] text-[#eef2f6]' : 'text-[#9aa8b8] hover:text-[#eef2f6]'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[600px] text-left text-xs">
              <thead>
                <tr className="border-b border-[#222b38] text-[#768598]">
                  <th className="px-5 py-3 font-medium">Unit</th>
                  <th className="px-4 py-3 font-medium">Status</th>
                  <th className="px-4 py-3 font-medium">Coords</th>
                  <th className="px-4 py-3 text-right font-medium">Crew</th>
                  <th className="px-4 py-3 text-right font-medium">Water / Cap.</th>
                  <th className="px-5 py-3 text-right font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1e2633]">
                {filteredUnits.map((unit) => {
                  const isSelected = unit.id === selectedUnit?.id;
                  return (
                    <tr
                      key={unit.id}
                      onClick={() => setSelectedUnitId(unit.id)}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? 'bg-[#16221c]' : 'hover:bg-[#161c26]'
                      }`}
                    >
                      <td className="px-5 py-3">
                        <div className="flex items-center gap-2.5">
                          <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center border border-[#323f52] bg-[#07090c] font-mono text-[11px] font-semibold text-[#eef2f6]">
                            {unitTypeGlyph(unit.type)}
                          </span>
                          <div>
                            <div className="font-medium text-[#eef2f6]">{unit.callsign}</div>
                            <div className="text-[11px] text-[#768598]">{unitTypeLabel(unit.type)}</div>
                          </div>
                        </div>
                      </td>
                      <td className={`px-4 py-3 font-medium capitalize whitespace-nowrap ${unitStatusColor(unit.status)}`}>
                        {unit.status.replace('_', ' ')}
                      </td>
                      <td className="px-4 py-3 font-mono text-[#9aa8b8] tabular-nums">
                        ({unit.position.x}, {unit.position.y})
                      </td>
                      <td className="px-4 py-3 text-right font-mono text-[#eef2f6] tabular-nums">
                        {unit.crewCount}
                      </td>
                      <td className="px-4 py-3 text-right">
                        {unit.waterCapacity > 0 ? (() => {
                          const waterPct = getUnitWaterPct(unit);
                          return (
                            <div className="inline-flex items-center gap-2">
                              <div className="h-1.5 w-14 bg-[#1e2633]">
                                <div
                                  className={`h-full ${
                                    waterPct >= 65
                                      ? 'bg-[#28a366]'
                                      : waterPct >= 35
                                        ? 'bg-[#e59834]'
                                        : 'bg-[#dc4a38]'
                                  }`}
                                  style={{ width: `${waterPct}%` }}
                                />
                              </div>
                              <span className="font-mono text-[#eef2f6] tabular-nums w-8 text-right">
                                {waterPct}%
                              </span>
                            </div>
                          );
                        })() : (
                          <span className="font-mono text-[#768598]">Recon</span>
                        )}
                      </td>
                      <td className="px-5 py-3 text-right" onClick={(e) => e.stopPropagation()}>
                        {unit.status === 'suppressing' || unit.status === 'en_route' || unit.status === 'cooldown' ? (
                          <button
                            type="button"
                            disabled={busyUnitId === unit.id}
                            onClick={() => handleRecall(unit)}
                            className="inline-flex items-center gap-1 text-xs font-medium text-[#9aa8b8] hover:text-[#eef2f6] disabled:opacity-50 whitespace-nowrap cursor-pointer"
                          >
                            <RotateCcw className="h-3 w-3" />
                            Recall
                          </button>
                        ) : unit.status === 'idle' ? (
                          <button
                            type="button"
                            onClick={() => {
                              setSelectedUnitId(unit.id);
                              setDeployMode(true);
                            }}
                            className="text-xs font-medium text-[#3ec481] hover:underline whitespace-nowrap cursor-pointer"
                          >
                            Deploy
                          </button>
                        ) : unit.status === 'refilling' ? (
                          <span className="text-[11px] text-[#60a5fa]">Refilling</span>
                        ) : (
                          <span className="text-[11px] text-[#768598]">Offline</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="mt-auto border-t border-[#1e2734] px-5 py-3 text-xs text-[#768598]">
            Deployed units actively damp neighboring fuel cells inside their suppression radius during simulation steps.
            Unit positions are persisted on the backend server.
          </div>
        </section>
      </div>

      {/* Workload Distribution & Grounded Assignment Explanations (F4.5) */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="border border-[#222b38] bg-[#10151c] p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-[#eef2f6]">Workload Distribution Across Fleet</h2>
              <p className="text-xs text-[#768598]">
                Descriptive operational split (heterogeneous capacities — higher air tanker load is expected)
              </p>
            </div>
            {coordinationMetrics && (
              <span className="font-mono text-xs text-[#9aa8b8] tabular-nums">
                Jain {coordinationMetrics.agentWorkloadBalancePct.toFixed(1)}%
              </span>
            )}
          </div>
          <div className="space-y-2.5">
            {workloadRows.map((row) => (
              <div key={row.id} className="space-y-1 text-xs">
                <div className="flex items-center justify-between font-mono tabular-nums">
                  <span className="font-sans text-[#eef2f6]">{row.callsign}</span>
                  <span className="text-[#9aa8b8]">
                    {row.distanceKm.toFixed(1)} km · {row.waterConsumed}u ({row.shareOfWaterPct}%) · {row.suppressions} ext.
                  </span>
                </div>
                <div className="h-1.5 w-full bg-[#1e2633]">
                  <div
                    className="h-full bg-[#28a366]"
                    style={{ width: `${Math.min(100, row.shareOfWaterPct)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="border border-[#222b38] bg-[#10151c] p-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-[#eef2f6]">Grounded Assignment Explanations</h2>
            <p className="text-xs text-[#768598]">
              Derived directly from active algorithm outputs (`assignedTarget` &amp; `priorityTargets`). No fabricated rationale.
            </p>
          </div>
          {explanations.length === 0 ? (
            <div className="border border-[#1e2734] bg-[#07090c] p-4 text-xs text-[#768598]">
              No active assignments right now. Start or step the simulation to inspect live allocation decisions.
            </div>
          ) : (
            <div className="divide-y divide-[#1e2633] max-h-72 overflow-auto text-xs">
              {explanations.map((ex) => (
                <div key={ex.agentId} className="py-2.5 space-y-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium text-[#eef2f6]">
                      {ex.callsign} → ({ex.target.x}, {ex.target.y})
                    </span>
                    <span className="font-mono text-[10px] text-[#3ec481]">
                      {ex.mode === 'manual_override'
                        ? 'Manual Override'
                        : ex.mode === 'recon_patrol'
                          ? 'Recon'
                          : 'Hungarian'} · Score {ex.priorityScore}
                    </span>
                  </div>
                  <div className="text-[#9aa8b8]">{ex.reason}</div>
                  <div className="font-mono text-[10px] text-[#768598] tabular-nums">
                    Dispatched t={ex.initialDispatchTick}
                    {ex.reassignmentCount > 0 && ex.previousTarget
                      ? ` · Reassigned ${ex.reassignmentCount}× (from ${ex.previousTarget.x},${ex.previousTarget.y})`
                      : ''}
                    {ex.assetThreatBonus !== null ? ` · Asset bonus +${ex.assetThreatBonus}` : ''}
                    {ex.remainingPathSteps > 0 ? ` · ${ex.remainingPathSteps} step(s) on A* path` : ''}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
