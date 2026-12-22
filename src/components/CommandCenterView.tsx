import { useState } from 'react';
import { ArrowRight, Plus } from 'lucide-react';
import { getUnitWaterPct } from '../agents/fleetModel';
import {
  formatSimDuration,
  incidentSeverityColor,
  incidentStatusText,
  unitStatusColor,
  unitTypeLabel,
  vegetationLabel,
} from '../lib/formatters';
import type {
  EnvironmentalParams,
  FirefightingUnit,
  IncidentSeverity,
  SectorRiskSummary,
  SimulationGridData,
  SimulationHistoryPoint,
  SimulationMetrics,
  WildfireIncident,
} from '../types/fireline';
import { FireGridCanvas } from './FireGridCanvas';
import { SpreadTimeSeriesChart, WindCompassRose } from './TelemetryCharts';

interface CommandCenterViewProps {
  grid: SimulationGridData;
  riskField: Float32Array;
  params: EnvironmentalParams;
  metrics: SimulationMetrics;
  history: SimulationHistoryPoint[];
  incidents: WildfireIncident[];
  units: FirefightingUnit[];
  sectors: SectorRiskSummary[];
  onNavigate: (tab: 'simulation' | 'predictive' | 'resources' | 'ai') => void;
  onCreateIncident: (payload: { name: string; sector: string; severity: IncidentSeverity; notes: string }) => Promise<void>;
  onUpdateIncidentStatus: (id: string, status: WildfireIncident['status']) => Promise<void>;
}

export function CommandCenterView({
  grid,
  riskField,
  params,
  metrics,
  history,
  incidents,
  units,
  sectors,
  onNavigate,
  onCreateIncident,
  onUpdateIncidentStatus,
}: CommandCenterViewProps) {
  const [showNewForm, setShowNewForm] = useState(false);
  const [newName, setNewName] = useState('');
  const [newSector, setNewSector] = useState(sectors[0]?.sector ?? 'NW Highland Timber');
  const [newSeverity, setNewSeverity] = useState<IncidentSeverity>('moderate');
  const [newNotes, setNewNotes] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const activeIncidentsCount = incidents.filter((i) => i.status === 'active').length;
  const availableUnitsCount = units.filter((u) => u.status === 'idle').length;
  const deployedUnitsCount = units.filter(
    (u) => u.status === 'suppressing' || u.status === 'en_route'
  ).length;
  const highRiskSectorsCount = sectors.filter(
    (s) => s.exposureLabel === 'Critical' || s.exposureLabel === 'Elevated'
  ).length;

  async function handleSubmitIncident(e: React.FormEvent) {
    e.preventDefault();
    if (!newName.trim()) {
      setFormError('Enter an incident name.');
      return;
    }
    setSubmitting(true);
    setFormError(null);
    try {
      await onCreateIncident({
        name: newName.trim(),
        sector: newSector,
        severity: newSeverity,
        notes: newNotes.trim() || 'Operator-logged watch incident.',
      });
      setNewName('');
      setNewNotes('');
      setShowNewForm(false);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Unable to create incident.');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* KPI strip — flat single-elevation cells separated by 1px hairlines */}
      <div className="cmd-kpi-strip grid grid-cols-2 divide-y divide-[#222b38] rounded-sm md:grid-cols-4 md:divide-x md:divide-y-0">
        <div className="p-5">
          <div className="text-xs text-[#9aa8b8]">Active Fire Status</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-[#f87171] tabular-nums">
            {metrics.burningCells}
            <span className="ml-1.5 text-xs font-normal text-[#768598]">burning cells</span>
          </div>
          <div className="mt-1.5 text-xs text-[#768598] tabular-nums">
            {activeIncidentsCount} active incident · {formatSimDuration(metrics.elapsedMinutes)} elapsed
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-[#9aa8b8]">Total Affected Area</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-[#fb923c] tabular-nums">
            {metrics.totalAffectedHa}
            <span className="ml-1.5 text-xs font-normal text-[#768598]">ha</span>
          </div>
          <div className="mt-1.5 text-xs text-[#768598] tabular-nums">
            {metrics.burnedCells} burned · {metrics.containmentEstimatePct}% geom. barrier est.
          </div>
          <div className="mt-0.5 text-[11px] text-[#768598]">
            Water/Firebreak barriers vs. exposed fuel edges (not line containment)
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-[#9aa8b8]">High-Risk Regions</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-[#f2b154] tabular-nums">
            {highRiskSectorsCount}
            <span className="ml-1.5 text-xs font-normal text-[#768598]">of 4 sectors</span>
          </div>
          <div className="mt-1.5 text-xs text-[#768598] tabular-nums">
            {metrics.highRiskCellsCount} cells ≥ 68 CA risk index (0–99)
          </div>
        </div>

        <div className="p-5">
          <div className="text-xs text-[#9aa8b8]">Firefighting Resources</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-[#3ec481] tabular-nums">
            {availableUnitsCount}
            <span className="ml-1.5 text-xs font-normal text-[#768598]">available</span>
          </div>
          <div className="mt-1.5 text-xs text-[#768598] tabular-nums">
            {deployedUnitsCount} deployed · {units.length} total units
          </div>
        </div>
      </div>

      {/* Primary spatial anchor + trajectory & weather */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="cmd-panel rounded-sm p-5 lg:col-span-5">
          <div className="mb-4 flex items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-base font-semibold tracking-tight text-[#eef2f6]">
                Active Spatial Snapshot
              </h2>
              <p className="text-xs text-[#768598]">
                64 × 64 synthetic terrain · Procedural fuel, river &amp; WUI · Heuristic CA model
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('simulation')}
              className="inline-flex items-center gap-1 text-xs font-medium text-[#fb923c] transition-colors hover:text-[#fdba74] whitespace-nowrap shrink-0 cursor-pointer"
            >
              Open Grid
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
          <FireGridCanvas
            grid={grid}
            riskField={riskField}
            params={params}
            units={units}
            layer="fire"
            compact
            showRulers={false}
          />
          <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-[#9aa8b8]">
            <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#1b3d2b]" />Unburned</span>
            <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#dc4a38]" />Burning</span>
            <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#363937]" />Burned</span>
            <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#5e6b63]" />Firebreak</span>
            <span><span className="mr-1.5 inline-block h-2 w-2 bg-[#184454]" />Water</span>
          </div>
        </section>

        <section className="flex flex-col gap-6 lg:col-span-7">
          <div className="cmd-panel rounded-sm p-5">
            <div className="mb-3 flex items-center justify-between gap-2">
              <div>
                <h2 className="font-display text-base font-semibold tracking-tight text-[#eef2f6]">
                  Spread Trajectory
                </h2>
                <p className="text-xs text-[#768598]">Recorded from active simulation steps (1 step = 10 simulated min · 40.96 km² domain)</p>
              </div>
              <span className="font-mono text-xs text-[#9aa8b8] tabular-nums">
                Rate {metrics.spreadRateHaPerHr} ha/hr
              </span>
            </div>
            <SpreadTimeSeriesChart history={history} height={195} />
          </div>

          <div className="grid grid-cols-1 gap-6 sm:grid-cols-2">
            <div className="cmd-panel rounded-sm p-5">
              <div className="mb-3 flex items-center justify-between gap-2 text-xs">
                <span className="font-medium text-[#9aa8b8]">Active Wind Vector</span>
                <span className="text-[11px] text-[#768598]">Scenario-configured</span>
              </div>
              <WindCompassRose directionDeg={params.windDirectionDeg} speedKmh={params.windSpeedKmh} size={116} />
            </div>

            <div className="cmd-panel rounded-sm p-5">
              <div className="mb-3 flex items-center justify-between gap-2 text-xs">
                <span className="font-medium text-[#9aa8b8]">Environmental Baseline</span>
                <span className="text-[11px] text-[#768598]">Scenario inputs</span>
              </div>
              <div className="space-y-2 text-sm">
                <div className="flex items-center justify-between border-b border-[#1e2734] pb-1.5">
                  <span className="text-[#9aa8b8]">Relative Humidity</span>
                  <span className="font-mono font-medium text-[#eef2f6] tabular-nums">{params.humidityPct}%</span>
                </div>
                <div className="flex items-center justify-between border-b border-[#1e2734] pb-1.5">
                  <span className="text-[#9aa8b8]">Ambient Temperature</span>
                  <span className="font-mono font-medium text-[#eef2f6] tabular-nums">{params.temperatureC} °C</span>
                </div>
                <div className="flex items-center justify-between border-b border-[#1e2734] pb-1.5">
                  <span className="text-[#9aa8b8]">Vegetation Moisture</span>
                  <span className="font-mono font-medium text-[#eef2f6] tabular-nums">{params.vegetationMoisturePct}%</span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-[#9aa8b8]">Fuel Density</span>
                  <span className="font-mono font-medium text-[#eef2f6] tabular-nums">{params.vegetationDensity.toFixed(2)}×</span>
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Incidents overview table */}
      <section className="cmd-panel overflow-hidden rounded-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#222b38] px-5 py-4">
          <div>
            <h2 className="font-display text-base font-semibold tracking-tight text-[#eef2f6]">
              Wildfire Incident Overview
            </h2>
            <p className="text-xs text-[#768598]">
              Primary complex updates live from the simulation engine (geometric Water/Firebreak barrier protection est., not operational line containment) · Secondary records are illustrative watch items
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowNewForm((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-sm border border-[#323f52] bg-[#161c26] px-3 py-1.5 text-xs font-medium text-[#eef2f6] transition-colors hover:border-[#f97316]/60 hover:bg-[#1e2633] whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Plus className="h-3.5 w-3.5" />
            {showNewForm ? 'Cancel' : 'Log Incident'}
          </button>
        </div>

        {showNewForm && (
          <form onSubmit={handleSubmitIncident} className="border-b border-[#222b38] bg-[#0b0e13] px-5 py-4">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-4">
              <input
                type="text"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="Incident name (e.g., Pine Creek Spot)"
                className="rounded-sm border border-[#222b38] bg-[#10151c] px-3 py-2 text-xs text-[#eef2f6] placeholder-[#768598] focus:border-[#f97316] focus:outline-none"
              />
              <select
                value={newSector}
                onChange={(e) => setNewSector(e.target.value)}
                className="rounded-sm border border-[#222b38] bg-[#10151c] px-3 py-2 text-xs text-[#eef2f6] focus:border-[#f97316] focus:outline-none"
              >
                {sectors.map((s) => (
                  <option key={s.sector} value={s.sector}>
                    {s.sector}
                  </option>
                ))}
              </select>
              <select
                value={newSeverity}
                onChange={(e) => setNewSeverity(e.target.value as IncidentSeverity)}
                className="rounded-sm border border-[#222b38] bg-[#10151c] px-3 py-2 text-xs text-[#eef2f6] focus:border-[#f97316] focus:outline-none"
              >
                <option value="low">Low severity</option>
                <option value="moderate">Moderate severity</option>
                <option value="high">High severity</option>
                <option value="critical">Critical severity</option>
              </select>
              <button
                type="submit"
                disabled={submitting}
                className="rounded-sm bg-[#f97316] px-4 py-2 text-xs font-semibold text-[#090c10] transition-colors hover:bg-[#fb923c] disabled:opacity-50 cursor-pointer"
              >
                {submitting ? 'Saving...' : 'Save Incident'}
              </button>
            </div>
            <input
              type="text"
              value={newNotes}
              onChange={(e) => setNewNotes(e.target.value)}
              placeholder="Brief operational notes (optional)"
              className="mt-2.5 w-full rounded-sm border border-[#222b38] bg-[#10151c] px-3 py-2 text-xs text-[#eef2f6] placeholder-[#768598] focus:border-[#f97316] focus:outline-none"
            />
            {formError && <p className="mt-2 text-xs text-[#f87171]">{formError}</p>}
          </form>
        )}

        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-left text-xs">
            <thead>
              <tr className="border-b border-[#222b38] text-[#768598]">
                <th className="px-5 py-3 font-medium">Incident</th>
                <th className="px-4 py-3 font-medium">Sector</th>
                <th className="px-4 py-3 font-medium">Status</th>
                <th className="px-4 py-3 font-medium">Severity</th>
                <th className="px-4 py-3 text-right font-medium">Area (ha)</th>
                <th className="px-4 py-3 text-right font-medium">Perimeter / Cont.</th>
                <th className="px-4 py-3 font-medium">Data Origin</th>
                <th className="px-5 py-3 text-right font-medium">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1e2633]">
              {incidents.map((inc) => (
                <tr key={inc.id} className="hover:bg-[#161c26]">
                  <td className="px-5 py-3">
                    <div className="font-medium text-[#eef2f6]">{inc.name}</div>
                    <div className="font-mono text-[11px] text-[#768598]">{inc.id}</div>
                  </td>
                  <td className="px-4 py-3 text-[#9aa8b8]">{inc.sector}</td>
                  <td className="px-4 py-3 font-medium text-[#eef2f6] whitespace-nowrap">
                    {incidentStatusText(inc.status)}
                  </td>
                  <td className={`px-4 py-3 capitalize font-medium ${incidentSeverityColor(inc.severity)}`}>
                    {inc.severity}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-[#eef2f6] tabular-nums">{inc.areaHa}</td>
                  <td className="px-4 py-3 text-right font-mono text-[#eef2f6] tabular-nums">
                    {inc.containmentPct}%
                    {inc.dataOrigin === 'simulation_live' && (
                      <span className="ml-1 text-[10px] font-sans text-[#768598]">geom.</span>
                    )}
                  </td>
                  <td className="px-4 py-3 text-[#768598]">
                    {inc.dataOrigin === 'simulation_live' ? 'Live CA Simulation' : 'Illustrative Record'}
                  </td>
                  <td className="px-5 py-3 text-right">
                    {inc.status !== 'contained' ? (
                      <button
                        type="button"
                        onClick={() => onUpdateIncidentStatus(inc.id, 'contained')}
                        className="text-xs font-medium text-[#3ec481] hover:underline whitespace-nowrap cursor-pointer"
                      >
                        Mark Contained
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => onUpdateIncidentStatus(inc.id, 'monitoring')}
                        className="text-xs font-medium text-[#9aa8b8] hover:text-[#eef2f6] whitespace-nowrap cursor-pointer"
                      >
                        Monitor
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Bottom split: High-risk regions + Resource readiness */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="border border-[#222b38] bg-[#10151c] p-5">
          <div className="mb-4 flex items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-[#eef2f6]">High-Risk Sectors</h2>
              <p className="text-xs text-[#768598]">
                Simulation Ignition-Risk Index (0–99 CA heuristic; not calibrated ignition probability)
              </p>
            </div>
              <button
                type="button"
                onClick={() => onNavigate('predictive')}
                className="text-xs font-medium text-[#fb923c] transition-colors hover:text-[#fdba74] whitespace-nowrap cursor-pointer"
              >
                View Risk Map
              </button>
            </div>
            <div className="divide-y divide-[#1e2734]">
              {sectors.map((s) => (
                <div key={s.sector} className="flex items-center justify-between gap-4 py-3">
                  <div className="min-w-0">
                    <div className="text-sm font-medium text-[#eef2f6]">{s.sector}</div>
                    <div className="text-xs text-[#768598]">
                      {vegetationLabel(s.dominantFuel)} · {s.activeCells} burning · {s.highRiskCells} cells ≥ 68 CA idx
                    </div>
                  </div>
                  <div className="shrink-0 text-right">
                    <div className="font-mono text-sm font-semibold text-[#eef2f6] tabular-nums">
                      {s.meanRisk} <span className="text-[11px] font-normal text-[#768598]">/ 99 CA idx</span>
                    </div>
                    <div
                      className={`text-[11px] font-medium ${
                        s.exposureLabel === 'Critical'
                          ? 'text-[#f87171]'
                          : s.exposureLabel === 'Elevated'
                            ? 'text-[#f2b154]'
                            : 'text-[#3ec481]'
                      }`}
                    >
                      {s.exposureLabel}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="cmd-panel rounded-sm p-5">
            <div className="mb-4 flex items-center justify-between gap-2">
              <div>
                <h2 className="font-display text-base font-semibold tracking-tight text-[#eef2f6]">
                  Unit Availability Summary
                </h2>
                <p className="text-xs text-[#768598]">Quick deployment readiness across active sectors</p>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('resources')}
                className="text-xs font-medium text-[#fb923c] transition-colors hover:text-[#fdba74] whitespace-nowrap cursor-pointer"
              >
                Manage Units
              </button>
            </div>
            <div className="divide-y divide-[#1e2734]">
              {units.slice(0, 5).map((u) => (
                <div key={u.id} className="flex items-center justify-between gap-4 py-3">
                  <div>
                    <div className="text-sm font-medium text-[#eef2f6]">{u.callsign}</div>
                    <div className="text-xs text-[#768598] font-mono tabular-nums">
                      {unitTypeLabel(u.type)} · ({u.position.x}, {u.position.y})
                    </div>
                  </div>
                  <div className="text-right">
                    <div className={`text-xs font-medium capitalize ${unitStatusColor(u.status)}`}>
                      {u.status.replace('_', ' ')}
                    </div>
                    <div className="font-mono text-[11px] text-[#768598] tabular-nums">
                      {u.type === 'recon_drone' ? 'Recon (no tank)' : `${getUnitWaterPct(u)}% capacity`}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </section>
      </div>
    </div>
  );
}
