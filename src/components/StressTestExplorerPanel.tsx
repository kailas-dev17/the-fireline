import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Download,
  Play,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import { PRESET_META } from '../engine/gridInit';
import { firelineApi } from '../lib/api';
import { triggerTextDownload } from '../optimization/exportUtils';
import {
  serializeStressBatchToCsv,
  serializeStressBatchToJson,
} from '../stressTesting/exportUtils';
import type {
  StressScenarioCategory,
  StressScenarioRunRecord,
  StressTestBatchRecord,
} from '../stressTesting/types';

function fmtPValue(p: number | null | undefined): string {
  if (p === null || p === undefined || !Number.isFinite(p)) return 'N/A';
  if (p < 0.0001) return '<0.0001';
  return p.toFixed(4);
}

function fmtSigned(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return 'N/A';
  return `${v > 0 ? '+' : ''}${v.toFixed(digits)}`;
}

const SUITE_OPTIONS: Array<{ value: StressScenarioCategory | 'full_suite'; label: string }> = [
  { value: 'environmental', label: 'Environmental Stress (7)' },
  { value: 'ignition_pattern', label: 'Ignition & Patterns (7)' },
  { value: 'resource_fleet', label: 'Fleet Scarcity & Mix (6)' },
  { value: 'predictive_eval', label: 'Predictive Eval (3)' },
  { value: 'full_suite', label: 'Full F5 Suite (23)' },
];

export function StressTestExplorerPanel() {
  const [batches, setBatches] = useState<StressTestBatchRecord[]>([]);
  const [selectedBatchId, setSelectedBatchId] = useState<string | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [suiteType, setSuiteType] = useState<StressScenarioCategory | 'full_suite'>('environmental');
  const [pairCount, setPairCount] = useState(3);
  const [durationSteps, setDurationSteps] = useState(20);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      const res = await firelineApi.getStressTests();
      setBatches(res.batches);
      if (res.batches.length > 0 && !selectedBatchId) {
        setSelectedBatchId(res.batches[0].id);
        setSelectedRunId(res.batches[0].runs[0]?.id ?? null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load stress-test archive.');
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleRun() {
    setRunning(true);
    setError(null);
    try {
      const res = await firelineApi.runStressSuite({
        suiteType,
        pairCount,
        durationSteps,
      });
      setBatches(res.batches);
      setSelectedBatchId(res.batch.id);
      setSelectedRunId(res.batch.runs[0]?.id ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Stress suite execution failed.');
    } finally {
      setRunning(false);
    }
  }

  async function handleDelete(id: string) {
    try {
      const res = await firelineApi.deleteStressBatch(id);
      setBatches(res.batches);
      if (selectedBatchId === id) {
        const next = res.batches[0] ?? null;
        setSelectedBatchId(next?.id ?? null);
        setSelectedRunId(next?.runs[0]?.id ?? null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to delete batch.');
    }
  }

  const selectedBatch = batches.find((b) => b.id === selectedBatchId) ?? batches[0] ?? null;
  const selectedRun: StressScenarioRunRecord | null =
    selectedBatch?.runs.find((r) => r.id === selectedRunId) ?? selectedBatch?.runs[0] ?? null;

  return (
    <div className="space-y-5">
      {/* Launcher Ribbon */}
      <div className="flex flex-wrap items-end justify-between gap-4 border border-[#222b38] bg-[#10151c] p-4 text-xs">
        <div className="flex flex-wrap items-end gap-3">
          <div>
            <label className="block text-[11px] text-[#768598] mb-1">Stress Suite</label>
            <select
              value={suiteType}
              onChange={(e) => setSuiteType(e.target.value as StressScenarioCategory | 'full_suite')}
              className="border border-[#222b38] bg-[#07090c] px-2.5 py-1.5 text-xs text-[#eef2f6]"
            >
              {SUITE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-[11px] text-[#768598] mb-1">Paired Seeds (1–10)</label>
            <input
              type="number"
              min={1}
              max={10}
              value={pairCount}
              onChange={(e) => setPairCount(Math.max(1, Math.min(10, Number(e.target.value) || 1)))}
              className="w-20 border border-[#222b38] bg-[#07090c] px-2 py-1.5 font-mono text-xs text-[#eef2f6]"
            />
          </div>
          <div>
            <label className="block text-[11px] text-[#768598] mb-1">Duration (steps)</label>
            <input
              type="number"
              min={5}
              max={40}
              value={durationSteps}
              onChange={(e) => setDurationSteps(Math.max(5, Math.min(40, Number(e.target.value) || 20)))}
              className="w-24 border border-[#222b38] bg-[#07090c] px-2 py-1.5 font-mono text-xs text-[#eef2f6]"
            />
          </div>
          <button
            type="button"
            disabled={running}
            onClick={() => void handleRun()}
            className="inline-flex items-center gap-1.5 bg-[#28a366] px-3.5 py-1.5 font-medium text-[#06110b] hover:bg-[#3ec481] disabled:opacity-50 cursor-pointer"
          >
            <Play className="h-3.5 w-3.5" />
            {running ? 'Running Stress Suite...' : 'Run Stress Suite'}
          </button>
        </div>

        <span className="text-[10px] font-mono text-[#f2b154]">
          Synthetic stress evaluation · Not real-world wildfire validation
        </span>
      </div>

      {error && (
        <div className="border border-[#7f2b22] bg-[#1e100f] px-4 py-2.5 text-xs text-[#f87171]">
          {error}
        </div>
      )}

      {loading ? (
        <div className="border border-[#222b38] bg-[#10151c] p-6 text-xs text-[#768598]">
          Loading persisted stress-test batches...
        </div>
      ) : batches.length === 0 ? (
        <div className="border border-[#222b38] bg-[#10151c] p-6 text-xs text-[#9aa8b8]">
          No stress-test batches saved yet. Choose a suite above and click <strong className="text-[#eef2f6]">Run Stress Suite</strong> to generate reproducible robustness results.
        </div>
      ) : (
        <div className="grid gap-5 lg:grid-cols-12">
          {/* Batch Archive List */}
          <aside className="border border-[#222b38] bg-[#10151c] lg:col-span-4">
            <div className="border-b border-[#222b38] px-4 py-3 text-xs font-semibold text-[#eef2f6]">
              Saved Stress Batches ({batches.length})
            </div>
            <div className="divide-y divide-[#1e2633] max-h-[520px] overflow-auto">
              {batches.map((b) => {
                const active = b.id === selectedBatch?.id;
                return (
                  <div
                    key={b.id}
                    onClick={() => {
                      setSelectedBatchId(b.id);
                      setSelectedRunId(b.runs[0]?.id ?? null);
                    }}
                    className={`p-3.5 text-xs cursor-pointer transition-colors ${
                      active ? 'bg-[#16221c]' : 'hover:bg-[#161c26]'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="font-medium text-[#eef2f6]">{b.name}</div>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void handleDelete(b.id);
                        }}
                        className="text-[#768598] hover:text-[#f87171] cursor-pointer"
                        title="Delete batch"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <div className="mt-1 font-mono text-[10px] text-[#768598] tabular-nums">
                      {b.totalScenarios} scenarios · {b.warningCount} warnings · {b.runtimeMs} ms
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] text-[#768598]">
                      {new Date(b.createdAt).toLocaleString()}
                    </div>
                  </div>
                );
              })}
            </div>
          </aside>

          {/* Selected Batch Details */}
          {selectedBatch && (
            <section className="space-y-4 lg:col-span-8">
              <div className="flex flex-wrap items-center justify-between gap-3 border border-[#222b38] bg-[#10151c] p-4">
                <div>
                  <h3 className="text-sm font-semibold text-[#eef2f6]">{selectedBatch.name}</h3>
                  <p className="mt-0.5 text-[11px] text-[#768598]">
                    {selectedBatch.multipleComparisonsCaveat}
                  </p>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() =>
                      triggerTextDownload(
                        `${selectedBatch.id}.csv`,
                        serializeStressBatchToCsv(selectedBatch),
                        'text/csv;charset=utf-8'
                      )
                    }
                    className="inline-flex items-center gap-1 border border-[#222b38] bg-[#07090c] px-2.5 py-1.5 text-[11px] text-[#eef2f6] hover:border-[#28a366] cursor-pointer"
                  >
                    <Download className="h-3 w-3" /> CSV
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      triggerTextDownload(
                        `${selectedBatch.id}.json`,
                        serializeStressBatchToJson(selectedBatch),
                        'application/json'
                      )
                    }
                    className="inline-flex items-center gap-1 border border-[#222b38] bg-[#07090c] px-2.5 py-1.5 text-[11px] text-[#eef2f6] hover:border-[#28a366] cursor-pointer"
                  >
                    <Download className="h-3 w-3" /> JSON
                  </button>
                </div>
              </div>

              {/* Scenario Summary Table */}
              <div className="border border-[#222b38] bg-[#10151c] overflow-x-auto">
                <table className="w-full min-w-[720px] text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#222b38] text-[11px] text-[#768598]">
                      <th className="px-3.5 py-2.5 font-medium">Scenario</th>
                      <th className="px-3 py-2.5 font-medium">Fleet</th>
                      <th className="px-3 py-2.5 font-medium text-right">Cont. (B/O)</th>
                      <th className="px-3 py-2.5 font-medium text-right">Burn Med Δ</th>
                      <th className="px-3 py-2.5 font-medium text-right">Wilcoxon p</th>
                      <th className="px-3 py-2.5 font-medium text-right">Pred F1</th>
                      <th className="px-3.5 py-2.5 font-medium text-right">Warnings</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1e2633] font-mono tabular-nums">
                    {selectedBatch.runs.map((r) => {
                      const burnM = r.metricSummaries.find((m) => m.key === 'totalBurnedAreaHa');
                      const isSel = r.id === selectedRun?.id;
                      const diff = burnM?.medianDiff ?? null;
                      return (
                        <tr
                          key={r.id}
                          onClick={() => setSelectedRunId(r.id)}
                          className={`cursor-pointer ${isSel ? 'bg-[#16221c]' : 'hover:bg-[#161c26]'}`}
                        >
                          <td className="px-3.5 py-2 font-sans text-[#eef2f6]">
                            <div>{r.scenarioName}</div>
                            <div className="font-mono text-[10px] text-[#768598]">
                              {PRESET_META[r.presetId].name} · {r.completedPairs}p · {r.ignitionConfig.totalIgnitionPoints} ign
                            </div>
                          </td>
                          <td className="px-3 py-2 font-sans text-[#9aa8b8]">
                            {r.fleetSummary.suppressionUnits}u / {r.fleetSummary.totalWaterCapacity}w
                          </td>
                          <td className="px-3 py-2 text-right text-[#eef2f6]">
                            {r.containmentContingency.baselineContainedCount}/{r.containmentContingency.optimizedContainedCount}
                          </td>
                          <td
                            className={`px-3 py-2 text-right ${
                              diff !== null && diff > 0
                                ? 'text-[#3ec481]'
                                : diff !== null && diff < 0
                                  ? 'text-[#f87171]'
                                  : 'text-[#9aa8b8]'
                            }`}
                          >
                            {fmtSigned(diff, 1)} ha
                          </td>
                          <td className="px-3 py-2 text-right text-[#9aa8b8]">
                            {fmtPValue(burnM?.wilcoxonTest.pValue)}
                          </td>
                          <td className="px-3 py-2 text-right text-[#7dd3fc]">
                            {r.predictiveEval?.f1 !== null && r.predictiveEval?.f1 !== undefined
                              ? r.predictiveEval.f1.toFixed(2)
                              : 'N/A'}
                          </td>
                          <td className="px-3.5 py-2 text-right">
                            <span
                              className={
                                r.warnings.some((w) => w.severity === 'critical')
                                  ? 'text-[#f87171]'
                                  : r.warnings.some((w) => w.severity === 'warning')
                                    ? 'text-[#f2b154]'
                                    : 'text-[#3ec481]'
                              }
                            >
                              {r.warnings.length}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Selected Run Inspector: Warnings & Predictive Confusion Matrix */}
              {selectedRun && (
                <div className="grid gap-4 md:grid-cols-2">
                  <div className="border border-[#222b38] bg-[#10151c] p-4 space-y-2 text-xs">
                    <div className="flex items-center gap-2 font-semibold text-[#eef2f6]">
                      <AlertTriangle className="h-4 w-4 text-[#f2b154]" />
                      Failure &amp; Robustness Warnings ({selectedRun.warnings.length})
                    </div>
                    {selectedRun.warnings.length === 0 ? (
                      <div className="text-[#3ec481]">No failure conditions detected for this scenario.</div>
                    ) : (
                      <ul className="space-y-1.5">
                        {selectedRun.warnings.map((w, i) => (
                          <li
                            key={`${w.code}-${i}`}
                            className={`border px-2.5 py-1.5 text-[11px] ${
                              w.severity === 'critical'
                                ? 'border-[#7f2b22] bg-[#1d1110] text-[#f87171]'
                                : w.severity === 'warning'
                                  ? 'border-[#5a4319] bg-[#1d170c] text-[#f2b154]'
                                  : 'border-[#222b38] bg-[#07090c] text-[#9aa8b8]'
                            }`}
                          >
                            <div className="font-mono text-[10px] uppercase">{w.code}</div>
                            <div>{w.message}</div>
                          </li>
                        ))}
                      </ul>
                    )}
                    <div className="pt-1 font-mono text-[10px] text-[#768598]">
                      Origin: {selectedRun.datasetProvenance.origin} · Seeds: {selectedRun.derivedSeeds.join(', ')}
                    </div>
                  </div>

                  <div className="border border-[#222b38] bg-[#10151c] p-4 space-y-2 text-xs">
                    <div className="flex items-center gap-2 font-semibold text-[#eef2f6]">
                      <ShieldAlert className="h-4 w-4 text-[#7dd3fc]" />
                      Predictive Eval vs Synthetic Spread
                    </div>
                    {selectedRun.predictiveEval ? (
                      <>
                        <div className="grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums">
                          <div className="border border-[#222b38] bg-[#07090c] p-2">
                            TP (High→Burn): <strong className="text-[#3ec481]">{selectedRun.predictiveEval.tp}</strong>
                          </div>
                          <div className="border border-[#222b38] bg-[#07090c] p-2">
                            FP (High→Safe): <strong className="text-[#f2b154]">{selectedRun.predictiveEval.fp}</strong>
                          </div>
                          <div className="border border-[#222b38] bg-[#07090c] p-2">
                            FN (Missed): <strong className="text-[#f87171]">{selectedRun.predictiveEval.fn}</strong>
                          </div>
                          <div className="border border-[#222b38] bg-[#07090c] p-2">
                            TN (Low→Safe): <strong className="text-[#9aa8b8]">{selectedRun.predictiveEval.tn}</strong>
                          </div>
                        </div>
                        <div className="flex flex-wrap gap-3 font-mono text-[11px] text-[#9aa8b8] tabular-nums">
                          <span>Prec: {selectedRun.predictiveEval.precision ?? 'N/A'}</span>
                          <span>Rec: {selectedRun.predictiveEval.recall ?? 'N/A'}</span>
                          <span>F1: {selectedRun.predictiveEval.f1 ?? 'N/A'}</span>
                          <span>Spec: {selectedRun.predictiveEval.specificity ?? 'N/A'}</span>
                        </div>
                        <p className="text-[10px] text-[#768598]">
                          Horizon: T+{selectedRun.predictiveEval.horizonMinutes}m · {selectedRun.predictiveEval.uncalibratedScoreWarning}
                        </p>
                      </>
                    ) : (
                      <div className="text-[#768598]">Predictive evaluation not available.</div>
                    )}
                  </div>
                </div>
              )}
            </section>
          )}
        </div>
      )}
    </div>
  );
}
