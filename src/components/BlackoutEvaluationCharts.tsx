import { useState } from 'react';
import type {
  B5BaselineId,
  B5BaselineTargetComparison,
  B5ReliabilityDiagramSeries,
  B5RobustnessExperimentResult,
  B5SensitivitySweepResult,
  B5UncertaintyErrorCorrelation,
} from '../blackout/b5Types';

const BASELINE_STYLE: Record<
  B5BaselineId,
  { label: string; stroke: string; fill: string; dash?: string }
> = {
  persistence: {
    label: 'Persistence',
    stroke: '#8a9ba8',
    fill: '#5b6c7d',
    dash: '4 3',
  },
  physics_only: {
    label: 'Physics-Only',
    stroke: '#e59834',
    fill: '#e59834',
  },
  full_b4: {
    label: 'Full Stage B4',
    stroke: '#3ec481',
    fill: '#3ec481',
  },
};

// =========================================================================
// 1. Baseline Metric Grouped Bar Chart (30m & 60m Newly Affected)
// =========================================================================

export function BaselineMetricComparisonChart({
  comparisons,
  metricGroup,
}: {
  comparisons: readonly B5BaselineTargetComparison[];
  metricGroup: 'probabilistic' | 'classification';
}) {
  const new30 = comparisons.find((c) => c.target === 'new_affected_30m');
  const new60 = comparisons.find((c) => c.target === 'new_affected_60m');
  if (!new30 || !new60) return null;

  const panels =
    metricGroup === 'probabilistic'
      ? [
          {
            title: 'Brier Score (lower is better)',
            extract: (tc: B5BaselineTargetComparison, id: B5BaselineId) =>
              tc.baselineMetrics[id].overall.brierScore,
            lowerIsBetter: true,
          },
          {
            title: 'Log Loss (lower is better)',
            extract: (tc: B5BaselineTargetComparison, id: B5BaselineId) =>
              tc.baselineMetrics[id].overall.logLoss,
            lowerIsBetter: true,
          },
        ]
      : [
          {
            title: 'F1 Score (higher is better)',
            extract: (tc: B5BaselineTargetComparison, id: B5BaselineId) =>
              tc.baselineMetrics[id].overall.f1Score,
            lowerIsBetter: false,
          },
          {
            title: 'IoU / CSI (higher is better)',
            extract: (tc: B5BaselineTargetComparison, id: B5BaselineId) =>
              tc.baselineMetrics[id].overall.iou,
            lowerIsBetter: false,
          },
        ];

  const baselineIds: B5BaselineId[] = ['persistence', 'physics_only', 'full_b4'];
  const horizons: Array<{ label: string; tc: B5BaselineTargetComparison }> = [
    { label: '30m Horizon', tc: new30 },
    { label: '60m Horizon', tc: new60 },
  ];

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      {panels.map((panel) => {
        const allVals = horizons.flatMap((h) =>
          baselineIds.map((id) => panel.extract(h.tc, id))
        );
        const maxVal = Math.max(0.05, ...allVals) * 1.18;
        const width = 460;
        const height = 210;
        const pad = { top: 20, right: 16, bottom: 32, left: 48 };
        const plotW = width - pad.left - pad.right;
        const plotH = height - pad.top - pad.bottom;
        const groupW = plotW / horizons.length;
        const barW = 30;
        const barGap = 10;

        return (
          <div key={panel.title} className="cmd-panel rounded-sm p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h4 className="text-xs font-semibold tracking-wide text-[#eef2f6]">{panel.title}</h4>
              <div className="flex items-center gap-3 text-[11px] text-[#9aa8b8]">
                {baselineIds.map((id) => (
                  <span key={id} className="inline-flex items-center gap-1.5">
                    <span
                      className="inline-block h-2 w-2 rounded-[1px]"
                      style={{ backgroundColor: BASELINE_STYLE[id].fill }}
                    />
                    {BASELINE_STYLE[id].label}
                  </span>
                ))}
              </div>
            </div>

            <svg
              viewBox={`0 0 ${width} ${height}`}
              className="w-full select-none"
              role="img"
              aria-label={panel.title}
            >
              {[0, 0.25, 0.5, 0.75, 1].map((frac, i) => {
                const v = maxVal * frac;
                const y = pad.top + plotH - frac * plotH;
                return (
                  <g key={i}>
                    <line
                      x1={pad.left}
                      y1={y}
                      x2={width - pad.right}
                      y2={y}
                      stroke="#1e2734"
                      strokeWidth="1"
                    />
                    <text
                      x={pad.left - 8}
                      y={y + 3.5}
                      textAnchor="end"
                      className="fill-[#768598] font-mono text-[10px]"
                    >
                      {v.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {horizons.map((h, hIdx) => {
                const groupCenter = pad.left + groupW * (hIdx + 0.5);
                const startX =
                  groupCenter - ((baselineIds.length * barW + (baselineIds.length - 1) * barGap) / 2);

                return (
                  <g key={h.label}>
                    {baselineIds.map((id, bIdx) => {
                      const val = panel.extract(h.tc, id);
                      const barH = Math.max(2, (val / maxVal) * plotH);
                      const x = startX + bIdx * (barW + barGap);
                      const y = pad.top + plotH - barH;
                      return (
                        <g key={id}>
                          <rect
                            x={x}
                            y={y}
                            width={barW}
                            height={barH}
                            rx="2"
                            fill={BASELINE_STYLE[id].fill}
                            fillOpacity={id === 'full_b4' ? 0.94 : 0.78}
                          />
                          <text
                            x={x + barW / 2}
                            y={y - 5}
                            textAnchor="middle"
                            className="fill-[#c9d4e0] font-mono text-[9.5px]"
                          >
                            {val.toFixed(3)}
                          </text>
                        </g>
                      );
                    })}
                    <text
                      x={groupCenter}
                      y={height - 10}
                      textAnchor="middle"
                      className="fill-[#9aa8b8] text-[11px] font-medium"
                    >
                      {h.label}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        );
      })}
    </div>
  );
}

// =========================================================================
// 2. Multi-Baseline Reliability Diagram Chart
// =========================================================================

export function ReliabilityDiagramChart({
  diagrams,
  title,
}: {
  diagrams: readonly B5ReliabilityDiagramSeries[];
  title: string;
}) {
  const [selectedBin, setSelectedBin] = useState<number | null>(null);
  const width = 520;
  const height = 270;
  const pad = { top: 20, right: 24, bottom: 38, left: 50 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xOf = (v: number) => pad.left + Math.max(0, Math.min(1, v)) * plotW;
  const yOf = (v: number) => pad.top + plotH - Math.max(0, Math.min(1, v)) * plotH;

  const fullB4 = diagrams.find((d) => d.baselineId === 'full_b4');
  const activeBin =
    selectedBin !== null
      ? fullB4?.bins.find((b) => b.binIndex === selectedBin) ?? null
      : null;

  return (
    <div className="cmd-panel rounded-sm p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-xs font-semibold tracking-wide text-[#eef2f6]">{title}</h4>
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#9aa8b8]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3 border-t border-dashed border-[#768598]" />
            Perfect (y = x)
          </span>
          {diagrams.map((d) => (
            <span key={d.baselineId} className="inline-flex items-center gap-1.5">
              <span
                className="inline-block h-0.5 w-3"
                style={{ backgroundColor: BASELINE_STYLE[d.baselineId].stroke }}
              />
              {BASELINE_STYLE[d.baselineId].label}
            </span>
          ))}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full select-none"
        role="img"
        aria-label={title}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
          const x = xOf(tick);
          const y = yOf(tick);
          return (
            <g key={tick}>
              <line
                x1={pad.left}
                y1={y}
                x2={width - pad.right}
                y2={y}
                stroke="#1e2734"
                strokeWidth="1"
              />
              <line
                x1={x}
                y1={pad.top}
                x2={x}
                y2={pad.top + plotH}
                stroke="#1e2734"
                strokeWidth="1"
              />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                className="fill-[#768598] font-mono text-[10px]"
              >
                {tick.toFixed(2)}
              </text>
              <text
                x={x}
                y={pad.top + plotH + 16}
                textAnchor="middle"
                className="fill-[#768598] font-mono text-[10px]"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* Perfect calibration diagonal */}
        <line
          x1={xOf(0)}
          y1={yOf(0)}
          x2={xOf(1)}
          y2={yOf(1)}
          stroke="#4b5b70"
          strokeWidth="1.2"
          strokeDasharray="4 4"
        />

        {diagrams.map((series) => {
          const nonEmpty = series.bins.filter((b) => b.count > 0);
          if (nonEmpty.length === 0) return null;
          const style = BASELINE_STYLE[series.baselineId];
          const pathD = nonEmpty
            .map((b, i) => `${i === 0 ? 'M' : 'L'} ${xOf(b.meanPredicted).toFixed(1)} ${yOf(b.empiricalRate).toFixed(1)}`)
            .join(' ');
          return (
            <g key={series.baselineId}>
              <path
                d={pathD}
                fill="none"
                stroke={style.stroke}
                strokeWidth={series.baselineId === 'full_b4' ? 2.2 : 1.6}
                strokeDasharray={style.dash}
              />
              {nonEmpty.map((b) => (
                <circle
                  key={b.binIndex}
                  cx={xOf(b.meanPredicted)}
                  cy={yOf(b.empiricalRate)}
                  r={series.baselineId === 'full_b4' ? 4 : 3}
                  fill={style.stroke}
                  stroke="#07090c"
                  strokeWidth="1"
                  className="cursor-pointer"
                  onMouseEnter={() => {
                    if (series.baselineId === 'full_b4') setSelectedBin(b.binIndex);
                  }}
                  onMouseLeave={() => setSelectedBin(null)}
                />
              ))}
            </g>
          );
        })}

        <text
          x={pad.left + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          className="fill-[#9aa8b8] text-[10.5px]"
        >
          Mean Predicted Probability
        </text>
        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
          className="fill-[#9aa8b8] text-[10.5px]"
        >
          Observed Empirical Rate
        </text>
      </svg>

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-[#1e2734] pt-2 font-mono text-[11px] tabular-nums text-[#9aa8b8]">
        {activeBin ? (
          <span>
            Full B4 Bin [{activeBin.lower.toFixed(1)}, {activeBin.upper.toFixed(1)}] · n={activeBin.count} · Pred={activeBin.meanPredicted.toFixed(4)} · Obs={activeBin.empiricalRate.toFixed(4)} · Gap={activeBin.absGap.toFixed(4)}
          </span>
        ) : (
          <span>Hover any Full Stage B4 calibration point to inspect bin predicted vs. observed frequency.</span>
        )}
      </div>
    </div>
  );
}

// =========================================================================
// 3. Robustness Degradation Horizontal Chart (ΔBrier 60m & ΔF1 60m)
// =========================================================================

export function RobustnessDegradationChart({
  results,
  metric,
}: {
  results: readonly B5RobustnessExperimentResult[];
  metric: 'brier60' | 'f1_60';
}) {
  const calResults = results.filter(
    (r) =>
      r.config.targetScenario === 'CAL01' &&
      r.status !== 'failed' &&
      r.cal01TargetDegradation.new_affected_60m?.metricDelta
  );
  if (calResults.length === 0) return null;

  const values = calResults.map((r) => {
    const d = r.cal01TargetDegradation.new_affected_60m!.metricDelta!;
    return metric === 'brier60' ? d.brierDelta : d.f1Delta;
  });
  const maxAbs = Math.max(metric === 'brier60' ? 0.01 : 0.07, ...values.map((v) => Math.abs(v))) * 1.15;

  return (
    <div className="cmd-panel rounded-sm p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h4 className="text-xs font-semibold tracking-wide text-[#eef2f6]">
          {metric === 'brier60'
            ? 'CAL01 60m Brier Score Degradation (ΔBrier, positive = worse)'
            : 'CAL01 60m F1 Score Degradation (ΔF1, negative = worse)'}
        </h4>
        <span className="font-mono text-[11px] text-[#768598]">
          Relative to unperturbed CAL01
        </span>
      </div>

      <div className="space-y-2.5">
        {calResults.map((r, i) => {
          const v = values[i];
          const pct = Math.min(100, (Math.abs(v) / maxAbs) * 100);
          const isDegraded = metric === 'brier60' ? v > 0.0001 : v < -0.0001;
          const barColor = isDegraded
            ? Math.abs(v) > maxAbs * 0.55
              ? '#f87171'
              : '#e59834'
            : '#3ec481';

          return (
            <div key={r.config.experimentId} className="grid grid-cols-[minmax(160px,220px)_1fr_76px] items-center gap-3 text-xs">
              <div className="truncate text-[#c9d4e0]" title={r.config.label}>
                {r.config.label}
              </div>
              <div className="h-3 w-full overflow-hidden rounded-[2px] bg-[#161c26]">
                <div
                  className="h-full rounded-[2px] transition-all duration-300"
                  style={{
                    width: `${Math.max(1.5, pct)}%`,
                    backgroundColor: barColor,
                  }}
                />
              </div>
              <div className="text-right font-mono text-[11px] tabular-nums text-[#eef2f6]">
                {v >= 0 ? `+${v.toFixed(4)}` : v.toFixed(4)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// =========================================================================
// 4. Uncertainty Quartile vs. Prediction Error Chart
// =========================================================================

export function UncertaintyQuartileChart({
  analysis,
}: {
  analysis: B5UncertaintyErrorCorrelation;
}) {
  const width = 500;
  const height = 225;
  const pad = { top: 20, right: 20, bottom: 34, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxErr = Math.max(
    0.15,
    ...analysis.quartiles.map((q) => Math.max(q.meanAbsError ?? 0, q.brierScore ?? 0))
  ) * 1.18;

  const groupW = plotW / Math.max(1, analysis.quartiles.length);
  const barW = 28;
  const labels = ['Q1 (Lowest)', 'Q2 (Low-Mid)', 'Q3 (Mid-High)', 'Q4 (Highest)'];

  return (
    <div className="cmd-panel rounded-sm p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-xs font-semibold tracking-wide text-[#eef2f6]">
          Error Progression Across Uncertainty Quartiles
        </h4>
        <div className="flex items-center gap-4 text-[11px] text-[#9aa8b8]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-[1px] bg-[#e59834]" />
            Mean Abs Error
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-[1px] bg-[#3ec481]" />
            Brier Score
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full select-none"
        role="img"
        aria-label="Prediction error across uncertainty quartiles"
      >
        {[0, 0.25, 0.5, 0.75, 1].map((frac, idx) => {
          const y = pad.top + plotH - frac * plotH;
          return (
            <g key={idx}>
              <line
                x1={pad.left}
                y1={y}
                x2={width - pad.right}
                y2={y}
                stroke="#1e2734"
                strokeWidth="1"
              />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                className="fill-[#768598] font-mono text-[10px]"
              >
                {(maxErr * frac).toFixed(2)}
              </text>
            </g>
          );
        })}

        {analysis.quartiles.map((q, i) => {
          const cx = pad.left + groupW * (i + 0.5);
          const mae = q.meanAbsError ?? 0;
          const brier = q.brierScore ?? 0;
          const hMae = Math.max(2, (mae / maxErr) * plotH);
          const hBrier = Math.max(2, (brier / maxErr) * plotH);

          return (
            <g key={q.sliceName}>
              <rect
                x={cx - barW - 3}
                y={pad.top + plotH - hMae}
                width={barW}
                height={hMae}
                rx="2"
                fill="#e59834"
                fillOpacity="0.9"
              />
              <text
                x={cx - barW / 2 - 3}
                y={pad.top + plotH - hMae - 5}
                textAnchor="middle"
                className="fill-[#f2b154] font-mono text-[9.5px]"
              >
                {mae.toFixed(3)}
              </text>

              <rect
                x={cx + 3}
                y={pad.top + plotH - hBrier}
                width={barW}
                height={hBrier}
                rx="2"
                fill="#3ec481"
                fillOpacity="0.88"
              />
              <text
                x={cx + barW / 2 + 3}
                y={pad.top + plotH - hBrier - 5}
                textAnchor="middle"
                className="fill-[#3ec481] font-mono text-[9.5px]"
              >
                {brier.toFixed(3)}
              </text>

              <text
                x={cx}
                y={height - 10}
                textAnchor="middle"
                className="fill-[#9aa8b8] text-[10.5px]"
              >
                {labels[i] ?? q.sliceName}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// =========================================================================
// 5. Environmental Sensitivity Dual-Track Chart (Physical vs Calibrated)
// =========================================================================

export function EnvironmentalSensitivityChart({
  sweep,
}: {
  sweep: B5SensitivitySweepResult;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const pts = sweep.points;
  if (pts.length === 0) return null;

  const width = 560;
  const height = 240;
  const pad = { top: 22, right: 24, bottom: 38, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const physVals = pts.map((p) => p.physicsExpectedNew60mCells ?? 0);
  const calVals = pts.map((p) => p.expectedNewlyAffected60mCells);
  const maxVal = Math.max(50, ...physVals, ...calVals) * 1.15;

  const xOf = (i: number) =>
    pts.length === 1 ? pad.left + plotW / 2 : pad.left + (i / (pts.length - 1)) * plotW;
  const yOf = (v: number) => pad.top + plotH - (v / maxVal) * plotH;

  const physPath = pts
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xOf(i).toFixed(1)} ${yOf(p.physicsExpectedNew60mCells ?? 0).toFixed(1)}`)
    .join(' ');
  const calPath = pts
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xOf(i).toFixed(1)} ${yOf(p.expectedNewlyAffected60mCells).toFixed(1)}`)
    .join(' ');

  const active = hoverIdx !== null ? pts[hoverIdx] : pts[Math.floor(pts.length / 2)];

  return (
    <div className="cmd-panel rounded-sm p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-xs font-semibold tracking-wide text-[#eef2f6]">
          Physical Propagation Response vs. Calibrated 60m Forecast Expectation
        </h4>
        <div className="flex flex-wrap items-center gap-4 text-[11px] text-[#9aa8b8]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3 border-t-2 border-dashed border-[#e59834]" />
            Physical Spread Prior (cells)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3 bg-[#3ec481]" />
            Calibrated B4 Expected (cells)
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full select-none"
        role="img"
        aria-label={`Environmental sensitivity curve for ${sweep.label}`}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((frac, i) => {
          const y = pad.top + plotH - frac * plotH;
          return (
            <g key={i}>
              <line
                x1={pad.left}
                y1={y}
                x2={width - pad.right}
                y2={y}
                stroke="#1e2734"
                strokeWidth="1"
              />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                className="fill-[#768598] font-mono text-[10px]"
              >
                {Math.round(maxVal * frac)}
              </text>
            </g>
          );
        })}

        <path
          d={physPath}
          fill="none"
          stroke="#e59834"
          strokeWidth="2"
          strokeDasharray="5 3"
        />
        <path d={calPath} fill="none" stroke="#3ec481" strokeWidth="2.2" />

        {pts.map((p, i) => {
          const x = xOf(i);
          const yPhys = yOf(p.physicsExpectedNew60mCells ?? 0);
          const yCal = yOf(p.expectedNewlyAffected60mCells);
          return (
            <g
              key={p.label}
              className="cursor-pointer"
              onMouseEnter={() => setHoverIdx(i)}
              onMouseLeave={() => setHoverIdx(null)}
            >
              <line
                x1={x}
                y1={pad.top}
                x2={x}
                y2={pad.top + plotH}
                stroke={hoverIdx === i ? '#323f52' : 'transparent'}
                strokeWidth="1"
              />
              <circle cx={x} cy={yPhys} r="3.5" fill="#e59834" stroke="#07090c" strokeWidth="1" />
              <circle cx={x} cy={yCal} r="4" fill="#3ec481" stroke="#07090c" strokeWidth="1" />
              <text
                x={x}
                y={pad.top + plotH + 17}
                textAnchor="middle"
                className="fill-[#9aa8b8] font-mono text-[9.5px]"
              >
                {String(p.factorValue)}
              </text>
            </g>
          );
        })}

        <text
          x={14}
          y={pad.top + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${pad.top + plotH / 2})`}
          className="fill-[#9aa8b8] text-[10px]"
        >
          Expected 60m New Cells
        </text>
      </svg>

      {active && (
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-[#1e2734] pt-2 font-mono text-[11px] tabular-nums text-[#c9d4e0]">
          <span>
            Point: {active.label} · Physics 60m: {(active.physicsExpectedNew60mCells ?? 0).toFixed(1)} cells · Calibrated 60m: {active.expectedNewlyAffected60mCells.toFixed(1)} cells · Mean Unc60: {active.meanUncertainty60m.toFixed(4)}
          </span>
          <span className="text-[#9aa8b8]">
            {active.cal01New60Brier !== null
              ? `CAL01 60m Brier: ${active.cal01New60Brier.toFixed(4)} · F1: ${(active.cal01New60F1 ?? 0).toFixed(4)}`
              : 'CAL01 Accuracy: null (blind scenario isolated)'}
          </span>
        </div>
      )}
    </div>
  );
}
