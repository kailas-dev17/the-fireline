import { useState } from 'react';
import type { StrategyRunResult } from '../optimization/types';

interface DualSeriesChartProps {
  baseline: StrategyRunResult;
  optimized: StrategyRunResult;
  metric: 'burnedArea' | 'waterConsumed';
  height?: number;
}

export function DualSeriesComparisonChart({
  baseline,
  optimized,
  metric,
  height = 220,
}: DualSeriesChartProps) {
  const [hoverTick, setHoverTick] = useState<number | null>(null);
  const width = 560;
  const pad = { top: 20, right: 20, bottom: 32, left: 50 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const getValue = (pt: StrategyRunResult['timeSeries'][number]) =>
    metric === 'burnedArea' ? pt.totalAffectedHa : pt.cumulativeWaterConsumed;

  const bSeries = baseline.timeSeries;
  const oSeries = optimized.timeSeries;
  const maxTick = Math.max(
    1,
    bSeries[bSeries.length - 1]?.tick ?? 1,
    oSeries[oSeries.length - 1]?.tick ?? 1
  );
  const maxVal =
    Math.max(
      metric === 'burnedArea' ? 10 : 40,
      ...bSeries.map(getValue),
      ...oSeries.map(getValue)
    ) * 1.12;

  const xOf = (tick: number) => pad.left + (tick / maxTick) * plotW;
  const yOf = (val: number) => pad.top + plotH - (val / maxVal) * plotH;

  const buildPath = (series: StrategyRunResult['timeSeries']) =>
    series
      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xOf(pt.tick).toFixed(1)} ${yOf(getValue(pt)).toFixed(1)}`)
      .join(' ');

  const bPath = buildPath(bSeries);
  const oPath = buildPath(oSeries);
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(maxVal * f));

  const targetTick = hoverTick ?? maxTick;
  const findNearest = (series: StrategyRunResult['timeSeries'], tick: number) => {
    if (series.length === 0) return null;
    let best = series[0];
    let bestD = Math.abs(best.tick - tick);
    for (const pt of series) {
      const d = Math.abs(pt.tick - tick);
      if (d < bestD) {
        best = pt;
        bestD = d;
      }
    }
    return best;
  };

  const bPt = findNearest(bSeries, targetTick);
  const oPt = findNearest(oSeries, targetTick);
  const unit = metric === 'burnedArea' ? 'ha' : 'units';

  return (
    <div className="w-full">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[#98aba0]">
        <div className="flex items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3 bg-[#e59834]" />
            Baseline (Nearest)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3 bg-[#42b87e]" />
            Optimised (Hungarian)
          </span>
        </div>
        <div className="font-mono text-[11px] tabular-nums text-[#e6ece8]">
          T+{(targetTick * 10)}m · B: {bPt ? getValue(bPt) : '—'} {unit} · O:{' '}
          {oPt ? getValue(oPt) : '—'} {unit}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full select-none"
        role="img"
        aria-label={
          metric === 'burnedArea'
            ? 'Burned area comparison over time between baseline and optimised strategies'
            : 'Water consumption comparison over time between baseline and optimised strategies'
        }
        onMouseLeave={() => setHoverTick(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * width;
          const rawTick = ((relX - pad.left) / plotW) * maxTick;
          setHoverTick(Math.max(0, Math.min(maxTick, Math.round(rawTick))));
        }}
      >
        {yTicks.map((val, i) => {
          const y = yOf(val);
          return (
            <g key={i}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="#1d2b24" strokeWidth="1" />
              <text
                x={pad.left - 8}
                y={y + 3.5}
                textAnchor="end"
                className="fill-[#687c71] font-mono text-[10px]"
              >
                {val}
              </text>
            </g>
          );
        })}

        {[0, Math.floor(maxTick / 2), maxTick]
          .filter((v, i, arr) => arr.indexOf(v) === i)
          .map((tk) => (
            <text
              key={tk}
              x={xOf(tk)}
              y={height - 10}
              textAnchor="middle"
              className="fill-[#687c71] font-mono text-[10px]"
            >
              T+{tk * 10}m
            </text>
          ))}

        {bSeries.length > 1 && (
          <path
            d={bPath}
            fill="none"
            stroke="#e59834"
            strokeWidth="2"
            strokeDasharray="5 3"
            strokeLinejoin="round"
          />
        )}
        {oSeries.length > 1 && (
          <path
            d={oPath}
            fill="none"
            stroke="#42b87e"
            strokeWidth="2.2"
            strokeLinejoin="round"
          />
        )}

        <line
          x1={xOf(targetTick)}
          y1={pad.top}
          x2={xOf(targetTick)}
          y2={pad.top + plotH}
          stroke="#2e4238"
          strokeWidth="1"
          strokeDasharray="2 2"
        />

        {bPt && (
          <circle
            cx={xOf(bPt.tick)}
            cy={yOf(getValue(bPt))}
            r="3.5"
            fill="#e59834"
            stroke="#090e0c"
            strokeWidth="1.5"
          />
        )}
        {oPt && (
          <circle
            cx={xOf(oPt.tick)}
            cy={yOf(getValue(oPt))}
            r="3.5"
            fill="#42b87e"
            stroke="#090e0c"
            strokeWidth="1.5"
          />
        )}
      </svg>
    </div>
  );
}

interface BarComparisonProps {
  title: string;
  unit: string;
  baselineValue: number | null;
  optimizedValue: number | null;
  maxHint?: number;
  nullLabel?: string;
}

export function BarComparisonMetric({
  title,
  unit,
  baselineValue,
  optimizedValue,
  maxHint,
  nullLabel = 'Not contained',
}: BarComparisonProps) {
  const numericVals = [baselineValue, optimizedValue].filter((v): v is number => v !== null);
  const scaleMax = Math.max(maxHint ?? 1, ...numericVals, 1) * 1.1;

  const pctOf = (v: number | null) => (v === null ? 100 : Math.max(2, (v / scaleMax) * 100));

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-[#e6ece8]">{title}</span>
        <span className="font-mono text-[11px] text-[#687c71]">Lower is better</span>
      </div>

      <div className="space-y-2.5">
        <div className="space-y-1">
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#98aba0]">Baseline (Nearest)</span>
            <span className="font-mono text-[#e6ece8] tabular-nums">
              {baselineValue !== null ? `${baselineValue} ${unit}` : nullLabel}
            </span>
          </div>
          <div className="h-2.5 w-full bg-[#131d19]">
            <div
              className={baselineValue !== null ? 'h-full bg-[#e59834]' : 'h-full bg-[#3a281d] border border-[#6e4630] border-dashed'}
              style={{ width: `${pctOf(baselineValue)}%` }}
            />
          </div>
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between text-xs">
            <span className="text-[#98aba0]">Optimised (Hungarian)</span>
            <span className="font-mono text-[#e6ece8] tabular-nums">
              {optimizedValue !== null ? `${optimizedValue} ${unit}` : nullLabel}
            </span>
          </div>
          <div className="h-2.5 w-full bg-[#131d19]">
            <div
              className={optimizedValue !== null ? 'h-full bg-[#42b87e]' : 'h-full bg-[#3a281d] border border-[#6e4630] border-dashed'}
              style={{ width: `${pctOf(optimizedValue)}%` }}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
