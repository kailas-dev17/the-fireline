import { useState } from 'react';
import { degToCompass } from '../lib/formatters';
import type { SimulationHistoryPoint } from '../types/fireline';

interface SpreadTimeSeriesChartProps {
  history: SimulationHistoryPoint[];
  height?: number;
}

export function SpreadTimeSeriesChart({ history, height = 210 }: SpreadTimeSeriesChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const width = 620;
  const pad = { top: 18, right: 20, bottom: 32, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  if (history.length === 0) {
    return (
      <div className="flex h-[210px] items-center justify-center text-xs text-[#687c71]">
        Run or step the simulation to record spread trajectory.
      </div>
    );
  }

  const maxArea = Math.max(25, ...history.map((h) => h.totalAffectedHa)) * 1.12;
  const maxActive = Math.max(10, ...history.map((h) => h.activeCells));
  const yMax = Math.max(maxArea, maxActive);
  const maxTick = Math.max(1, history[history.length - 1].tick);
  const minTick = history[0].tick;
  const tickSpan = Math.max(1, maxTick - minTick);

  const xOf = (tick: number) => pad.left + ((tick - minTick) / tickSpan) * plotW;
  const yOf = (val: number) => pad.top + plotH - (val / yMax) * plotH;

  const affectedPath = history
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xOf(pt.tick).toFixed(1)} ${yOf(pt.totalAffectedHa).toFixed(1)}`)
    .join(' ');
  const activePath = history
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xOf(pt.tick).toFixed(1)} ${yOf(pt.activeCells).toFixed(1)}`)
    .join(' ');
  const areaFillPath = `${affectedPath} L ${xOf(history[history.length - 1].tick).toFixed(1)} ${(pad.top + plotH).toFixed(1)} L ${xOf(history[0].tick).toFixed(1)} ${(pad.top + plotH).toFixed(1)} Z`;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(yMax * f));
  const activePt = hoverIdx !== null && history[hoverIdx] ? history[hoverIdx] : history[history.length - 1];

  return (
    <div className="w-full">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-[#98aba0]">
        <div className="flex items-center gap-4">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3 bg-[#e59834]" />
            Total Affected (ha)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3 bg-[#dc4a38]" />
            Active Burning Cells
          </span>
        </div>
        <div className="font-mono tabular-nums text-[#e6ece8]">
          Tick {activePt.tick} ({activePt.elapsedMinutes}m) · {activePt.totalAffectedHa} ha · {activePt.activeCells} burning
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full select-none"
        role="img"
        aria-label="Wildfire spread area and active burning cells over simulation ticks"
        onMouseLeave={() => setHoverIdx(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * width;
          let nearest = 0;
          let bestDist = Infinity;
          history.forEach((pt, idx) => {
            const d = Math.abs(xOf(pt.tick) - relX);
            if (d < bestDist) {
              bestDist = d;
              nearest = idx;
            }
          });
          setHoverIdx(nearest);
        }}
      >
        <defs>
          <linearGradient id="firelineAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#e59834" stopOpacity="0.22" />
            <stop offset="100%" stopColor="#e59834" stopOpacity="0.01" />
          </linearGradient>
        </defs>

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

        {/* X axis ticks */}
        {[history[0], history[Math.floor(history.length / 2)], history[history.length - 1]]
          .filter((v, i, arr) => v && arr.findIndex((a) => a.tick === v.tick) === i)
          .map((pt) => (
            <text
              key={pt.tick}
              x={xOf(pt.tick)}
              y={height - 10}
              textAnchor="middle"
              className="fill-[#687c71] font-mono text-[10px]"
            >
              T+{pt.elapsedMinutes}m
            </text>
          ))}

        {history.length > 1 && <path d={areaFillPath} fill="url(#firelineAreaGrad)" />}
        {history.length > 1 && (
          <path d={affectedPath} fill="none" stroke="#e59834" strokeWidth="2" strokeLinejoin="round" />
        )}
        {history.length > 1 && (
          <path d={activePath} fill="none" stroke="#dc4a38" strokeWidth="1.8" strokeDasharray="4 2" strokeLinejoin="round" />
        )}

        {/* Active hover hairline & markers */}
        <line
          x1={xOf(activePt.tick)}
          y1={pad.top}
          x2={xOf(activePt.tick)}
          y2={pad.top + plotH}
          stroke="#2e4238"
          strokeWidth="1"
          strokeDasharray="2 2"
        />
        <circle
          cx={xOf(activePt.tick)}
          cy={yOf(activePt.totalAffectedHa)}
          r="3.5"
          fill="#e59834"
          stroke="#090e0c"
          strokeWidth="1.5"
        />
        <circle
          cx={xOf(activePt.tick)}
          cy={yOf(activePt.activeCells)}
          r="3.5"
          fill="#dc4a38"
          stroke="#090e0c"
          strokeWidth="1.5"
        />
      </svg>
    </div>
  );
}

interface WindCompassRoseProps {
  directionDeg: number; // Direction wind blows FROM
  speedKmh: number;
  size?: number;
}

export function WindCompassRose({ directionDeg, speedKmh, size = 132 }: WindCompassRoseProps) {
  const blowToDeg = (directionDeg + 180) % 360;
  const cx = size / 2;
  const cy = size / 2;
  const r = size / 2 - 20;

  return (
    <div className="flex items-center gap-4">
      <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-label={`Wind compass: blowing from ${directionDeg} degrees at ${speedKmh} km/h`}>
        <circle cx={cx} cy={cy} r={r} fill="#0c1210" stroke="#213029" strokeWidth="1" />
        <circle cx={cx} cy={cy} r={r * 0.6} fill="none" stroke="#18241e" strokeWidth="1" strokeDasharray="2 3" />
        <line x1={cx} y1={cy - r} x2={cx} y2={cy + r} stroke="#1a2620" strokeWidth="1" />
        <line x1={cx - r} y1={cy} x2={cx + r} y2={cy} stroke="#1a2620" strokeWidth="1" />

        <text x={cx} y={13} textAnchor="middle" className="fill-[#98aba0] font-mono text-[10px] font-medium">N</text>
        <text x={cx} y={size - 5} textAnchor="middle" className="fill-[#687c71] font-mono text-[10px]">S</text>
        <text x={size - 8} y={cy + 3.5} textAnchor="middle" className="fill-[#687c71] font-mono text-[10px]">E</text>
        <text x={9} y={cy + 3.5} textAnchor="middle" className="fill-[#687c71] font-mono text-[10px]">W</text>

        {/* Blowing-toward arrow */}
        <g transform={`rotate(${blowToDeg} ${cx} ${cy})`}>
          <line x1={cx} y1={cy + r * 0.45} x2={cx} y2={cy - r * 0.72} stroke="#42b87e" strokeWidth="2.2" />
          <polygon points={`${cx},${cy - r * 0.86} ${cx - 5},${cy - r * 0.56} ${cx + 5},${cy - r * 0.56}`} fill="#42b87e" />
          <circle cx={cx} cy={cy + r * 0.48} r="3" fill="#090e0c" stroke="#98aba0" strokeWidth="1.5" />
        </g>
        <circle cx={cx} cy={cy} r="2.5" fill="#e6ece8" />
      </svg>

      <div className="space-y-1">
        <div className="text-xs text-[#687c71]">Origin → Push</div>
        <div className="font-mono text-sm font-medium text-[#e6ece8] tabular-nums">
          {degToCompass(directionDeg)} ({directionDeg}°) → {degToCompass(blowToDeg)}
        </div>
        <div className="font-mono text-xl font-semibold text-[#42b87e] tabular-nums">
          {speedKmh} <span className="text-xs font-normal text-[#687c71]">km/h</span>
        </div>
      </div>
    </div>
  );
}
