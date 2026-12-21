import React, { useEffect, useRef, useState } from 'react';
import {
  VEGETATION_META,
  getCellSlopeDeg,
  getWindBlowVector,
  idx,
} from '../engine/simulationEngine';
import { cellStateLabel, unitTypeGlyph, vegetationLabel } from '../lib/formatters';
import { RISK_CLASSES, RISK_CLASS_RGB } from '../predictive/types';
import type { FirefightingAgent, PriorityTarget } from '../agents/types';
import {
  CellState,
  GRID_SIZE,
  type EnvironmentalParams,
  type FirefightingUnit,
  type GridPoint,
  type SimulationGridData,
} from '../types/fireline';

export type GridLayerMode = 'fire' | 'risk' | 'risk_class' | 'elevation' | 'vegetation' | 'envelope';
export type GridInteractionTool = 'inspect' | 'set_ignition' | 'ignite' | 'firebreak' | 'clear_break' | 'deploy';

interface FireGridCanvasProps {
  grid: SimulationGridData;
  riskField: Float32Array;
  riskClassGrid?: Uint8Array;
  envelopeGrid?: Uint8Array;
  params: EnvironmentalParams;
  units: FirefightingUnit[];
  agents?: FirefightingAgent[];
  priorityTargets?: PriorityTarget[];
  showAgentPaths?: boolean;
  showPriorityTargets?: boolean;
  layer: GridLayerMode;
  tool?: GridInteractionTool;
  showUnits?: boolean;
  showWindVectors?: boolean;
  showGridLines?: boolean;
  showRulers?: boolean;
  selectedCell?: GridPoint | null;
  highlightUnitId?: string | null;
  compact?: boolean;
  onCellInteract?: (pt: GridPoint, tool: GridInteractionTool) => void;
  onCellHover?: (pt: GridPoint | null) => void;
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ];
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function riskToRgb(score: number): [number, number, number] {
  // Forest dark -> muted olive -> amber -> fire crimson
  const t = Math.max(0, Math.min(1, score / 100));
  if (t < 0.35) {
    const k = t / 0.35;
    return [Math.round(lerp(18, 45, k)), Math.round(lerp(42, 82, k)), Math.round(lerp(33, 42, k))];
  }
  if (t < 0.68) {
    const k = (t - 0.35) / 0.33;
    return [Math.round(lerp(45, 229, k)), Math.round(lerp(82, 152, k)), Math.round(lerp(42, 52, k))];
  }
  const k = (t - 0.68) / 0.32;
  return [Math.round(lerp(229, 220, k)), Math.round(lerp(152, 62, k)), Math.round(lerp(52, 48, k))];
}

function elevationToRgb(elevMeters: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, (elevMeters - 180) / 1060));
  return [
    Math.round(lerp(19, 134, t)),
    Math.round(lerp(36, 152, t)),
    Math.round(lerp(31, 138, t)),
  ];
}

export function FireGridCanvas({
  grid,
  riskField,
  riskClassGrid,
  envelopeGrid,
  params,
  units,
  agents,
  priorityTargets,
  showAgentPaths = false,
  showPriorityTargets = false,
  layer,
  tool = 'inspect',
  showUnits = true,
  showWindVectors = true,
  showGridLines = false,
  showRulers = true,
  selectedCell = null,
  highlightUnitId = null,
  compact = false,
  onCellInteract,
  onCellHover,
}: FireGridCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [hoverPt, setHoverPt] = useState<GridPoint | null>(null);
  const isDrawingRef = useRef(false);

  const rulerMargin = showRulers && !compact ? 26 : 0;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const parentW = containerRef.current?.clientWidth || 560;
    const logicalSize = Math.max(260, Math.min(parentW, compact ? 460 : 660));
    const mapSize = logicalSize - rulerMargin;
    const cellPx = mapSize / GRID_SIZE;

    canvas.width = Math.round(logicalSize * dpr);
    canvas.height = Math.round(logicalSize * dpr);
    canvas.style.width = `${logicalSize}px`;
    canvas.style.height = `${logicalSize}px`;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#090e0c';
    ctx.fillRect(0, 0, logicalSize, logicalSize);

    const ox = rulerMargin;
    const oy = 0;

    // Render 64 x 64 cells
    for (let y = 0; y < GRID_SIZE; y++) {
      for (let x = 0; x < GRID_SIZE; x++) {
        const i = idx(x, y);
        const st = grid.states[i];
        const elev = grid.elevation[i];
        const shade = 0.8 + ((elev - 180) / 1060) * 0.42;

        let r = 20;
        let g = 40;
        let b = 30;

        if (st === CellState.Water) {
          [r, g, b] = [24, 68, 84];
        } else if (st === CellState.Firebreak) {
          [r, g, b] = [94, 107, 99];
        } else if (layer === 'fire') {
          if (st === CellState.Burning) {
            const intensity = Math.max(0.2, Math.min(1, grid.burnTimer[i] / 8));
            r = Math.round(lerp(212, 248, intensity));
            g = Math.round(lerp(66, 154, intensity));
            b = Math.round(lerp(42, 46, intensity));
          } else if (st === CellState.Burned) {
            r = Math.round(38 * shade);
            g = Math.round(41 * shade);
            b = Math.round(39 * shade);
          } else {
            const [br, bg, bb] = hexToRgb(VEGETATION_META[grid.vegetation[i]].color);
            r = Math.min(255, Math.round(br * shade));
            g = Math.min(255, Math.round(bg * shade));
            b = Math.min(255, Math.round(bb * shade));
          }
        } else if (layer === 'risk_class') {
          if (st === CellState.Burning) {
            [r, g, b] = [255, 72, 66];
          } else if (st === CellState.Burned) {
            [r, g, b] = [40, 44, 42];
          } else {
            const clsIdx = riskClassGrid ? riskClassGrid[i] : 0;
            const clsName = RISK_CLASSES[Math.max(0, Math.min(3, clsIdx))];
            [r, g, b] = RISK_CLASS_RGB[clsName];
            // Subtle elevation shading to keep topography legible on the risk map
            const s = 0.88 + ((elev - 180) / 1060) * 0.24;
            r = Math.min(255, Math.round(r * s));
            g = Math.min(255, Math.round(g * s));
            b = Math.min(255, Math.round(b * s));
          }
        } else if (layer === 'risk') {
          if (st === CellState.Burning) {
            [r, g, b] = [248, 92, 62];
          } else if (st === CellState.Burned) {
            [r, g, b] = [34, 38, 36];
          } else {
            [r, g, b] = riskToRgb(riskField[i]);
          }
        } else if (layer === 'elevation') {
          [r, g, b] = elevationToRgb(elev);
          if (st === CellState.Burning) {
            r = Math.min(255, Math.round(r * 0.35 + 235 * 0.65));
            g = Math.round(g * 0.35 + 80 * 0.65);
            b = Math.round(b * 0.35 + 52 * 0.65);
          }
          // Subtle topographic contour banding every 120m
          if (Math.floor(elev / 120) !== Math.floor((grid.elevation[Math.min(grid.elevation.length - 1, i + 1)] ?? elev) / 120)) {
            r = Math.min(255, r + 24);
            g = Math.min(255, g + 26);
            b = Math.min(255, b + 22);
          }
        } else if (layer === 'vegetation') {
          const [br, bg, bb] = hexToRgb(VEGETATION_META[grid.vegetation[i]].color);
          r = Math.min(255, Math.round(br * 1.15));
          g = Math.min(255, Math.round(bg * 1.15));
          b = Math.min(255, Math.round(bb * 1.15));
          if (st === CellState.Burning) [r, g, b] = [240, 84, 56];
          else if (st === CellState.Burned) [r, g, b] = [36, 39, 37];
        } else if (layer === 'envelope') {
          if (st === CellState.Burning) {
            [r, g, b] = [242, 76, 52];
          } else if (st === CellState.Burned) {
            [r, g, b] = [44, 46, 44];
          } else if (envelopeGrid && envelopeGrid[i] > 0) {
            const band = envelopeGrid[i];
            if (band === 1) [r, g, b] = [232, 118, 48];
            else if (band === 2) [r, g, b] = [212, 160, 52];
            else [r, g, b] = [132, 126, 62];
          } else {
            const [br, bg, bb] = hexToRgb(VEGETATION_META[grid.vegetation[i]].color);
            r = Math.round(br * 0.65);
            g = Math.round(bg * 0.65);
            b = Math.round(bb * 0.65);
          }
        }

        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(ox + x * cellPx, oy + y * cellPx, Math.ceil(cellPx + 0.35), Math.ceil(cellPx + 0.35));
      }
    }

    // Subtle 8x8 sector hairlines if grid overlay enabled
    if (showGridLines) {
      ctx.strokeStyle = 'rgba(230, 236, 232, 0.14)';
      ctx.lineWidth = 0.75;
      for (let k = 0; k <= GRID_SIZE; k += 8) {
        const px = ox + k * cellPx;
        const py = oy + k * cellPx;
        ctx.beginPath();
        ctx.moveTo(px, oy);
        ctx.lineTo(px, oy + mapSize);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(ox, py);
        ctx.lineTo(ox + mapSize, py);
        ctx.stroke();
      }
    }

    // Outer frame border
    ctx.strokeStyle = '#2e4238';
    ctx.lineWidth = 1;
    ctx.strokeRect(ox + 0.5, oy + 0.5, mapSize - 1, mapSize - 1);

    // Optional wind vector field overlay
    if (showWindVectors && params.windSpeedKmh > 0) {
      const vec = getWindBlowVector(params.windDirectionDeg);
      const len = Math.max(8, Math.min(20, 6 + params.windSpeedKmh * 0.2));
      ctx.strokeStyle = 'rgba(230, 236, 232, 0.42)';
      ctx.fillStyle = 'rgba(230, 236, 232, 0.42)';
      ctx.lineWidth = 1.2;

      const step = compact ? 16 : 12;
      for (let gy = Math.floor(step / 2); gy < GRID_SIZE; gy += step) {
        for (let gx = Math.floor(step / 2); gx < GRID_SIZE; gx += step) {
          const sx = ox + (gx + 0.5) * cellPx;
          const sy = oy + (gy + 0.5) * cellPx;
          const ex = sx + vec.dx * len;
          const ey = sy + vec.dy * len;
          ctx.beginPath();
          ctx.moveTo(sx - vec.dx * (len * 0.4), sy - vec.dy * (len * 0.4));
          ctx.lineTo(ex, ey);
          ctx.stroke();

          const angle = Math.atan2(vec.dy, vec.dx);
          ctx.beginPath();
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - Math.cos(angle - 0.55) * 4, ey - Math.sin(angle - 0.55) * 4);
          ctx.lineTo(ex - Math.cos(angle + 0.55) * 4, ey - Math.sin(angle + 0.55) * 4);
          ctx.closePath();
          ctx.fill();
        }
      }
    }

    // Optional priority targets overlay (from Predictive Intelligence)
    if (showPriorityTargets && priorityTargets && priorityTargets.length > 0) {
      for (const tgt of priorityTargets) {
        const tx = ox + (tgt.x + 0.5) * cellPx;
        const ty = oy + (tgt.y + 0.5) * cellPx;
        ctx.strokeStyle = tgt.assignedAgentId
          ? 'rgba(66, 184, 126, 0.78)'
          : tgt.riskClass === 'CRITICAL'
            ? 'rgba(239, 68, 68, 0.85)'
            : 'rgba(245, 158, 11, 0.78)';
        ctx.lineWidth = 1.25;
        ctx.beginPath();
        ctx.arc(tx, ty, Math.max(4, cellPx * 0.65), 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // Optional A* agent movement paths overlay
    if (showAgentPaths && agents && agents.length > 0) {
      const pathColors = ['#42b87e', '#f2b154', '#60a5fa', '#ef6a56', '#a78bfa'];
      agents.forEach((agent, aIdx) => {
        if (!agent.path || agent.path.length === 0) return;
        const color = highlightUnitId === agent.id ? '#ffffff' : pathColors[aIdx % pathColors.length];
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = highlightUnitId === agent.id ? 2.2 : 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(ox + (agent.position.x + 0.5) * cellPx, oy + (agent.position.y + 0.5) * cellPx);
        for (const pt of agent.path) {
          ctx.lineTo(ox + (pt.x + 0.5) * cellPx, oy + (pt.y + 0.5) * cellPx);
        }
        ctx.stroke();
        ctx.restore();

        // Draw crisp target crosshair at destination
        const dest = agent.assignedTarget ?? agent.path[agent.path.length - 1];
        if (dest) {
          const dx = ox + (dest.x + 0.5) * cellPx;
          const dy = oy + (dest.y + 0.5) * cellPx;
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.4;
          ctx.strokeRect(dx - 4.5, dy - 4.5, 9, 9);
        }
      });
    }

    // Optional firefighting unit markers
    if (showUnits) {
      for (const unit of units) {
        const ux = ox + (unit.position.x + 0.5) * cellPx;
        const uy = oy + (unit.position.y + 0.5) * cellPx;
        const isHighlighted = highlightUnitId === unit.id;

        if (unit.status === 'suppressing' || isHighlighted) {
          ctx.strokeStyle = isHighlighted ? 'rgba(66, 184, 126, 0.85)' : 'rgba(66, 184, 126, 0.35)';
          ctx.lineWidth = isHighlighted ? 1.5 : 1;
          ctx.beginPath();
          ctx.arc(ux, uy, unit.operationalRange * cellPx, 0, Math.PI * 2);
          ctx.stroke();
        }

        const badgeBg =
          unit.status === 'suppressing'
            ? '#13271e'
            : unit.status === 'en_route'
              ? '#2b2010'
              : unit.status === 'refilling'
                ? '#132030'
                : unit.status === 'offline'
                  ? '#1a1f1c'
                  : '#10241b';
        const badgeBorder =
          isHighlighted
            ? '#e6ece8'
            : unit.status === 'suppressing'
              ? '#ef6a56'
              : unit.status === 'en_route'
                ? '#f2b154'
                : unit.status === 'refilling'
                  ? '#60a5fa'
                  : unit.status === 'cooldown'
                    ? '#98aba0'
                    : unit.status === 'offline'
                      ? '#687c71'
                      : '#42b87e';

        const r = compact ? 6.5 : 8.5;
        ctx.fillStyle = badgeBg;
        ctx.strokeStyle = badgeBorder;
        ctx.lineWidth = isHighlighted ? 2 : 1.5;
        ctx.beginPath();
        ctx.rect(ux - r, uy - r, r * 2, r * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = '#e6ece8';
        ctx.font = `600 ${compact ? 8 : 9.5}px "IBM Plex Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(unitTypeGlyph(unit.type), ux, uy + 0.5);
      }
    }

    // Initial ignition origin marker (subtle crosshair diamond)
    if (grid.initialIgnition && !compact) {
      const ix = ox + (grid.initialIgnition.x + 0.5) * cellPx;
      const iy = oy + (grid.initialIgnition.y + 0.5) * cellPx;
      ctx.strokeStyle = 'rgba(255, 224, 150, 0.9)';
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(ix - 5, iy);
      ctx.lineTo(ix + 5, iy);
      ctx.moveTo(ix, iy - 5);
      ctx.lineTo(ix, iy + 5);
      ctx.stroke();
    }

    // Selected cell highlight
    if (selectedCell) {
      ctx.strokeStyle = '#e6ece8';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(
        ox + selectedCell.x * cellPx,
        oy + selectedCell.y * cellPx,
        cellPx,
        cellPx
      );
    }

    // Hover crosshair
    if (hoverPt && !compact) {
      ctx.strokeStyle = 'rgba(230, 236, 232, 0.72)';
      ctx.lineWidth = 1;
      ctx.strokeRect(ox + hoverPt.x * cellPx, oy + hoverPt.y * cellPx, cellPx, cellPx);
    }

    // Metric coordinate rulers (0 - 6.4 km)
    if (showRulers && !compact) {
      ctx.fillStyle = '#687c71';
      ctx.font = '500 9.5px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (let g = 0; g <= 64; g += 16) {
        const px = ox + Math.min(g, 63) * cellPx;
        ctx.fillText(`${(g * 0.1).toFixed(1)}`, px, oy + mapSize + 6);
      }
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let g = 0; g <= 64; g += 16) {
        const py = oy + Math.min(g, 63) * cellPx;
        ctx.fillText(`${(g * 0.1).toFixed(1)}`, ox - 5, py + 4);
      }
    }
  }, [
    grid,
    riskField,
    riskClassGrid,
    envelopeGrid,
    params,
    units,
    agents,
    priorityTargets,
    showAgentPaths,
    showPriorityTargets,
    layer,
    showUnits,
    showWindVectors,
    showGridLines,
    showRulers,
    selectedCell,
    highlightUnitId,
    compact,
    hoverPt,
    rulerMargin,
  ]);

  function pointerToCell(e: React.MouseEvent<HTMLCanvasElement>): GridPoint | null {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const mapW = rect.width - rulerMargin;
    const px = e.clientX - rect.left - rulerMargin;
    const py = e.clientY - rect.top;
    if (px < 0 || py < 0 || px >= mapW || py >= mapW) return null;
    const x = Math.max(0, Math.min(GRID_SIZE - 1, Math.floor((px / mapW) * GRID_SIZE)));
    const y = Math.max(0, Math.min(GRID_SIZE - 1, Math.floor((py / mapW) * GRID_SIZE)));
    return { x, y };
  }

  const hoverIdx = hoverPt ? idx(hoverPt.x, hoverPt.y) : null;

  return (
    <div ref={containerRef} className="w-full">
      <div className="relative flex justify-center">
        <canvas
          ref={canvasRef}
          className={tool === 'inspect' ? 'cursor-crosshair' : 'cursor-cell'}
          onMouseDown={(e) => {
            const pt = pointerToCell(e);
            if (!pt) return;
            isDrawingRef.current = tool === 'firebreak' || tool === 'clear_break' || tool === 'ignite';
            onCellInteract?.(pt, tool);
          }}
          onMouseMove={(e) => {
            const pt = pointerToCell(e);
            setHoverPt(pt);
            onCellHover?.(pt);
            if (isDrawingRef.current && pt && (tool === 'firebreak' || tool === 'clear_break')) {
              onCellInteract?.(pt, tool);
            }
          }}
          onMouseUp={() => {
            isDrawingRef.current = false;
          }}
          onMouseLeave={() => {
            isDrawingRef.current = false;
            setHoverPt(null);
            onCellHover?.(null);
          }}
        />
      </div>

      {!compact && (
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-[#1c2822] pt-2 text-[11px] font-mono text-[#98aba0] tabular-nums">
          {hoverPt && hoverIdx !== null ? (
            <>
              <span>
                Cell ({hoverPt.x}, {hoverPt.y}) · {(hoverPt.x * 0.1).toFixed(1)}×{(hoverPt.y * 0.1).toFixed(1)} km
              </span>
              <span>
                {cellStateLabel(grid.states[hoverIdx])} · {vegetationLabel(grid.vegetation[hoverIdx])} ·{' '}
                {Math.max(0, grid.elevation[hoverIdx] + params.terrainElevationOffsetM)} m ·{' '}
                {getCellSlopeDeg(grid.elevation, hoverPt.x, hoverPt.y)}° slope ·{' '}
                Sim P(ign) {Math.round((grid.lastIgnitionProb[hoverIdx] ?? 0) * 100)}%
              </span>
            </>
          ) : (
            <>
              <span>Domain: 64 × 64 cells (100 m × 100 m · 40.96 km² · Synthetic terrain &amp; fuel)</span>
              <span>Hover any cell for state, synthetic elevation, slope &amp; simulated ignition probability</span>
            </>
          )}
        </div>
      )}
    </div>
  );
}
