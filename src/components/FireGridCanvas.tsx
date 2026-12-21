import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Maximize2, Minus, Plus } from 'lucide-react';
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
import {
  buildAgentClusterOffsets,
  classifyAgentOperationalBadge,
  computeActiveFirePerimeter,
  getEffectiveCellHumidityPct,
  getEffectiveCellMoisturePct,
  type ExtendedGridLayerMode,
  type ThreatenedAssetIntel,
} from '../visualization/operationalIntelligence';

export type GridLayerMode = ExtendedGridLayerMode;
export type GridInteractionTool =
  | 'inspect'
  | 'set_ignition'
  | 'ignite'
  | 'firebreak'
  | 'clear_break'
  | 'deploy';

interface FireGridCanvasProps {
  grid: SimulationGridData;
  riskField: Float32Array;
  riskClassGrid?: Uint8Array;
  envelopeGrid?: Uint8Array;
  params: EnvironmentalParams;
  units: FirefightingUnit[];
  agents?: FirefightingAgent[];
  priorityTargets?: PriorityTarget[];
  monitoredAssets?: ThreatenedAssetIntel[];
  showAgentPaths?: boolean;
  showPriorityTargets?: boolean;
  showPerimeter?: boolean;
  showEnvelopeOverlay?: boolean;
  showAssets?: boolean;
  enableZoomPan?: boolean;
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
    Math.round(lerp(19, 146, t)),
    Math.round(lerp(36, 162, t)),
    Math.round(lerp(31, 148, t)),
  ];
}

function slopeToRgb(slopeDeg: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, slopeDeg / 45));
  if (t < 0.5) {
    const k = t / 0.5;
    return [Math.round(lerp(20, 128, k)), Math.round(lerp(44, 118, k)), Math.round(lerp(34, 48, k))];
  }
  const k = (t - 0.5) / 0.5;
  return [Math.round(lerp(128, 224, k)), Math.round(lerp(118, 94, k)), Math.round(lerp(48, 56, k))];
}

function humidityToRgb(rhPct: number): [number, number, number] {
  // Dry amber -> neutral teal -> humid slate-blue
  const t = Math.max(0, Math.min(1, (rhPct - 5) / 90));
  if (t < 0.45) {
    const k = t / 0.45;
    return [Math.round(lerp(178, 56, k)), Math.round(lerp(92, 92, k)), Math.round(lerp(38, 86, k))];
  }
  const k = (t - 0.45) / 0.55;
  return [Math.round(lerp(56, 38, k)), Math.round(lerp(92, 116, k)), Math.round(lerp(86, 158, k))];
}

function moistureToRgb(moistPct: number): [number, number, number] {
  // Dry rust -> olive -> saturated emerald/teal
  const t = Math.max(0, Math.min(1, (moistPct - 5) / 75));
  if (t < 0.45) {
    const k = t / 0.45;
    return [Math.round(lerp(168, 98, k)), Math.round(lerp(86, 116, k)), Math.round(lerp(42, 48, k))];
  }
  const k = (t - 0.45) / 0.55;
  return [Math.round(lerp(98, 42, k)), Math.round(lerp(116, 148, k)), Math.round(lerp(48, 114, k))];
}

function fuelToRgb(effectiveFuel: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, effectiveFuel / 1.4));
  if (t < 0.5) {
    const k = t / 0.5;
    return [Math.round(lerp(28, 72, k)), Math.round(lerp(36, 94, k)), Math.round(lerp(32, 42, k))];
  }
  const k = (t - 0.5) / 0.5;
  return [Math.round(lerp(72, 212, k)), Math.round(lerp(94, 156, k)), Math.round(lerp(42, 44, k))];
}

function assetCategoryGlyph(cat: ThreatenedAssetIntel['category']): string {
  switch (cat) {
    case 'settlement':
      return 'S';
    case 'infrastructure':
      return 'I';
    case 'operations':
      return 'B';
    case 'ecological':
      return 'E';
    case 'wildlife':
      return 'W';
    default:
      return 'A';
  }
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
  monitoredAssets,
  showAgentPaths = false,
  showPriorityTargets = false,
  showPerimeter = false,
  showEnvelopeOverlay = false,
  showAssets = false,
  enableZoomPan = false,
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
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [hoverPt, setHoverPt] = useState<GridPoint | null>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const isDrawingRef = useRef(false);
  const panDragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null);

  const rulerMargin = showRulers && !compact ? 26 : 0;

  const perimeterMask = useMemo(() => {
    if (!showPerimeter) return null;
    return computeActiveFirePerimeter(grid).mask;
  }, [grid, showPerimeter]);

  // Clamp pan when zoom changes
  function clampPan(nextPan: { x: number; y: number }, nextZoom: number, mapSize: number) {
    if (nextZoom <= 1.001) return { x: 0, y: 0 };
    const maxPanX = 0;
    const minPanX = mapSize * (1 - nextZoom);
    const maxPanY = 0;
    const minPanY = mapSize * (1 - nextZoom);
    return {
      x: Math.max(minPanX, Math.min(maxPanX, nextPan.x)),
      y: Math.max(minPanY, Math.min(maxPanY, nextPan.y)),
    };
  }

  function handleZoomChange(delta: number) {
    const parentW = containerRef.current?.clientWidth || 560;
    const logicalSize = Math.max(260, Math.min(parentW, compact ? 460 : 660));
    const mapSize = logicalSize - rulerMargin;
    setZoom((prevZoom) => {
      const nextZoom = Math.max(1, Math.min(4, Math.round((prevZoom + delta) * 10) / 10));
      setPan((prevPan) => {
        if (nextZoom === 1) return { x: 0, y: 0 };
        // Keep viewport centered while zooming
        const cx = (mapSize / 2 - prevPan.x) / prevZoom;
        const cy = (mapSize / 2 - prevPan.y) / prevZoom;
        return clampPan({ x: mapSize / 2 - cx * nextZoom, y: mapSize / 2 - cy * nextZoom }, nextZoom, mapSize);
      });
      return nextZoom;
    });
  }

  function resetView() {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }

  // Pre-build crisp 64x64 raster ImageData buffer only when cell state/layer changes
  useEffect(() => {
    if (!offscreenRef.current) {
      const c = document.createElement('canvas');
      c.width = GRID_SIZE;
      c.height = GRID_SIZE;
      offscreenRef.current = c;
    }
    const offCtx = offscreenRef.current.getContext('2d');
    if (!offCtx) return;
    const imgData = offCtx.createImageData(GRID_SIZE, GRID_SIZE);
    const data = imgData.data;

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
            const s = 0.88 + ((elev - 180) / 1060) * 0.24;
            r = Math.min(255, Math.round(r * s));
            g = Math.min(255, Math.round(g * s));
            b = Math.min(255, Math.round(b * s));
          }
        } else if (layer === 'risk') {
          if (st === CellState.Burning) [r, g, b] = [248, 92, 62];
          else if (st === CellState.Burned) [r, g, b] = [34, 38, 36];
          else [r, g, b] = riskToRgb(riskField[i]);
        } else if (layer === 'elevation') {
          [r, g, b] = elevationToRgb(elev);
          if (st === CellState.Burning) {
            r = Math.min(255, Math.round(r * 0.35 + 235 * 0.65));
            g = Math.round(g * 0.35 + 80 * 0.65);
            b = Math.round(b * 0.35 + 52 * 0.65);
          }
          if (Math.floor(elev / 120) !== Math.floor((grid.elevation[Math.min(grid.elevation.length - 1, i + 1)] ?? elev) / 120)) {
            r = Math.min(255, r + 24);
            g = Math.min(255, g + 26);
            b = Math.min(255, b + 22);
          }
        } else if (layer === 'slope') {
          [r, g, b] = slopeToRgb(getCellSlopeDeg(grid.elevation, x, y));
          if (st === CellState.Burning) [r, g, b] = [248, 92, 62];
          else if (st === CellState.Burned) [r, g, b] = [42, 44, 42];
        } else if (layer === 'humidity') {
          [r, g, b] = humidityToRgb(getEffectiveCellHumidityPct(grid, params, x, y));
          if (st === CellState.Burning) [r, g, b] = [248, 92, 62];
        } else if (layer === 'moisture') {
          [r, g, b] = moistureToRgb(getEffectiveCellMoisturePct(grid, params, x, y));
          if (st === CellState.Burning) [r, g, b] = [248, 92, 62];
          else if (st === CellState.Burned) [r, g, b] = [38, 42, 40];
        } else if (layer === 'fuel') {
          [r, g, b] = fuelToRgb(grid.fuelLoad[i] * params.vegetationDensity);
          if (st === CellState.Burning) [r, g, b] = [248, 92, 62];
          else if (st === CellState.Burned) [r, g, b] = [30, 32, 30];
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

        // Optional translucent spread-envelope overlay on top of non-envelope layers
        if (
          showEnvelopeOverlay &&
          layer !== 'envelope' &&
          envelopeGrid &&
          envelopeGrid[i] > 0 &&
          st === CellState.Unburned
        ) {
          const band = envelopeGrid[i];
          const [er, eg, eb, alpha] =
            band === 1
              ? [232, 118, 48, 0.42]
              : band === 2
                ? [212, 160, 52, 0.30]
                : [132, 126, 62, 0.22];
          r = Math.round(r * (1 - alpha) + er * alpha);
          g = Math.round(g * (1 - alpha) + eg * alpha);
          b = Math.round(b * (1 - alpha) + eb * alpha);
        }

        // Crisp bright rim on active fire perimeter cells
        if (perimeterMask && perimeterMask[i] === 1) {
          r = 255;
          g = 228;
          b = 148;
        }

        const p = i * 4;
        data[p] = r;
        data[p + 1] = g;
        data[p + 2] = b;
        data[p + 3] = 255;
      }
    }

    offCtx.putImageData(imgData, 0, 0);
  }, [grid, riskField, riskClassGrid, envelopeGrid, params, layer, showEnvelopeOverlay, perimeterMask]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const offscreen = offscreenRef.current;
    if (!canvas || !offscreen) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const parentW = containerRef.current?.clientWidth || 560;
    const logicalSize = Math.max(260, Math.min(parentW, compact ? 460 : 660));
    const mapSize = logicalSize - rulerMargin;
    const cellPx = (mapSize / GRID_SIZE) * zoom;

    canvas.width = Math.round(logicalSize * dpr);
    canvas.height = Math.round(logicalSize * dpr);
    canvas.style.width = `${logicalSize}px`;
    canvas.style.height = `${logicalSize}px`;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#090e0c';
    ctx.fillRect(0, 0, logicalSize, logicalSize);

    const ox = rulerMargin;
    const oy = 0;

    // Helper converting grid cell center -> canvas coordinate under active zoom/pan
    const toCanvasX = (gx: number) => ox + pan.x + gx * cellPx;
    const toCanvasY = (gy: number) => oy + pan.y + gy * cellPx;

    // Clip viewport to map area
    ctx.save();
    ctx.beginPath();
    ctx.rect(ox, oy, mapSize, mapSize);
    ctx.clip();

    // Draw buffered 64×64 raster cleanly with nearest-neighbor crispness
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offscreen, ox + pan.x, oy + pan.y, mapSize * zoom, mapSize * zoom);

    // Subtle 8×8 sector hairlines if grid overlay enabled
    if (showGridLines) {
      ctx.strokeStyle = 'rgba(230, 236, 232, 0.14)';
      ctx.lineWidth = 0.75;
      for (let k = 0; k <= GRID_SIZE; k += 8) {
        const px = toCanvasX(k);
        const py = toCanvasY(k);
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

    // Wind vector field overlay
    if (showWindVectors && params.windSpeedKmh > 0) {
      const vec = getWindBlowVector(params.windDirectionDeg);
      const len = Math.max(8, Math.min(20, 6 + params.windSpeedKmh * 0.2));
      ctx.strokeStyle = 'rgba(230, 236, 232, 0.42)';
      ctx.fillStyle = 'rgba(230, 236, 232, 0.42)';
      ctx.lineWidth = 1.2;

      const step = compact ? 16 : 12;
      for (let gy = Math.floor(step / 2); gy < GRID_SIZE; gy += step) {
        for (let gx = Math.floor(step / 2); gx < GRID_SIZE; gx += step) {
          const sx = toCanvasX(gx + 0.5);
          const sy = toCanvasY(gy + 0.5);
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

    // Monitored assets overlay (settlements, infrastructure, operations, ecological reserves, wildlife corridors)
    if (showAssets && monitoredAssets && monitoredAssets.length > 0) {
      for (const item of monitoredAssets) {
        const ax = toCanvasX(item.asset.gridCell.x + 0.5);
        const ay = toCanvasY(item.asset.gridCell.y + 0.5);
        const threatColor =
          item.threatLevel === 'critical'
            ? '#ef6a56'
            : item.threatLevel === 'high'
              ? '#f59e0b'
              : item.threatLevel === 'elevated'
                ? '#eab308'
                : item.category === 'ecological' || item.category === 'wildlife'
                  ? '#42b87e'
                  : '#93c5fd';

        // Subtle threat halo for endangered assets
        if (item.threatLevel === 'critical' || item.threatLevel === 'high') {
          ctx.strokeStyle = threatColor;
          ctx.globalAlpha = 0.45;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.arc(ax, ay, Math.max(10, cellPx * 1.4), 0, Math.PI * 2);
          ctx.stroke();
          ctx.globalAlpha = 1;
        }

        // Crisp diamond marker so assets remain visually distinct from square unit badges
        const r = compact ? 5.5 : 7;
        ctx.fillStyle = '#090e0c';
        ctx.strokeStyle = threatColor;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(ax, ay - r);
        ctx.lineTo(ax + r, ay);
        ctx.lineTo(ax, ay + r);
        ctx.lineTo(ax - r, ay);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = threatColor;
        ctx.font = `700 ${compact ? 7 : 8}px "IBM Plex Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(assetCategoryGlyph(item.category), ax, ay + 0.5);
      }
    }

    // Priority targets overlay
    if (showPriorityTargets && priorityTargets && priorityTargets.length > 0) {
      for (const tgt of priorityTargets) {
        const tx = toCanvasX(tgt.x + 0.5);
        const ty = toCanvasY(tgt.y + 0.5);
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

    // A* agent movement paths & reassignment indicators
    if (showAgentPaths && agents && agents.length > 0) {
      agents.forEach((agent) => {
        const badge = classifyAgentOperationalBadge(agent);
        const color = highlightUnitId === agent.id ? '#ffffff' : badge.borderHex;

        // Subtle dotted link showing previous target for reassigned agents
        if (agent.assignedTarget?.previousTarget && agent.assignedTarget.reassignmentCount) {
          const px = toCanvasX(agent.assignedTarget.previousTarget.x + 0.5);
          const py = toCanvasY(agent.assignedTarget.previousTarget.y + 0.5);
          const ax = toCanvasX(agent.position.x + 0.5);
          const ay = toCanvasY(agent.position.y + 0.5);
          ctx.save();
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.4)';
          ctx.lineWidth = 1;
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(ax, ay);
          ctx.stroke();
          ctx.restore();
        }

        if (!agent.path || agent.path.length === 0) return;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = highlightUnitId === agent.id ? 2.2 : 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(toCanvasX(agent.position.x + 0.5), toCanvasY(agent.position.y + 0.5));
        for (const pt of agent.path) {
          ctx.lineTo(toCanvasX(pt.x + 0.5), toCanvasY(pt.y + 0.5));
        }
        ctx.stroke();
        ctx.restore();

        const dest = agent.assignedTarget ?? agent.path[agent.path.length - 1];
        if (dest) {
          const dx = toCanvasX(dest.x + 0.5);
          const dy = toCanvasY(dest.y + 0.5);
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.4;
          ctx.strokeRect(dx - 4.5, dy - 4.5, 9, 9);
        }
      });
    }

    // Firefighting unit markers with deterministic anti-clutter offsets
    if (showUnits && units.length > 0) {
      const offsets = buildAgentClusterOffsets(units, compact ? 5 : 8);
      for (const unit of units) {
        const off = offsets.get(unit.id) ?? { dx: 0, dy: 0 };
        const ux = toCanvasX(unit.position.x + 0.5) + off.dx;
        const uy = toCanvasY(unit.position.y + 0.5) + off.dy;
        const isHighlighted = highlightUnitId === unit.id;
        const badge = classifyAgentOperationalBadge(unit);

        if (unit.status === 'suppressing' || isHighlighted) {
          ctx.strokeStyle = isHighlighted ? 'rgba(66, 184, 126, 0.85)' : 'rgba(66, 184, 126, 0.35)';
          ctx.lineWidth = isHighlighted ? 1.5 : 1;
          ctx.beginPath();
          ctx.arc(toCanvasX(unit.position.x + 0.5), toCanvasY(unit.position.y + 0.5), unit.operationalRange * cellPx, 0, Math.PI * 2);
          ctx.stroke();
        }

        const r = compact ? 6.5 : 8.5;
        ctx.save();
        if (unit.status === 'offline') ctx.globalAlpha = 0.55;
        ctx.fillStyle = badge.bgHex;
        ctx.strokeStyle = isHighlighted ? '#e6ece8' : badge.borderHex;
        ctx.lineWidth = isHighlighted ? 2 : 1.5;

        if (unit.type === 'recon_drone') {
          // Circular badge for recon drone to distinguish from suppression assets
          ctx.beginPath();
          ctx.arc(ux, uy, r, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.rect(ux - r, uy - r, r * 2, r * 2);
          ctx.fill();
          ctx.stroke();
        }

        // Tiny amber dot badge for reassigned units
        if (badge.badge === 'reassigned') {
          ctx.fillStyle = '#fbbf24';
          ctx.beginPath();
          ctx.arc(ux + r - 1, uy - r + 1, 2.5, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.fillStyle = '#e6ece8';
        ctx.font = `600 ${compact ? 8 : 9.5}px "IBM Plex Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(unitTypeGlyph(unit.type), ux, uy + 0.5);
        ctx.restore();
      }
    }

    // Initial ignition origin marker
    if (grid.initialIgnition && !compact) {
      const ix = toCanvasX(grid.initialIgnition.x + 0.5);
      const iy = toCanvasY(grid.initialIgnition.y + 0.5);
      ctx.strokeStyle = 'rgba(255, 224, 150, 0.92)';
      ctx.lineWidth = 1.4;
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
        toCanvasX(selectedCell.x),
        toCanvasY(selectedCell.y),
        cellPx,
        cellPx
      );
    }

    // Hover crosshair
    if (hoverPt && !compact) {
      ctx.strokeStyle = 'rgba(230, 236, 232, 0.72)';
      ctx.lineWidth = 1;
      ctx.strokeRect(toCanvasX(hoverPt.x), toCanvasY(hoverPt.y), cellPx, cellPx);
    }

    ctx.restore();

    // Outer frame border
    ctx.strokeStyle = '#2e4238';
    ctx.lineWidth = 1;
    ctx.strokeRect(ox + 0.5, oy + 0.5, mapSize - 1, mapSize - 1);

    // Metric coordinate rulers (0 - 6.4 km) respecting active zoom/pan
    if (showRulers && !compact) {
      ctx.fillStyle = '#687c71';
      ctx.font = '500 9.5px "IBM Plex Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      for (let g = 0; g <= 64; g += 16) {
        const px = toCanvasX(g);
        if (px >= ox - 2 && px <= ox + mapSize + 2) {
          ctx.fillText(`${(g * 0.1).toFixed(1)}`, px, oy + mapSize + 6);
        }
      }
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      for (let g = 0; g <= 64; g += 16) {
        const py = toCanvasY(g);
        if (py >= oy - 2 && py <= oy + mapSize + 2) {
          ctx.fillText(`${(g * 0.1).toFixed(1)}`, ox - 5, py + 2);
        }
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
    monitoredAssets,
    showAgentPaths,
    showPriorityTargets,
    showAssets,
    showEnvelopeOverlay,
    perimeterMask,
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
    zoom,
    pan,
  ]);

  function pointerToCell(e: React.MouseEvent<HTMLCanvasElement>): GridPoint | null {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const mapW = rect.width - rulerMargin;
    const px = (e.clientX - rect.left - rulerMargin - pan.x) / zoom;
    const py = (e.clientY - rect.top - pan.y) / zoom;
    if (px < 0 || py < 0 || px >= mapW || py >= mapW) return null;
    const x = Math.max(0, Math.min(GRID_SIZE - 1, Math.floor((px / mapW) * GRID_SIZE)));
    const y = Math.max(0, Math.min(GRID_SIZE - 1, Math.floor((py / mapW) * GRID_SIZE)));
    return { x, y };
  }

  const hoverIdx = hoverPt ? idx(hoverPt.x, hoverPt.y) : null;
  const hoverAsset = hoverPt && showAssets && monitoredAssets
    ? monitoredAssets.find((a) => a.asset.gridCell.x === hoverPt.x && a.asset.gridCell.y === hoverPt.y) ?? null
    : null;

  return (
    <div ref={containerRef} className="w-full">
      <div className="relative flex justify-center">
        {enableZoomPan && !compact && (
          <div className="absolute right-2 top-2 z-10 flex items-center gap-1 border border-[#213029] bg-[#0b110f]/95 p-1">
            <button
              type="button"
              onClick={() => handleZoomChange(-0.5)}
              disabled={zoom <= 1}
              aria-label="Zoom out"
              className="p-1 text-[#98aba0] hover:text-[#e6ece8] disabled:opacity-35 cursor-pointer"
            >
              <Minus className="h-3 w-3" />
            </button>
            <span className="px-1.5 font-mono text-[10px] text-[#e6ece8] tabular-nums">
              {zoom.toFixed(1)}×
            </span>
            <button
              type="button"
              onClick={() => handleZoomChange(0.5)}
              disabled={zoom >= 4}
              aria-label="Zoom in"
              className="p-1 text-[#98aba0] hover:text-[#e6ece8] disabled:opacity-35 cursor-pointer"
            >
              <Plus className="h-3 w-3" />
            </button>
            {zoom > 1 && (
              <button
                type="button"
                onClick={resetView}
                aria-label="Reset zoom"
                className="p-1 text-[#42b87e] hover:text-[#66d19a] cursor-pointer"
              >
                <Maximize2 className="h-3 w-3" />
              </button>
            )}
          </div>
        )}
        <canvas
          ref={canvasRef}
          className={
            zoom > 1 && tool === 'inspect'
              ? 'cursor-grab active:cursor-grabbing'
              : tool === 'inspect'
                ? 'cursor-crosshair'
                : 'cursor-cell'
          }
          onWheel={(e) => {
            if (!enableZoomPan) return;
            e.preventDefault();
            handleZoomChange(e.deltaY < 0 ? 0.5 : -0.5);
          }}
          onMouseDown={(e) => {
            if (enableZoomPan && zoom > 1 && tool === 'inspect') {
              panDragRef.current = {
                startX: e.clientX,
                startY: e.clientY,
                origX: pan.x,
                origY: pan.y,
              };
            }
            const pt = pointerToCell(e);
            if (!pt) return;
            isDrawingRef.current = tool === 'firebreak' || tool === 'clear_break' || tool === 'ignite';
            if (!panDragRef.current) {
              onCellInteract?.(pt, tool);
            }
          }}
          onMouseMove={(e) => {
            if (panDragRef.current) {
              const parentW = containerRef.current?.clientWidth || 560;
              const logicalSize = Math.max(260, Math.min(parentW, compact ? 460 : 660));
              const mapSize = logicalSize - rulerMargin;
              const dx = e.clientX - panDragRef.current.startX;
              const dy = e.clientY - panDragRef.current.startY;
              setPan(
                clampPan(
                  { x: panDragRef.current.origX + dx, y: panDragRef.current.origY + dy },
                  zoom,
                  mapSize
                )
              );
              return;
            }
            const pt = pointerToCell(e);
            setHoverPt(pt);
            onCellHover?.(pt);
            if (isDrawingRef.current && pt && (tool === 'firebreak' || tool === 'clear_break')) {
              onCellInteract?.(pt, tool);
            }
          }}
          onMouseUp={(e) => {
            if (panDragRef.current) {
              const moved =
                Math.abs(e.clientX - panDragRef.current.startX) +
                Math.abs(e.clientY - panDragRef.current.startY);
              panDragRef.current = null;
              if (moved < 4) {
                const pt = pointerToCell(e);
                if (pt) onCellInteract?.(pt, tool);
              }
            }
            isDrawingRef.current = false;
          }}
          onMouseLeave={() => {
            panDragRef.current = null;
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
                {hoverAsset ? ` · [${hoverAsset.asset.name}: ${hoverAsset.threatLevel.toUpperCase()}]` : ''}
              </span>
              <span>
                {cellStateLabel(grid.states[hoverIdx])} · {vegetationLabel(grid.vegetation[hoverIdx])} ·{' '}
                {Math.max(0, grid.elevation[hoverIdx] + params.terrainElevationOffsetM)} m ·{' '}
                {getCellSlopeDeg(grid.elevation, hoverPt.x, hoverPt.y)}° ·{' '}
                Moist {Math.round(getEffectiveCellMoisturePct(grid, params, hoverPt.x, hoverPt.y))}% ·{' '}
                P(ign) {Math.round((grid.lastIgnitionProb[hoverIdx] ?? 0) * 100)}%
              </span>
            </>
          ) : (
            <>
              <span>
                Domain: 64 × 64 cells (40.96 km² · Synthetic terrain &amp; fuel{zoom > 1 ? ` · Zoom ${zoom.toFixed(1)}× (drag to pan)` : ''})
              </span>
              <span>Hover any cell for state, elevation, slope, moisture &amp; ignition probability</span>
            </>
          )}
        </div>
      )}
    </div>
  );
}
