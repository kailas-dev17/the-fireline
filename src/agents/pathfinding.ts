import {
  CellState,
  GRID_SIZE,
  type GridPoint,
  type SimulationGridData,
} from '../types/fireline.ts';
import { getCellSlopeDeg, idx, inBounds } from '../engine/gridInit.ts';
import type { FirefightingAgent } from './types.ts';

const DIRS_8: { dx: number; dy: number; cost: number }[] = [
  { dx: 1, dy: 0, cost: 1 },
  { dx: -1, dy: 0, cost: 1 },
  { dx: 0, dy: 1, cost: 1 },
  { dx: 0, dy: -1, cost: 1 },
  { dx: 1, dy: 1, cost: Math.SQRT2 },
  { dx: 1, dy: -1, cost: Math.SQRT2 },
  { dx: -1, dy: 1, cost: Math.SQRT2 },
  { dx: -1, dy: -1, cost: Math.SQRT2 },
];

export function isAerialUnit(type: FirefightingAgent['type']): boolean {
  return type === 'helicopter' || type === 'air_tanker' || type === 'recon_drone';
}

/**
 * Returns traversal cost multiplier for entering cell (x, y), or Infinity if impassable.
 */
export function getCellTraversalCost(
  grid: SimulationGridData,
  agentType: FirefightingAgent['type'],
  x: number,
  y: number,
  allowGoalFire: boolean,
  goal: GridPoint
): number {
  if (!inBounds(x, y)) return Infinity;
  const i = idx(x, y);
  const st = grid.states[i];
  const isGoal = x === goal.x && y === goal.y;

  if (isAerialUnit(agentType)) {
    // Aerial units fly over water, rock, and fire
    return 1.0;
  }

  // Ground units cannot drive/walk across water barriers
  if (st === CellState.Water) return Infinity;

  // Ground units avoid entering active fire cells (except when stopping at goal perimeter)
  if (st === CellState.Burning && !(allowGoalFire && isGoal)) {
    return Infinity;
  }

  const slopeDeg = getCellSlopeDeg(grid.elevation, x, y);
  // Steep bare rock ridges are impassable to wheeled engines
  if (agentType === 'engine' && (grid.vegetation[i] === 'bare_rock' || slopeDeg > 34)) {
    return Infinity;
  }
  if (agentType === 'hotshot_crew' && slopeDeg > 48) {
    return Infinity;
  }

  // Higher slope adds modest traversal penalty
  const slopePenalty = 1 + (slopeDeg / 40) * (agentType === 'engine' ? 0.9 : 0.45);
  const roughPenalty = st === CellState.Burned ? 1.1 : st === CellState.Firebreak ? 0.92 : 1.0;
  return slopePenalty * roughPenalty;
}

/**
 * Prevents ground-agent diagonal corner-cutting when EITHER shared orthogonal
 * traversal cell (cx + dx, cy) or (cx, cy + dy) is impassable under existing
 * ground traversal rules. Aerial units fly over terrain barriers unrestricted.
 */
export function isDiagonalGroundCornerBlocked(
  grid: SimulationGridData,
  agentType: FirefightingAgent['type'],
  cx: number,
  cy: number,
  dx: number,
  dy: number,
  goal: GridPoint
): boolean {
  if (dx === 0 || dy === 0 || isAerialUnit(agentType)) return false;
  const orthXCost = getCellTraversalCost(grid, agentType, cx + dx, cy, false, goal);
  const orthYCost = getCellTraversalCost(grid, agentType, cx, cy + dy, false, goal);
  return !Number.isFinite(orthXCost) || !Number.isFinite(orthYCost);
}

function heuristicOctile(ax: number, ay: number, bx: number, by: number): number {
  const dx = Math.abs(ax - bx);
  const dy = Math.abs(ay - by);
  return Math.max(dx, dy) + (Math.SQRT2 - 1) * Math.min(dx, dy);
}

/**
 * If a ground unit's requested target is on an impassable cell (e.g. inside a burning core
 * or water), select the closest passable perimeter staging cell within operational range.
 */
function resolveReachableGoal(
  grid: SimulationGridData,
  agentType: FirefightingAgent['type'],
  goal: GridPoint
): GridPoint {
  if (getCellTraversalCost(grid, agentType, goal.x, goal.y, false, goal) < Infinity) {
    return goal;
  }
  let best: GridPoint = goal;
  let bestDist = Infinity;
  for (let r = 1; r <= 6; r++) {
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        const nx = goal.x + dx;
        const ny = goal.y + dy;
        if (!inBounds(nx, ny)) continue;
        if (getCellTraversalCost(grid, agentType, nx, ny, false, goal) < Infinity) {
          const d = Math.hypot(dx, dy);
          if (d < bestDist) {
            bestDist = d;
            best = { x: nx, y: ny };
          }
        }
      }
    }
    if (bestDist < Infinity) return best;
  }
  return goal;
}

/**
 * 8-connected A* pathfinding across the 64 × 64 grid.
 * Returns the sequence of cells AFTER `start` up to the reachable goal.
 */
export function findPathAStar(
  grid: SimulationGridData,
  agentType: FirefightingAgent['type'],
  start: GridPoint,
  rawGoal: GridPoint,
  options?: { allowGoalFallback?: boolean }
): GridPoint[] {
  const allowGoalFallback = options?.allowGoalFallback ?? true;
  const sx = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(start.x)));
  const sy = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(start.y)));
  const clampedGoal: GridPoint = {
    x: Math.max(0, Math.min(GRID_SIZE - 1, Math.round(rawGoal.x))),
    y: Math.max(0, Math.min(GRID_SIZE - 1, Math.round(rawGoal.y))),
  };
  if (!allowGoalFallback && getCellTraversalCost(grid, agentType, clampedGoal.x, clampedGoal.y, false, clampedGoal) === Infinity) {
    return [];
  }
  const goal = allowGoalFallback ? resolveReachableGoal(grid, agentType, clampedGoal) : clampedGoal;

  if (sx === goal.x && sy === goal.y) return [];

  // Aerial fast-path straight Bresenham-like sampled line avoids heap overhead
  if (isAerialUnit(agentType)) {
    const path: GridPoint[] = [];
    const steps = Math.max(Math.abs(goal.x - sx), Math.abs(goal.y - sy));
    for (let k = 1; k <= steps; k++) {
      const t = k / steps;
      path.push({
        x: Math.round(sx + (goal.x - sx) * t),
        y: Math.round(sy + (goal.y - sy) * t),
      });
    }
    return path;
  }

  const total = GRID_SIZE * GRID_SIZE;
  const gScore = new Float32Array(total).fill(Infinity);
  const fScore = new Float32Array(total).fill(Infinity);
  const cameFrom = new Int32Array(total).fill(-1);
  const inOpen = new Uint8Array(total);
  const closed = new Uint8Array(total);

  const startIdx = idx(sx, sy);
  const goalIdx = idx(goal.x, goal.y);
  gScore[startIdx] = 0;
  fScore[startIdx] = heuristicOctile(sx, sy, goal.x, goal.y);
  const openList: number[] = [startIdx];
  inOpen[startIdx] = 1;

  let expanded = 0;
  const maxExpansions = total;

  while (openList.length > 0 && expanded < maxExpansions) {
    // Select lowest fScore node deterministically
    let bestPos = 0;
    let current = openList[0];
    let bestF = fScore[current];
    for (let i = 1; i < openList.length; i++) {
      const candidate = openList[i];
      if (fScore[candidate] < bestF - 1e-6 || (Math.abs(fScore[candidate] - bestF) <= 1e-6 && candidate < current)) {
        bestF = fScore[candidate];
        current = candidate;
        bestPos = i;
      }
    }

    if (current === goalIdx) {
      const path: GridPoint[] = [];
      let trace = current;
      while (trace !== -1 && trace !== startIdx) {
        path.push({ x: trace % GRID_SIZE, y: Math.floor(trace / GRID_SIZE) });
        trace = cameFrom[trace];
      }
      path.reverse();
      return path;
    }

    openList.splice(bestPos, 1);
    inOpen[current] = 0;
    closed[current] = 1;
    expanded++;

    const cx = current % GRID_SIZE;
    const cy = Math.floor(current / GRID_SIZE);

    for (const d of DIRS_8) {
      const nx = cx + d.dx;
      const ny = cy + d.dy;
      if (!inBounds(nx, ny)) continue;
      if (isDiagonalGroundCornerBlocked(grid, agentType, cx, cy, d.dx, d.dy, goal)) continue;
      const ni = idx(nx, ny);
      if (closed[ni]) continue;

      const cellMult = getCellTraversalCost(grid, agentType, nx, ny, false, goal);
      if (!Number.isFinite(cellMult)) continue;

      const tentativeG = gScore[current] + d.cost * cellMult;
      if (tentativeG < gScore[ni]) {
        cameFrom[ni] = current;
        gScore[ni] = tentativeG;
        fScore[ni] = tentativeG + heuristicOctile(nx, ny, goal.x, goal.y);
        if (!inOpen[ni]) {
          openList.push(ni);
          inOpen[ni] = 1;
        }
      }
    }
  }

  // Fallback: return empty path if completely disconnected
  return [];
}

export function computePathDistanceCells(start: GridPoint, path: GridPoint[]): number {
  let dist = 0;
  let prev = start;
  for (const pt of path) {
    dist += Math.hypot(pt.x - prev.x, pt.y - prev.y);
    prev = pt;
  }
  return Math.round(dist * 100) / 100;
}

export interface ReachabilityMap {
  agentType: FirefightingAgent['type'];
  start: GridPoint;
  isAerial: boolean;
  gScore: Float32Array;
  steps: Int32Array;
  cameFrom: Int32Array;
}

export interface TargetReachabilityResult {
  reachable: boolean;
  pathCost: number;
  stepCount: number;
  stagingIdx: number;
}

function buildAerialLinePath(start: GridPoint, goal: GridPoint): GridPoint[] {
  const sx = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(start.x)));
  const sy = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(start.y)));
  const gx = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(goal.x)));
  const gy = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(goal.y)));
  if (sx === gx && sy === gy) return [];
  const path: GridPoint[] = [];
  const steps = Math.max(Math.abs(gx - sx), Math.abs(gy - sy));
  for (let k = 1; k <= steps; k++) {
    const t = k / steps;
    path.push({
      x: Math.round(sx + (gx - sx) * t),
      y: Math.round(sy + (gy - sy) * t),
    });
  }
  return path;
}

/**
 * Computes a single-source terrain-weighted reachability map across the 64 × 64 grid
 * for a given agent type and starting position.
 * - Aerial units use direct flight (no heap search required).
 * - Ground units run one deterministic binary-heap Dijkstra pass (~0.15 ms)
 *   using exact terrain/slope/water/fire traversal constraints.
 */
export function computeReachabilityMap(
  grid: SimulationGridData,
  agentType: FirefightingAgent['type'],
  start: GridPoint
): ReachabilityMap {
  const sx = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(start.x)));
  const sy = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(start.y)));

  if (isAerialUnit(agentType)) {
    return {
      agentType,
      start: { x: sx, y: sy },
      isAerial: true,
      gScore: new Float32Array(0),
      steps: new Int32Array(0),
      cameFrom: new Int32Array(0),
    };
  }

  const total = GRID_SIZE * GRID_SIZE;
  const gScore = new Float32Array(total).fill(Infinity);
  const steps = new Int32Array(total).fill(-1);
  const cameFrom = new Int32Array(total).fill(-1);
  const closed = new Uint8Array(total);
  const heapPos = new Int32Array(total).fill(-1);
  const heap = new Int32Array(total);
  let heapSize = 0;

  const swapHeap = (i: number, j: number) => {
    const ni = heap[i];
    const nj = heap[j];
    heap[i] = nj;
    heap[j] = ni;
    heapPos[nj] = i;
    heapPos[ni] = j;
  };

  const siftUp = (pos: number) => {
    let i = pos;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      const ci = heap[i];
      const pi = heap[parent];
      if (
        gScore[ci] < gScore[pi] - 1e-6 ||
        (Math.abs(gScore[ci] - gScore[pi]) <= 1e-6 && ci < pi)
      ) {
        swapHeap(i, parent);
        i = parent;
      } else {
        break;
      }
    }
  };

  const siftDown = (pos: number) => {
    let i = pos;
    while (true) {
      const left = (i << 1) + 1;
      const right = left + 1;
      let smallest = i;
      if (left < heapSize) {
        const cl = heap[left];
        const cs = heap[smallest];
        if (
          gScore[cl] < gScore[cs] - 1e-6 ||
          (Math.abs(gScore[cl] - gScore[cs]) <= 1e-6 && cl < cs)
        ) {
          smallest = left;
        }
      }
      if (right < heapSize) {
        const cr = heap[right];
        const cs = heap[smallest];
        if (
          gScore[cr] < gScore[cs] - 1e-6 ||
          (Math.abs(gScore[cr] - gScore[cs]) <= 1e-6 && cr < cs)
        ) {
          smallest = right;
        }
      }
      if (smallest === i) break;
      swapHeap(i, smallest);
      i = smallest;
    }
  };

  const pushOrUpdate = (nodeIdx: number) => {
    const existing = heapPos[nodeIdx];
    if (existing !== -1) {
      siftUp(existing);
    } else {
      heap[heapSize] = nodeIdx;
      heapPos[nodeIdx] = heapSize;
      siftUp(heapSize);
      heapSize++;
    }
  };

  const popMin = (): number => {
    const top = heap[0];
    heapSize--;
    if (heapSize > 0) {
      const last = heap[heapSize];
      heap[0] = last;
      heapPos[last] = 0;
      siftDown(0);
    }
    heapPos[top] = -1;
    return top;
  };

  const startIdx = idx(sx, sy);
  const dummyGoal: GridPoint = { x: sx, y: sy };
  gScore[startIdx] = 0;
  steps[startIdx] = 0;
  pushOrUpdate(startIdx);

  while (heapSize > 0) {
    const current = popMin();
    if (closed[current]) continue;
    closed[current] = 1;

    const cx = current % GRID_SIZE;
    const cy = Math.floor(current / GRID_SIZE);
    const baseG = gScore[current];
    const baseSteps = steps[current];

    for (const d of DIRS_8) {
      const nx = cx + d.dx;
      const ny = cy + d.dy;
      if (!inBounds(nx, ny)) continue;
      if (isDiagonalGroundCornerBlocked(grid, agentType, cx, cy, d.dx, d.dy, dummyGoal)) continue;
      const ni = idx(nx, ny);
      if (closed[ni]) continue;

      const cellMult = getCellTraversalCost(grid, agentType, nx, ny, false, dummyGoal);
      if (!Number.isFinite(cellMult)) continue;

      const tentativeG = baseG + d.cost * cellMult;
      if (
        tentativeG < gScore[ni] - 1e-6 ||
        (Math.abs(tentativeG - gScore[ni]) <= 1e-6 && baseSteps + 1 < steps[ni])
      ) {
        gScore[ni] = tentativeG;
        steps[ni] = baseSteps + 1;
        cameFrom[ni] = current;
        pushOrUpdate(ni);
      }
    }
  }

  return {
    agentType,
    start: { x: sx, y: sy },
    isAerial: false,
    gScore,
    steps,
    cameFrom,
  };
}

/**
 * Evaluates whether a target cell can be reached (for ground units, via a passable
 * reachable staging cell within operationalRange; for aerial units, directly).
 */
export function evaluateTargetReachability(
  map: ReachabilityMap,
  target: GridPoint,
  operationalRange: number
): TargetReachabilityResult {
  const tx = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(target.x)));
  const ty = Math.max(0, Math.min(GRID_SIZE - 1, Math.round(target.y)));
  const targetIdx = idx(tx, ty);

  if (map.isAerial) {
    const dist = Math.hypot(tx - map.start.x, ty - map.start.y);
    const stepCount = Math.max(Math.abs(tx - map.start.x), Math.abs(ty - map.start.y));
    return {
      reachable: true,
      pathCost: dist,
      stepCount,
      stagingIdx: targetIdx,
    };
  }

  const directCost = map.gScore[targetIdx];
  if (Number.isFinite(directCost)) {
    return {
      reachable: true,
      pathCost: directCost,
      stepCount: map.steps[targetIdx],
      stagingIdx: targetIdx,
    };
  }

  // Ground units cannot enter active fire cells; select the lowest-cost reachable
  // passable perimeter staging cell strictly within operationalRange.
  const effectiveRange = Math.max(1.0, operationalRange);
  const r = Math.ceil(effectiveRange);
  let bestStagingIdx = -1;
  let bestScore = Infinity;
  let bestCost = Infinity;
  let bestSteps = Infinity;

  for (let dy = -r; dy <= r; dy++) {
    for (let dx = -r; dx <= r; dx++) {
      const d = Math.hypot(dx, dy);
      if (d > effectiveRange) continue;
      const nx = tx + dx;
      const ny = ty + dy;
      if (!inBounds(nx, ny)) continue;
      const ni = idx(nx, ny);
      const cost = map.gScore[ni];
      if (!Number.isFinite(cost)) continue;
      const score = cost + d * 0.25;
      if (
        score < bestScore - 1e-6 ||
        (Math.abs(score - bestScore) <= 1e-6 && ni < bestStagingIdx)
      ) {
        bestScore = score;
        bestCost = cost;
        bestSteps = map.steps[ni];
        bestStagingIdx = ni;
      }
    }
  }

  if (bestStagingIdx === -1) {
    return {
      reachable: false,
      pathCost: Infinity,
      stepCount: Infinity,
      stagingIdx: -1,
    };
  }

  return {
    reachable: true,
    pathCost: bestCost,
    stepCount: bestSteps,
    stagingIdx: bestStagingIdx,
  };
}

/**
 * Reconstructs the exact discrete path from a precomputed ReachabilityMap
 * without re-running A*.
 */
export function reconstructPathFromMap(
  map: ReachabilityMap,
  stagingIdx: number
): GridPoint[] {
  if (stagingIdx < 0 || stagingIdx >= GRID_SIZE * GRID_SIZE) return [];
  const gx = stagingIdx % GRID_SIZE;
  const gy = Math.floor(stagingIdx / GRID_SIZE);

  if (map.isAerial) {
    return buildAerialLinePath(map.start, { x: gx, y: gy });
  }

  const startIdx = idx(map.start.x, map.start.y);
  if (stagingIdx === startIdx) return [];
  if (!Number.isFinite(map.gScore[stagingIdx])) return [];

  const path: GridPoint[] = [];
  let trace = stagingIdx;
  let guard = 0;
  while (trace !== -1 && trace !== startIdx && guard <= GRID_SIZE * GRID_SIZE) {
    path.push({ x: trace % GRID_SIZE, y: Math.floor(trace / GRID_SIZE) });
    trace = map.cameFrom[trace];
    guard++;
  }
  if (trace !== startIdx) return [];
  path.reverse();
  return path;
}
