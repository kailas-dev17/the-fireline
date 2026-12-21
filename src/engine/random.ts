/**
 * Deterministic seeded PRNG utilities ensuring identical initial conditions
 * and seeds produce reproducible wildfire simulation sequences.
 */

export interface SeededRngState {
  state: number;
  next: () => number;
}

/**
 * Normalizes a numeric seed to a non-zero unsigned 32-bit integer.
 * Non-finite inputs and 0 both map to the default seed 104729.
 */
export function normalizeSeed(seed: number): number {
  if (!Number.isFinite(seed)) return 104729;
  const intSeed = Math.floor(Math.abs(seed)) >>> 0;
  return intSeed === 0 ? 104729 : intSeed;
}

/**
 * Mulberry32 deterministic 32-bit PRNG.
 * Lightweight, fast, and identical across browser and Node runtimes.
 *
 * Engine stream derivations:
 * - Live simulation steps (src/engine/simulationState.ts):
 *     createSeededRng(normalizeSeed(state.seed) + (state.tick + 1) * 7919)
 * - Projected lookahead envelopes (src/engine/simulationEngine.ts):
 *     deriveProjectionStepSeed(grid.seed, currentTick, step) using salt 0x517cc1b7,
 *     tick prime 1000003, and step prime 7919.
 * - Note on iteration-order coupling: probabilisticCAAdapter.step consumes rng() only
 *   for unburned cells with at least one burning neighbor, so mid-run cell edits shift
 *   subsequent random draws within that tick.
 */
export function createSeededRng(seed: number): () => number {
  let a = normalizeSeed(seed);
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Deterministic 2D spatial hash mapping integer grid coordinates (ix, iy) and a
 * normalized seed to [0, 1). Used for procedural terrain, vegetation, and fuel noise
 * (via smoothNoise / fbm) — not as the live per-cell simulation step RNG.
 */
export function hash2D(ix: number, iy: number, seed: number): number {
  let n = Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(normalizeSeed(seed), 1442695041);
  n = (n ^ (n >>> 13)) >>> 0;
  n = Math.imul(n, 1274126177) >>> 0;
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

export function smoothNoise(x: number, y: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const u = fx * fx * (3 - 2 * fx);
  const v = fy * fy * (3 - 2 * fy);
  const a = hash2D(ix, iy, seed);
  const b = hash2D(ix + 1, iy, seed);
  const c = hash2D(ix, iy + 1, seed);
  const d = hash2D(ix + 1, iy + 1, seed);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}

export function fbm(x: number, y: number, seed: number, octaves = 4): number {
  let value = 0;
  let amp = 0.5;
  let freq = 1;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    value += smoothNoise(x * freq, y * freq, seed + i * 97) * amp;
    norm += amp;
    amp *= 0.5;
    freq *= 2.02;
  }
  return value / norm;
}

export function generateRandomSeed(): number {
  return Math.floor(10000 + Math.random() * 899999);
}
