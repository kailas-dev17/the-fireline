import { idx } from '../engine/gridInit.ts';
import {
  BLACKOUT_DOMAIN_METERS,
  BLACKOUT_GRID_SIZE,
  BLACKOUT_TOTAL_CELLS,
  type GridCellCoord,
} from './types.ts';

const CELL_ID_REGEX = /^C(\d{4})$/;

/**
 * Verified grid mapping convention grounded in `src/engine/gridInit.ts`:
 *   `export function idx(x: number, y: number): number { return y * GRID_SIZE + x; }`
 *
 * Therefore cell IDs are row-major:
 *   - C0000 -> index 0    -> (x=0,  y=0)
 *   - C0001 -> index 1    -> (x=1,  y=0)
 *   - C0063 -> index 63   -> (x=63, y=0)
 *   - C0064 -> index 64   -> (x=0,  y=1)
 *   - C4095 -> index 4095 -> (x=63, y=63)
 *
 * Strict format: `C` followed by exactly 4 decimal digits in [0000, 4095].
 */
export function parseCellId(raw: string): GridCellCoord | null {
  const trimmed = raw.trim();
  const match = CELL_ID_REGEX.exec(trimmed);
  if (!match) return null;
  const index = Number(match[1]);
  if (!Number.isInteger(index) || index < 0 || index >= BLACKOUT_TOTAL_CELLS) {
    return null;
  }
  const y = Math.floor(index / BLACKOUT_GRID_SIZE);
  const x = index % BLACKOUT_GRID_SIZE;
  // Cross-check exact parity with existing FIRELINE `idx(x, y)` helper
  if (idx(x, y) !== index) {
    throw new Error(`Cell mapping mismatch for ${trimmed}: idx(${x}, ${y})=${idx(x, y)} !== ${index}`);
  }
  return { cellId: trimmed, index, x, y };
}

/**
 * Inverse mapping from (x, y) grid coordinates back to canonical BLACKOUT cell ID.
 */
export function formatCellIdFromCoords(x: number, y: number): string {
  if (
    !Number.isInteger(x) ||
    !Number.isInteger(y) ||
    x < 0 ||
    x >= BLACKOUT_GRID_SIZE ||
    y < 0 ||
    y >= BLACKOUT_GRID_SIZE
  ) {
    throw new RangeError(`Grid coordinates out of bounds: (${x}, ${y}). Expected [0..${BLACKOUT_GRID_SIZE - 1}].`);
  }
  const index = idx(x, y);
  return `C${String(index).padStart(4, '0')}`;
}

/**
 * Validates weather station Cartesian coordinates strictly against the
 * 6,400 m × 6,400 m simulation domain. Does NOT perform spatial interpolation
 * or sensor-to-cell assignment (deferred to B2+).
 */
export function validateWeatherStationCoords(
  xMeters: number | null,
  yMeters: number | null
): { valid: boolean; reason: string | null } {
  if (xMeters === null || yMeters === null) {
    return { valid: false, reason: 'Missing x_m or y_m coordinate.' };
  }
  if (!Number.isFinite(xMeters) || !Number.isFinite(yMeters)) {
    return { valid: false, reason: 'Non-finite x_m or y_m coordinate.' };
  }
  if (xMeters < 0 || xMeters > BLACKOUT_DOMAIN_METERS) {
    return {
      valid: false,
      reason: `x_m (${xMeters}) is outside domain [0, ${BLACKOUT_DOMAIN_METERS}] m.`,
    };
  }
  if (yMeters < 0 || yMeters > BLACKOUT_DOMAIN_METERS) {
    return {
      valid: false,
      reason: `y_m (${yMeters}) is outside domain [0, ${BLACKOUT_DOMAIN_METERS}] m.`,
    };
  }
  return { valid: true, reason: null };
}
