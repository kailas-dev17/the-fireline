/**
 * Exact Hungarian (Kuhn-Munkres) algorithm for solving the Linear Sum Assignment Problem:
 * Find a one-to-one assignment of rows (agents) to columns (targets) minimizing total cost.
 *
 * Supports rectangular m × n matrices by padding the smaller dimension with dummy
 * zero-cost entries or using an explicit infeasibility cap.
 * Time complexity: O(max(m, n)^3).
 */
export interface HungarianResult {
  assignments: Array<{ row: number; col: number; cost: number }>;
  totalCost: number;
}

export function solveHungarianAssignment(
  costMatrix: number[][],
  maxAcceptableCost = 1e6
): HungarianResult {
  const numRows = costMatrix.length;
  if (numRows === 0) return { assignments: [], totalCost: 0 };
  const numCols = costMatrix[0]?.length ?? 0;
  if (numCols === 0) return { assignments: [], totalCost: 0 };

  const dim = Math.max(numRows, numCols);
  // Shift matrix so all entries are finite and bounded; pad dummy slots with large cost
  const BIG = maxAcceptableCost * 10;
  const a: number[][] = Array.from({ length: dim + 1 }, (_, i) =>
    Array.from({ length: dim + 1 }, (_, j) => {
      if (i === 0 || j === 0) return 0;
      const r = i - 1;
      const c = j - 1;
      if (r < numRows && c < numCols) {
        const val = costMatrix[r][c];
        return Number.isFinite(val) ? val : BIG;
      }
      // Dummy row/column assignment acts as "leave unassigned" with neutral cost
      return maxAcceptableCost;
    })
  );

  // Classic 1-indexed O(n^3) Kuhn-Munkres potentials implementation
  const u = new Array<number>(dim + 1).fill(0);
  const v = new Array<number>(dim + 1).fill(0);
  const p = new Array<number>(dim + 1).fill(0);
  const way = new Array<number>(dim + 1).fill(0);

  for (let i = 1; i <= dim; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Array<number>(dim + 1).fill(Infinity);
    const used = new Array<boolean>(dim + 1).fill(false);

    do {
      used[j0] = true;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;

      for (let j = 1; j <= dim; j++) {
        if (!used[j]) {
          const cur = a[i0][j] - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            j1 = j;
          }
        }
      }

      for (let j = 0; j <= dim; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);

    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }

  const assignments: Array<{ row: number; col: number; cost: number }> = [];
  let totalCost = 0;

  for (let j = 1; j <= dim; j++) {
    const r = p[j] - 1;
    const c = j - 1;
    if (r >= 0 && r < numRows && c >= 0 && c < numCols) {
      const cost = costMatrix[r][c];
      if (Number.isFinite(cost) && cost < maxAcceptableCost) {
        assignments.push({ row: r, col: c, cost });
        totalCost += cost;
      }
    }
  }

  assignments.sort((x, y) => x.row - y.row);
  return { assignments, totalCost };
}
