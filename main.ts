// Quiet Lattice — a nonogram solver written from scratch.
//
// Approach, in layers of increasing strength:
//   1. Exact line solver: for one line, a prefix/suffix dynamic program over
//      the clue blocks decides, for every cell, whether it can be filled and
//      whether it can be empty in some placement consistent with the known
//      cells. Cells forced one way in all placements are fixed.
//   2. Propagation to a fixed point: a queue of dirty lines; when a line
//      changes a cell, the crossing lines become dirty. Propagation is
//      incremental: a trial that changes one cell seeds only that cell's row
//      and column, so a probe/search step costs a handful of line solves.
//   3. Probing: when propagation stalls, each unknown cell of the most
//      constrained line (fewest unknowns) is tried filled and empty; a side
//      that contradicts fixes the cell to the other value.
//   4. Backtracking search with propagation, capped by a FIXED node budget
//      counted in work (nodes / probe attempts), never in wall-clock time.
//   5. Gibbs annealing (the workhorse for large random puzzles, where line
//      solving fixes almost nothing): rows always satisfy their clues; the
//      cost is the sum over columns of the aligned-runs cost. In each sweep
//      every row is resampled from a Boltzmann distribution over its
//      placements, weighted by how each cell would change its column's cost
//      (a weighted placement DP). Temperature decays geometrically within
//      each cycle; a cycle with no improvement restores the best grid.
//   6. Fallback: write the best grid found so far (unknowns as '.').
//
// Deterministic: fixed iteration order everywhere, a fixed-seed PRNG, no
// clock, no randomness from the environment. Only node:fs / node:path.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Cell states (propagation grid).
const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total work budgets for the whole set, counted in work, never in time.
const TOTAL_NODE_BUDGET = 12000;
const TOTAL_STEP_BUDGET = 160000;

let nodesUsed = 0;
let stepsUsed = 0;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (line: string): number[] => {
    const t = line.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]!));
  const cols: number[][] = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]!));
  return { width, height, rows, cols };
}

/** Deterministic PRNG (mulberry32) with a fixed seed. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Reused DP scratch (single-threaded; the solvers are never re-entered).
let p2buf = new Uint8Array(8192);
let s2buf = new Uint8Array(8192);
let fillBuf = new Uint8Array(128);
let sufBuf = new Float64Array(8192);
let wFBuf = new Float64Array(8192);
let wPref = new Float64Array(256);

/**
 * Exact line solve. `cells` holds UNKNOWN/EMPTY/FILLED for a line of length
 * n with clue `blocks`. Mutates `cells` in place, fixing every cell that has
 * the same value in all consistent placements.
 * Returns -1 on contradiction (no consistent placement), else the number of
 * cells changed.
 */
function solveLine(cells: Int8Array, n: number, blocks: number[]): number {
  const m = blocks.length;
  const stride = m + 1;
  const need = (n + 1) * stride;
  if (need > p2buf.length) {
    const size = need * 2;
    p2buf = new Uint8Array(size);
    s2buf = new Uint8Array(size);
  }
  if (n > fillBuf.length) fillBuf = new Uint8Array(n * 2);
  const p2 = p2buf;
  const s2 = s2buf;
  p2.fill(0, 0, need);
  s2.fill(0, 0, need);
  // P2[i][j]: the first j blocks fit inside cells 0..i-1.
  p2[0] = 1;
  for (let i = 1; i <= n; i++) {
    p2[i * stride] = cells[i - 1] !== FILLED && p2[(i - 1) * stride] ? 1 : 0;
  }
  for (let j = 1; j <= m; j++) {
    const c = blocks[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (cells[i - 1] !== FILLED && p2[(i - 1) * stride + j]) v = 1;
      if (v === 0 && i >= c) {
        let ok = true;
        for (let k = i - c; k < i; k++) {
          if (cells[k] === EMPTY) { ok = false; break; }
        }
        const before = i - c - 1;
        const preOk = before < 0 ? j - 1 === 0 : p2[before * stride + j - 1] === 1;
        if (ok && (i - c === 0 || cells[i - c - 1] !== FILLED) && preOk) v = 1;
      }
      p2[i * stride + j] = v;
    }
  }
  // S2[i][j]: the last j blocks fit inside cells i..n-1.
  s2[n * stride] = 1;
  for (let i = n - 1; i >= 0; i--) {
    s2[i * stride] = cells[i] !== FILLED && s2[(i + 1) * stride] ? 1 : 0;
  }
  for (let j = 1; j <= m; j++) {
    const c = blocks[m - j]!;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (cells[i] !== FILLED && s2[(i + 1) * stride + j]) v = 1;
      if (v === 0 && i + c <= n) {
        let ok = true;
        for (let k = i; k < i + c; k++) {
          if (cells[k] === EMPTY) { ok = false; break; }
        }
        const after = i + c + 1;
        const postOk = after > n ? j - 1 === 0 : s2[after * stride + j - 1] === 1;
        if (ok && (i + c === n || cells[i + c] !== FILLED) && postOk) v = 1;
      }
      s2[i * stride + j] = v;
    }
  }
  if (p2[n * stride + m] === 0) return -1;

  // canFill[x]: some block can cover x in a consistent placement.
  fillBuf.fill(0, 0, n);
  for (let j = 0; j < m; j++) {
    const c = blocks[j]!;
    for (let s = 0; s + c <= n; s++) {
      let ok = true;
      for (let k = s; k < s + c; k++) {
        if (cells[k] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      if (s > 0 && cells[s - 1] === FILLED) continue;
      if (s + c < n && cells[s + c] === FILLED) continue;
      if (s > 0 && p2[(s - 1) * stride + j] === 0) continue;
      if (s === 0 && j !== 0) continue;
      if (s + c < n && s2[(s + c + 1) * stride + (m - j - 1)] === 0) continue;
      if (s + c === n && m - j - 1 !== 0) continue;
      for (let k = s; k < s + c; k++) fillBuf[k] = 1;
    }
  }

  let changed = 0;
  for (let x = 0; x < n; x++) {
    const cur = cells[x]!;
    if (cur !== UNKNOWN) continue;
    // Can this cell be empty? Split the blocks around it.
    let canEmpty = false;
    for (let j = 0; j <= m; j++) {
      if (p2[x * stride + j] && s2[(x + 1) * stride + (m - j)]) { canEmpty = true; break; }
    }
    const canFill = fillBuf[x] === 1;
    if (!canFill && !canEmpty) return -1;
    if (canFill && !canEmpty) { cells[x] = FILLED; changed++; }
    else if (!canFill && canEmpty) { cells[x] = EMPTY; changed++; }
  }
  return changed;
}

// Scratch line buffer, grown on demand.
let lineBuf = new Int8Array(128);
function lineOf(grid: Int8Array, p: Puzzle, isRow: boolean, idx: number, len: number): Int8Array {
  if (lineBuf.length < len) lineBuf = new Int8Array(len * 2);
  if (isRow) {
    for (let x = 0; x < len; x++) lineBuf[x] = grid[idx * p.width + x]!;
  } else {
    for (let y = 0; y < len; y++) lineBuf[y] = grid[y * p.width + idx]!;
  }
  return lineBuf;
}

function writeLine(grid: Int8Array, p: Puzzle, isRow: boolean, idx: number, len: number): number[] {
  const changedCells: number[] = [];
  if (isRow) {
    for (let x = 0; x < len; x++) {
      const v = lineBuf[x]!;
      const pos = idx * p.width + x;
      if (grid[pos] !== v) { grid[pos] = v; changedCells.push(x); }
    }
  } else {
    for (let y = 0; y < len; y++) {
      const v = lineBuf[y]!;
      const pos = y * p.width + idx;
      if (grid[pos] !== v) { grid[pos] = v; changedCells.push(y); }
    }
  }
  return changedCells;
}

/**
 * Propagate a grid to a fixed point. Returns 0 ok, -1 contradiction.
 * `seedPos` is the flat index of the single cell that changed since this
 * grid was last at a fixed point (only its row and column start dirty);
 * pass -1 to start with every line dirty (first pass on a fresh grid).
 */
function propagate(grid: Int8Array, p: Puzzle, seedPos: number): number {
  const { width: w, height: h } = p;
  const dirtyRow = new Uint8Array(h);
  const dirtyCol = new Uint8Array(w);
  const stack: number[] = [];
  if (seedPos < 0) {
    for (let y = 0; y < h; y++) { dirtyRow[y] = 1; stack.push(y); }
    for (let x = 0; x < w; x++) { dirtyCol[x] = 1; stack.push(h + x); }
  } else {
    const y = Math.floor(seedPos / w);
    const x = seedPos - y * w;
    dirtyRow[y] = 1;
    dirtyCol[x] = 1;
    stack.push(y, h + x);
  }
  while (stack.length > 0) {
    const id = stack.pop()!;
    const isRow = id < h;
    const idx = isRow ? id : id - h;
    if (isRow) dirtyRow[idx] = 0; else dirtyCol[idx] = 0;
    const len = isRow ? w : h;
    const blocks = isRow ? p.rows[idx]! : p.cols[idx]!;
    const line = lineOf(grid, p, isRow, idx, len);
    const res = solveLine(line, len, blocks);
    if (res < 0) return -1;
    if (res > 0) {
      const changed = writeLine(grid, p, isRow, idx, len);
      for (const c of changed) {
        if (isRow) {
          if (!dirtyCol[c]) { dirtyCol[c] = 1; stack.push(h + c); }
        } else {
          if (!dirtyRow[c]) { dirtyRow[c] = 1; stack.push(c); }
        }
      }
    }
  }
  return 0;
}

function unknownsLeft(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/** The line with the fewest unknown cells (rows first on ties), with its unknowns. */
function mostConstrainedLine(grid: Int8Array, p: Puzzle): { isRow: boolean; idx: number; unknowns: number[] } | null {
  let best: { isRow: boolean; idx: number; unknowns: number[] } | null = null;
  let bestCount = Infinity;
  for (let y = 0; y < p.height; y++) {
    const line = lineOf(grid, p, true, y, p.width);
    const unknowns: number[] = [];
    for (let x = 0; x < p.width; x++) if (line[x] === UNKNOWN) unknowns.push(x);
    if (unknowns.length > 0 && unknowns.length < bestCount) {
      bestCount = unknowns.length;
      best = { isRow: true, idx: y, unknowns };
    }
  }
  for (let x = 0; x < p.width; x++) {
    const line = lineOf(grid, p, false, x, p.height);
    const unknowns: number[] = [];
    for (let y = 0; y < p.height; y++) if (line[y] === UNKNOWN) unknowns.push(y);
    if (unknowns.length > 0 && unknowns.length < bestCount) {
      bestCount = unknowns.length;
      best = { isRow: false, idx: x, unknowns };
    }
  }
  return best;
}

/**
 * Probing: returns 1 if a cell was forced (caller should re-probe),
 * 0 if no probe forced anything, -1 if the work budget is spent.
 */
function probeRound(grid: Int8Array, p: Puzzle, budget: number): number {
  const pick = mostConstrainedLine(grid, p);
  if (pick === null) return 0;
  for (const u of pick.unknowns) {
    const pos = pick.isRow ? pick.idx * p.width + u : u * p.width + pick.idx;
    for (const value of [FILLED, EMPTY] as const) {
      if (nodesUsed >= budget) return -1;
      const other = value === FILLED ? EMPTY : FILLED;
      const trial = grid.slice();
      trial[pos] = value;
      nodesUsed++;
      if (propagate(trial, p, pos) < 0) {
        grid[pos] = other;
        if (propagate(grid, p, pos) < 0) return 0; // cannot happen for a solvable puzzle
        return 1;
      }
    }
  }
  return 0;
}

function search(grid: Int8Array, p: Puzzle, budget: number, depth: number, changedPos: number): Int8Array | null {
  if (nodesUsed >= budget || depth > 4000) return null;
  nodesUsed++;
  if (changedPos >= 0 && propagate(grid, p, changedPos) < 0) return null;
  if (unknownsLeft(grid) === 0) return grid;
  const pick = mostConstrainedLine(grid, p);
  if (pick === null) return grid;
  const u = pick.unknowns[0]!;
  const pos = pick.isRow ? pick.idx * p.width + u : u * p.width + pick.idx;
  for (const value of [FILLED, EMPTY] as const) {
    const trial = grid.slice();
    trial[pos] = value;
    const res = search(trial, p, budget, depth + 1, pos);
    if (res !== null) return res;
    if (nodesUsed >= budget) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Gibbs annealing over whole-row placements.
// ---------------------------------------------------------------------------

let line01 = new Uint8Array(128);

/** Aligned-runs cost of a 0/1 line: 0 iff the line satisfies its clue. */
function alignedCost(cells: Uint8Array, n: number, blocks: number[]): number {
  let cost = 0;
  let bi = 0;
  let i = 0;
  const m = blocks.length;
  while (i < n) {
    if (cells[i] === 1) {
      let len = 0;
      while (i < n && cells[i] === 1) { len++; i++; }
      if (bi < m) cost += Math.abs(len - blocks[bi]!);
      else cost += len;
      bi++;
    } else i++;
  }
  for (let j = bi; j < m; j++) cost += blocks[j]!;
  return cost;
}

function toPropGrid(g: Uint8Array): Int8Array {
  const out = new Int8Array(g.length);
  for (let i = 0; i < g.length; i++) out[i] = g[i] === 1 ? FILLED : EMPTY;
  return out;
}

/**
 * Sample a random placement for one line, consistent with the frozen cells
 * (frozen: 0 unknown, 1 must be empty, 2 must be filled), writing 0/1 into
 * `out`. Uses a suffix counting DP and a seeded RNG. Returns false if no
 * consistent placement exists.
 */
function samplePlacement(frozen: Int8Array, n: number, blocks: number[], rng: () => number, out: Uint8Array): boolean {
  const m = blocks.length;
  const stride = m + 1;
  const need = (n + 1) * stride;
  if (need > sufBuf.length) sufBuf = new Float64Array(need * 2);
  const suf = sufBuf;
  const CAP = 1e12;
  suf.fill(0, 0, need); // clear stale counts: rows beyond n must read as 0
  // suf[i][j]: number of ways to place the LAST j blocks in cells i..n-1.
  suf[n * stride] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suf[i * stride] = frozen[i] !== FILLED && suf[(i + 1) * stride] === 1 ? 1 : 0;
  }
  for (let j = 1; j <= m; j++) {
    const c = blocks[m - j]!;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (frozen[i] !== FILLED) v += suf[(i + 1) * stride + j];
      if (i + c <= n) {
        let ok = true;
        for (let k = i; k < i + c; k++) {
          if (frozen[k] === EMPTY) { ok = false; break; }
        }
        if (ok && (i + c === n || frozen[i + c] !== FILLED)) {
          const after = i + c + 1;
          v += after > n ? (j - 1 === 0 ? 1 : 0) : suf[after * stride + j - 1];
        }
      }
      suf[i * stride + j] = v > CAP ? CAP : v;
    }
  }
  if (suf[m] === 0) return false;
  out.fill(0, 0, n);
  let i = 0;
  let placed = 0;
  while (placed < m) {
    const c = blocks[placed]!;
    let wEmpty = 0;
    if (i < n && frozen[i] !== FILLED) wEmpty = suf[(i + 1) * stride + (m - placed)];
    let wBlock = 0;
    if (i + c <= n) {
      let ok = true;
      for (let k = i; k < i + c; k++) {
        if (frozen[k] === EMPTY) { ok = false; break; }
      }
      if (ok && (i + c === n || frozen[i + c] !== FILLED)) {
        const after = i + c + 1;
        wBlock = after > n ? (m - placed - 1 === 0 ? 1 : 0) : suf[after * stride + (m - placed - 1)];
      }
    }
    const total = wEmpty + wBlock;
    if (total <= 0) return false;
    if (rng() * total < wEmpty) {
      i += 1; // leave cell i empty
    } else {
      for (let k = i; k < i + c; k++) out[k] = 1;
      i += c + 1;
      placed += 1;
    }
  }
  return true;
}

/**
 * Sample a placement for one line, consistent with the frozen cells, with
 * probability proportional to exp(sum of lr[x] over filled cells x).
 * lr[x] is the log weight ratio (filled vs empty) for cell x, clamped to
 * +/-8 by the caller. Weighted forward DP + backward sampling.
 * Returns false if no consistent placement exists.
 */
function weightedSamplePlacement(frozen: Int8Array, n: number, blocks: number[], lr: Float64Array, rng: () => number, out: Uint8Array): boolean {
  const m = blocks.length;
  const stride = m + 1;
  const need = (n + 1) * stride;
  if (need > wFBuf.length) wFBuf = new Float64Array(need * 2);
  if (n + 1 > wPref.length) wPref = new Float64Array((n + 1) * 2);
  const F = wFBuf;
  F.fill(0, 0, need);
  wPref[0] = 0;
  for (let i = 0; i < n; i++) wPref[i + 1] = wPref[i] + lr[i]!;
  // F[i][j]: total weight of placements of the first j blocks in cells 0..i-1.
  F[0] = 1;
  for (let i = 1; i <= n; i++) {
    F[i * stride] = frozen[i - 1] !== FILLED ? F[(i - 1) * stride] : 0;
    for (let j = 1; j <= m; j++) {
      let v = 0;
      if (frozen[i - 1] !== FILLED) v += F[(i - 1) * stride + j];
      const c = blocks[j - 1]!;
      if (i >= c) {
        let ok = true;
        for (let k = i - c; k < i; k++) {
          if (frozen[k] === EMPTY) { ok = false; break; }
        }
        if (ok && (i - c === 0 || frozen[i - c - 1] !== FILLED)) {
          const before = i - c - 1;
          const prev = before < 0 ? (j - 1 === 0 ? 1 : 0) : F[before * stride + j - 1];
          v += prev * Math.exp(wPref[i]! - wPref[i - c]!);
        }
      }
      F[i * stride + j] = v;
    }
  }
  if (F[n * stride + m] === 0) return false;
  out.fill(0, 0, n);
  let i = n;
  let j = m;
  while (j > 0) {
    const c = blocks[j - 1]!;
    let wEmpty = 0;
    if (i >= 1 && frozen[i - 1] !== FILLED) wEmpty = F[(i - 1) * stride + j];
    let wBlock = 0;
    if (i >= c) {
      let ok = true;
      for (let k = i - c; k < i; k++) {
        if (frozen[k] === EMPTY) { ok = false; break; }
      }
      if (ok && (i - c === 0 || frozen[i - c - 1] !== FILLED)) {
        const before = i - c - 1;
        const prev = before < 0 ? (j - 1 === 0 ? 1 : 0) : F[before * stride + j - 1];
        wBlock = prev * Math.exp(wPref[i]! - wPref[i - c]!);
      }
    }
    const total = wEmpty + wBlock;
    if (total <= 0) return false;
    if (rng() * total < wEmpty) {
      i -= 1; // cell i-1 stays empty
    } else {
      for (let k = i - c; k < i; k++) out[k] = 1;
      i = i - c - 1;
      j -= 1;
    }
  }
  return true;
}

/**
 * Gibbs annealing: rows always satisfy their clues; the cost is the sum over
 * columns of the aligned-runs cost. Each sweep resamples every row from a
 * Boltzmann distribution over its placements, weighted by how each cell
 * would change its column's cost at the current temperature. Temperature
 * decays geometrically within each cycle; a cycle with no improvement
 * restores the best grid found. Sweep budget is counted in work.
 */
function gibbsAnneal(p: Puzzle, frozen: Int8Array, sweepBudget: number, rng: () => number): Int8Array | null {
  const { width: w, height: h } = p;
  const g = new Uint8Array(w * h);
  const colCost = new Int32Array(w);
  const rowTmp = new Uint8Array(w);
  const colTmp = new Uint8Array(h);
  const fz = new Int8Array(w);
  const lr = new Float64Array(w);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) fz[x] = frozen[y * w + x]!;
    if (!samplePlacement(fz, w, p.rows[y]!, rng, rowTmp)) return null;
    for (let x = 0; x < w; x++) g[y * w + x] = rowTmp[x]!;
  }
  const colCostOf = (x: number, setY: number, setV: number): number => {
    for (let y = 0; y < h; y++) colTmp[y] = g[y * w + x]!;
    if (setY >= 0) colTmp[setY] = setV;
    return alignedCost(colTmp, h, p.cols[x]!);
  };
  let total = 0;
  for (let x = 0; x < w; x++) { colCost[x] = colCostOf(x, -1, 0); total += colCost[x]; }
  if (total === 0) return toPropGrid(g);
  const best = new Uint8Array(g);
  let bestTotal = total;
  const CYCLE_SWEEPS = 200;
  const T0 = 3.0;
  const TEND = 0.3;
  let sweeps = 0;
  let sinceBest = 0;
  while (sweeps < sweepBudget && stepsUsed < TOTAL_STEP_BUDGET) {
    const cycPos = sweeps % CYCLE_SWEEPS;
    const T = T0 * Math.pow(TEND / T0, cycPos / CYCLE_SWEEPS);
    if (cycPos === 0 && sweeps > 0 && sinceBest >= CYCLE_SWEEPS) {
      g.set(best);
      total = 0;
      for (let x = 0; x < w; x++) { colCost[x] = colCostOf(x, -1, 0); total += colCost[x]; }
      sinceBest = 0;
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        // One of the two column costs is the current one (already known);
        // only the flipped value needs a fresh evaluation.
        let c1: number;
        let c0: number;
        if (g[y * w + x] === 1) {
          c1 = colCost[x]!;
          c0 = colCostOf(x, y, 0);
        } else {
          c0 = colCost[x]!;
          c1 = colCostOf(x, y, 1);
        }
        let v = -(c1 - c0) / T;
        if (v > 8) v = 8;
        else if (v < -8) v = -8;
        lr[x] = v;
      }
      for (let x = 0; x < w; x++) fz[x] = frozen[y * w + x]!;
      if (!weightedSamplePlacement(fz, w, p.rows[y]!, lr, rng, rowTmp)) return null;
      for (let x = 0; x < w; x++) {
        if (rowTmp[x] !== g[y * w + x]) {
          g[y * w + x] = rowTmp[x]!;
          const nc = colCostOf(x, -1, 0);
          total += nc - colCost[x]!;
          colCost[x] = nc;
        }
      }
      stepsUsed++;
    }
    sweeps++;
    if (total < bestTotal) { bestTotal = total; best.set(g); sinceBest = 0; }
    else sinceBest++;
    if (total === 0) return toPropGrid(g);
  }
  return null;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const cells = p.width * p.height;
  const grid = new Int8Array(cells);
  if (propagate(grid, p, -1) < 0) return grid;
  if (unknownsLeft(grid) === 0) return grid;

  // Probing + backtracking first: cheap for small puzzles, and bounded
  // (by node budget) for large ones. They crack the small/medium puzzles.
  const nodeBudget = Math.min(nodesUsed + 2000, TOTAL_NODE_BUDGET);
  for (;;) {
    if (unknownsLeft(grid) === 0) return grid;
    if (nodesUsed >= nodeBudget) break;
    const r = probeRound(grid, p, nodeBudget);
    if (r <= 0) break;
  }
  if (unknownsLeft(grid) > 0 && nodesUsed < nodeBudget) {
    const solved = search(grid, p, nodeBudget, 0, -1);
    if (solved !== null) return solved;
  }
  if (unknownsLeft(grid) === 0) return grid;

  // Gibbs annealing for the rest.
  const sweepBudget = cells <= 900 ? 150 : cells <= 2500 ? 300 : 400;
  let seed = 0x12345678 ^ (p.width * 1000003) ^ (p.height * 9176);
  for (const clue of p.rows) for (const v of clue) seed = (Math.imul(seed ^ v, 2654435761) >>> 0);
  for (const clue of p.cols) for (const v of clue) seed = (Math.imul(seed ^ v, 2654435761) >>> 0);
  const rng = mulberry32(seed);
  const ann = gibbsAnneal(p, grid, sweepBudget, rng);
  if (ann !== null) return ann;
  return grid;
}

function gridText(grid: Int8Array, p: Puzzle): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const solved = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(solved, puzzle));
}
