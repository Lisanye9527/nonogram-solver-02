// Nonogram solver: exact line solving (forward/backward DP) + propagation,
// full probing, line-placement backtracking with deterministic restarts,
// row-placement DFS, and a seeded annealing fallback. All budgets are
// counted in work units (line solves / iterations), never in wall time, so
// two runs on the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- utilities

// FNV-1a hash of a string -> 32-bit seed, purely a function of the input.
function hashText(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

// mulberry32: small deterministic PRNG. The seed always comes from the
// puzzle text, never from the clock or the environment.
function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------- line solver
//
// A line is an Int8Array of -1 (unknown), 0 (empty), 1 (filled) plus a clue
// (block lengths). Two DP tables decide everything about the line:
//   G[i][b] : the first b blocks fit inside cells [0..i) and cell i-1 is
//             empty (or i == 0); i.e. the prefix ends "cleanly".
//   S[i][b] : blocks b..k-1 fit inside cells [i..n) and cell i is empty
//             (or i == n); i.e. the suffix starts "cleanly".
// A cell can be filled iff some block can cover it with a clean prefix
// before it and a clean suffix after it; it can be empty iff some split
// of the blocks around it is clean on both sides. Both tables are built
// in O(n*k) with O(1) range checks via a prefix sum of "cell is empty".

type LineResult = {
  // forced[i]: -1 unknown, 0 forced empty, 1 forced filled; null on
  // contradiction (no placement is consistent with the known cells).
  forced: Int8Array | null;
};

const lineCache = new Map<string, LineResult>();
const LINE_CACHE_MAX = 60000;

// Scratch tables reused across calls (lineSolve is never re-entrant).
let scrG = new Uint8Array(0);
let scrS = new Uint8Array(0);
let scrT = new Uint8Array(0);
let scrP = new Uint8Array(0);
let scrZero = new Int32Array(0);
let scrSize = 0;
let scrZeroLen = 0;
function ensureScratch(n: number, k: number): void {
  const need = (n + 1) * (k + 1);
  if (need > scrSize) {
    scrSize = need;
    scrG = new Uint8Array(need);
    scrS = new Uint8Array(need);
    scrT = new Uint8Array(need);
    scrP = new Uint8Array(need);
  }
  if (n + 1 > scrZeroLen) {
    scrZeroLen = n + 1;
    scrZero = new Int32Array(n + 1);
  }
}

function lineSolveCached(clue: number[], cells: Int8Array): LineResult {
  let key = '';
  for (let i = 0; i < clue.length; i++) key += clue[i] + ',';
  key += '|';
  for (let i = 0; i < cells.length; i++) key += cells[i] + 1; // -1->0, 0->1, 1->2
  const hit = lineCache.get(key);
  if (hit !== undefined) return hit;
  const res = lineSolve(clue, cells);
  if (lineCache.size >= LINE_CACHE_MAX) lineCache.clear();
  lineCache.set(key, res);
  return res;
}

function lineSolve(clue: number[], cells: Int8Array): LineResult {
  const n = cells.length;
  const k = clue.length;
  // prefix sum of "cell is forced empty" so a range can be checked for
  // containing no empty cell in O(1).
  ensureScratch(n, k);
  const W = k + 1;
  const zeroPref = scrZero;
  for (let i = 0; i < n; i++) zeroPref[i + 1] = zeroPref[i] + (cells[i] === 0 ? 1 : 0);
  const rangeHasNoZero = (a: number, b: number): boolean => zeroPref[b] - zeroPref[a] === 0;

  // G[i][b], i in 0..n, b in 0..k. Stored flat as G[i*(k+1)+b].
  const G = scrG;
  G.fill(0, 0, (n + 1) * W);
  G[0] = 1;
  for (let i = 1; i <= n; i++) {
    if (cells[i - 1] === 1) continue; // cell i-1 must be empty for a clean end
    const row = i * W;
    const prev = (i - 1) * W;
    for (let b = 0; b <= k; b++) {
      let v = G[prev + b];
      if (!v && b > 0) {
        // block b-1 ends exactly at cell i-2
        const len = clue[b - 1]!;
        const s = i - 1 - len;
        if (s >= 0 && rangeHasNoZero(s, i - 1)) {
          if (s === 0) v = b - 1 === 0 ? 1 : 0;
          else v = G[s * W + (b - 1)];
        }
      }
      G[row + b] = v;
    }
  }
  // S[i][b], i in 0..n, b in 0..k.
  const S = scrS;
  S.fill(0, 0, (n + 1) * W);
  S[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    if (cells[i] === 1) continue; // cell i must be empty for a clean start
    const row = i * W;
    const next = (i + 1) * W;
    for (let b = 0; b <= k; b++) {
      let v = S[next + b];
      if (!v && b < k) {
        // block b starts exactly at cell i+1
        const len = clue[b]!;
        const t = i + 1 + len;
        if (t <= n && rangeHasNoZero(i + 1, t)) {
          if (t === n) v = b + 1 === k ? 1 : 0;
          else v = S[t * W + (b + 1)];
        }
      }
      S[row + b] = v;
    }
  }

  // T[i][b]: blocks b..k-1 fit inside cells [i..n) with no cleanliness
  // requirement on cell i (the first block may start exactly at i).
  // T[i][b] = S[i][b] (cell i empty) or block b starts at i.
  const T = scrT;
  for (let i = n; i >= 0; i--) {
    for (let b = 0; b <= k; b++) {
      let v = S[i * W + b];
      if (!v && b < k) {
        const len = clue[b]!;
        const t = i + len;
        if (t <= n && rangeHasNoZero(i, t)) {
          if (t === n) v = b + 1 === k ? 1 : 0;
          else v = S[t * W + (b + 1)];
        }
      }
      T[i * W + b] = v;
    }
  }

  // P[i][b]: the first b blocks fit inside cells [0..i) with no
  // cleanliness requirement on cell i-1 (the last block may end exactly
  // at i-1). P[i][b] = G[i][b] (cell i-1 empty) or block b-1 ends at i-1.
  const P = scrP;
  P.fill(0, 0, (n + 1) * W);
  P[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let b = 0; b <= k; b++) {
      let v = G[i * W + b];
      if (!v && b > 0) {
        const len = clue[b - 1]!;
        const s = i - len;
        if (s >= 0 && rangeHasNoZero(s, i)) {
          if (s === 0) v = b - 1 === 0 ? 1 : 0;
          else v = G[s * W + (b - 1)];
        }
      }
      P[i * W + b] = v;
    }
  }

  // Feasibility: either the whole line ends cleanly, or the last block
  // ends exactly at the last cell.
  let feasible = G[n * W + k] === 1;
  if (!feasible && k > 0) {
    const len = clue[k - 1]!;
    const s = n - len;
    if (s >= 0 && rangeHasNoZero(s, n)) {
      feasible = s === 0 ? k - 1 === 0 : G[s * W + (k - 1)] === 1;
    }
  }
  if (!feasible) return { forced: null };

  const forced = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    if (cells[i] !== -1) {
      forced[i] = cells[i];
      continue;
    }
    // can this cell be empty? split blocks around it: any completable
    // prefix before it (the last prefix block may end right at i-1)
    // and any completable suffix after it (the next block may start
    // right at i+1).
    let canEmpty = false;
    for (let b = 0; b <= k; b++) {
      if (P[i * W + b] === 1 && T[(i + 1) * W + b] === 1) {
        canEmpty = true;
        break;
      }
    }
    // can this cell be filled? some block covers it.
    let canFill = false;
    for (let b = 0; b < k && !canFill; b++) {
      const len = clue[b]!;
      const sMin = Math.max(0, i - len + 1);
      const sMax = Math.min(i, n - len);
      for (let s = sMin; s <= sMax; s++) {
        const e = s + len;
        if (!rangeHasNoZero(s, e)) continue;
        if ((s === 0 ? b === 0 : G[s * W + b] === 1) && (e === n ? b + 1 === k : S[e * W + (b + 1)] === 1)) {
          canFill = true;
          break;
        }
      }
    }
    if (canFill && !canEmpty) forced[i] = 1;
    else if (canEmpty && !canFill) forced[i] = 0;
    else forced[i] = -1; // both possible (canFill && canEmpty); neither
    // impossible here because feasibility was established.
  }

  return { forced };
}

// Enumerate every placement of a line consistent with the known cells.
// Each placement is an Int8Array of 0/1 of the line length. Stops after
// `limit` placements have been emitted. Deterministic order: blocks are
// placed left to right, starts increasing.
function enumPlacements(
  clue: number[],
  cells: Int8Array,
  limit: number,
  out: Int8Array[],
): void {
  const n = cells.length;
  const k = clue.length;
  const cur = new Int8Array(n);
  // suffix minima: minimum cells needed for blocks b..k-1 (blocks + gaps)
  const need = new Int32Array(k + 1);
  for (let b = k - 1; b >= 0; b--) need[b] = need[b + 1] + clue[b]! + (b + 1 < k ? 1 : 0);
  const rec = (b: number, pos: number): void => {
    if (out.length >= limit) return;
    if (b === k) {
      // all remaining cells must be empty-able
      for (let i = pos; i < n; i++) if (cells[i] === 1) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[b]!;
    const lastStart = n - need[b];
    for (let s = pos; s <= lastStart; s++) {
      if (out.length >= limit) return;
      // cells [pos..s) must be empty-able
      let ok = true;
      for (let i = pos; i < s; i++) if (cells[i] === 1) { ok = false; break; }
      if (!ok) break; // a filled cell before s can never be skipped
      for (let i = s; i < s + len; i++) if (cells[i] === 0) { ok = false; break; }
      if (!ok) continue;
      // the separator cell right after the block must be empty-able
      // (a filled cell there would merge into this block)
      if (s + len < n && cells[s + len] === 1) continue;
      for (let i = s; i < s + len; i++) cur[i] = 1;
      rec(b + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = 0;
      if (cells[s] === 1) break; // a filled cell at s must be covered by this block
    }
  };
  rec(0, 0);
}

// ------------------------------------------------------------------- solver
//
// Grid: row-major Int8Array, -1 unknown, 0 empty, 1 filled.

type Budget = {
  lineSolves: number; // line solves performed so far (shared counter)
  lineSolveCap: number; // hard cap for this phase
  nodes: number; // search nodes visited
  nodeCap: number;
  spent(): boolean;
};

function newBudget(lineSolveCap: number, nodeCap: number): Budget {
  const b: Budget = {
    lineSolves: 0,
    lineSolveCap,
    nodes: 0,
    nodeCap,
    spent(): boolean {
      return (
        b.lineSolves >= b.lineSolveCap ||
        b.nodes >= b.nodeCap ||
        GLOBAL.lineSolves >= GLOBAL.lineSolveCap ||
        GLOBAL.nodes >= GLOBAL.nodeCap
      );
    },
  };
  return b;
}

class Solver {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  grid: Int8Array;
  budget: Budget;
  rng: () => number;
  lineBuf: Int8Array; // scratch line, length max(W, H)
  rowDirty: Uint8Array;
  colDirty: Uint8Array;

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][], budget: Budget, rng: () => number) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.grid = new Int8Array(W * H).fill(-1);
    this.budget = budget;
    this.rng = rng;
    this.lineBuf = new Int8Array(Math.max(W, H));
    this.rowDirty = new Uint8Array(H);
    this.colDirty = new Uint8Array(W);
  }

  // Solve one line in place on the grid; returns the number of newly set
  // cells, or -1 on contradiction. Uses the cache.
  solveRow(y: number): number {
    const W = this.W;
    const off = y * W;
    for (let x = 0; x < W; x++) this.lineBuf[x] = this.grid[off + x];
    const line = this.lineBuf.subarray(0, W);
    this.budget.lineSolves++;
    GLOBAL.lineSolves++;
    const res = lineSolveCached(this.rowClues[y]!, line);
    if (res.forced === null) return -1;
    let set = 0;
    for (let x = 0; x < W; x++) {
      const f = res.forced[x]!;
      if (f !== -1 && this.grid[off + x] === -1) {
        this.grid[off + x] = f;
        this.colDirty[x] = 1;
        set++;
      }
    }
    return set;
  }

  solveCol(x: number): number {
    const W = this.W;
    const H = this.H;
    for (let y = 0; y < H; y++) this.lineBuf[y] = this.grid[y * W + x];
    const line = this.lineBuf.subarray(0, H);
    this.budget.lineSolves++;
    GLOBAL.lineSolves++;
    const res = lineSolveCached(this.colClues[x]!, line);
    if (res.forced === null) return -1;
    let set = 0;
    for (let y = 0; y < H; y++) {
      const f = res.forced[y]!;
      if (f !== -1 && this.grid[y * W + x] === -1) {
        this.grid[y * W + x] = f;
        this.rowDirty[y] = 1;
        set++;
      }
    }
    return set;
  }

  // Propagate every dirty line to a fixpoint. Returns false on
  // contradiction. `seedAll` marks every line dirty first.
  propagate(seedAll: boolean): boolean {
    if (seedAll) {
      this.rowDirty.fill(1);
      this.colDirty.fill(1);
    }
    for (;;) {
      let progress = false;
      for (let y = 0; y < this.H; y++) {
        if (!this.rowDirty[y]) continue;
        this.rowDirty[y] = 0;
        const r = this.solveRow(y);
        if (r < 0) return false;
        if (r > 0) progress = true;
        if (this.budget.spent()) return true; // budget out: keep partial state
      }
      for (let x = 0; x < this.W; x++) {
        if (!this.colDirty[x]) continue;
        this.colDirty[x] = 0;
        const r = this.solveCol(x);
        if (r < 0) return false;
        if (r > 0) progress = true;
        if (this.budget.spent()) return true;
      }
      if (!progress) return true;
      if (this.budget.spent()) return true;
    }
  }

  unknownCount(): number {
    let n = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === -1) n++;
    return n;
  }

  isSolved(): boolean {
    return this.unknownCount() === 0;
  }

  // Extract a row / column into a fresh array (for probing / branching).
  rowLine(y: number): Int8Array {
    return this.grid.slice(y * this.W, (y + 1) * this.W);
  }
  colLine(x: number): Int8Array {
    const out = new Int8Array(this.H);
    for (let y = 0; y < this.H; y++) out[y] = this.grid[y * this.W + x];
    return out;
  }

  // Try setting one cell to v and propagating on a scratch copy.
  // Returns 'ok' (no contradiction, propagation done), 'contra', or
  // 'budget' (budget ran out before a conclusion).
  trial(x: number, y: number, v: number): 'ok' | 'contra' | 'budget' {
    const saved = this.grid.slice();
    const savedBudget = this.budget.lineSolves;
    this.grid[y * this.W + x] = v;
    this.rowDirty.fill(0);
    this.colDirty.fill(0);
    this.rowDirty[y] = 1;
    this.colDirty[x] = 1;
    const ok = this.propagate(false);
    const spent = this.budget.spent();
    const result: 'ok' | 'contra' | 'budget' = !ok ? 'contra' : spent ? 'budget' : 'ok';
    this.grid = saved;
    // A trial that hit the budget still consumed work; keep the count.
    // (Restoring the grid only; the budget stays spent.)
    void savedBudget;
    return result;
  }
}

// Full probing: for every unknown cell on the given lines, try both
// values; a contradiction forces the other value. Returns the number
// of cells forced, or -1 if the grid itself is contradictory. Stops
// when the line-solve count reaches `cap`.
function probeLines(s: Solver, lines: [boolean, number][], cap: number): number {
  let forced = 0;
  for (const [isRow, idx] of lines) {
    if (s.budget.spent() || s.budget.lineSolves >= cap) break;
    const line = isRow ? s.rowLine(idx) : s.colLine(idx);
    const len = line.length;
    for (let i = 0; i < len; i++) {
      if (s.budget.spent() || s.budget.lineSolves >= cap) break;
      if (line[i] !== -1) continue;
      const x = isRow ? i : idx;
      const y = isRow ? idx : i;
      if (s.grid[y * s.W + x] !== -1) continue; // already forced meanwhile
      const r0 = s.trial(x, y, 0);
      if (r0 === 'contra') {
        s.grid[y * s.W + x] = 1;
        s.rowDirty[y] = 1;
        s.colDirty[x] = 1;
        forced++;
        if (!s.propagate(false)) return -1;
        line[i] = 1;
        continue;
      }
      const r1 = s.trial(x, y, 1);
      if (r1 === 'contra') {
        s.grid[y * s.W + x] = 0;
        s.rowDirty[y] = 1;
        s.colDirty[x] = 1;
        forced++;
        if (!s.propagate(false)) return -1;
        line[i] = 0;
      }
    }
  }
  return forced;
}

// Pick the unsolved line with the fewest unknown cells (a cheap proxy
// for fewest placements) and enumerate its placements (cap 32).
// Returns null when no line has unknowns or the budget is spent.
function pickBranchLine(s: Solver): { isRow: boolean; idx: number; placements: Int8Array[] } | null {
  let bestIsRow = true;
  let bestIdx = -1;
  let bestUnk = Infinity;
  for (let y = 0; y < s.H; y++) {
    const off = y * s.W;
    let unk = 0;
    for (let x = 0; x < s.W; x++) if (s.grid[off + x] === -1) unk++;
    if (unk > 0 && unk < bestUnk) {
      bestUnk = unk;
      bestIsRow = true;
      bestIdx = y;
    }
  }
  for (let x = 0; x < s.W; x++) {
    let unk = 0;
    for (let y = 0; y < s.H; y++) if (s.grid[y * s.W + x] === -1) unk++;
    if (unk > 0 && unk < bestUnk) {
      bestUnk = unk;
      bestIsRow = false;
      bestIdx = x;
    }
  }
  if (bestIdx < 0) return null;
  const line = bestIsRow ? s.rowLine(bestIdx) : s.colLine(bestIdx);
  const clue = bestIsRow ? s.rowClues[bestIdx]! : s.colClues[bestIdx]!;
  const placements: Int8Array[] = [];
  enumPlacements(clue, line, 9, placements);
  if (placements.length <= 1) return null;
  return { isRow: bestIsRow, idx: bestIdx, placements };
}

// Backtracking search. At each node, take the most constrained line
// (fewest unknowns). When it has only a handful of placements, branch
// on whole-line placements (strong pruning); otherwise branch on a
// single unknown cell of that line (two values, seeded order). Each
// branch is followed by propagation to a fixpoint. Returns true when
// the grid is fully solved. `order` shuffles branch order
// deterministically per restart.
function search(s: Solver, depth: number, order: (n: number, rng: () => number) => number[]): boolean {
  if (s.isSolved()) return true;
  if (s.budget.spent() || depth > 800) return false;
  s.budget.nodes++;
  GLOBAL.nodes++;
  const branch = pickBranchLine(s);
  if (branch === null) return s.isSolved();
  const saved = s.grid.slice();
  if (branch.placements.length >= 2 && branch.placements.length <= 8) {
    // whole-line branching
    const n = branch.placements.length;
    const perm = order(n, s.rng);
    for (let pi = 0; pi < n; pi++) {
      const p = branch.placements[perm[pi]!]!;
      s.grid = saved.slice();
      if (branch.isRow) {
        const off = branch.idx * s.W;
        for (let i = 0; i < s.W; i++) s.grid[off + i] = p[i]!;
      } else {
        for (let y = 0; y < s.H; y++) s.grid[y * s.W + branch.idx] = p[y]!;
      }
      s.rowDirty.fill(0);
      s.colDirty.fill(0);
      if (branch.isRow) {
        s.rowDirty[branch.idx] = 1;
        for (let x = 0; x < s.W; x++) s.colDirty[x] = 1;
      } else {
        s.colDirty[branch.idx] = 1;
        for (let y = 0; y < s.H; y++) s.rowDirty[y] = 1;
      }
      if (s.propagate(false)) {
        if (s.isSolved()) return true;
        if (search(s, depth + 1, order)) return true;
      }
      if (s.budget.spent()) break;
    }
    s.grid = saved;
    return false;
  }
  // single-cell branching on the first unknown cell of the line
  const line = branch.isRow ? s.rowLine(branch.idx) : s.colLine(branch.idx);
  let ci = -1;
  for (let i = 0; i < line.length; i++) if (line[i] === -1) { ci = i; break; }
  if (ci < 0) return s.isSolved();
  const x = branch.isRow ? ci : branch.idx;
  const y = branch.isRow ? branch.idx : ci;
  const perm = order(2, s.rng);
  for (let vi = 0; vi < 2; vi++) {
    const v = perm[vi]!;
    s.grid = saved.slice();
    s.grid[y * s.W + x] = v;
    s.rowDirty.fill(0);
    s.colDirty.fill(0);
    s.rowDirty[y] = 1;
    s.colDirty[x] = 1;
    if (s.propagate(false)) {
      if (s.isSolved()) return true;
      if (search(s, depth + 1, order)) return true;
    }
    if (s.budget.spent()) break;
  }
  s.grid = saved;
  return false;
}

// ---------------------------------------------------------------- row DFS
//
// Second exact method: assign rows one by one (fewest placements first)
// and check every column's assigned prefix can still be completed.
// Strong on dense puzzles where single-cell branching wanders.

// Is a partially known line (unknown cells are -1) still completable?
// Charges the solver's budget like a line solve.
function lineFeasible(s: Solver, clue: number[], cells: Int8Array): boolean {
  s.budget.lineSolves++;
  GLOBAL.lineSolves++;
  return lineSolveCached(clue, cells).forced !== null;
}

// Row DFS with a node budget. `rows` holds the current assignment per
// row index (null = unassigned). Returns true when all rows are assigned
// and every column is satisfied.
function rowDfs(
  s: Solver,
  order: number[],
  rows: (Int8Array | null)[],
  depth: number,
  colBuf: Int8Array,
): boolean {
  if (depth === order.length) {
    // every column must be exactly satisfied now
    for (let x = 0; x < s.W; x++) {
      for (let y = 0; y < s.H; y++) colBuf[y] = rows[y]![x]!;
      if (lineSolveCached(s.colClues[x]!, colBuf).forced === null) return false;
      const f = lineSolveCached(s.colClues[x]!, colBuf).forced!;
      for (let y = 0; y < s.H; y++) if (f[y] !== colBuf[y]) return false;
    }
    return true;
  }
  if (s.budget.spent()) return false;
  s.budget.nodes++;
  GLOBAL.nodes++;
  const y = order[depth]!;
  const placements: Int8Array[] = [];
  enumPlacements(s.rowClues[y]!, s.grid.slice(y * s.W, (y + 1) * s.W), 64, placements);
  // Try placements in seeded order (deterministic per restart).
  const perm: number[] = [];
  for (let i = 0; i < placements.length; i++) perm.push(i);
  for (let i = perm.length - 1; i > 0; i--) {
    const j = Math.floor(s.rng() * (i + 1));
    const t = perm[i]!;
    perm[i] = perm[j]!;
    perm[j] = t;
  }
  for (const pi of perm) {
    const p = placements[pi]!;
    rows[y] = p;
    // check every column prefix for completability
    let ok = true;
    for (let x = 0; x < s.W && ok; x++) {
      for (let yy = 0; yy < s.H; yy++) {
        const r = rows[yy];
        colBuf[yy] = r === null ? -1 : r[x]!;
      }
      if (!lineFeasible(s, s.colClues[x]!, colBuf)) ok = false;
    }
    if (ok && rowDfs(s, order, rows, depth + 1, colBuf)) return true;
    rows[y] = null;
    if (s.budget.spent()) return false;
  }
  return false;
}

// ---------------------------------------------------------------- annealing
//
// Fallback for puzzles exact search cannot crack: keep every row clue
// satisfied and minimise column mismatch by moving blocks inside rows.
// Energy of a column = sum of |actual block length - target block
// length| over aligned blocks plus a penalty per extra/missing block.
// All randomness comes from the seeded PRNG; the iteration count is the
// budget, so the result is deterministic.

function clueOfLine(cells: Int8Array, n: number, off: number, stride: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (cells[off + i * stride] === 1) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function colEnergy(actual: number[], target: number[]): number {
  let e = 0;
  const m = Math.max(actual.length, target.length);
  for (let i = 0; i < m; i++) {
    const a = i < actual.length ? actual[i]! : 0;
    const t = i < target.length ? target[i]! : 0;
    e += Math.abs(a - t) * 2 + (a === 0 || t === 0 ? 1 : 0);
  }
  return e;
}

// Build a row-valid grid: per row pick a seeded random placement.
// Annealing below does the optimisation; this only supplies a valid
// starting point.
function greedyRowValid(s: Solver): Int8Array {
  const grid = new Int8Array(s.W * s.H);
  const placements: Int8Array[] = [];
  for (let y = 0; y < s.H; y++) {
    placements.length = 0;
    const blank = new Int8Array(s.W).fill(-1);
    enumPlacements(s.rowClues[y]!, blank, 64, placements);
    const pick = placements[Math.floor(s.rng() * placements.length)]!;
    for (let x = 0; x < s.W; x++) grid[y * s.W + x] = pick[x]!;
  }
  return grid;
}

function anneal(s: Solver, iters: number, rng: () => number): Int8Array | null {
  const W = s.W;
  const H = s.H;
  let grid = greedyRowValid(s);
  const colBuf = new Int8Array(H);
  const colE = new Int32Array(W);
  const totalEnergy = (): number => {
    let t = 0;
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      colE[x] = colEnergy(clueOfLine(colBuf, H, 0, 1), s.colClues[x]!);
      t += colE[x];
    }
    return t;
  };
  let best = grid.slice();
  let bestE = totalEnergy();
  if (process.env.NONO_DEBUG === '1') console.error('anneal start energy=', bestE, 'cells=', W * H);
  if (bestE === 0) return best;
  let curE = bestE;
  // Precompute per-row block spans for moves: a move shifts one block of
  // a row by one cell left/right if the target cell is free and the row
  // stays valid (blocks keep their lengths and order).
  const rowOf = (g: Int8Array, y: number): Int8Array => g.subarray(y * W, (y + 1) * W);
  for (let it = 0; it < iters; it++) {
    // pick a random row and a random block inside it
    const y = Math.floor(rng() * H);
    const row = rowOf(grid, y);
    // find blocks in this row
    let bi = -1;
    const blocks: [number, number][] = [];
    for (let x = 0; x < W; x++) {
      if (row[x] === 1 && (x === 0 || row[x - 1] !== 1)) {
        let e = x;
        while (e + 1 < W && row[e + 1] === 1) e++;
        blocks.push([x, e]);
      }
    }
    if (blocks.length === 0) continue;
    bi = Math.floor(rng() * blocks.length);
    const [bs, be] = blocks[bi]!;
    const dir = rng() < 0.5 ? -1 : 1;
    const ns = bs + dir;
    const ne = be + dir;
    if (ns < 0 || ne >= W) continue;
    // target cell must be empty and the move must not merge blocks
    if (dir === 1 && row[ne] === 1) continue;
    if (dir === -1 && row[ns] === 1) continue;
    if (dir === 1 && ne + 1 < W && row[ne + 1] === 1) continue;
    if (dir === -1 && ns - 1 >= 0 && row[ns - 1] === 1) continue;
    // apply tentatively: the moved block's columns change
    const changedCols: number[] = [];
    for (let x = bs; x <= be; x++) changedCols.push(x);
    for (let x = ns; x <= ne; x++) if (x < bs || x > be) changedCols.push(x);
    const oldE: number[] = [];
    for (const x of changedCols) oldE.push(colE[x]);
    // move the block
    for (let x = bs; x <= be; x++) grid[y * W + x] = 0;
    for (let x = ns; x <= ne; x++) grid[y * W + x] = 1;
    let newSum = 0;
    let ok = true;
    for (let k = 0; k < changedCols.length; k++) {
      const x = changedCols[k]!;
      for (let yy = 0; yy < H; yy++) colBuf[yy] = grid[yy * W + x];
      const e = colEnergy(clueOfLine(colBuf, H, 0, 1), s.colClues[x]!);
      colE[x] = e;
      newSum += e;
      void ok;
    }
    let oldSum = 0;
    for (const e of oldE) oldSum += e;
    const delta = newSum - oldSum;
    // Simulated annealing with a fixed cooling schedule over the
    // iteration count (no clock involved).
    const frac = it / Math.max(1, iters);
    const temp = 2.0 * (1 - frac) + 0.05;
    const accept = delta <= 0 || rng() < Math.exp(-delta / temp);
    if (accept) {
      curE += delta;
      if (curE < bestE) {
        bestE = curE;
        best = grid.slice();
        if (bestE === 0) return best;
      }
    } else {
      // revert
      for (let x = ns; x <= ne; x++) grid[y * W + x] = 0;
      for (let x = bs; x <= be; x++) grid[y * W + x] = 1;
      for (let k = 0; k < changedCols.length; k++) colE[changedCols[k]!] = oldE[k]!;
    }
  }
  if (process.env.NONO_DEBUG === '1') console.error('anneal end bestE=', bestE, 'curE=', curE);
  return bestE === 0 ? best : null;
}

// ------------------------------------------------------------------- driver

type Puzzle = {
  id: string;
  text: string;
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
};

function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n');
  const [W, H] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let y = 0; y < H!; y++) rowClues.push(clue(lines[1 + y] ?? '0'));
  const colClues: number[][] = [];
  for (let x = 0; x < W!; x++) colClues.push(clue(lines[1 + H! + x] ?? '0'));
  return { id, text, W: W!, H: H!, rowClues, colClues };
}

// A deterministic shuffle of 0..n-1 using the solver's seeded PRNG.
function shuffledOrder(n: number, rng: () => number): number[] {
  const a: number[] = [];
  for (let i = 0; i < n; i++) a.push(i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const t = a[i]!;
    a[i] = a[j]!;
    a[j] = t;
  }
  return a;
}

// Global work pool shared by all puzzles in this run (counted, not timed).
const GLOBAL = {
  lineSolves: 0,
  lineSolveCap: 2500000,
  nodes: 0,
  nodeCap: 150000,
};

function globalSpent(): boolean {
  return GLOBAL.lineSolves >= GLOBAL.lineSolveCap || GLOBAL.nodes >= GLOBAL.nodeCap;
}

// How many cells were still unknown when a pass gave up (only set when
// a puzzle runs through all phases unsolved). The main loop uses it to
// decide whether a second pass is worth the budget.
const pass1Unknown = new Map<string, number>();

// Solve one puzzle. `pass` is 1 (first sweep, small budget) or 2
// (revisit with the leftover pool). Returns the solved grid, or a
// format-valid fallback grid when unsolved.
function solvePuzzle(p: Puzzle, pass: number): Int8Array {
  const cells = p.W * p.H;
  const rng = makeRng(hashText(p.text) ^ 0x9e3779b9);
  // Per-puzzle budget for this pass; the global pool is the hard ceiling.
  const searchCap = pass === 1
    ? Math.min(30000, Math.max(8000, 12 * cells))
    : Math.min(150000, Math.max(30000, 60 * cells));
  // Probing gets its own allowance on top of the search budget: phase 1
  // and phase 2 run against this cap, phases 3-4 reset it per attempt.
  const probeAllowance = pass === 1 ? 140000 : 340000;
  const budget = newBudget(probeAllowance, 120000);
  const s = new Solver(p.W, p.H, p.rowClues, p.colClues, budget, rng);
  // The global pool is charged directly by the counters; this only
  // checks whether it is exhausted.
  const syncGlobal = (): boolean => !globalSpent();

  // Phase 1: plain propagation.
  const dbg = process.env.NONO_DEBUG === '1';
  if (!s.propagate(true)) {
    if (dbg) console.error(p.id, 'phase1 CONTRADICTION');
    return fallbackGrid(s);
  }
  if (dbg) console.error(p.id, 'phase1 unknown=', s.unknownCount(), 'lineSolves=', budget.lineSolves);
  if (s.isSolved()) return s.grid;
  if (!syncGlobal()) return fallbackGrid(s);

  // Phase 2: full probing over the most constrained lines first.
  {
    // Probe every unknown cell on every line, and repeat while cells
    // keep being forced: on dense puzzles the cascade is what cracks
    // them. Each trial costs a full propagation, so the probe work is
    // capped per puzzle, and a round that forces almost nothing stops
    // the probing (that puzzle does not cascade).
    const probeCap = budget.lineSolves + (pass === 1 ? 120000 : 300000);
    for (let round = 0; round < 6; round++) {
      const slice: [boolean, number][] = [];
      for (let y = 0; y < p.H; y++) slice.push([true, y]);
      for (let x = 0; x < p.W; x++) slice.push([false, x]);
      const before = s.unknownCount();
      const f = probeLines(s, slice, probeCap);
      if (dbg) console.error(p.id, 'probe round', round, 'forced=', f, 'unknown=', s.unknownCount(), 'lineSolves=', budget.lineSolves);
      if (f < 0) return fallbackGrid(s);
      if (f === 0) break;
      if (s.isSolved()) return s.grid;
      // Unproductive round on a wide-open puzzle: one more round at
      // most, then stop burning probe budget here.
      if (before - s.unknownCount() < 10 && s.unknownCount() > 1000) break;
      if (!syncGlobal()) return fallbackGrid(s);
    }
  }
  if (s.isSolved()) return s.grid;

  // Phase 3: backtracking with deterministic restarts. Budget sequence
  // grows like Luby (1,1,2,1,1,2,4) times a base slice, so a bad early
  // branch order is escaped instead of burning the whole budget.
  const luby = [1, 1, 2, 1, 1, 2];
  const baseNodes = 3000;
  const afterProbe = s.grid.slice();
  for (let r = 0; r < luby.length; r++) {
    if (globalSpent()) break;
    budget.nodes = 0;
    budget.lineSolves = 0;
    budget.nodeCap = baseNodes * luby[r]!;
    budget.lineSolveCap = searchCap;
    s.grid = afterProbe.slice();
    s.rowDirty.fill(0);
    s.colDirty.fill(0);
    // restart with a fresh seeded order (rng state advances, so each
    // restart shuffles differently but deterministically)
    const orderFn = (n: number, rr: () => number): number[] => shuffledOrder(n, rr);
    if (search(s, 0, orderFn)) return s.grid;
    if (dbg) console.error(p.id, 'search restart', r, 'unknown=', s.unknownCount(), 'lineSolves=', budget.lineSolves, 'nodes=', budget.nodes);
    if (s.isSolved()) return s.grid;
  }
  if (!syncGlobal()) return fallbackGrid(s);

  // Phase 4: row-placement DFS (fewest placements first).
  {
    budget.nodes = 0;
    budget.lineSolves = 0;
    budget.nodeCap = 3000;
    budget.lineSolveCap = searchCap;
    s.grid = afterProbe.slice();
    const rows: (Int8Array | null)[] = new Array(p.H).fill(null);
    const order: number[] = [];
    for (let y = 0; y < p.H; y++) order.push(y);
    // fewest unknowns first (cheap proxy for fewest placements)
    const counts: number[] = [];
    for (let y = 0; y < p.H; y++) {
      let u = 0;
      for (let x = 0; x < p.W; x++) if (s.grid[y * p.W + x] === -1) u++;
      counts.push(u);
    }
    order.sort((a, b) => counts[a]! - counts[b]!);
    const colBuf = new Int8Array(p.H);
    if (rowDfs(s, order, rows, 0, colBuf)) {
      for (let y = 0; y < p.H; y++) {
        const r = rows[y]!;
        for (let x = 0; x < p.W; x++) s.grid[y * p.W + x] = r[x]!;
      }
      return s.grid;
    }
  }
  if (!syncGlobal()) return fallbackGrid(s);

  // Phase 5: annealing, only for larger puzzles where exact search
  // stalls (iteration count is the budget, deterministic).
  if (cells >= 900) {
    const iters = pass === 1 ? 40000 : 200000;
    const done = anneal(s, iters, rng);
    if (dbg) console.error(p.id, 'anneal done=', done !== null, 'lineSolves=', budget.lineSolves);
    if (done !== null) return done;
  }

  // Record how close this pass got, so the main loop can decide
  // whether a second pass is worth it.
  pass1Unknown.set(p.id, s.unknownCount());
  return fallbackGrid(s);
}

// Format-valid fallback: keep every decided cell, fill the rest empty.
function fallbackGrid(s: Solver): Int8Array {
  const out = new Int8Array(s.grid.length);
  for (let i = 0; i < s.grid.length; i++) out[i] = s.grid[i] === 1 ? 1 : 0;
  return out;
}

function gridToText(grid: Int8Array, W: number, H: number): string {
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === 1 ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------- main

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(IN).sort();
const puzzles: Puzzle[] = [];
for (const id of ids) {
  const text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
  puzzles.push(parsePuzzle(id, text));
}
// Smallest first so easy puzzles bank their budget early; hard puzzles
// get the leftover pool in pass 2.
puzzles.sort((a, b) => a.W * a.H - b.W * b.H);

const solved = new Map<string, Int8Array>();
for (const p of puzzles) {
  const g = solvePuzzle(p, 1);
  solved.set(p.id, g);
}
// Pass 2: revisit only puzzles that came close in pass 1 (few hundred
// unknowns left); wide-open puzzles would only burn the pool.
for (const p of puzzles) {
  if (globalSpent()) break;
  const g = solved.get(p.id)!;
  if (gridSolved(p, g)) continue;
  const unk = pass1Unknown.get(p.id);
  if (unk === undefined || unk > 400) continue;
  const g2 = solvePuzzle(p, 2);
  solved.set(p.id, g2);
}

for (const p of puzzles) {
  const g = solved.get(p.id)!;
  mkdirSync(join(OUT, p.id), { recursive: true });
  writeFileSync(join(OUT, p.id, 'solution.txt'), gridToText(g, p.W, p.H));
}

function gridSolved(p: Puzzle, g: Int8Array): boolean {
  // cheap check: every row clue matches
  const line = new Int8Array(Math.max(p.W, p.H));
  for (let y = 0; y < p.H; y++) {
    for (let x = 0; x < p.W; x++) line[x] = g[y * p.W + x];
    if (lineSolveCached(p.rowClues[y]!, line.subarray(0, p.W)).forced === null) return false;
    const f = lineSolveCached(p.rowClues[y]!, line.subarray(0, p.W)).forced!;
    for (let x = 0; x < p.W; x++) if (f[x] !== g[y * p.W + x]) return false;
  }
  for (let x = 0; x < p.W; x++) {
    for (let y = 0; y < p.H; y++) line[y] = g[y * p.W + x];
    const f = lineSolveCached(p.colClues[x]!, line.subarray(0, p.H)).forced!;
    if (f === null) return false;
    for (let y = 0; y < p.H; y++) if (f[y] !== g[y * p.W + x]) return false;
  }
  return true;
}
