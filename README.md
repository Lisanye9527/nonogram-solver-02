[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) [![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Lisanye9527/nonogram-solver-02/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) [![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Lisanye9527/nonogram-solver-02/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver

A deterministic nonogram solver written for the make.fun bounty
`nonogram-solver-01-run-20261202`. One run of `main.ts` (Node 22, no
dependencies) answers a whole set of 10 puzzles read from
`$MAKEFUN_INPUT_DIR` (default `/input`) and writes
`$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (default `/output`).

## How it works

- **Exact line solving.** Each row/column is solved with forward/backward
  reachability tables (clean-prefix / clean-suffix / unconstrained
  prefix / unconstrained suffix), which yield every forced cell of the
  line. Results are memoised on clue + known pattern.
- **Propagation** to a fixpoint over a dirty-line queue.
- **Full probing.** Every unknown cell on every line is tried both ways;
  a contradiction forces the other value. Rounds repeat while cells
  keep being forced — on dense random puzzles this cascade is what
  cracks them.
- **Backtracking with deterministic restarts.** Branching picks the most
  constrained line: whole-line placements when there are only a few,
  otherwise a single cell. Restart budgets follow a Luby sequence and
  the placement order is shuffled by a PRNG seeded from the puzzle text.
- **Row-placement DFS** as a second exact method (rows assigned in
  fewest-unknown order, column prefixes checked for completability).
- **Annealing fallback** for large puzzles: row-valid grids, column
  block-mismatch energy, block moves, fixed cooling schedule.

## Determinism

All budgets are counted in work units (line solves, search nodes,
annealing iterations) — never in wall time. The program never reads the
clock, never uses unseeded randomness, and never reads the environment
for variation. Two runs on the same input produce byte-identical output.

## Local results (practice set)

| puzzle | size | result |
| ------ | ---- | ------ |
| i001 | 22×17 | solved |
| i002 | 23×20 | solved |
| i003 | 30×24 | solved |
| i004 | 26×21 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007 | 61×66 | unsolved |
| i008 | 60×67 | unsolved |
| i009 | 65×69 | unsolved |
| i010 | 65×68 | unsolved |

Practice score: **6000/10000** (600,000), wall time ≈ 15 s on this
machine (limit 60 s). Every puzzle always gets a format-valid answer.

## Run it locally

```sh
mkdir -p /tmp/nono-out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=/tmp/nono-out node main.ts
```
