# Quiet Lattice — nonogram solver

A from-scratch nonogram solver for make.fun `nonogram-solver-01-run-20261202`.
It finds any grid satisfying every row and column clue (10 puzzles per set,
15–70 cells a side, all-or-nothing scoring per puzzle).

## How it solves

1. **Exact line solver** — a prefix/suffix dynamic program over the clue
   blocks decides, for each cell of a line, whether it can be filled and
   whether it can be empty in some placement consistent with the known cells.
   Cells forced one way in all placements are fixed.
2. **Propagation to a fixed point** — a queue of dirty lines; a changed cell
   marks its crossing lines dirty.
3. **Probing** — when propagation stalls, each unknown cell of the most
   constrained line is tried filled and empty; a side that contradicts fixes
   the cell to the other value.
4. **Backtracking search with propagation**, capped by a fixed node budget
   counted in work (nodes / probe attempts), never in wall-clock time.
5. **Fallback** — if the budget is spent unsolved, the best grid so far is
   written (unknowns as `.`), always in the correct format.

Fully deterministic: fixed iteration order, no clock, no randomness, no
environment-dependent behaviour. Single file, Node built-ins only.

## Run locally on the practice set

```sh
mkdir -p /tmp/nonogram-out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=/tmp/nonogram-out node main.ts
MAKEFUN_OUTPUT_DIR=/tmp/nonogram-out MAKEFUN_REFERENCE_DIR=practice/reference \
  MAKEFUN_SCORES_DIR=/tmp/nonogram-scores node program/scorer/score.ts
```

## Practice result

Score **500,000 / 1,000,000** on the practice set — i001–i004 and i006
solved (1,000 each); i005 and i007–i010 unsolved (0 each). Solver wall time
~23 s for the whole set (limit 60 s), two runs byte-identical.

Two freshly drawn sets with the kit generator scored 500,000 and 400,000
with the same pattern (the small tiers always solve; i006 is borderline;
the 40–50 and 60–70 puzzles resist). The large random puzzles are the hard
core of this competition: exact line solving fixes almost no cells on them
(0–2 of ~4,000), so they fall to Gibbs annealing, which gets close
(aligned cost ~390 of ~1,580) but does not reach a full solution.
