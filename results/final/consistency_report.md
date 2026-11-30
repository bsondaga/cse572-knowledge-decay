# Consistency check

Compared 660 printed numbers with values recomputed from the CSV/JSON files (tolerance 0.001, or half of the last printed digit when that is larger).

## Mismatches (0)

None.

## Warnings (9)

- Seed 0 rate in results/seeds (0.4069) differs from the frozen lr 1e-5 rate on 929 facts (0.3897); the same setup was re-run and did not reproduce exactly.
- Task 14 seed 0 forget rate on 285 facts (0.5333) differs from the frozen lr 1e-5 rate (0.5368).
- Task 11 'no rehearsal' forgetting rate (0.4386) differs from the frozen lr 1e-5 rate on the same 285 facts (0.5368); the rehearsal runs use a separate update run.
- Rehearsal results have 1 seed (seed 0) and one budget (10%), no std.
- Risk-based rehearsal is much worse than no rehearsal (-43.5 pp); check the selection before reporting it.
- False-fact injection has 1 seed and 20 targets, and no defense result exists.
- results/spearman_real.csv and spearman_bins_real.csv are for the DEFAULT update (lr 5e-5, 93% forgotten), not lr 1e-5, although the name says 'real'.
- README 'Task 16' still says no forgetting-label CSV was generated, but the labels exist.
- Populations differ across tables: Task 14 and most analyses use the 285 non-guessable facts, Task 5 'all' and results/seeds use 929; check the table captions.
