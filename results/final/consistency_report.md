# Consistency check

Compared 747 printed numbers with values recomputed from the CSV/JSON files (tolerance 0.001, or half of the last printed digit when that is larger).

## Mismatches (0)

None.

## Warnings (12)

- Seed 0 rate in results/seeds (0.4069) differs from the frozen lr 1e-5 rate on 929 facts (0.3897); the same setup was re-run and did not reproduce exactly.
- Task 14 seed 0 forget rate on 285 facts (0.5333) differs from the frozen lr 1e-5 rate (0.5368).
- Task 11 'no rehearsal' forgetting rate (0.4386) differs from the frozen lr 1e-5 rate on the same 285 facts (0.5368); the rehearsal runs use a separate update run.
- Rehearsal results have 1 seed (seed 0) and one budget (10%), no std.
- Risk-based rehearsal is much worse than no rehearsal (-43.5 pp); check the selection before reporting it.
- False-fact injection and the Task 16 defense have 1 seed (seed 0), 20 targets and one rehearsal budget; the defense runs add 28 training examples and have no matched-exposure control, so differences of one or two targets are not evidence.
- Risk-based rehearsal has 0% attack success but keeps fewer true answers than no defense (25% vs 30%); do not report it as a better defense.
- The two seed-0 label sets (results/seeds/labels_seed0.csv and results/frozen/labels.csv) disagree on 228 of 929 facts (reported by Disha on 29 Nov; recomputed here from those two files). Do not mix them in one analysis.
- Task 25 compares different things: its 'pythia160m' run is the checkpoint scenario (299 facts), not the controlled-update 160m run, and 'pythia410m' is the controlled update (557 facts). Task 22 uses 1,238 known 410m facts, so the 410m population in Task 25 was filtered (probably with the 160m pre-update predictions, because the README command passes no --pre for the 410m run).
- results/spearman_real.csv and spearman_bins_real.csv are for the DEFAULT update (lr 5e-5, 93% forgotten), not lr 1e-5, although the name says 'real'.
- README 'Task 16' still says no forgetting-label CSV was generated, but the labels exist.
- Populations differ across tables: Task 14 and most analyses use the 285 non-guessable facts, Task 5 'all' and results/seeds use 929; check the table captions.
