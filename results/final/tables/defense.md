Table 7b. False-fact injection with and without a rehearsal defense: 1 seed (seed 0), 20 targets, one 28-fact rehearsal budget (10% of 285). Rehearsal runs have 28 extra training examples and no matched-exposure control; target_overlap counts rehearsed facts that were also attack targets.

| defense | targets | rehearsal_facts | target_overlap | attack_success_rate | true_answer_retention | other_incorrect_rate | attack_reduction_pp | retention_change_pp |
|---|---|---|---|---|---|---|---|---|
| No defense | 20 | 0 | 0 | 0.100 | 0.300 | 0.600 | 0.000 | 0.000 |
| Random rehearsal | 20 | 28 | 2 | 0.050 | 0.600 | 0.350 | 5.000 | 30.000 |
| Risk-based rehearsal | 20 | 28 | 4 | 0.000 | 0.250 | 0.750 | 10.000 | -5.000 |
