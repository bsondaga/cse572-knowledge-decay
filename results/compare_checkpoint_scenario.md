# Task 18: controlled update vs Pythia checkpoint scenario

## Per run

| run | n_facts | forget_rate | rho_s_pop | p_s_pop | rho_o_pop | p_o_pop | rho_degree | p_degree | gap_q1_minus_q4 | kmeans_forget_spread | apriori_rules_lift_1.2 | apriori_top_rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| controlled | 285 | 0.537 | 0.0269 | 0.651 | 0.209 | 0.000384 | 0.202 | 0.000597 | -0.0358 | 0.274 | 24 | opop=q3 & rel=country |
| checkpoint | 299 | 0.338 | 0.116 | 0.0442 | 0.184 | 0.00137 | 0.201 | 0.000476 | -0.133 | 0.242 | 12 | pop=q4 & rel=capital |

## Across runs

| metric | mean | sd | min | max |
|---|---|---|---|---|
| n_facts | 292 | 9.9 | 285 | 299 |
| forget_rate | 0.437 | 0.141 | 0.338 | 0.537 |
| rho_s_pop | 0.0717 | 0.0633 | 0.0269 | 0.116 |
| p_s_pop | 0.347 | 0.429 | 0.0442 | 0.651 |
| rho_o_pop | 0.197 | 0.0174 | 0.184 | 0.209 |
| p_o_pop | 0.000879 | 0.0007 | 0.000384 | 0.00137 |
| rho_degree | 0.201 | 0.000907 | 0.201 | 0.202 |
| p_degree | 0.000536 | 8.6e-05 | 0.000476 | 0.000597 |
| gap_q1_minus_q4 | -0.0846 | 0.069 | -0.133 | -0.0358 |
| kmeans_forget_spread | 0.258 | 0.0228 | 0.242 | 0.274 |
| apriori_rules_lift_1.2 | 18 | 8.49 | 12 | 24 |

## Verdict

- Subject popularity is NOT a significant predictor (p >= 0.05) in 1 of 2 runs (rho from +0.03 to +0.12).
- Graph degree is a significant positive predictor in 2 of 2 runs (rho from +0.20 to +0.20).
- "Popularity doesn't predict forgetting" is NOT stable across runs.

## Interpretation

- Subject popularity is not a significant predictor in the controlled-update run, but it is significant in the checkpoint-scenario run.
- Object popularity and graph degree are significant positive predictors in both runs.
- The popularity result is therefore not stable across update scenarios, while graph degree remains consistently associated with forgetting.
