# Task 25: Pythia cross-model comparison

## Per run

| run | n_facts | forget_rate | rho_s_pop | p_s_pop | rho_o_pop | p_o_pop | rho_degree | p_degree | gap_q1_minus_q4 | kmeans_forget_spread | apriori_rules_lift_1.2 | apriori_top_rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pythia160m | 299 | 0.338 | 0.116 | 0.0442 | 0.184 | 0.00137 | 0.201 | 0.000476 | -0.133 | 0.242 | 12 | pop=q4 & rel=capital |
| pythia410m | 557 | 0.129 | 0.0594 | 0.161 | 0.0452 | 0.287 | 0.0419 | 0.324 | -0.0439 | 0.134 | 0 |  |

## Across runs

| metric | mean | sd | min | max |
|---|---|---|---|---|
| n_facts | 428 | 182 | 299 | 557 |
| forget_rate | 0.234 | 0.147 | 0.129 | 0.338 |
| rho_s_pop | 0.0879 | 0.0403 | 0.0594 | 0.116 |
| p_s_pop | 0.103 | 0.0829 | 0.0442 | 0.161 |
| rho_o_pop | 0.115 | 0.0983 | 0.0452 | 0.184 |
| p_o_pop | 0.144 | 0.202 | 0.00137 | 0.287 |
| rho_degree | 0.121 | 0.112 | 0.0419 | 0.201 |
| p_degree | 0.162 | 0.229 | 0.000476 | 0.324 |
| gap_q1_minus_q4 | -0.0886 | 0.0632 | -0.133 | -0.0439 |
| kmeans_forget_spread | 0.188 | 0.0759 | 0.134 | 0.242 |
| apriori_rules_lift_1.2 | 6 | 8.49 | 0 | 12 |

## Interpretation

- Pythia-160m: subject popularity is significant positive predictor (ρ = +0.116, p = 0.0442).
- Pythia-410m: subject popularity is not significant (ρ = +0.0594, p = 0.161).
- Graph degree is significant for Pythia-160m (ρ = +0.201, p = 0.000476) but not Pythia-410m (ρ = +0.0419, p = 0.324).
- Therefore the combined result is not stable across the available Pythia models.

## OLMo status

OLMo labels and metrics are unavailable. Task 23 explicitly deferred OLMo experiments because model weights could not be downloaded or evaluated in the available environment. OLMo is not estimated or fabricated in this comparison.

## Verdict

- Subject popularity is NOT a significant predictor (p >= 0.05) in 1 of 2 runs (rho from +0.06 to +0.12).
- Graph degree is a significant positive predictor in 1 of 2 runs (rho from +0.04 to +0.20).
- "Popularity doesn't predict forgetting" is NOT stable across runs.
