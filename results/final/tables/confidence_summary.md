Table 5b. Pre-update confidence (mean token log-probability, 0 or negative) and its Spearman correlation with forgotten_lr1e5. Recomputed in a rerun that is not bit-identical to the run behind the frozen labels (fact 6503286 is flagged in results/frozen/pre_update_confidence.csv).

| population | n | min | median | max | spearman_rho | p_value |
|---|---|---|---|---|---|---|
| non-guessable (285) | 285 | -2.057 | -0.841 | -0.461 | -0.409 | 6.3e-13 |
| all known (929) | 929 | -2.057 | -0.962 | -0.461 | -0.085 | 0.010 |
