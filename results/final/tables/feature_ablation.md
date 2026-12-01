Table 5. Cumulative LightGBM feature-group ablation (Task 24), 285 facts, 3 seeds. Includes the pre-update confidence step (Task 7B).

| step | n_features | auprc_mean | auprc_std | f1_mean | f1_std | recall_at_1_mean | recall_at_1_std | recall_at_5_mean | recall_at_5_std | recall_at_10_mean | recall_at_10_std |
|---|---|---|---|---|---|---|---|---|---|---|---|
| popularity | 2 | 0.697 | 0.095 | 0.698 | 0.112 | 0.029 | 0.025 | 0.161 | 0.049 | 0.294 | 0.068 |
| + graph | 3 | 0.654 | 0.036 | 0.651 | 0.100 | 0.014 | 0.025 | 0.117 | 0.023 | 0.309 | 0.008 |
| + relation one-hots | 19 | 0.709 | 0.062 | 0.723 | 0.027 | 0.014 | 0.025 | 0.147 | 0.024 | 0.323 | 0.065 |
| + confidence | 20 | 0.746 | 0.067 | 0.691 | 0.037 | 0.044 | 0.001 | 0.191 | 0.023 | 0.352 | 0.037 |
| + mention counts | 22 | 0.735 | 0.032 | 0.689 | 0.069 | 0.029 | 0.025 | 0.177 | 0.005 | 0.323 | 0.022 |
| prevalence baseline | 0 | 0.527 | 0.013 | 0.690 | 0.012 | 0.029 | 0.025 | 0.103 | 0.024 | 0.207 | 0.057 |
