Table 4c. Original (18) versus enriched (26) features (Task 17).

| model | n_features | auprc_mean | auprc_std | f1_mean | f1_std | recall_at_10_mean | recall_at_10_std |
|---|---|---|---|---|---|---|---|
| prevalence_baseline | 0 | 0.527 | 0.013 | 0.690 | 0.012 | 0.207 | 0.057 |
| logistic_regression_original | 18 | 0.796 | 0.045 | 0.748 | 0.019 | 0.338 | 0.017 |
| logistic_regression_enriched | 26 | 0.794 | 0.038 | 0.685 | 0.061 | 0.368 | 0.022 |
| lightgbm_original | 18 | 0.781 | 0.093 | 0.732 | 0.020 | 0.353 | 0.087 |
| lightgbm_enriched | 26 | 0.716 | 0.103 | 0.693 | 0.073 | 0.339 | 0.069 |
| graphsage | 18 | 0.758 | 0.013 | 0.729 | 0.071 | 0.339 | 0.031 |
