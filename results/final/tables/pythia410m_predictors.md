Table 9b. Pythia-410m predictors and 160m-to-410m transfer (Task 22). Context rows use a different population (prevalence about 0.54), so compare lift.

| row_name | row_type | eval_set | n_features | auprc_mean | auprc_std | auprc_lift_mean | f1_mean | recall_at_10_mean | recall_at_10_std |
|---|---|---|---|---|---|---|---|---|---|
| pythia410m_prevalence | primary | transfer_test | 0 | 0.156 | 0.008 | 1.000 | 0.000 | 0.053 | 0.046 |
| pythia410m_logistic_regression | primary | transfer_test | 18 | 0.290 | 0.066 | 1.865 | 0.329 | 0.161 | 0.045 |
| pythia410m_lightgbm | primary | transfer_test | 18 | 0.359 | 0.067 | 2.295 | 0.354 | 0.161 | 0.045 |
| pythia160m_to_410m_logistic_regression | primary | transfer_test | 18 | 0.226 | 0.009 | 1.456 | 0.319 | 0.120 | 0.005 |
| pythia160m_to_410m_lightgbm | primary | transfer_test | 18 | 0.217 | 0.046 | 1.405 | 0.285 | 0.121 | 0.044 |
| pythia160m_task5_logistic_regression | context_different_population | task5_160m_test | 18 | 0.796 | 0.045 | 1.510 | 0.748 | 0.338 | 0.017 |
| pythia160m_task5_lightgbm | context_different_population | task5_160m_test | 18 | 0.781 | 0.093 | 1.482 | 0.732 | 0.353 | 0.087 |
