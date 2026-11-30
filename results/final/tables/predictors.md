Table 4a. Forgetting-risk predictors, mean and std over 3 frozen split seeds (43 test facts per seed for the 285-fact population).

| population | method | n_seeds | auprc_mean | auprc_std | f1_mean | f1_std | recall_at_1_mean | recall_at_1_std | recall_at_5_mean | recall_at_5_std | recall_at_10_mean | recall_at_10_std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| known | prevalence | 3 | 0.527 | 0.013 | 0.690 | 0.012 | 0.029 | 0.025 | 0.103 | 0.024 | 0.207 | 0.057 |
| known | popularity_only | 3 | 0.633 | 0.025 | 0.648 | 0.016 | 0.014 | 0.025 | 0.161 | 0.022 | 0.265 | 0.044 |
| known | logistic_regression | 3 | 0.796 | 0.045 | 0.748 | 0.019 | 0.044 | 0.001 | 0.191 | 0.023 | 0.338 | 0.017 |
| known | lightgbm | 3 | 0.781 | 0.093 | 0.732 | 0.020 | 0.044 | 0.001 | 0.192 | 0.053 | 0.353 | 0.087 |
| known | graphsage | 3 | 0.758 | 0.013 | 0.729 | 0.071 | 0.029 | 0.025 | 0.162 | 0.028 | 0.339 | 0.031 |
| all | prevalence | 3 | 0.386 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.037 | 0.019 | 0.074 | 0.019 |
| all | popularity_only | 3 | 0.423 | 0.034 | 0.359 | 0.057 | 0.006 | 0.011 | 0.037 | 0.000 | 0.080 | 0.021 |
| all | logistic_regression | 3 | 0.643 | 0.017 | 0.676 | 0.006 | 0.012 | 0.011 | 0.074 | 0.000 | 0.142 | 0.011 |
| all | lightgbm | 3 | 0.718 | 0.078 | 0.698 | 0.038 | 0.012 | 0.011 | 0.074 | 0.019 | 0.148 | 0.037 |
