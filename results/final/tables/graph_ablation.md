Table 4b. Graph ablation (Task 13): GraphSAGE with the real graph, no edges and shuffled edges, versus LightGBM variants.

| population | condition | n_seeds | auprc_mean | auprc_std | f1_mean | f1_std | recall_at_10_mean | recall_at_10_std |
|---|---|---|---|---|---|---|---|---|
| known | real_graph | 3 | 0.758 | 0.013 | 0.729 | 0.071 | 0.339 | 0.031 |
| known | no_edge | 3 | 0.779 | 0.034 | 0.718 | 0.024 | 0.354 | 0.053 |
| known | shuffled_edges | 3 | 0.757 | 0.045 | 0.724 | 0.068 | 0.309 | 0.044 |
| known | task5_lightgbm_full | 3 | 0.781 | 0.093 | 0.732 | 0.020 | 0.353 | 0.087 |
| known | neighbor_lightgbm | 3 | 0.720 | 0.050 | 0.733 | 0.024 | 0.339 | 0.031 |
