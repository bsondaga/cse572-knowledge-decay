# Numbers for the report

Every value is recomputed from the file in the last column.

| number | value | source |
|---|---|---|
| Known facts (answered correctly before the update) | 929 | `results/frozen/real_dataset.csv` |
| Guessable facts | 644 | `results/frozen/real_dataset.csv` |
| Non-guessable known facts | 285 | `results/frozen/real_dataset.csv` |
| Forgotten, lr 1e-5, all 929 | 362 (39.0%) | `results/frozen/real_dataset.csv` |
| Forgotten, default update, all 929 | 864 (93.0%) | `results/frozen/real_dataset.csv` |
| Forgotten, lr 1e-5, 285 non-guessable | 153 (53.7%) | `results/frozen/real_dataset.csv` |
| Forgotten, default update, 285 non-guessable | 279 (97.9%) | `results/frozen/real_dataset.csv` |
| PopQA facts evaluated | 13,059 | `results/post_update_metrics.json` |
| Forgetting rate, seed 0, 929 facts | 378/929 (40.7%) | `results/seeds/forgetting_rate_seed0.json` |
| Forgetting rate, seed 1, 929 facts | 356/929 (38.3%) | `results/seeds/forgetting_rate_seed1.json` |
| Forgetting rate, seed 2, 929 facts | 232/929 (25.0%) | `results/seeds/forgetting_rate_seed2.json` |
| Pooled Spearman rho, popularity, 285 facts | +0.027 [-0.088, +0.144], p=0.651 | `results/relation_controlled_spearman.csv` |
| Pooled Spearman rho, o_pop, 285 facts | +0.209 [+0.096, +0.317], p=0.000384 | `results/relation_controlled_spearman.csv` |
| Pooled Spearman rho, degree, 285 facts | +0.202 [+0.093, +0.316], p=0.000597 | `results/relation_controlled_spearman.csv` |
| AUPRC, logistic_regression_full, 285 facts | 0.796 ± 0.045 (F1 0.748, recall@10 0.338) | `results/task5_summary.csv` |
| AUPRC, lightgbm_full, 285 facts | 0.781 ± 0.093 (F1 0.732, recall@10 0.353) | `results/task5_summary.csv` |
| AUPRC, logistic_regression_popularity_only, 285 facts | 0.633 ± 0.025 (F1 0.648, recall@10 0.265) | `results/task5_summary.csv` |
| AUPRC, prevalence, 285 facts | 0.527 ± 0.013 (F1 0.690, recall@10 0.207) | `results/task5_summary.csv` |
| AUPRC, GraphSAGE, 285 facts | 0.758 ± 0.013 | `results/task8_graphsage_summary.csv` |
| AUPRC, graph ablation, real_graph | 0.758 ± 0.013 | `results/task13_graph_ablation_summary.csv` |
| AUPRC, graph ablation, no_edge | 0.779 ± 0.034 | `results/task13_graph_ablation_summary.csv` |
| AUPRC, graph ablation, shuffled_edges | 0.757 ± 0.045 | `results/task13_graph_ablation_summary.csv` |
| AUPRC, graph ablation, task5_lightgbm_full | 0.781 ± 0.093 | `results/task13_graph_ablation_summary.csv` |
| AUPRC, graph ablation, neighbor_lightgbm | 0.720 ± 0.050 | `results/task13_graph_ablation_summary.csv` |
| Rehearsal none (10% budget, 1 seed) | forgetting 43.86%, reduction +0.00 pp | `results/rehearsal/pilot_summary.csv` |
| Rehearsal random (10% budget, 1 seed) | forgetting 61.40%, reduction -17.54 pp | `results/rehearsal/pilot_summary.csv` |
| Rehearsal popanchor (10% budget, 1 seed) | forgetting 61.40%, reduction -17.54 pp | `results/rehearsal/pilot_summary.csv` |
| Rehearsal rarest (10% budget, 1 seed) | forgetting 32.98%, reduction +10.88 pp | `results/rehearsal/pilot_summary.csv` |
| Rehearsal risk_based (10% budget, 1 seed) | forgetting 87.37%, reduction -43.51 pp | `results/rehearsal/pilot_summary.csv` |
| False-fact attack success, overall (1 seed, 20 targets) | 10.0% | `results/false_fact_experiments/attack_seed0_summary.csv` |
| Forgetting rate, controlled scenario (285 facts) | 53.7% | `results/compare_checkpoint_scenario_runs.csv` |
| Forgetting rate, checkpoint scenario (299 facts) | 33.8% | `results/compare_checkpoint_scenario_runs.csv` |
| AUPRC, pythia410m_prevalence | 0.156 ± 0.008 (lift 1.00) | `results/task22_final_table.csv` |
| AUPRC, pythia410m_logistic_regression | 0.290 ± 0.066 (lift 1.86) | `results/task22_final_table.csv` |
| AUPRC, pythia410m_lightgbm | 0.359 ± 0.067 (lift 2.30) | `results/task22_final_table.csv` |
| AUPRC, pythia160m_to_410m_logistic_regression | 0.226 ± 0.009 (lift 1.46) | `results/task22_final_table.csv` |
| AUPRC, pythia160m_to_410m_lightgbm | 0.217 ± 0.046 (lift 1.40) | `results/task22_final_table.csv` |
| AUPRC, pythia160m_task5_logistic_regression | 0.796 ± 0.045 (lift 1.51) | `results/task22_final_table.csv` |
| AUPRC, pythia160m_task5_lightgbm | 0.781 ± 0.093 (lift 1.48) | `results/task22_final_table.csv` |
| Known facts and forgetting rate (pythia410m) | 1238 facts, 14.2% | `results/frozen/pythia410m_summary.json` |
| Known facts and forgetting rate (pythia160m_checkpoint) | 875 facts, 25.6% | `results/frozen/pythia160m_checkpoint_summary.json` |
| False-fact defense, no defense (seed 0, 20 targets) | attack success 10.0%, true answers kept 30.0% | `results/task16_defense_summary.csv` |
| False-fact defense, random rehearsal (seed 0, 20 targets) | attack success 5.0%, true answers kept 60.0% | `results/task16_defense_summary.csv` |
| False-fact defense, risk-based rehearsal (seed 0, 20 targets) | attack success 0.0%, true answers kept 25.0% | `results/task16_defense_summary.csv` |
| OLMo-1B feasibility (Task 23) | FP32 inference NO-GO under current conditions, fine-tuning NO-GO; weights 3.73 GiB vs 3.75 GiB free RAM; no OLMo results | `results/task23_olmo_feasibility.json` |
| Task 25 pythia160m: facts, forgetting rate, subject-popularity rho | 299 facts, 33.8%, rho +0.116 (p=0.0442) | `results/compare_cross_models_runs.csv` |
| Task 25 pythia410m: facts, forgetting rate, subject-popularity rho | 557 facts, 12.9%, rho +0.059 (p=0.161) | `results/compare_cross_models_runs.csv` |
| Confidence vs forgotten_lr1e5, Spearman, 285 non-guessable facts | -0.409 (p=6.34e-13) | `results/frozen/real_dataset_enriched.csv` |
| Confidence (mean token log-prob), min / median / max, 285 facts | -2.057 / -0.841 / -0.461 | `results/frozen/real_dataset_enriched.csv` |
| AUPRC, feature ablation, popularity | 0.697 ± 0.095 | `results/task24_ablation.csv` |
| AUPRC, feature ablation, + graph | 0.654 ± 0.036 | `results/task24_ablation.csv` |
| AUPRC, feature ablation, + relation one-hots | 0.709 ± 0.062 | `results/task24_ablation.csv` |
| AUPRC, feature ablation, + confidence | 0.746 ± 0.067 | `results/task24_ablation.csv` |
| AUPRC, feature ablation, + mention counts | 0.735 ± 0.032 | `results/task24_ablation.csv` |
| AUPRC, feature ablation, prevalence baseline | 0.527 ± 0.013 | `results/task24_ablation.csv` |
