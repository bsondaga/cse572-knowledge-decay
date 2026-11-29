# Task 22: forgetting-risk predictors on Pythia-410m

Same-model: Task 5 Logistic Regression and LightGBM (unchanged settings, original 18 predictors) trained on the 410m labels of the frozen `results/splits/pythia410m` train partitions. Cross-model: the Task 5 160m models (285-fact population, frozen 199-fact train partitions, 160m labels; reproduce committed Task 5 metrics exactly) scored against 410m labels. Mean ± sample SD over seeds 0, 1, 2.

## Data shift

- 410m known facts: 1,238; 410m forgetting prevalence 0.142, versus 0.54 in the 160m primary population (285 facts).
- 695 labeled facts are shared by both models (241 of the 285 primary 160m facts). On the shared facts, raw agreement is 0.600 but Cohen's κ = 0.004 (κ = 0.084 on the primary overlap): whether 160m forgot a fact says essentially nothing about whether 410m did.
- Transfer test sets (410m test partition minus that seed's 160m training facts): seed 0: 160 facts / 26 forgotten, seed 1: 158 facts / 25 forgotten, seed 2: 164 facts / 24 forgotten. Every primary row below is scored on exactly these facts.

## Results (transfer-test facts)

| Model | AUPRC | AUPRC lift | F1 | Recall@10 | Transfer ratio | Cross − same AUPRC |
|---|---|---|---|---|---|---|
| 410m prevalence baseline | 0.156 ± 0.008 | 1.00 | 0.000 ± 0.000 | 0.053 ± 0.046 | — | — |
| 410m same-model Logistic Regression | 0.290 ± 0.066 | 1.86 | 0.329 ± 0.096 | 0.161 ± 0.045 | — | — |
| 410m same-model LightGBM | 0.359 ± 0.067 | 2.30 | 0.354 ± 0.094 | 0.161 ± 0.045 | — | — |
| 160m → 410m Logistic Regression | 0.226 ± 0.009 | 1.46 | 0.319 ± 0.017 | 0.120 ± 0.005 | 0.63 ± 0.32 | -0.064 |
| 160m → 410m LightGBM | 0.217 ± 0.046 | 1.40 | 0.285 ± 0.010 | 0.121 ± 0.044 | 0.36 ± 0.39 | -0.142 |
| Context: 160m Task 5 Logistic Regression | 0.796 ± 0.045 | 1.51 | 0.748 ± 0.019 | 0.338 ± 0.017 | — | — |
| Context: 160m Task 5 LightGBM | 0.781 ± 0.093 | 1.48 | 0.732 ± 0.020 | 0.353 ± 0.087 | — | — |

Context rows are Task 5's 160m results on the 160m test sets: a different population with prevalence about 0.54, so compare their AUPRC lift, not raw AUPRC, with the 410m rows. The prevalence baseline scores every fact with the 410m training prevalence; its AUPRC equals the test prevalence and is the meaningful reference. Its F1 at threshold 0.5 is uninformative (training prevalence is below 0.5, so nothing is flagged) and its recall@k is arbitrary under tied constant scores. `task22_metrics_by_seed.csv` has 8 rows per seed: the 7 evaluations above plus a prevalence row on the full 410m test set, the reference for the full-test same-model rows.

## Same-model 410m

- Logistic Regression: full test AUPRC 0.266 ± 0.070 (lift 1.93); transfer test 0.290 ± 0.066 (lift 1.86), above prevalence on 3/3 seeds.
- LightGBM: full test AUPRC 0.329 ± 0.058 (lift 2.38); transfer test 0.359 ± 0.067 (lift 2.30), above prevalence on 3/3 seeds.

## Cross-model transfer (160m → 410m)

- Logistic Regression: AUPRC 0.226 ± 0.009 (lift 1.46); cross − same -0.064 ± 0.059; transfer ratio 0.63 ± 0.32; above prevalence on 3/3 seeds; above the same-model predictor on 0/3 seeds.
- LightGBM: AUPRC 0.217 ± 0.046 (lift 1.40); cross − same -0.142 ± 0.106; transfer ratio 0.36 ± 0.39; above prevalence on 3/3 seeds; above the same-model predictor on 0/3 seeds.

## Verdict

**Transfer: NOT SUPPORTED.** Predeclared rule: transfer is supported only if both Logistic Regression and LightGBM score above the prevalence baseline on all 3 seeds and have mean transfer ratio ≥ 0.5, where transfer ratio = (cross − prevalence) / (same − prevalence) on the same facts; an undefined ratio (same-model not above prevalence) makes the result inconclusive.

## Interpretation

Forgetting risk is predictable within Pythia-410m, and 160m-trained predictors recover part of that signal on unseen 410m facts: Logistic Regression retains 63% of the same-model AUPRC gain over prevalence on average and meets both criteria; LightGBM retains 36% of the same-model AUPRC gain over prevalence on average and beats prevalence on every seed but falls short of the ratio threshold. Because the predeclared rule requires both models to pass, transfer is not supported (Logistic Regression transfers better). The per-seed ratios vary widely (SD 0.32–0.39), and no 160m-trained model beat the same-model 410m predictor on any seed. Combined with near-zero fact-level label agreement (κ ≈ 0.004), this suggests that coarse relation-level risk may generalize across model sizes while which individual facts are forgotten does not.

## Limitations

- Only 3 frozen split seeds; no statistical-significance claim is made.
- Strong prevalence shift (about 0.54 for 160m primary vs 0.14 for 410m), which also moves fixed-threshold F1.
- The 160m models train on 199 facts versus 866 for the 410m models.
- Cross-model test sets are small (about 160 facts and 25 forgotten per seed).
- No 410m guessable filter: Task 1's rule needs the model's full pre-update predictions on all 13,059 facts, which were not available, so the 410m cohort is all 1,238 baseline-correct facts (the analogue of Task 5's `all` population, not its 285).
- GraphSAGE was deferred: Tasks 13 and 17 found no measurable advantage from graph topology, so Task 22 prioritized the required Logistic Regression / LightGBM same-model and cross-model comparison.
