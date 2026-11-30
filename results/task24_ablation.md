# Task 24: feature-group ablation

LightGBM, target `forgotten_lr1e5`, known population (285 facts), frozen splits seed 0-2. Mean ± std over 3 seeds. Features are added cumulatively.

| step | features | AUPRC | F1 | recall@1 | recall@5 | recall@10 |
|---|---|---|---|---|---|---|
| popularity | 2 | 0.697 ± 0.095 | 0.698 ± 0.112 | 0.029 ± 0.025 | 0.161 ± 0.049 | 0.294 ± 0.068 |
| + graph | 3 | 0.654 ± 0.036 | 0.651 ± 0.100 | 0.014 ± 0.025 | 0.117 ± 0.023 | 0.309 ± 0.008 |
| + relation one-hots | 19 | 0.709 ± 0.062 | 0.723 ± 0.027 | 0.014 ± 0.025 | 0.147 ± 0.024 | 0.323 ± 0.065 |
| + confidence | 20 | 0.746 ± 0.067 | 0.691 ± 0.037 | 0.044 ± 0.001 | 0.191 ± 0.023 | 0.352 ± 0.037 |
| + mention counts | 22 | 0.735 ± 0.032 | 0.689 ± 0.069 | 0.029 ± 0.025 | 0.177 ± 0.005 | 0.323 ± 0.022 |
| prevalence baseline | 0 | 0.527 ± 0.013 | 0.690 ± 0.012 | 0.029 ± 0.025 | 0.103 ± 0.024 | 0.207 ± 0.057 |

The prevalence baseline predicts the train forgotten rate for every fact, so its AUPRC equals the test prevalence.


## How noisy is the mention-count proxy

The counts come from the 10,000-document `NeelNanda/pile-10k` sample of the Pile (whole-phrase, case-insensitive match of the PopQA subject and object strings). They are not the real counts from the Pythia training data, so many entities have zero mentions.

- Facts with zero subject mentions: 71.6% (known, n=285), 78.1% (all, n=929).
- Facts with zero object mentions: 34.4% (known), 10.5% (all).
- Spearman correlation of subject mention count with `subject_pop_log`: 0.572 (known), 0.342 (all).

Adding the mention counts did not clearly help: AUPRC changed by -0.011 (0.746 to 0.735), against a seed std of about 0.067.

