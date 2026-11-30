# Feature enrichment stats

Spearman correlation of each new feature with `forgotten_lr1e5`.

## known (guessable == 0): 285 rows

| feature | missing | spearman rho | p-value |
|---|---|---|---|
| question_length | 0 | -0.153 | 0.010 |
| question_chars | 0 | -0.121 | 0.041 |
| answer_length | 0 | 0.120 | 0.043 |
| answer_chars | 0 | 0.020 | 0.735 |
| et_person | 0 | 0.140 | 0.018 |
| et_place | 0 | -0.173 | 0.003 |
| et_creative_work | 0 | 0.117 | 0.048 |
| et_other | 0 | -0.033 | 0.574 |
| confidence | 0 | -0.409 | 0.000 |
| entity_type | 0 | n/a | n/a |

## all: 929 rows

| feature | missing | spearman rho | p-value |
|---|---|---|---|
| question_length | 0 | -0.005 | 0.875 |
| question_chars | 0 | 0.005 | 0.880 |
| answer_length | 0 | -0.319 | 0.000 |
| answer_chars | 0 | -0.368 | 0.000 |
| et_person | 0 | 0.215 | 0.000 |
| et_place | 0 | 0.014 | 0.663 |
| et_creative_work | 0 | 0.138 | 0.000 |
| et_other | 0 | -0.228 | 0.000 |
| confidence | 0 | -0.085 | 0.010 |
| entity_type | 0 | n/a | n/a |

## Confidence

`confidence` is the Pythia-160m mean token log-probability of the generated answer, before the update only (always 0 or negative; closer to 0 means more confident).

| population | n | min | median | max |
|---|---|---|---|---|
| all | 929 | -2.057 | -0.962 | -0.461 |
| known (guessable == 0) | 285 | -2.057 | -0.841 | -0.461 |

Spearman correlation with `forgotten_lr1e5`: -0.409 (p < 0.001) on the 285 non-guessable facts, -0.085 (p = 0.010) on all 929. Higher confidence goes with less forgetting.

### Sensitivity to fact 6503286

Fact 6503286 ("In what country is Crestwood?", relation country) is flagged `rerun_correct = false`. It is guessable, so it is not among the 285 non-guessable facts and the 285-fact correlation is identical with and without it (-0.4091 both ways, n = 285). On all 929 facts the correlation is -0.0849 with it and -0.0849 without it (p = 0.0096 both ways, n = 929 and 928).

### Note on the rerun

Confidence was recomputed on 29 Nov 2026 with the default settings (batch 20, 16 new tokens). The rerun is not bit-identical to the run that produced the frozen labels: 928 of the 929 known facts reproduce as correct, and fact 6503286 gets its confidence from an incorrect rerun answer ("England" instead of "United States"). 22 of the 13,059 predictions changed text between runs, probably due to small floating-point differences. The row is kept and flagged in results/frozen/pre_update_confidence.csv (rerun_correct = false) so a sensitivity check can exclude it.
