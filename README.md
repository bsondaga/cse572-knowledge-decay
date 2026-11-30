# Knowledge Decay: Predicting Which Facts LLMs Forget First

Do large language models forget rare, long-tail facts faster than common ones as they are updated across training checkpoints? This project measures fact-level forgetting on PopQA across the Pythia and OLMo checkpoint suites, analyzes forgetting patterns with clustering and association rule mining, builds predictive models (logistic regression, LightGBM, GraphSAGE) to flag at-risk facts, and tests mitigation/rehearsal strategies.

## Team

- Bhavisha
- Disha
- Shivani
- Mehek
- Gauri

## Repo Structure

- `data/raw/` – raw downloaded datasets (gitignored)
- `data/processed/` – cleaned/processed data (gitignored)
- `src/` – all source code
- `notebooks/` – exploratory Jupyter notebooks
- `results/` – output metrics, figures, and tables
- `docs/` – project docs, proposal, and reports

## Setup

```bash
git clone https://github.com/bsondaga/cse572-knowledge-decay.git
cd cse572-knowledge-decay

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Status

Work in progress for the CSE 572 (Data Mining) course project. Progress report due **Nov 9**.

## Real dataset

One table of the 929 facts the model answered correctly before the update, with frozen
forgetting labels and shared splits. Needs the processed CSVs in `data/processed`.

```
python src/make_real_dataset.py
```

- `data/processed/real_dataset.csv`: features, `guessable`, `forgotten_lr1e5`, `forgotten_default` (gitignored)
- `results/frozen/real_dataset.csv`: the same table, committed. `load_real_dataset()` reads this file, so teammates do not need `data/processed`
- `results/frozen/labels.csv`: frozen labels, committed
- `results/splits/known/seed{0,1,2}.csv`: 70/15/15 split of the 285 non-guessable facts (primary)
- `results/splits/all/seed{0,1,2}.csv`: same for all 929 facts

### Enriched features

`results/frozen/real_dataset_enriched.csv` has the same 929 rows, order and columns as
`results/frozen/real_dataset.csv`, plus `question_length`, `question_chars`, `answer_length`,
`answer_chars`, `entity_type` and one-hot `et_person`, `et_place`, `et_creative_work`, `et_other`.
`confidence` columns are added only if `data/processed/pre_update_results.csv` has them.
Rebuild with one command (needs `data/processed/popqa_clean.csv`):

```
python src/enrich_features.py
```

Correlations and missing-value counts are in `results/feature_enrichment_stats.md`.

`confidence` is the Pythia-160m mean token log-probability of the answer before the update.
The committed copy is `results/frozen/pre_update_confidence.csv` (`id`, `confidence`, `rerun_correct`,
929 known facts), so nobody has to rerun the model. To rebuild the enriched file from it (needs
`data/processed/popqa_clean.csv`; the model is not run):

```
python src/enrich_features.py --pre results/frozen/pre_update_confidence.csv
```

To recompute confidence from scratch (about 90 minutes on CPU):
`python src/pre_update_inference.py --output data/processed/pre_update_results_confidence.csv`.

Confidence was recomputed on 29 Nov 2026 with the default settings (batch 20, 16 new tokens). The rerun is not bit-identical to the run that produced the frozen labels: 928 of the 929 known facts reproduce as correct, and fact 6503286 gets its confidence from an incorrect rerun answer ("England" instead of "United States"). 22 of the 13,059 predictions changed text between runs, probably due to small floating-point differences. The row is kept and flagged in results/frozen/pre_update_confidence.csv (rerun_correct = false) so a sensitivity check can exclude it.

Splits are stratified on `forgotten_lr1e5` and relation; rare relations are merged into "other".
Load them with `load_real_dataset()` and `load_split(seed, population)` from `src/make_real_dataset.py`.

## Task 24

Mention-count proxy and feature ablation. Counts how often each fact's subject and object appear in the
`NeelNanda/pile-10k` Pile sample (not Pythia's real training counts), then runs a cumulative LightGBM
ablation on the 285 known facts with the frozen splits.

```
python src/mention_counts.py      # downloads pile-10k; or pass --corpus-path file.jsonl
python src/task24_ablation.py
```

Outputs: `results/frozen/mention_counts.csv`, `results/task24_ablation.csv`, `results/task24_ablation.md`.

## Pythia / PopQA smoke test

Run the deterministic 200-question Pythia-160m evaluation from the repository root:

```bash
python src/pythia_popqa_smoke_test.py
```

The script loads raw PopQA test rows, parses each `possible_answers` JSON value,
and counts a hit when a normalized gold answer appears in the generated text.
The first run downloads the dataset and model. Adjust the sample size, batch
size, or random seed with `--sample-size`, `--batch-size`, and `--seed`.

## Controlled Pythia update

Run a pilot fine-tuning update on 128 streamed examples from TinyStories, a
separate synthetic-story dataset rather than PopQA:

```bash
python src/controlled_update.py
```

The script fine-tunes `EleutherAI/pythia-160m` for one epoch and saves the
checkpoint under `results/controlled_update/pythia-160m-tinystories/`. The first
run downloads the model and dataset. Use `--sample-size`, `--batch-size`,
`--max-length`, `--epochs`, `--learning-rate`, and `--seed` to adjust the pilot.
The dataset, split, text column, model, and output directory are also
configurable from the command line. To include a Task 3 selection CSV, pass
`--rehearsal-file`; the selected `fact_id` values are resolved against
`data/processed/popqa_clean.csv` and added as `Q: question` / `A: answer`
examples. For example:

```bash
python src/controlled_update.py --rehearsal-file results/rehearsal/selections/random_budget5_seed0.csv
```

After baseline inference is available, `--only-known` also evaluates the
updated checkpoint on only the baseline-correct facts (929 by default) and
prints the forgetting rate. It saves this subset separately to
`data/processed/post_update_known_results.csv` and
`results/post_update_known_metrics.json`; use the full post-update inference
command below when generating inputs for `forgetting_labels.py`.

```bash
python src/controlled_update.py --rehearsal-file PATH_TO_SELECTION.csv --only-known
```

## Pre-update PopQA inference

After generating `data/processed/popqa_clean.csv`, run baseline inference over
the entire cleaned split:

```bash
python src/pre_update_inference.py
```

This saves an `id`-keyed per-fact prediction, exact-match, and confidence CSV to
`data/processed/pre_update_results.csv`, plus aggregate accuracy and evaluated
fact count in `results/pre_update_metrics.json`. The model, batch size, token
limit, and input/output paths can be overridden with command-line options.
`confidence` is the mean token log-probability of the generated answer.

## Task 16: post-update inference and forgetting labels

Generate the cleaned PopQA CSV, run baseline inference, and then perform the
controlled update before evaluating the updated checkpoint:

```bash
python src/load_popqa.py
python src/pre_update_inference.py
python src/controlled_update.py
python src/pre_update_inference.py --model-name results/controlled_update/pythia-160m-tinystories --output data/processed/post_update_results.csv --metrics results/post_update_metrics.json --match-column post_update_exact_match
python src/forgetting_labels.py
```

The labeler joins predictions by PopQA `id` and checks question/gold-answer
consistency. A fact is labeled only if it was correct before the update:
`forgotten` means post-update incorrect, and `retained` means post-update
correct. Baseline-incorrect facts are excluded because they cannot be shown to
have been forgotten. `forgetting_labels.csv` keeps every eligible fact and marks
an equal-sized, deterministic forgotten/retained subset in `balanced_subset`
(for downstream binary modeling); `--seed` changes that selection. The labeler
uses only Python's standard library and can validate/integrate saved inference
CSVs without loading ML packages.

**Current runtime blocker:** Python 3.14.5 is available here, but `torch`,
`transformers`, and `datasets` are not installed. Therefore no real PopQA
inference, controlled update, or forgetting-label CSV was generated in this
environment. Install the project requirements in a compatible Python
environment, run the commands above in order, and the pipeline will produce the
CSV; the label-generation logic is covered by dependency-free unit tests.

## Task 19

Builds every final table and figure for the report from the existing files in `results/`, then
checks the numbers quoted in the READMEs and `results/*.md` against the CSV/JSON files.

```
python src/aggregate_results.py
```

Output goes to `results/final/`: `tables/` (CSV and Markdown), `figures/` (PNG, 300 dpi),
`numbers_for_report.md`, `consistency_report.md` and `MISSING.md` (inputs that do not exist yet,
which are skipped, not invented). The command exits non-zero if a printed number differs from its
source file; `--strict` also fails on cross-file warnings and `--no-check` skips the check. Run the
check alone with `python src/check_report_numbers.py`.

## Task 9: Relation-controlled analysis

Tests whether relation type hides the popularity effect on forgetting. It runs
Spearman (popularity, `o_pop`, degree vs forgotten) pooled and within each
relation with at least 20 facts, with bootstrap 95% CIs and Benjamini-Hochberg
(FDR) and Bonferroni correction across the within-relation tests. It also fits
a logistic regression on standardised log features, without and with relation
fixed effects, and reports bootstrap CIs for the odds ratios:

```bash
python src/relation_controlled_analysis.py           # default: known-facts lr 1e-5 table
python src/relation_controlled_analysis.py --input data/processed/analysis_table_lr1e-5.csv --tag _all_facts
```

Outputs: `results/relation_controlled<tag>_spearman.csv`, `_logit.csv`, a forest
plot `relation_controlled<tag>.png`, and `_summary.md`, which states the answer.
Options: `--min-facts`, `--n-boot` (default 2000) and `--seed`.
## Task 4: Association rules

Mine Apriori rules (mlxtend) that predict which facts are forgotten. Each fact
becomes items: subject and object popularity quartiles (`pop=q1` is the rarest),
a graph-degree band (`degree=0`, `1-2`, `3-9`, `10+`) and its relation
(`rel=country`). Only rules `X -> forgotten` are kept:

```bash
python src/build_analysis_table.py --labels data/processed/forgetting_labels_lr1e-5.csv \
    --drop-guessable --out data/processed/analysis_table_lr1e-5_known.csv
python src/association_rules.py                      # default: that known-facts table
python src/association_rules.py --input data/processed/analysis_table_lr1e-5.csv --tag _all_facts
```

Outputs are `results/apriori_rules<tag>.csv` (support, confidence and lift for
every rule) and `results/apriori_top_rules<tag>.md` (the top 10 by lift). Use
`--min-support`, `--min-confidence` and `--max-len` to change the thresholds.

## Tasks 14, 18, 25: Comparing label sets

`src/compare_label_sets.py` runs the same analyses on several label sets and
compares them: forgetting rate, Spearman (popularity, `o_pop`, degree), the
forgetting rate per popularity quartile, k-means cluster spread and, with
`--apriori`, the Task 4 rules. Each run is `NAME=PATH`, pointing to a
forgetting-labels CSV or an analysis table. Guessed facts are dropped unless
you pass `--keep-guessable`; give each run its own pre-update results with
`--pre NAME=PATH` (the default is `data/processed/pre_update_results.csv`).

```bash
# Task 14: seed stability, using the 3 label sets from Task 10
python src/compare_label_sets.py --tag seeds \
    seed1=data/processed/forgetting_labels_seed1.csv \
    seed2=data/processed/forgetting_labels_seed2.csv \
    seed3=data/processed/forgetting_labels_seed3.csv

# Pilot that has already run: default update vs lr 1e-5 update
python src/compare_label_sets.py --tag pilot_updates \
    default_lr5e-5=data/processed/forgetting_labels.csv \
    lr1e-5=data/processed/forgetting_labels_lr1e-5.csv

# Task 18: controlled update versus Pythia checkpoint scenario
python src/compare_label_sets.py --tag checkpoint_scenario --apriori \
    --title 'Task 18: controlled update vs Pythia checkpoint scenario' \
    controlled=data/processed/forgetting_labels_lr1e-5.csv \
    checkpoint=results/frozen/labels_pythia160m_checkpoints.csv

# Task 25: Pythia-160m versus Pythia-410m
python src/compare_label_sets.py --tag cross_models --apriori \
    --title 'Task 25: Pythia cross-model comparison' \
    pythia160m=results/frozen/labels_pythia160m_checkpoints.csv \
    pythia410m=results/frozen/labels_pythia410m.csv
```

The OLMo condition is unavailable because Task 23 concluded that OLMo weights
could not be downloaded or evaluated in the available environment. Task 25
therefore reports the completed Pythia comparison and explicitly marks OLMo as
deferred instead of fabricating results.

Outputs: `results/compare_<tag>_runs.csv` (one row per run),
`compare_<tag>_summary.csv` (mean, SD, min and max) and `compare_<tag>.md`
(tables plus the verdict).
