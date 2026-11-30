from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from src.real_label_classifiers import (
        DEFAULT_DATASET_PATH, DEFAULT_SPLITS_DIR, METRIC_NAMES, PREDICTOR_BASE_COLUMNS,
        RELATION_FEATURES, SEEDS, TARGET_COLUMN, evaluate_test_scores, fit_predict_test_scores,
        load_frozen_dataset, load_frozen_split, make_lightgbm_classifier,
        prevalence_test_scores, select_population,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.real_label_classifiers import (
        DEFAULT_DATASET_PATH, DEFAULT_SPLITS_DIR, METRIC_NAMES, PREDICTOR_BASE_COLUMNS,
        RELATION_FEATURES, SEEDS, TARGET_COLUMN, evaluate_test_scores, fit_predict_test_scores,
        load_frozen_dataset, load_frozen_split, make_lightgbm_classifier,
        prevalence_test_scores, select_population,
    )

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
ENRICHED_PATH = ROOT / "results" / "frozen" / "real_dataset_enriched.csv"
MENTIONS_PATH = ROOT / "results" / "frozen" / "mention_counts.csv"
OUT_CSV = ROOT / "results" / "task24_ablation.csv"
OUT_MD = ROOT / "results" / "task24_ablation.md"
POPULATION = "known"
MENTION_COLUMNS = ("subject_mentions_log", "object_mentions_log")
GRAPH_COLUMNS = ("degree",)
FORBIDDEN = {"forgotten_lr1e5", "forgotten_default", "guessable", "guess_count"}


def feature_groups(columns: set[str]) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """Cumulative (name, added columns) steps; confidence is skipped when absent."""
    steps = [
        ("popularity", list(PREDICTOR_BASE_COLUMNS)),
        ("+ graph", list(GRAPH_COLUMNS)),
        ("+ relation one-hots", list(RELATION_FEATURES)),
    ]
    notes = []
    if "confidence" in columns:
        steps.append(("+ confidence", ["confidence"]))
    else:
        notes.append("Confidence step skipped: `real_dataset_enriched.csv` has no `confidence` column.")
    steps.append(("+ mention counts", list(MENTION_COLUMNS)))
    for _, cols in steps:
        bad = FORBIDDEN & set(cols)
        if bad:
            raise ValueError(f"forbidden feature columns: {sorted(bad)}")
    return steps, notes


def run_ablation(dataset: pd.DataFrame, steps, splits_dir: Path, population: str = POPULATION,
                 seeds=SEEDS) -> pd.DataFrame:
    """Per-seed metrics for each cumulative LightGBM step plus the prevalence baseline."""
    selected = select_population(dataset, population)
    labels = selected[TARGET_COLUMN].to_numpy()
    rows = []
    used: list[str] = []
    for name, cols in steps:
        used = used + cols
        for seed in seeds:
            split = load_frozen_split(dataset, population, seed, splits_dir)
            scores = fit_predict_test_scores(
                make_lightgbm_classifier(seed), selected[used], labels, split)
            rows.append({"step": name, "n_features": len(used), "seed": seed,
                         **evaluate_test_scores(labels, split, scores)})
    for seed in seeds:
        split = load_frozen_split(dataset, population, seed, splits_dir)
        scores = prevalence_test_scores(labels[split.train], len(split.test))
        rows.append({"step": "prevalence baseline", "n_features": 0, "seed": seed,
                     **evaluate_test_scores(labels, split, scores)})
    return pd.DataFrame(rows)


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    grouped = per_seed.groupby("step", sort=False)
    out = pd.DataFrame({"n_features": grouped["n_features"].first()})
    for metric in METRIC_NAMES:
        out[f"{metric}_mean"] = grouped[metric].mean()
        out[f"{metric}_std"] = grouped[metric].std(ddof=1)
    return out.reset_index()


def proxy_notes(dataset: pd.DataFrame) -> dict:
    out = {}
    for name, pop in (("known", select_population(dataset, "known")), ("all", dataset)):
        rho, _ = spearmanr(pop["subject_mentions"], pop["subject_pop_log"])
        out[name] = {"n": len(pop), "zero_subject": float((pop["subject_mentions"] == 0).mean()),
                     "zero_object": float((pop["object_mentions"] == 0).mean()), "rho": float(rho)}
    return out


def verdict(summary: pd.DataFrame) -> str:
    rows = summary.set_index("step")
    steps = [s for s in rows.index if s != "prevalence baseline"]
    before, after = rows.loc[steps[-2]], rows.loc[steps[-1]]
    delta = after["auprc_mean"] - before["auprc_mean"]
    spread = max(before["auprc_std"], after["auprc_std"])
    if delta > spread:
        word = "helped"
    elif delta < -spread:
        word = "hurt"
    else:
        word = "did not clearly help"
    return (f"Adding the mention counts {word}: AUPRC changed by {delta:+.3f} "
            f"({before['auprc_mean']:.3f} to {after['auprc_mean']:.3f}), "
            f"against a seed std of about {spread:.3f}.")


def to_markdown(summary: pd.DataFrame, proxy: dict, notes: list[str], n_known: int) -> str:
    def cell(row, metric):
        return f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_std']:.3f}"

    lines = ["# Task 24: feature-group ablation", "",
             f"LightGBM, target `forgotten_lr1e5`, known population ({n_known} facts), "
             "frozen splits seed 0-2. Mean ± std over 3 seeds. Features are added cumulatively.", "",
             "| step | features | AUPRC | F1 | recall@1 | recall@5 | recall@10 |",
             "|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r['step']} | {int(r['n_features'])} | "
                     + " | ".join(cell(r, m) for m in METRIC_NAMES) + " |")
    lines += ["", "The prevalence baseline predicts the train forgotten rate for every fact, "
              "so its AUPRC equals the test prevalence.", ""]
    lines += [f"- {n}" for n in notes] + [""]
    k, a = proxy["known"], proxy["all"]
    lines += [
        "## How noisy is the mention-count proxy",
        "",
        "The counts come from the 10,000-document `NeelNanda/pile-10k` sample of the Pile "
        "(whole-phrase, case-insensitive match of the PopQA subject and object strings). "
        "They are not the real counts from the Pythia training data, so many entities have zero mentions.",
        "",
        f"- Facts with zero subject mentions: {k['zero_subject']:.1%} (known, n={k['n']}), "
        f"{a['zero_subject']:.1%} (all, n={a['n']}).",
        f"- Facts with zero object mentions: {k['zero_object']:.1%} (known), {a['zero_object']:.1%} (all).",
        f"- Spearman correlation of subject mention count with `subject_pop_log`: "
        f"{k['rho']:.3f} (known), {a['rho']:.3f} (all).",
        "",
        verdict(summary),
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 24 LightGBM feature-group ablation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--enriched", type=Path, default=ENRICHED_PATH)
    parser.add_argument("--mentions", type=Path, default=MENTIONS_PATH)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--out-csv", type=Path, default=OUT_CSV)
    parser.add_argument("--out-md", type=Path, default=OUT_MD)
    args = parser.parse_args()

    dataset = load_frozen_dataset(args.dataset)
    mentions = pd.read_csv(args.mentions)
    dataset = dataset.merge(mentions, on="id", how="left", validate="one_to_one")
    if dataset[list(MENTION_COLUMNS)].isna().any().any():
        raise ValueError("mention counts are missing for some facts")
    enriched_cols = set(pd.read_csv(args.enriched, nrows=0).columns) if args.enriched.exists() else set()
    if "confidence" in enriched_cols:
        conf = pd.read_csv(args.enriched, usecols=["id", "confidence"])
        dataset = dataset.merge(conf, on="id", how="left", validate="one_to_one")
        if dataset["confidence"].isna().any():
            raise ValueError("confidence is missing for some facts")
    steps, notes = feature_groups(enriched_cols)
    per_seed = run_ablation(dataset, steps, args.splits_dir)
    summary = summarize(per_seed)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_csv, index=False)
    n_known = len(select_population(dataset, POPULATION))
    args.out_md.write_text(to_markdown(summary, proxy_notes(dataset), notes, n_known) + "\n",
                           encoding="utf-8")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
