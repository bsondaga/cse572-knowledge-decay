from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito colors, one per method, reused in every figure.
COLORS = {
    "prevalence": "#999999",
    "popularity_only": "#56B4E9",
    "logistic_regression": "#0072B2",
    "lightgbm": "#E69F00",
    "graphsage": "#009E73",
    "none": "#999999",
    "random": "#56B4E9",
    "popanchor": "#F0E442",
    "rarest": "#D55E00",
    "risk_based": "#CC79A7",
    "lr1e-5": "#0072B2",
    "default": "#D55E00",
    "known": "#0072B2",
    "all": "#E69F00",
}
LABELS = {
    "prevalence": "Prevalence baseline",
    "popularity_only": "Popularity only (LR)",
    "logistic_regression": "Logistic regression",
    "lightgbm": "LightGBM",
    "graphsage": "GraphSAGE",
    "none": "No rehearsal",
    "random": "Random",
    "popanchor": "PopAnchor",
    "rarest": "Rarest",
    "risk_based": "Risk-based",
}


class MissingInput(Exception):
    def __init__(self, paths):
        self.paths = list(paths)
        super().__init__(", ".join(self.paths))


@dataclass
class Table:
    name: str
    df: pd.DataFrame
    caption: str


def need(root: Path, *relpaths: str) -> None:
    missing = [p for p in relpaths if not (root / p).exists()]
    if missing:
        raise MissingInput(missing)


def read(root: Path, rel: str) -> pd.DataFrame:
    return pd.read_csv(root / rel)


def read_json(root: Path, rel: str) -> dict:
    return json.loads((root / rel).read_text(encoding="utf-8"))


def fmt_cell(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}" if abs(int(value)) >= 10000 else str(int(value))
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "—"
        if value != 0 and abs(value) < 0.001:
            return f"{value:.1e}"
        return f"{value:.3f}"
    return str(value)


def to_markdown(df: pd.DataFrame, caption: str = "") -> str:
    lines = []
    if caption:
        lines += [caption, ""]
    lines.append("| " + " | ".join(map(str, df.columns)) + " |")
    lines.append("|" + "---|" * len(df.columns))
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt_cell(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def write_table(table: Table, out_dir: Path) -> None:
    tdir = out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    table.df.to_csv(tdir / f"{table.name}.csv", index=False)
    (tdir / f"{table.name}.md").write_text(to_markdown(table.df, table.caption), encoding="utf-8")


# ---------------------------------------------------------------- tables

def build_dataset(root: Path) -> list[Table]:
    need(root, "results/frozen/real_dataset.csv", "results/post_update_metrics.json",
         "results/pre_update_metrics.json")
    data = read(root, "results/frozen/real_dataset.csv")
    post = read_json(root, "results/post_update_metrics.json")
    pre = read_json(root, "results/pre_update_metrics.json")
    known = data[data["guessable"] == 0]
    counts = pd.DataFrame([
        ("PopQA facts evaluated", post["evaluated_facts"]),
        ("Known facts (answered correctly before the update)", pre["correct_facts"]),
        ("Frozen dataset rows", len(data)),
        ("Guessable (same answer to 10 or more questions of the relation)", int(data["guessable"].sum())),
        ("Non-guessable known facts (primary population)", len(known)),
    ], columns=["quantity", "count"])
    rows = []
    for update, col, lr in (("Default update", "forgotten_default", "5e-5"),
                            ("Small update", "forgotten_lr1e5", "1e-5")):
        for pop, d in (("all known (929)", data), ("non-guessable (285)", known)):
            rows.append((update, lr, pop, len(d), int(d[col].sum()), d[col].mean()))
    rates = pd.DataFrame(rows, columns=["update", "learning_rate", "population", "n_facts",
                                        "forgotten", "forgetting_rate"])
    out = [Table("dataset_counts", counts, "Table 1a. Dataset and label counts."),
           Table("forgetting_rates", rates,
                 "Table 1b. Forgetting rate per update (frozen labels, results/frozen/real_dataset.csv).")]
    seed_files = [f"results/seeds/forgetting_rate_seed{s}.json" for s in (0, 1, 2)]
    if all((root / f).exists() for f in seed_files):
        recs = [read_json(root, f) for f in seed_files]
        seeds = pd.DataFrame({
            "seed": [r["seed"] for r in recs], "learning_rate": [r["learning_rate"] for r in recs],
            "evaluated_facts": [r["evaluated_facts"] for r in recs],
            "forgotten_facts": [r["forgotten_facts"] for r in recs],
            "forgetting_rate_929": [r["forgetting_rate"] for r in recs],
        })
        if (root / "results/compare_seeds_runs.csv").exists():
            runs = read(root, "results/compare_seeds_runs.csv")
            seeds["forgetting_rate_285"] = runs["forget_rate"].to_numpy()[:len(seeds)]
        out.append(Table("seed_forgetting_rates", seeds,
                         "Table 1c. Forgetting rate for 3 update seeds (lr 1e-5). Seed 2 is lower "
                         "(about 25% on all 929 facts) and is shown as is."))
    return out


def build_spearman(root: Path) -> list[Table]:
    need(root, "results/relation_controlled_spearman.csv")
    cols = ["population", "relation", "predictor", "n", "forget_rate", "spearman_rho",
            "ci_low", "ci_high", "p_value", "p_fdr_bh"]
    parts = []
    for pop, rel in (("non-guessable (285)", "results/relation_controlled_spearman.csv"),
                     ("all known (929)", "results/relation_controlled_all_facts_spearman.csv")):
        if (root / rel).exists():
            d = read(root, rel)
            d.insert(0, "population", pop)
            parts.append(d[cols])
    df = pd.concat(parts, ignore_index=True)
    out = [Table("spearman", df,
                 "Table 2a. Spearman correlation with forgetting (lr 1e-5). 95% bootstrap CI; FDR = "
                 "Benjamini-Hochberg across the within-relation tests (blank for the pooled rows).")]
    if (root / "results/relation_controlled_logit.csv").exists():
        logit = read(root, "results/relation_controlled_logit.csv")
        logit = logit[logit["term"] != "intercept"][["model", "term", "odds_ratio", "or_ci_low", "or_ci_high"]]
        out.append(Table("logit_odds_ratios", logit,
                         "Table 2b. Logistic-regression odds ratios per 1 SD (non-guessable facts)."))
    return out


def build_clusters_rules(root: Path) -> list[Table]:
    need(root, "results/apriori_rules.csv")
    out = []
    if (root / "results/kmeans_profiles_lr1e-5_known.csv").exists():
        prof = read(root, "results/kmeans_profiles_lr1e-5_known.csv").sort_values("cluster")
        out.append(Table("kmeans_profiles", prof,
                         "Table 3a. k-means clusters (non-guessable facts, lr 1e-5)."))
    rules = read(root, "results/apriori_rules.csv").sort_values("lift", ascending=False).head(10)
    rules = rules[["antecedents", "n_facts", "support", "confidence", "lift"]]
    out.append(Table("apriori_top_rules", rules,
                     "Table 3b. Top 10 Apriori rules (X -> forgotten) by lift, 285 non-guessable facts."))
    return out


PRED_NAMES = {
    "logistic_regression_full": "logistic_regression",
    "lightgbm_full": "lightgbm",
    "logistic_regression_popularity_only": "popularity_only",
    "prevalence": "prevalence",
    "graphsage": "graphsage",
}
METRICS = ["auprc", "f1", "recall_at_1", "recall_at_5", "recall_at_10"]


def build_predictors(root: Path) -> list[Table]:
    need(root, "results/task5_summary.csv")
    t5 = read(root, "results/task5_summary.csv")
    frames = [t5]
    if (root / "results/task8_graphsage_summary.csv").exists():
        frames.append(read(root, "results/task8_graphsage_summary.csv"))
    allm = pd.concat(frames, ignore_index=True)
    allm = allm[allm["model"].isin(PRED_NAMES)].copy()
    allm["method"] = allm["model"].map(PRED_NAMES)
    keep = ["population", "method", "n_seeds"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")]
    order = {m: i for i, m in enumerate(["prevalence", "popularity_only", "logistic_regression",
                                         "lightgbm", "graphsage"])}
    allm["_rank"] = allm["method"].map(order)
    allm["_pop"] = (allm["population"] != "known").astype(int)
    allm = allm.sort_values(["_pop", "_rank"])
    out = [Table("predictors", allm[keep].reset_index(drop=True),
                 "Table 4a. Forgetting-risk predictors, mean and std over 3 frozen split seeds "
                 "(43 test facts per seed for the 285-fact population).")]
    if (root / "results/task13_graph_ablation_summary.csv").exists():
        ab = read(root, "results/task13_graph_ablation_summary.csv")
        out.append(Table("graph_ablation", ab[["population", "condition", "n_seeds"] +
                                              [f"{m}_{s}" for m in ("auprc", "f1", "recall_at_10")
                                               for s in ("mean", "std")]],
                         "Table 4b. Graph ablation (Task 13): GraphSAGE with the real graph, no edges "
                         "and shuffled edges, versus LightGBM variants."))
    if (root / "results/task17_final_predictor_table.csv").exists():
        t17 = read(root, "results/task17_final_predictor_table.csv")
        out.append(Table("predictors_enriched", t17[["model", "n_features", "auprc_mean", "auprc_std", "f1_mean",
                                                     "f1_std", "recall_at_10_mean", "recall_at_10_std"]],
                         "Table 4c. Original (18) versus enriched (26) features (Task 17)."))
    return out


def build_task24(root: Path) -> list[Table]:
    need(root, "results/task24_ablation.csv")
    d = read(root, "results/task24_ablation.csv")
    cols = [c for c in ["step", "n_features"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")]
            if c in d.columns]
    has_conf = bool((d["step"] == "+ confidence").any())
    cap = ("Table 5. Cumulative LightGBM feature-group ablation (Task 24), 285 facts, 3 seeds. "
           + ("Includes the pre-update confidence step (Task 7B)." if has_conf
              else "The confidence step is not in this file yet."))
    out = [Table("feature_ablation", d[cols], cap)]
    enriched = "results/frozen/real_dataset_enriched.csv"
    if (root / enriched).exists():
        e = read(root, enriched)
        if "confidence" in e.columns:
            from scipy.stats import spearmanr
            rows = []
            for name, pop in (("non-guessable (285)", e[e["guessable"] == 0]), ("all known (929)", e)):
                rho, p = spearmanr(pop["confidence"], pop["forgotten_lr1e5"])
                c = pop["confidence"]
                rows.append((name, len(pop), c.min(), c.median(), c.max(), rho, p))
            out.append(Table("confidence_summary", pd.DataFrame(
                rows, columns=["population", "n", "min", "median", "max", "spearman_rho", "p_value"]),
                "Table 5b. Pre-update confidence (mean token log-probability, 0 or negative) and its Spearman "
                "correlation with forgotten_lr1e5. Recomputed in a rerun that is not bit-identical to the run "
                "behind the frozen labels (fact 6503286 is flagged in results/frozen/pre_update_confidence.csv)."))
    return out


def build_rehearsal(root: Path) -> list[Table]:
    need(root, "results/rehearsal/pilot_summary.csv")
    d = read(root, "results/rehearsal/pilot_summary.csv")
    seeds = sorted(set(d["n_seeds"].astype(int)))
    budgets = sorted(set(d["budget_pct"].astype(int)))
    d = d.assign(method=d["strategy"],
                 forgetting_rate=d["mean_forgetting_all"],
                 reduction_vs_none_pp=d["mean_reduction_all_pp"])
    cols = ["method", "budget_pct", "n_seeds", "forgetting_rate", "std_forgetting_all", "reduction_vs_none_pp"]
    cap = (f"Table 6. Rehearsal at an equal budget of {', '.join(map(str, budgets))}% of 285 facts, "
           f"{'/'.join(map(str, seeds))} seed(s) in the data (seed 0 only). "
           "A single run has no std, so none is reported.")
    return [Table("rehearsal", d[cols], cap)]


def build_attack(root: Path) -> list[Table]:
    need(root, "results/false_fact_experiments/attack_seed0_summary.csv")
    d = read(root, "results/false_fact_experiments/attack_seed0_summary.csv")
    d = d.rename(columns={"pop_bucket": "popularity_bucket"})
    total = pd.DataFrame([{
        "popularity_bucket": "all", "targets": d["targets"].sum(),
        "successful_attacks": d["successful_attacks"].sum(),
        "attack_success_rate": d["successful_attacks"].sum() / d["targets"].sum(),
        "true_answer_retention": float(np.average(d["true_answer_retention"], weights=d["targets"])),
    }])
    d = pd.concat([d.astype({"popularity_bucket": str}), total], ignore_index=True)
    return [Table("attack", d, "Table 7. False-fact injection without a defense, by subject-popularity "
                                "bucket (0 = rarest). 1 seed, 5 targets per bucket. Defense runs are in Table 7b.")]


def build_seed_stability(root: Path) -> list[Table]:
    need(root, "results/compare_seeds_runs.csv")
    out = []
    for name, rel, pop in (("seed_stability_285", "results/compare_seeds_runs.csv", "285 non-guessable facts"),
                           ("seed_stability_929", "results/compare_seeds_all_facts_runs.csv", "all 929 known facts")):
        if (root / rel).exists():
            d = read(root, rel)
            cols = [c for c in ["run", "n_facts", "forget_rate", "rho_s_pop", "p_s_pop", "rho_o_pop",
                                "rho_degree", "p_degree", "gap_q1_minus_q4"] if c in d.columns]
            out.append(Table(name, d[cols], f"Table 8. Seed stability, lr 1e-5, {pop}."))
    return out


def build_scenarios(root: Path) -> list[Table]:
    need(root, "results/compare_checkpoint_scenario_runs.csv")
    out = []
    d = read(root, "results/compare_checkpoint_scenario_runs.csv")
    cols = [c for c in ["run", "n_facts", "forget_rate", "rho_s_pop", "p_s_pop", "rho_o_pop",
                        "rho_degree", "gap_q1_minus_q4"] if c in d.columns]
    out.append(Table("checkpoint_scenario", d[cols],
                     "Table 9a. Controlled update (Pythia-160m) versus checkpoint scenario (step 50000 to 143000)."))
    if (root / "results/task22_final_table.csv").exists():
        t = read(root, "results/task22_final_table.csv")
        cols = ["row_name", "row_type", "eval_set", "n_features", "auprc_mean", "auprc_std",
                "auprc_lift_mean", "f1_mean", "recall_at_10_mean", "recall_at_10_std"]
        out.append(Table("pythia410m_predictors", t[cols],
                         "Table 9b. Pythia-410m predictors and 160m-to-410m transfer (Task 22). "
                         "Context rows use a different population (prevalence about 0.54), so compare lift."))
    rows = []
    for label, rel in (("Pythia-160m controlled update (lr 1e-5)", None),
                       ("Pythia-160m checkpoints 50000 to 143000", "results/frozen/pythia160m_checkpoint_summary.json"),
                       ("Pythia-410m controlled update (lr 1e-5)", "results/frozen/pythia410m_summary.json")):
        if rel and (root / rel).exists():
            j = read_json(root, rel)
            rows.append((label, j["known_facts"], j["forgotten_facts"], j["forgetting_rate"]))
    if rows:
        out.append(Table("model_forgetting_rates", pd.DataFrame(
            rows, columns=["scenario", "known_facts", "forgotten_facts", "forgetting_rate"]),
            "Table 9c. Known facts and forgetting rate per model or scenario."))
    return out


DEFENSE_NAMES = {"attack": "No defense", "random_defense": "Random rehearsal",
                 "risk_based_defense": "Risk-based rehearsal"}


def build_defense(root: Path) -> list[Table]:
    need(root, "results/task16_defense_summary.csv", "results/task16_defense_by_bucket.csv")
    d = read(root, "results/task16_defense_summary.csv")
    seeds = sorted(set(d["seed"].astype(int)))
    targets = sorted(set(d["targets"].astype(int)))
    budget = int(d["rehearsal_facts"].max())
    d = d.assign(defense=d["condition"].map(DEFENSE_NAMES).fillna(d["condition"]),
                 other_incorrect_rate=d["other_incorrect"] / d["targets"])
    cols = ["defense", "targets", "rehearsal_facts", "target_overlap", "attack_success_rate",
            "true_answer_retention", "other_incorrect_rate", "attack_reduction_pp", "retention_change_pp"]
    seed_txt = f"{len(seeds)} seed (seed {seeds[0]})" if len(seeds) == 1 else f"{len(seeds)} seeds"
    cap = (f"Table 7b. False-fact injection with and without a rehearsal defense: {seed_txt}, "
           f"{targets[0]} targets, one {budget}-fact rehearsal budget (10% of 285). Rehearsal runs have "
           f"{budget} extra training examples and no matched-exposure control; target_overlap counts "
           "rehearsed facts that were also attack targets.")
    b = read(root, "results/task16_defense_by_bucket.csv")
    b = b.assign(defense=b["condition"].map(DEFENSE_NAMES).fillna(b["condition"]))
    b = b.rename(columns={"pop_bucket": "popularity_bucket"})[
        ["defense", "popularity_bucket", "targets", "attack_success_rate", "true_answer_retention"]]
    return [Table("defense", d[cols], cap),
            Table("defense_by_bucket", b, "Table 7c. Defense results by subject-popularity bucket "
                                          "(0 = rarest), 5 targets per bucket per condition.")]


def build_olmo(root: Path) -> list[Table]:
    need(root, "results/task23_olmo_feasibility.json")
    j = read_json(root, "results/task23_olmo_feasibility.json")
    passed = bool(j.get("architecture_import_passed"))
    rows = [
        ("Architecture (OlmoConfig, OlmoForCausalLM import)", "passed" if passed else "failed",
         "GO" if passed else "NO-GO"),
        ("Memory for FP32 inference",
         f"weights about {j['estimated_fp32_weight_gib']} GiB vs {j['available_ram_gib']} GiB RAM available "
         f"({j['total_ram_gib']} GiB total), CUDA {'available' if j.get('cuda_available') else 'not available'}",
         j["fp32_inference_decision"]),
        ("Full fine-tuning", "needs gradients and optimizer states on top of the weights",
         j["full_finetuning_decision"]),
        ("Model run", f"weights cached: {j.get('model_weights_cached')}; model loaded: {j.get('model_loaded')}; "
                      f"inference run: {j.get('inference_executed')}; fine-tuning run: {j.get('finetuning_executed')}",
         "no OLMo results"),
        ("Cross-model evaluation", "no OLMo accuracy or forgetting rate exists", str(j.get("cross_model_status"))),
    ]
    df = pd.DataFrame(rows, columns=["checked", "result", "decision"])
    return [Table("olmo_feasibility", df,
                  f"Table 9d. {j.get('model', 'OLMo')} feasibility (Task 23): a resource assessment "
                  "(RAM, CUDA, import check), not a run. Nothing was downloaded or evaluated.")]


def build_cross_models(root: Path) -> list[Table]:
    need(root, "results/compare_cross_models_runs.csv")
    d = read(root, "results/compare_cross_models_runs.csv")
    scenario = {"pythia160m": "checkpoint step 50000 to 143000 (no controlled update)",
                "pythia410m": "controlled TinyStories update, lr 1e-5"}
    d.insert(1, "scenario", d["run"].map(scenario).fillna(""))
    cols = [c for c in ["run", "scenario", "n_facts", "forget_rate", "rho_s_pop", "p_s_pop", "rho_o_pop",
                        "rho_degree", "gap_q1_minus_q4", "kmeans_forget_spread"] if c in d.columns]
    cap = ("Table 9e. Pythia-160m versus Pythia-410m (Task 25). The two runs are not directly comparable: "
           "they use different updates (160m checkpoint scenario, 410m controlled update) and different "
           "populations (n_facts differ, and the forgetting rates are 34% versus 13%). OLMo is deferred (Task 23).")
    return [Table("cross_models", d[cols], cap)]


BUILDERS = [
    ("1 Dataset and labels", build_dataset),
    ("2 Spearman correlation", build_spearman),
    ("3 k-means and Apriori", build_clusters_rules),
    ("4 Predictor comparison", build_predictors),
    ("5 Feature ablation (Task 24)", build_task24),
    ("6 Rehearsal comparison (Task 11)", build_rehearsal),
    ("7 False-fact injection (Task 12)", build_attack),
    ("7b False-fact defense (Task 16)", build_defense),
    ("8 Seed stability (Task 14)", build_seed_stability),
    ("9 Checkpoint scenario and larger model", build_scenarios),
    ("9d OLMo feasibility (Task 23)", build_olmo),
    ("9e Pythia cross-model comparison (Task 25)", build_cross_models),
]


# --------------------------------------------------------------- figures

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "figure.figsize": (8, 4.5),
        "savefig.dpi": 300, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.3,
        "axes.axisbelow": True,
    })
    return plt


def save(plt, fig, out_dir: Path, name: str) -> None:
    fdir = out_dir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fdir / f"{name}.png", dpi=300)
    plt.close(fig)


def fig_popularity(root: Path, out_dir: Path) -> bool:
    series = [("known", "Non-guessable (285 facts)", "results/spearman_bins_lr1e-5_known.csv"),
              ("all", "All known (929 facts)", "results/spearman_bins_lr1e-5.csv")]
    present = [s for s in series if (root / s[2]).exists()]
    if not present:
        return False
    plt = style()
    fig, ax = plt.subplots()
    for key, label, rel in present:
        d = read(root, rel)
        ax.plot(d["pop_bin"] + 1, d["forget_rate"] * 100, marker="o", color=COLORS[key], label=label, lw=2)
    ax.set_xlabel("Subject popularity quintile (1 = rarest)")
    ax.set_ylabel("Forgotten facts (%)")
    ax.set_xticks(range(1, 6))
    ax.set_ylim(0, 100)
    ax.set_title("Forgetting rate by subject popularity (lr 1e-5)")
    ax.legend(frameon=False)
    save(plt, fig, out_dir, "fig_popularity_vs_forgetting")
    return True


def fig_predictors(tables: dict[str, Table], out_dir: Path) -> bool:
    if "predictors" not in tables:
        return False
    d = tables["predictors"].df
    d = d[d["population"] == "known"]
    prev = d[d["method"] == "prevalence"]
    bars = d[d["method"] != "prevalence"]
    plt = style()
    fig, ax = plt.subplots()
    x = np.arange(len(bars))
    ax.bar(x, bars["auprc_mean"], yerr=bars["auprc_std"], capsize=5,
           color=[COLORS[m] for m in bars["method"]])
    if len(prev):
        level = float(prev["auprc_mean"].iloc[0])
        ax.axhline(level, color=COLORS["prevalence"], ls="--", lw=2.5,
                   label=f"Prevalence baseline ({level:.2f})")
        ax.legend(frameon=False, loc="upper right")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[m] for m in bars["method"]], rotation=15, ha="right")
    ax.set_ylabel("AUPRC (mean ± std, 3 seeds)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Predicting forgotten facts (285 non-guessable facts)")
    save(plt, fig, out_dir, "fig_predictor_auprc")
    return True


def fig_rehearsal(tables: dict[str, Table], out_dir: Path) -> bool:
    if "rehearsal" not in tables:
        return False
    d = tables["rehearsal"].df
    plt = style()
    fig, ax = plt.subplots()
    x = np.arange(len(d))
    ax.bar(x, d["forgetting_rate"] * 100, color=[COLORS[m] for m in d["method"]])
    base = d.loc[d["method"] == "none", "forgetting_rate"]
    if len(base):
        ax.axhline(float(base.iloc[0]) * 100, color="#555555", ls="--", lw=1.5, label="No rehearsal level")
        ax.legend(frameon=False, loc="upper left")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(m, m) for m in d["method"]], rotation=15, ha="right")
    ax.set_ylabel("Forgotten facts (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Rehearsal at a {int(d['budget_pct'].iloc[0])}% budget (1 seed, seed 0)")
    save(plt, fig, out_dir, "fig_rehearsal")
    return True


def fig_attack(tables: dict[str, Table], out_dir: Path) -> bool:
    if "attack" not in tables:
        return False
    d = tables["attack"].df
    d = d[d["popularity_bucket"] != "all"]
    plt = style()
    fig, ax = plt.subplots()
    x = np.arange(len(d))
    w = 0.38
    b1 = ax.bar(x - w / 2, d["attack_success_rate"] * 100, w, color=COLORS["rarest"], label="Attack success")
    b2 = ax.bar(x + w / 2, d["true_answer_retention"] * 100, w, color=COLORS["logistic_regression"],
                label="True answer kept")
    ax.bar_label(b1, fmt="%.0f%%", padding=3, fontsize=12)
    ax.bar_label(b2, fmt="%.0f%%", padding=3, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}" for b in d["popularity_bucket"]])
    ax.set_xlabel("Subject popularity bucket (0 = rarest, 5 targets each)")
    ax.set_ylabel("Targets (%)")
    ax.set_ylim(0, 100)
    ax.set_title("False-fact injection, no defense (1 seed)")
    ax.legend(frameon=False)
    save(plt, fig, out_dir, "fig_attack")
    return True


def fig_defense(tables: dict[str, Table], out_dir: Path) -> bool:
    if "defense" not in tables:
        return False
    d = tables["defense"].df
    plt = style()
    fig, ax = plt.subplots()
    x = np.arange(len(d))
    w = 0.38
    b1 = ax.bar(x - w / 2, d["attack_success_rate"] * 100, w, color=COLORS["rarest"], label="Attack success")
    b2 = ax.bar(x + w / 2, d["true_answer_retention"] * 100, w, color=COLORS["logistic_regression"],
                label="True answer kept")
    ax.bar_label(b1, fmt="%.0f%%", padding=3, fontsize=12)
    ax.bar_label(b2, fmt="%.0f%%", padding=3, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(d["defense"])
    ax.set_ylabel("Targets (%)")
    ax.set_ylim(0, 100)
    ax.set_title("False-fact injection, with and without rehearsal (1 seed, 20 targets)", fontsize=13)
    ax.legend(frameon=False, loc="upper left")
    save(plt, fig, out_dir, "fig_defense")
    return True


def fig_seeds(tables: dict[str, Table], out_dir: Path) -> bool:
    if "seed_forgetting_rates" not in tables:
        return False
    d = tables["seed_forgetting_rates"].df
    plt = style()
    fig, ax = plt.subplots()
    x = np.arange(len(d))
    w = 0.38
    ax.bar(x - w / 2, d["forgetting_rate_929"] * 100, w, color=COLORS["all"], label="All known (929)")
    if "forgetting_rate_285" in d.columns:
        ax.bar(x + w / 2, d["forgetting_rate_285"] * 100, w, color=COLORS["known"], label="Non-guessable (285)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Seed {s}" for s in d["seed"]])
    ax.set_ylabel("Forgotten facts (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Forgetting rate by update seed (lr 1e-5)")
    ax.legend(frameon=False)
    save(plt, fig, out_dir, "fig_seed_forgetting")
    return True


# ------------------------------------------------------------------ main

def build_all(root: Path, out_dir: Path) -> tuple[dict[str, Table], list[tuple[str, list[str]]]]:
    tables: dict[str, Table] = {}
    missing: list[tuple[str, list[str]]] = []
    for title, fn in BUILDERS:
        try:
            for t in fn(root):
                tables[t.name] = t
                write_table(t, out_dir)
        except MissingInput as e:
            missing.append((title, e.paths))
            print(f"{title} not available (missing: {', '.join(e.paths)})")
    figs = [fig_popularity(root, out_dir), fig_predictors(tables, out_dir),
            fig_rehearsal(tables, out_dir), fig_attack(tables, out_dir), fig_defense(tables, out_dir),
            fig_seeds(tables, out_dir)]
    print(f"tables: {len(tables)}, figures: {sum(figs)}")
    return tables, missing


def write_missing(missing: list[tuple[str, list[str]]], out_dir: Path) -> None:
    lines = ["# Missing inputs", "",
             "Nothing below was invented. Each item is skipped until its files exist; "
             "re-run `python src/aggregate_results.py` once they land.", ""]
    if not missing:
        lines.append("Nothing is missing.")
    for title, paths in missing:
        lines.append(f"- {title}: not available. Missing: " + ", ".join(f"`{p}`" for p in paths))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "MISSING.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the final report tables and figures.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--no-check", action="store_true", help="skip the consistency check")
    parser.add_argument("--strict", action="store_true", help="fail the check on cross-file warnings too")
    args = parser.parse_args()
    out_dir = args.out or args.root / "results" / "final"
    tables, missing = build_all(args.root, out_dir)
    write_missing(missing, out_dir)
    if args.no_check:
        return 0
    try:
        from src.check_report_numbers import run_check
    except ModuleNotFoundError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from src.check_report_numbers import run_check
    return run_check(args.root, out_dir, strict=args.strict)


if __name__ == "__main__":
    sys.exit(main())
