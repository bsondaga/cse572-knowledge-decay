from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOL = 0.001
DEFENSE_LABELS = {"attack": "no defense", "random_defense": "random rehearsal",
                   "risk_based_defense": "risk-based rehearsal"}
NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?%?", re.I)


@dataclass
class Mismatch:
    source: str
    item: str
    claimed: str
    actual: str

    def line(self) -> str:
        return f"{self.source}: {self.item}: text says {self.claimed}, recomputed {self.actual}"


class Checker:
    def __init__(self, root: Path):
        self.root = root
        self.mismatches: list[Mismatch] = []
        self.warnings: list[str] = []
        self.skipped: list[str] = []
        self.compared = 0

    def exists(self, *rels: str) -> bool:
        gone = [r for r in rels if not (self.root / r).exists()]
        if gone:
            self.skipped.append(", ".join(gone))
        return not gone

    def text(self, rel: str) -> str:
        return (self.root / rel).read_text(encoding="utf-8-sig")

    def csv(self, rel: str) -> pd.DataFrame:
        return pd.read_csv(self.root / rel)

    def compare(self, source: str, item: str, token: str, actual: float) -> None:
        """Compare one printed number with the recomputed value (tolerance below)."""
        value, decimals, pct, sci = parse_token(token)
        if pd.isna(actual):
            return
        target = actual * 100 if pct else actual
        self.compared += 1
        if sci:
            ok = abs(value - target) <= 0.01 * abs(target) + 1e-12
        else:
            ok = abs(value - target) <= max(TOL * (100 if pct else 1), 0.5 * 10 ** -decimals + 1e-9)
        if not ok:
            self.mismatches.append(Mismatch(source, item, token, f"{target:.6g}{'%' if pct else ''}"))


def parse_token(token: str) -> tuple[float, int, bool, bool]:
    t = token.replace(",", "")
    pct = t.endswith("%")
    t = t.rstrip("%")
    sci = "e" in t.lower()
    decimals = len(t.split(".")[1]) if "." in t and not sci else 0
    return float(t), decimals, pct, sci


def numbers_in(cell: str) -> list[str]:
    return [m.group(0) for m in NUM_RE.finditer(cell.replace("−", "-"))]


def md_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    tables, block = [], []
    for line in text.splitlines() + [""]:
        if line.strip().startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif block:
            if len(block) >= 2:
                tables.append((block[0], [r for r in block[2:]]))
            block = []
    return tables


def find_table(text: str, first_cols: list[str]):
    for header, rows in md_tables(text):
        if header[:len(first_cols)] == first_cols:
            return header, rows
    return None


# ------------------------------------------------------------ individual checks

def check_task17(c: Checker) -> None:
    src = "results/task17_summary.md"
    if not c.exists(src, "results/task17_final_predictor_table.csv"):
        return
    found = find_table(c.text(src), ["Model", "Features", "AUPRC", "F1", "Recall@10"])
    if not found:
        return
    csv = c.csv("results/task17_final_predictor_table.csv").set_index("model")
    names = {"Prevalence baseline": "prevalence_baseline",
             "Logistic Regression, original (18)": "logistic_regression_original",
             "Logistic Regression, enriched (26)": "logistic_regression_enriched",
             "LightGBM, original (18)": "lightgbm_original",
             "LightGBM, enriched (26)": "lightgbm_enriched", "GraphSAGE (Task 8)": "graphsage"}
    for row in found[1]:
        key = names.get(row[0])
        if key not in csv.index:
            continue
        r = csv.loc[key]
        for col, (m, s) in {"AUPRC": ("auprc_mean", "auprc_std"), "F1": ("f1_mean", "f1_std"),
                            "Recall@10": ("recall_at_10_mean", "recall_at_10_std")}.items():
            nums = numbers_in(row[found[0].index(col)])
            c.compare(src, f"{row[0]} {col} mean", nums[0], r[m])
            c.compare(src, f"{row[0]} {col} std", nums[1], r[s])


def check_task22(c: Checker) -> None:
    src = "results/task22_summary.md"
    if not c.exists(src, "results/task22_final_table.csv"):
        return
    found = find_table(c.text(src), ["Model", "AUPRC", "AUPRC lift", "F1", "Recall@10"])
    if not found:
        return
    csv = c.csv("results/task22_final_table.csv").set_index("row_name")
    names = {"410m prevalence baseline": "pythia410m_prevalence",
             "410m same-model Logistic Regression": "pythia410m_logistic_regression",
             "410m same-model LightGBM": "pythia410m_lightgbm",
             "160m → 410m Logistic Regression": "pythia160m_to_410m_logistic_regression",
             "160m → 410m LightGBM": "pythia160m_to_410m_lightgbm",
             "Context: 160m Task 5 Logistic Regression": "pythia160m_task5_logistic_regression",
             "Context: 160m Task 5 LightGBM": "pythia160m_task5_lightgbm"}
    for row in found[1]:
        key = names.get(row[0])
        if key not in csv.index:
            continue
        r = csv.loc[key]
        pairs = {"AUPRC": ("auprc_mean", "auprc_std"), "F1": ("f1_mean", "f1_std"),
                 "Recall@10": ("recall_at_10_mean", "recall_at_10_std")}
        for col, (m, s) in pairs.items():
            nums = numbers_in(row[found[0].index(col)])
            c.compare(src, f"{row[0]} {col} mean", nums[0], r[m])
            c.compare(src, f"{row[0]} {col} std", nums[1], r[s])
        c.compare(src, f"{row[0]} AUPRC lift", numbers_in(row[found[0].index("AUPRC lift")])[0], r["auprc_lift_mean"])


def check_apriori(c: Checker) -> None:
    for tag in ("", "_all_facts"):
        src, rules = f"results/apriori_top_rules{tag}.md", f"results/apriori_rules{tag}.csv"
        if not c.exists(src, rules):
            continue
        csv = c.csv(rules).set_index("antecedents")
        found = find_table(c.text(src), ["Rule (X)", "Facts with X", "Support", "Confidence", "Lift"])
        if not found:
            continue
        for row in found[1]:
            if row[0] not in csv.index:
                c.mismatches.append(Mismatch(src, f"rule '{row[0]}'", "listed", "not in the rules CSV"))
                continue
            r = csv.loc[row[0]]
            for col, key in (("Facts with X", "n_facts"), ("Support", "support"),
                             ("Confidence", "confidence"), ("Lift", "lift")):
                c.compare(src, f"{row[0]} {col}", numbers_in(row[found[0].index(col)])[0], r[key])


def check_relation_controlled(c: Checker) -> None:
    for tag in ("", "_all_facts"):
        src, csv_rel = f"results/relation_controlled{tag}_summary.md", f"results/relation_controlled{tag}_spearman.csv"
        if not c.exists(src, csv_rel):
            continue
        csv = c.csv(csv_rel)
        found = find_table(c.text(src), ["Relation", "n", "Forget rate", "Predictor"])
        if not found:
            continue
        for row in found[1]:
            sel = csv[(csv["relation"] == row[0]) & (csv["predictor"] == row[3])]
            if sel.empty:
                continue
            r = sel.iloc[0]
            item = f"{row[0]}/{row[3]}"
            c.compare(src, f"{item} n", row[1], r["n"])
            c.compare(src, f"{item} forget rate", row[2], r["forget_rate"])
            rho = numbers_in(row[4])
            for tok, key in zip(rho, ("spearman_rho", "ci_low", "ci_high")):
                c.compare(src, f"{item} {key}", tok, r[key])
            pnum = numbers_in(row[5])
            if pnum:
                c.compare(src, f"{item} p", pnum[0], r["p_value"])


COMPARE_FILES = [("seeds", "compare_seeds"), ("all-facts seeds", "compare_seeds_all_facts"),
                 ("pilot updates", "compare_pilot_updates"),
                 ("checkpoint scenario", "compare_checkpoint_scenario"),
                 ("cross models", "compare_cross_models")]


def check_compare(c: Checker) -> None:
    for _, base in COMPARE_FILES:
        src = f"results/{base}.md"
        runs_rel, sum_rel = f"results/{base}_runs.csv", f"results/{base}_summary.csv"
        if not c.exists(src, runs_rel, sum_rel):
            continue
        text = c.text(src)
        runs = c.csv(runs_rel).set_index("run")
        found = find_table(text, ["run", "n_facts"])
        if found:
            for row in found[1]:
                if row[0] not in runs.index:
                    continue
                for col, cell in zip(found[0][1:], row[1:]):
                    if col in runs.columns and pd.api.types.is_numeric_dtype(runs[col]):
                        nums = numbers_in(cell)
                        if nums:
                            c.compare(src, f"{row[0]} {col}", nums[0], runs.loc[row[0], col])
        summ = c.csv(sum_rel).set_index("metric")
        found = find_table(text, ["metric", "mean", "sd", "min", "max"])
        if found:
            for row in found[1]:
                if row[0] in summ.index:
                    for col, cell in zip(found[0][1:], row[1:]):
                        key = "sd" if col == "sd" else col
                        nums = numbers_in(cell)
                        if nums and key in summ.columns:
                            c.compare(src, f"{row[0]} {col}", nums[0], summ.loc[row[0], key])


def check_rehearsal(c: Checker) -> None:
    src, csv_rel = "results/rehearsal/README.md", "results/rehearsal/pilot_summary.csv"
    if not c.exists(src, csv_rel):
        return
    found = find_table(c.text(src), ["Strategy", "Forgetting rate", "Reduction (pp)"])
    if not found:
        return
    csv = c.csv(csv_rel).set_index("strategy")
    names = {"None": "none", "Random": "random", "PopAnchor": "popanchor", "Rarest": "rarest",
             "Risk-based": "risk_based"}
    for row in found[1]:
        key = names.get(row[0])
        if key in csv.index:
            c.compare(src, f"{row[0]} forgetting rate", numbers_in(row[1])[0], csv.loc[key, "mean_forgetting_all"])
            c.compare(src, f"{row[0]} reduction (pp)", numbers_in(row[2])[0], csv.loc[key, "mean_reduction_all_pp"])


def check_attack(c: Checker) -> None:
    src, csv_rel = ("results/false_fact_experiments/README.md",
                    "results/false_fact_experiments/attack_seed0_summary.csv")
    if not c.exists(src, csv_rel):
        return
    found = find_table(c.text(src), ["Bucket", "Targets", "Attack success", "True retention"])
    if not found:
        return
    d = c.csv(csv_rel)
    for row in found[1]:
        if row[0] == "Overall":
            succ = d["successful_attacks"].sum() / d["targets"].sum()
            keep = (d["true_answer_retention"] * d["targets"]).sum() / d["targets"].sum()
            tgt = d["targets"].sum()
        else:
            sel = d[d["pop_bucket"] == int(row[0])]
            if sel.empty:
                continue
            succ, keep, tgt = (sel["attack_success_rate"].iloc[0], sel["true_answer_retention"].iloc[0],
                               sel["targets"].iloc[0])
        c.compare(src, f"bucket {row[0]} targets", row[1], tgt)
        c.compare(src, f"bucket {row[0]} attack success", row[2], succ)
        c.compare(src, f"bucket {row[0]} true retention", row[3], keep)


VALID_FACT_COUNTS = {929, 285, 299, 875, 1238}


def check_counts(c: Checker) -> None:
    """Check fact counts quoted in the README and results/*.md against the data."""
    if not c.exists("results/frozen/real_dataset.csv"):
        return
    data = c.csv("results/frozen/real_dataset.csv")
    n_guess, n_known = int(data["guessable"].sum()), int((data["guessable"] == 0).sum())
    files = ["README.md"] + sorted(str(p.relative_to(c.root)).replace("\\", "/")
                                   for p in (c.root / "results").glob("*.md"))
    patterns = [
        (r"(\d[\d,]*) non-guessable", {n_known}, "non-guessable count"),
        (r"(?<!non-)(?<!non)\b(\d[\d,]*) guessable", {n_guess}, "guessable count"),
        (r"\b(\d[\d,]*) known facts", VALID_FACT_COUNTS, "known-facts count"),
        (r"Facts: (\d[\d,]*)", VALID_FACT_COUNTS, "'Facts:' count"),
    ]
    for rel in files:
        if not (c.root / rel).exists():
            continue
        text = c.text(rel)
        for pat, valid, what in patterns:
            for m in re.finditer(pat, text):
                c.compared += 1
                value = int(m.group(1).replace(",", ""))
                if value not in valid:
                    c.mismatches.append(Mismatch(rel, what, str(value), "one of " + str(sorted(valid))))


def check_defense(c: Checker) -> None:
    src, csv_rel = "results/task16_defense.md", "results/task16_defense_summary.csv"
    if not c.exists(src, csv_rel):
        return
    found = find_table(c.text(src), ["Condition", "Attack success", "True-answer retention"])
    if not found:
        return
    csv = c.csv(csv_rel).set_index("condition")
    names = {"No defense": "attack", "Random rehearsal": "random_defense",
             "Risk-based rehearsal": "risk_based_defense"}
    for row in found[1]:
        key = names.get(row[0])
        if key not in csv.index:
            continue
        r = csv.loc[key]
        c.compare(src, f"{row[0]} attack success", numbers_in(row[1])[0], r["attack_success_rate"])
        c.compare(src, f"{row[0]} true-answer retention", numbers_in(row[2])[0], r["true_answer_retention"])
        if len(found[0]) > 3 and len(row) > 3:
            c.compare(src, f"{row[0]} other incorrect", numbers_in(row[3])[0], r["other_incorrect"] / r["targets"])


def check_olmo(c: Checker) -> None:
    src, js = "results/task23_olmo_feasibility.md", "results/task23_olmo_feasibility.json"
    if not c.exists(src, js):
        return
    j = json.loads((c.root / js).read_text(encoding="utf-8"))
    text = c.text(src)
    for label, key in (("Total RAM", "total_ram_gib"), ("Available RAM at assessment", "available_ram_gib"),
                       ("Available disk space", "free_disk_gib")):
        m = re.search(rf"{label}: ([\d.]+) GiB", text)
        if m:
            c.compare(src, label, m.group(1), j[key])
    m = re.search(r"approximately ([\d.]+) GiB for FP32", text)
    if m:
        c.compare(src, "FP32 weight size", m.group(1), j["estimated_fp32_weight_gib"])
    m = re.search(r"Only ([\d.]+) GiB of RAM was available", text)
    if m:
        c.compare(src, "RAM available (resource text)", m.group(1), j["available_ram_gib"])
    for key, text_key in (("fp32_inference_decision", "NO-GO"), ("full_finetuning_decision", "NO-GO")):
        c.compared += 1
        if not str(j[key]).startswith(text_key) or text_key not in text:
            c.mismatches.append(Mismatch(src, key, text_key, str(j[key])))


def check_cross_models_text(c: Checker) -> None:
    src, csv_rel = "results/compare_cross_models.md", "results/compare_cross_models_runs.csv"
    if not c.exists(src, csv_rel):
        return
    runs = c.csv(csv_rel).set_index("run")
    pair = r"\u03c1 = ([+-]?[\d.]+), p = ([\d.e-]+)"
    for line in c.text(src).splitlines():
        found = re.findall(pair, line)
        if not found:
            continue
        if line.startswith("- Pythia-160m:") or line.startswith("- Pythia-410m:"):
            run = "pythia160m" if "160m" in line[:14] else "pythia410m"
            rho, p = found[0]
            c.compare(src, f"{run} subject rho", rho, runs.loc[run, "rho_s_pop"])
            c.compare(src, f"{run} subject p", p, runs.loc[run, "p_s_pop"])
        elif line.startswith("- Graph degree") and len(found) == 2:
            for run, (rho, p) in zip(("pythia160m", "pythia410m"), found):
                c.compare(src, f"{run} degree rho", rho, runs.loc[run, "rho_degree"])
                c.compare(src, f"{run} degree p", p, runs.loc[run, "p_degree"])


# -------------------------------------------------------- cross-file warnings

def cross_checks(c: Checker) -> None:
    root = c.root
    if not c.exists("results/frozen/real_dataset.csv"):
        return
    data = c.csv("results/frozen/real_dataset.csv")
    known = data[data["guessable"] == 0]
    lr_all, lr_known = data["forgotten_lr1e5"].mean(), known["forgotten_lr1e5"].mean()
    seed0 = root / "results/seeds/forgetting_rate_seed0.json"
    if seed0.exists():
        r = json.loads(seed0.read_text(encoding="utf-8"))["forgetting_rate"]
        if abs(r - lr_all) > TOL:
            c.warnings.append(f"Seed 0 rate in results/seeds ({r:.4f}) differs from the frozen lr 1e-5 rate on "
                              f"929 facts ({lr_all:.4f}); the same setup was re-run and did not reproduce exactly.")
    runs = root / "results/compare_seeds_runs.csv"
    if runs.exists():
        r = pd.read_csv(runs).set_index("run").loc["seed0", "forget_rate"]
        if abs(r - lr_known) > TOL:
            c.warnings.append(f"Task 14 seed 0 forget rate on 285 facts ({r:.4f}) differs from the frozen "
                              f"lr 1e-5 rate ({lr_known:.4f}).")
    reh = root / "results/rehearsal/pilot_summary.csv"
    if reh.exists():
        d = pd.read_csv(reh).set_index("strategy")
        r = d.loc["none", "mean_forgetting_all"]
        if abs(r - lr_known) > TOL:
            c.warnings.append(f"Task 11 'no rehearsal' forgetting rate ({r:.4f}) differs from the frozen lr 1e-5 "
                              f"rate on the same 285 facts ({lr_known:.4f}); the rehearsal runs use a separate "
                              f"update run.")
        if (d["n_seeds"] < 3).any():
            c.warnings.append("Rehearsal results have 1 seed (seed 0) and one budget (10%), no std.")
        if "risk_based" in d.index and d.loc["risk_based", "mean_reduction_all_pp"] < -30:
            c.warnings.append("Risk-based rehearsal is much worse than no rehearsal "
                              f"({d.loc['risk_based', 'mean_reduction_all_pp']:.1f} pp); check the selection "
                              "before reporting it.")
    atk = root / "results/false_fact_experiments/attack_seed0_summary.csv"
    dsum = root / "results/task16_defense_summary.csv"
    if dsum.exists():
        d = pd.read_csv(dsum)
        c.warnings.append(
            f"False-fact injection and the Task 16 defense have {d['seed'].nunique()} seed (seed 0), "
            f"{int(d['targets'].iloc[0])} targets and one rehearsal budget; the defense runs add "
            f"{int(d['rehearsal_facts'].max())} training examples and have no matched-exposure control, so "
            "differences of one or two targets are not evidence.")
        risk = d.set_index("condition").loc["risk_based_defense"] if "risk_based_defense" in set(d["condition"]) else None
        if risk is not None and risk["retention_change_pp"] < 0:
            c.warnings.append("Risk-based rehearsal has 0% attack success but keeps fewer true answers than no "
                              "defense (25% vs 30%); do not report it as a better defense.")
    elif atk.exists():
        c.warnings.append("False-fact injection has 1 seed and 20 targets, and no defense result exists.")
    seed0 = root / "results/seeds/labels_seed0.csv"
    frozen = root / "results/frozen/labels.csv"
    if seed0.exists() and frozen.exists():
        a = pd.read_csv(seed0, usecols=["id", "label"])
        f = pd.read_csv(frozen, usecols=["id", "forgotten_lr1e5"])
        m = a.merge(f, on="id")
        diff = int(((m["label"] == "forgotten").astype(int) != m["forgotten_lr1e5"]).sum())
        c.warnings.append(
            f"The two seed-0 label sets (results/seeds/labels_seed0.csv and results/frozen/labels.csv) disagree "
            f"on {diff} of {len(m)} facts (reported by Disha on 29 Nov; recomputed here from those two files). "
            "Do not mix them in one analysis.")
    t5, t13, t22 = (root / "results/task5_summary.csv", root / "results/task13_graph_ablation_summary.csv",
                    root / "results/task22_final_table.csv")
    if t5.exists() and t13.exists():
        a = pd.read_csv(t5).query("population == 'known' and model == 'lightgbm_full'")["auprc_mean"].iloc[0]
        b = pd.read_csv(t13).query("condition == 'task5_lightgbm_full'")["auprc_mean"].iloc[0]
        if abs(a - b) > TOL:
            c.warnings.append(f"LightGBM AUPRC differs between Task 5 ({a:.4f}) and Task 13 ({b:.4f}).")
    if t5.exists() and t22.exists():
        a = pd.read_csv(t5).query("population == 'known' and model == 'logistic_regression_full'")["auprc_mean"].iloc[0]
        b = pd.read_csv(t22).set_index("row_name").loc["pythia160m_task5_logistic_regression", "auprc_mean"]
        if abs(a - b) > TOL:
            c.warnings.append(f"Logistic regression AUPRC differs between Task 5 ({a:.4f}) and Task 22 ({b:.4f}).")
    if (root / "results/compare_cross_models_runs.csv").exists():
        r = pd.read_csv(root / "results/compare_cross_models_runs.csv").set_index("run")
        c.warnings.append(
            f"Task 25 compares different things: its 'pythia160m' run is the checkpoint scenario "
            f"({int(r.loc['pythia160m', 'n_facts'])} facts), not the controlled-update 160m run, and 'pythia410m' is the "
            f"controlled update ({int(r.loc['pythia410m', 'n_facts'])} facts). Task 22 uses 1,238 known 410m facts, so "
            "the 410m population in Task 25 was filtered (probably with the 160m pre-update predictions, because "
            "the README command passes no --pre for the 410m run).")
    real_bins = root / "results/spearman_bins_real.csv"
    if real_bins.exists():
        r = pd.read_csv(real_bins)["forget_rate"].mean()
        if abs(r - data["forgotten_default"].mean()) < 0.01:
            c.warnings.append("results/spearman_real.csv and spearman_bins_real.csv are for the DEFAULT update "
                              "(lr 5e-5, 93% forgotten), not lr 1e-5, although the name says 'real'.")
    readme = root / "README.md"
    if readme.exists() and "Current runtime blocker" in readme.read_text(encoding="utf-8-sig") \
            and (root / "results/frozen/labels.csv").exists():
        c.warnings.append("README 'Task 16' still says no forgetting-label CSV was generated, but the labels exist.")
    if (root / "results/seeds").exists() and (root / "results/compare_seeds.md").exists():
        c.warnings.append("Populations differ across tables: Task 14 and most analyses use the 285 non-guessable "
                          "facts, Task 5 'all' and results/seeds use 929; check the table captions.")


# ----------------------------------------------------------- headline numbers

def headline_numbers(root: Path) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []

    def add(label, value, source):
        out.append((label, value, source))

    def pct(x):
        return f"{x * 100:.1f}%"

    fr = root / "results/frozen/real_dataset.csv"
    if fr.exists():
        d = pd.read_csv(fr)
        k = d[d["guessable"] == 0]
        src = "results/frozen/real_dataset.csv"
        add("Known facts (answered correctly before the update)", f"{len(d)}", src)
        add("Guessable facts", f"{int(d['guessable'].sum())}", src)
        add("Non-guessable known facts", f"{len(k)}", src)
        add("Forgotten, lr 1e-5, all 929", f"{int(d['forgotten_lr1e5'].sum())} ({pct(d['forgotten_lr1e5'].mean())})", src)
        add("Forgotten, default update, all 929", f"{int(d['forgotten_default'].sum())} ({pct(d['forgotten_default'].mean())})", src)
        add("Forgotten, lr 1e-5, 285 non-guessable", f"{int(k['forgotten_lr1e5'].sum())} ({pct(k['forgotten_lr1e5'].mean())})", src)
        add("Forgotten, default update, 285 non-guessable", f"{int(k['forgotten_default'].sum())} ({pct(k['forgotten_default'].mean())})", src)
    pm = root / "results/post_update_metrics.json"
    if pm.exists():
        add("PopQA facts evaluated", f"{json.loads(pm.read_text())['evaluated_facts']:,}", "results/post_update_metrics.json")
    for s in (0, 1, 2):
        f = root / f"results/seeds/forgetting_rate_seed{s}.json"
        if f.exists():
            j = json.loads(f.read_text())
            add(f"Forgetting rate, seed {s}, 929 facts", f"{j['forgotten_facts']}/{j['evaluated_facts']} ({pct(j['forgetting_rate'])})", f"results/seeds/forgetting_rate_seed{s}.json")
    rc = root / "results/relation_controlled_spearman.csv"
    if rc.exists():
        d = pd.read_csv(rc)
        for _, r in d[d["relation"] == "ALL (pooled)"].iterrows():
            add(f"Pooled Spearman rho, {r['predictor']}, 285 facts",
                f"{r['spearman_rho']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}], p={r['p_value']:.3g}", "results/relation_controlled_spearman.csv")
    t5 = root / "results/task5_summary.csv"
    if t5.exists():
        d = pd.read_csv(t5)
        for _, r in d[d["population"] == "known"].iterrows():
            add(f"AUPRC, {r['model']}, 285 facts", f"{r['auprc_mean']:.3f} ± {r['auprc_std']:.3f} (F1 {r['f1_mean']:.3f}, recall@10 {r['recall_at_10_mean']:.3f})", "results/task5_summary.csv")
    g = root / "results/task8_graphsage_summary.csv"
    if g.exists():
        r = pd.read_csv(g).iloc[0]
        add("AUPRC, GraphSAGE, 285 facts", f"{r['auprc_mean']:.3f} ± {r['auprc_std']:.3f}", "results/task8_graphsage_summary.csv")
    ab = root / "results/task13_graph_ablation_summary.csv"
    if ab.exists():
        for _, r in pd.read_csv(ab).iterrows():
            add(f"AUPRC, graph ablation, {r['condition']}", f"{r['auprc_mean']:.3f} ± {r['auprc_std']:.3f}", "results/task13_graph_ablation_summary.csv")
    rh = root / "results/rehearsal/pilot_summary.csv"
    if rh.exists():
        for _, r in pd.read_csv(rh).iterrows():
            add(f"Rehearsal {r['strategy']} ({int(r['budget_pct'])}% budget, {int(r['n_seeds'])} seed)",
                f"forgetting {r['mean_forgetting_all'] * 100:.2f}%, reduction {r['mean_reduction_all_pp']:+.2f} pp", "results/rehearsal/pilot_summary.csv")
    at = root / "results/false_fact_experiments/attack_seed0_summary.csv"
    if at.exists():
        d = pd.read_csv(at)
        add("False-fact attack success, overall (1 seed, 20 targets)", pct(d["successful_attacks"].sum() / d["targets"].sum()), "results/false_fact_experiments/attack_seed0_summary.csv")
    cs = root / "results/compare_checkpoint_scenario_runs.csv"
    if cs.exists():
        for _, r in pd.read_csv(cs).iterrows():
            add(f"Forgetting rate, {r['run']} scenario ({int(r['n_facts'])} facts)", pct(r["forget_rate"]), "results/compare_checkpoint_scenario_runs.csv")
    t22 = root / "results/task22_final_table.csv"
    if t22.exists():
        for _, r in pd.read_csv(t22).iterrows():
            add(f"AUPRC, {r['row_name']}", f"{r['auprc_mean']:.3f} ± {r['auprc_std']:.3f} (lift {r['auprc_lift_mean']:.2f})", "results/task22_final_table.csv")
    for rel in ("results/frozen/pythia410m_summary.json", "results/frozen/pythia160m_checkpoint_summary.json"):
        f = root / rel
        if f.exists():
            j = json.loads(f.read_text())
            add(f"Known facts and forgetting rate ({Path(rel).stem.replace('_summary', '')})",
                f"{j['known_facts']} facts, {pct(j['forgetting_rate'])}", rel)
    ds = root / "results/task16_defense_summary.csv"
    if ds.exists():
        for _, r in pd.read_csv(ds).iterrows():
            add(f"False-fact defense, {DEFENSE_LABELS.get(r['condition'], r['condition'])} (seed {int(r['seed'])}, {int(r['targets'])} targets)",
                f"attack success {pct(r['attack_success_rate'])}, true answers kept {pct(r['true_answer_retention'])}",
                "results/task16_defense_summary.csv")
    om = root / "results/task23_olmo_feasibility.json"
    if om.exists():
        j = json.loads(om.read_text(encoding="utf-8"))
        add("OLMo-1B feasibility (Task 23)",
            f"FP32 inference {j['fp32_inference_decision']}, fine-tuning {j['full_finetuning_decision']}; weights "
            f"{j['estimated_fp32_weight_gib']} GiB vs {j['available_ram_gib']} GiB free RAM; no OLMo results",
            "results/task23_olmo_feasibility.json")
    cm = root / "results/compare_cross_models_runs.csv"
    if cm.exists():
        for _, r in pd.read_csv(cm).iterrows():
            add(f"Task 25 {r['run']}: facts, forgetting rate, subject-popularity rho",
                f"{int(r['n_facts'])} facts, {pct(r['forget_rate'])}, rho {r['rho_s_pop']:+.3f} (p={r['p_s_pop']:.3g})",
                "results/compare_cross_models_runs.csv")
    en = root / "results/frozen/real_dataset_enriched.csv"
    if en.exists():
        e = pd.read_csv(en)
        if "confidence" in e.columns:
            from scipy.stats import spearmanr
            k = e[e["guessable"] == 0]
            rho, p = spearmanr(k["confidence"], k["forgotten_lr1e5"])
            add("Confidence vs forgotten_lr1e5, Spearman, 285 non-guessable facts",
                f"{rho:+.3f} (p={p:.3g})", "results/frozen/real_dataset_enriched.csv")
            add("Confidence (mean token log-prob), min / median / max, 285 facts",
                f"{k['confidence'].min():.3f} / {k['confidence'].median():.3f} / {k['confidence'].max():.3f}",
                "results/frozen/real_dataset_enriched.csv")
    t24 = root / "results/task24_ablation.csv"
    if t24.exists():
        for _, r in pd.read_csv(t24).iterrows():
            add(f"AUPRC, feature ablation, {r['step']}", f"{r['auprc_mean']:.3f} ± {r['auprc_std']:.3f}", "results/task24_ablation.csv")
    return out


def write_reports(c: Checker, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nums = headline_numbers(c.root)
    lines = ["# Numbers for the report", "",
             "Every value is recomputed from the file in the last column.", "",
             "| number | value | source |", "|---|---|---|"]
    lines += [f"| {a} | {b} | `{s}` |" for a, b, s in nums]
    (out_dir / "numbers_for_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = ["# Consistency check", "",
           f"Compared {c.compared} printed numbers with values recomputed from the CSV/JSON files "
           f"(tolerance {TOL}, or half of the last printed digit when that is larger).", "",
           f"## Mismatches ({len(c.mismatches)})", ""]
    rep += [f"- {m.line()}" for m in c.mismatches] or ["None."]
    rep += ["", f"## Warnings ({len(c.warnings)})", ""]
    rep += [f"- {w}" for w in c.warnings] or ["None."]
    if c.skipped:
        rep += ["", "## Skipped (input files missing)", ""] + [f"- {s}" for s in c.skipped]
    (out_dir / "consistency_report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")


CHECKS = [check_task17, check_task22, check_apriori, check_relation_controlled, check_compare,
          check_rehearsal, check_attack, check_defense, check_olmo, check_cross_models_text,
          check_counts, cross_checks]


def run_check(root: Path, out_dir: Path | None = None, strict: bool = False) -> int:
    c = Checker(root)
    for fn in CHECKS:
        fn(c)
    write_reports(c, out_dir or root / "results" / "final")
    print(f"consistency check: compared {c.compared} numbers, {len(c.mismatches)} mismatches, "
          f"{len(c.warnings)} warnings")
    for m in c.mismatches:
        print("MISMATCH", m.line())
    for w in c.warnings:
        print("WARNING", w)
    for s in c.skipped:
        print("SKIPPED (missing):", s)
    return 1 if c.mismatches or (strict and c.warnings) else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Check report numbers against the result files.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--strict", action="store_true", help="fail on warnings too")
    args = parser.parse_args()
    return run_check(args.root, args.out, args.strict)


if __name__ == "__main__":
    sys.exit(main())
