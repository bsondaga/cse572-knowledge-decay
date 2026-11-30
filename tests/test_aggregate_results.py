import json

import pandas as pd
import pytest

from src.aggregate_results import (
    BUILDERS, MissingInput, Table, build_all, build_dataset, build_predictors, build_rehearsal,
    to_markdown, write_missing,
)
from src.check_report_numbers import Checker, check_rehearsal, check_task17, parse_token, run_check


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def root(tmp_path):
    r = tmp_path
    (r / "results" / "frozen").mkdir(parents=True)
    (r / "results" / "rehearsal").mkdir()
    n = 20
    pd.DataFrame({
        "id": range(n), "relation": ["a"] * n, "guessable": [1] * 12 + [0] * 8,
        "forgotten_lr1e5": [1, 0] * 10, "forgotten_default": [1] * n,
    }).to_csv(r / "results/frozen/real_dataset.csv", index=False)
    write(r / "results/post_update_metrics.json", json.dumps({"evaluated_facts": 100}))
    write(r / "results/pre_update_metrics.json", json.dumps({"correct_facts": n}))
    metrics = {f"{m}_{s}": 0.5 for m in ["auprc", "f1", "recall_at_1", "recall_at_5", "recall_at_10"]
               for s in ("mean", "std")}
    pd.DataFrame({
        "population": "known", "n_seeds": 3, **metrics,
        "model": ["logistic_regression_full", "lightgbm_full",
                  "logistic_regression_popularity_only", "prevalence"],
    }).to_csv(r / "results/task5_summary.csv", index=False)
    pd.DataFrame({
        "strategy": ["none", "rarest"], "budget_pct": 10, "n_seeds": 1,
        "mean_forgetting_all": [0.5, 0.25], "std_forgetting_all": [None, None],
        "mean_reduction_all_pp": [0.0, 25.0],
    }).to_csv(r / "results/rehearsal/pilot_summary.csv", index=False)
    return r


def test_dataset_tables(root):
    tables = {t.name: t for t in build_dataset(root)}
    counts = tables["dataset_counts"].df.set_index("quantity")["count"]
    assert counts["Frozen dataset rows"] == 20
    assert counts["Non-guessable known facts (primary population)"] == 8
    rates = tables["forgetting_rates"].df
    assert rates["forgetting_rate"].between(0, 1).all()
    assert "seed_forgetting_rates" not in tables


def test_predictor_table_has_baseline_and_order(root):
    t = build_predictors(root)[0].df
    assert t["method"].tolist()[0] == "prevalence"
    assert set(t["method"]) == {"prevalence", "popularity_only", "logistic_regression", "lightgbm"}


def test_rehearsal_caption_states_seed_count(root):
    t = build_rehearsal(root)[0]
    assert "1 seed" in t.caption or "1 seed(s)" in t.caption


def test_missing_file_raises_missing_input(tmp_path):
    with pytest.raises(MissingInput):
        build_dataset(tmp_path)


def test_build_all_skips_missing_and_writes_missing_md(root, tmp_path):
    out = tmp_path / "out"
    tables, missing = build_all(root, out)
    write_missing(missing, out)
    titles = [t for t, _ in missing]
    assert "Task 16" in titles and "Task 23" in titles
    text = (out / "MISSING.md").read_text(encoding="utf-8")
    assert "Task 23" in text and "Task 16" in text
    assert "dataset_counts" in tables
    assert (out / "tables" / "dataset_counts.csv").exists()
    assert len(BUILDERS) >= 9


def test_markdown_formatting():
    md = to_markdown(pd.DataFrame({"a": [0.12345, float("nan")], "b": [1, 2]}), "cap")
    assert "0.123" in md and "—" in md and md.startswith("cap")


def test_parse_token():
    assert parse_token("0.796") == (0.796, 3, False, False)
    assert parse_token("54%")[2] is True
    assert parse_token("1.5e-05")[3] is True


def make_task17(root, auprc_text):
    write(root / "results/task17_summary.md",
          "| Model | Features | AUPRC | F1 | Recall@10 |\n|---|---|---|---|---|\n"
          f"| Prevalence baseline | 0 | {auprc_text} | 0.690 ± 0.012 | 0.207 ± 0.057 |\n")
    pd.DataFrame({"model": ["prevalence_baseline"], "auprc_mean": [0.5271], "auprc_std": [0.0134],
                  "f1_mean": [0.6903], "f1_std": [0.0116], "recall_at_10_mean": [0.2069],
                  "recall_at_10_std": [0.0571]}).to_csv(root / "results/task17_final_predictor_table.csv", index=False)


def test_consistency_check_passes_when_numbers_match(tmp_path):
    make_task17(tmp_path, "0.527 ± 0.013")
    c = Checker(tmp_path)
    check_task17(c)
    assert c.compared == 6 and not c.mismatches


def test_consistency_check_catches_deliberate_mismatch(tmp_path):
    make_task17(tmp_path, "0.537 ± 0.013")
    c = Checker(tmp_path)
    check_task17(c)
    assert len(c.mismatches) == 1
    assert "AUPRC mean" in c.mismatches[0].item


def test_rehearsal_percent_check(root):
    write(root / "results/rehearsal/README.md",
          "| Strategy | Forgetting rate | Reduction (pp) |\n|---|---:|---:|\n| None | 50.00% | 0.00 |\n"
          "| Rarest | 30.00% | +25.00 |\n")
    c = Checker(root)
    check_rehearsal(c)
    assert len(c.mismatches) == 1 and "Rarest" in c.mismatches[0].item


def test_run_check_exit_codes(tmp_path):
    make_task17(tmp_path, "0.600 ± 0.013")
    assert run_check(tmp_path, tmp_path / "out") == 1
    make_task17(tmp_path, "0.527 ± 0.013")
    assert run_check(tmp_path, tmp_path / "out") == 0
    assert (tmp_path / "out" / "numbers_for_report.md").exists()


def test_check_with_no_files_does_not_crash(tmp_path):
    assert run_check(tmp_path, tmp_path / "out") == 0
