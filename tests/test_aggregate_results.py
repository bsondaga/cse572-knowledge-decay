import json

import pandas as pd
import pytest

from src.aggregate_results import (
    BUILDERS, MissingInput, Table, build_all, build_cross_models, build_dataset, build_defense, build_olmo,
    build_predictors, build_rehearsal, build_task24, to_markdown, write_missing,
)
from src.check_report_numbers import (
    Checker, check_defense, check_olmo, check_rehearsal, check_task17, cross_checks, parse_token, run_check,
)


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
    assert any("Task 16" in t for t in titles) and any("Task 23" in t for t in titles)
    assert any("Task 25" in t for t in titles)
    text = (out / "MISSING.md").read_text(encoding="utf-8")
    assert "Task 23" in text and "Task 16" in text and "Task 25" in text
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


def write_defense(root):
    pd.DataFrame({
        "condition": ["attack", "random_defense", "risk_based_defense"], "seed": 0, "targets": 20,
        "rehearsal_facts": [0, 28, 28], "target_overlap": [0, 2, 4], "successful_attacks": [2, 1, 0],
        "retained_answers": [6, 12, 5], "other_incorrect": [12, 7, 15],
        "attack_success_rate": [0.1, 0.05, 0.0], "true_answer_retention": [0.3, 0.6, 0.25],
        "attack_reduction_pp": [0.0, 5.0, 10.0], "retention_change_pp": [0.0, 30.0, -5.0],
    }).to_csv(root / "results/task16_defense_summary.csv", index=False)
    pd.DataFrame({
        "condition": ["attack"] * 2 + ["random_defense"] * 2, "pop_bucket": [0, 1, 0, 1], "targets": 5,
        "attack_success_rate": [0.0, 0.2, 0.0, 0.0], "true_answer_retention": [0.4, 0.4, 1.0, 0.6],
    }).to_csv(root / "results/task16_defense_by_bucket.csv", index=False)


def write_olmo(root):
    write(root / "results/task23_olmo_feasibility.json", json.dumps({
        "model": "OLMo-1B", "total_ram_gib": 15.35, "available_ram_gib": 3.75, "cuda_available": False,
        "architecture_import_passed": True, "model_weights_cached": False,
        "estimated_fp32_weight_gib": 3.73, "fp32_inference_decision": "NO-GO under current conditions",
        "full_finetuning_decision": "NO-GO", "model_loaded": False, "inference_executed": False,
        "finetuning_executed": False, "cross_model_status": "deferred"}))


def test_defense_builder_has_three_conditions_and_caption_counts(root):
    write_defense(root)
    tables = {t.name: t for t in build_defense(root)}
    d = tables["defense"].df
    assert d["defense"].tolist() == ["No defense", "Random rehearsal", "Risk-based rehearsal"]
    assert d["other_incorrect_rate"].tolist() == [0.6, 0.35, 0.75]
    assert "1 seed (seed 0)" in tables["defense"].caption and "20 targets" in tables["defense"].caption
    assert set(tables["defense_by_bucket"].df["popularity_bucket"]) == {0, 1}


def test_defense_missing_file_raises(root):
    with pytest.raises(MissingInput) as e:
        build_defense(root)
    assert "results/task16_defense_summary.csv" in e.value.paths


def test_olmo_builder_reports_decision_without_results(root):
    write_olmo(root)
    t = build_olmo(root)[0]
    assert "NO-GO under current conditions" in t.df["decision"].tolist()
    assert "deferred" in t.df["decision"].tolist()
    assert "not a run" in t.caption
    with pytest.raises(MissingInput):
        build_olmo(root / "results" / "nowhere")


def test_cross_model_builder_marks_runs_not_comparable(root):
    pd.DataFrame({"run": ["pythia160m", "pythia410m"], "n_facts": [299, 557], "forget_rate": [0.338, 0.129],
                  "rho_s_pop": [0.116, 0.059], "p_s_pop": [0.04, 0.16]}).to_csv(
        root / "results/compare_cross_models_runs.csv", index=False)
    t = build_cross_models(root)[0]
    assert "not directly comparable" in t.caption
    assert t.df["scenario"].str.len().min() > 0
    with pytest.raises(MissingInput):
        build_cross_models(root / "results" / "nowhere")


def test_ablation_table_notes_whether_confidence_is_included(root):
    metrics = {f"{m}_{s}": 0.5 for m in ["auprc", "f1", "recall_at_1", "recall_at_5", "recall_at_10"]
               for s in ("mean", "std")}
    pd.DataFrame({"step": ["popularity", "+ confidence"], "n_features": [2, 3], **metrics}).to_csv(
        root / "results/task24_ablation.csv", index=False)
    t = build_task24(root)[0]
    assert "+ confidence" in t.df["step"].tolist() and "Includes the pre-update confidence" in t.caption
    pd.DataFrame({"step": ["popularity"], "n_features": [2], **metrics}).to_csv(
        root / "results/task24_ablation.csv", index=False)
    assert "not in this file yet" in build_task24(root)[0].caption


def test_defense_and_olmo_text_checks_catch_mismatch(root):
    write_defense(root)
    defense_md = "\n".join([
        "| Condition | Attack success | True-answer retention | Other incorrect answers |",
        "|---|---:|---:|---:|",
        "| No defense | 10% | 30% | 60% |",
        "| Random rehearsal | 5% | 60% | 35% |",
        "| Risk-based rehearsal | 0% | 40% | 75% |",
    ]) + "\n"
    write(root / "results/task16_defense.md", defense_md)
    c = Checker(root)
    check_defense(c)
    assert len(c.mismatches) == 1 and "Risk-based rehearsal true-answer retention" in c.mismatches[0].item
    write_olmo(root)
    olmo_md = "\n".join([
        "- Total RAM: 15.35 GiB",
        "- Available RAM at assessment: 3.80 GiB",
        "approximately 3.73 GiB for FP32",
        "NO-GO",
    ]) + "\n"
    write(root / "results/task23_olmo_feasibility.md", olmo_md)
    c = Checker(root)
    check_olmo(c)
    assert len(c.mismatches) == 1 and "Available RAM" in c.mismatches[0].item


def test_warnings_drop_no_defense_note_and_report_seed0_disagreement(root):
    write_defense(root)
    pd.DataFrame({"id": range(20), "guessable": [1] * 12 + [0] * 8,
                  "forgotten_lr1e5": [1, 0] * 10, "forgotten_default": [1] * 20}).to_csv(
        root / "results/frozen/labels.csv", index=False)
    (root / "results/seeds").mkdir()
    pd.DataFrame({"id": range(20), "label": ["forgotten"] * 20}).to_csv(
        root / "results/seeds/labels_seed0.csv", index=False)
    c = Checker(root)
    cross_checks(c)
    text = " ".join(c.warnings)
    assert "no defense result exists" not in text
    assert "1 seed (seed 0)" in text and "10 of 20 facts" in text and "Disha" in text
