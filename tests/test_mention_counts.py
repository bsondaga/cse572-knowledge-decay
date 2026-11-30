import numpy as np
import pandas as pd
import pytest

from src.mention_counts import build_mention_table, count_phrases
from src.task24_ablation import FORBIDDEN, feature_groups, run_ablation, summarize

DOCS = [
    "Paris is the capital of France. paris, PARIS!",
    "The Eiffel Tower is in Paris France.",
    "Parisian cafes are nice.",
]


def test_counts_case_insensitive_whole_phrase():
    c = count_phrases(DOCS, ["Paris", "France", "Eiffel Tower", "Pari"])
    assert c["Paris"] == 4
    assert c["France"] == 2
    assert c["Eiffel Tower"] == 1
    assert c["Pari"] == 0


def test_zero_count_and_empty_phrase():
    c = count_phrases(DOCS, ["Atlantis", ""])
    assert c["Atlantis"] == 0
    assert c[""] == 0


def test_table_columns_log1p_and_missing_entity():
    ent = pd.DataFrame({"id": [1, 2], "subj": ["Paris", None], "obj": ["France", "Atlantis"]})
    t = build_mention_table(ent, DOCS)
    assert t["id"].tolist() == [1, 2]
    assert t["subject_mentions"].tolist() == [4, 0]
    assert t["object_mentions"].tolist() == [2, 0]
    np.testing.assert_allclose(t["subject_mentions_log"], np.log1p([4, 0]))
    np.testing.assert_allclose(t["object_mentions_log"], np.log1p([2, 0]))


def synthetic_dataset(n=120, seed=0):
    rng = np.random.default_rng(seed)
    rels = ["capital", "country"]
    d = pd.DataFrame({
        "id": np.arange(n),
        "relation": [rels[i % 2] for i in range(n)],
        "guessable": 0,
        "subject_pop_log": rng.random(n), "object_pop_log": rng.random(n),
        "degree": rng.integers(0, 5, n),
        "subject_mentions_log": rng.random(n), "object_mentions_log": rng.random(n),
        "forgotten_lr1e5": rng.integers(0, 2, n),
    })
    from src.real_label_classifiers import RELATION_FEATURES
    for col in RELATION_FEATURES:
        d[col] = (col == "rel_capital") * (d["relation"] == "capital") + \
                 (col == "rel_country") * (d["relation"] == "country")
    return d


def write_splits(d, root, seed):
    (root / "known").mkdir(parents=True, exist_ok=True)
    split = np.array(["train"] * 80 + ["val"] * 20 + ["test"] * 20, dtype=object)
    rng = np.random.default_rng(seed)
    pd.DataFrame({"id": d["id"], "split": rng.permutation(split)}).to_csv(
        root / "known" / f"seed{seed}.csv", index=False)


def test_confidence_step_only_when_column_exists():
    steps, notes = feature_groups({"id"})
    assert [s for s, _ in steps][-1] == "+ mention counts"
    assert all("confidence" not in s for s, _ in steps) and notes
    steps, notes = feature_groups({"confidence"})
    assert any(s == "+ confidence" for s, _ in steps) and not notes


def test_no_forbidden_features():
    steps, _ = feature_groups({"confidence"})
    used = {c for _, cols in steps for c in cols}
    assert not (used & FORBIDDEN)


def test_ablation_runs_on_synthetic_data(tmp_path):
    d = synthetic_dataset()
    for seed in (0, 1, 2):
        write_splits(d, tmp_path, seed)
    steps, _ = feature_groups(set())
    per_seed = run_ablation(d, steps, tmp_path)
    summary = summarize(per_seed)
    assert summary["step"].tolist()[-1] == "prevalence baseline"
    assert len(summary) == len(steps) + 1
    assert (per_seed.groupby("step").size() == 3).all()
    assert summary["auprc_mean"].between(0, 1).all()
