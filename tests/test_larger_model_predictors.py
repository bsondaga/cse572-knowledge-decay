import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import src.larger_model_predictors as lm
from src.larger_model_predictors import (
    LABELS_410M_COLUMNS,
    PREDICTORS,
    TARGET_410M,
    build_transfer_test,
    evaluate_transfer_rule,
    join_features,
    label_agreement,
    load_410m_split,
    make_410m_split,
    overlap_sets,
    relation_strata,
    select_410m_cohort,
    select_predictors,
    transfer_ratio,
    validate_410m_labels,
    validate_predictor_names,
    write_410m_splits,
)
from src.make_real_dataset import make_split, merge_rare_relations
from src.real_label_classifiers import PREDICTOR_COLUMNS, RELATION_FEATURES

# Two common relations plus rare ones that Task 1 merges into "other".
RELATION_PLAN = (["capital"] * 160 + ["country"] * 160 + ["sport"] * 80
                 + ["genre"] * 12 + ["father"] * 8)


def make_labels(n=None, seed=0):
    """Synthetic Task 21 label table (ids deliberately unsorted)."""
    rng = np.random.default_rng(seed)
    relations = RELATION_PLAN if n is None else RELATION_PLAN[:n]
    n = len(relations)
    ids = rng.permutation(np.arange(10_000, 10_000 + 13 * n, 13))
    forgotten = np.zeros(n, dtype=int)
    for relation in set(relations):
        positions = [i for i, r in enumerate(relations) if r == relation]
        k = max(2, int(round(0.3 * len(positions))))
        forgotten[positions[:k]] = 1
    return pd.DataFrame({
        "id": ids,
        "question": [f"q{i}" for i in ids],
        "possible_answers": ['["a"]'] * n,
        "prediction_before": ["a"] * n,
        "prediction_after": np.where(forgotten == 1, "b", "a"),
        "baseline_exact_match": 1,
        "post_update_exact_match": 1 - forgotten,
        "label": np.where(forgotten == 1, "forgotten", "retained"),
        "balanced_subset": 0,
    }), dict(zip(ids, relations))


def make_features(id_to_relation, extra=25, seed=1):
    """popqa_features-style table: shuffled rows, plus IDs not in the cohort."""
    rng = np.random.default_rng(seed)
    rows = []
    all_items = list(id_to_relation.items()) + [(900_000 + i, "capital") for i in range(extra)]
    for fact_id, relation in all_items:
        row = {"id": fact_id, "prop": relation, "s_pop": 5, "o_pop": 5,
               "s_pop_log": float(rng.normal(3, 1)), "o_pop_log": float(rng.normal(4, 1)),
               "pop_bucket": 1, "s_pop_z": 0.1}
        for column in RELATION_FEATURES:
            row[column] = int(column == "rel_" + relation.replace(" ", "_"))
        rows.append(row)
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_dataset():
    labels, mapping = make_labels()
    cohort = select_410m_cohort(validate_410m_labels(labels))
    return join_features(cohort, make_features(mapping)), labels, mapping


class LabelLoaderTests(unittest.TestCase):
    def setUp(self):
        self.labels, _ = make_labels()

    def test_valid_schema_and_target(self):
        validated = validate_410m_labels(self.labels)
        self.assertTrue(set(LABELS_410M_COLUMNS) <= set(validated.columns))
        expected = (self.labels["label"] == "forgotten").astype(int)
        np.testing.assert_array_equal(validated[TARGET_410M], expected)

    def test_duplicate_and_missing_ids_fail(self):
        frame = self.labels.copy()
        frame.loc[1, "id"] = frame.loc[0, "id"]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_410m_labels(frame)
        frame = self.labels.copy().astype({"id": float})
        frame.loc[2, "id"] = np.nan
        with self.assertRaisesRegex(ValueError, "missing fact IDs"):
            validate_410m_labels(frame)

    def test_missing_column_fails(self):
        with self.assertRaisesRegex(ValueError, "missing columns"):
            validate_410m_labels(self.labels.drop(columns="post_update_exact_match"))

    def test_non_binary_exact_match_fails(self):
        for column in ("baseline_exact_match", "post_update_exact_match"):
            frame = self.labels.copy()
            frame.loc[0, column] = 2
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, column):
                validate_410m_labels(frame)

    def test_invalid_or_missing_label_fails(self):
        frame = self.labels.copy()
        frame.loc[0, "label"] = "unknown"
        with self.assertRaisesRegex(ValueError, "retained/forgotten"):
            validate_410m_labels(frame)
        frame = self.labels.copy()
        frame.loc[0, "label"] = None
        with self.assertRaisesRegex(ValueError, "missing label"):
            validate_410m_labels(frame)

    def test_label_exact_match_inconsistency_fails(self):
        frame = self.labels.copy()
        row = frame.index[frame["label"] == "retained"][0]
        frame.loc[row, "post_update_exact_match"] = 0
        with self.assertRaisesRegex(ValueError, "disagrees"):
            validate_410m_labels(frame)

    def test_cohort_is_baseline_correct_only_and_sorted(self):
        frame = self.labels.copy()
        frame.loc[[0, 1], "baseline_exact_match"] = 0
        cohort = select_410m_cohort(validate_410m_labels(frame))
        self.assertEqual(len(cohort), len(frame) - 2)
        self.assertNotIn(frame.loc[0, "id"], set(cohort["id"]))
        self.assertTrue(cohort["id"].is_monotonic_increasing)
        self.assertEqual(list(cohort.columns), ["id", TARGET_410M])

    def test_no_guessable_filter_is_applied(self):
        frame = self.labels.copy()
        frame["guessable"] = 1  # an extra column must be ignored, not used to filter
        self.assertEqual(len(select_410m_cohort(validate_410m_labels(frame))), len(frame))


class FeatureJoinTests(unittest.TestCase):
    def setUp(self):
        self.labels, self.mapping = make_labels()
        self.cohort = select_410m_cohort(validate_410m_labels(self.labels))
        self.features = make_features(self.mapping)

    def test_joins_by_id_with_task5_predictor_order(self):
        joined = join_features(self.cohort, self.features)
        self.assertEqual(list(joined.columns), ["id", "relation", TARGET_410M, *PREDICTOR_COLUMNS])
        self.assertEqual(len(PREDICTORS), 18)
        np.testing.assert_array_equal(joined["id"], self.cohort["id"])
        source = self.features.set_index("id")
        np.testing.assert_allclose(joined["subject_pop_log"],
                                   source.loc[joined["id"], "s_pop_log"].to_numpy())
        np.testing.assert_allclose(joined["object_pop_log"],
                                   source.loc[joined["id"], "o_pop_log"].to_numpy())
        self.assertEqual(list(joined["relation"]), [self.mapping[i] for i in joined["id"]])

    def test_sparse_cohort_ids_work(self):
        sparse = self.cohort.iloc[::7].reset_index(drop=True)
        joined = join_features(sparse, self.features)
        self.assertEqual(len(joined), len(sparse))

    def test_missing_feature_id_fails(self):
        features = self.features[self.features["id"] != self.cohort["id"].iloc[3]]
        with self.assertRaisesRegex(ValueError, "no feature row"):
            join_features(self.cohort, features)

    def test_duplicate_feature_id_fails(self):
        features = pd.concat([self.features, self.features.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            join_features(self.cohort, features)

    def test_non_finite_or_missing_predictor_fails(self):
        features = self.features.copy()
        row = features.index[features["id"] == self.cohort["id"].iloc[0]][0]
        features.loc[row, "s_pop_log"] = np.inf
        with self.assertRaisesRegex(ValueError, "subject_pop_log"):
            join_features(self.cohort, features)
        features = self.features.copy()
        features.loc[row, "o_pop_log"] = np.nan
        with self.assertRaisesRegex(ValueError, "object_pop_log"):
            join_features(self.cohort, features)

    def test_inconsistent_relation_onehot_fails(self):
        features = self.features.copy()
        row = features.index[(features["prop"] == "capital")
                             & features["id"].isin(self.cohort["id"])][0]
        features.loc[row, ["rel_capital", "rel_country"]] = [0, 1]
        with self.assertRaisesRegex(ValueError, "relation"):
            join_features(self.cohort, features)

    def test_no_leakage_in_predictors(self):
        joined = join_features(self.cohort, self.features)
        predictors = select_predictors(joined)
        self.assertEqual(tuple(predictors.columns), tuple(PREDICTOR_COLUMNS))
        for column in ("id", TARGET_410M, "label", "prediction_before", "forgetting_risk",
                       "post_update_exact_match", "degree", "question_length"):
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate_predictor_names([*PREDICTOR_COLUMNS, column])
        with self.assertRaises(ValueError):
            validate_predictor_names(PREDICTOR_COLUMNS[::-1])


class OverlapTests(unittest.TestCase):
    def setUp(self):
        # 160m: ids 1..8 labeled, primary = 1..5 ; 410m: ids 3..10
        self.y160 = pd.Series([1, 0, 1, 1, 0, 0, 1, 0], index=range(1, 9))
        self.y410 = pd.Series([1, 0, 0, 1, 1, 0, 0, 1], index=range(3, 11))
        self.primary = [1, 2, 3, 4, 5]

    def test_set_sizes(self):
        sets = overlap_sets(self.primary, self.y160.index, self.y410.index)
        self.assertEqual(sets, {
            "n_160m_primary": 5, "n_160m_labeled": 8, "n_410m_labeled": 8,
            "n_160m_primary_and_410m": 3, "n_160m_labeled_and_410m": 6,
            "n_only_160m_labeled": 2, "n_only_410m": 2, "n_160m_primary_not_410m": 2,
        })
        with self.assertRaises(ValueError):
            overlap_sets([99], self.y160.index, self.y410.index)

    def test_confusion_agreement_and_kappa(self):
        result = label_agreement(self.y160, self.y410)
        # shared ids 3..8: 160m = 1,1,0,0,1,0 ; 410m = 1,0,0,1,1,0
        a, b = np.array([1, 1, 0, 0, 1, 0]), np.array([1, 0, 0, 1, 1, 0])
        self.assertEqual(result["n_shared"], 6)
        self.assertEqual((result["both_retained"], result["both_forgotten"],
                          result["forgotten_160m_retained_410m"],
                          result["retained_160m_forgotten_410m"]), (2, 2, 1, 1))
        self.assertAlmostEqual(result["raw_agreement"], 4 / 6)
        self.assertAlmostEqual(result["cohen_kappa"], cohen_kappa_score(a, b))
        self.assertAlmostEqual(result["cohen_kappa"], 1 / 3)  # (4/6 - 1/2) / (1 - 1/2)
        self.assertAlmostEqual(result["prevalence_160m"], 0.5)
        self.assertAlmostEqual(result["prevalence_410m"], 0.5)

    def test_non_overlapping_ids_ignored_and_restriction(self):
        result = label_agreement(self.y160, self.y410, restrict_to=self.primary)
        self.assertEqual(result["n_shared"], 3)  # ids 3,4,5 only; nothing imputed
        self.assertEqual(result["both_forgotten"] + result["both_retained"]
                         + result["forgotten_160m_retained_410m"]
                         + result["retained_160m_forgotten_410m"], 3)

    def test_invalid_labels_fail(self):
        bad = self.y410.astype(float)
        bad.iloc[0] = np.nan
        with self.assertRaises(ValueError):
            label_agreement(self.y160, bad)
        with self.assertRaises(ValueError):
            label_agreement(self.y160, pd.Series([1], index=[100]))


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.dataset, self.labels, _ = make_dataset()

    def test_deterministic_and_seeds_differ(self):
        first, again = make_410m_split(self.dataset, 0), make_410m_split(self.dataset, 0)
        pd.testing.assert_frame_equal(first, again)
        other = make_410m_split(self.dataset, 1)
        self.assertFalse(first.set_index("id")["split"].equals(
            other.set_index("id").loc[first["id"], "split"]))

    def test_row_order_of_input_does_not_matter(self):
        shuffled = self.dataset.sample(frac=1.0, random_state=3)
        pd.testing.assert_frame_equal(make_410m_split(self.dataset, 2),
                                      make_410m_split(shuffled, 2))

    def test_schema_coverage_disjoint_both_classes(self):
        for seed in (0, 1, 2):
            assignments = make_410m_split(self.dataset, seed)
            self.assertEqual(list(assignments.columns), ["id", "split"])
            self.assertFalse(assignments["id"].duplicated().any())
            self.assertEqual(set(assignments["id"]), set(self.dataset["id"]))
            self.assertEqual(set(assignments["split"]), {"train", "val", "test"})
            merged = assignments.merge(self.dataset[["id", TARGET_410M]], on="id")
            for name, part in merged.groupby("split"):
                self.assertEqual(part[TARGET_410M].nunique(), 2, name)
            sizes = assignments["split"].value_counts()
            self.assertAlmostEqual(sizes["train"] / len(assignments), 0.70, delta=0.02)

    def test_uses_task1_splitter_with_rare_relation_merge(self):
        ordered = self.dataset.sort_values("id").reset_index(drop=True)
        expected = make_split(pd.DataFrame({
            "id": ordered["id"], "relation": ordered["relation"],
            "forgotten_lr1e5": ordered[TARGET_410M]}), 1)
        pd.testing.assert_frame_equal(make_410m_split(self.dataset, 1), expected)
        groups = relation_strata(self.dataset)
        self.assertEqual(set(groups), {"capital", "country", "sport", "other"})
        rare_ids = self.dataset.loc[self.dataset.relation.isin(["genre", "father"]), "id"]
        self.assertTrue((groups.loc[rare_ids] == "other").all())
        np.testing.assert_array_equal(
            groups.to_numpy(),
            merge_rare_relations(ordered[TARGET_410M].to_numpy(), ordered["relation"]))

    def test_stratification_preserved(self):
        assignments = make_410m_split(self.dataset, 0)
        merged = assignments.merge(self.dataset[["id", TARGET_410M]], on="id")
        overall = self.dataset[TARGET_410M].mean()
        for name, part in merged.groupby("split"):
            self.assertAlmostEqual(part[TARGET_410M].mean(), overall, delta=0.06, msg=name)

    def test_invalid_seed_and_bad_assignments(self):
        with self.assertRaises(ValueError):
            make_410m_split(self.dataset, 3)
        good = make_410m_split(self.dataset, 0)
        with self.assertRaisesRegex(ValueError, "cover the cohort"):
            lm.validate_410m_split(good.iloc[1:], self.dataset)
        bad = good.copy()
        bad.loc[0, "split"] = "holdout"
        with self.assertRaisesRegex(ValueError, "train/val/test"):
            lm.validate_410m_split(bad, self.dataset)


class SplitFileTests(unittest.TestCase):
    def setUp(self):
        self.dataset, _, _ = make_dataset()
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name) / "pythia410m"

    def tearDown(self):
        self._tmp.cleanup()

    def test_write_is_idempotent_and_refuses_different_overwrite(self):
        paths = write_410m_splits(self.dataset, self.dir)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()),
                         ["seed0.csv", "seed1.csv", "seed2.csv"])
        before = {s: p.read_bytes() for s, p in paths.items()}
        write_410m_splits(self.dataset, self.dir)
        self.assertEqual(before, {s: p.read_bytes() for s, p in paths.items()})
        frame = pd.read_csv(paths[0])
        frame.loc[[0, 1], "split"] = frame.loc[[1, 0], "split"].to_numpy()
        if frame.loc[0, "split"] != pd.read_csv(paths[0]).loc[0, "split"]:
            frame.to_csv(paths[0], index=False)
            with self.assertRaises(FileExistsError):
                write_410m_splits(self.dataset, self.dir)

    def test_loader_maps_by_id_not_row_order(self):
        write_410m_splits(self.dataset, self.dir)
        path = self.dir / "seed1.csv"
        pd.read_csv(path).sample(frac=1.0, random_state=0).to_csv(path, index=False)
        shuffled = self.dataset.sample(frac=1.0, random_state=5).reset_index(drop=True)
        split = load_410m_split(shuffled, 1, self.dir)
        assignments = pd.read_csv(path).set_index("id")["split"]
        self.assertTrue((assignments.loc[split.train_ids] == "train").all())
        self.assertTrue((assignments.loc[split.validation_ids] == "val").all())
        self.assertTrue((assignments.loc[split.test_ids] == "test").all())
        np.testing.assert_array_equal(shuffled["id"].to_numpy()[split.indices.test],
                                      split.test_ids)

    def test_loader_never_generates_and_rejects_bad_seed(self):
        with self.assertRaises(FileNotFoundError):
            load_410m_split(self.dataset, 0, self.dir)
        self.assertFalse(self.dir.exists())
        with self.assertRaises(ValueError):
            load_410m_split(self.dataset, 5, self.dir)


class TransferTestSetTests(unittest.TestCase):
    def setUp(self):
        self.dataset, _, _ = make_dataset()
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.dir410, self.dir160 = base / "pythia410m", base / "known"
        write_410m_splits(self.dataset, self.dir410)
        self.dir160.mkdir()
        test_ids = pd.read_csv(self.dir410 / "seed0.csv").query("split == 'test'")["id"]
        # 160m training includes 5 of the 410m test facts plus facts 410m never saw.
        self.overlap = set(test_ids.iloc[:5])
        others = list(range(1, 40))
        frame = pd.DataFrame({
            "id": list(self.overlap) + others + [int(test_ids.iloc[6])],
            "split": ["train"] * (5 + len(others)) + ["test"],
        })
        for seed in (0, 1, 2):
            frame.to_csv(self.dir160 / f"seed{seed}.csv", index=False)

    def tearDown(self):
        self._tmp.cleanup()

    def build(self, seed=0):
        return build_transfer_test(self.dataset, seed, splits_410m_dir=self.dir410,
                                   splits_160m_dir=self.dir160)

    def test_subset_disjoint_and_only_overlap_removed(self):
        transfer = self.build()
        full_test = set(load_410m_split(self.dataset, 0, self.dir410).test_ids)
        train160 = set(pd.read_csv(self.dir160 / "seed0.csv").query("split == 'train'")["id"])
        self.assertTrue(set(transfer.ids) <= full_test)
        self.assertFalse(set(transfer.ids) & train160)
        self.assertEqual(set(transfer.ids), full_test - self.overlap)
        self.assertEqual(transfer.n_removed_for_overlap, 5)
        self.assertEqual(transfer.n_full_410m_test, len(full_test))
        self.assertEqual(transfer.n_transfer_test, len(full_test) - 5)
        # a 160m *test* fact that is in the 410m test set is kept
        kept = pd.read_csv(self.dir160 / "seed0.csv").query("split == 'test'")["id"].iloc[0]
        self.assertIn(kept, set(transfer.ids))

    def test_labels_are_410m_only_and_order_deterministic(self):
        transfer, again = self.build(), self.build()
        np.testing.assert_array_equal(transfer.ids, again.ids)
        by_id = self.dataset.set_index("id")[TARGET_410M]
        np.testing.assert_array_equal(transfer.labels, by_id.loc[transfer.ids].to_numpy())
        np.testing.assert_array_equal(self.dataset["id"].to_numpy()[transfer.row_indices],
                                      transfer.ids)
        self.assertTrue(np.all(np.diff(transfer.row_indices) > 0))
        report = transfer.report()
        self.assertEqual(report["n_transfer_positive"], int(transfer.labels.sum()))
        self.assertAlmostEqual(report["transfer_prevalence"], transfer.labels.mean())


class TransferRuleTests(unittest.TestCase):
    def test_ratio_hand_check(self):
        self.assertAlmostEqual(transfer_ratio(0.30, 0.40, 0.20), 0.5)
        self.assertAlmostEqual(transfer_ratio(0.10, 0.40, 0.20), -0.5)
        self.assertAlmostEqual(transfer_ratio(0.50, 0.40, 0.20), 1.5)

    def test_non_positive_denominator_is_undefined(self):
        self.assertTrue(math.isnan(transfer_ratio(0.3, 0.2, 0.2)))
        self.assertTrue(math.isnan(transfer_ratio(0.3, 0.1, 0.2)))
        self.assertTrue(math.isnan(transfer_ratio(float("nan"), 0.4, 0.2)))

    def rule(self, lr_cross, lgbm_cross, same=(0.4, 0.4, 0.4), prev=(0.2, 0.2, 0.2)):
        return evaluate_transfer_rule({
            "logistic_regression": {"cross": lr_cross, "same": list(same), "prevalence": list(prev)},
            "lightgbm": {"cross": lgbm_cross, "same": list(same), "prevalence": list(prev)},
        })

    def test_rule_outcomes(self):
        self.assertEqual(self.rule([0.35] * 3, [0.32] * 3)["overall"], "supported")
        # one model below prevalence on one seed
        self.assertEqual(self.rule([0.35] * 3, [0.32, 0.19, 0.32])["overall"], "not_supported")
        # above prevalence everywhere but mean ratio < 0.5
        result = self.rule([0.25] * 3, [0.35] * 3)
        self.assertEqual(result["overall"], "not_supported")
        self.assertAlmostEqual(result["models"]["logistic_regression"]["mean_ratio"], 0.25)
        # same-model fails to beat prevalence -> inconclusive, not a division
        result = self.rule([0.35] * 3, [0.35] * 3, same=(0.4, 0.2, 0.4))
        self.assertEqual(result["overall"], "inconclusive")
        with self.assertRaises(ValueError):
            evaluate_transfer_rule({"logistic_regression": {}})


# --------------------------------------------------------------------------
# Commit 2: runners, aggregation, final table
# --------------------------------------------------------------------------

from src.larger_model_predictors import (  # noqa: E402
    COMPARISON_COLUMNS,
    FINAL_TABLE_COLUMNS,
    METRIC_RECORD_COLUMNS,
    TRANSFER_SUMMARY_COLUMNS,
    aggregate_metrics,
    aggregate_transfer,
    build_final_table,
    check_160m_reproduction,
    comparisons_frame,
    fit_160m_model,
    prevalence_scores,
    records_frame,
    run_same_model,
    run_seed,
    score_metrics,
    transfer_verdict,
)
from src.real_label_classifiers import (  # noqa: E402
    make_lightgbm_classifier,
    make_logistic_pipeline,
)


def make_160m_dataset(dataset_410m, seed=0):
    """Task 5-style 160m table: some facts shared with the 410m cohort, own labels."""
    rng = np.random.default_rng(seed)
    shared = dataset_410m.sample(n=150, random_state=seed)
    new = dataset_410m.sample(n=70, random_state=seed + 1).copy()
    new["id"] = np.arange(5_000_000, 5_000_000 + len(new))
    frame = pd.concat([shared, new], ignore_index=True)
    out = frame[["id", "relation", *PREDICTORS]].copy()
    signal = out["subject_pop_log"] + rng.normal(0, 0.7, len(out))
    out["forgotten_lr1e5"] = (signal > signal.median()).astype(int)
    out["guessable"] = 0
    out.loc[out.index[-10:], "guessable"] = 1
    return out


def write_160m_splits(dataset_160m, known_dir):
    known = dataset_160m.loc[dataset_160m["guessable"] == 0]
    known_dir.mkdir(parents=True, exist_ok=True)
    for seed in (0, 1, 2):
        rng = np.random.default_rng(50 + seed)
        parts = []
        for _, group in known.groupby("forgotten_lr1e5"):  # label-stratified 70/15/15
            ids = rng.permutation(group["id"].to_numpy())
            n_eval = int(round(0.15 * len(ids)))
            names = ["train"] * (len(ids) - 2 * n_eval) + ["val"] * n_eval + ["test"] * n_eval
            parts.append(pd.DataFrame({"id": ids, "split": names}))
        assignments = pd.concat(parts).sample(frac=1.0, random_state=seed)
        assignments.to_csv(known_dir / f"seed{seed}.csv", index=False)


def to_task5_frame(sources):
    rows = []
    for source in sources:
        record = source.task5_record
        rows.append({"population": "known", "seed": record["seed"],
                     "model": {"logistic_regression": "logistic_regression_full",
                               "lightgbm": "lightgbm_full"}[record["model"]],
                     "n_train": record["n_train"], "n_val": record["n_validation"],
                     "n_test": record["n_test"], "train_prevalence": 0.5,
                     **{m: record[m] for m in ("auprc", "f1", "recall_at_1", "recall_at_5",
                                               "recall_at_10")}})
    return pd.DataFrame(rows)


class SpyFactory:
    """Wraps a Task 5 factory and records the rows/labels each model is fitted on."""

    def __init__(self, factory):
        self.factory = factory
        self.fits = []

    def __call__(self, seed):
        model = self.factory(seed)
        original_fit = model.fit

        def fit(features, labels, *args, **kwargs):
            self.fits.append((features.copy(), np.asarray(labels).copy()))
            return original_fit(features, labels, *args, **kwargs)

        model.fit = fit
        return model


class RunnerFixture:
    @classmethod
    def setUpClass(cls):
        cls.dataset, _, _ = make_dataset()
        cls._tmp = tempfile.TemporaryDirectory()
        base = Path(cls._tmp.name)
        cls.dir410, cls.dir160 = base / "pythia410m", base / "known"
        write_410m_splits(cls.dataset, cls.dir410)
        cls.dataset_160m = make_160m_dataset(cls.dataset)
        write_160m_splits(cls.dataset_160m, cls.dir160)
        cls.kwargs = dict(dataset_160m=cls.dataset_160m, splits_410m_dir=cls.dir410,
                          splits_160m_dir=cls.dir160)
        cls.runs = [run_seed(cls.dataset, seed, **cls.kwargs) for seed in (0, 1, 2)]
        cls.records = records_frame([r for run in cls.runs for r in run.records])
        cls.comparisons = comparisons_frame([c for run in cls.runs for c in run.comparisons])

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()


class SameModelTests(RunnerFixture, unittest.TestCase):
    def test_fits_train_only_and_predicts_full_test(self):
        spy = SpyFactory(make_logistic_pipeline)
        result = run_same_model(self.dataset, 0, "logistic_regression", splits_dir=self.dir410,
                                model_factories={"logistic_regression": spy})
        self.assertEqual(len(spy.fits), 1)
        fitted_ids = self.dataset.loc[spy.fits[0][0].index, "id"].to_numpy()
        np.testing.assert_array_equal(np.sort(fitted_ids), np.sort(result.split.train_ids))
        self.assertFalse(set(fitted_ids) & set(result.split.validation_ids))
        self.assertFalse(set(fitted_ids) & set(result.split.test_ids))
        by_id = self.dataset.set_index("id")[TARGET_410M]
        np.testing.assert_array_equal(spy.fits[0][1], by_id.loc[fitted_ids].to_numpy())
        self.assertEqual(result.test_scores.shape, (len(result.split.test_ids),))
        self.assertTrue(((result.test_scores >= 0) & (result.test_scores <= 1)).all())
        np.testing.assert_array_equal(result.test_labels,
                                      by_id.loc[result.split.test_ids].to_numpy())
        self.assertAlmostEqual(result.metrics["prevalence"], result.test_labels.mean())
        self.assertEqual(tuple(spy.fits[0][0].columns), tuple(PREDICTORS))

    def test_invalid_model_raises(self):
        with self.assertRaises(ValueError):
            run_same_model(self.dataset, 0, "svm", splits_dir=self.dir410)


class PrevalenceTests(RunnerFixture, unittest.TestCase):
    def test_uses_train_prevalence_not_test(self):
        scores = prevalence_scores([1, 0, 0, 0], 5)
        np.testing.assert_allclose(scores, 0.25)
        for run in self.runs:
            split = load_410m_split(self.dataset, run.seed, self.dir410)
            train_rate = self.dataset[TARGET_410M].to_numpy()[split.indices.train].mean()
            rows = [r for r in run.records if r["model"] == "prevalence"]
            for row in rows:
                labels = (run.transfer.labels if row["eval_set"] == "transfer_test" else
                          self.dataset[TARGET_410M].to_numpy()[split.indices.test])
                self.assertAlmostEqual(row["prevalence"], labels.mean())  # descriptive
                self.assertAlmostEqual(row["auprc"], labels.mean())  # constant score AP
                expected_f1 = score_metrics(labels, np.full(len(labels), train_rate))["f1"]
                self.assertAlmostEqual(row["f1"], expected_f1)
            self.assertNotAlmostEqual(train_rate, run.transfer.labels.mean(), places=6)


class Reproduction160mTests(RunnerFixture, unittest.TestCase):
    def test_fits_160m_train_only_with_160m_labels(self):
        spy = SpyFactory(make_lightgbm_classifier)
        source = fit_160m_model(1, "lightgbm", dataset_160m=self.dataset_160m,
                                splits_dir=self.dir160, model_factories={"lightgbm": spy})
        features, labels = spy.fits[0]
        known = self.dataset_160m.loc[self.dataset_160m.guessable == 0].reset_index(drop=True)
        fitted_ids = known.loc[features.index, "id"].to_numpy()
        train_ids = set(pd.read_csv(self.dir160 / "seed1.csv").query("split=='train'")["id"])
        self.assertEqual(set(fitted_ids), train_ids)
        np.testing.assert_array_equal(np.sort(source.train_ids), np.sort(list(train_ids)))
        np.testing.assert_array_equal(
            labels, self.dataset_160m.set_index("id").loc[fitted_ids, "forgotten_lr1e5"])

    def test_reproduction_match_and_mismatch(self):
        sources = [run.sources[m] for run in self.runs for m in ("logistic_regression", "lightgbm")]
        frame = to_task5_frame(sources)
        check_160m_reproduction(sources, frame)
        frame.loc[0, "auprc"] += 1e-6
        with self.assertRaisesRegex(ValueError, "reproduce Task 5"):
            check_160m_reproduction(sources, frame)


class TransferRunnerTests(RunnerFixture, unittest.TestCase):
    def test_disjoint_and_exact_transfer_rows(self):
        for run in self.runs:
            for model_name, source in run.sources.items():
                self.assertFalse(set(source.train_ids) & set(run.transfer.ids))
            rows = [r for r in run.records if r["eval_set"] == "transfer_test"]
            self.assertEqual({r["n_test"] for r in rows}, {run.transfer.n_transfer_test})
            self.assertEqual({r["n_positive"] for r in rows}, {run.transfer.n_transfer_positive})

    def test_cross_model_never_fits_on_410m_labels(self):
        spy = SpyFactory(make_logistic_pipeline)
        factories = {"logistic_regression": spy, "lightgbm": make_lightgbm_classifier}
        run = run_seed(self.dataset, 0, model_factories=factories, **self.kwargs)
        self.assertEqual(len(spy.fits), 2)  # one 410m same-model fit, one 160m fit
        y410 = self.dataset.set_index("id")[TARGET_410M]
        known = self.dataset_160m.loc[self.dataset_160m.guessable == 0].reset_index(drop=True)
        cross_features, cross_labels = spy.fits[1]
        cross_ids = known.loc[cross_features.index, "id"].to_numpy()
        np.testing.assert_array_equal(
            cross_labels, self.dataset_160m.set_index("id").loc[cross_ids, "forgotten_lr1e5"])
        self.assertFalse(set(cross_ids) & set(run.transfer.ids))
        same_features, same_labels = spy.fits[0]
        same_ids = self.dataset.loc[same_features.index, "id"].to_numpy()
        np.testing.assert_array_equal(same_labels, y410.loc[same_ids].to_numpy())

    def test_same_and_cross_scored_on_identical_rows(self):
        run = self.runs[1]
        features = select_predictors(self.dataset).iloc[run.transfer.row_indices]
        for model_name in ("logistic_regression", "lightgbm"):
            same_scores = lm.predict_risk(run.same_models[model_name].model, features)
            cross_scores = lm.predict_risk(run.sources[model_name].model, features)
            comparison = [c for c in run.comparisons if c["model"] == model_name][0]
            self.assertAlmostEqual(comparison["same_auprc"],
                                   score_metrics(run.transfer.labels, same_scores)["auprc"])
            self.assertAlmostEqual(comparison["cross_auprc"],
                                   score_metrics(run.transfer.labels, cross_scores)["auprc"])

    def test_record_schema_order_and_comparisons(self):
        self.assertEqual(tuple(self.records.columns), METRIC_RECORD_COLUMNS)
        self.assertEqual(len(self.records), 24)
        self.assertFalse(self.records.duplicated(["seed", "model", "train_labels", "eval_set"]).any())
        self.assertEqual(list(self.records.iloc[:3].seed), [0, 1, 2])
        self.assertEqual(list(self.records.drop_duplicates(["model", "train_labels", "eval_set"])
                              [["model", "train_labels", "eval_set"]].itertuples(index=False,
                                                                                  name=None)),
                         list(lm.RECORD_ORDER))
        self.assertTrue(np.isfinite(self.records[["auprc", "auprc_lift", "f1"]]).all().all())
        np.testing.assert_allclose(self.records.auprc_lift,
                                   self.records.auprc / self.records.prevalence)
        self.assertEqual(tuple(self.comparisons.columns), COMPARISON_COLUMNS)
        self.assertEqual(len(self.comparisons), 6)
        for row in self.comparisons.itertuples(index=False):
            self.assertAlmostEqual(row.cross_minus_same_auprc, row.cross_auprc - row.same_auprc)
            self.assertAlmostEqual(row.cross_minus_prevalence_auprc,
                                   row.cross_auprc - row.prevalence_auprc)
            expected = transfer_ratio(row.cross_auprc, row.same_auprc, row.prevalence_auprc)
            if math.isnan(expected):
                self.assertTrue(math.isnan(row.transfer_ratio))
            else:
                self.assertAlmostEqual(row.transfer_ratio, expected)


class TransferRatioEdgeTests(unittest.TestCase):
    def test_identities(self):
        self.assertEqual(transfer_ratio(0.2, 0.5, 0.2), 0.0)
        self.assertEqual(transfer_ratio(0.5, 0.5, 0.2), 1.0)
        self.assertTrue(math.isnan(transfer_ratio(0.5, 0.2, 0.2)))


def synthetic_comparisons(ratios_lr, ratios_lgbm, same=0.4, prevalence=0.2):
    rows = []
    for model, ratios in (("logistic_regression", ratios_lr), ("lightgbm", ratios_lgbm)):
        for seed, ratio in enumerate(ratios):
            cross = prevalence + ratio * (same - prevalence)
            rows.append({"seed": seed, "model": model, "n_transfer_test": 100,
                         "n_transfer_positive": 15, "same_auprc": same, "cross_auprc": cross,
                         "prevalence_auprc": prevalence,
                         "transfer_ratio": transfer_ratio(cross, same, prevalence),
                         "cross_minus_same_auprc": cross - same,
                         "cross_minus_prevalence_auprc": cross - prevalence})
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


class AggregationTests(unittest.TestCase):
    def test_metric_aggregation(self):
        records = pd.DataFrame([
            {"seed": s, "model": "lightgbm", "train_labels": "160m", "eval_set": "transfer_test",
             "n_train": 199, "n_test": 100, "n_positive": 15, "prevalence": 0.15,
             "auprc": v, "auprc_lift": v / 0.15, "f1": 0.3, "recall_at_1": 0.0,
             "recall_at_5": 0.1, "recall_at_10": 0.2}
            for s, v in enumerate([0.2, 0.3, 0.4])], columns=METRIC_RECORD_COLUMNS)
        summary = aggregate_metrics(records).iloc[0]
        self.assertEqual(summary.n_seeds, 3)
        self.assertAlmostEqual(summary.auprc_mean, 0.3)
        self.assertAlmostEqual(summary.auprc_std, 0.1)
        self.assertAlmostEqual(summary.auprc_lift_mean, 2.0)
        with self.assertRaises(ValueError):
            aggregate_metrics(pd.concat([records, records.iloc[[0]]]))

    def test_transfer_aggregation_counts(self):
        comparisons = synthetic_comparisons([1.2, 0.5, -0.5], [0.4, 0.6, 0.8])
        summary = aggregate_transfer(comparisons).set_index("model")
        self.assertEqual(tuple(aggregate_transfer(comparisons).columns), TRANSFER_SUMMARY_COLUMNS)
        lr = summary.loc["logistic_regression"]
        self.assertAlmostEqual(lr.transfer_ratio_mean, 0.4)
        self.assertAlmostEqual(lr.transfer_ratio_std, np.std([1.2, 0.5, -0.5], ddof=1))
        self.assertEqual(lr.n_seeds_cross_above_prevalence, 2)
        self.assertEqual(lr.n_seeds_cross_above_same, 1)
        self.assertAlmostEqual(lr.cross_minus_same_auprc_mean,
                               np.mean([0.2 * 0.2, -0.5 * 0.2, -1.5 * 0.2]))
        self.assertEqual(summary.loc["lightgbm"].n_seeds_cross_above_prevalence, 3)


class TransferVerdictTests(unittest.TestCase):
    def test_supported_not_supported_inconclusive(self):
        self.assertEqual(transfer_verdict(
            synthetic_comparisons([0.7, 0.6, 0.8], [0.5, 0.6, 0.7]))["overall"], "supported")
        self.assertEqual(transfer_verdict(
            synthetic_comparisons([0.7, -0.1, 0.8], [0.5, 0.6, 0.7]))["overall"], "not_supported")
        self.assertEqual(transfer_verdict(
            synthetic_comparisons([0.2, 0.3, 0.4], [0.5, 0.6, 0.7]))["overall"], "not_supported")
        inconclusive = synthetic_comparisons([0.7, 0.6, 0.8], [0.5, 0.6, 0.7])
        inconclusive.loc[4, "same_auprc"] = inconclusive.loc[4, "prevalence_auprc"]
        self.assertEqual(transfer_verdict(inconclusive)["overall"], "inconclusive")

    def test_missing_seed_raises(self):
        with self.assertRaises(ValueError):
            transfer_verdict(synthetic_comparisons([0.7, 0.6], [0.5, 0.6, 0.7]))


class FinalTableTests(RunnerFixture, unittest.TestCase):
    def test_primary_and_context_rows(self):
        summary = aggregate_metrics(self.records)
        transfer = aggregate_transfer(self.comparisons)
        sources = [run.sources[m] for run in self.runs for m in ("logistic_regression", "lightgbm")]
        task5 = to_task5_frame(sources)
        for seed in (0, 1, 2):
            task5.loc[len(task5)] = {"population": "known", "seed": seed, "model": "prevalence",
                                     "n_train": 1, "n_val": 1, "n_test": 1,
                                     "train_prevalence": 0.5, "auprc": 0.5, "f1": 0.6,
                                     "recall_at_1": 0, "recall_at_5": 0.1, "recall_at_10": 0.2}
        table = build_final_table(summary, transfer, task5)
        self.assertEqual(tuple(table.columns), FINAL_TABLE_COLUMNS)
        self.assertEqual(list(table.row_name), [name for name, _, _ in lm.PRIMARY_ROWS]
                         + [name for name, _ in lm.CONTEXT_ROWS])
        primary = table.loc[table.row_type == "primary"]
        self.assertEqual(len(primary), 5)
        self.assertEqual(set(primary.eval_set), {"transfer_test"})
        self.assertEqual(set(primary.eval_labels), {"410m"})
        context = table.loc[table.row_type != "primary"]
        self.assertEqual(set(context.row_type), {"context_different_population"})
        self.assertEqual(set(context.eval_set), {"task5_160m_test"})
        indexed = table.set_index("row_name")
        same = summary.set_index(["model", "train_labels", "eval_set"])
        self.assertAlmostEqual(indexed.loc["pythia410m_lightgbm", "auprc_mean"],
                               same.loc[("lightgbm", "410m", "transfer_test"), "auprc_mean"])
        self.assertAlmostEqual(
            indexed.loc["pythia160m_to_410m_logistic_regression", "auprc_mean"],
            same.loc[("logistic_regression", "160m", "transfer_test"), "auprc_mean"])
        cross = self.comparisons.loc[self.comparisons.model == "lightgbm"]
        self.assertAlmostEqual(indexed.loc["pythia160m_to_410m_lightgbm",
                                           "cross_minus_same_auprc_mean"],
                               cross.cross_minus_same_auprc.mean())
        self.assertTrue(indexed.loc[["pythia410m_prevalence", "pythia410m_logistic_regression"],
                                    "transfer_ratio_mean"].isna().all())
        self.assertEqual(indexed.loc["pythia410m_prevalence", "n_features"], 0)
        self.assertAlmostEqual(indexed.loc["pythia160m_task5_logistic_regression", "auprc_lift_mean"],
                               (task5.query("model=='logistic_regression_full'").sort_values("seed")
                                .auprc.to_numpy() / 0.5).mean())
        self.assertEqual(len(build_final_table(summary, transfer)), 5)


# --------------------------------------------------------------------------
# Commit 3: experiment orchestration and outputs
# --------------------------------------------------------------------------

from src.larger_model_predictors import (  # noqa: E402
    GRAPHSAGE_DEFERRAL_STATEMENT,
    TASK22_OUTPUT_NAMES,
    build_summary_markdown,
    run_task22_experiment,
    validate_records,
    write_task22_outputs,
)


def task5_frame_with_prevalence(sources):
    frame = to_task5_frame(sources)
    for seed in (0, 1, 2):
        frame.loc[len(frame)] = {"population": "known", "seed": seed, "model": "prevalence",
                                 "n_train": 1, "n_val": 1, "n_test": 1, "train_prevalence": 0.5,
                                 "auprc": 0.5, "f1": 0.6, "recall_at_1": 0.0,
                                 "recall_at_5": 0.1, "recall_at_10": 0.2}
    return frame


class ExperimentTests(RunnerFixture, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        sources = [run.sources[m] for run in cls.runs for m in ("logistic_regression", "lightgbm")]
        cls.task5 = task5_frame_with_prevalence(sources)
        cls.lr_spy = SpyFactory(make_logistic_pipeline)
        cls.outputs = run_task22_experiment(
            cls.dataset, task5_metrics=cls.task5,
            model_factories={"logistic_regression": cls.lr_spy,
                             "lightgbm": make_lightgbm_classifier},
            **cls.kwargs)

    def test_covers_all_seeds_and_evaluations(self):
        records = self.outputs.records
        self.assertEqual(tuple(records.columns), METRIC_RECORD_COLUMNS)
        self.assertEqual(len(records), 24)
        self.assertEqual(sorted(records.seed.unique()), [0, 1, 2])
        self.assertEqual(records.groupby("seed").size().tolist(), [8, 8, 8])
        validate_records(records, self.outputs.transfer_sets)
        self.assertEqual([t["seed"] for t in self.outputs.transfer_sets], [0, 1, 2])

    def test_one_410m_fit_per_seed_and_cross_fits_on_160m_labels(self):
        # LR spy: per seed one 410m same-model fit and one 160m fit -> 6 fits.
        self.assertEqual(len(self.lr_spy.fits), 6)
        y410 = self.dataset.set_index("id")[TARGET_410M]
        known160 = self.dataset_160m.loc[self.dataset_160m.guessable == 0].reset_index(drop=True)
        y160 = self.dataset_160m.set_index("id")["forgotten_lr1e5"]
        kinds = []
        for features, labels in self.lr_spy.fits:
            if len(features) == len(load_410m_split(self.dataset, 0, self.dir410).train_ids):
                ids = self.dataset.loc[features.index, "id"]
                np.testing.assert_array_equal(labels, y410.loc[ids].to_numpy())
                kinds.append("410m")
            else:
                ids = known160.loc[features.index, "id"]
                np.testing.assert_array_equal(labels, y160.loc[ids].to_numpy())
                kinds.append("160m")
        self.assertEqual(sorted(kinds), ["160m"] * 3 + ["410m"] * 3)

    def test_same_fitted_model_scores_full_and_transfer(self):
        run = run_seed(self.dataset, 2, **self.kwargs)
        model = run.same_models["lightgbm"].model
        features = select_predictors(self.dataset)
        full_scores = lm.predict_risk(model, features.iloc[run.same_models["lightgbm"]
                                                           .split.indices.test])
        np.testing.assert_allclose(full_scores, run.same_models["lightgbm"].test_scores)
        record = [r for r in run.records if (r["model"], r["train_labels"], r["eval_set"])
                  == ("lightgbm", "410m", "transfer_test")][0]
        transfer_scores = lm.predict_risk(model, features.iloc[run.transfer.row_indices])
        self.assertAlmostEqual(record["auprc"],
                               score_metrics(run.transfer.labels, transfer_scores)["auprc"])

    def test_reproduction_is_checked(self):
        wrong = self.task5.copy()
        wrong.loc[wrong.model == "lightgbm_full", "f1"] += 0.01
        with self.assertRaisesRegex(ValueError, "reproduce Task 5"):
            run_task22_experiment(self.dataset, task5_metrics=wrong, **self.kwargs)

    def test_comparisons_paired_by_seed_and_aggregated(self):
        records = self.outputs.records.set_index(["seed", "model", "train_labels", "eval_set"])
        for row in self.outputs.comparisons.itertuples(index=False):
            self.assertAlmostEqual(row.same_auprc,
                                   records.loc[(row.seed, row.model, "410m", "transfer_test"), "auprc"])
            self.assertAlmostEqual(row.cross_auprc,
                                   records.loc[(row.seed, row.model, "160m", "transfer_test"), "auprc"])
            self.assertAlmostEqual(row.prevalence_auprc,
                                   records.loc[(row.seed, "prevalence", "prevalence",
                                                "transfer_test"), "auprc"])
        summary = self.outputs.transfer_summary.set_index("model")
        for model in ("logistic_regression", "lightgbm"):
            group = self.outputs.comparisons.loc[self.outputs.comparisons.model == model]
            if not group.transfer_ratio.isna().any():
                self.assertAlmostEqual(summary.loc[model, "transfer_ratio_mean"],
                                       group.transfer_ratio.mean())
            self.assertAlmostEqual(summary.loc[model, "cross_minus_same_auprc_std"],
                                   group.cross_minus_same_auprc.std(ddof=1))

    def test_verdict_uses_predeclared_rule(self):
        self.assertEqual(lm.TRANSFER_RATIO_THRESHOLD, 0.5)
        expected = transfer_verdict(self.outputs.comparisons)
        self.assertEqual(self.outputs.verdict["overall"], expected["overall"])
        for model, details in expected["models"].items():
            actual = self.outputs.verdict["models"][model]
            self.assertEqual(actual["verdict"], details["verdict"])
            np.testing.assert_array_equal(actual["ratios"], details["ratios"])  # NaN-aware
        self.assertIn(self.outputs.verdict["overall"],
                      {"supported", "not_supported", "inconclusive"})

    def test_final_table_rows(self):
        table = self.outputs.final_table
        self.assertEqual(list(table.row_name), [n for n, _, _ in lm.PRIMARY_ROWS]
                         + [n for n, _ in lm.CONTEXT_ROWS])
        self.assertEqual((table.row_type == "primary").sum(), 5)

    def test_summary_content(self):
        text = build_summary_markdown(self.outputs)
        self.assertIn("Cohen's κ", text)
        self.assertIn(f"{self.outputs.overlap['agreement_all_shared']['cohen_kappa']:.3f}", text)
        self.assertIn("forgetting prevalence", text)
        self.assertIn(f"{self.outputs.prevalence_410m:.3f}", text)
        self.assertIn(GRAPHSAGE_DEFERRAL_STATEMENT, text)
        self.assertIn("guessable", text)
        self.assertIn("recall@k is arbitrary", text)
        self.assertIn("significance", text)
        verdict_word = {"supported": "SUPPORTED", "not_supported": "NOT SUPPORTED",
                        "inconclusive": "INCONCLUSIVE"}[self.outputs.verdict["overall"]]
        self.assertIn(f"**Transfer: {verdict_word}.**", text)

    def test_writer_creates_exactly_three_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = write_task22_outputs(self.outputs, Path(directory))
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()),
                             sorted(TASK22_OUTPUT_NAMES.values()))
            self.assertEqual(len(pd.read_csv(paths["metrics_by_seed"])), 24)
            self.assertEqual(len(pd.read_csv(paths["final_table"])), 7)
            self.assertIn("## Verdict", paths["summary_markdown"].read_text(encoding="utf-8"))

    def test_validate_records_rejects_bad_tables(self):
        records = self.outputs.records
        with self.assertRaisesRegex(ValueError, "exactly"):
            validate_records(records.iloc[1:], self.outputs.transfer_sets)
        wrong_sizes = [dict(t, n_transfer_test=t["n_transfer_test"] + 1)
                       for t in self.outputs.transfer_sets]
        with self.assertRaisesRegex(ValueError, "transfer-test size"):
            validate_records(records, wrong_sizes)
        broken = records.copy()
        broken.loc[0, "auprc_lift"] += 0.5
        with self.assertRaisesRegex(ValueError, "auprc_lift"):
            validate_records(broken, self.outputs.transfer_sets)


class RealArtifactTests(unittest.TestCase):
    """Read-only checks on the committed frozen files, skipped if absent."""

    def test_real_labels_cohort_and_splits(self):
        if not (lm.LABELS_410M_PATH.exists() and lm.FEATURES_PATH.exists()):
            self.skipTest("410m labels or popqa_features.csv not present")
        dataset = lm.load_410m_dataset()
        self.assertEqual(len(dataset), 1238)
        self.assertEqual(int(dataset[TARGET_410M].sum()), 176)
        if not all((lm.SPLITS_410M_DIR / f"seed{s}.csv").exists() for s in (0, 1, 2)):
            self.skipTest("frozen 410m splits not written yet")
        for seed in (0, 1, 2):
            split = load_410m_split(dataset, seed)
            pd.testing.assert_frame_equal(pd.read_csv(lm.SPLITS_410M_DIR / f"seed{seed}.csv"),
                                          make_410m_split(dataset, seed))
            self.assertEqual(len(split.test_ids) + len(split.validation_ids)
                             + len(split.train_ids), 1238)


if __name__ == "__main__":
    unittest.main()
