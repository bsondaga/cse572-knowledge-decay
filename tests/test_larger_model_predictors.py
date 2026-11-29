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
