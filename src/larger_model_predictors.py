"""Task 22: forgetting-risk predictors on the Pythia-410m labels.

Commit 1 scope: 410m label/cohort loading, the 18-feature join, 160m/410m
overlap and label agreement, deterministic frozen 410m splits (built with the
Task 1 splitter), the frozen-split loader, the cross-model transfer test set,
and the predeclared transfer rule. No models are trained here.

Write the frozen splits (refuses to overwrite different existing files):

    python -m src.larger_model_predictors --write-splits
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

try:
    from src.make_real_dataset import MIN_STRATUM, make_split, merge_rare_relations
    from src.real_label_classifiers import (
        PREDICTOR_COLUMNS,
        RELATION_FEATURES,
        FrozenSplitIndices,
        load_frozen_dataset,
        map_split_indices,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.make_real_dataset import MIN_STRATUM, make_split, merge_rare_relations
    from src.real_label_classifiers import (
        PREDICTOR_COLUMNS,
        RELATION_FEATURES,
        FrozenSplitIndices,
        load_frozen_dataset,
        map_split_indices,
    )

ROOT = Path(__file__).resolve().parents[1]
LABELS_410M_PATH = ROOT / "results" / "frozen" / "labels_pythia410m.csv"
FEATURES_PATH = ROOT / "data" / "processed" / "popqa_features.csv"
REAL_DATASET_160M_PATH = ROOT / "results" / "frozen" / "real_dataset.csv"
SPLITS_410M_DIR = ROOT / "results" / "splits" / "pythia410m"
SPLITS_160M_KNOWN_DIR = ROOT / "results" / "splits" / "known"

SEEDS = (0, 1, 2)
TARGET_410M = "forgotten_410m"
TARGET_160M = "forgotten_lr1e5"
LABELS_410M_COLUMNS = (
    "id",
    "question",
    "possible_answers",
    "prediction_before",
    "prediction_after",
    "baseline_exact_match",
    "post_update_exact_match",
    "label",
    "balanced_subset",
)
LABEL_VALUES = ("retained", "forgotten")
EXPECTED_410M_ROWS = 1238
EXPECTED_410M_FORGOTTEN = 176

# Task 5 predictor order; the feature table names the popularity columns differently.
FEATURE_RENAMES = {"s_pop_log": "subject_pop_log", "o_pop_log": "object_pop_log"}
PREDICTORS = tuple(PREDICTOR_COLUMNS)
PROHIBITED_PREDICTOR_PARTS = (
    "forgotten", "label", "prediction", "exact_match", "risk", "guess", "degree",
    "question", "answer", "confidence", "split",
)
SPLIT_NAMES = ("train", "val", "test")

# Predeclared transfer rule (Task 22 design, fixed before any model results).
TRANSFER_RATIO_THRESHOLD = 0.5
TRANSFER_MODELS = ("logistic_regression", "lightgbm")


# --------------------------------------------------------------------------
# 410m labels and cohort
# --------------------------------------------------------------------------


def _binary(values: pd.Series, name: str) -> pd.Series:
    try:
        numeric = pd.to_numeric(values, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain binary 0/1 values") from error
    array = numeric.to_numpy(dtype=float)
    if not np.isfinite(array).all() or not np.isin(array, [0, 1]).all():
        raise ValueError(f"{name} must contain binary 0/1 values")
    return numeric.astype(int)


def validate_410m_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """Validate the Task 21 label schema; return a copy with an int forgotten_410m column."""
    if not isinstance(labels, pd.DataFrame):
        raise TypeError("labels must be a DataFrame")
    missing = [c for c in LABELS_410M_COLUMNS if c not in labels.columns]
    if missing:
        raise ValueError(f"410m labels are missing columns: {missing}")
    if labels.empty:
        raise ValueError("410m labels must not be empty")
    result = labels.copy()
    if result["id"].isna().any():
        raise ValueError("410m labels contain missing fact IDs")
    duplicates = result.loc[result["id"].duplicated(), "id"].unique().tolist()
    if duplicates:
        raise ValueError(f"410m labels contain duplicate fact IDs: {duplicates[:5]}")
    for column in ("baseline_exact_match", "post_update_exact_match"):
        result[column] = _binary(result[column], column)
    if result["label"].isna().any():
        raise ValueError("410m labels contain missing label values")
    invalid = sorted(set(result["label"].astype(str)) - set(LABEL_VALUES))
    if invalid:
        raise ValueError(f"410m label must be retained/forgotten; found {invalid}")
    forgotten = (result["label"] == "forgotten").astype(int)
    inconsistent = forgotten != (result["post_update_exact_match"] == 0).astype(int)
    if inconsistent.any():
        bad = result.loc[inconsistent, "id"].tolist()[:5]
        raise ValueError(
            f"label disagrees with post_update_exact_match (forgotten iff 0) for IDs {bad}"
        )
    result[TARGET_410M] = forgotten
    return result


def load_410m_labels(path: Path = LABELS_410M_PATH) -> pd.DataFrame:
    return validate_410m_labels(pd.read_csv(path))


def select_410m_cohort(labels: pd.DataFrame) -> pd.DataFrame:
    """Primary cohort: facts answered correctly before the update (no guessable filter)."""
    cohort = labels.loc[labels["baseline_exact_match"] == 1, ["id", TARGET_410M]]
    if cohort.empty:
        raise ValueError("410m cohort is empty")
    return cohort.sort_values("id", kind="stable").reset_index(drop=True)


def check_expected_410m_counts(cohort: pd.DataFrame) -> None:
    n, positives = len(cohort), int(cohort[TARGET_410M].sum())
    if (n, positives) != (EXPECTED_410M_ROWS, EXPECTED_410M_FORGOTTEN):
        raise ValueError(
            f"expected {EXPECTED_410M_ROWS} cohort facts with {EXPECTED_410M_FORGOTTEN} "
            f"forgotten; found {n} with {positives}"
        )


# --------------------------------------------------------------------------
# Feature join
# --------------------------------------------------------------------------


def validate_predictor_names(columns) -> tuple[str, ...]:
    """Predictors must be exactly the 18 Task 5 columns, with no leakage-prone names."""
    columns = tuple(columns)
    flagged = [c for c in columns if c == "id" or any(p in str(c).lower()
                                                     for p in PROHIBITED_PREDICTOR_PARTS)]
    if flagged:
        raise ValueError(f"prohibited predictor columns: {flagged}")
    if columns != PREDICTORS:
        raise ValueError(f"predictors must be exactly the Task 5 set in order: {PREDICTORS}")
    return columns


def validate_feature_table(features: pd.DataFrame) -> pd.DataFrame:
    """Check ids, relation and the 18 source predictor columns of popqa_features."""
    required = ["id", "prop", *FEATURE_RENAMES, *RELATION_FEATURES]
    missing = [c for c in required if c not in features.columns]
    if missing:
        raise ValueError(f"feature table is missing columns: {missing}")
    if features["id"].isna().any():
        raise ValueError("feature table contains missing IDs")
    duplicates = features.loc[features["id"].duplicated(), "id"].unique().tolist()
    if duplicates:
        raise ValueError(f"feature table contains duplicate IDs: {duplicates[:5]}")
    return features


def join_features(cohort: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Attach relation and the 18 Task 5 predictors to the cohort by ID (cohort order kept)."""
    validate_feature_table(features)
    source = features[["id", "prop", *FEATURE_RENAMES, *RELATION_FEATURES]].rename(
        columns={**FEATURE_RENAMES, "prop": "relation"}
    )
    joined = cohort.merge(source, on="id", how="left", validate="one_to_one",
                          indicator=True)
    absent = joined.loc[joined["_merge"] != "both", "id"].tolist()
    if absent:
        raise ValueError(f"{len(absent)} cohort IDs have no feature row: {absent[:5]}")
    joined = joined.drop(columns="_merge")
    for column in PREDICTORS:
        if joined[column].isna().any():
            raise ValueError(f"predictor {column} has missing values")
        try:
            values = pd.to_numeric(joined[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(f"predictor {column} must be numeric") from error
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"predictor {column} must be finite")
        joined[column] = values
    for column in RELATION_FEATURES:
        joined[column] = _binary(joined[column], column)
    onehot = joined[list(RELATION_FEATURES)].to_numpy()
    if not (onehot.sum(axis=1) == 1).all():
        raise ValueError("rel_* indicators must have exactly one 1 per row")
    expected = "rel_" + joined["relation"].astype(str).str.replace(" ", "_", regex=False)
    unknown = sorted(set(expected) - set(RELATION_FEATURES))
    if unknown:
        raise ValueError(f"relations without a rel_* indicator: {unknown}")
    hits = onehot[np.arange(len(joined)), [RELATION_FEATURES.index(n) for n in expected]]
    if not (hits == 1).all():
        raise ValueError("rel_* indicators do not match the relation column")
    return joined.loc[:, ["id", "relation", TARGET_410M, *PREDICTORS]].reset_index(drop=True)


def select_predictors(dataset: pd.DataFrame) -> pd.DataFrame:
    return dataset.loc[:, list(validate_predictor_names(PREDICTORS))].copy()


def load_410m_dataset(
    labels_path: Path = LABELS_410M_PATH,
    features_path: Path = FEATURES_PATH,
    *,
    expect_counts: bool = True,
) -> pd.DataFrame:
    cohort = select_410m_cohort(load_410m_labels(labels_path))
    if expect_counts:
        check_expected_410m_counts(cohort)
    return join_features(cohort, pd.read_csv(features_path))


# --------------------------------------------------------------------------
# 160m / 410m overlap and agreement
# --------------------------------------------------------------------------


def load_160m_labels(path: Path = REAL_DATASET_160M_PATH) -> pd.DataFrame:
    """Frozen 160m labels for the 929 known facts (id, guessable, forgotten_lr1e5)."""
    return load_frozen_dataset(path)[["id", "guessable", TARGET_160M]].copy()


def overlap_sets(
    primary_160m_ids, labeled_160m_ids, labeled_410m_ids
) -> dict[str, int]:
    primary, labeled_160, labeled_410 = set(primary_160m_ids), set(labeled_160m_ids), set(
        labeled_410m_ids)
    if not primary <= labeled_160:
        raise ValueError("the 160m primary population must be a subset of the 160m labeled facts")
    return {
        "n_160m_primary": len(primary),
        "n_160m_labeled": len(labeled_160),
        "n_410m_labeled": len(labeled_410),
        "n_160m_primary_and_410m": len(primary & labeled_410),
        "n_160m_labeled_and_410m": len(labeled_160 & labeled_410),
        "n_only_160m_labeled": len(labeled_160 - labeled_410),
        "n_only_410m": len(labeled_410 - labeled_160),
        "n_160m_primary_not_410m": len(primary - labeled_410),
    }


def label_agreement(
    labels_160m: pd.Series, labels_410m: pd.Series, restrict_to=None
) -> dict[str, float]:
    """Agreement on IDs labeled by both models (optionally restricted); nothing imputed."""
    for name, series in (("160m", labels_160m), ("410m", labels_410m)):
        if series.index.duplicated().any():
            raise ValueError(f"{name} labels have duplicate IDs")
        if series.isna().any() or not series.isin([0, 1]).all():
            raise ValueError(f"{name} labels must be binary with no missing values")
    shared = labels_160m.index.intersection(labels_410m.index)
    if restrict_to is not None:
        shared = shared.intersection(pd.Index(list(restrict_to)))
    shared = shared.sort_values()
    if len(shared) == 0:
        raise ValueError("no IDs are labeled by both models")
    a = labels_160m.loc[shared].to_numpy(dtype=int)
    b = labels_410m.loc[shared].to_numpy(dtype=int)
    kappa = float(cohen_kappa_score(a, b)) if len(np.unique(np.r_[a, b])) > 1 else float("nan")
    return {
        "n_shared": int(len(shared)),
        "both_retained": int(np.sum((a == 0) & (b == 0))),
        "both_forgotten": int(np.sum((a == 1) & (b == 1))),
        "forgotten_160m_retained_410m": int(np.sum((a == 1) & (b == 0))),
        "retained_160m_forgotten_410m": int(np.sum((a == 0) & (b == 1))),
        "raw_agreement": float(np.mean(a == b)),
        "cohen_kappa": kappa,
        "prevalence_160m": float(a.mean()),
        "prevalence_410m": float(b.mean()),
    }


def real_overlap_report(
    labels_160m: pd.DataFrame | None = None, dataset_410m: pd.DataFrame | None = None
) -> dict[str, dict]:
    labels_160m = load_160m_labels() if labels_160m is None else labels_160m
    dataset_410m = load_410m_dataset() if dataset_410m is None else dataset_410m
    primary = labels_160m.loc[labels_160m["guessable"] == 0, "id"]
    y160 = labels_160m.set_index("id")[TARGET_160M]
    y410 = dataset_410m.set_index("id")[TARGET_410M]
    return {
        "sets": overlap_sets(primary, labels_160m["id"], dataset_410m["id"]),
        "agreement_all_shared": label_agreement(y160, y410),
        "agreement_160m_primary": label_agreement(y160, y410, restrict_to=primary),
    }


# --------------------------------------------------------------------------
# Frozen 410m splits (Task 1 splitter)
# --------------------------------------------------------------------------


def make_410m_split(dataset: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Task 1's make_split (rare-relation merge, 70/15/15, label x relation strata)."""
    if isinstance(seed, bool) or seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    ordered = dataset.sort_values("id", kind="stable").reset_index(drop=True)
    compatible = pd.DataFrame({
        "id": ordered["id"].to_numpy(),
        "relation": ordered["relation"].to_numpy(),
        TARGET_160M: ordered[TARGET_410M].to_numpy(),  # name expected by make_split only
    })
    assignments = make_split(compatible, seed)
    validate_410m_split(assignments, dataset)
    return assignments


def validate_410m_split(assignments: pd.DataFrame, dataset: pd.DataFrame) -> None:
    if list(assignments.columns) != ["id", "split"]:
        raise ValueError("split files must have exactly the columns id, split")
    if assignments["id"].isna().any() or assignments["id"].duplicated().any():
        raise ValueError("split IDs must be unique and non-null")
    invalid = sorted(set(assignments["split"].astype(str)) - set(SPLIT_NAMES))
    if invalid or assignments["split"].isna().any():
        raise ValueError(f"split values must be train/val/test; found {invalid}")
    cohort_ids, split_ids = set(dataset["id"]), set(assignments["id"])
    if cohort_ids != split_ids:
        raise ValueError(
            f"split must cover the cohort exactly: {len(cohort_ids - split_ids)} missing, "
            f"{len(split_ids - cohort_ids)} unknown IDs"
        )
    labels = assignments.merge(dataset[["id", TARGET_410M]], on="id", validate="one_to_one")
    for name in SPLIT_NAMES:
        part = labels.loc[labels["split"] == name, TARGET_410M]
        if part.empty or part.nunique() != 2:
            raise ValueError(f"{name} partition must contain both classes")


def write_410m_splits(
    dataset: pd.DataFrame, splits_dir: Path = SPLITS_410M_DIR, *, overwrite: bool = False
) -> dict[int, Path]:
    """Write seed{0,1,2}.csv; refuse to replace a different existing frozen file."""
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for seed in SEEDS:
        assignments = make_410m_split(dataset, seed)
        path = splits_dir / f"seed{seed}.csv"
        if path.exists() and not overwrite:
            existing = pd.read_csv(path)
            if not existing.equals(assignments):
                raise FileExistsError(f"{path} exists with different assignments")
        assignments.to_csv(path, index=False)
        paths[seed] = path
    return paths


@dataclass(frozen=True)
class Split410m:
    seed: int
    indices: FrozenSplitIndices
    train_ids: np.ndarray
    validation_ids: np.ndarray
    test_ids: np.ndarray


def load_410m_split(
    dataset: pd.DataFrame, seed: int, splits_dir: Path = SPLITS_410M_DIR
) -> Split410m:
    """Load a frozen 410m split and map it to dataset rows by ID (never generates)."""
    if isinstance(seed, bool) or seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    path = Path(splits_dir) / f"seed{seed}.csv"
    if not path.exists():
        raise FileNotFoundError(f"frozen 410m split not found: {path}")
    assignments = pd.read_csv(path)
    validate_410m_split(assignments, dataset)
    indices = map_split_indices(dataset, assignments)
    ids = dataset["id"].to_numpy()
    return Split410m(seed, indices, ids[indices.train], ids[indices.validation],
                     ids[indices.test])


def split_summary(dataset: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    merged = assignments.merge(dataset[["id", TARGET_410M]], on="id", validate="one_to_one")
    summary = merged.groupby("split")[TARGET_410M].agg(n="size", forgotten="sum")
    summary["rate"] = summary["forgotten"] / summary["n"]
    return summary.reindex(list(SPLIT_NAMES))


def relation_strata(dataset: pd.DataFrame) -> pd.Series:
    """Task 1 rare-relation groups (MIN_STRATUM) used for stratification."""
    ordered = dataset.sort_values("id", kind="stable")
    groups = merge_rare_relations(ordered[TARGET_410M].to_numpy(), ordered["relation"],
                                  min_stratum=MIN_STRATUM)
    return pd.Series(groups, index=ordered["id"].to_numpy(), name="relation_group")


# --------------------------------------------------------------------------
# Cross-model transfer test set
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TransferTestSet:
    seed: int
    ids: np.ndarray
    labels: np.ndarray
    row_indices: np.ndarray  # positions in the 410m dataset
    n_full_410m_test: int
    n_removed_for_overlap: int

    @property
    def n_transfer_test(self) -> int:
        return len(self.ids)

    @property
    def n_transfer_positive(self) -> int:
        return int(self.labels.sum())

    @property
    def transfer_prevalence(self) -> float:
        return float(self.labels.mean())

    def report(self) -> dict[str, float]:
        return {
            "seed": self.seed,
            "n_full_410m_test": self.n_full_410m_test,
            "n_removed_for_overlap": self.n_removed_for_overlap,
            "n_transfer_test": self.n_transfer_test,
            "n_transfer_positive": self.n_transfer_positive,
            "transfer_prevalence": self.transfer_prevalence,
        }


def load_160m_train_ids(seed: int, splits_dir: Path = SPLITS_160M_KNOWN_DIR) -> set:
    if isinstance(seed, bool) or seed not in SEEDS:
        raise ValueError(f"seed must be one of {SEEDS}")
    assignments = pd.read_csv(Path(splits_dir) / f"seed{seed}.csv")
    if assignments["id"].duplicated().any():
        raise ValueError("160m split contains duplicate IDs")
    return set(assignments.loc[assignments["split"] == "train", "id"])


def build_transfer_test(
    dataset: pd.DataFrame,
    seed: int,
    *,
    splits_410m_dir: Path = SPLITS_410M_DIR,
    splits_160m_dir: Path = SPLITS_160M_KNOWN_DIR,
) -> TransferTestSet:
    """410m test facts for seed s minus that seed's 160m training IDs; 410m labels only."""
    split = load_410m_split(dataset, seed, splits_410m_dir)
    train_160m = load_160m_train_ids(seed, splits_160m_dir)
    test_rows = split.indices.test  # sorted dataset positions: deterministic order
    keep = np.array([fact_id not in train_160m for fact_id in split.test_ids], dtype=bool)
    rows = test_rows[keep]
    return TransferTestSet(
        seed=seed,
        ids=dataset["id"].to_numpy()[rows],
        labels=dataset[TARGET_410M].to_numpy(dtype=int)[rows],
        row_indices=rows,
        n_full_410m_test=len(test_rows),
        n_removed_for_overlap=int((~keep).sum()),
    )


# --------------------------------------------------------------------------
# Predeclared transfer rule (applied to real predictions in a later commit)
# --------------------------------------------------------------------------


def transfer_ratio(cross_auprc: float, same_auprc: float, prevalence_auprc: float) -> float:
    """(cross - prevalence) / (same - prevalence) on the same facts; NaN if undefined.

    A non-positive denominator means the same-model predictor does not beat
    prevalence, so the ratio is undefined (inconclusive), never divided blindly.
    """
    values = (cross_auprc, same_auprc, prevalence_auprc)
    if not all(math.isfinite(float(v)) for v in values):
        return float("nan")
    denominator = float(same_auprc) - float(prevalence_auprc)
    if denominator <= 0:
        return float("nan")
    return (float(cross_auprc) - float(prevalence_auprc)) / denominator


def evaluate_transfer_rule(per_model: dict[str, dict[str, list[float]]]) -> dict[str, object]:
    """Apply the predeclared rule.

    per_model maps model name -> {"cross": [...], "same": [...], "prevalence": [...]}
    (one AUPRC per seed, all scored on that seed's transfer-test facts). Transfer is
    'supported' only if BOTH models beat prevalence on every seed AND have mean ratio
    >= TRANSFER_RATIO_THRESHOLD. Any undefined ratio makes the verdict 'inconclusive'.
    """
    if set(per_model) != set(TRANSFER_MODELS):
        raise ValueError(f"rule needs results for exactly {TRANSFER_MODELS}")
    details, verdicts = {}, []
    for model, scores in per_model.items():
        cross = np.asarray(scores["cross"], dtype=float)
        same = np.asarray(scores["same"], dtype=float)
        prevalence = np.asarray(scores["prevalence"], dtype=float)
        if not (cross.shape == same.shape == prevalence.shape == (len(SEEDS),)):
            raise ValueError(f"{model}: need one value per seed {SEEDS}")
        ratios = np.array([transfer_ratio(c, s, p) for c, s, p in zip(cross, same, prevalence)])
        above = bool(np.all(cross > prevalence))
        if np.isnan(ratios).any():
            verdict = "inconclusive"
        elif above and float(ratios.mean()) >= TRANSFER_RATIO_THRESHOLD:
            verdict = "supported"
        else:
            verdict = "not_supported"
        verdicts.append(verdict)
        details[model] = {"ratios": ratios.tolist(),
                          "mean_ratio": float(np.mean(ratios)) if not np.isnan(ratios).any()
                          else float("nan"),
                          "above_prevalence_all_seeds": above, "verdict": verdict}
    if "inconclusive" in verdicts:
        overall = "inconclusive"
    elif all(v == "supported" for v in verdicts):
        overall = "supported"
    else:
        overall = "not_supported"
    return {"overall": overall, "models": details}


# --------------------------------------------------------------------------
# Commit 2: same-model and cross-model runners
# --------------------------------------------------------------------------

TASK5_METRICS_PATH = ROOT / "results" / "task5_metrics_by_seed.csv"
MODEL_NAMES = TRANSFER_MODELS
METRIC_NAMES = ("auprc", "f1", "recall_at_1", "recall_at_5", "recall_at_10")
METRIC_RECORD_COLUMNS = (
    "seed",
    "model",
    "train_labels",
    "eval_set",
    "n_train",
    "n_test",
    "n_positive",
    "prevalence",
    "auprc",
    "auprc_lift",
    "f1",
    "recall_at_1",
    "recall_at_5",
    "recall_at_10",
)
RECORD_ORDER = (
    ("prevalence", "prevalence", "full_test"),
    ("prevalence", "prevalence", "transfer_test"),
    ("logistic_regression", "410m", "full_test"),
    ("logistic_regression", "410m", "transfer_test"),
    ("logistic_regression", "160m", "transfer_test"),
    ("lightgbm", "410m", "full_test"),
    ("lightgbm", "410m", "transfer_test"),
    ("lightgbm", "160m", "transfer_test"),
)
COMPARISON_COLUMNS = (
    "seed",
    "model",
    "n_transfer_test",
    "n_transfer_positive",
    "same_auprc",
    "cross_auprc",
    "prevalence_auprc",
    "transfer_ratio",
    "cross_minus_same_auprc",
    "cross_minus_prevalence_auprc",
)
SUMMARY_STATS = ("prevalence", "auprc", "auprc_lift", *METRIC_NAMES[1:])
TRANSFER_SUMMARY_COLUMNS = (
    "model",
    "n_seeds",
    "transfer_ratio_mean",
    "transfer_ratio_std",
    "cross_minus_same_auprc_mean",
    "cross_minus_same_auprc_std",
    "cross_minus_prevalence_auprc_mean",
    "n_seeds_cross_above_prevalence",
    "n_seeds_cross_above_same",
)
FINAL_TABLE_COLUMNS = (
    "row_name",
    "row_type",
    "train_labels",
    "eval_labels",
    "eval_set",
    "n_features",
    "auprc_mean",
    "auprc_std",
    "auprc_lift_mean",
    "f1_mean",
    "f1_std",
    "recall_at_10_mean",
    "recall_at_10_std",
    "transfer_ratio_mean",
    "transfer_ratio_std",
    "cross_minus_same_auprc_mean",
)
PRIMARY_ROWS = (
    ("pythia410m_prevalence", "prevalence", "prevalence"),
    ("pythia410m_logistic_regression", "logistic_regression", "410m"),
    ("pythia410m_lightgbm", "lightgbm", "410m"),
    ("pythia160m_to_410m_logistic_regression", "logistic_regression", "160m"),
    ("pythia160m_to_410m_lightgbm", "lightgbm", "160m"),
)
CONTEXT_ROWS = (
    ("pythia160m_task5_logistic_regression", "logistic_regression_full"),
    ("pythia160m_task5_lightgbm", "lightgbm_full"),
)


def _model_factories(overrides=None):
    from src.real_label_classifiers import make_lightgbm_classifier, make_logistic_pipeline

    factories = {"logistic_regression": make_logistic_pipeline,
                 "lightgbm": make_lightgbm_classifier}
    return factories if overrides is None else overrides


def score_metrics(labels, scores) -> dict[str, float]:
    """Task 5 metric set plus descriptive test prevalence and AUPRC lift."""
    from src.evaluation_metrics import evaluate_predictions

    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or labels.ndim != 1 or len(labels) == 0:
        raise ValueError("labels and scores must be equal-length non-empty vectors")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("scores must be finite probabilities in [0, 1]")
    metrics = evaluate_predictions(labels, scores, threshold=0.5, k_values=(1, 5, 10))
    prevalence = float(labels.mean())
    return {
        "n_test": int(len(labels)),
        "n_positive": int(labels.sum()),
        "prevalence": prevalence,
        "auprc": metrics["auprc"],
        "auprc_lift": metrics["auprc"] / prevalence,
        "f1": metrics["f1"],
        "recall_at_1": metrics["recall_at_k"][1],
        "recall_at_5": metrics["recall_at_k"][5],
        "recall_at_10": metrics["recall_at_k"][10],
    }


def predict_risk(model, features: pd.DataFrame) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(features), dtype=float)
    positive = np.flatnonzero(np.asarray(model.classes_) == 1)
    if len(positive) != 1 or probabilities.shape[0] != len(features):
        raise ValueError("model must return one forgotten-class probability per row")
    scores = probabilities[:, positive[0]]
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("predicted probabilities must be finite in [0, 1]")
    return scores


@dataclass(frozen=True)
class SameModelResult:
    model: object
    model_name: str
    seed: int
    split: Split410m
    train_prevalence: float
    test_labels: np.ndarray
    test_scores: np.ndarray
    metrics: dict[str, float]


def run_same_model(
    dataset: pd.DataFrame,
    seed: int,
    model_name: str,
    *,
    splits_dir: Path = SPLITS_410M_DIR,
    model_factories=None,
) -> SameModelResult:
    """Fit on the frozen 410m train partition; score the full 410m test partition only."""
    from src.real_label_classifiers import fit_predict_test_scores

    factories = _model_factories(model_factories)
    if model_name not in MODEL_NAMES:
        raise ValueError(f"model_name must be one of {MODEL_NAMES}")
    split = load_410m_split(dataset, seed, splits_dir)
    features = select_predictors(dataset)
    labels = dataset[TARGET_410M].to_numpy(dtype=int)
    model = factories[model_name](seed)
    scores = fit_predict_test_scores(model, features, labels, split.indices)
    test_labels = labels[split.indices.test]
    return SameModelResult(
        model=model, model_name=model_name, seed=seed, split=split,
        train_prevalence=float(labels[split.indices.train].mean()),
        test_labels=test_labels, test_scores=scores,
        metrics=score_metrics(test_labels, scores),
    )


def prevalence_scores(train_labels, n_rows: int) -> np.ndarray:
    """Constant risk equal to TRAINING prevalence (never test prevalence)."""
    from src.real_label_classifiers import prevalence_test_scores

    return prevalence_test_scores(np.asarray(train_labels, dtype=int), n_rows)


@dataclass(frozen=True)
class SourceModel160m:
    model: object
    model_name: str
    seed: int
    train_ids: np.ndarray
    task5_record: dict[str, object]


def fit_160m_model(
    seed: int,
    model_name: str,
    *,
    dataset_160m: pd.DataFrame | None = None,
    splits_dir: Path = SPLITS_160M_KNOWN_DIR,
    model_factories=None,
) -> SourceModel160m:
    """Task 5 primary model: 285 known facts, frozen 199-fact train partition, 160m labels."""
    from src.real_label_classifiers import (
        evaluate_test_scores,
        fit_predict_test_scores,
        load_frozen_split,
        select_population,
        select_predictor_features,
    )

    factories = _model_factories(model_factories)
    if model_name not in MODEL_NAMES:
        raise ValueError(f"model_name must be one of {MODEL_NAMES}")
    dataset_160m = load_frozen_dataset(REAL_DATASET_160M_PATH) if dataset_160m is None \
        else dataset_160m
    known = select_population(dataset_160m, "known")
    split = load_frozen_split(dataset_160m, "known", seed, splits_dir=Path(splits_dir).parent)
    labels = known[TARGET_160M].to_numpy(dtype=int)
    model = factories[model_name](seed)
    scores = fit_predict_test_scores(model, select_predictor_features(known), labels, split)
    metrics = evaluate_test_scores(labels, split, scores)
    record = {
        "model": model_name, "feature_set": "original", "seed": seed,
        "n_train": len(split.train), "n_validation": len(split.validation),
        "n_test": len(split.test), **metrics,
    }
    return SourceModel160m(model, model_name, seed, known["id"].to_numpy()[split.train], record)


def check_160m_reproduction(
    sources: list[SourceModel160m], task5_metrics: pd.DataFrame | None = None
) -> None:
    """Raise unless refitted 160m models reproduce committed Task 5 frozen-test metrics."""
    from src.final_predictors import compare_with_task5_baseline, task5_baseline_from_frame

    task5_metrics = pd.read_csv(TASK5_METRICS_PATH) if task5_metrics is None else task5_metrics
    rerun = pd.DataFrame([source.task5_record for source in sources])
    compare_with_task5_baseline(rerun, task5_baseline_from_frame(task5_metrics))


def _record(seed, model, train_labels, eval_set, n_train, metrics) -> dict[str, object]:
    return {"seed": seed, "model": model, "train_labels": train_labels,
            "eval_set": eval_set, "n_train": n_train,
            **{k: metrics[k] for k in METRIC_RECORD_COLUMNS[5:]}}


@dataclass
class SeedRun:
    seed: int
    records: list[dict[str, object]]
    comparisons: list[dict[str, object]]
    transfer: TransferTestSet
    same_models: dict[str, SameModelResult]
    sources: dict[str, SourceModel160m]


def run_seed(
    dataset: pd.DataFrame,
    seed: int,
    *,
    dataset_160m: pd.DataFrame | None = None,
    splits_410m_dir: Path = SPLITS_410M_DIR,
    splits_160m_dir: Path = SPLITS_160M_KNOWN_DIR,
    model_factories=None,
) -> SeedRun:
    """All Task 22 evaluations for one seed: A full, B/C/D on identical transfer rows."""
    transfer = build_transfer_test(dataset, seed, splits_410m_dir=splits_410m_dir,
                                   splits_160m_dir=splits_160m_dir)
    features = select_predictors(dataset)
    transfer_features = features.iloc[transfer.row_indices]
    records, comparisons, same_models, sources = [], [], {}, {}

    split = load_410m_split(dataset, seed, splits_410m_dir)
    labels = dataset[TARGET_410M].to_numpy(dtype=int)
    train_labels = labels[split.indices.train]
    full_test_labels = labels[split.indices.test]
    n_train_410m = len(split.indices.train)
    prevalence_full = score_metrics(full_test_labels,
                                    prevalence_scores(train_labels, len(full_test_labels)))
    prevalence_transfer = score_metrics(transfer.labels,
                                        prevalence_scores(train_labels, len(transfer.labels)))
    records += [
        _record(seed, "prevalence", "prevalence", "full_test", n_train_410m, prevalence_full),
        _record(seed, "prevalence", "prevalence", "transfer_test", n_train_410m,
                prevalence_transfer),
    ]

    for model_name in MODEL_NAMES:
        same = run_same_model(dataset, seed, model_name, splits_dir=splits_410m_dir,
                              model_factories=model_factories)
        source = fit_160m_model(seed, model_name, dataset_160m=dataset_160m,
                                splits_dir=splits_160m_dir, model_factories=model_factories)
        if set(source.train_ids) & set(transfer.ids):
            raise ValueError("160m training facts overlap the transfer test set")
        same_transfer = score_metrics(transfer.labels, predict_risk(same.model, transfer_features))
        cross_transfer = score_metrics(transfer.labels,
                                       predict_risk(source.model, transfer_features))
        records += [
            _record(seed, model_name, "410m", "full_test", n_train_410m, same.metrics),
            _record(seed, model_name, "410m", "transfer_test", n_train_410m, same_transfer),
            _record(seed, model_name, "160m", "transfer_test", len(source.train_ids),
                    cross_transfer),
        ]
        same_auprc, cross_auprc = same_transfer["auprc"], cross_transfer["auprc"]
        base_auprc = prevalence_transfer["auprc"]
        comparisons.append({
            "seed": seed, "model": model_name,
            "n_transfer_test": transfer.n_transfer_test,
            "n_transfer_positive": transfer.n_transfer_positive,
            "same_auprc": same_auprc, "cross_auprc": cross_auprc,
            "prevalence_auprc": base_auprc,
            "transfer_ratio": transfer_ratio(cross_auprc, same_auprc, base_auprc),
            "cross_minus_same_auprc": cross_auprc - same_auprc,
            "cross_minus_prevalence_auprc": cross_auprc - base_auprc,
        })
        same_models[model_name], sources[model_name] = same, source
    return SeedRun(seed, records, comparisons, transfer, same_models, sources)


def records_frame(records) -> pd.DataFrame:
    frame = pd.DataFrame(records, columns=METRIC_RECORD_COLUMNS)
    order = {key: index for index, key in enumerate(RECORD_ORDER)}
    frame["_order"] = [order[(m, t, e)] for m, t, e in
                       zip(frame["model"], frame["train_labels"], frame["eval_set"])]
    return (frame.sort_values(["_order", "seed"], kind="stable").drop(columns="_order")
            .reset_index(drop=True))


def comparisons_frame(comparisons) -> pd.DataFrame:
    frame = pd.DataFrame(comparisons, columns=COMPARISON_COLUMNS)
    frame["_order"] = frame["model"].map({m: i for i, m in enumerate(MODEL_NAMES)})
    return (frame.sort_values(["_order", "seed"], kind="stable").drop(columns="_order")
            .reset_index(drop=True))


# ---- aggregation -----------------------------------------------------------


def _sd(values) -> float:
    values = np.asarray(values, dtype=float)
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def aggregate_metrics(records: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample SD (ddof=1) per model/train_labels/eval_set across seeds."""
    keys = ["model", "train_labels", "eval_set"]
    if records.duplicated([*keys, "seed"]).any():
        raise ValueError("metric records contain duplicate seed rows")
    rows = []
    for key, group in records.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        row["n_seeds"] = int(group["seed"].nunique())
        for stat in SUMMARY_STATS:
            row[f"{stat}_mean"] = float(group[stat].mean())
            row[f"{stat}_std"] = _sd(group[stat])
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_transfer(comparisons: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name in MODEL_NAMES:
        group = comparisons.loc[comparisons["model"] == model_name]
        if group.empty:
            raise ValueError(f"no transfer comparisons for {model_name}")
        ratios = group["transfer_ratio"].to_numpy(dtype=float)
        defined = not np.isnan(ratios).any()
        rows.append({
            "model": model_name,
            "n_seeds": int(group["seed"].nunique()),
            "transfer_ratio_mean": float(ratios.mean()) if defined else float("nan"),
            "transfer_ratio_std": _sd(ratios) if defined else float("nan"),
            "cross_minus_same_auprc_mean": float(group["cross_minus_same_auprc"].mean()),
            "cross_minus_same_auprc_std": _sd(group["cross_minus_same_auprc"]),
            "cross_minus_prevalence_auprc_mean":
                float(group["cross_minus_prevalence_auprc"].mean()),
            "n_seeds_cross_above_prevalence":
                int((group["cross_auprc"] > group["prevalence_auprc"]).sum()),
            "n_seeds_cross_above_same": int((group["cross_auprc"] > group["same_auprc"]).sum()),
        })
    return pd.DataFrame(rows, columns=TRANSFER_SUMMARY_COLUMNS)


def transfer_verdict(comparisons: pd.DataFrame) -> dict[str, object]:
    """Apply the predeclared rule to per-seed transfer-test AUPRCs."""
    per_model = {}
    for model_name in MODEL_NAMES:
        group = comparisons.loc[comparisons["model"] == model_name].sort_values("seed")
        if list(group["seed"]) != list(SEEDS):
            raise ValueError(f"{model_name} comparisons must cover seeds {SEEDS}")
        per_model[model_name] = {"cross": group["cross_auprc"].tolist(),
                                 "same": group["same_auprc"].tolist(),
                                 "prevalence": group["prevalence_auprc"].tolist()}
    return evaluate_transfer_rule(per_model)


# ---- final table -----------------------------------------------------------


def task5_context_rows(task5_metrics: pd.DataFrame) -> list[dict[str, object]]:
    """Committed Task 5 160m frozen-test results (a different evaluation population).

    The Task 5 prevalence model's AUPRC equals each seed's test prevalence, so it
    gives the per-seed denominator for AUPRC lift.
    """
    known = task5_metrics.loc[task5_metrics["population"] == "known"].set_index(["model", "seed"])
    rows = []
    for row_name, task5_model in CONTEXT_ROWS:
        values = known.loc[task5_model].sort_index()
        prevalence = known.loc["prevalence"].sort_index()["auprc"]
        rows.append({
            "row_name": row_name, "row_type": "context_different_population",
            "train_labels": "160m", "eval_labels": "160m", "eval_set": "task5_160m_test",
            "n_features": len(PREDICTORS),
            "auprc_mean": float(values["auprc"].mean()), "auprc_std": _sd(values["auprc"]),
            "auprc_lift_mean": float((values["auprc"] / prevalence).mean()),
            "f1_mean": float(values["f1"].mean()), "f1_std": _sd(values["f1"]),
            "recall_at_10_mean": float(values["recall_at_10"].mean()),
            "recall_at_10_std": _sd(values["recall_at_10"]),
            "transfer_ratio_mean": np.nan, "transfer_ratio_std": np.nan,
            "cross_minus_same_auprc_mean": np.nan,
        })
    return rows


def build_final_table(
    metric_summary: pd.DataFrame,
    transfer_summary: pd.DataFrame,
    task5_metrics: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Five primary rows, all on transfer_test facts; optional Task 5 context rows."""
    indexed = metric_summary.set_index(["model", "train_labels", "eval_set"])
    transfer = transfer_summary.set_index("model")
    rows = []
    for row_name, model, train_labels in PRIMARY_ROWS:
        stats = indexed.loc[(model, train_labels, "transfer_test")]
        is_cross = train_labels == "160m"
        rows.append({
            "row_name": row_name, "row_type": "primary", "train_labels": train_labels,
            "eval_labels": "410m", "eval_set": "transfer_test",
            "n_features": 0 if model == "prevalence" else len(PREDICTORS),
            "auprc_mean": stats["auprc_mean"], "auprc_std": stats["auprc_std"],
            "auprc_lift_mean": stats["auprc_lift_mean"],
            "f1_mean": stats["f1_mean"], "f1_std": stats["f1_std"],
            "recall_at_10_mean": stats["recall_at_10_mean"],
            "recall_at_10_std": stats["recall_at_10_std"],
            "transfer_ratio_mean": transfer.loc[model, "transfer_ratio_mean"] if is_cross
            else np.nan,
            "transfer_ratio_std": transfer.loc[model, "transfer_ratio_std"] if is_cross
            else np.nan,
            "cross_minus_same_auprc_mean":
                transfer.loc[model, "cross_minus_same_auprc_mean"] if is_cross else np.nan,
        })
    if task5_metrics is not None:
        rows += task5_context_rows(task5_metrics)
    return pd.DataFrame(rows, columns=FINAL_TABLE_COLUMNS)


# --------------------------------------------------------------------------
# Commit 3: experiment, validation, summary and outputs
# --------------------------------------------------------------------------

RESULTS_DIR = ROOT / "results"
TASK22_OUTPUT_NAMES = {
    "metrics_by_seed": "task22_metrics_by_seed.csv",
    "final_table": "task22_final_table.csv",
    "summary_markdown": "task22_summary.md",
}
GRAPHSAGE_DEFERRAL_STATEMENT = (
    "GraphSAGE was deferred: Tasks 13 and 17 found no measurable advantage from graph "
    "topology, so Task 22 prioritized the required Logistic Regression / LightGBM "
    "same-model and cross-model comparison."
)


@dataclass
class Task22Outputs:
    records: pd.DataFrame
    comparisons: pd.DataFrame
    metric_summary: pd.DataFrame
    transfer_summary: pd.DataFrame
    final_table: pd.DataFrame
    verdict: dict[str, object]
    overlap: dict[str, dict]
    transfer_sets: list[dict[str, float]]
    prevalence_160m_primary: float
    prevalence_410m: float


def validate_records(records: pd.DataFrame, transfer_sets: list[dict[str, float]]) -> None:
    """Coverage, uniqueness, finiteness, test counts and lift for the per-seed records."""
    if tuple(records.columns) != METRIC_RECORD_COLUMNS:
        raise ValueError("metric records do not match the approved schema")
    expected = {(s, *key) for s in SEEDS for key in RECORD_ORDER}
    found = set(zip(records["seed"], records["model"], records["train_labels"],
                    records["eval_set"]))
    if found != expected or len(records) != len(expected):
        raise ValueError("metric records must contain exactly the 8 evaluations x 3 seeds")
    numeric = records[list(METRIC_RECORD_COLUMNS[4:])].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("metric records must be finite")
    if not np.allclose(records["auprc_lift"], records["auprc"] / records["prevalence"]):
        raise ValueError("auprc_lift must equal auprc / evaluation prevalence")
    sizes = {t["seed"]: (t["n_transfer_test"], t["n_transfer_positive"]) for t in transfer_sets}
    for row in records.itertuples(index=False):
        if row.eval_set == "transfer_test" and (row.n_test, row.n_positive) != sizes[row.seed]:
            raise ValueError(f"seed {row.seed} {row.model}: wrong transfer-test size")
    if not records.equals(records_frame(records.to_dict("records"))):
        raise ValueError("metric records are not in the deterministic order")


def run_task22_experiment(
    dataset: pd.DataFrame | None = None,
    *,
    dataset_160m: pd.DataFrame | None = None,
    task5_metrics: pd.DataFrame | None = None,
    splits_410m_dir: Path = SPLITS_410M_DIR,
    splits_160m_dir: Path = SPLITS_160M_KNOWN_DIR,
    model_factories=None,
) -> Task22Outputs:
    """Run all seeds, verify the 160m source models, and build every Task 22 table."""
    dataset = load_410m_dataset() if dataset is None else dataset
    dataset_160m = (load_frozen_dataset(REAL_DATASET_160M_PATH) if dataset_160m is None
                    else dataset_160m)
    task5_metrics = pd.read_csv(TASK5_METRICS_PATH) if task5_metrics is None else task5_metrics
    runs = [run_seed(dataset, seed, dataset_160m=dataset_160m, splits_410m_dir=splits_410m_dir,
                     splits_160m_dir=splits_160m_dir, model_factories=model_factories)
            for seed in SEEDS]
    check_160m_reproduction([run.sources[m] for run in runs for m in MODEL_NAMES],
                            task5_metrics)
    records = records_frame([r for run in runs for r in run.records])
    transfer_sets = [run.transfer.report() for run in runs]
    validate_records(records, transfer_sets)
    comparisons = comparisons_frame([c for run in runs for c in run.comparisons])
    metric_summary = aggregate_metrics(records)
    transfer_summary = aggregate_transfer(comparisons)
    labels_160m = dataset_160m[["id", "guessable", TARGET_160M]]
    known_160m = labels_160m.loc[labels_160m["guessable"] == 0, TARGET_160M]
    return Task22Outputs(
        records=records,
        comparisons=comparisons,
        metric_summary=metric_summary,
        transfer_summary=transfer_summary,
        final_table=build_final_table(metric_summary, transfer_summary, task5_metrics),
        verdict=transfer_verdict(comparisons),
        overlap=real_overlap_report(labels_160m=labels_160m, dataset_410m=dataset),
        transfer_sets=transfer_sets,
        prevalence_160m_primary=float(known_160m.mean()),
        prevalence_410m=float(dataset[TARGET_410M].mean()),
    )


def _pm(mean: float, std: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


MODEL_TITLES = {"logistic_regression": "Logistic Regression", "lightgbm": "LightGBM"}
ROW_TITLES = {
    "pythia410m_prevalence": "410m prevalence baseline",
    "pythia410m_logistic_regression": "410m same-model Logistic Regression",
    "pythia410m_lightgbm": "410m same-model LightGBM",
    "pythia160m_to_410m_logistic_regression": "160m → 410m Logistic Regression",
    "pythia160m_to_410m_lightgbm": "160m → 410m LightGBM",
    "pythia160m_task5_logistic_regression": "Context: 160m Task 5 Logistic Regression",
    "pythia160m_task5_lightgbm": "Context: 160m Task 5 LightGBM",
}


def build_summary_markdown(outputs: Task22Outputs) -> str:
    summary = outputs.metric_summary.set_index(["model", "train_labels", "eval_set"])
    transfer = outputs.transfer_summary.set_index("model")
    sets = outputs.overlap["sets"]
    shared = outputs.overlap["agreement_all_shared"]
    primary_shared = outputs.overlap["agreement_160m_primary"]
    sizes = ", ".join(f"seed {t['seed']}: {t['n_transfer_test']} facts / "
                      f"{t['n_transfer_positive']} forgotten" for t in outputs.transfer_sets)
    lines = [
        "# Task 22: forgetting-risk predictors on Pythia-410m",
        "",
        "Same-model: Task 5 Logistic Regression and LightGBM (unchanged settings, original 18 "
        "predictors) trained on the 410m labels of the frozen `results/splits/pythia410m` train "
        "partitions. Cross-model: the Task 5 160m models (285-fact population, frozen 199-fact "
        "train partitions, 160m labels; reproduce committed Task 5 metrics exactly) scored "
        "against 410m labels. Mean ± sample SD over seeds 0, 1, 2.",
        "",
        "## Data shift",
        "",
        f"- 410m known facts: {sets['n_410m_labeled']:,}; 410m forgetting prevalence "
        f"{outputs.prevalence_410m:.3f}, versus {outputs.prevalence_160m_primary:.2f} in the "
        f"160m primary population (285 facts).",
        f"- {sets['n_160m_labeled_and_410m']} labeled facts are shared by both models "
        f"({sets['n_160m_primary_and_410m']} of the 285 primary 160m facts). On the shared "
        f"facts, raw agreement is {shared['raw_agreement']:.3f} but Cohen's κ = "
        f"{shared['cohen_kappa']:.3f} (κ = {primary_shared['cohen_kappa']:.3f} on the primary "
        f"overlap): whether 160m forgot a fact says essentially nothing about whether 410m did.",
        f"- Transfer test sets (410m test partition minus that seed's 160m training facts): "
        f"{sizes}. Every primary row below is scored on exactly these facts.",
        "",
        "## Results (transfer-test facts)",
        "",
        "| Model | AUPRC | AUPRC lift | F1 | Recall@10 | Transfer ratio | Cross − same AUPRC |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in outputs.final_table.itertuples(index=False):
        ratio = ("—" if pd.isna(row.transfer_ratio_mean)
                 else _pm(row.transfer_ratio_mean, row.transfer_ratio_std, 2))
        delta = "—" if pd.isna(row.cross_minus_same_auprc_mean) else \
            f"{row.cross_minus_same_auprc_mean:+.3f}"
        lines.append(f"| {ROW_TITLES[row.row_name]} | {_pm(row.auprc_mean, row.auprc_std)} | "
                     f"{row.auprc_lift_mean:.2f} | {_pm(row.f1_mean, row.f1_std)} | "
                     f"{_pm(row.recall_at_10_mean, row.recall_at_10_std)} | {ratio} | {delta} |")
    lines += [
        "",
        "Context rows are Task 5's 160m results on the 160m test sets: a different population "
        "with prevalence about 0.54, so compare their AUPRC lift, not raw AUPRC, with the "
        "410m rows. The prevalence baseline scores every fact with the 410m training "
        "prevalence; its AUPRC equals the test prevalence and is the meaningful reference. Its "
        "F1 at threshold 0.5 is uninformative (training prevalence is below 0.5, so nothing is "
        "flagged) and its recall@k is arbitrary under tied constant scores. "
        "`task22_metrics_by_seed.csv` has 8 rows per seed: the 7 evaluations above plus a "
        "prevalence row on the full 410m test set, the reference for the full-test same-model "
        "rows.",
        "",
        "## Same-model 410m",
        "",
    ]
    for model in MODEL_NAMES:
        full = summary.loc[(model, "410m", "full_test")]
        part = summary.loc[(model, "410m", "transfer_test")]
        beats = outputs.comparisons.loc[outputs.comparisons["model"] == model]
        n_beat = int((beats["same_auprc"] > beats["prevalence_auprc"]).sum())
        lines.append(
            f"- {MODEL_TITLES[model]}: full test AUPRC {_pm(full['auprc_mean'], full['auprc_std'])} "
            f"(lift {full['auprc_lift_mean']:.2f}); transfer test "
            f"{_pm(part['auprc_mean'], part['auprc_std'])} (lift {part['auprc_lift_mean']:.2f}), "
            f"above prevalence on {n_beat}/3 seeds.")
    lines += ["", "## Cross-model transfer (160m → 410m)", ""]
    for model in MODEL_NAMES:
        cross = summary.loc[(model, "160m", "transfer_test")]
        t = transfer.loc[model]
        lines.append(
            f"- {MODEL_TITLES[model]}: AUPRC {_pm(cross['auprc_mean'], cross['auprc_std'])} "
            f"(lift {cross['auprc_lift_mean']:.2f}); cross − same "
            f"{_pm(t['cross_minus_same_auprc_mean'], t['cross_minus_same_auprc_std'])}; transfer "
            f"ratio {_pm(t['transfer_ratio_mean'], t['transfer_ratio_std'], 2)}; above prevalence "
            f"on {int(t['n_seeds_cross_above_prevalence'])}/3 seeds; above the same-model "
            f"predictor on {int(t['n_seeds_cross_above_same'])}/3 seeds.")
    verdict = outputs.verdict["overall"]
    verdict_text = {"supported": "SUPPORTED", "not_supported": "NOT SUPPORTED",
                    "inconclusive": "INCONCLUSIVE"}[verdict]
    lines += [
        "",
        "## Verdict",
        "",
        f"**Transfer: {verdict_text}.** Predeclared rule: transfer is supported only if both "
        f"Logistic Regression and LightGBM score above the prevalence baseline on all 3 seeds "
        f"and have mean transfer ratio ≥ {TRANSFER_RATIO_THRESHOLD}, where transfer ratio = "
        "(cross − prevalence) / (same − prevalence) on the same facts; an undefined ratio "
        "(same-model not above prevalence) makes the result inconclusive.",
        "",
        "## Interpretation",
        "",
        interpretation_paragraph(outputs),
        "",
        "## Limitations",
        "",
        "- Only 3 frozen split seeds; no statistical-significance claim is made.",
        f"- Strong prevalence shift (about {outputs.prevalence_160m_primary:.2f} for 160m primary "
        f"vs {outputs.prevalence_410m:.2f} for 410m), which also moves fixed-threshold F1.",
        "- The 160m models train on 199 facts versus 866 for the 410m models.",
        "- Cross-model test sets are small (about 160 facts and 25 forgotten per seed).",
        "- No 410m guessable filter: Task 1's rule needs the model's full pre-update predictions "
        "on all 13,059 facts, which were not available, so the 410m cohort is all 1,238 "
        "baseline-correct facts (the analogue of Task 5's `all` population, not its 285).",
        f"- {GRAPHSAGE_DEFERRAL_STATEMENT}",
        "",
    ]
    return "\n".join(lines)


def write_task22_outputs(outputs: Task22Outputs, output_dir: Path = RESULTS_DIR) -> dict[str, Path]:
    """Write exactly the three approved Task 22 artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {key: output_dir / name for key, name in TASK22_OUTPUT_NAMES.items()}
    outputs.records.to_csv(paths["metrics_by_seed"], index=False)
    outputs.final_table.to_csv(paths["final_table"], index=False)
    paths["summary_markdown"].write_text(build_summary_markdown(outputs), encoding="utf-8")
    return paths


def interpretation_paragraph(outputs: Task22Outputs) -> str:
    transfer = outputs.transfer_summary.set_index("model")
    ratios = {m: transfer.loc[m, "transfer_ratio_mean"] for m in MODEL_NAMES}
    better = max(MODEL_NAMES, key=lambda m: (-np.inf if np.isnan(ratios[m]) else ratios[m]))
    if outputs.verdict["overall"] == "supported":
        return (
            "The 160m-trained predictors retained, on average, "
            + " and ".join(f"{ratios[m]:.0%} ({MODEL_TITLES[m]})" for m in MODEL_NAMES)
            + " of the same-model predictors' AUPRC gain over prevalence on unseen 410m facts, "
            "so the forgetting-risk signal carries across model sizes. Because individual labels "
            "barely agree between the models, the transferred signal is likely relation-level "
            "risk rather than fact-specific forgetting.")
    if outputs.verdict["overall"] == "inconclusive":
        return ("The same-model 410m predictor did not beat prevalence on every seed, so the "
                "transfer ratio is undefined and the cross-model result cannot be judged.")
    details = outputs.verdict["models"]
    parts = []
    for m in MODEL_NAMES:
        above = details[m]["above_prevalence_all_seeds"]
        meets = ratios[m] >= TRANSFER_RATIO_THRESHOLD
        status = ("meets both criteria" if above and meets else
                  "beats prevalence on every seed but falls short of the ratio threshold"
                  if above else "does not beat prevalence on every seed")
        parts.append(f"{MODEL_TITLES[m]} retains {ratios[m]:.0%} of the same-model AUPRC gain "
                     f"over prevalence on average and {status}")
    per_seed = outputs.transfer_summary.set_index("model")["transfer_ratio_std"]
    n_above_same = int(transfer["n_seeds_cross_above_same"].sum())
    above_same_text = ("no 160m-trained model beat the same-model 410m predictor on any seed"
                       if n_above_same == 0 else
                       f"160m-trained models beat the same-model 410m predictor in "
                       f"{n_above_same} of 6 model-seed comparisons")
    return (
        "Forgetting risk is predictable within Pythia-410m, and 160m-trained predictors "
        "recover part of that signal on unseen 410m facts: " + "; ".join(parts) + ". Because "
        "the predeclared rule requires both models to pass, transfer is not supported "
        f"({MODEL_TITLES[better]} transfers better). The per-seed ratios vary widely "
        f"(SD {per_seed.min():.2f}–{per_seed.max():.2f}), and {above_same_text}. "
        "Combined with near-zero fact-level label "
        "agreement (κ ≈ "
        f"{outputs.overlap['agreement_all_shared']['cohen_kappa']:.3f}), this suggests that "
        "coarse relation-level risk may generalize across model sizes while which individual "
        "facts are forgotten does not.")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 22: Pythia-410m predictors.")
    parser.add_argument("--write-splits", action="store_true")
    parser.add_argument("--run-experiment", action="store_true")
    args = parser.parse_args()
    dataset = load_410m_dataset()
    if args.write_splits:
        for seed, path in write_410m_splits(dataset).items():
            print(f"Saved {path}")
    if args.run_experiment:
        outputs = run_task22_experiment(dataset)
        paths = write_task22_outputs(outputs)
        print(outputs.final_table.to_string(index=False))
        print(f"Transfer verdict: {outputs.verdict['overall']}")
        for path in paths.values():
            print(f"Saved {path}")
        return
    report = real_overlap_report(dataset_410m=dataset)
    for name, values in report.items():
        print(name, values)


if __name__ == "__main__":
    main()
