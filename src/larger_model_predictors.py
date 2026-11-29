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
# CLI
# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 22 Commit 1: frozen 410m splits.")
    parser.add_argument("--write-splits", action="store_true")
    args = parser.parse_args()
    dataset = load_410m_dataset()
    if args.write_splits:
        for seed, path in write_410m_splits(dataset).items():
            print(f"Saved {path}")
    report = real_overlap_report(dataset_410m=dataset)
    for name, values in report.items():
        print(name, values)


if __name__ == "__main__":
    main()
