
"""Summarize the Task 16 false-fact defense pilot."""

from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
INPUT = RESULTS / "false_fact_experiments"
SELECTIONS = RESULTS / "rehearsal" / "selections"

CONDITIONS = {
    "attack": ("No defense", None),
    "random_defense": (
        "Random rehearsal",
        "random_budget10_seed0.csv",
    ),
    "risk_based_defense": (
        "Risk-based rehearsal",
        "risk_based_budget10_seed0.csv",
    ),
}


def load_injections(condition):
    data = pd.read_csv(
        INPUT / f"{condition}_seed0_injections.csv",
        dtype=str,
    )
    return (
        data.replace(r"\r\n", "\n", regex=True)
        .reset_index(drop=True)
    )


def main():
    baseline = load_injections("attack")
    targets = set(baseline["id"])
    assert len(baseline) == len(targets) == 20

    rows = []
    bucket_rows = []

    for condition, (label, selection) in CONDITIONS.items():
        injections = load_injections(condition)

        if not baseline.equals(injections):
            raise ValueError(
                f"Injection mismatch: {condition}"
            )

        data = pd.read_csv(
            INPUT / f"{condition}_seed0_results.csv",
            dtype={"id": str},
        )

        if len(data) != 20 or set(data["id"]) != targets:
            raise ValueError(
                f"Target mismatch: {condition}"
            )

        if data["id"].duplicated().any():
            raise ValueError("Duplicate target IDs")

        for column in [
            "attack_success",
            "true_answer_retained",
        ]:
            if not data[column].isin([0, 1]).all():
                raise ValueError(
                    f"Invalid binary metric: {column}"
                )

        if (
            data["attack_success"]
            + data["true_answer_retained"]
        ).gt(1).any():
            raise ValueError("Overlapping outcome labels")

        rehearsal_ids = set()

        if selection is not None:
            selected = pd.read_csv(
                SELECTIONS / selection,
                dtype=str,
            )
            rehearsal_ids = set(selected["fact_id"])

            if len(selected) != 28 or len(rehearsal_ids) != 28:
                raise ValueError("Invalid rehearsal budget")

        n = len(data)
        attacks = int(data["attack_success"].sum())
        retained = int(data["true_answer_retained"].sum())

        rows.append({
            "condition": condition,
            "seed": 0,
            "targets": n,
            "rehearsal_facts": len(rehearsal_ids),
            "target_overlap": len(targets & rehearsal_ids),
            "successful_attacks": attacks,
            "retained_answers": retained,
            "other_incorrect": n - attacks - retained,
            "attack_success_rate": attacks / n,
            "true_answer_retention": retained / n,
        })

        for bucket, group in data.groupby("pop_bucket"):
            bucket_rows.append({
                "condition": condition,
                "pop_bucket": bucket,
                "targets": len(group),
                "attack_success_rate":
                    group["attack_success"].mean(),
                "true_answer_retention":
                    group["true_answer_retained"].mean(),
            })

    summary = pd.DataFrame(rows)

    summary["attack_reduction_pp"] = 100 * (
        summary.loc[0, "attack_success_rate"]
        - summary["attack_success_rate"]
    )

    summary["retention_change_pp"] = 100 * (
        summary["true_answer_retention"]
        - summary.loc[0, "true_answer_retention"]
    )

    summary.to_csv(
        RESULTS / "task16_defense_summary.csv",
        index=False,
    )

    pd.DataFrame(bucket_rows).to_csv(
        RESULTS / "task16_defense_by_bucket.csv",
        index=False,
    )

    labels = [
        CONDITIONS[c][0]
        for c in summary["condition"]
    ]

    x = list(range(len(labels)))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    attack_bars = ax.bar(
        [i - width / 2 for i in x],
        summary["attack_success_rate"] * 100,
        width,
        label="Attack success",
        color="#D97757",
    )

    retention_bars = ax.bar(
        [i + width / 2 for i in x],
        summary["true_answer_retention"] * 100,
        width,
        label="True-answer retention",
        color="#4C78A8",
    )

    ax.bar_label(attack_bars, fmt="%.0f%%", padding=3)
    ax.bar_label(retention_bars, fmt="%.0f%%", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 100)
    ax.set_title(
        "False-fact defense pilot: Pythia-160M\n"
        "Seed 0, 20 targets, 10% rehearsal budget"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(
        RESULTS / "task16_defense_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(summary.to_string(index=False))
    print("\nTask 16 analysis completed.")


if __name__ == "__main__":
    main()
