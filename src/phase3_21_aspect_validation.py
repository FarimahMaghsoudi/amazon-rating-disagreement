"""Replicate Phase 2 aspect associations on held-out reviews."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase2_10_within_product_aspects import COMPILED
from phase3_08_benchmark import ROOT, load_data


REPORT_DIR = ROOT / "reports/phase3"
FIGURE_DIR = ROOT / "figures/phase3"

PREDICTIONS = ROOT / "data/processed/phase3_test_predictions.csv"

PHASE2_RESULTS = (
    ROOT / "reports/phase2/aspect_within_product_summary.csv"
)

KEYS = ["review_id", "parent_asin", "category", "rating"]
ASPECTS = list(COMPILED)


def add_aspects(data):
    data = data.copy()

    texts = data["text_prepared"]

    for aspect, pattern in COMPILED.items():
        scan_texts = texts

        if aspect == "service_returns":
            scan_texts = texts.str.replace(
                r"\bin\s+return\s+for\b",
                " ",
                regex=True,
                case=False,
            )

        data[aspect] = (
            scan_texts.str.contains(pattern, na=False)
            .astype(int)
        )

    return data


def replicate_aspect_gaps(data):
    reviews = data.loc[data["rating"] != 3].copy()

    reviews["polarity"] = np.where(
        reviews["rating"] <= 2,
        "negative",
        "positive",
    )

    rates = reviews.groupby(
        ["category", "parent_asin", "polarity"]
    )[ASPECTS].mean().unstack("polarity")

    paired = rates.dropna()

    gaps = (
        paired.xs("negative", axis=1, level=1)
        - paired.xs("positive", axis=1, level=1)
    ) * 100

    rows = []

    groups = [("ALL", gaps)] + list(
        gaps.groupby(level="category")
    )

    for scope, group in groups:
        for aspect in ASPECTS:
            rows.append({
                "scope": scope,
                "aspect": aspect,
                "eligible_products_phase3": len(group),
                "phase3_gap_pp": group[aspect].mean(),
            })

    phase3 = pd.DataFrame(rows)

    phase2 = pd.read_csv(PHASE2_RESULTS)[
        ["scope", "aspect", "eligible_products", "mean_gap_pp"]
    ].rename(columns={
        "eligible_products": "eligible_products_phase2",
        "mean_gap_pp": "phase2_gap_pp",
    })

    comparison = phase3.merge(
        phase2,
        on=["scope", "aspect"],
        validate="one_to_one",
    )

    comparison["same_direction"] = (
        np.sign(comparison["phase2_gap_pp"])
        == np.sign(comparison["phase3_gap_pp"])
    )

    return comparison


def analyze_aspect_errors(data):
    rows = []

    for aspect in ASPECTS:
        for present in [0, 1]:
            group = data.loc[data[aspect] == present]

            if group.empty:
                continue

            for model in ["text_only", "fusion", "fusion_matched"]:
                error = (group[model] - group["rating"]).abs()

                rows.append({
                    "aspect": aspect,
                    "aspect_present": bool(present),
                    "model": model,
                    "reviews": len(group),
                    "products": group["parent_asin"].nunique(),
                    "accuracy": (error == 0).mean(),
                    "mae": error.mean(),
                    "severe_error_rate": (error >= 2).mean(),
                })

    return pd.DataFrame(rows)


def plot_replication(comparison):
    overall = comparison.loc[
        comparison["scope"] == "ALL"
    ].set_index("aspect").sort_values("phase2_gap_pp")

    table = overall[
        ["phase2_gap_pp", "phase3_gap_pp"]
    ].copy()

    table.columns = ["Phase 2", "Phase 3 Test"]

    ax = table.plot(
        kind="barh",
        figsize=(10, 6),
        color=["#94a3b8", "#377eb8"],
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_title("Replication of Within-product Aspect Associations")
    ax.set_xlabel("Negative minus Positive Mention Rate (pp)")
    ax.set_ylabel("Aspect")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "aspect_replication.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


def main():
    features = load_data()

    features = features.loc[
        features["split"] == "test",
        KEYS + ["text_prepared"],
    ]

    predictions = pd.read_csv(PREDICTIONS)

    data = predictions.merge(
        features,
        on=KEYS,
        validate="one_to_one",
    )

    if len(data) != len(predictions):
        raise ValueError("Prediction and text rows do not match.")

    data = add_aspects(data)

    comparison = replicate_aspect_gaps(data)
    errors = analyze_aspect_errors(data)

    comparison.to_csv(
        REPORT_DIR / "aspect_replication.csv",
        index=False,
    )

    errors.to_csv(
        REPORT_DIR / "aspect_error_summary.csv",
        index=False,
    )

    plot_replication(comparison)

    print("Phase 2 vs Phase 3 aspect comparison:")
    print(comparison.loc[
        comparison["scope"] == "ALL"
    ].round(4).to_string(index=False))

    print("\nDirection consistency:")
    print(
        comparison.groupby("scope")["same_direction"]
        .agg(["sum", "count"])
    )

    print("\nSelected model errors by aspect:")
    print(errors.loc[
        errors["model"] == "text_only"
    ].round(4).to_string(index=False))

    print("\nAspect validation completed.")


if __name__ == "__main__":
    main()