"""Descriptive error analysis across review and product subgroups."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score

from phase3_08_benchmark import ROOT, LABELS, load_data
from phase3_16_error_analysis import analyze_errors


REPORT_DIR = ROOT / "reports/phase3"
FIGURE_DIR = ROOT / "figures/phase3"

PREDICTIONS = ROOT / "data/processed/phase3_test_predictions.csv"

MODELS = ["text_only", "fusion", "fusion_matched"]

KEYS = ["review_id", "parent_asin", "category", "rating"]

SUBGROUPS = [
    "review_length",
    "purchase_status",
    "price_status",
    "price_band",
    "description_status",
    "product_features_status",
]


def build_subgroups(data):
    data = data.copy()

    words = data["text_prepared"].str.split().str.len()

    data["review_length"] = pd.cut(
        words,
        bins=[-1, 10, 30, 100, np.inf],
        labels=["0-10", "11-30", "31-100", "101+"],
    )

    data["purchase_status"] = data["verified_purchase_flag"].map({
        0: "Unverified",
        1: "Verified",
    })

    data["price_status"] = data["price_missing"].map({
        0: "Available",
        1: "Missing",
    })

    data["price_band"] = pd.cut(
        data["product_price"],
        bins=[-np.inf, 25, 100, np.inf],
        labels=["Under 25", "25-99.99", "100+"],
        right=False,
    ).astype(object).fillna("Missing")

    data["description_status"] = data[
        "product_description_missing"
    ].map({0: "Available", 1: "Missing"})

    data["product_features_status"] = data[
        "product_features_missing"
    ].map({0: "Available", 1: "Missing"})

    return data


def analyze_subgroups(data):
    rows = []

    for subgroup in SUBGROUPS:
        for name, group in data.groupby(subgroup, observed=True):
            actual = group["rating"].to_numpy()
            products = group["parent_asin"].nunique()

            low_support = (
                len(group) < 100
                or products < 20
                or len(np.unique(actual)) < 5
            )

            for model in MODELS:
                predicted = group[model].to_numpy()

                rows.append({
                    "feature": subgroup,
                    "group": str(name),
                    "model": model,
                    "reviews": len(group),
                    "products": products,
                    "rating_classes": len(np.unique(actual)),
                    "low_support": low_support,
                    "macro_f1": f1_score(
                        actual,
                        predicted,
                        labels=LABELS,
                        average="macro",
                        zero_division=0,
                    ),
                    "mae": np.abs(predicted - actual).mean(),
                    **analyze_errors(actual, predicted),
                })

    return pd.DataFrame(rows)


def plot_subgroups(results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    settings = [
        ("review_length", ["0-10", "11-30", "31-100", "101+"], "Review Length"),
        ("price_band", ["Under 25", "25-99.99", "100+", "Missing"], "Product Price"),
    ]

    for ax, (feature, order, title) in zip(axes, settings):
        table = results.loc[
            (results["feature"] == feature)
            & results["model"].isin(["text_only", "fusion"])
            & ~results["low_support"]
        ].pivot(
            index="group",
            columns="model",
            values="macro_f1",
        ).reindex(order)

        table = table.reindex(columns=["text_only", "fusion"])
        table.columns = ["Text-only", "Fusion"]

        table.plot(
            kind="bar",
            ax=ax,
            color=["#4daf4a", "#984ea3"],
            rot=0,
        )

        ax.set_title(title)
        ax.set_ylabel("Macro-F1")
        ax.set_xlabel("")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)

        low_groups = results.loc[
            (results["feature"] == feature)
            & (results["model"] == "text_only")
            & results["low_support"]
        ]

        for group in low_groups.itertuples():
            if group.group in order:
                ax.text(
                    order.index(group.group),
                    0.05,
                    f"Low support\n{group.products} products",
                    ha="center",
                    fontsize=9,
                    color="dimgray",
                )
                
    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "subgroup_error_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    features = load_data()
    features = features.loc[features["split"] == "test"]

    predictions = pd.read_csv(PREDICTIONS)

    data = predictions.merge(
        features,
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(predictions):
        raise ValueError("Prediction and feature rows do not match.")

    data = build_subgroups(data)
    results = analyze_subgroups(data)

    results.to_csv(
        REPORT_DIR / "subgroup_error_metrics.csv",
        index=False,
    )

    plot_subgroups(results)

    print(
        results.loc[
            results["model"].isin(["text_only", "fusion"]),
            [
                "feature", "group", "model",
                "reviews", "products", "macro_f1",
                "mae", "severe_error_rate", "low_support",
            ],
        ].round(4).to_string(index=False)
    )

    print("\nSubgroup error analysis completed.")


if __name__ == "__main__":
    main()