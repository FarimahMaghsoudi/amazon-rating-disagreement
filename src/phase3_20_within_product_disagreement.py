"""Evaluate within-product rating disagreement and ranking."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase3_08_benchmark import ROOT
from phase3_13_category_modality_analysis import MODELS


INPUT = ROOT / "data/processed/phase3_test_predictions.csv"
REPORT_DIR = ROOT / "reports/phase3"
FIGURE_DIR = ROOT / "figures/phase3"


def pairwise_metrics(actual, predicted):
    i, j = np.triu_indices(len(actual), k=1)

    true_order = np.sign(actual[i] - actual[j])
    predicted_order = np.sign(predicted[i] - predicted[j])

    valid = true_order != 0

    eligible = int(valid.sum())

    correct = int(
        (valid & (true_order == predicted_order)).sum()
    )

    tied = int(
        (valid & (predicted_order == 0)).sum()
    )

    concordance = (
        (correct + 0.5 * tied) / eligible
        if eligible > 0 else np.nan
    )

    return {
        "eligible_pairs": eligible,
        "correct_pairs": correct,
        "tied_pairs": tied,
        "pairwise_concordance": concordance,
    }


def build_product_results(data):
    rows = []

    for (category, product), group in data.groupby(
        ["category", "parent_asin"]
    ):
        actual = group["rating"].to_numpy()
        actual_std = actual.std()

        for model in MODELS:
            predicted = group[model].to_numpy()
            predicted_std = predicted.std()

            rows.append({
                "category": category,
                "parent_asin": product,
                "model": model,
                "reviews": len(group),
                "actual_std": actual_std,
                "predicted_std": predicted_std,
                "spread_error": predicted_std - actual_std,
                "absolute_spread_error": abs(
                    predicted_std - actual_std
                ),
                **pairwise_metrics(actual, predicted),
            })

    return pd.DataFrame(rows)


def summarize_products(products):
    rows = []

    groups = [("Overall", products)] + list(
        products.groupby("category")
    )

    for category, data in groups:
        for model, group in data.groupby("model"):
            correlation = (
                group["actual_std"].rank()
                .corr(group["predicted_std"].rank())
                if group["predicted_std"].nunique() > 1
                else np.nan
            )

            total_pairs = group["eligible_pairs"].sum()

            pooled_concordance = (
                group["correct_pairs"].sum()
                + 0.5 * group["tied_pairs"].sum()
            ) / total_pairs if total_pairs else np.nan

            rows.append({
                "category": category,
                "model": model,
                "products": len(group),
                "actual_std_mean": group["actual_std"].mean(),
                "predicted_std_mean": group["predicted_std"].mean(),
                "disagreement_mae": (
                    group["absolute_spread_error"].mean()
                ),
                "mean_spread_error": group["spread_error"].mean(),
                "spearman_correlation": correlation,
                "mean_product_concordance": (
                    group["pairwise_concordance"].mean()
                ),
                "pooled_pairwise_concordance": pooled_concordance,
                "eligible_pairs": int(total_pairs),
            })

    return pd.DataFrame(rows)


def plot_disagreement(products):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    settings = [
        ("text_only", "Text-only Logistic Regression"),
        ("fusion", "Fusion Logistic Regression"),
    ]

    for ax, (model, title) in zip(axes, settings):
        group = products.loc[products["model"] == model]

        ax.scatter(
            group["actual_std"],
            group["predicted_std"],
            alpha=0.5,
            s=18,
            color="#377eb8",
        )

        ax.plot(
            [0, 2], [0, 2],
            linestyle="--",
            color="black",
            linewidth=1,
        )

        ax.set_xlim(0, 2.05)
        ax.set_ylim(0, 2.05)

        ax.set_title(title)
        ax.set_xlabel("Actual Rating Standard Deviation")
        ax.set_ylabel("Predicted Rating Standard Deviation")
        ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "within_product_disagreement.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    data = pd.read_csv(INPUT)

    products = build_product_results(data)
    summary = summarize_products(products)

    summary.to_csv(
        REPORT_DIR / "within_product_summary.csv",
        index=False,
    )

    products.to_csv(
        ROOT / "data/processed/phase3_within_product_metrics.csv",
        index=False,
    )

    plot_disagreement(products)

    print("Within-product disagreement results:")
    print(summary.loc[
        summary["category"] == "Overall"
    ].round(4).to_string(index=False))

    print("\nWithin-product disagreement analysis completed.")


if __name__ == "__main__":
    main()