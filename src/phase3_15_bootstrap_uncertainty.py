"""Paired, category-stratified product bootstrap."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase3_08_benchmark import ROOT, LABELS, SEED
from phase3_13_category_modality_analysis import MODELS, CATEGORY_ORDER


INPUT = ROOT / "data/processed/phase3_test_predictions.csv"
REPORT_DIR = ROOT / "reports/phase3"
FIGURE_DIR = ROOT / "figures/phase3"

N_BOOTSTRAP = 2000

COMPARISONS = [
    ("text_vs_dummy", "dummy", "text_only"),
    ("tuned_fusion_vs_text", "text_only", "fusion"),
    ("add_text", "structured_matched", "fusion_matched"),
    ("add_structured", "text_only", "fusion_matched"),
]


def safe_divide(a, b):
    return np.divide(
        a, b,
        out=np.zeros_like(a, dtype=float),
        where=b != 0,
    )


def calculate_metrics(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)

    actual = cm.sum(axis=-1)
    predicted = cm.sum(axis=-2)
    total = actual.sum(axis=-1)

    f1 = safe_divide(2 * tp, actual + predicted)
    recall = safe_divide(tp, actual)

    distances = np.abs(
        np.subtract.outer(LABELS, LABELS)
    )

    return {
        "accuracy": tp.sum(axis=-1) / total,
        "balanced_accuracy": recall.mean(axis=-1),
        "macro_f1": f1.mean(axis=-1),
        "weighted_f1": (f1 * actual).sum(axis=-1) / total,
        "mae": (cm * distances).sum(axis=(-2, -1)) / total,
    }


def product_confusions(data):
    codes, products = pd.factorize(data["parent_asin"], sort=True)

    categories = (
        data.drop_duplicates("parent_asin")
        .set_index("parent_asin")
        .loc[products, "category"]
        .to_numpy()
    )

    matrices = np.zeros(
        (len(products), len(MODELS), 5, 5),
        dtype=int,
    )

    actual = data["rating"].to_numpy(dtype=int) - 1

    for i, model in enumerate(MODELS):
        predicted = data[model].to_numpy(dtype=int) - 1

        np.add.at(
            matrices[:, i],
            (codes, actual, predicted),
            1,
        )

    return matrices, categories


def bootstrap_weights(categories):
    rng = np.random.default_rng(SEED)

    weights = np.zeros(
        (N_BOOTSTRAP, len(categories)),
        dtype=int,
    )

    for category in np.unique(categories):
        indices = np.flatnonzero(categories == category)
        n = len(indices)

        weights[:, indices] = rng.multinomial(
            n,
            np.full(n, 1 / n),
            size=N_BOOTSTRAP,
        )

    return weights


def summarize(estimate, samples):
    low, high = np.percentile(samples, [2.5, 97.5])

    return {
        "estimate": float(estimate),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def analyze(matrices, categories, weights):
    model_rows = []
    difference_rows = []

    for category in CATEGORY_ORDER:
        mask = (
            np.ones(len(categories), dtype=bool)
            if category == "Overall"
            else categories == category
        )

        selected = matrices[mask]

        point = calculate_metrics(selected.sum(axis=0))

        sampled = (
            weights[:, mask]
            @ selected.reshape(len(selected), -1)
        ).reshape(N_BOOTSTRAP, len(MODELS), 5, 5)

        boot = calculate_metrics(sampled)

        for metric, values in boot.items():
            for i, model in enumerate(MODELS):
                model_rows.append({
                    "category": category,
                    "model": model,
                    "metric": metric,
                    **summarize(point[metric][i], values[:, i]),
                })

            for name, base, augmented in COMPARISONS:
                a = MODELS.index(base)
                b = MODELS.index(augmented)

                difference_rows.append({
                    "category": category,
                    "comparison": name,
                    "metric": metric,
                    **summarize(
                        point[metric][b] - point[metric][a],
                        values[:, b] - values[:, a],
                    ),
                })

    return pd.DataFrame(model_rows), pd.DataFrame(difference_rows)


def plot_intervals(models, differences):
    overall = models.loc[
        (models["category"] == "Overall")
        & (models["metric"] == "macro_f1")
    ].sort_values("estimate")

    added = differences.loc[
        (differences["comparison"] == "add_structured")
        & (differences["metric"] == "macro_f1")
    ].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, table, label in [
        (axes[0], overall, "model"),
        (axes[1], added, "category"),
    ]:
        positions = np.arange(len(table))

        ax.hlines(
            positions,
            table["ci_low"],
            table["ci_high"],
            color="#377eb8",
        )

        ax.scatter(
            table["estimate"],
            positions,
            color="#377eb8",
            zorder=3,
        )

        ax.set_yticks(positions)
        ax.set_yticklabels(table[label].str.replace("_", " "))
        ax.grid(axis="x", alpha=0.25)

    axes[0].set_title("Test Macro-F1 with 95% Bootstrap CI")
    axes[0].set_xlabel("Macro-F1")

    axes[1].set_title("Marginal Contribution of Structured Features")
    axes[1].set_xlabel("Change in Macro-F1")
    axes[1].axvline(0, color="black", linestyle="--")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "bootstrap_confidence_intervals.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    data = pd.read_csv(INPUT)

    matrices, categories = product_confusions(data)
    weights = bootstrap_weights(categories)

    models, differences = analyze(matrices, categories, weights)

    models.to_csv(
        REPORT_DIR / "bootstrap_model_intervals.csv",
        index=False,
    )

    differences.to_csv(
        REPORT_DIR / "bootstrap_paired_differences.csv",
        index=False,
    )

    plot_intervals(models, differences)

    print("Overall Macro-F1 confidence intervals:")
    print(models.loc[
        (models["category"] == "Overall")
        & (models["metric"] == "macro_f1")
    ].round(4).to_string(index=False))

    print("\nPaired Macro-F1 differences:")
    print(differences.loc[
        differences["metric"] == "macro_f1"
    ].round(4).to_string(index=False))

    print("\nBootstrap uncertainty analysis completed.")


if __name__ == "__main__":
    main()