"""Evaluate category performance and marginal modality contributions."""

import matplotlib.pyplot as plt
import pandas as pd

from phase3_08_benchmark import ROOT, LABELS, evaluate


INPUT = ROOT / "data/processed/phase3_test_predictions.csv"
REPORT_DIR = ROOT / "reports/phase3"
FIGURE_DIR = ROOT / "figures/phase3"

MODELS = [
    "dummy",
    "structured_only",
    "text_only",
    "fusion",
    "lsa_logistic",
    "lsa_random_forest",
    "structured_matched",
    "fusion_matched",
]

CONTROLLED_MODELS = [
    "structured_matched",
    "text_only",
    "fusion_matched",
]

COMPARISONS = [
    ("add_text", "structured_matched", "fusion_matched"),
    ("add_structured", "text_only", "fusion_matched"),
]

CATEGORY_ORDER = [
    "Overall",
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]

CATEGORY_LABELS = [
    "Overall",
    "All Beauty",
    "Health & Personal\nCare",
    "Appliances",
]


def build_category_results(data):
    groups = [("Overall", data)] + list(data.groupby("category"))
    rows = []

    for category, group in groups:
        for model in MODELS:
            rows.append({
                "category": category,
                "model": model,
                "reviews": len(group),
                "products": group["parent_asin"].nunique(),
                **evaluate(group["rating"], group[model]),
            })

    return pd.DataFrame(rows)


def build_modality_results(category_results):
    rows = []

    for category, group in category_results.groupby("category"):
        metrics = group.set_index("model")

        for name, base, augmented in COMPARISONS:
            rows.append({
                "category": category,
                "comparison": name,
                "base_model": base,
                "augmented_model": augmented,
                "delta_macro_f1": (
                    metrics.loc[augmented, "macro_f1"]
                    - metrics.loc[base, "macro_f1"]
                ),
                "delta_accuracy": (
                    metrics.loc[augmented, "accuracy"]
                    - metrics.loc[base, "accuracy"]
                ),
                "mae_reduction": (
                    metrics.loc[base, "mae"]
                    - metrics.loc[augmented, "mae"]
                ),
            })

    return pd.DataFrame(rows)


def plot_results(category_results, modality_results):
    scores = category_results.pivot(
        index="category", columns="model", values="macro_f1"
    ).loc[CATEGORY_ORDER, CONTROLLED_MODELS]

    scores.columns = ["Structured-only", "Text-only", "Fusion"]
    scores.index = CATEGORY_LABELS

    gains = modality_results.pivot(
        index="category",
        columns="comparison",
        values="delta_macro_f1",
    ).loc[CATEGORY_ORDER]

    gains = gains[["add_text", "add_structured"]] * 100
    gains.columns = ["Add text", "Add structured"]
    gains.index = CATEGORY_LABELS

    fig, axes = plt.subplots(2, 1, figsize=(10, 9))

    scores.plot(
        kind="bar",
        ax=axes[0],
        color=["#377eb8", "#4daf4a", "#984ea3"],
        rot=0,
    )

    axes[0].set_title("Controlled Modality Comparison by Category")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_xlabel("")
    axes[0].set_ylim(0, 1)
    axes[0].grid(axis="y", alpha=0.25)

    gains.plot(
        kind="bar",
        ax=axes[1],
        color=["#4daf4a", "#377eb8"],
        rot=0,
    )

    axes[1].set_title("Marginal Contribution of Each Modality")
    axes[1].set_ylabel("Change in Macro-F1 (pp)")
    axes[1].set_xlabel("")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].grid(axis="y", alpha=0.25)

    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.2f", padding=3)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "category_modality_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    data = pd.read_csv(INPUT)

    if len(data) != 8943 or data["review_id"].nunique() != len(data):
        raise ValueError("Unexpected test review count or duplicate IDs.")

    if data["parent_asin"].nunique() != 450:
        raise ValueError("Unexpected test product count.")

    if not data[["rating"] + MODELS].isin(LABELS).all().all():
        raise ValueError("Invalid rating or prediction found.")

    category_results = build_category_results(data)
    modality_results = build_modality_results(category_results)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    category_results.to_csv(
        REPORT_DIR / "category_benchmark.csv",
        index=False,
    )

    modality_results.to_csv(
        REPORT_DIR / "modality_contribution.csv",
        index=False,
    )

    plot_results(category_results, modality_results)

    print("Macro-F1 by category:")
    print(category_results.pivot(
        index="model", columns="category", values="macro_f1"
    ).round(4).to_string())

    print("\nMarginal modality contribution:")
    print(modality_results.round(4).to_string(index=False))

    print("\nCategory and modality analysis completed.")


if __name__ == "__main__":
    main()