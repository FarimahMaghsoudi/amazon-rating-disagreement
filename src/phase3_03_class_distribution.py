
"""Phase 3, Step 3: Analyze class distribution and sample composition."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "reports/phase3"
FIGURE_DIR = ROOT / "figures/phase3"

RATINGS = [1, 2, 3, 4, 5]

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]


def rating_counts(data):
    return data["rating"].value_counts().reindex(
        RATINGS, fill_value=0
    )


def main():
    before = pd.read_csv(
        DATA_DIR / "phase3_review_sample.csv",
        usecols=["category", "parent_asin", "rating"],
    )

    after = pd.read_csv(
        DATA_DIR / "phase3_reviews_clean.csv",
        usecols=["category", "parent_asin", "rating"],
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Compare rating distributions before and after cleaning.
    rows = []

    for category in ["Overall"] + CATEGORIES:
        if category == "Overall":
            initial, clean = before, after
        else:
            initial = before[before["category"] == category]
            clean = after[after["category"] == category]

        initial_counts = rating_counts(initial)
        clean_counts = rating_counts(clean)

        for rating in RATINGS:
            rows.append({
                "category": category,
                "rating": rating,
                "before_count": int(initial_counts[rating]),
                "after_count": int(clean_counts[rating]),
                "removed_count": int(
                    initial_counts[rating] - clean_counts[rating]
                ),
                "before_pct": round(
                    100 * initial_counts[rating] / len(initial), 4
                ),
                "after_pct": round(
                    100 * clean_counts[rating] / len(clean), 4
                ),
            })

    distribution = pd.DataFrame(rows)

    if distribution["removed_count"].lt(0).any():
        raise ValueError("Inconsistent review counts after cleaning.")

    distribution.to_csv(
        REPORT_DIR / "class_distribution.csv", index=False
    )

    # 2. Analyze product-level sample composition.
    product_counts = after.groupby("parent_asin").size()

    product_ratings = pd.crosstab(
        after["parent_asin"], after["rating"]
    ).reindex(columns=RATINGS, fill_value=0)

    mixed_products = (
        product_ratings[[1, 2]].sum(axis=1).gt(0)
        & product_ratings[[4, 5]].sum(axis=1).gt(0)
    )

    overall_counts = rating_counts(after)

    if overall_counts.eq(0).any():
        raise ValueError("At least one rating class is absent.")

    summary = {
        "total_reviews": len(after),
        "total_products": len(product_counts),
        "majority_rating": int(overall_counts.idxmax()),
        "majority_class_pct": round(
            100 * overall_counts.max() / len(after), 4
        ),
        "minority_rating": int(overall_counts.idxmin()),
        "imbalance_ratio": round(
            float(overall_counts.max() / overall_counts.min()), 4
        ),
        "reviews_per_product": {
            "min": int(product_counts.min()),
            "median": float(product_counts.median()),
            "max": int(product_counts.max()),
        },
        "products_with_positive_and_negative_reviews": int(
            mixed_products.sum()
        ),
        "mixed_product_pct": round(
            100 * mixed_products.mean(), 4
        ),
    }

    (REPORT_DIR / "sample_composition.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # 3. Visualize overall and category-level distributions.
    overall = distribution[
        distribution["category"] == "Overall"
    ]

    by_category = distribution[
        distribution["category"] != "Overall"
    ].pivot(
        index="rating",
        columns="category",
        values="after_pct",
    )

    by_category = by_category.rename(columns={
        "All_Beauty": "All Beauty",
        "Health_and_Personal_Care": "Health & Personal Care",
    })

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(
        overall["rating"],
        overall["after_pct"],
        color="steelblue",
    )
    axes[0].set_title("Overall Rating Distribution")
    axes[0].set_xticks(RATINGS)

    by_category.plot(
        kind="bar", ax=axes[1], rot=0,
        color=["steelblue", "darkorange", "seagreen"],
    )
    axes[1].set_title("Rating Distribution by Category")

    for ax in axes:
        ax.set_xlabel("Rating")
        ax.set_ylabel("Reviews (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "class_distribution.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(distribution.round(2).to_string(index=False))
    print("\nSample composition:")
    print(json.dumps(summary, indent=2))
    print("\nPhase 3 class distribution analysis completed.")


if __name__ == "__main__":
    main()
