
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "figures"

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]

FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_category(category):
    path = (
        PROCESSED_DIR
        / f"{category}_product_disagreement.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Run step 11 first. Missing: {path}"
        )

    return pd.read_csv(path)


def plot_rating_disagreement(category, df):

    # Products with sufficient observed reviews
    selected = df[
        (df["review_count"] >= 20)
        & df["mean_rating"].notna()
        & df["rating_std"].notna()
    ].copy()

    plt.figure(figsize=(9, 6))

    plt.scatter(
        selected["mean_rating"],
        selected["rating_std"],
        alpha=0.18,
        s=12,
    )

    plt.xlabel("Mean Product Rating")
    plt.ylabel("Rating Standard Deviation")

    plt.title(
        f"Rating Disagreement - {category}\n"
        f"Products with at least 20 reviews "
        f"(n={len(selected):,})"
    )

    plt.xlim(1, 5)
    plt.ylim(bottom=0)
    plt.grid(alpha=0.2)

    plt.tight_layout()

    output = (
        FIGURES_DIR
        / f"{category}_mean_vs_disagreement.png"
    )

    plt.savefig(output, dpi=200)
    plt.close()

    print(f"Saved: {output.name}")


def find_contrasting_products(category, df):
    """
    Find products with nearly equal mean ratings
    but different levels of rating disagreement.

    Restrict to adequately reviewed products.
    """

    selected = df[
        (df["review_count"] >= 50)
        & (df["mean_rating"].between(2.5, 4.5))
        & (df["eligible_for_aspect_analysis"] == 1)
    ].copy()

    # Compare products in narrow mean-rating bins
    selected["mean_group"] = (
        selected["mean_rating"].round(1)
    )

    best_pair = None
    best_difference = -1

    for _, group in selected.groupby("mean_group"):

        if len(group) < 2:
            continue

        low = group.loc[
            group["rating_std"].idxmin()
        ]

        high = group.loc[
            group["rating_std"].idxmax()
        ]

        if (
            abs(low["mean_rating"] - high["mean_rating"])
            > 0.05
        ):
            continue

        difference = (
            high["rating_std"] - low["rating_std"]
        )

        if difference > best_difference:
            best_difference = difference
            best_pair = (low, high)

    if best_pair is None:
        print(f"No suitable pair found: {category}")
        return

    low, high = best_pair

    print(f"\nExample from {category}:")

    for name, product in [
        ("Lower disagreement", low),
        ("Higher disagreement", high),
    ]:
        print(f"\n{name}")
        print(f"Parent ASIN: {product['parent_asin']}")
        print(f"Reviews: {int(product['review_count'])}")
        print(f"Mean rating: {product['mean_rating']:.3f}")
        print(f"Std deviation: {product['rating_std']:.3f}")

    # Compare the percentage of each star rating
    star_columns = [
        "star_1", "star_2", "star_3", "star_4", "star_5"
    ]

    low_counts = low[star_columns].to_numpy(dtype=float)
    high_counts = high[star_columns].to_numpy(dtype=float)

    low_pct = 100 * low_counts / low_counts.sum()
    high_pct = 100 * high_counts / high_counts.sum()

    stars = np.arange(1, 6)
    width = 0.35

    plt.figure(figsize=(9, 6))

    plt.bar(
        stars - width / 2,
        low_pct,
        width,
        label="Lower disagreement",
    )

    plt.bar(
        stars + width / 2,
        high_pct,
        width,
        label="Higher disagreement",
    )

    plt.xticks(stars)
    plt.xlabel("Star Rating")
    plt.ylabel("Percentage of Reviews")

    plt.title(
        f"Products with Similar Mean Ratings - {category}\n"
        f"Means: {low['mean_rating']:.2f} vs "
        f"{high['mean_rating']:.2f}"
    )

    plt.legend()
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()

    output = (
        FIGURES_DIR
        / f"{category}_contrasting_products.png"
    )

    plt.savefig(output, dpi=200)
    plt.close()

    print(f"\nSaved: {output.name}")


def main():

    for category in CATEGORIES:

        print(f"\nProcessing: {category}")

        df = load_category(category)

        plot_rating_disagreement(category, df)

        find_contrasting_products(category, df)

    print("\nAll visualizations completed!")


if __name__ == "__main__":
    main()
