
"""Phase 3, Step 4: Create a category-stratified product split."""

import json
import random
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/phase3_reviews_clean.csv"
REPORT_DIR = ROOT / "reports/phase3"

SEED = 42

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]

SPLITS = ["train", "validation", "test"]
RATINGS = [1, 2, 3, 4, 5]


def main():
    reviews = pd.read_csv(
        INPUT,
        dtype={"parent_asin": str},
        usecols=["category", "parent_asin", "rating"],
    )

    products = reviews[
        ["category", "parent_asin"]
    ].drop_duplicates()

    if products["parent_asin"].duplicated().any():
        raise ValueError("Products shared between categories.")

    rng = random.Random(SEED)
    assignments = []

    # 1. Randomly split products within each category.
    for category in CATEGORIES:
        product_ids = sorted(
            products.loc[
                products["category"] == category,
                "parent_asin",
            ]
        )

        rng.shuffle(product_ids)

        n_products = len(product_ids)
        train_end = int(0.70 * n_products)
        validation_end = train_end + int(0.15 * n_products)

        groups = {
            "train": product_ids[:train_end],
            "validation": product_ids[train_end:validation_end],
            "test": product_ids[validation_end:],
        }

        for split, ids in groups.items():
            assignments.extend({
                "category": category,
                "parent_asin": parent,
                "split": split,
            } for parent in ids)

    manifest = pd.DataFrame(assignments)

    # 2. Verify that every product has one split assignment.
    if len(manifest) != len(products):
        raise ValueError("Incomplete product assignments.")

    if manifest["parent_asin"].duplicated().any():
        raise ValueError("Product overlap detected.")

    assigned = reviews.merge(
        manifest,
        on=["category", "parent_asin"],
        how="left",
        validate="many_to_one",
    )

    if assigned["split"].isna().any():
        raise ValueError("Unassigned reviews detected.")

    # 3. Summarize products and reviews in each split.
    summary = assigned.groupby(
        ["split", "category"]
    ).agg(
        products=("parent_asin", "nunique"),
        reviews=("rating", "size"),
    ).reset_index()

    class_counts = pd.crosstab(
        assigned["split"], assigned["rating"]
    ).reindex(
        index=SPLITS,
        columns=RATINGS,
        fill_value=0,
    )

    if class_counts.eq(0).any().any():
        raise ValueError("A rating class is absent from a split.")

    # 4. Prepare the reproducibility audit.
    audit = {
        "seed": SEED,
        "split_unit": "parent_asin",
        "stratification": "category",
        "ratios": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15,
        },
        "total_products": len(manifest),
        "total_reviews": len(assigned),
        "product_overlap": False,
        "splits": {},
    }

    for split in SPLITS:
        subset = assigned[assigned["split"] == split]

        audit["splits"][split] = {
            "products": int(subset["parent_asin"].nunique()),
            "reviews": len(subset),
            "rating_counts": {
                str(rating): int(class_counts.loc[split, rating])
                for rating in RATINGS
            },
        }

    # 5. Save product assignments and audit results.
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    manifest.to_csv(
        REPORT_DIR / "product_split.csv",
        index=False,
    )

    (REPORT_DIR / "split_audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("Product and review counts by split:")
    print(summary.to_string(index=False))

    print("\nRating distribution by split:")
    print(class_counts)

    print("\nSplit audit:")
    print(json.dumps(audit, indent=2))

    print("\nProduct-level split completed successfully.")


if __name__ == "__main__":
    main()
