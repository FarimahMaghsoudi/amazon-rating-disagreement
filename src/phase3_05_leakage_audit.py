
"""Phase 3, Step 5: Audit leakage across product-based splits."""

import json
from itertools import combinations
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "reports/phase3"

SPLITS = ["train", "validation", "test"]
RATINGS = ["1", "2", "3", "4", "5"]
MIN_SHARED_TEXT_WORDS = 20

IDENTIFIERS = [
    "review_id",
    "parent_asin",
    "asin",
    "user_id",
]


def overlap_counts(left, right):
    """Count shared identifiers between two datasets."""
    return {
        column: len(set(left[column]) & set(right[column]))
        for column in IDENTIFIERS
    }


def main():
    reviews = pd.read_csv(
        DATA_DIR / "phase3_reviews_clean.csv",
        dtype=str,
        keep_default_na=False,
    )

    manifest = pd.read_csv(
        REPORT_DIR / "product_split.csv",
        dtype=str,
        keep_default_na=False,
    )

    # 1. Attach the fixed product-level split.
    assigned = reviews.merge(
        manifest,
        on=["category", "parent_asin"],
        how="left",
        validate="many_to_one",
    )

    if not assigned["split"].isin(SPLITS).all():
        raise ValueError("Invalid or missing split assignments.")

    if assigned["review_id"].duplicated().any():
        raise ValueError("Duplicate review identifiers detected.")

    # 2. Identify identical long texts shared across products.
    long_reviews = assigned[
        assigned["text_prepared"].str.split().str.len()
        .ge(MIN_SHARED_TEXT_WORDS)
    ]

    text_products = long_reviews.groupby(
        "text_prepared"
    )["parent_asin"].nunique()

    shared_texts = text_products[text_products > 1].index

    quarantine_mask = assigned["text_prepared"].isin(shared_texts)

    quarantined = assigned.loc[quarantine_mask]
    model_data = assigned.loc[~quarantine_mask].copy()

    # 3. Check whether product variants belong to multiple parents.
    variant_parents = model_data.groupby(
        "asin"
    )["parent_asin"].nunique()

    ambiguous_variants = int(variant_parents.gt(1).sum())

    # 4. Audit identifier overlap between all split pairs.
    pairwise = {}

    for first, second in combinations(SPLITS, 2):
        left = model_data[model_data["split"] == first]
        right = model_data[model_data["split"] == second]

        pairwise[f"{first}_vs_{second}"] = overlap_counts(
            left, right
        )

    forbidden_overlap = any(
        result[column] > 0
        for result in pairwise.values()
        for column in ["review_id", "parent_asin", "asin"]
    )

    # 5. Confirm class coverage and product preservation.
    class_counts = pd.crosstab(
        model_data["split"], model_data["rating"]
    ).reindex(
        index=SPLITS,
        columns=RATINGS,
        fill_value=0,
    )

    if class_counts.eq(0).any().any():
        raise ValueError("A rating class is absent from a split.")

    if model_data["parent_asin"].nunique() != (
        assigned["parent_asin"].nunique()
    ):
        raise ValueError("A product was lost during quarantine.")

    status = (
        "review_required"
        if forbidden_overlap or ambiguous_variants
        else "passed"
    )

    # 6. Record the audit results.
    audit = {
        "input_reviews": len(assigned),
        "quarantined_reviews": len(quarantined),
        "cross_product_identical_long_texts": len(shared_texts),
        "min_shared_text_words": MIN_SHARED_TEXT_WORDS,
        "ambiguous_product_variants": ambiguous_variants,
        "output_reviews": len(model_data),
        "output_products": int(
            model_data["parent_asin"].nunique()
        ),
        "pairwise_overlap": pairwise,
        "splits": {},
        "status": status,
    }

    for split in SPLITS:
        subset = model_data[model_data["split"] == split]

        audit["splits"][split] = {
            "reviews": len(subset),
            "products": int(subset["parent_asin"].nunique()),
            "unique_users": int(subset["user_id"].nunique()),
            "quarantined_reviews": int(
                quarantined["split"].eq(split).sum()
            ),
        }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    (REPORT_DIR / "leakage_audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    if status == "passed":
        model_data.to_csv(
            DATA_DIR / "phase3_model_reviews.csv",
            index=False,
        )

    print(json.dumps(audit, indent=2))
    print("\nRating distribution after leakage control:")
    print(class_counts)

    print(f"\nLeakage audit status: {status}")


if __name__ == "__main__":
    main()
