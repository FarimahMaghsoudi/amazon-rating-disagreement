
"""Phase 3, Step 2: Audit review quality and duplicates."""

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/phase3_review_sample.csv"
OUTPUT = ROOT / "data/processed/phase3_reviews_clean.csv"
REPORT = ROOT / "reports/phase3/quality_audit.json"

REQUIRED_COLUMNS = [
    "review_id",
    "category",
    "parent_asin",
    "asin",
    "user_id",
    "rating",
    "title",
    "text_prepared",
    "timestamp",
    "verified_purchase",
]

DUPLICATE_KEY = [
    "category",
    "parent_asin",
    "asin",
    "user_id",
    "timestamp",
    "rating",
    "title",
    "text_prepared",
    "verified_purchase",
]


def main():
    reviews = pd.read_csv(
        INPUT, dtype=str, keep_default_na=False
    )

    # 1. Validate the dataset structure.
    missing_columns = set(REQUIRED_COLUMNS) - set(reviews.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if reviews.empty:
        raise ValueError("The review dataset is empty.")

    missing_values = {
        column: int(reviews[column].str.strip().eq("").sum())
        for column in REQUIRED_COLUMNS
    }

    ratings = pd.to_numeric(reviews["rating"], errors="coerce")
    invalid_ratings = int((~ratings.isin([1, 2, 3, 4, 5])).sum())

    duplicate_ids = int(reviews["review_id"].duplicated().sum())

    if (
        invalid_ratings
        or duplicate_ids
        or missing_values["review_id"]
        or missing_values["parent_asin"]
        or missing_values["category"]
        or missing_values["text_prepared"]
    ):
        raise ValueError("Invalid required review fields.")

    reviews["rating"] = ratings.astype(int)

    # 2. Check timestamps and purchase information.
    timestamps = pd.to_numeric(
        reviews["timestamp"], errors="coerce"
    )

    dates = pd.to_datetime(
        timestamps, unit="ms", errors="coerce", utc=True
    )

    invalid_timestamps = dates.isna() | timestamps.le(0)

    verified = reviews["verified_purchase"].str.lower().str.strip()
    unknown_verified = ~verified.isin(["true", "false", "1", "0"])

    # 3. Identify duplicate records with complete identity fields.
    complete_identity = (
        reviews["user_id"].str.strip().ne("")
        & reviews["asin"].str.strip().ne("")
        & ~invalid_timestamps
    )

    identifiable = reviews.loc[complete_identity]

    duplicate_candidates = identifiable.duplicated(
        subset=DUPLICATE_KEY, keep=False
    )

    redundant_rows = identifiable.duplicated(
        subset=DUPLICATE_KEY, keep="first"
    )

    clean = reviews.drop(
        index=identifiable.index[redundant_rows]
    ).copy()

    # 4. Audit identical long texts across different products.
    long_reviews = clean[
        clean["text_prepared"].str.split().str.len().ge(20)
    ]

    text_product_counts = long_reviews.groupby(
        "text_prepared"
    )["parent_asin"].nunique()

    shared_texts = text_product_counts[
        text_product_counts > 1
    ].index

    shared_text_rows = long_reviews[
        long_reviews["text_prepared"].isin(shared_texts)
    ]

    # 5. Save cleaned data and quality report.
    audit = {
        "input_rows": len(reviews),
        "missing_values": missing_values,
        "invalid_ratings": invalid_ratings,
        "duplicate_review_ids": duplicate_ids,
        "invalid_timestamps": int(invalid_timestamps.sum()),
        "unknown_verified_purchase": int(unknown_verified.sum()),
        "incomplete_identity_rows": int((~complete_identity).sum()),
        "duplicate_candidate_rows": int(duplicate_candidates.sum()),
        "removed_redundant_rows": int(redundant_rows.sum()),
        "cross_product_identical_long_texts": len(shared_texts),
        "cross_product_identical_long_text_rows": len(shared_text_rows),
        "output_rows": len(clean),
        "output_products": int(clean["parent_asin"].nunique()),
        "reviews_by_category": clean["category"].value_counts().to_dict(),
    }

    clean.to_csv(OUTPUT, index=False)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(audit, indent=2))
    print("\nPhase 3 quality audit completed successfully.")


if __name__ == "__main__":
    main()
