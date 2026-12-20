"""Extract deterministic structured features for Phase 3."""

import json
from pathlib import Path

import pandas as pd

from phase2_04_structured_features import (
    load_selected_metadata,
    parse_verified,
    KEYS,
    REFERENCE_DATE,
)
from phase3_features import STRUCTURED_FEATURES


ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/phase3_model_reviews.csv"
OUTPUT = ROOT / "data/processed/phase3_model_features.csv"
REPORT = ROOT / "reports/phase3/structured_feature_audit.json"

MISSING_FLAGS = [
    "price_missing",
    "product_features_missing",
    "product_description_missing",
]


def build_features(reviews):
    timestamps = pd.to_numeric(reviews["timestamp"], errors="coerce")
    dates = pd.to_datetime(timestamps, unit="ms", utc=True, errors="coerce")

    valid_dates = dates.notna() & (dates <= REFERENCE_DATE)

    reviews["review_year"] = dates.dt.year.where(valid_dates)
    reviews["review_month"] = dates.dt.month.where(valid_dates)

    reviews["verified_purchase_flag"] = (
        reviews["verified_purchase"].map(parse_verified).astype("Int64")
    )

    metadata, duplicates = load_selected_metadata(reviews)

    enriched = reviews.merge(
        metadata,
        on=KEYS,
        how="left",
        validate="many_to_one",
        indicator=True,
        sort=False,
    )

    enriched["metadata_found"] = enriched.pop("_merge").eq("both").astype(int)

    for column in MISSING_FLAGS:
        enriched[column] = (
            enriched[column].astype("boolean").fillna(True).astype(int)
        )

    return enriched, duplicates


def build_audit(data, duplicates):
    products = data.drop_duplicates(KEYS)
    train = data.loc[data["split"] == "train"]

    by_category = {}

    for category, group in products.groupby("category"):
        by_category[category] = {
            "products": len(group),
            "products_with_metadata": int(group["metadata_found"].sum()),
            "products_missing_price": int(group["price_missing"].sum()),
            "missing_price_pct": round(
                100 * group["price_missing"].mean(), 2
            ),
        }

    return {
        "output_reviews": len(data),
        "output_products": len(products),
        "feature_count": len(STRUCTURED_FEATURES),
        "products_without_metadata": int(
            products["metadata_found"].eq(0).sum()
        ),
        "duplicate_metadata_records": duplicates,
        "by_category": by_category,
        "train_missing_values": (
            train[STRUCTURED_FEATURES].isna().sum().to_dict()
        ),
        "train_unique_values": (
            train[STRUCTURED_FEATURES].nunique().to_dict()
        ),
        "imputation_fitted": False,
        "scaling_fitted": False,
    }


def main():
    reviews = pd.read_csv(INPUT, dtype=str, keep_default_na=False)

    data, duplicates = build_features(reviews)

    if not data["review_id"].equals(reviews["review_id"]):
        raise ValueError("Review identifiers or row order changed.")

    report = build_audit(data, duplicates)
    report["input_reviews"] = len(reviews)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    data.to_csv(OUTPUT, index=False)

    REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print("\nStructured feature engineering completed.")


if __name__ == "__main__":
    main()