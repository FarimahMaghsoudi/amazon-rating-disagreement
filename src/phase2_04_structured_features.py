
"""Phase 2, step 4: deterministic review and product-metadata features.

Keeps the Phase 2 text sample intact. Does NOT impute, scale, split, or
fit a model. Reads only metadata for sampled (category, parent_asin) keys.
"""

import gzip
import json
import math
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data/processed/phase2_text_prepared.csv"
RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/processed/phase2_structured_features.csv"
REPORT = ROOT / "reports/phase2/structured_feature_audit.json"

CATEGORIES = (
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
)

REFERENCE_DATE = pd.Timestamp("2024-01-01T00:00:00Z")
KEYS = ["category", "parent_asin"]

REQUIRED = {
    "category",
    "parent_asin",
    "asin",
    "rating",
    "text_prepared",
    "title",
    "timestamp",
    "helpful_vote",
    "verified_purchase",
}

META_COLUMNS = [
    "product_price",
    "price_missing",
    "product_features_count",
    "product_features_missing",
    "product_description_word_count",
    "product_description_missing",
    "product_title_word_count",
]


# --------------------------------------------------
# 1. Locate metadata files
# --------------------------------------------------

def find_metadata_file(category):
    for suffix in (".jsonl", ".jsonl.gz"):
        path = RAW / f"meta_{category}{suffix}"

        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Missing metadata for {category} in {RAW}"
    )


# --------------------------------------------------
# 2. Parse product prices
# --------------------------------------------------

def parse_price(value):
    """Accept numeric prices or simple dollar strings."""

    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        number = float(value)

    elif isinstance(value, str):
        cleaned = value.strip()

        pattern = r"\$?\s*\d+(?:,\d{3})*(?:\.\d+)?"

        if not re.fullmatch(pattern, cleaned):
            return None

        number = float(
            cleaned.replace("$", "").replace(",", "")
        )

    else:
        return None

    if math.isfinite(number) and number >= 0:
        return number

    return None


# --------------------------------------------------
# 3. Convert product text fields into lists
# --------------------------------------------------

def meaningful_strings(value):
    if isinstance(value, list):
        return [
            item.strip()
            for item in value
            if isinstance(item, str) and item.strip()
        ]

    if isinstance(value, str) and value.strip():
        return [value.strip()]

    return []


# --------------------------------------------------
# 4. Build features from one metadata record
# --------------------------------------------------

def product_features(item):
    price = parse_price(item.get("price"))

    features = meaningful_strings(
        item.get("features")
    )

    descriptions = meaningful_strings(
        item.get("description")
    )

    title = item.get("title")

    if not isinstance(title, str):
        title = ""

    return {
        "product_price": price,
        "price_missing": price is None,

        "product_features_count": len(features),

        "product_features_missing": (
            not bool(features)
        ),

        "product_description_word_count": len(
            " ".join(descriptions).split()
        ),

        "product_description_missing": (
            not bool(descriptions)
        ),

        "product_title_word_count": len(
            title.split()
        ),
    }


# --------------------------------------------------
# 5. Parse verified-purchase values
# --------------------------------------------------

def parse_verified(value):
    cleaned = str(value).strip().lower()

    if cleaned in ("true", "1"):
        return True

    if cleaned in ("false", "0"):
        return False

    return pd.NA


# --------------------------------------------------
# 6. Read only selected product metadata
# --------------------------------------------------

def load_selected_metadata(sample):
    result = []
    duplicates = {}

    for category in CATEGORIES:

        wanted = set(
            sample.loc[
                sample["category"] == category,
                "parent_asin"
            ]
        )

        seen = set()
        duplicates[category] = 0

        path = find_metadata_file(category)

        opener = (
            gzip.open
            if path.suffix == ".gz"
            else open
        )

        with opener(
            path, "rt", encoding="utf-8"
        ) as handle:

            for line in handle:

                if not line.strip():
                    continue

                item = json.loads(line)
                parent = item.get("parent_asin")

                if parent not in wanted:
                    continue

                if parent in seen:
                    duplicates[category] += 1
                    continue

                seen.add(parent)

                result.append({
                    "category": category,
                    "parent_asin": parent,
                    **product_features(item),
                })

        print(
            f"Metadata {category}: "
            f"matched {len(seen)}/{len(wanted)} products"
        )

    table = pd.DataFrame(
        result,
        columns=KEYS + META_COLUMNS
    )

    return table, duplicates


# --------------------------------------------------
# 7. Main pipeline
# --------------------------------------------------

def main():

    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Missing prepared text sample: {INPUT}"
        )

    reviews = pd.read_csv(
        INPUT,
        dtype=str,
        keep_default_na=False
    )

    missing = sorted(
        REQUIRED - set(reviews.columns)
    )

    if missing:
        raise ValueError(
            f"Missing Phase 2 input columns: {missing}"
        )

    if reviews.empty:
        raise ValueError("Input sample is empty")

    unexpected = sorted(
        set(reviews["category"]) - set(CATEGORIES)
    )

    if unexpected:
        raise ValueError(
            f"Unexpected product categories: {unexpected}"
        )

    # ----------------------------------------------
    # 8. Review-level features
    # ----------------------------------------------

    reviews["review_word_count"] = (
        reviews["text_prepared"]
        .str.split()
        .str.len()
    )

    reviews["review_title_word_count"] = (
        reviews["title"]
        .str.split()
        .str.len()
    )

    timestamps = pd.to_numeric(
        reviews["timestamp"],
        errors="coerce"
    )

    dates = pd.to_datetime(
        timestamps,
        unit="ms",
        utc=True,
        errors="coerce"
    )

    future_dates = dates > REFERENCE_DATE

    valid_dates = (
        dates.notna() & ~future_dates
    )

    reviews["review_year"] = (
        dates.dt.year
        .where(valid_dates)
        .astype("Int64")
    )

    reviews["review_month"] = (
        dates.dt.month
        .where(valid_dates)
        .astype("Int64")
    )

    reviews["review_age_days"] = (
        (REFERENCE_DATE - dates)
        .dt.days
        .where(valid_dates)
        .astype("Int64")
    )

    helpful = pd.to_numeric(
        reviews["helpful_vote"],
        errors="coerce"
    )

    valid_helpful = (
        helpful.notna()
        & (helpful >= 0)
        & (helpful % 1 == 0)
    )

    reviews["helpful_votes"] = (
        helpful
        .where(valid_helpful)
        .astype("Int64")
    )

    reviews["verified_purchase_flag"] = (
        reviews["verified_purchase"]
        .map(parse_verified)
        .astype("boolean")
    )

    # ----------------------------------------------
    # 9. Join metadata
    # ----------------------------------------------

    metadata, duplicate_metadata = (
        load_selected_metadata(reviews)
    )

    enriched = reviews.merge(
        metadata,
        on=KEYS,
        how="left",
        validate="many_to_one",
        indicator=True
    )

    enriched["metadata_found"] = (
        enriched["_merge"].eq("both")
    )

    enriched = enriched.drop(
        columns="_merge"
    )

    for column in (
        "price_missing",
        "product_features_missing",
        "product_description_missing",
    ):

        enriched[column] = (
            enriched[column]
            .fillna(True)
            .astype(bool)
        )

    # ----------------------------------------------
    # 10. Product-level quality audit
    # ----------------------------------------------

    products = enriched.drop_duplicates(KEYS)

    by_category = {}

    for category in CATEGORIES:

        group = enriched.loc[
            enriched["category"] == category
        ]

        prod_group = products.loc[
            products["category"] == category
        ]

        n_products = len(prod_group)

        missing_price = int(
            prod_group["price_missing"].sum()
        )

        by_category[category] = {
            "reviews": int(len(group)),

            "sampled_products": n_products,

            "products_with_metadata": int(
                prod_group["metadata_found"].sum()
            ),

            "products_missing_price": missing_price,

            "product_price_missing_pct": (
                round(
                    100 * missing_price / n_products,
                    2
                )
                if n_products
                else None
            ),
        }

    # ----------------------------------------------
    # 11. Build audit report
    # ----------------------------------------------

    report = {
        "step": "phase2_04_structured_features",

        "input_rows": int(len(reviews)),

        "output_rows": int(len(enriched)),

        "sampled_products": int(len(products)),

        "products_without_metadata": int(
            (~products["metadata_found"]).sum()
        ),

        "duplicate_metadata_records_for_selected_products": (
            duplicate_metadata
        ),

        "invalid_or_future_timestamps": int(
            (~valid_dates).sum()
        ),

        "invalid_or_missing_helpful_votes": int(
            (~valid_helpful).sum()
        ),

        "unknown_verified_purchase": int(
            enriched["verified_purchase_flag"]
            .isna()
            .sum()
        ),

        "review_word_count_median": float(
            enriched["review_word_count"].median()
        ),

        "by_category": by_category,

        "engineered_columns": [
            "review_word_count",
            "review_title_word_count",
            "review_year",
            "review_month",
            "review_age_days",
            "helpful_votes",
            "verified_purchase_flag",
            *META_COLUMNS,
            "metadata_found",
        ],

        "policies": {
            "reference_date_utc": str(
                REFERENCE_DATE
            ),

            "raw_reviews_unchanged": True,

            "rows_removed": 0,

            "missing_price_imputed": False,

            "scaling_fitted": False,

            "tfidf_fitted": False,

            "rating_and_selection_group_are_not_predictor_features": True,

            "helpful_votes_descriptive_only_until_prediction_time_defined": True,

            "metadata_duplicates_keep_first_and_flag": True,
        },
    }

    # ----------------------------------------------
    # 12. Save results
    # ----------------------------------------------

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    enriched.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8"
    )

    REPORT.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # ----------------------------------------------
    # 13. Print summary
    # ----------------------------------------------

    print(
        f"Input reviews: {report['input_rows']:,}"
    )

    print(
        f"Output reviews: {report['output_rows']:,}"
    )

    print(
        f"Products: {report['sampled_products']:,}"
    )

    print(
        "Products without metadata: "
        f"{report['products_without_metadata']:,}"
    )

    print(
        "Invalid/future timestamps: "
        f"{report['invalid_or_future_timestamps']:,}"
    )

    print("Product price missing by category:")

    for category, values in by_category.items():

        print(
            f"  {category}: "
            f"{values['product_price_missing_pct']}%"
        )

    print(
        "Report: "
        "reports/phase2/structured_feature_audit.json"
    )


if __name__ == "__main__":
    main()
