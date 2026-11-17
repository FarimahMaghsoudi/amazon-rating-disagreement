
"""Audit the Phase 1 exploratory text sample before Phase 2.

This script checks sample consistency without changing
or resampling the underlying reviews.
"""

import json
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

SAMPLE_PATH = ROOT / "data/processed/phase1_text_sample.csv"

SELECTED_PATH = ROOT / "reports/phase1_selected_products.csv"

SUMMARY_PATH = ROOT / "reports/phase1_sampling_summary.csv"

OUTPUT_PATH = ROOT / "reports/phase2/sample_audit.json"


# --------------------------------------------------
# 2. Main analysis
# --------------------------------------------------

def main():

    # Check that all required files exist
    for path in (SAMPLE_PATH, SELECTED_PATH, SUMMARY_PATH):

        if not path.is_file():
            raise FileNotFoundError(
                f"Required Phase 1 file not found: {path}\n"
                "Check your local Phase 1 outputs before continuing."
            )

    # Read the Phase 1 outputs
    reviews = pd.read_csv(
        SAMPLE_PATH,
        dtype={"parent_asin": str}
    )

    selected = pd.read_csv(
        SELECTED_PATH,
        dtype={"parent_asin": str}
    )

    summary = pd.read_csv(SUMMARY_PATH)

    # --------------------------------------------------
    # 3. Check required columns
    # --------------------------------------------------

    group_columns = [
        "category",
        "selection_group",
        "rating_group"
    ]

    review_columns = set(
        group_columns + [
            "parent_asin",
            "rating",
            "text"
        ]
    )

    selected_columns = {
        "category",
        "parent_asin",
        "selection_group"
    }

    summary_columns = set(
        group_columns + ["sampled_reviews"]
    )

    for name, frame, required in (
        ("reviews", reviews, review_columns),
        ("selected products", selected, selected_columns),
        ("sampling summary", summary, summary_columns),
    ):

        missing = sorted(required - set(frame.columns))

        if missing:
            raise ValueError(
                f"Missing columns in {name}: {missing}"
            )

    # --------------------------------------------------
    # 4. Compare sample with Phase 1 summary
    # --------------------------------------------------

    actual = (
        reviews.groupby(
            group_columns,
            dropna=False
        )
        .size()
        .reset_index(name="actual_count")
    )

    comparison = summary.merge(
        actual,
        on=group_columns,
        how="outer"
    )

    counts_match = bool(
        comparison[
            ["sampled_reviews", "actual_count"]
        ].notna().all().all()
        and
        (
            comparison["sampled_reviews"]
            == comparison["actual_count"]
        ).all()
    )

    # --------------------------------------------------
    # 5. Verify selected-product membership
    # --------------------------------------------------

    selected_key = [
        "category",
        "parent_asin"
    ]

    duplicate_selected_keys = int(
        selected.duplicated(selected_key).sum()
    )

    membership_ok = False

    if duplicate_selected_keys == 0:

        joined = reviews.merge(
            selected[
                selected_key + ["selection_group"]
            ],
            on=selected_key,
            how="left",
            suffixes=("", "_selected"),
            validate="many_to_one"
        )

        membership_ok = bool(
            joined["selection_group_selected"].notna().all()
            and
            (
                joined["selection_group"]
                == joined["selection_group_selected"]
            ).all()
        )

    # --------------------------------------------------
    # 6. Check text length and rating groups
    # --------------------------------------------------

    word_counts = (
        reviews["text"]
        .fillna("")
        .astype(str)
        .str.split()
        .str.len()
    )

    valid_ratings = reviews["rating"].isin(
        [1, 2, 3, 4, 5]
    ).all()

    expected_groups = reviews["rating"].map({
        1: "negative",
        2: "negative",
        3: "neutral",
        4: "positive",
        5: "positive"
    })

    rating_group_ok = bool(
        valid_ratings
        and
        (
            expected_groups
            == reviews["rating_group"]
        ).all()
    )

    # --------------------------------------------------
    # 7. Products with positive and negative reviews
    # --------------------------------------------------

    groups_per_product = (
        reviews.groupby(selected_key)["rating_group"]
        .agg(set)
    )

    both_sides = int(
        sum(
            {"positive", "negative"}.issubset(groups)
            for groups in groups_per_product
        )
    )

    # --------------------------------------------------
    # 8. Build audit report
    # --------------------------------------------------

    report = {
        "purpose": "phase2_phase1_sample_audit",

        "source": (
            "exploratory, deliberately selected "
            "Phase 1 sample"
        ),

        "total_reviews": int(len(reviews)),

        "sampled_products": int(
            groups_per_product.size
        ),

        "selected_products_in_report": int(
            len(selected)
        ),

        "by_category": {
            str(k): int(v)
            for k, v in (
                reviews.groupby("category")
                .size()
                .items()
            )
        },

        "by_selection_group": {
            str(k): int(v)
            for k, v in (
                reviews.groupby("selection_group")
                .size()
                .items()
            )
        },

        "by_rating_group": {
            str(k): int(v)
            for k, v in (
                reviews.groupby("rating_group")
                .size()
                .items()
            )
        },

        "products_with_both_positive_and_negative_reviews": (
            both_sides
        ),

        "reviews_under_20_words": int(
            (word_counts < 20).sum()
        ),

        "candidate_duplicates": (
            int(
                reviews.duplicated([
                    "category",
                    "parent_asin",
                    "rating",
                    "text",
                    "timestamp"
                ]).sum()
            )
            if "timestamp" in reviews.columns
            else None
        ),

        "checks": {
            "sample_matches_phase1_summary": counts_match,

            "reviews_match_selected_products": (
                membership_ok
            ),

            "selected_product_keys_unique": (
                duplicate_selected_keys == 0
            ),

            "rating_groups_match_ratings": (
                rating_group_ok
            ),

            "sample_respects_20_word_filter": bool(
                (word_counts >= 20).all()
            )
        },

        "limitations": [
            (
                "Sample is deliberately selected "
                "using product rating disagreement."
            ),
            (
                "Reviews shorter than 20 words "
                "were excluded in Phase 1."
            ),
            (
                "Use for exploratory analysis, "
                "not an unbiased final test set."
            ),
            (
                "Candidate duplicates require "
                "manual/record-level investigation."
            )
        ]
    }

    # --------------------------------------------------
    # 9. Save JSON report
    # --------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------
    # 10. Print results
    # --------------------------------------------------

    print(
        f"Reviews: {report['total_reviews']:,}"
    )

    print(
        f"Products in sample: "
        f"{report['sampled_products']:,}"
    )

    print(
        "Products with positive and negative reviews: "
        f"{both_sides:,}"
    )

    for check, result in report["checks"].items():

        status = "PASS" if result else "CHECK"

        print(f"{check}: {status}")

    print(
        f"Report: {OUTPUT_PATH.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
