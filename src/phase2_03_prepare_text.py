
"""Phase 2, Step 3: Prepare text without deleting reviews."""

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


# 1. Define input and output paths
ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/phase1_text_sample.csv"
OUTPUT = ROOT / "data/processed/phase2_text_prepared.csv"
REPORT = ROOT / "reports/phase2/text_preprocessing_audit.json"

REQUIRED = {
    "category",
    "parent_asin",
    "asin",
    "rating",
    "text",
    "timestamp",
}

DUPLICATE_KEY = [
    "category",
    "parent_asin",
    "asin",
    "rating",
    "timestamp",
    "text_prepared",
]


# 2. Normalize the text conservatively
def prepare_text(value):
    text = unicodedata.normalize("NFC", value)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# 3. Main processing
def main():

    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Missing Phase 1 sample: {INPUT}. "
            "Run 07_sample_reviews.py first."
        )

    # Read all columns as strings to preserve identifiers.
    reviews = pd.read_csv(
        INPUT,
        dtype=str,
        keep_default_na=False
    )

    missing = sorted(REQUIRED - set(reviews.columns))

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if reviews.empty:
        raise ValueError("The Phase 1 sample is empty.")

    # 4. Keep 'text' and create a separate prepared version.
    reviews["text_prepared"] = (
        reviews["text"].map(prepare_text)
    )

    reviews["text_valid"] = (
        reviews["text_prepared"].str.len() > 0
    )

    # 5. Flag possible duplicate records.
    # Do not remove them at this stage.
    reviews["duplicate_candidate"] = (
        reviews.duplicated(
            subset=DUPLICATE_KEY,
            keep=False
        )
    )

    redundant_signatures = int(
        reviews.duplicated(
            subset=DUPLICATE_KEY,
            keep="first"
        ).sum()
    )

    # 6. Measure the effect of preparation.
    word_count = (
        reviews["text_prepared"]
        .str.split()
        .str.len()
    )

    changed = (
        reviews["text"]
        != reviews["text_prepared"]
    )

    # 7. Report results by product category.
    by_category = {}

    for category, group in reviews.groupby(
        "category",
        sort=True
    ):

        by_category[category] = {
            "rows": int(len(group)),
            "empty_prepared_text": int(
                (~group["text_valid"]).sum()
            ),
            "duplicate_candidate_rows": int(
                group["duplicate_candidate"].sum()
            ),
        }

    # 8. Build an audit report.
    report = {
        "step": "phase2_03_text_preparation",

        "input": (
            "data/processed/phase1_text_sample.csv"
        ),

        "output": (
            "data/processed/phase2_text_prepared.csv"
        ),

        "input_rows": int(len(reviews)),

        "output_rows": int(len(reviews)),

        "unique_products": int(
            reviews[
                ["category", "parent_asin"]
            ].drop_duplicates().shape[0]
        ),

        "empty_prepared_text": int(
            (~reviews["text_valid"]).sum()
        ),

        "under_20_words_after_preparation": int(
            (word_count < 20).sum()
        ),

        "text_changed_rows": int(
            changed.sum()
        ),

        "duplicate_candidate_rows": int(
            reviews["duplicate_candidate"].sum()
        ),

        "redundant_signature_rows": (
            redundant_signatures
        ),

        "by_category": by_category,

        "policy": {
            "phase1_text_preserved": True,
            "rows_removed": 0,
            "unicode_normalization": "NFC",
            "whitespace_normalization": True,
            "stopwords_removed": False,
            "negation_words_removed": False,
            "duplicates_deleted": False,
        },

        "limitations": [
            "The sample is exploratory, not a test set.",
            "Phase 1 already performed light HTML cleaning.",
            "Duplicate signatures are not definitive duplicates.",
            "No TF-IDF vocabulary was fitted.",
        ],
    }

    # 9. Save the output files.
    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    reviews.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8"
    )

    REPORT.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # 10. Print a summary in the terminal.
    print(
        f"Input reviews: {report['input_rows']:,}"
    )

    print(
        f"Output reviews: {report['output_rows']:,}"
    )

    print(
        f"Products: {report['unique_products']:,}"
    )

    print(
        f"Empty prepared text: "
        f"{report['empty_prepared_text']:,}"
    )

    print(
        f"Texts changed: "
        f"{report['text_changed_rows']:,}"
    )

    print(
        "Under 20 words after preparation: "
        f"{report['under_20_words_after_preparation']:,}"
    )

    print(
        "Duplicate candidate rows: "
        f"{report['duplicate_candidate_rows']:,}"
    )

    print(
        "Redundant signature rows: "
        f"{report['redundant_signature_rows']:,}"
    )

    print(
        "Report: "
        "reports/phase2/text_preprocessing_audit.json"
    )


if __name__ == "__main__":
    main()
