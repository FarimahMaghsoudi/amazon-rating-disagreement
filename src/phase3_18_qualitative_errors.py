"""Sample reviews for qualitative prediction error analysis."""

import numpy as np
import pandas as pd

from phase3_08_benchmark import ROOT, SEED, load_data


INPUT = ROOT / "data/processed/phase3_test_predictions.csv"
OUTPUT = ROOT / "data/processed/phase3_qualitative_sample.csv"

KEYS = ["review_id", "parent_asin", "category", "rating"]

STRATA = [
    "polarity_reversal",
    "severe_non_reversal",
    "adjacent_error",
    "correct",
]

SAMPLES_PER_GROUP = 2


def classify_errors(data):
    actual = data["rating"]
    predicted = data["text_only"]

    distance = (predicted - actual).abs()

    reversal = (
        ((actual <= 2) & (predicted >= 4))
        | ((actual >= 4) & (predicted <= 2))
    )

    return np.select(
        [
            reversal,
            distance >= 2,
            distance == 1,
            distance == 0,
        ],
        STRATA,
        default="unknown",
    )


def sample_reviews(data):
    samples = []

    for category, group in data.groupby("category"):
        used_products = set()

        for stratum in STRATA:
            candidates = group.loc[
                (group["error_type"] == stratum)
                & ~group["parent_asin"].isin(used_products)
            ]

            selected = (
                candidates
                .sample(frac=1, random_state=SEED)
                .drop_duplicates("parent_asin")
                .head(SAMPLES_PER_GROUP)
            )

            samples.append(selected)

            used_products.update(selected["parent_asin"])

    sample = pd.concat(samples, ignore_index=True)

    sample.insert(
        0,
        "case_id",
        [f"Q{i:02d}" for i in range(1, len(sample) + 1)],
    )

    sample["annotation"] = ""
    sample["annotation_note"] = ""

    return sample


def main():
    features = load_data()

    features = features.loc[
        features["split"] == "test",
        KEYS + ["title", "text_prepared"],
    ]

    predictions = pd.read_csv(INPUT)

    data = predictions.merge(
        features,
        on=KEYS,
        validate="one_to_one",
    )

    if len(data) != len(predictions):
        raise ValueError("Prediction and review rows do not match.")

    data["error_type"] = classify_errors(data)

    sample = sample_reviews(data)

    columns = [
        "case_id",
        "category",
        "error_type",
        "review_id",
        "parent_asin",
        "rating",
        "text_only",
        "fusion",
        "title",
        "text_prepared",
        "annotation",
        "annotation_note",
    ]

    if OUTPUT.exists():
        raise FileExistsError(
            "Sample already exists. Preserve existing annotations."
        )

    sample[columns].to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print("Qualitative sample composition:")
    print(pd.crosstab(
        sample["category"],
        sample["error_type"],
    ))

    print("\nTotal reviews:", len(sample))
    print("Unique products:", sample["parent_asin"].nunique())
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()