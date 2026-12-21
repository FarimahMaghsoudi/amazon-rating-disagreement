"""Supplementary sensitivity analysis for Phase 3."""

import re

import pandas as pd

from phase3_08_benchmark import (
    ROOT,
    evaluate,
    load_data,
    build_logistic_models,
)
from phase3_features import TARGET


PREDICTIONS = ROOT / "data/processed/phase3_test_predictions.csv"
OUTPUT = ROOT / "reports/phase3/sensitivity_analysis.csv"

MODELS = ["structured_only", "text_only", "fusion"]

RATING_PATTERN = re.compile(
    r"(?<![\w.])(?:[1-5](?:\.0)?|one|two|three|four|five)"
    r"(?:[\s-]+stars?\b|\s*/\s*5\b|\s+out\s+of\s+(?:5|five)\b)",
    re.IGNORECASE,
)


def summarize(data, experiment, subset, model):
    return {
        "experiment": experiment,
        "subset": subset,
        "model": model,
        "reviews": len(data),
        "products": data["parent_asin"].nunique(),
        **evaluate(data[TARGET], data[model]),
    }


def main():
    data = load_data()

    data["explicit_rating"] = data["review_text"].str.contains(
        RATING_PATTERN
    )

    development = data.loc[
        data["split"].isin(["train", "validation"])
    ].copy()

    test = data.loc[data["split"] == "test"].copy()

    predictions = pd.read_csv(
        PREDICTIONS,
        usecols=["review_id", *MODELS],
    )

    test = test.merge(
        predictions,
        on="review_id",
        how="left",
        validate="one_to_one",
    )

    assert test[MODELS].notna().all().all()

    print("Explicit rating mentions:")
    for name, frame in [
        ("Development", development),
        ("Test", test),
    ]:
        count = frame["explicit_rating"].sum()
        print(f"{name}: {count}/{len(frame)} ({count / len(frame):.2%})")

    # Remove explicit rating phrases from both datasets.
    for frame in [development, test]:
        frame["review_text"] = frame["review_text"].str.replace(
            RATING_PATTERN, " ", regex=True
        )

    model, features = build_logistic_models()["text_only"]

    model.set_params(
        classifier__C=0.1,
        classifier__class_weight="balanced",
    )

    model.fit(development[features], development[TARGET])
    test["text_masked"] = model.predict(test[features])

    results = []

    # Compare original and masked text predictions.
    text_subsets = {
        "all": test,
        "explicit_rating": test.loc[test["explicit_rating"]],
        "no_explicit_rating": test.loc[~test["explicit_rating"]],
    }

    for subset, frame in text_subsets.items():
        if not frame.empty:
            for name in ["text_only", "text_masked"]:
                results.append(
                    summarize(frame, "rating_masking", subset, name)
                )

    # Evaluate users absent from the development set.
    unseen = test.loc[
        ~test["user_id"].isin(development["user_id"])
    ]

    print(f"\nUnseen-user reviews: {len(unseen)}/{len(test)}")

    for subset, frame in [("all", test), ("unseen_users", unseen)]:
        if not frame.empty:
            for name in MODELS:
                results.append(
                    summarize(frame, "user_overlap", subset, name)
                )

    result = pd.DataFrame(results)
    result.to_csv(OUTPUT, index=False)

    print("\nSensitivity analysis:")
    print(result.round(4).to_string(index=False))

    print("\nSensitivity analysis completed.")


if __name__ == "__main__":
    main()