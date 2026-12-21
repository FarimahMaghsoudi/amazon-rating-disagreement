"""Summarize reviewed qualitative annotations."""

import pandas as pd

from phase3_08_benchmark import ROOT


SAMPLE = ROOT / "data/processed/phase3_qualitative_sample.csv"
REPORT_DIR = ROOT / "reports/phase3"

ANNOTATIONS = REPORT_DIR / "qualitative_annotations.csv"
SUMMARY = REPORT_DIR / "qualitative_annotation_summary.csv"

OUTPUT = ROOT / "data/processed/phase3_qualitative_annotated.csv"

LABELS = [
    "clear_sentiment",
    "mixed_sentiment",
    "ambiguous_sentiment",
    "context_or_negation",
    "text_rating_mismatch",
    "insufficient_information",
    "other_or_uncertain",
]


def main():
    sample = pd.read_csv(SAMPLE)

    annotations = pd.read_csv(
        ANNOTATIONS,
        encoding="utf-8-sig",
    )

    if not annotations["annotation"].isin(LABELS).all():
        raise ValueError("Unknown annotation label.")

    data = sample.drop(
        columns=["annotation", "annotation_note"]
    ).merge(
        annotations,
        on="case_id",
        validate="one_to_one",
        how="outer",
        indicator=True,
    )

    if len(data) != 24 or not data["_merge"].eq("both").all():
        raise ValueError("Sample and annotations do not match.")

    data = data.drop(columns="_merge")

    data["prediction_status"] = (
        data["rating"].eq(data["text_only"])
        .map({True: "correct", False: "incorrect"})
    )

    summary = pd.crosstab(
        data["annotation"],
        data["prediction_status"],
    ).reindex(
        index=LABELS,
        columns=["correct", "incorrect"],
        fill_value=0,
    )

    summary["total"] = summary.sum(axis=1)

    summary.to_csv(SUMMARY)

    data.to_csv(
        OUTPUT,
        index=False,
        encoding="utf-8-sig",
    )

    print("Qualitative annotation summary:")
    print(summary.to_string())

    print("\nTotal annotated reviews:", len(data))


if __name__ == "__main__":
    main()