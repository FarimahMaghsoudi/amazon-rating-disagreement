"""Validate train-only structured and text preprocessing."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase3_features import (
    STRUCTURED_FEATURES,
    add_review_text,
    build_structured_preprocessor,
    build_text_preprocessor,
)


ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/phase3_model_features.csv"
REPORT = ROOT / "reports/phase3/preprocessing_audit.json"


def main():
    data = pd.read_csv(
        INPUT,
        keep_default_na=False,
        na_values={column: [""] for column in STRUCTURED_FEATURES},
    )

    data = add_review_text(data)

    train = data.loc[data["split"] == "train"]
    validation = data.loc[data["split"] == "validation"]

    # Structured preprocessing
    structured = build_structured_preprocessor()

    X_train_struct = structured.fit_transform(train)
    X_val_struct = structured.transform(validation)

    # Text preprocessing
    vectorizer = build_text_preprocessor()

    X_train_text = vectorizer.fit_transform(train["review_text"])
    X_val_text = vectorizer.transform(validation["review_text"])

    # Check matrix dimensions
    if X_train_struct.shape != (len(train), len(STRUCTURED_FEATURES)):
        raise ValueError("Unexpected structured training dimensions.")

    if X_val_struct.shape != (len(validation), len(STRUCTURED_FEATURES)):
        raise ValueError("Unexpected structured validation dimensions.")

    if X_train_text.shape[0] != len(train):
        raise ValueError("Text training row count changed.")

    if X_val_text.shape[0] != len(validation):
        raise ValueError("Text validation row count changed.")

    if X_train_text.shape[1] != X_val_text.shape[1]:
        raise ValueError("Text feature dimensions do not match.")

    # Check missing or invalid values
    matrices = [
        X_train_struct,
        X_val_struct,
        X_train_text.data,
        X_val_text.data,
    ]

    if not all(np.isfinite(matrix).all() for matrix in matrices):
        raise ValueError("Non-finite preprocessed values found.")

    report = {
        "fit_split": "train",
        "transformed_splits": ["train", "validation"],
        "test_transformed": False,
        "structured": {
            "train_shape": list(X_train_struct.shape),
            "validation_shape": list(X_val_struct.shape),
            "feature_count": len(STRUCTURED_FEATURES),
        },
        "text": {
            "train_shape": list(X_train_text.shape),
            "validation_shape": list(X_val_text.shape),
            "vocabulary_size": len(vectorizer.vocabulary_),
            "train_zero_vectors": int(
                (X_train_text.getnnz(axis=1) == 0).sum()
            ),
            "validation_zero_vectors": int(
                (X_val_text.getnnz(axis=1) == 0).sum()
            ),
            "train_density": round(
                X_train_text.nnz
                / (X_train_text.shape[0] * X_train_text.shape[1]),
                6,
            ),
        },
        "fusion_feature_count": (
            X_train_struct.shape[1] + X_train_text.shape[1]
        ),
        "status": "passed",
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print("\nPreprocessing validation completed.")


if __name__ == "__main__":
    main()