"""Analyze class-level performance and ordinal prediction errors."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)

from phase3_08_benchmark import ROOT, LABELS
from phase3_13_category_modality_analysis import MODELS


INPUT = ROOT / "data/processed/phase3_test_predictions.csv"
REPORT_DIR = ROOT / "reports/phase3"
FIGURE_DIR = ROOT / "figures/phase3"


def analyze_errors(actual, predicted):
    signed_error = predicted - actual
    absolute_error = np.abs(signed_error)

    polarity_reversal = (
        ((actual <= 2) & (predicted >= 4))
        | ((actual >= 4) & (predicted <= 2))
    )

    return {
        "exact_accuracy": np.mean(absolute_error == 0),
        "within_one_accuracy": np.mean(absolute_error <= 1),
        "severe_error_rate": np.mean(absolute_error >= 2),
        "very_severe_error_rate": np.mean(absolute_error >= 3),
        "overprediction_rate": np.mean(signed_error > 0),
        "underprediction_rate": np.mean(signed_error < 0),
        "mean_signed_error": np.mean(signed_error),
        "polarity_reversal_rate": np.mean(polarity_reversal),
    }


def build_reports(data):
    actual = data["rating"].to_numpy()

    class_rows = []
    error_rows = []
    confusion_rows = []

    for model in MODELS:
        predicted = data[model].to_numpy()

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                actual,
                predicted,
                labels=LABELS,
                zero_division=0,
            )
        )

        for i, rating in enumerate(LABELS):
            class_rows.append({
                "model": model,
                "rating": rating,
                "precision": precision[i],
                "recall": recall[i],
                "f1": f1[i],
                "support": support[i],
            })

        error_rows.append({
            "model": model,
            **analyze_errors(actual, predicted),
        })

        matrix = confusion_matrix(
            actual, predicted, labels=LABELS
        )

        for i, true_rating in enumerate(LABELS):
            for j, predicted_rating in enumerate(LABELS):
                confusion_rows.append({
                    "model": model,
                    "actual": true_rating,
                    "predicted": predicted_rating,
                    "count": matrix[i, j],
                })

    return (
        pd.DataFrame(class_rows),
        pd.DataFrame(error_rows),
        pd.DataFrame(confusion_rows),
    )


def plot_confusion_matrices(data):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    models = [
        ("text_only", "Text-only Logistic Regression"),
        ("fusion", "Fusion Logistic Regression"),
    ]

    for ax, (model, title) in zip(axes, models):
        matrix = confusion_matrix(
            data["rating"],
            data[model],
            labels=LABELS,
            normalize="true",
        )

        ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=LABELS,
        ).plot(
            ax=ax,
            cmap="Blues",
            values_format=".1%",
            colorbar=False,
            im_kw={"vmin": 0, "vmax": 1},
        )

        ax.set_title(title)
        ax.set_xlabel("Predicted Rating")
        ax.set_ylabel("Actual Rating")

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / "confusion_matrix_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    data = pd.read_csv(INPUT)

    classes, errors, matrices = build_reports(data)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    classes.to_csv(
        REPORT_DIR / "per_class_metrics.csv", index=False
    )

    errors.to_csv(
        REPORT_DIR / "error_summary.csv", index=False
    )

    matrices.to_csv(
        REPORT_DIR / "confusion_matrices.csv", index=False
    )

    plot_confusion_matrices(data)

    print("Per-class metrics for selected and fusion models:")
    print(classes.loc[
        classes["model"].isin(["text_only", "fusion"])
    ].round(4).to_string(index=False))

    print("\nOrdinal error summary:")
    print(errors.round(4).to_string(index=False))

    print("\nClass-level error analysis completed.")


if __name__ == "__main__":
    main()