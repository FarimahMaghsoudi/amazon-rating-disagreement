"""Initial predictive benchmarks for Phase 3."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
)

from phase3_features import (
    TARGET,
    STRUCTURED_FEATURES,
    add_review_text,
    build_structured_preprocessor,
    build_text_preprocessor,
)
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/phase3_model_features.csv"
REPORT = ROOT / "reports/phase3/baseline_metrics.json"
LOGISTIC_REPORT = ROOT / "reports/phase3/logistic_benchmarks.json"

LABELS = [1, 2, 3, 4, 5]
SEED = 42


def load_data():
    data = pd.read_csv(
        INPUT,
        keep_default_na=False,
        na_values={column: [""] for column in STRUCTURED_FEATURES},
    )

    return add_review_text(data)


def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=LABELS,
            average="macro", zero_division=0,
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=LABELS,
            average="weighted", zero_division=0,
        ),
        "mae": mean_absolute_error(y_true, y_pred),
    }


def main():
    data = load_data()

    train = data.loc[data["split"] == "train"]
    validation = data.loc[data["split"] == "validation"]

    y_train = train[TARGET]
    y_val = validation[TARGET]

    # Dummy inputs: the baseline does not use actual features
    X_train = np.zeros((len(train), 1))
    X_val = np.zeros((len(validation), 1))

    model = DummyClassifier(
        strategy="most_frequent",
        random_state=SEED,
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    metrics = evaluate(y_val, predictions)

    report = {
        "model": "DummyClassifier",
        "strategy": "most_frequent",
        "fit_split": "train",
        "evaluation_split": "validation",
        "train_reviews": len(train),
        "validation_reviews": len(validation),
        "majority_class": int(y_train.mode().iloc[0]),
        "metrics": metrics,
        "classification_report": classification_report(
            y_val,
            predictions,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("Baseline metrics:")
    print(pd.Series(metrics).round(4))

    print("\nClassification report:")
    print(classification_report(
        y_val, predictions, labels=LABELS, zero_division=0,
    ))
    run_logistic_benchmarks(train, validation)

def build_logistic_models():
    text = ColumnTransformer(
        [("text", build_text_preprocessor(), "review_text")],
        sparse_threshold=1.0,
    )

    fusion = ColumnTransformer(
        [
            ("structured", build_structured_preprocessor(), STRUCTURED_FEATURES),
            ("text", build_text_preprocessor(), "review_text"),
        ],
        sparse_threshold=1.0,
    )

    preprocessors = {
        "structured_only": (
            build_structured_preprocessor(),
            STRUCTURED_FEATURES,
        ),
        "text_only": (
            text,
            ["review_text"],
        ),
        "fusion": (
            fusion,
            STRUCTURED_FEATURES + ["review_text"],
        ),
    }

    return {
        name: (
            Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", LogisticRegression(
                    C=1.0,
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=SEED,
                )),
            ]),
            features,
        )
        for name, (preprocessor, features) in preprocessors.items()
    }

def run_logistic_benchmarks(train, validation):
    results = {}

    for name, (model, features) in build_logistic_models().items():
        print(f"\nTraining: {name}")

        model.fit(train[features], train[TARGET])
        predictions = model.predict(validation[features])

        results[name] = {
            "metrics": evaluate(validation[TARGET], predictions),
            "iterations": int(
                model.named_steps["classifier"].n_iter_.max()
            ),
            "classification_report": classification_report(
                validation[TARGET],
                predictions,
                labels=LABELS,
                output_dict=True,
                zero_division=0,
            ),
        }

        print(pd.Series(results[name]["metrics"]).round(4))

    report = {
        "model": "LogisticRegression",
        "fit_split": "train",
        "evaluation_split": "validation",
        "parameters": {
            "C": 1.0,
            "solver": "lbfgs",
            "class_weight": "balanced",
            "max_iter": 1000,
            "random_state": SEED,
        },
        "results": results,
    }

    LOGISTIC_REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    comparison = pd.DataFrame({
        name: result["metrics"]
        for name, result in results.items()
    }).T

    print("\nLogistic Regression comparison:")
    print(comparison.round(4).to_string())
    
if __name__ == "__main__":
    main()
