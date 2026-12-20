"""Evaluate tuned models on the independent validation set."""

import json

import pandas as pd

from sklearn.base import clone
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

from phase3_features import TARGET
from phase3_08_benchmark import ROOT, LABELS, load_data, evaluate
from phase3_10_hyperparameter_tuning import build_experiments


REPORT_DIR = ROOT / "reports/phase3"


def build_tuned_model(experiment, parameters):
    preprocessor, classifier, features, _ = experiment

    model = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", clone(classifier).set_params(**parameters)),
    ])

    return model, features


def main():
    data = load_data()

    train = data.loc[data["split"] == "train"]
    validation = data.loc[data["split"] == "validation"]

    best = pd.read_csv(REPORT_DIR / "best_cv_parameters.csv")
    initial = pd.read_csv(
        REPORT_DIR / "initial_benchmark.csv",
        index_col="model",
    )

    experiments = build_experiments()
    results = {}

    for row in best.itertuples(index=False):
        name = row.model
        parameters = json.loads(row.parameters)

        print(f"\nTraining tuned model: {name}", flush=True)

        model, features = build_tuned_model(
            experiments[name], parameters
        )

        model.fit(train[features], train[TARGET])
        predictions = model.predict(validation[features])

        results[name] = {
            "parameters": parameters,
            "metrics": evaluate(validation[TARGET], predictions),
            "classification_report": classification_report(
                validation[TARGET],
                predictions,
                labels=LABELS,
                output_dict=True,
                zero_division=0,
            ),
        }

        classifier = model.named_steps["classifier"]

        if hasattr(classifier, "n_iter_"):
            results[name]["iterations"] = int(classifier.n_iter_.max())

        print(pd.Series(results[name]["metrics"]).round(4))

    baseline = json.loads(
        (REPORT_DIR / "baseline_metrics.json").read_text(
            encoding="utf-8"
        )
    )

    results["dummy"] = {
        "parameters": {"strategy": "most_frequent"},
        "metrics": baseline["metrics"],
        "classification_report": baseline["classification_report"],
    }

    comparison = pd.DataFrame.from_dict(
        {
            name: result["metrics"]
            for name, result in results.items()
        },
        orient="index",
    )

    comparison["initial_macro_f1"] = initial["macro_f1"]
    comparison["delta_macro_f1"] = (
        comparison["macro_f1"] - comparison["initial_macro_f1"]
    )

    comparison = comparison.sort_values(
        ["macro_f1", "mae"],
        ascending=[False, True],
    )

    selected = comparison.index[0]

    report = {
        "fit_split": "train",
        "evaluation_split": "validation",
        "test_used_for_evaluation": False,
        "selection_metric": "macro_f1",
        "tie_breaker": "lower_mae",
        "selected_model": selected,
        "selected_parameters": results[selected]["parameters"],
        "results": results,
    }

    (REPORT_DIR / "tuned_validation_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    comparison.to_csv(
        REPORT_DIR / "tuned_validation_benchmark.csv",
        index_label="model",
    )

    print("\nTuned validation comparison:")
    print(comparison.round(4).to_string())

    print(f"\nSelected model: {selected}")
    print("Selected parameters:", results[selected]["parameters"])


if __name__ == "__main__":
    main()