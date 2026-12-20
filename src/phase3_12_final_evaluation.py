"""Final held-out evaluation with frozen model configurations."""

import json

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report

from phase3_features import TARGET, GROUP
from phase3_08_benchmark import ROOT, LABELS, load_data, evaluate
from phase3_10_hyperparameter_tuning import build_experiments
from phase3_11_tuned_validation import build_tuned_model


REPORT_DIR = ROOT / "reports/phase3"
PREDICTIONS = ROOT / "data/processed/phase3_test_predictions.csv"


def main():
    data = load_data()

    train = data.loc[data["split"].isin(["train", "validation"])]
    test = data.loc[data["split"] == "test"]

    if set(train[GROUP]) & set(test[GROUP]):
        raise ValueError("Product overlap in final evaluation.")

    selection = json.loads(
        (REPORT_DIR / "tuned_validation_metrics.json").read_text(
            encoding="utf-8"
        )
    )

    best = pd.read_csv(REPORT_DIR / "best_cv_parameters.csv")
    experiments = build_experiments()

    configurations = {
        row.model: (row.model, json.loads(row.parameters))
        for row in best.itertuples(index=False)
    }

    # Controlled modality comparison
    matched_params = selection["results"]["text_only"]["parameters"]

    configurations["structured_matched"] = (
        "structured_only", matched_params
    )

    configurations["fusion_matched"] = (
        "fusion", matched_params
    )

    predictions = test[
        ["review_id", "parent_asin", "category", TARGET]
    ].reset_index(drop=True).copy()

    results = {}

    for name, (base_name, params) in configurations.items():
        print(f"\nFinal evaluation: {name}", flush=True)

        model, features = build_tuned_model(
            experiments[base_name], params
        )

        model.fit(train[features], train[TARGET])
        predicted = model.predict(test[features])

        predictions[name] = predicted

        results[name] = {
            "parameters": params,
            "metrics": evaluate(test[TARGET], predicted),
            "classification_report": classification_report(
                test[TARGET],
                predicted,
                labels=LABELS,
                output_dict=True,
                zero_division=0,
            ),
        }

        print(pd.Series(results[name]["metrics"]).round(4))

    # Final baseline
    dummy = DummyClassifier(strategy="most_frequent")

    dummy.fit(np.zeros((len(train), 1)), train[TARGET])
    dummy_predictions = dummy.predict(np.zeros((len(test), 1)))

    predictions["dummy"] = dummy_predictions

    results["dummy"] = {
        "parameters": {"strategy": "most_frequent"},
        "metrics": evaluate(test[TARGET], dummy_predictions),
        "classification_report": classification_report(
            test[TARGET],
            dummy_predictions,
            labels=LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }

    comparison = pd.DataFrame.from_dict(
        {
            name: result["metrics"]
            for name, result in results.items()
        },
        orient="index",
    )

    report = {
        "fit_splits": ["train", "validation"],
        "evaluation_split": "test",
        "training_reviews": len(train),
        "test_reviews": len(test),
        "training_products": train[GROUP].nunique(),
        "test_products": test[GROUP].nunique(),
        "selected_model_from_validation": selection["selected_model"],
        "controlled_comparison_parameters": matched_params,
        "results": results,
    }

    (REPORT_DIR / "final_test_metrics.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    comparison.to_csv(
        REPORT_DIR / "final_test_benchmark.csv",
        index_label="model",
    )

    predictions.to_csv(PREDICTIONS, index=False)

    print("\nFinal test benchmark:")
    print(comparison.round(4).to_string())

    print("\nSelected model from validation:", selection["selected_model"])
    print("Final held-out evaluation completed.")


if __name__ == "__main__":
    main()