"""Check consistency of Phase 3 data and benchmark results."""

import json

import numpy as np
import pandas as pd

from phase3_08_benchmark import ROOT, evaluate


DATA = ROOT / "data/processed/phase3_model_features.csv"
PREDICTIONS = ROOT / "data/processed/phase3_test_predictions.csv"
REPORTS = ROOT / "reports/phase3"
BENCHMARK = REPORTS / "final_test_benchmark.csv"

KEYS = ["review_id", "parent_asin", "category", "rating"]


def main():
    data = pd.read_csv(DATA, usecols=KEYS + ["split"])
    predictions = pd.read_csv(PREDICTIONS)
    benchmark = pd.read_csv(BENCHMARK, index_col=0)

    test = data.loc[data["split"] == "test", KEYS]

    exploratory = pd.read_csv(
        ROOT / "reports/phase1_selected_products.csv"
    )

    checks = {
        "unique_review_ids": data["review_id"].is_unique,
        "product_disjoint_splits": bool(
            data.groupby("parent_asin")["split"].nunique().eq(1).all()
        ),
        "exploratory_products_excluded": not bool(
            data["parent_asin"].isin(exploratory["parent_asin"]).any()
        ),
        "unique_prediction_ids": predictions["review_id"].is_unique,
        "test_predictions_complete": (
            len(test) == len(predictions)
            and set(test["review_id"]) == set(predictions["review_id"])
        ),
    }

    actual = test.sort_values("review_id").reset_index(drop=True)
    predicted = predictions.sort_values("review_id").reset_index(drop=True)

    checks["prediction_metadata_match"] = actual.equals(predicted[KEYS])

    metric_checks = {}

    for model in benchmark.index:
        metrics = evaluate(predictions["rating"], predictions[model])

        metric_checks[model] = all(
            np.isclose(
                value,
                benchmark.loc[model, metric],
                atol=0.000051,
                rtol=0,
            )
            for metric, value in metrics.items()
        )

    checks["benchmark_metrics_match"] = all(metric_checks.values())

    report = {
        "checks": checks,
        "model_metric_checks": metric_checks,
        "total_reviews": len(data),
        "total_products": data["parent_asin"].nunique(),
        "test_reviews": len(test),
        "models_checked": len(metric_checks),
        "status": "passed" if all(checks.values()) else "failed",
    }

    (REPORTS / "reproducibility_audit.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    if not all(checks.values()):
        raise RuntimeError("Reproducibility checks failed.")


if __name__ == "__main__":
    main()