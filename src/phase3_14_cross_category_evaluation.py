"""Evaluate generalization to held-out product categories."""

import pandas as pd

from sklearn.base import clone

from phase3_features import TARGET, GROUP
from phase3_08_benchmark import (
    ROOT,
    load_data,
    evaluate,
    build_logistic_models,
)


REPORT_DIR = ROOT / "reports/phase3"


def evaluate_category(model, features, train, test):
    fitted = clone(model)

    fitted.fit(train[features], train[TARGET])
    predictions = fitted.predict(test[features])

    return evaluate(test[TARGET], predictions)


def main():
    data = load_data()

    train = data.loc[
        data["split"].isin(["train", "validation"])
    ]

    test = data.loc[data["split"] == "test"]

    categories = sorted(test["category"].unique())
    models = build_logistic_models()

    rows = []

    for name, (model, features) in models.items():
        print(f"\nPooled training: {name}", flush=True)

        pooled = clone(model)
        pooled.fit(train[features], train[TARGET])

        for category in categories:
            target_test = test.loc[test["category"] == category]

            predictions = pooled.predict(target_test[features])

            rows.append({
                "category": category,
                "model": name,
                "protocol": "pooled",
                "train_reviews": len(train),
                "test_reviews": len(target_test),
                **evaluate(target_test[TARGET], predictions),
            })

            source_train = train.loc[train["category"] != category]

            if category in source_train["category"].unique():
                raise ValueError("Held-out category found in training.")

            if set(source_train[GROUP]) & set(target_test[GROUP]):
                raise ValueError("Product overlap in LOCO evaluation.")

            print(f"LOCO: {name} | {category}", flush=True)

            metrics = evaluate_category(
                model, features, source_train, target_test
            )

            rows.append({
                "category": category,
                "model": name,
                "protocol": "loco",
                "train_reviews": len(source_train),
                "test_reviews": len(target_test),
                **metrics,
            })

    results = pd.DataFrame(rows)

    results.to_csv(
        REPORT_DIR / "cross_category_benchmark.csv",
        index=False,
    )

    comparison = results.pivot(
        index=["category", "model"],
        columns="protocol",
        values="macro_f1",
    ).reset_index()

    comparison["delta_macro_f1"] = (
        comparison["loco"] - comparison["pooled"]
    )

    comparison.to_csv(
        REPORT_DIR / "cross_category_comparison.csv",
        index=False,
    )

    print("\nCross-category Macro-F1 comparison:")
    print(comparison.round(4).to_string(index=False))


if __name__ == "__main__":
    main()