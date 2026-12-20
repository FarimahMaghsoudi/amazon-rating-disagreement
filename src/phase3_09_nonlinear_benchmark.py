"""Compare linear and nonlinear models using LSA fusion."""

import json

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from phase3_features import (
    TARGET,
    STRUCTURED_FEATURES,
    build_structured_preprocessor,
    build_text_preprocessor,
)
from phase3_08_benchmark import (
    ROOT,
    SEED,
    LABELS,
    load_data,
    evaluate,
)

REPORT_DIR = ROOT / "reports/phase3"
FEATURES = STRUCTURED_FEATURES + ["review_text"]
N_COMPONENTS = 100


def build_lsa_preprocessor():
    text = Pipeline([
        ("tfidf", build_text_preprocessor()),
        ("svd", TruncatedSVD(
            n_components=N_COMPONENTS,
            random_state=SEED,
        )),
        ("normalize", Normalizer()),
    ])

    return ColumnTransformer([
        ("structured", build_structured_preprocessor(), STRUCTURED_FEATURES),
        ("text", text, "review_text"),
    ])


def build_models():
    return {
        "lsa_logistic": LogisticRegression(
            C=1.0,
            solver="lbfgs",
            class_weight="balanced",
            max_iter=1000,
            random_state=SEED,
        ),
        "lsa_random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
    }


def save_comparison(results):
    baseline = json.loads(
        (REPORT_DIR / "baseline_metrics.json").read_text(encoding="utf-8")
    )

    logistic = json.loads(
        (REPORT_DIR / "logistic_benchmarks.json").read_text(encoding="utf-8")
    )

    metrics = {"dummy": baseline["metrics"]}

    for name, result in logistic["results"].items():
        metrics[name] = result["metrics"]

    for name, result in results.items():
        metrics[name] = result["metrics"]

    comparison = pd.DataFrame.from_dict(metrics, orient="index")
    comparison = comparison.sort_values("macro_f1", ascending=False)

    comparison.to_csv(
        REPORT_DIR / "initial_benchmark.csv",
        index_label="model",
    )

    print("\nInitial benchmark comparison:")
    print(comparison.round(4).to_string())


def main():
    data = load_data()

    train = data.loc[data["split"] == "train"]
    validation = data.loc[data["split"] == "validation"]

    results = {}

    for name, classifier in build_models().items():
        print(f"\nTraining: {name}")

        model = Pipeline([
            ("preprocessor", build_lsa_preprocessor()),
            ("classifier", classifier),
        ])

        model.fit(train[FEATURES], train[TARGET])
        predictions = model.predict(validation[FEATURES])

        results[name] = {
            "parameters": classifier.get_params(deep=False),
            "metrics": evaluate(validation[TARGET], predictions),
            "classification_report": classification_report(
                validation[TARGET],
                predictions,
                labels=LABELS,
                output_dict=True,
                zero_division=0,
            ),
        }

        if hasattr(classifier, "n_iter_"):
            results[name]["iterations"] = int(classifier.n_iter_.max())

        print(pd.Series(results[name]["metrics"]).round(4))

    report = {
        "fit_split": "train",
        "evaluation_split": "validation",
        "lsa_components": N_COMPONENTS,
        "fusion_features": N_COMPONENTS + len(STRUCTURED_FEATURES),
        "results": results,
    }

    (REPORT_DIR / "nonlinear_benchmarks.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    save_comparison(results)


if __name__ == "__main__":
    main()