"""Group-aware hyperparameter tuning using training data only."""

import json

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold

from phase3_features import TARGET, GROUP
from phase3_08_benchmark import (
    ROOT,
    SEED,
    LABELS,
    load_data,
    build_logistic_models,
)
from phase3_09_nonlinear_benchmark import (
    FEATURES,
    build_lsa_preprocessor,
    build_models,
)


REPORT_DIR = ROOT / "reports/phase3"

LR_GRID = {
    "C": [0.1, 1.0, 10.0],
    "class_weight": [None, "balanced"],
}

RF_GRID = {
    "max_depth": [12, 20],
    "class_weight": [None, "balanced"],
}


def build_experiments():
    experiments = {}

    for name, (pipeline, features) in build_logistic_models().items():
        experiments[name] = (
            pipeline.named_steps["preprocessor"],
            pipeline.named_steps["classifier"],
            features,
            LR_GRID,
        )

    for name, classifier in build_models().items():
        grid = RF_GRID if name == "lsa_random_forest" else LR_GRID

        experiments[name] = (
            build_lsa_preprocessor(),
            classifier,
            FEATURES,
            grid,
        )

    return experiments


def make_folds(train):
    cv = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED,
    )

    folds = list(cv.split(
        train, train[TARGET], groups=train[GROUP]
    ))

    audit = []

    for i, (fit_idx, val_idx) in enumerate(folds, start=1):
        fit = train.iloc[fit_idx]
        val = train.iloc[val_idx]

        overlap = set(fit[GROUP]) & set(val[GROUP])

        if overlap:
            raise ValueError(f"Product leakage in fold {i}")

        audit.append({
            "fold": i,
            "train_reviews": len(fit),
            "validation_reviews": len(val),
            "train_products": fit[GROUP].nunique(),
            "validation_products": val[GROUP].nunique(),
            "product_overlap": len(overlap),
            "validation_rating_counts": {
                str(k): int(v)
                for k, v in val[TARGET].value_counts().sort_index().items()
            },
        })

    return folds, audit


def tune_model(name, experiment, train, folds):
    preprocessor, classifier, features, grid = experiment

    candidates = list(ParameterGrid(grid))
    scores = [[] for _ in candidates]

    for fold, (fit_idx, val_idx) in enumerate(folds, start=1):
        print(f"{name}: fold {fold}/3", flush=True)

        fit = train.iloc[fit_idx]
        val = train.iloc[val_idx]

        prep = clone(preprocessor)

        X_fit = prep.fit_transform(fit[features])
        X_val = prep.transform(val[features])

        for i, params in enumerate(candidates):
            model = clone(classifier).set_params(**params)

            model.fit(X_fit, fit[TARGET])
            predictions = model.predict(X_val)

            score = f1_score(
                val[TARGET],
                predictions,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )

            scores[i].append(score)

    return [
        {
            "model": name,
            "parameters": json.dumps(params),
            "fold_1": values[0],
            "fold_2": values[1],
            "fold_3": values[2],
            "mean_macro_f1": float(np.mean(values)),
            "std_macro_f1": float(np.std(values, ddof=1)),
        }
        for params, values in zip(candidates, scores)
    ]


def main():
    data = load_data()
    train = data.loc[data["split"] == "train"].reset_index(drop=True)

    folds, audit = make_folds(train)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    (REPORT_DIR / "cv_fold_audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print("Cross-validation folds:")
    print(json.dumps(audit, indent=2))

    results = []

    for name, experiment in build_experiments().items():
        results.extend(tune_model(name, experiment, train, folds))

    results = pd.DataFrame(results).sort_values(
        ["mean_macro_f1", "std_macro_f1"],
        ascending=[False, True],
    )

    results.to_csv(
        REPORT_DIR / "cv_tuning_results.csv",
        index=False,
    )

    best = results.drop_duplicates("model")

    best.to_csv(
        REPORT_DIR / "best_cv_parameters.csv",
        index=False,
    )

    print("\nBest configuration per model:")
    print(best.round(4).to_string(index=False))


if __name__ == "__main__":
    main()