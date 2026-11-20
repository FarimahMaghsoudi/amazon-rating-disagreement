
"""Phase 2, Step 5: exploratory TF-IDF representation.

This vectorizer is fitted to the exploratory sample.
Do not reuse it for held-out prediction in Phase 3.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


# 1. File paths
ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/phase2_structured_features.csv"

MATRIX_PATH = ROOT / "data/processed/phase2_tfidf_matrix.npz"
VOCAB_PATH = ROOT / "data/processed/phase2_tfidf_vocabulary.csv"
ROWS_PATH = ROOT / "data/processed/phase2_tfidf_rows.csv"

REPORT_PATH = ROOT / "reports/phase2/tfidf_audit.json"
TOP_PATH = ROOT / "reports/phase2/tfidf_top_terms.csv"


# 2. TF-IDF configuration
TEXT_COLUMN = "text_prepared"

REQUIRED_COLUMNS = [
    "category",
    "parent_asin",
    "rating_group",
    TEXT_COLUMN,
]

MIN_DF = 5
MAX_DF = 0.95
MAX_FEATURES = 6000
TOP_N = 15


# 3. Hash the input file to verify row alignment later
def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# 4. Extract top terms from a TF-IDF matrix
def top_terms_record(matrix, terms, scope):
    if matrix.shape[0] == 0:
        return []

    averages = np.asarray(
        matrix.mean(axis=0)
    ).ravel()

    document_frequency = matrix.getnnz(axis=0)

    order = np.argsort(
        -averages,
        kind="stable"
    )[:TOP_N]

    results = []

    for rank, column in enumerate(order, start=1):
        if averages[column] <= 0:
            continue

        results.append({
            "scope": scope,
            "rank": rank,
            "term": str(terms[column]),
            "mean_tfidf": round(
                float(averages[column]), 6
            ),
            "document_frequency": int(
                document_frequency[column]
            ),
        })

    return results


# 5. Main processing function
def main():

    if not INPUT.is_file():
        raise FileNotFoundError(
            f"Missing Phase 2 features: {INPUT}. "
            "Run Step 4 first."
        )

    reviews = pd.read_csv(
        INPUT,
        dtype=str,
        keep_default_na=False
    )

    missing = sorted(
        set(REQUIRED_COLUMNS) - set(reviews.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if reviews.empty:
        raise ValueError("Input file contains no reviews.")

    texts = reviews[TEXT_COLUMN]

    empty_count = int(
        texts.str.strip().eq("").sum()
    )

    if empty_count:
        raise ValueError(
            f"Found {empty_count} empty prepared reviews."
        )

    # 6. Configure and fit TF-IDF
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=MIN_DF,
        max_df=MAX_DF,
        max_features=MAX_FEATURES,
        sublinear_tf=True,
        smooth_idf=True,
        norm="l2",
        stop_words=None,
        dtype=np.float32,
    )

    matrix = vectorizer.fit_transform(texts)

    terms = vectorizer.get_feature_names_out()

    n_reviews, n_features = matrix.shape

    nonzeros_per_row = np.diff(
        matrix.indptr
    )

    zero_vectors = int(
        (nonzeros_per_row == 0).sum()
    )

    density_pct = (
        100 * matrix.nnz
        / (n_reviews * n_features)
    )

    # 7. Top terms across the complete sample
    top_rows = top_terms_record(
        matrix, terms, "all"
    )

    global_top_terms = [
        item["term"]
        for item in top_rows[:10]
    ]

    # 8. Top terms separately by category
    per_category = {}

    for category in sorted(
        reviews["category"].unique()
    ):

        mask = (
            reviews["category"].to_numpy()
            == category
        )

        category_matrix = matrix[mask]

        category_top = top_terms_record(
            category_matrix,
            terms,
            category
        )

        top_rows.extend(category_top)

        per_category[category] = {
            "reviews": int(mask.sum()),
            "top_terms": [
                item["term"]
                for item in category_top[:10]
            ],
        }

    # 9. Save vocabulary in matrix-column order
    vocabulary = pd.DataFrame({
        "column_index": np.arange(n_features),
        "term": terms,
        "document_frequency": matrix.getnnz(axis=0),
        "idf": vectorizer.idf_,
    })

    # 10. Preserve input row order for later analysis
    row_map = reviews[
        ["category", "parent_asin", "rating_group"]
    ].copy()

    row_map.insert(
        0,
        "row_index",
        np.arange(n_reviews)
    )

    # 11. Prepare audit report
    report = {
        "step": "phase2_05_tfidf_exploratory",

        "input": (
            "data/processed/"
            "phase2_structured_features.csv"
        ),

        "input_sha256": sha256_file(INPUT),

        "sample_role": (
            "exploratory; not a held-out test set"
        ),

        "reviews": int(n_reviews),

        "features": int(n_features),

        "nonzero_values": int(matrix.nnz),

        "density_percent": round(
            float(density_pct), 4
        ),

        "sparsity_percent": round(
            float(100 - density_pct), 4
        ),

        "zero_vectors": zero_vectors,

        "median_nonzero_terms_per_review": float(
            np.median(nonzeros_per_row)
        ),

        "parameters": {
            "ngram_range": [1, 2],
            "min_df": MIN_DF,
            "max_df": MAX_DF,
            "max_features": MAX_FEATURES,
            "lowercase": True,
            "sublinear_tf": True,
            "smooth_idf": True,
            "norm": "l2",
            "stop_words": None,
            "dtype": "float32",
        },

        "by_category": per_category,

        "top_terms_global": global_top_terms,

        "outputs": {
            "matrix": (
                "data/processed/"
                "phase2_tfidf_matrix.npz"
            ),
            "vocabulary": (
                "data/processed/"
                "phase2_tfidf_vocabulary.csv"
            ),
            "row_map": (
                "data/processed/"
                "phase2_tfidf_rows.csv"
            ),
            "top_terms": (
                "reports/phase2/"
                "tfidf_top_terms.csv"
            ),
        },

        "limitations": [
            "The sample was intentionally selected.",
            "IDF was fitted on the exploratory sample.",
            "Predictive evaluation requires train-only fit.",
            "Top TF-IDF terms do not prove aspect sentiment.",
            "Potential duplicate reviews were retained.",
        ],
    }

    # 12. Save all outputs
    MATRIX_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    sparse.save_npz(MATRIX_PATH, matrix)

    vocabulary.to_csv(
        VOCAB_PATH,
        index=False,
        encoding="utf-8"
    )

    row_map.to_csv(
        ROWS_PATH,
        index=False,
        encoding="utf-8"
    )

    pd.DataFrame(top_rows).to_csv(
        TOP_PATH,
        index=False,
        encoding="utf-8"
    )

    REPORT_PATH.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # 13. Print results
    print(f"Reviews: {n_reviews:,}")
    print(f"TF-IDF features: {n_features:,}")
    print(f"Matrix shape: {matrix.shape}")
    print(f"Nonzero weights: {matrix.nnz:,}")

    print(
        f"Sparsity: "
        f"{report['sparsity_percent']:.2f}%"
    )

    print(
        f"Zero TF-IDF vectors: {zero_vectors:,}"
    )

    print(
        "Median nonzero terms/review: "
        f"{report['median_nonzero_terms_per_review']:.0f}"
    )

    print(
        "Top terms overall: "
        + ", ".join(global_top_terms)
    )

    print(
        "Report: reports/phase2/tfidf_audit.json"
    )


if __name__ == "__main__":
    main()
