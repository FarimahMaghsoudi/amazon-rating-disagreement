
"""Phase 2, Step 7: sensitivity analysis of TF-IDF and LSA.

Compare the baseline and minimally filtered vocabulary
at 50 and 100 components. Do not use rating labels
for fitting or claim final model selection.
"""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


# --------------------------------------------------
# 1. Paths and parameters
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "phase2"
FIGURES = ROOT / "figures" / "phase2"

INPUT = DATA / "phase2_structured_features.csv"
BASE_MATRIX = DATA / "phase2_tfidf_matrix.npz"
BASE_VOCAB = DATA / "phase2_tfidf_vocabulary.csv"
ROW_MAP = DATA / "phase2_tfidf_rows.csv"
BASE_AUDIT = REPORTS / "tfidf_audit.json"

COMMON_WORDS = [
    "the", "it", "and", "to", "this",
    "is", "for", "of", "in"
]

NEGATION_WORDS = [
    "not", "no", "never", "nor", "without"
]

COMPONENTS = (50, 100)
SVD_SEED = 42
SAMPLE_SEED = 42
SAMPLE_SIZE = 400
NEIGHBORS = 10


# --------------------------------------------------
# 2. Verify the previous TF-IDF inputs
# --------------------------------------------------

def file_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def load_inputs():
    required = [
        INPUT, BASE_MATRIX, BASE_VOCAB,
        ROW_MAP, BASE_AUDIT
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Step 5 input: {path}"
            )

    audit = json.loads(
        BASE_AUDIT.read_text(encoding="utf-8")
    )

    if file_sha256(INPUT) != audit.get("input_sha256"):
        raise ValueError(
            "Input CSV has changed since Step 5. "
            "Rerun TF-IDF first."
        )

    frame = pd.read_csv(
        INPUT, dtype=str, keep_default_na=False
    )

    matrix = sparse.load_npz(
        BASE_MATRIX
    ).tocsr()

    vocabulary = pd.read_csv(
        BASE_VOCAB, keep_default_na=False
    )

    row_map = pd.read_csv(
        ROW_MAP, dtype=str, keep_default_na=False
    )

    if "text_prepared" not in frame.columns:
        raise ValueError(
            "Column text_prepared not found."
        )

    if not {
        "term", "column_index"
    }.issubset(vocabulary.columns):
        raise ValueError(
            "Vocabulary columns are missing."
        )

    if "row_index" not in row_map.columns:
        raise ValueError(
            "Row map is missing row_index."
        )

    if (
        matrix.shape != (len(frame), len(vocabulary))
        or len(row_map) != len(frame)
    ):
        raise ValueError(
            "TF-IDF, vocabulary, and row map disagree."
        )

    vocabulary_indices = pd.to_numeric(
        vocabulary["column_index"]
    ).to_numpy()

    row_indices = pd.to_numeric(
        row_map["row_index"]
    ).to_numpy()

    if not np.array_equal(
        vocabulary_indices,
        np.arange(matrix.shape[1])
    ):
        raise ValueError(
            "Vocabulary indices are not aligned."
        )

    if not np.array_equal(
        row_indices,
        np.arange(matrix.shape[0])
    ):
        raise ValueError(
            "Row indices are not aligned."
        )

    for key in (
        "category", "parent_asin", "rating_group"
    ):
        if key in row_map and key in frame:
            if not row_map[key].equals(frame[key]):
                raise ValueError(
                    f"Row map mismatch: {key}"
                )

    if not np.isfinite(matrix.data).all():
        raise ValueError(
            "Invalid values in baseline TF-IDF."
        )

    if frame["text_prepared"].str.strip().eq("").any():
        raise ValueError(
            "Prepared text contains empty reviews."
        )

    parameters = audit.get("parameters", {})

    expected = {
        "ngram_range": [1, 2],
        "min_df": 5,
        "max_df": 0.95,
        "max_features": 6000,
        "sublinear_tf": True,
        "smooth_idf": True,
        "norm": "l2",
    }

    for name, value in expected.items():
        if parameters.get(name) != value:
            raise ValueError(
                f"Unexpected TF-IDF setting: {name}"
            )

    if parameters.get("stop_words") is not None:
        raise ValueError(
            "Expected baseline without stop-word removal."
        )

    terms = vocabulary["term"].astype(str).to_numpy()

    return frame, matrix, terms


# --------------------------------------------------
# 3. Compute nearest neighbors in TF-IDF
# --------------------------------------------------

def neighbors_for_sample(matrix, indices, count):
    selected = matrix[indices]

    similarity = (
        selected @ selected.T
    ).toarray()

    np.fill_diagonal(
        similarity, -np.inf
    )

    return np.argsort(
        -similarity,
        axis=1,
        kind="stable"
    )[:, :count]


# --------------------------------------------------
# 4. Compute nearest neighbors in LSA
# --------------------------------------------------

def projected_neighbors(embedding, indices, count):
    selected = normalize(
        embedding[indices],
        norm="l2"
    )

    similarity = selected @ selected.T

    np.fill_diagonal(
        similarity, -np.inf
    )

    return np.argsort(
        -similarity,
        axis=1,
        kind="stable"
    )[:, :count]


# --------------------------------------------------
# 5. Compare the neighbor sets
# --------------------------------------------------

def mean_neighbor_overlap(reference, projected):
    overlaps = []

    for original, reduced in zip(
        reference, projected
    ):
        common = set(original).intersection(reduced)

        overlaps.append(
            len(common) / len(original)
        )

    return float(np.mean(overlaps))


# --------------------------------------------------
# 6. Run the sensitivity experiment
# --------------------------------------------------

def main():
    frame, base_matrix, base_terms = load_inputs()

    n_rows = len(frame)

    sample_size = min(
        SAMPLE_SIZE, n_rows
    )

    if sample_size <= NEIGHBORS:
        raise ValueError(
            "Not enough reviews for the diagnostic."
        )

    rng = np.random.default_rng(
        SAMPLE_SEED
    )

    sample_indices = np.sort(
        rng.choice(
            n_rows,
            size=sample_size,
            replace=False
        )
    )

    print(f"Reviews: {n_rows:,}")
    print(
        f"Fixed diagnostic sample: "
        f"{sample_size} reviews"
    )

    # ----------------------------------------------
    # 7. Build the alternative TF-IDF representation
    # ----------------------------------------------

    print("Building minimally filtered TF-IDF...")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.95,
        max_features=6000,
        sublinear_tf=True,
        smooth_idf=True,
        norm="l2",
        stop_words=COMMON_WORDS,
        dtype=np.float32,
    )

    filtered_matrix = vectorizer.fit_transform(
        frame["text_prepared"]
    ).tocsr()

    filtered_terms = (
        vectorizer.get_feature_names_out()
    )

    if set(COMMON_WORDS).intersection(
        set(filtered_terms)
    ):
        raise ValueError(
            "A removed common word remains."
        )

    if filtered_matrix.shape[0] != n_rows:
        raise ValueError(
            "Number of reviews changed."
        )

    DATA.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(
        DATA / "phase2_tfidf_filtered_matrix.npz",
        filtered_matrix
    )

    pd.DataFrame({
        "column_index": np.arange(
            len(filtered_terms)
        ),
        "term": filtered_terms,
        "idf": vectorizer.idf_,
    }).to_csv(
        DATA / "phase2_tfidf_filtered_vocabulary.csv",
        index=False
    )

    variants = [
        ("baseline", base_matrix, base_terms),
        ("filtered", filtered_matrix, filtered_terms),
    ]

    results = []
    top_terms = []

    # ----------------------------------------------
    # 8. Run LSA for each configuration
    # ----------------------------------------------

    for variant, matrix, terms in variants:
        if min(matrix.shape) <= max(COMPONENTS):
            raise ValueError(
                f"Not enough features: {variant}"
            )

        original_neighbors = neighbors_for_sample(
            matrix,
            sample_indices,
            NEIGHBORS
        )

        for k in COMPONENTS:
            print(
                f"Running LSA: {variant}, "
                f"k={k}, seed={SVD_SEED}..."
            )

            svd = TruncatedSVD(
                n_components=k,
                algorithm="randomized",
                n_iter=7,
                random_state=SVD_SEED,
            )

            embedding = svd.fit_transform(
                matrix
            ).astype(np.float32)

            embedding_l2 = normalize(
                embedding,
                norm="l2"
            ).astype(np.float32)

            filename = (
                f"phase2_lsa_{variant}_"
                f"k{k}_seed{SVD_SEED}_l2.npy"
            )

            np.save(
                DATA / filename,
                embedding_l2
            )

            new_neighbors = projected_neighbors(
                embedding_l2,
                sample_indices,
                NEIGHBORS
            )

            overlap = mean_neighbor_overlap(
                original_neighbors,
                new_neighbors
            )

            # Inspect terms with the strongest
            # absolute loadings in component 1.
            order = np.argsort(
                -np.abs(svd.components_[0]),
                kind="stable"
            )[:10]

            leading_terms = [
                str(terms[i]) for i in order
            ]

            for rank, term in enumerate(
                leading_terms,
                start=1
            ):
                top_terms.append({
                    "representation": variant,
                    "components": k,
                    "rank": rank,
                    "term": term,
                })

            results.append({
                "representation": variant,

                "components": k,

                "vocabulary_size": int(
                    matrix.shape[1]
                ),

                "explained_variance_percent": round(
                    float(
                        svd.explained_variance_ratio_
                        .sum() * 100
                    ),
                    4
                ),

                "neighbor_overlap_at_10_percent": round(
                    overlap * 100,
                    2
                ),

                "zero_projected_vectors": int(
                    (
                        np.linalg.norm(
                            embedding,
                            axis=1
                        ) == 0
                    ).sum()
                ),

                "component_1_top_terms": (
                    ", ".join(leading_terms)
                ),

                "embedding_file": (
                    f"data/processed/{filename}"
                ),
            })

    # ----------------------------------------------
    # 9. Save comparison outputs
    # ----------------------------------------------

    results_path = (
        REPORTS / "representation_sensitivity_results.csv"
    )

    terms_path = (
        REPORTS / "representation_sensitivity_terms.csv"
    )

    pd.DataFrame(results).to_csv(
        results_path,
        index=False
    )

    pd.DataFrame(top_terms).to_csv(
        terms_path,
        index=False
    )

    # ----------------------------------------------
    # 10. Generate a diagnostic plot
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    for variant in ("baseline", "filtered"):
        subset = [
            row for row in results
            if row["representation"] == variant
        ]

        ax.plot(
            [
                row["components"]
                for row in subset
            ],
            [
                row["neighbor_overlap_at_10_percent"]
                for row in subset
            ],
            marker="o",
            label=variant,
        )

    ax.set_xlabel(
        "Number of LSA components"
    )

    ax.set_ylabel(
        "Mean top-10 neighbor overlap (%)"
    )

    ax.set_title(
        "LSA neighborhood preservation"
    )

    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()

    figure_path = (
        FIGURES / "representation_sensitivity_neighbors.png"
    )

    fig.savefig(
        figure_path,
        dpi=160
    )

    plt.close(fig)

    # ----------------------------------------------
    # 11. Build the audit report
    # ----------------------------------------------

    report = {
        "step": "phase2_07_representation_sensitivity",

        "sample_role": (
            "exploratory; not an independent test set"
        ),

        "source_sha256": file_sha256(INPUT),

        "reviews": n_rows,

        "baseline_vocabulary_size": int(
            base_matrix.shape[1]
        ),

        "filtered_vocabulary_size": int(
            filtered_matrix.shape[1]
        ),

        "removed_general_words": COMMON_WORDS,

        "negation_words_explicitly_removed": [],

        "negation_words_in_filtered_vocabulary": [
            word
            for word in NEGATION_WORDS
            if word in set(filtered_terms)
        ],

        "components_tested": list(COMPONENTS),

        "svd_seed": SVD_SEED,

        "diagnostic_sample_seed": SAMPLE_SEED,

        "diagnostic_sample_size": sample_size,

        "neighbors": NEIGHBORS,

        "neighbor_overlap_definition": (
            "Mean intersection of TF-IDF and LSA "
            "top-10 neighbors, divided by 10."
        ),

        "results": results,

        "outputs": {
            "comparison": (
                results_path.relative_to(ROOT).as_posix()
            ),
            "component_terms": (
                terms_path.relative_to(ROOT).as_posix()
            ),
            "neighbor_plot": (
                figure_path.relative_to(ROOT).as_posix()
            ),
            "filtered_matrix": (
                "data/processed/"
                "phase2_tfidf_filtered_matrix.npz"
            ),
            "filtered_vocabulary": (
                "data/processed/"
                "phase2_tfidf_filtered_vocabulary.csv"
            ),
        },

        "limitations": [
            "Rating labels were not used in fitting.",
            "The sample is exploratory and selected.",
            "Overlap is not a semantic quality measure.",
            "Each vocabulary has its own reference neighborhood.",
            "Variance ratios across vocabularies are not directly comparable.",
            "Clustering was not performed in this step.",
            "Final parameters were not selected.",
            "Cross-category generalization was not tested.",
        ],
    }

    report_path = (
        REPORTS / "representation_sensitivity_audit.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # ----------------------------------------------
    # 12. Print summary
    # ----------------------------------------------

    print("\nSensitivity results:")

    columns = [
        "representation",
        "components",
        "explained_variance_percent",
        "neighbor_overlap_at_10_percent",
    ]

    print(
        pd.DataFrame(results)[columns]
        .to_string(index=False)
    )

    print(
        "Filtered negations retained: "
        + str(
            report[
                "negation_words_in_filtered_vocabulary"
            ]
        )
    )

    print(
        "Report: "
        + str(report_path.relative_to(ROOT))
    )

    print(
        "Figure: "
        + str(figure_path.relative_to(ROOT))
    )


if __name__ == "__main__":
    main()
