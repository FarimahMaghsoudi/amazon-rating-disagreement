
"""Phase 2, Step 6: TruncatedSVD/LSA on exploratory TF-IDF.

This is an unsupervised analysis. Ratings and product
categories are used only for visualization, not fitting.
"""

import argparse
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
from sklearn.preprocessing import normalize


# --------------------------------------------------
# 1. Input and output paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "phase2"
FIGURES = ROOT / "figures" / "phase2"

MATRIX_PATH = DATA / "phase2_tfidf_matrix.npz"
VOCAB_PATH = DATA / "phase2_tfidf_vocabulary.csv"
ROWS_PATH = DATA / "phase2_tfidf_rows.csv"

TFIDF_REPORT = REPORTS / "tfidf_audit.json"
TFIDF_INPUT = DATA / "phase2_structured_features.csv"

GENERAL_WORDS = {
    "the", "it", "and", "to", "this",
    "is", "my", "for", "of", "in"
}


# --------------------------------------------------
# 2. Check that Step 5 inputs are still consistent
# --------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def check_inputs():
    required = [
        MATRIX_PATH,
        VOCAB_PATH,
        ROWS_PATH,
        TFIDF_REPORT,
        TFIDF_INPUT,
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Step 5 input: {path}"
            )

    previous = json.loads(
        TFIDF_REPORT.read_text(encoding="utf-8")
    )

    actual_hash = sha256_file(TFIDF_INPUT)

    if previous.get("input_sha256") != actual_hash:
        raise ValueError(
            "TF-IDF source CSV has changed since Step 5. "
            "Rerun Step 5 before fitting LSA."
        )

    matrix = sparse.load_npz(
        MATRIX_PATH
    ).tocsr()

    vocabulary = pd.read_csv(
        VOCAB_PATH,
        keep_default_na=False
    )

    rows = pd.read_csv(
        ROWS_PATH,
        dtype={"parent_asin": str}
    )

    for column in ("column_index", "term"):
        if column not in vocabulary:
            raise ValueError(
                f"Missing vocabulary column: {column}"
            )

    for column in (
        "row_index",
        "category",
        "parent_asin",
        "rating_group"
    ):
        if column not in rows:
            raise ValueError(
                f"Missing row-map column: {column}"
            )

    if matrix.shape != (
        len(rows),
        len(vocabulary)
    ):
        raise ValueError(
            "Matrix shape does not match row map "
            "or vocabulary."
        )

    if not np.array_equal(
        rows["row_index"].to_numpy(),
        np.arange(len(rows))
    ):
        raise ValueError(
            "Row indices must start at zero "
            "and be consecutive."
        )

    if not np.array_equal(
        vocabulary["column_index"].to_numpy(),
        np.arange(len(vocabulary))
    ):
        raise ValueError(
            "Vocabulary indices do not match columns."
        )

    if not np.isfinite(matrix.data).all():
        raise ValueError(
            "TF-IDF contains invalid numeric values."
        )

    if min(matrix.shape) == 0:
        raise ValueError("TF-IDF matrix is empty.")

    terms = vocabulary["term"].astype(str).to_numpy()

    return matrix, terms, rows


# --------------------------------------------------
# 3. Interpret LSA components using term loadings
# --------------------------------------------------

def top_component_terms(
    components,
    terms,
    n_terms=10,
    first_n=5
):
    records = []

    for component_idx in range(
        min(first_n, len(components))
    ):
        weights = components[component_idx]

        highest = np.argsort(
            -weights,
            kind="stable"
        )[:n_terms]

        lowest = np.argsort(
            weights,
            kind="stable"
        )[:n_terms]

        for side, indices in (
            ("highest_loading", highest),
            ("lowest_loading", lowest)
        ):
            for rank, idx in enumerate(
                indices,
                start=1
            ):
                records.append({
                    "component": component_idx + 1,
                    "side": side,
                    "rank": rank,
                    "term": str(terms[idx]),
                    "loading": round(
                        float(weights[idx]), 7
                    ),
                })

    return records


# --------------------------------------------------
# 4. Draw a two-dimensional visualization
# --------------------------------------------------

def plot_groups(
    coords,
    rows,
    column,
    title,
    output
):
    fig, ax = plt.subplots(figsize=(9, 6))

    labels = rows[column].astype(str).to_numpy()

    for label in sorted(set(labels)):
        mask = labels == label

        ax.scatter(
            coords[mask, 1],
            coords[mask, 2],
            s=8,
            alpha=0.20,
            rasterized=True,
            label=(
                f"{label} "
                f"(n={int(mask.sum()):,})"
            ),
        )

    ax.set_xlabel("LSA component 2")
    ax.set_ylabel("LSA component 3")
    ax.set_title(title)
    ax.legend(markerscale=2, fontsize=8)

    fig.tight_layout()
    fig.savefig(output, dpi=160)

    plt.close(fig)


# --------------------------------------------------
# 5. Main
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="TruncatedSVD on exploratory TF-IDF"
    )

    parser.add_argument(
        "--components",
        type=int,
        default=50
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    matrix, terms, rows = check_inputs()

    if (
        args.components < 3
        or args.components >= min(matrix.shape)
    ):
        parser.error(
            "Number of components must be >= 3 "
            "and smaller than both matrix dimensions."
        )

    tag = (
        f"k{args.components}_seed{args.seed}"
    )

    REPORTS.mkdir(
        parents=True, exist_ok=True
    )

    FIGURES.mkdir(
        parents=True, exist_ok=True
    )

    # ----------------------------------------------
    # 6. Fit the dimensionality-reduction model
    # ----------------------------------------------

    svd = TruncatedSVD(
        n_components=args.components,
        algorithm="randomized",
        n_iter=7,
        random_state=args.seed,
    )

    coords = svd.fit_transform(
        matrix
    ).astype(np.float32)

    coords_l2 = normalize(
        coords,
        norm="l2"
    ).astype(np.float32)

    variance = svd.explained_variance_ratio_
    cumulative = np.cumsum(variance)

    zero_rows = int(
        (
            np.linalg.norm(
                coords,
                axis=1
            ) == 0
        ).sum()
    )

    # ----------------------------------------------
    # 7. Save the numerical representations
    # ----------------------------------------------

    raw_output = (
        DATA / f"phase2_lsa_{tag}.npy"
    )

    norm_output = (
        DATA / f"phase2_lsa_{tag}_l2.npy"
    )

    np.save(raw_output, coords)
    np.save(norm_output, coords_l2)

    # ----------------------------------------------
    # 8. Inspect component-term relationships
    # ----------------------------------------------

    term_rows = top_component_terms(
        svd.components_,
        terms
    )

    term_output = (
        REPORTS
        / f"lsa_{tag}_component_terms.csv"
    )

    pd.DataFrame(term_rows).to_csv(
        term_output,
        index=False,
        encoding="utf-8"
    )

    # ----------------------------------------------
    # 9. Draw figures
    # ----------------------------------------------

    category_fig = (
        FIGURES
        / f"lsa_{tag}_by_category.png"
    )

    rating_fig = (
        FIGURES
        / f"lsa_{tag}_by_rating_group.png"
    )

    variance_fig = (
        FIGURES
        / f"lsa_{tag}_variance.png"
    )

    plot_groups(
        coords,
        rows,
        "category",
        "Exploratory LSA by product category",
        category_fig
    )

    plot_groups(
        coords,
        rows,
        "rating_group",
        "Exploratory LSA by rating group",
        rating_fig
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        np.arange(1, args.components + 1),
        cumulative,
        linewidth=2
    )

    ax.set_xlabel("Number of LSA components")

    ax.set_ylabel(
        "Cumulative explained variance ratio"
    )

    ax.set_ylim(
        bottom=0,
        top=max(
            0.05,
            min(1.0, cumulative[-1] * 1.08)
        )
    )

    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(variance_fig, dpi=160)

    plt.close(fig)

    # ----------------------------------------------
    # 10. Create an audit report
    # ----------------------------------------------

    comp1_top = [
        item["term"]
        for item in term_rows
        if (
            item["component"] == 1
            and item["side"] == "highest_loading"
        )
    ]

    report = {
        "step": "phase2_06_truncated_svd_lsa",

        "source": (
            "data/processed/"
            "phase2_tfidf_matrix.npz"
        ),

        "sample_role": (
            "exploratory; no held-out test set used"
        ),

        "input_shape": [
            int(x) for x in matrix.shape
        ],

        "output_shape": [
            int(x) for x in coords.shape
        ],

        "n_components": args.components,

        "random_state": args.seed,

        "algorithm": "randomized",

        "n_iter": 7,

        "explained_variance_ratio_sum": round(
            float(cumulative[-1]), 6
        ),

        "explained_variance_ratio_first_3": [
            round(float(x), 6)
            for x in variance[:3]
        ],

        "cumulative_explained_variance_first_3": (
            round(float(cumulative[2]), 6)
        ),

        "zero_projected_vectors": zero_rows,

        "component_1_highest_loading_terms": (
            comp1_top
        ),

        "component_1_general_words_in_top_10": (
            sorted(set(comp1_top) & GENERAL_WORDS)
        ),

        "labels_used_for_fit": False,

        "labels_used_for_plots_only": True,

        "normalized_for_cosine_comparison": True,

        "outputs": {
            "raw_embedding": (
                raw_output.relative_to(ROOT).as_posix()
            ),

            "l2_embedding": (
                norm_output.relative_to(ROOT).as_posix()
            ),

            "component_terms": (
                term_output.relative_to(ROOT).as_posix()
            ),

            "category_figure": (
                category_fig.relative_to(ROOT).as_posix()
            ),

            "rating_figure": (
                rating_fig.relative_to(ROOT).as_posix()
            ),

            "variance_figure": (
                variance_fig.relative_to(ROOT).as_posix()
            ),
        },

        "limitations": [
            "Intentionally selected exploratory sample.",
            "Two-dimensional plots can distort distances.",
            "Loading signs do not indicate sentiment.",
            "Variance ratio is not semantic retention.",
            "Component count has not been optimized.",
            "General-language terms were not removed.",
        ],
    }

    report_path = (
        REPORTS / f"lsa_{tag}_audit.json"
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
    # 11. Print results
    # ----------------------------------------------

    print(f"TF-IDF matrix: {matrix.shape}")

    print(f"LSA representation: {coords.shape}")

    print(
        "Cumulative explained variance "
        f"({args.components} components): "
        f"{cumulative[-1]:.2%}"
    )

    print(
        "Cumulative explained variance "
        f"(first 3): {cumulative[2]:.2%}"
    )

    print(f"Zero projected vectors: {zero_rows}")

    print(
        "Component 1 highest-loading terms: "
        + ", ".join(comp1_top)
    )

    print(
        "Component 1 general words: "
        + ", ".join(
            report[
                "component_1_general_words_in_top_10"
            ]
        )
    )

    print(
        "Report: "
        + report_path.relative_to(ROOT).as_posix()
    )

    print(
        "Figures: "
        + FIGURES.relative_to(ROOT).as_posix()
    )


if __name__ == "__main__":
    main()
