
"""Phase 2, Step 8: exploratory K-Means clustering of review LSA vectors.

Compare baseline and filtered 100-D LSA representations at several cluster
counts. Keep product categories and ratings OUT of fitting; use them only to
profile the resulting clusters. This step does not select a final model.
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
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


DEFAULT_ROOT = Path(__file__).resolve().parent.parent
VARIANTS = ("baseline", "filtered")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_and_load(root, dimension, seed):
    data = root / "data" / "processed"
    reports = root / "reports" / "phase2"
    input_csv = data / "phase2_structured_features.csv"
    sensitivity_json = reports / "representation_sensitivity_audit.json"
    row_path = data / "phase2_tfidf_rows.csv"

    for path in (input_csv, sensitivity_json, row_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required input: {path}")

    audit = json.loads(sensitivity_json.read_text(encoding="utf-8"))
    if sha256_file(input_csv) != audit.get("source_sha256"):
        raise ValueError(
            "Source CSV changed since Step 7; regenerate upstream outputs."
        )

    row_map = pd.read_csv(row_path, dtype=str, keep_default_na=False)
    needed = {"row_index", "category", "parent_asin", "rating_group"}
    if not needed.issubset(row_map.columns):
        raise ValueError(f"Row map missing: {sorted(needed - set(row_map.columns))}")

    if not np.array_equal(
        pd.to_numeric(row_map["row_index"], errors="raise").to_numpy(),
        np.arange(len(row_map)),
    ):
        raise ValueError("Row-map indices are not consecutive or in order.")

    n = len(row_map)
    valid_results = {
        (record["representation"], record["components"]): record
        for record in audit.get("results", [])
    }

    datasets = {}

    for variant in VARIANTS:
        record = valid_results.get((variant, dimension))

        if record is None:
            raise ValueError(
                f"Step 7 did not generate {variant} with {dimension} dimensions."
            )

        embedding_path = root / record["embedding_file"]

        matrix_path = data / (
            "phase2_tfidf_matrix.npz"
            if variant == "baseline"
            else "phase2_tfidf_filtered_matrix.npz"
        )

        vocabulary_path = data / (
            "phase2_tfidf_vocabulary.csv"
            if variant == "baseline"
            else "phase2_tfidf_filtered_vocabulary.csv"
        )

        for path in (embedding_path, matrix_path, vocabulary_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing {variant} file: {path}")

        embeddings = np.load(embedding_path, allow_pickle=False)
        terms_frame = pd.read_csv(vocabulary_path, keep_default_na=False)
        tfidf = sparse.load_npz(matrix_path).tocsr()

        if embeddings.shape != (n, dimension):
            raise ValueError(
                f"Unexpected embedding shape for {variant}: {embeddings.shape}"
            )

        if tfidf.shape != (n, len(terms_frame)):
            raise ValueError(f"TF-IDF/vocabulary mismatch for {variant}.")

        if not {"column_index", "term"}.issubset(terms_frame.columns):
            raise ValueError(f"Missing vocabulary columns for {variant}.")

        if not np.array_equal(
            pd.to_numeric(terms_frame["column_index"]).to_numpy(),
            np.arange(tfidf.shape[1]),
        ):
            raise ValueError(f"Vocabulary order mismatch for {variant}.")

        if not np.isfinite(embeddings).all():
            raise ValueError(f"Nonfinite LSA values for {variant}.")

        norms = np.linalg.norm(embeddings, axis=1)

        if np.any(norms < 1e-6) or not np.allclose(
            norms, 1, atol=1e-3
        ):
            raise ValueError(
                f"LSA vectors are not nonzero L2 unit vectors: {variant}."
            )

        if not np.isfinite(tfidf.data).all():
            raise ValueError(f"Nonfinite TF-IDF weights for {variant}.")

        datasets[variant] = {
            "embedding": embeddings.astype(np.float32, copy=False),
            "tfidf": tfidf,
            "terms": terms_frame["term"].astype(str).to_numpy(),
            "embedding_path": embedding_path.relative_to(root).as_posix(),
        }

    return row_map, datasets, audit


def characteristic_terms(tfidf, terms, indices, global_mean, count=7):
    """Rank terms by cluster mean TF-IDF minus corpus mean TF-IDF."""

    local_mean = np.asarray(tfidf[indices].mean(axis=0)).ravel()
    difference = local_mean - global_mean
    columns = np.argsort(-difference, kind="stable")

    chosen = [
        str(terms[j])
        for j in columns
        if difference[j] > 0
    ][:count]

    return chosen


def profile_clusters(row_map, labels, tfidf, terms, variant, k):
    profiles = []
    overall = np.asarray(tfidf.mean(axis=0)).ravel()
    n = len(labels)

    categories = sorted(row_map["category"].unique())
    ratings = sorted(row_map["rating_group"].unique())

    for cluster_id in range(k):
        members = np.flatnonzero(labels == cluster_id)
        subset = row_map.iloc[members]

        category_counts = subset["category"].value_counts()
        rating_counts = subset["rating_group"].value_counts()

        terms_list = characteristic_terms(
            tfidf, terms, members, overall
        )

        record = {
            "representation": variant,
            "k": k,
            "cluster": cluster_id,
            "reviews": int(len(members)),
            "share_percent": round(
                100 * len(members) / n, 2
            ),
            "unique_products": int(
                subset[
                    ["category", "parent_asin"]
                ].drop_duplicates().shape[0]
            ),
            "distinctive_terms": ", ".join(terms_list),
        }

        for category in categories:
            record[f"category_{category}_pct"] = round(
                100 * category_counts.get(category, 0) / len(members),
                2,
            )

        for group in ratings:
            record[f"rating_{group}_pct"] = round(
                100 * rating_counts.get(group, 0) / len(members),
                2,
            )

        profiles.append(record)

    return profiles


def main():
    parser = argparse.ArgumentParser(
        description="Exploratory K-Means on 100-D LSA."
    )

    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT
    )

    parser.add_argument(
        "--dimension", type=int, default=100
    )

    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[4, 6, 8, 10],
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--n-init", type=int, default=5
    )

    parser.add_argument(
        "--silhouette-sample",
        type=int,
        default=1000,
    )

    args = parser.parse_args()

    root = args.root.resolve()

    row_map, datasets, previous_audit = verify_and_load(
        root, args.dimension, args.seed
    )

    n = len(row_map)
    k_values = sorted(set(args.k_values))

    if not k_values or min(k_values) < 2 or max(k_values) >= n:
        parser.error(
            "k must be at least 2 and smaller than number of reviews."
        )

    if args.n_init < 1:
        parser.error("--n-init must be >= 1.")

    if not 20 <= args.silhouette_sample <= n:
        parser.error(
            "--silhouette-sample must be between 20 and review count."
        )

    if args.silhouette_sample <= max(k_values):
        parser.error(
            "Silhouette sample size must exceed maximum k."
        )

    # Same sampled indices for every comparison.
    sample_indices = np.sort(
        np.random.default_rng(args.seed).choice(
            n,
            size=args.silhouette_sample,
            replace=False,
        )
    )

    reports_dir = root / "reports" / "phase2"
    figures_dir = root / "figures" / "phase2"
    data_dir = root / "data" / "processed"

    for path in (reports_dir, figures_dir, data_dir):
        path.mkdir(parents=True, exist_ok=True)

    comparison = []
    profiles = []
    assignments = row_map.copy()

    print(f"Reviews: {n:,}")
    print(f"LSA dimensions: {args.dimension}")
    print(
        f"Fixed silhouette sample: {len(sample_indices):,}"
    )

    for variant in VARIANTS:
        item = datasets[variant]
        vectors = item["embedding"]

        for k in k_values:
            print(
                f"Fitting K-Means: {variant}, "
                f"k={k}, seed={args.seed}...",
                flush=True,
            )

            km = KMeans(
                n_clusters=k,
                n_init=args.n_init,
                random_state=args.seed,
                algorithm="lloyd",
            )

            labels = km.fit_predict(vectors)
            sizes = np.bincount(labels, minlength=k)

            if len(sizes) != k or np.any(sizes == 0):
                raise ValueError(
                    f"Empty cluster in {variant}, k={k}."
                )

            sampled_labels = labels[sample_indices]

            if 1 < len(np.unique(sampled_labels)) < len(sample_indices):
                silhouette = float(
                    silhouette_score(
                        vectors[sample_indices],
                        sampled_labels,
                        metric="euclidean",
                    )
                )
            else:
                silhouette = None

            comparison.append({
                "representation": variant,
                "k": k,
                "reviews": n,
                "silhouette_sample_size": len(sample_indices),
                "silhouette_euclidean": (
                    round(silhouette, 5)
                    if silhouette is not None
                    else None
                ),
                "smallest_cluster": int(sizes.min()),
                "largest_cluster": int(sizes.max()),
                "smallest_cluster_percent": round(
                    100 * sizes.min() / n, 2
                ),
                "largest_cluster_percent": round(
                    100 * sizes.max() / n, 2
                ),
                "clusters_below_1pct": int(
                    (sizes < 0.01 * n).sum()
                ),
                "inertia": round(float(km.inertia_), 3),
            })

            assignments[f"cluster_{variant}_k{k}"] = labels

            profiles.extend(
                profile_clusters(
                    row_map,
                    labels,
                    item["tfidf"],
                    item["terms"],
                    variant,
                    k,
                )
            )

    comparison_csv = (
        reports_dir / "clustering_kmeans_comparison.csv"
    )

    profiles_csv = (
        reports_dir / "clustering_kmeans_profiles.csv"
    )

    assignments_csv = (
        data_dir / "phase2_cluster_assignments.csv"
    )

    figure_path = (
        figures_dir / "clustering_kmeans_silhouette.png"
    )

    report_path = (
        reports_dir / "clustering_kmeans_audit.json"
    )

    pd.DataFrame(comparison).to_csv(
        comparison_csv, index=False
    )

    pd.DataFrame(profiles).to_csv(
        profiles_csv, index=False
    )

    assignments.to_csv(
        assignments_csv, index=False
    )

    # Compare sampled silhouette across candidate k values.
    fig, ax = plt.subplots(figsize=(8, 5))

    for variant in VARIANTS:
        subset = [
            r for r in comparison
            if r["representation"] == variant
        ]

        ax.plot(
            [r["k"] for r in subset],
            [r["silhouette_euclidean"] for r in subset],
            marker="o",
            label=variant,
        )

    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel(
        "Silhouette score (Euclidean, sampled)"
    )
    ax.set_title(
        "Exploratory K-Means comparison on 100-D LSA"
    )
    ax.set_xticks(k_values)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)

    report = {
        "step": "phase2_08_exploratory_kmeans",
        "sample_role": (
            "deliberately selected exploratory reviews, "
            "not independent test data"
        ),
        "reviews": n,
        "dimension": args.dimension,
        "representations": list(VARIANTS),
        "cluster_counts": k_values,
        "random_state": args.seed,
        "n_init": args.n_init,
        "algorithm": "KMeans (Lloyd), Euclidean distance",
        "vectors_l2_normalized": True,
        "silhouette_sample_size": len(sample_indices),
        "silhouette_sample_seed": args.seed,
        "silhouette_metric": "euclidean",
        "labels_used_in_fitting": False,
        "category_and_rating_used_for_profiles_only": True,
        "profile_term_score": (
            "mean TF-IDF within cluster minus "
            "mean TF-IDF in entire sample"
        ),
        "source_csv_sha256": (
            previous_audit["source_sha256"]
        ),
        "embedding_sources": {
            variant: datasets[variant]["embedding_path"]
            for variant in VARIANTS
        },
        "comparison": comparison,
        "outputs": {
            "comparison": (
                comparison_csv.relative_to(root).as_posix()
            ),
            "profiles": (
                profiles_csv.relative_to(root).as_posix()
            ),
            "assignments": (
                assignments_csv.relative_to(root).as_posix()
            ),
            "silhouette_figure": (
                figure_path.relative_to(root).as_posix()
            ),
        },
        "limitations": [
            "This is an exploratory comparison, not final model selection.",
            "Silhouette is estimated on one fixed subset, not all reviews.",
            "Different representations define different geometries.",
            "K-Means assumes compact clusters under Euclidean distance.",
            "Cluster terms do not establish sentiment or causality.",
            "Sample selection and duplicate candidates can influence results.",
            "Seed and subsample stability must be assessed later.",
            "Category and rating associations are descriptive.",
        ],
    }

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nK-Means comparison:")

    print(
        pd.DataFrame(comparison)[[
            "representation",
            "k",
            "silhouette_euclidean",
            "smallest_cluster",
            "largest_cluster",
            "clusters_below_1pct",
        ]].to_string(index=False)
    )

    print(f"Audit: {report_path.relative_to(root)}")
    print(
        f"Cluster profiles: {profiles_csv.relative_to(root)}"
    )
    print(f"Figure: {figure_path.relative_to(root)}")


if __name__ == "__main__":
    main()
