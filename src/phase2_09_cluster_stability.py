
"""Phase 2, Step 9: K-Means clustering stability.

Experiment A:
Change K-Means initialization seeds on the full sample.

Experiment B:
Fit K-Means on subsamples of a fixed training pool.
Compare assignments on a fixed diagnostic anchor.

Rating labels and product categories are not used in fitting.
"""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


ROOT = Path(__file__).resolve().parent.parent

VARIANTS = ("baseline", "filtered")


# --------------------------------------------------
# 1. Verify input file identity
# --------------------------------------------------

def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as source:
        for block in iter(
            lambda: source.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


# --------------------------------------------------
# 2. Load outputs from Step 8
# --------------------------------------------------

def load_previous_step(root, k):

    data_dir = root / "data" / "processed"
    reports_dir = root / "reports" / "phase2"

    previous_path = (
        reports_dir / "clustering_kmeans_audit.json"
    )

    assignments_path = (
        data_dir / "phase2_cluster_assignments.csv"
    )

    source_path = (
        data_dir / "phase2_structured_features.csv"
    )

    row_map_path = (
        data_dir / "phase2_tfidf_rows.csv"
    )

    for path in (
        previous_path,
        assignments_path,
        source_path,
        row_map_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Step 8 input: {path}"
            )

    previous = json.loads(
        previous_path.read_text(encoding="utf-8")
    )

    if sha256_file(source_path) != previous[
        "source_csv_sha256"
    ]:
        raise ValueError(
            "Source CSV changed after Step 8."
        )

    if k not in previous["cluster_counts"]:
        raise ValueError(
            f"Step 8 did not test k={k}."
        )

    if previous["dimension"] != 100:
        raise ValueError(
            "Expected 100-dimensional LSA."
        )

    if not previous.get(
        "vectors_l2_normalized", False
    ):
        raise ValueError(
            "Expected L2-normalized vectors."
        )

    if previous.get("algorithm") != (
        "KMeans (Lloyd), Euclidean distance"
    ):
        raise ValueError(
            "Unexpected Step 8 algorithm."
        )

    assignments = pd.read_csv(
        assignments_path,
        dtype=str,
        keep_default_na=False
    )

    row_map = pd.read_csv(
        row_map_path,
        dtype=str,
        keep_default_na=False
    )

    if len(assignments) != len(row_map):
        raise ValueError(
            "Assignments and row map have different sizes."
        )

    for column in (
        "row_index",
        "category",
        "parent_asin",
        "rating_group",
    ):

        if (
            column not in assignments
            or column not in row_map
        ):
            raise ValueError(
                f"Missing alignment column: {column}"
            )

        if not assignments[column].equals(
            row_map[column]
        ):
            raise ValueError(
                f"Row alignment mismatch: {column}"
            )

    n = len(row_map)

    expected_indices = np.arange(n)

    actual_indices = pd.to_numeric(
        row_map["row_index"]
    ).to_numpy()

    if not np.array_equal(
        actual_indices,
        expected_indices
    ):
        raise ValueError(
            "Row indices are not correctly ordered."
        )

    vectors = {}
    reference_labels = {}

    for variant in VARIANTS:

        column = f"cluster_{variant}_k{k}"

        if column not in assignments:
            raise ValueError(
                f"Missing Step 8 column: {column}"
            )

        reference = pd.to_numeric(
            assignments[column],
            errors="raise"
        ).to_numpy(dtype=int)

        if set(np.unique(reference)) != set(
            range(k)
        ):
            raise ValueError(
                f"Invalid cluster IDs: {variant}"
            )

        reference_labels[variant] = reference

        relative_path = previous[
            "embedding_sources"
        ].get(variant)

        if not relative_path:
            raise ValueError(
                f"Missing embedding source: {variant}"
            )

        embedding_path = root / relative_path

        if not embedding_path.is_file():
            raise FileNotFoundError(
                f"Missing embedding: {embedding_path}"
            )

        array = np.load(
            embedding_path,
            allow_pickle=False
        )

        if array.shape != (n, 100):
            raise ValueError(
                f"Invalid embedding shape: {array.shape}"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"Invalid numerical values: {variant}"
            )

        norms = np.linalg.norm(
            array,
            axis=1
        )

        if not np.allclose(
            norms,
            1.0,
            atol=1e-3
        ):
            raise ValueError(
                f"Embedding is not L2-normalized: {variant}"
            )

        vectors[variant] = array.astype(
            np.float32,
            copy=False
        )

    return previous, reference_labels, vectors


# --------------------------------------------------
# 3. Fit K-Means with controlled settings
# --------------------------------------------------

def fit_model(vectors, k, seed, n_init):

    model = KMeans(
        n_clusters=k,
        n_init=n_init,
        random_state=seed,
        algorithm="lloyd",
    )

    model.fit(vectors)

    return model


# --------------------------------------------------
# 4. Summarize ARI values
# --------------------------------------------------

def describe(values):

    values = np.asarray(
        values,
        dtype=float
    )

    return {
        "mean": round(
            float(values.mean()), 5
        ),
        "min": round(
            float(values.min()), 5
        ),
        "max": round(
            float(values.max()), 5
        ),
    }


# --------------------------------------------------
# 5. Plot stability results
# --------------------------------------------------

def save_plot(rows, path, seed_column, title):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for variant in VARIANTS:

        subset = [
            row for row in rows
            if row["representation"] == variant
        ]

        ax.plot(
            [
                row[seed_column]
                for row in subset
            ],
            [
                row["ari"]
                for row in subset
            ],
            marker="o",
            label=variant,
        )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=1,
        alpha=0.5
    )

    if seed_column == "seed":
        ax.set_xlabel("Random seed")
    else:
        ax.set_xlabel("Subsample seed")

    ax.set_ylabel(
        "Adjusted Rand Index (ARI)"
    )

    ax.set_title(title)

    ax.set_xticks(
        sorted({
            row[seed_column]
            for row in rows
        })
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=160)

    plt.close(fig)


# --------------------------------------------------
# 6. Main experiment
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate K-Means stability."
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT
    )

    parser.add_argument(
        "--k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--seed-values",
        type=int,
        nargs="+",
        default=[7, 21, 99]
    )

    parser.add_argument(
        "--subsample-seeds",
        type=int,
        nargs="+",
        default=[7, 21, 99]
    )

    parser.add_argument(
        "--anchor-size",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--anchor-seed",
        type=int,
        default=2026
    )

    parser.add_argument(
        "--fraction",
        type=float,
        default=0.8
    )

    args = parser.parse_args()

    root = args.root.resolve()

    previous, baseline_labels, vectors = (
        load_previous_step(root, args.k)
    )

    base_seed = int(
        previous["random_state"]
    )

    n_init = int(
        previous["n_init"]
    )

    n = len(
        baseline_labels["baseline"]
    )

    seed_values = list(
        dict.fromkeys(args.seed_values)
    )

    subsample_seeds = list(
        dict.fromkeys(args.subsample_seeds)
    )

    if (
        len(seed_values) < 2
        or len(subsample_seeds) < 2
    ):
        parser.error(
            "Provide at least two different seeds."
        )

    if base_seed in seed_values:
        parser.error(
            "Do not repeat the reference seed."
        )

    if not 0 < args.fraction < 1:
        parser.error(
            "Fraction must be between 0 and 1."
        )

    if not (
        args.k < args.anchor_size < n - args.k
    ):
        parser.error(
            "Invalid diagnostic anchor size."
        )

    # ----------------------------------------------
    # 7. Create fixed diagnostic anchor
    # ----------------------------------------------

    rng = np.random.default_rng(
        args.anchor_seed
    )

    anchor = np.sort(
        rng.choice(
            n,
            size=args.anchor_size,
            replace=False
        )
    )

    pool = np.setdiff1d(
        np.arange(n),
        anchor
    )

    train_size = int(
        round(
            len(pool) * args.fraction
        )
    )

    if train_size <= args.k:
        parser.error(
            "Subsample too small for K-Means."
        )

    print(
        f"Reviews: {n:,} | "
        f"K-Means k={args.k} | "
        f"n_init={n_init}"
    )

    print(
        f"Saved Step 8 reference seed: {base_seed}"
    )

    print(
        f"Fixed diagnostic anchor: "
        f"{len(anchor):,} reviews"
    )

    print(
        f"Training pool: {len(pool):,}; "
        f"{args.fraction:.0%} subsets: "
        f"{train_size:,}"
    )

    seed_rows = []
    pairwise_rows = []
    subsample_rows = []
    summary = {}

    # ----------------------------------------------
    # 8. Evaluate each text representation
    # ----------------------------------------------

    for variant in VARIANTS:

        print(
            f"\nRepresentation: {variant}",
            flush=True
        )

        x = vectors[variant]

        full_assignments = {
            base_seed: baseline_labels[variant]
        }

        # ------------------------------------------
        # Experiment A: Initialization stability
        # ------------------------------------------

        for seed in seed_values:

            print(
                f"  Full-data K-Means seed={seed} ...",
                flush=True
            )

            model = fit_model(
                x,
                args.k,
                seed,
                n_init
            )

            labels = model.labels_

            full_assignments[seed] = labels

            ari = adjusted_rand_score(
                baseline_labels[variant],
                labels
            )

            seed_rows.append({
                "representation": variant,
                "seed": seed,
                "ari": round(float(ari), 5),
                "reference_seed": base_seed,
                "reviews_compared": n,
            })

        # Also compare every pair of seed runs.
        for left, right in combinations(
            sorted(full_assignments),
            2
        ):

            ari = adjusted_rand_score(
                full_assignments[left],
                full_assignments[right]
            )

            pairwise_rows.append({
                "representation": variant,
                "seed_left": left,
                "seed_right": right,
                "ari": round(float(ari), 5),
            })

        # ------------------------------------------
        # Experiment B: Subsample stability
        # ------------------------------------------

        # Reference model uses all training-pool
        # reviews, excluding the fixed anchor.

        reference_model = fit_model(
            x[pool],
            args.k,
            base_seed,
            n_init
        )

        anchor_reference = (
            reference_model.predict(
                x[anchor]
            )
        )

        for sample_seed in subsample_seeds:

            chosen = np.sort(
                np.random.default_rng(
                    sample_seed
                ).choice(
                    pool,
                    size=train_size,
                    replace=False
                )
            )

            print(
                "  Subsample K-Means "
                f"sample_seed={sample_seed} ...",
                flush=True
            )

            # Hold initialization seed fixed.
            sub_model = fit_model(
                x[chosen],
                args.k,
                base_seed,
                n_init
            )

            anchor_labels = sub_model.predict(
                x[anchor]
            )

            ari = adjusted_rand_score(
                anchor_reference,
                anchor_labels
            )

            subsample_rows.append({
                "representation": variant,
                "subsample_seed": sample_seed,
                "ari": round(float(ari), 5),
                "anchor_reviews": len(anchor),
                "subsample_train_reviews": len(chosen),
                "pool_reference_train_reviews": len(pool),
                "fixed_kmeans_seed": base_seed,
            })

        # ------------------------------------------
        # 9. Summarize stability
        # ------------------------------------------

        seed_values_ari = [
            row["ari"]
            for row in seed_rows
            if row["representation"] == variant
        ]

        pairwise_values_ari = [
            row["ari"]
            for row in pairwise_rows
            if row["representation"] == variant
        ]

        subsample_values_ari = [
            row["ari"]
            for row in subsample_rows
            if row["representation"] == variant
        ]

        summary[variant] = {
            "seed_vs_step8_reference_ari": (
                describe(seed_values_ari)
            ),
            "full_seed_pairwise_ari": (
                describe(pairwise_values_ari)
            ),
            "subsample_anchor_ari": (
                describe(subsample_values_ari)
            ),
        }

    # ----------------------------------------------
    # 10. Save CSV outputs
    # ----------------------------------------------

    reports = root / "reports" / "phase2"
    figures = root / "figures" / "phase2"

    reports.mkdir(
        parents=True,
        exist_ok=True
    )

    figures.mkdir(
        parents=True,
        exist_ok=True
    )

    tag = f"k{args.k}"

    files = {
        "seed_results": (
            reports / f"clustering_stability_{tag}_seeds.csv"
        ),
        "seed_pairwise": (
            reports / f"clustering_stability_{tag}_pairwise.csv"
        ),
        "subsample_results": (
            reports / f"clustering_stability_{tag}_subsamples.csv"
        ),
        "seed_figure": (
            figures / f"clustering_stability_{tag}_seeds.png"
        ),
        "subsample_figure": (
            figures / f"clustering_stability_{tag}_subsamples.png"
        ),
        "audit": (
            reports / f"clustering_stability_{tag}_audit.json"
        ),
    }

    pd.DataFrame(seed_rows).to_csv(
        files["seed_results"],
        index=False
    )

    pd.DataFrame(pairwise_rows).to_csv(
        files["seed_pairwise"],
        index=False
    )

    pd.DataFrame(subsample_rows).to_csv(
        files["subsample_results"],
        index=False
    )

    # ----------------------------------------------
    # 11. Generate figures
    # ----------------------------------------------

    save_plot(
        seed_rows,
        files["seed_figure"],
        "seed",
        "K-Means initialization stability"
    )

    save_plot(
        subsample_rows,
        files["subsample_figure"],
        "subsample_seed",
        "K-Means subsample stability on a fixed anchor"
    )

    # ----------------------------------------------
    # 12. Generate JSON audit
    # ----------------------------------------------

    report = {
        "step": "phase2_09_kmeans_stability",

        "source_csv_sha256": (
            previous["source_csv_sha256"]
        ),

        "reviews": n,

        "representations": list(VARIANTS),

        "k": args.k,

        "n_init": n_init,

        "reference_seed": base_seed,

        "full_data_alternative_seeds": seed_values,

        "anchor_seed": args.anchor_seed,

        "anchor_size": len(anchor),

        "train_pool_size": len(pool),

        "subsample_fraction_of_train_pool": (
            args.fraction
        ),

        "subsample_train_size": train_size,

        "subsample_seeds": subsample_seeds,

        "subsample_kmeans_init_seed_fixed": (
            base_seed
        ),

        "metric": "adjusted_rand_score (ARI)",

        "labels_used_for_fitting": False,

        "summary": summary,

        "outputs": {
            key: path.relative_to(root).as_posix()
            for key, path in files.items()
        },

        "limitations": [
            "ARI measures partition agreement, not semantic validity.",
            "High ARI does not resolve low Silhouette.",
            "Only k=10 is assessed by default.",
            "The anchor is excluded from K-Means training, but TF-IDF/LSA used the full exploratory sample.",
            "Seed and subsample experiments have different reference partitions.",
            "The exploratory sample may contain duplicate candidates.",
            "Within-product effects and cross-category generalization are not tested here.",
        ],
    }

    files["audit"].write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    # ----------------------------------------------
    # 13. Print results
    # ----------------------------------------------

    print(
        "\nSeed stability (ARI vs Step 8 seed=42):"
    )

    print(
        pd.DataFrame(seed_rows).to_string(
            index=False
        )
    )

    print(
        "\nSubsample stability "
        "(ARI on fixed diagnostic anchor):"
    )

    print(
        pd.DataFrame(subsample_rows).to_string(
            index=False
        )
    )

    print("\nSummary:")

    for variant, stats in summary.items():

        seed_mean = stats[
            "seed_vs_step8_reference_ari"
        ]["mean"]

        subsample_mean = stats[
            "subsample_anchor_ari"
        ]["mean"]

        print(
            f"  {variant}: "
            f"seed ARI mean={seed_mean:.4f}; "
            f"subsample ARI mean={subsample_mean:.4f}"
        )

    print(
        "Report: "
        + files["audit"].relative_to(root).as_posix()
    )

    print(
        "Figures: "
        + figures.relative_to(root).as_posix()
    )


if __name__ == "__main__":
    main()
