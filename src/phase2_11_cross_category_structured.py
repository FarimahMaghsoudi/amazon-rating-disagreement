
"""Phase 2 Step 11: category heterogeneity and text x structured associations.

Exploratory, product-weighted analysis only.
No predictive fitting, causal claims, or out-of-category validation.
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


ROOT = Path(__file__).resolve().parent.parent

KEYS = ["category", "parent_asin"]

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]

ASPECTS = [
    "performance",
    "quality_material",
    "durability",
    "ease_of_use",
    "price_value",
    "packaging_delivery",
    "fit_compatibility",
    "comfort_sensory",
    "service_returns",
]

GAP = "gap_negative_minus_positive_pp"


# --------------------------------------------------
# 1. File identity and boolean parsing
# --------------------------------------------------

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def parse_bool(column, name):
    values = (
        column.astype(str)
        .str.strip()
        .str.lower()
    )

    valid = ("true", "false", "1", "0")

    if not values.isin(valid).all():
        raise ValueError(
            f"Unexpected boolean values in {name}."
        )

    return values.isin(("true", "1"))


# --------------------------------------------------
# 2. Load and validate previous outputs
# --------------------------------------------------

def get_inputs(root):

    data = root / "data" / "processed"
    reports = root / "reports" / "phase2"

    paths = {
        "source": (
            data / "phase2_structured_features.csv"
        ),
        "flags": (
            data / "phase2_aspect_flags.csv"
        ),
        "pairs": (
            data / "phase2_aspect_product_pairs.csv"
        ),
        "summary": (
            reports / "aspect_within_product_summary.csv"
        ),
        "audit": (
            reports / "aspect_within_product_audit.json"
        ),
    }

    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing Step 10 input: {path}"
            )

    audit = json.loads(
        paths["audit"].read_text(encoding="utf-8")
    )

    if sha256(paths["source"]) != audit["source_sha256"]:
        raise ValueError(
            "Structured source has changed since Step 10."
        )

    reviews = pd.read_csv(
        paths["source"],
        dtype=str,
        keep_default_na=False,
    )

    flags = pd.read_csv(
        paths["flags"],
        dtype=str,
        keep_default_na=False,
    )

    pairs = pd.read_csv(
        paths["pairs"],
        dtype=str,
        keep_default_na=False,
    )

    summary = pd.read_csv(
        paths["summary"],
        dtype=str,
        keep_default_na=False,
    )

    required_review = set(
        KEYS
        + [
            "rating_group",
            "selection_group",
            "verified_purchase_flag",
            "review_word_count",
            "product_price",
            "price_missing",
            "product_features_count",
            "metadata_found",
        ]
    )

    missing = required_review - set(reviews.columns)

    if missing:
        raise ValueError(
            f"Missing review columns: {sorted(missing)}"
        )

    if (
        len(reviews) != len(flags)
        or len(reviews) != int(audit["reviews_total"])
    ):
        raise ValueError(
            "Source and aspect flags have different row counts."
        )

    if "row_index" not in flags:
        raise ValueError("Missing row_index.")

    indices = pd.to_numeric(
        flags["row_index"],
        errors="raise",
    ).to_numpy()

    if not np.array_equal(
        indices,
        np.arange(len(flags)),
    ):
        raise ValueError(
            "Aspect flags row indices are not aligned."
        )

    for field in KEYS + [
        "rating_group",
        "selection_group",
    ]:
        if (
            field not in flags
            or not reviews[field].equals(flags[field])
        ):
            raise ValueError(
                f"Aspect flags row mismatch for {field}."
            )

    flags["row_index"] = pd.to_numeric(
        flags["row_index"],
        errors="raise",
    ).astype(int)

    for aspect in ASPECTS:
        if (
            aspect not in flags
            or not flags[aspect].isin(("0", "1")).all()
        ):
            raise ValueError(
                f"Invalid or missing aspect indicator: {aspect}."
            )

        flags[aspect] = (
            flags[aspect].astype(np.uint8)
        )

    n_products = (
        reviews[KEYS].drop_duplicates().shape[0]
    )

    if n_products != int(audit["products_total"]):
        raise ValueError(
            "Unexpected product count."
        )

    if set(reviews["category"]) != set(CATEGORIES):
        raise ValueError(
            "Unexpected categories."
        )

    required_pair = set(
        KEYS
        + [
            "aspect",
            "selection_group",
            "n_positive",
            "n_negative",
            GAP,
        ]
    )

    if required_pair - set(pairs.columns):
        raise ValueError(
            "Step 10 product pairs have unexpected columns."
        )

    if pairs.duplicated(KEYS + ["aspect"]).any():
        raise ValueError(
            "Repeated product/aspect keys."
        )

    if set(pairs["aspect"]) != set(ASPECTS):
        raise ValueError(
            "Unexpected Step 10 aspect names."
        )

    if len(pairs) != (
        int(audit["products_total"]) * len(ASPECTS)
    ):
        raise ValueError(
            "Incomplete Step 10 product/aspect pairs."
        )

    for column in [
        "n_positive",
        "n_negative",
        GAP,
    ]:
        pairs[column] = pd.to_numeric(
            pairs[column],
            errors="coerce",
        )

    for column in [
        "product_price",
        "review_word_count",
        "product_features_count",
    ]:
        reviews[column] = pd.to_numeric(
            reviews[column],
            errors="coerce",
        )

    reviews["price_missing"] = parse_bool(
        reviews["price_missing"],
        "price_missing",
    )

    reviews["verified_purchase_flag"] = parse_bool(
        reviews["verified_purchase_flag"],
        "verified_purchase_flag",
    )

    reviews["metadata_found"] = parse_bool(
        reviews["metadata_found"],
        "metadata_found",
    )

    if (
        reviews["price_missing"]
        != reviews["product_price"].isna()
    ).any():
        raise ValueError(
            "Price missing flag and price do not match."
        )

    if (
        reviews["review_word_count"].isna().any()
        or (reviews["review_word_count"] < 1).any()
    ):
        raise ValueError(
            "Invalid review word counts."
        )

    if reviews["product_features_count"].isna().any():
        raise ValueError(
            "Missing product features counts."
        )

    eligible = pairs[
        (pairs["n_positive"] >= 1)
        & (pairs["n_negative"] >= 1)
    ].copy()

    eligible_count = (
        eligible[KEYS].drop_duplicates().shape[0]
    )

    if eligible_count != int(
        audit[
            "products_eligible_min_1_positive_and_1_negative"
        ]
    ):
        raise ValueError(
            "Eligible product count differs from Step 10."
        )

    if (
        eligible[GAP].isna().any()
        or not np.isfinite(eligible[GAP]).all()
    ):
        raise ValueError(
            "Invalid within-product aspect gaps."
        )

    if (eligible[GAP].abs() > 100.000001).any():
        raise ValueError(
            "An aspect gap exceeds 100 percentage points."
        )

    # Cross-check review-level flags against
    # saved product-level counts.

    for rating, suffix in (
        ("positive", "positive"),
        ("negative", "negative"),
    ):
        subset = flags[
            flags["rating_group"] == rating
        ]

        counts = subset.groupby(KEYS).agg(
            n=("row_index", "size"),
            **{
                aspect: (aspect, "sum")
                for aspect in ASPECTS
            },
        )

        product_counts = (
            pairs.drop_duplicates(KEYS)
            .set_index(KEYS)[f"n_{suffix}"]
            .reindex(counts.index)
        )

        if not np.array_equal(
            counts["n"].to_numpy(),
            product_counts.to_numpy(),
        ):
            raise ValueError(
                f"Step 10 {rating} counts disagree."
            )

        for aspect in ASPECTS:
            saved_mentions = pd.to_numeric(
                pairs[
                    pairs["aspect"] == aspect
                ]
                .set_index(KEYS)[f"{suffix}_mentions"],
                errors="raise",
            )

            saved_mentions = saved_mentions.reindex(
                counts.index
            )

            if not np.array_equal(
                counts[aspect].to_numpy(),
                saved_mentions.to_numpy(),
            ):
                raise ValueError(
                    f"Step 10 {rating} mentions disagree: {aspect}."
                )

    saved = (
        summary[
            summary["scope"] == "ALL"
        ]
        .set_index("aspect")["mean_gap_pp"]
    )

    if len(saved) != len(ASPECTS):
        raise ValueError(
            "Incomplete Step 10 summary."
        )

    expected = (
        eligible.groupby("aspect")[GAP].mean()
    )

    for aspect in ASPECTS:
        if abs(
            expected[aspect] - float(saved[aspect])
        ) > 0.0011:
            raise ValueError(
                "Step 10 summary does not match product pairs."
            )

    return reviews, flags, eligible, audit


# --------------------------------------------------
# 3. Bootstrap helper
# --------------------------------------------------

def boot_mean(values, rng, repetitions):

    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) == 0:
        return np.nan, np.nan

    indices = rng.integers(
        0,
        len(values),
        size=(repetitions, len(values)),
    )

    means = values[indices].mean(axis=1)

    return tuple(
        float(x)
        for x in np.percentile(
            means,
            [2.5, 97.5],
        )
    )


# --------------------------------------------------
# 4. Cross-category comparison
# --------------------------------------------------

def category_analysis(eligible, repetitions, seed):

    rng = np.random.default_rng(seed)

    rows = []
    pairwise = []

    for aspect in ASPECTS:

        bootstrap_by_category = {}
        observed_means = {}

        for category in CATEGORIES:

            values = eligible.loc[
                (eligible["aspect"] == aspect)
                & (eligible["category"] == category),
                GAP,
            ].to_numpy(dtype=float)

            if not len(values):
                raise ValueError(
                    f"No eligible products: {aspect}, {category}"
                )

            indices = rng.integers(
                0,
                len(values),
                size=(repetitions, len(values)),
            )

            boots = values[indices].mean(axis=1)

            bootstrap_by_category[category] = boots
            observed_means[category] = float(values.mean())

            low, high = np.percentile(
                boots,
                [2.5, 97.5],
            )

            rows.append({
                "category": category,
                "aspect": aspect,
                "products": len(values),
                "mean_gap_pp": round(
                    float(values.mean()), 3
                ),
                "median_gap_pp": round(
                    float(np.median(values)), 3
                ),
                "bootstrap_95_low_pp": round(
                    float(low), 3
                ),
                "bootstrap_95_high_pp": round(
                    float(high), 3
                ),
            })

        for category_a, category_b in combinations(
            CATEGORIES, 2
        ):

            observed = (
                observed_means[category_a]
                - observed_means[category_b]
            )

            boot_difference = (
                bootstrap_by_category[category_a]
                - bootstrap_by_category[category_b]
            )

            low, high = np.percentile(
                boot_difference,
                [2.5, 97.5],
            )

            pairwise.append({
                "aspect": aspect,
                "category_a": category_a,
                "category_b": category_b,
                "gap_a_minus_b_pp": round(
                    observed, 3
                ),
                "bootstrap_95_low_pp": round(
                    float(low), 3
                ),
                "bootstrap_95_high_pp": round(
                    float(high), 3
                ),
            })

    return pd.DataFrame(rows), pd.DataFrame(pairwise)


# --------------------------------------------------
# 5. Direction consistency across categories
# --------------------------------------------------

def direction_consistency(category_df):

    rows = []

    for aspect in ASPECTS:

        subset = (
            category_df[
                category_df["aspect"] == aspect
            ]
            .set_index("category")
        )

        values = [
            float(subset.loc[category, "mean_gap_pp"])
            for category in CATEGORIES
        ]

        same_direction = (
            all(value > 0 for value in values)
            or all(value < 0 for value in values)
        )

        rows.append({
            "aspect": aspect,

            "same_nonzero_direction_all_three_categories": (
                bool(same_direction)
            ),

            "min_category_mean_gap_pp": round(
                min(values), 3
            ),

            "max_category_mean_gap_pp": round(
                max(values), 3
            ),

            "range_category_means_pp": round(
                max(values) - min(values), 3
            ),
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# 6. Join text gaps to product metadata
# --------------------------------------------------

def metadata_analysis(
    reviews,
    eligible,
    repetitions,
    seed,
):

    meta_columns = KEYS + [
        "product_price",
        "price_missing",
        "product_features_count",
        "metadata_found",
    ]

    metadata = (
        reviews[meta_columns]
        .drop_duplicates()
    )

    if metadata.duplicated(KEYS).any():
        raise ValueError(
            "Metadata varies within one product."
        )

    products = (
        eligible[KEYS]
        .drop_duplicates()
        .merge(
            metadata,
            on=KEYS,
            validate="one_to_one",
        )
    )

    medians = {}

    for category in CATEGORIES:

        prices = products.loc[
            (products["category"] == category)
            & (~products["price_missing"]),
            "product_price",
        ]

        medians[category] = (
            float(prices.median())
            if len(prices)
            else None
        )

    def price_band(row):

        if bool(row["price_missing"]):
            return "price_missing"

        cutoff = medians[row["category"]]

        if cutoff is None:
            raise ValueError(
                "Missing category price median."
            )

        if row["product_price"] <= cutoff:
            return "lower_price_half"

        return "upper_price_half"

    products["price_band"] = products.apply(
        price_band,
        axis=1,
    )

    products["features_band"] = np.where(
        products["product_features_count"] > 0,
        "features_listed",
        "no_features_listed",
    )

    joint = eligible.merge(
        products,
        on=KEYS,
        validate="many_to_one",
    )

    rng = np.random.default_rng(seed)

    rows = []

    dimensions = (
        (
            "price_band",
            (
                "price_missing",
                "lower_price_half",
                "upper_price_half",
            ),
        ),
        (
            "features_band",
            (
                "features_listed",
                "no_features_listed",
            ),
        ),
    )

    for dimension, bands in dimensions:

        for category in ["ALL", *CATEGORIES]:

            scoped = (
                joint
                if category == "ALL"
                else joint[joint["category"] == category]
            )

            for band in bands:

                subset = scoped[
                    scoped[dimension] == band
                ]

                for aspect in ASPECTS:

                    values = subset.loc[
                        subset["aspect"] == aspect,
                        GAP,
                    ].to_numpy(dtype=float)

                    low, high = boot_mean(
                        values,
                        rng,
                        repetitions,
                    )

                    rows.append({
                        "dimension": dimension,
                        "scope": category,
                        "band": band,
                        "aspect": aspect,
                        "products": len(values),

                        "mean_gap_pp": (
                            round(float(values.mean()), 3)
                            if len(values)
                            else np.nan
                        ),

                        "bootstrap_95_low_pp": round(
                            low, 3
                        ),

                        "bootstrap_95_high_pp": round(
                            high, 3
                        ),

                        "exploratory_small_group": (
                            len(values) < 30
                        ),
                    })

    return pd.DataFrame(rows), medians, products


# --------------------------------------------------
# 7. Analyze review-level structured strata
# --------------------------------------------------

def review_strata_analysis(
    reviews,
    flags,
    repetitions,
    seed,
):

    columns = KEYS + [
        "rating_group",
        "verified_purchase_flag",
        "review_word_count",
    ]

    attributes = (
        reviews[columns]
        .assign(row_index=np.arange(len(reviews)))
    )

    joint = flags.merge(
        attributes,
        on=[
            "row_index",
            *KEYS,
            "rating_group",
        ],
        how="inner",
        validate="one_to_one",
    )

    if len(joint) != len(reviews):
        raise ValueError(
            "Review attributes and aspect flags failed to align."
        )

    median_length = float(
        joint["review_word_count"].median()
    )

    joint["verified_band"] = np.where(
        joint["verified_purchase_flag"],
        "verified",
        "unverified",
    )

    joint["length_band"] = np.where(
        joint["review_word_count"] <= median_length,
        "short_or_median",
        "long",
    )

    joint = joint[
        joint["rating_group"].isin(
            ("positive", "negative")
        )
    ]

    rng = np.random.default_rng(seed)

    records = []

    for dimension in (
        "verified_band",
        "length_band",
    ):

        grouped = (
            joint.groupby(
                KEYS + [
                    dimension,
                    "rating_group",
                ],
                sort=True,
            )
            .agg(
                n_reviews=("row_index", "size"),
                **{
                    aspect: (aspect, "sum")
                    for aspect in ASPECTS
                },
            )
            .reset_index()
        )

        wide = grouped.pivot(
            index=KEYS + [dimension],
            columns="rating_group",
            values=[
                "n_reviews",
                *ASPECTS,
            ],
        )

        for aspect in ASPECTS:

            for category in [
                "ALL",
                *CATEGORIES,
            ]:

                for band in sorted(
                    joint[dimension].unique()
                ):

                    if band in wide.index.get_level_values(
                        dimension
                    ):
                        slice_wide = wide.xs(
                            band,
                            level=dimension,
                            drop_level=False,
                        )

                    else:
                        slice_wide = wide.iloc[:0]

                    if category != "ALL":

                        slice_wide = slice_wide[
                            slice_wide.index.get_level_values(
                                "category"
                            ) == category
                        ]

                    positive_n = slice_wide.get(
                        ("n_reviews", "positive"),
                        pd.Series(
                            index=slice_wide.index,
                            dtype=float,
                        ),
                    ).fillna(0)

                    negative_n = slice_wide.get(
                        ("n_reviews", "negative"),
                        pd.Series(
                            index=slice_wide.index,
                            dtype=float,
                        ),
                    ).fillna(0)

                    valid = (
                        (positive_n >= 1)
                        & (negative_n >= 1)
                    )

                    subset = slice_wide.loc[valid]

                    if len(subset):

                        positive_rate = (
                            subset[(aspect, "positive")]
                            / subset[("n_reviews", "positive")]
                        )

                        negative_rate = (
                            subset[(aspect, "negative")]
                            / subset[("n_reviews", "negative")]
                        )

                        values = (
                            (negative_rate - positive_rate)
                            * 100
                        ).to_numpy(dtype=float)

                    else:
                        values = np.array(
                            [],
                            dtype=float,
                        )

                    low, high = boot_mean(
                        values,
                        rng,
                        repetitions,
                    )

                    records.append({
                        "dimension": dimension,
                        "scope": category,
                        "band": band,
                        "aspect": aspect,

                        "eligible_products": len(values),

                        "mean_gap_pp": (
                            round(float(values.mean()), 3)
                            if len(values)
                            else np.nan
                        ),

                        "bootstrap_95_low_pp": round(
                            low, 3
                        ),

                        "bootstrap_95_high_pp": round(
                            high, 3
                        ),

                        "exploratory_small_group": (
                            len(values) < 30
                        ),
                    })

    return pd.DataFrame(records), median_length


# --------------------------------------------------
# 8. Check Phase 1 selection-group sensitivity
# --------------------------------------------------

def selection_diagnostic(eligible):

    rows = []

    for category in [
        "ALL",
        *CATEGORIES,
    ]:

        scoped = (
            eligible
            if category == "ALL"
            else eligible[
                eligible["category"] == category
            ]
        )

        for group in ("high", "low"):

            for aspect in ASPECTS:

                values = scoped.loc[
                    (scoped["selection_group"] == group)
                    & (scoped["aspect"] == aspect),
                    GAP,
                ].to_numpy(dtype=float)

                rows.append({
                    "scope": category,
                    "selection_group": group,
                    "aspect": aspect,
                    "products": len(values),

                    "mean_gap_pp": (
                        round(float(values.mean()), 3)
                        if len(values)
                        else np.nan
                    ),
                })

    return pd.DataFrame(rows)


# --------------------------------------------------
# 9. Create diagnostic figures
# --------------------------------------------------

def make_figures(
    category_df,
    metadata_df,
    figures_dir,
):

    category_matrix = (
        category_df.pivot(
            index="category",
            columns="aspect",
            values="mean_gap_pp",
        )
        .reindex(
            index=CATEGORIES,
            columns=ASPECTS,
        )
    )

    max_value = max(
        1.0,
        float(
            np.nanmax(
                np.abs(category_matrix.to_numpy())
            )
        ),
    )

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

    image = ax.imshow(
        category_matrix.to_numpy(),
        cmap="coolwarm",
        vmin=-max_value,
        vmax=max_value,
        aspect="auto",
    )

    ax.set_yticks(
        range(len(CATEGORIES)),
        [
            "Beauty",
            "Health & Personal Care",
            "Appliances",
        ],
    )

    ax.set_xticks(
        range(len(ASPECTS)),
        [
            aspect.replace("_", " ")
            for aspect in ASPECTS
        ],
        rotation=42,
        ha="right",
    )

    ax.set_title(
        "Within-product aspect gaps by category "
        "(negative - positive)"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Difference, percentage points",
    )

    fig.tight_layout()

    category_path = (
        figures_dir / "aspect_cross_category_heatmap.png"
    )

    fig.savefig(
        category_path,
        dpi=160,
    )

    plt.close(fig)

    # ----------------------------------------------
    # Price-band heatmap
    # ----------------------------------------------

    price_bands = [
        "price_missing",
        "lower_price_half",
        "upper_price_half",
    ]

    price_data = metadata_df[
        (metadata_df["dimension"] == "price_band")
        & (metadata_df["scope"] == "ALL")
    ]

    price_matrix = (
        price_data.pivot(
            index="band",
            columns="aspect",
            values="mean_gap_pp",
        )
        .reindex(
            index=price_bands,
            columns=ASPECTS,
        )
    )

    max_value = max(
        1.0,
        float(
            np.nanmax(
                np.abs(price_matrix.to_numpy())
            )
        ),
    )

    fig, ax = plt.subplots(
        figsize=(12, 4)
    )

    image = ax.imshow(
        price_matrix.to_numpy(),
        cmap="coolwarm",
        vmin=-max_value,
        vmax=max_value,
        aspect="auto",
    )

    ax.set_yticks(
        range(len(price_bands)),
        [
            "Price missing",
            "Lower price half",
            "Upper price half",
        ],
    )

    ax.set_xticks(
        range(len(ASPECTS)),
        [
            aspect.replace("_", " ")
            for aspect in ASPECTS
        ],
        rotation=42,
        ha="right",
    )

    ax.set_title(
        "Text aspect gaps within metadata-defined price bands"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Difference, percentage points",
    )

    fig.tight_layout()

    price_path = (
        figures_dir / "aspect_price_band_heatmap.png"
    )

    fig.savefig(
        price_path,
        dpi=160,
    )

    plt.close(fig)

    return category_path, price_path


# --------------------------------------------------
# 10. Main
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT,
    )

    parser.add_argument(
        "--bootstrap",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.bootstrap < 100:
        parser.error(
            "--bootstrap must be at least 100"
        )

    root = args.root.resolve()

    reviews, flags, eligible, previous_audit = (
        get_inputs(root)
    )

    report_dir = (
        root / "reports" / "phase2"
    )

    figure_dir = (
        root / "figures" / "phase2"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ----------------------------------------------
    # 11. Analyses
    # ----------------------------------------------

    categories, contrasts = category_analysis(
        eligible,
        args.bootstrap,
        args.seed,
    )

    direction = direction_consistency(
        categories
    )

    metadata, medians, products = metadata_analysis(
        reviews,
        eligible,
        args.bootstrap,
        args.seed + 1,
    )

    review_strata, median_length = review_strata_analysis(
        reviews,
        flags,
        args.bootstrap,
        args.seed + 2,
    )

    selection = selection_diagnostic(
        eligible
    )

    figure_category, figure_price = make_figures(
        categories,
        metadata,
        figure_dir,
    )

    # ----------------------------------------------
    # 12. Output files
    # ----------------------------------------------

    outputs = {

        "category_gaps": (
            report_dir / "aspect_category_gaps.csv"
        ),

        "category_contrasts": (
            report_dir / "aspect_category_contrasts.csv"
        ),

        "category_direction": (
            report_dir / "aspect_category_direction.csv"
        ),

        "metadata_strata": (
            report_dir / "aspect_metadata_strata.csv"
        ),

        "review_strata": (
            report_dir / "aspect_review_strata.csv"
        ),

        "sampling_strata": (
            report_dir / "aspect_selection_strata.csv"
        ),

        "category_figure": figure_category,

        "price_figure": figure_price,

        "audit": (
            report_dir
            / "aspect_cross_category_structured_audit.json"
        ),
    }

    frames = [
        ("category_gaps", categories),
        ("category_contrasts", contrasts),
        ("category_direction", direction),
        ("metadata_strata", metadata),
        ("review_strata", review_strata),
        ("sampling_strata", selection),
    ]

    for name, frame in frames:
        frame.to_csv(
            outputs[name],
            index=False,
        )

    # ----------------------------------------------
    # 13. Audit
    # ----------------------------------------------

    report = {
        "step": "phase2_11_cross_category_structured",

        "source_sha256": previous_audit[
            "source_sha256"
        ],

        "n_reviews": int(len(reviews)),

        "eligible_products": int(
            len(products)
        ),

        "n_aspects": len(ASPECTS),

        "category_counts": {
            category: int(
                (products["category"] == category).sum()
            )
            for category in CATEGORIES
        },

        "price_medians_by_category_observed_eligible": (
            medians
        ),

        "price_band_product_counts": {
            category: {
                str(band): int(count)
                for band, count in group[
                    "price_band"
                ].value_counts().items()
            }
            for category, group in products.groupby(
                "category"
            )
        },

        "feature_band_product_counts": {
            str(band): int(count)
            for band, count in products[
                "features_band"
            ].value_counts().items()
        },

        "review_length_median_words": median_length,

        "bootstrap_iterations": args.bootstrap,

        "bootstrap_seed": args.seed,

        "product_key": KEYS,

        "gap_definition": (
            "Negative minus positive within-product "
            "aspect mention percentages"
        ),

        "primary_weighting": (
            "One vote per eligible product "
            "within each analysis subgroup"
        ),

        "cross_category_evidence": (
            "Descriptive heterogeneity only; "
            "not leave-one-category-out generalization"
        ),

        "joint_text_structured": [
            "Aspect mention gaps by category-specific price bands",
            "Aspect mention gaps by product feature-list presence",
            "Aspect mention gaps by verified-purchase status",
            "Aspect mention gaps by review length",
        ],

        "notes": [
            "Structured subgroup comparisons are not causal effects.",
            "Missing product prices form a separate group.",
            "Price halves use category-specific observed medians.",
            "Review strata require both rating groups within each stratum.",
            "Subgroup product populations may differ.",
            "Bootstrap is performed at product level.",
            "Percentile intervals are not multiplicity-adjusted.",
            "Products were purposefully sampled.",
            "Aspect dictionary is not independently validated.",
            "Helpful votes are excluded as potentially post-review information.",
            "No predictive generalization or causal effect is claimed.",
        ],

        "outputs": {
            name: path.relative_to(root).as_posix()
            for name, path in outputs.items()
        },
    }

    outputs["audit"].write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ----------------------------------------------
    # 14. Terminal summary
    # ----------------------------------------------

    print(
        f"Reviews: {len(reviews):,} | "
        f"Eligible products: {len(products):,}"
    )

    print(
        "\nCategory gap summary "
        "(pp, negative - positive):"
    )

    print(
        categories.pivot(
            index="aspect",
            columns="category",
            values="mean_gap_pp",
        ).to_string()
    )

    print(
        "\nDirection consistent across "
        "all three categories:"
    )

    print(
        direction[
            [
                "aspect",
                "same_nonzero_direction_all_three_categories",
            ]
        ].to_string(index=False)
    )

    print(
        "\nObserved product price medians by category:"
    )

    for category, median in medians.items():
        print(f"  {category}: {median}")

    print(
        "\nProduct counts by price band:"
    )

    print(
        products.groupby(
            ["category", "price_band"]
        ).size().to_string()
    )

    print(
        "\nReview-level structured strata, "
        "eligible product counts:"
    )

    print(
        review_strata[
            review_strata["scope"] == "ALL"
        ].pivot(
            index="aspect",
            columns=["dimension", "band"],
            values="eligible_products",
        ).head(1).to_string()
    )

    print(
        "\nAudit:",
        outputs["audit"].relative_to(root).as_posix(),
    )

    print(
        "Figures:",
        figure_category.relative_to(root).as_posix(),
        "|",
        figure_price.relative_to(root).as_posix(),
    )


if __name__ == "__main__":
    main()
