
"""Phase 2 Step 10: within-product aspect mention associations.

A pre-specified, cross-category English phrase dictionary detects aspect
mentions in the prepared review BODY.

For each (category, parent_asin), compare the proportion of negative
(1-2 stars) and positive (4-5 stars) reviews mentioning an aspect.

Average within-product differences with EQUAL product weights.

This is exploratory association of mentions, not aspect-level sentiment,
causality, or out-of-sample generalization.

Neutral reviews (3 stars) are retained in per-review outputs but excluded
from paired comparisons.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Project paths and constants
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

CATEGORIES = (
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
)

KEYS = [
    "category",
    "parent_asin",
]


# --------------------------------------------------
# 2. Define the nine aspect dictionaries
# --------------------------------------------------

# These are fixed lexical indicators, not a trained
# aspect detection model.
#
# The same dictionary is applied to all categories.
# A review may mention multiple aspects.

ASPECTS = {

    "performance": {
        "definition": "Reported functionality or effectiveness",
        "pattern": (
            r"\b(?:work|works|worked|working|"
            r"function(?:s|ed|ing|al|ality)?|"
            r"perform(?:s|ed|ing|ance)?|"
            r"effective(?:ness|ly)?|"
            r"does the job|did the job)\b"
        ),
    },

    "quality_material": {
        "definition": "Construction, defects, material or quality",
        "pattern": (
            r"\b(?:quality|material(?:s)?|construction|"
            r"build quality|sturd(?:y|iness)|flimsy|"
            r"defect(?:ive|s)?|poorly made|well made|"
            r"cheaply made|fabric|plastic|metal)\b"
        ),
    },

    "durability": {
        "definition": "Longevity, breakage and reliability",
        "pattern": (
            r"\b(?:durab(?:le|ility)|reliab(?:le|ility)|"
            r"broke|broken|breaks?|breaking|lasts|"
            r"lasted|lasting|long[- ]lasting|"
            r"wear(?:s|ing)? out|fell apart|"
            r"stopped working)\b"
        ),
    },

    "ease_of_use": {
        "definition": "Ease, complexity, installation and instructions",
        "pattern": (
            r"\b(?:easy to (?:use|install|apply|clean|operate)|"
            r"difficult to (?:use|install|apply|clean|operate)|"
            r"ease of use|user[- ]friendly|"
            r"simple to (?:use|install|apply|clean|operate)|"
            r"installation|install(?:ed|ing)?|"
            r"setup|set up|instructions?|"
            r"complicated|convenien(?:t|ce))\b"
        ),
    },

    "price_value": {
        "definition": "Price, perceived value and affordability",
        "pattern": (
            r"\b(?:price|priced|pricing|"
            r"cost(?:s|ly)?|expensive|cheap|"
            r"affordab(?:le|ility)|value|worth|"
            r"overpriced|money|budget)\b"
        ),
    },

    "packaging_delivery": {
        "definition": "Packaging and delivery experience",
        "pattern": (
            r"\b(?:packag(?:e|es|ed|ing)|shipping|"
            r"shipped|deliver(?:y|ed)|arrived|arrival|"
            r"box(?:es|ed)?|unboxed|sealed|seal|"
            r"damaged during shipping)\b"
        ),
    },

    "fit_compatibility": {
        "definition": "Fit, size, replacement and compatibility",
        "pattern": (
            r"\b(?:fit|fits|fitting|compatible|"
            r"compatibility|size|sizing|too big|"
            r"too small|replacement|"
            r"replac(?:e|ed|ing)|adapter|adaptor)\b"
        ),
    },

    "comfort_sensory": {
        "definition": "Comfort, texture, scent and bodily reactions",
        "pattern": (
            r"\b(?:comfort(?:able|ably)?|"
            r"uncomfortab(?:le|ly)|soft|rough|smooth|"
            r"sticky|greasy|texture|scent(?:ed)?|"
            r"fragrance|smell(?:s|ed|ing)?|"
            r"odor|odour|perfume|itch(?:y|ing)?|"
            r"irritat(?:e|ed|ion)|burning|rash)\b"
        ),
    },

    "service_returns": {
        "definition": "Seller support, refunds, returns and warranty",
        "pattern": (
            r"\b(?:customer service|customer support|"
            r"seller|vendor|refund(?:ed)?|"
            r"return(?:ed|ing|s)?|warranty|"
            r"exchange(?:d)?|support team|"
            r"contact(?:ed|ing)? (?:the )?"
            r"(?:seller|support))\b"
        ),
    },
}


COMPILED = {
    aspect: re.compile(
        spec["pattern"],
        flags=re.IGNORECASE,
    )
    for aspect, spec in ASPECTS.items()
}


# --------------------------------------------------
# 3. Calculate file SHA256
# --------------------------------------------------

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


# --------------------------------------------------
# 4. Load and validate input files
# --------------------------------------------------

def load_inputs(root):

    data = root / "data" / "processed"

    source = data / "phase2_structured_features.csv"

    row_map_path = data / "phase2_tfidf_rows.csv"

    audit_path = (
        root
        / "reports"
        / "phase2"
        / "clustering_stability_k10_audit.json"
    )

    for path in (
        source,
        row_map_path,
        audit_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing prerequisite: {path}"
            )

    audit = json.loads(
        audit_path.read_text(encoding="utf-8")
    )

    if sha256_file(source) != audit.get(
        "source_csv_sha256"
    ):
        raise ValueError(
            "Source CSV differs from Step 9. "
            "Restore/rebuild inputs."
        )

    reviews = pd.read_csv(
        source,
        dtype=str,
        keep_default_na=False,
    )

    row_map = pd.read_csv(
        row_map_path,
        dtype=str,
        keep_default_na=False,
    )

    required = set(
        KEYS
        + [
            "rating",
            "rating_group",
            "text_prepared",
            "selection_group",
        ]
    )

    missing = required - set(reviews.columns)

    if missing:
        raise ValueError(
            f"Input lacks columns: {sorted(missing)}"
        )

    if (
        len(reviews) != audit.get("reviews")
        or len(reviews) != len(row_map)
    ):
        raise ValueError(
            "Input row counts do not match Step 9."
        )

    if not np.array_equal(
        pd.to_numeric(
            row_map["row_index"],
            errors="raise",
        ).to_numpy(),
        np.arange(len(reviews)),
    ):
        raise ValueError(
            "Step 5 row indices are not aligned."
        )

    for col in (
        "category",
        "parent_asin",
        "rating_group",
    ):
        if (
            col not in row_map
            or not reviews[col].equals(row_map[col])
        ):
            raise ValueError(
                f"Step 5 row alignment mismatch: {col}"
            )

    if any(
        reviews[col].str.strip().eq("").any()
        for col in (*KEYS, "text_prepared")
    ):
        raise ValueError(
            "Product key or prepared review text is empty."
        )

    if set(reviews["category"]) - set(CATEGORIES):
        raise ValueError(
            "Unexpected category in source reviews."
        )

    if set(reviews["selection_group"]) - {
        "high",
        "low",
    }:
        raise ValueError(
            "Unexpected Phase 1 selection group."
        )

    numeric_rating = pd.to_numeric(
        reviews["rating"],
        errors="raise",
    )

    expected = numeric_rating.map({
        1: "negative",
        2: "negative",
        3: "neutral",
        4: "positive",
        5: "positive",
    })

    if (
        expected.isna().any()
        or not expected.equals(reviews["rating_group"])
    ):
        raise ValueError(
            "Rating groups do not match "
            "1-2 / 3 / 4-5 mapping."
        )

    grouped_selection = (
        reviews.groupby(
            KEYS,
            sort=True,
        )["selection_group"].nunique()
    )

    if (grouped_selection != 1).any():
        raise ValueError(
            "A selected product has inconsistent "
            "selection groups."
        )

    return reviews, source


# --------------------------------------------------
# 5. Detect aspect mentions in each review
# --------------------------------------------------

def add_aspect_indicators(reviews):

    annotated = reviews[
        [
            "category",
            "parent_asin",
            "asin",
            "selection_group",
            "rating_group",
        ]
    ].copy()

    annotated.insert(
        0,
        "row_index",
        np.arange(len(reviews)),
    )

    texts = reviews["text_prepared"]

    for aspect, regex in COMPILED.items():

        # FIX:
        # "in return for an honest review" refers to
        # receiving something in exchange for a review.
        # It is NOT about returning a purchased item.
        #
        # Suppress this contextual phrase only when
        # detecting service_returns.
        #
        # All other aspects remain unchanged.

        scan_texts = (
            texts.str.replace(
                r"\bin\s+return\s+for\b",
                " ",
                regex=True,
                case=False,
            )
            if aspect == "service_returns"
            else texts
        )

        annotated[aspect] = (
            scan_texts.str.contains(
                regex,
                na=False,
            )
            .astype(np.uint8)
        )

    return annotated


# --------------------------------------------------
# 6. Calculate positive/negative rates per product
# --------------------------------------------------

def compute_product_pairs(annotated):

    pair_counts = (
        annotated[
            annotated["rating_group"].isin(
                ("positive", "negative")
            )
        ]
        .groupby(
            KEYS
            + [
                "selection_group",
                "rating_group",
            ],
            sort=True,
        )
        .agg(
            review_count=("row_index", "size"),
            **{
                aspect: (aspect, "sum")
                for aspect in ASPECTS
            },
        )
        .reset_index()
    )

    pos = pair_counts.loc[
        pair_counts["rating_group"] == "positive"
    ].copy()

    neg = pair_counts.loc[
        pair_counts["rating_group"] == "negative"
    ].copy()

    join_cols = KEYS + ["selection_group"]

    paired = pos.merge(
        neg,
        on=join_cols,
        how="outer",
        suffixes=("_pos", "_neg"),
        validate="one_to_one",
    )

    for col in (
        "review_count_pos",
        "review_count_neg",
    ):
        paired[col] = (
            paired[col]
            .fillna(0)
            .astype(int)
        )

    for aspect in ASPECTS:

        for suffix in (
            "pos",
            "neg",
        ):

            col = f"{aspect}_{suffix}"

            paired[col] = (
                paired[col]
                .fillna(0)
                .astype(int)
            )

    records = []

    for item in paired.itertuples(index=False):

        record = item._asdict()

        n_pos = record["review_count_pos"]
        n_neg = record["review_count_neg"]

        for aspect in ASPECTS:

            p = record[f"{aspect}_pos"]
            m = record[f"{aspect}_neg"]

            positive_rate = (
                100 * p / n_pos
                if n_pos
                else np.nan
            )

            negative_rate = (
                100 * m / n_neg
                if n_neg
                else np.nan
            )

            records.append({
                "category": record["category"],

                "parent_asin": record["parent_asin"],

                "selection_group": record[
                    "selection_group"
                ],

                "aspect": aspect,

                "n_positive": n_pos,

                "n_negative": n_neg,

                "positive_mentions": p,

                "negative_mentions": m,

                "positive_rate_pct": positive_rate,

                "negative_rate_pct": negative_rate,

                "gap_negative_minus_positive_pp": (
                    negative_rate - positive_rate
                    if n_pos and n_neg
                    else np.nan
                ),
            })

    return pd.DataFrame(records)


# --------------------------------------------------
# 7. Calculate bootstrap summaries
# --------------------------------------------------

def summarize_with_bootstrap(
    pairs,
    repetitions,
    seed,
):
    """Equal-weight product gaps; pooled CI stratified by category."""

    eligible = pairs[
        (pairs["n_positive"] >= 1)
        & (pairs["n_negative"] >= 1)
    ]

    names = list(ASPECTS)

    by_category = {}

    rng = np.random.default_rng(seed)

    for category in CATEGORIES:

        subset = eligible.loc[
            eligible["category"] == category
        ]

        gap = subset.pivot(
            index="parent_asin",
            columns="aspect",
            values="gap_negative_minus_positive_pp",
        ).reindex(columns=names)

        if (
            gap.empty
            or gap.isna().any().any()
        ):
            raise ValueError(
                f"Missing pair data for category {category}."
            )

        mat = gap.to_numpy(dtype=float)

        draws = rng.integers(
            0,
            len(mat),
            size=(
                repetitions,
                len(mat),
            ),
        )

        boot = mat[draws].mean(axis=1)

        by_category[category] = (
            subset,
            mat,
            boot,
        )

    pooled_total = sum(
        len(data[1])
        for data in by_category.values()
    )

    pooled_boot = (
        sum(
            len(mat) * boot
            for _, mat, boot in by_category.values()
        )
        / pooled_total
    )

    summaries = []

    for scope in (
        "ALL",
        *CATEGORIES,
    ):

        if scope == "ALL":

            subset = eligible
            boot = pooled_boot

        else:

            subset, _, boot = by_category[scope]

        unique_products = (
            subset[KEYS]
            .drop_duplicates()
            .shape[0]
        )

        for j, aspect in enumerate(names):

            aspect_rows = subset.loc[
                subset["aspect"] == aspect
            ]

            deltas = (
                aspect_rows[
                    "gap_negative_minus_positive_pp"
                ]
                .to_numpy()
            )

            lower, upper = np.percentile(
                boot[:, j],
                [2.5, 97.5],
            )

            summaries.append({
                "scope": scope,

                "aspect": aspect,

                "eligible_products": int(
                    unique_products
                ),

                "positive_reviews_in_eligible_products": int(
                    aspect_rows["n_positive"].sum()
                ),

                "negative_reviews_in_eligible_products": int(
                    aspect_rows["n_negative"].sum()
                ),

                "mean_positive_mention_pct": round(
                    float(
                        aspect_rows[
                            "positive_rate_pct"
                        ].mean()
                    ),
                    3,
                ),

                "mean_negative_mention_pct": round(
                    float(
                        aspect_rows[
                            "negative_rate_pct"
                        ].mean()
                    ),
                    3,
                ),

                "mean_gap_pp": round(
                    float(deltas.mean()),
                    3,
                ),

                "median_gap_pp": round(
                    float(np.median(deltas)),
                    3,
                ),

                "bootstrap_95_low_pp": round(
                    float(lower),
                    3,
                ),

                "bootstrap_95_high_pp": round(
                    float(upper),
                    3,
                ),

                "products_gap_positive": int(
                    (deltas > 0).sum()
                ),

                "products_gap_negative": int(
                    (deltas < 0).sum()
                ),

                "products_gap_zero": int(
                    (deltas == 0).sum()
                ),
            })

    return pd.DataFrame(summaries), eligible


# --------------------------------------------------
# 8. Sensitivity to minimum reviews per group
# --------------------------------------------------

def threshold_diagnostic(pairs):

    rows = []

    for threshold in (
        1,
        2,
        3,
    ):

        sub = pairs[
            (pairs["n_positive"] >= threshold)
            & (pairs["n_negative"] >= threshold)
        ]

        for aspect, data in sub.groupby(
            "aspect",
            sort=True,
        ):

            rows.append({
                "minimum_reviews_per_group": threshold,

                "aspect": aspect,

                "products": int(
                    len(data)
                ),

                "mean_gap_pp": round(
                    float(
                        data[
                            "gap_negative_minus_positive_pp"
                        ].mean()
                    ),
                    3,
                ),
            })

    return pd.DataFrame(rows)


# --------------------------------------------------
# 9. Save matching text examples
# --------------------------------------------------

def matching_examples(
    reviews,
    indicators,
    per_scope=2,
):

    rows = []

    for aspect, regex in COMPILED.items():

        for category in CATEGORIES:

            for group in (
                "positive",
                "negative",
            ):

                mask = (
                    (indicators[aspect] == 1)
                    & (
                        indicators["category"]
                        == category
                    )
                    & (
                        indicators["rating_group"]
                        == group
                    )
                )

                ids = np.flatnonzero(
                    mask.to_numpy()
                )

                if len(ids) == 0:
                    continue

                picked = np.random.default_rng(
                    42
                ).choice(
                    ids,
                    size=min(
                        per_scope,
                        len(ids),
                    ),
                    replace=False,
                )

                for idx in sorted(picked):

                    body = reviews.iloc[
                        int(idx)
                    ]["text_prepared"]

                    # FIX:
                    # Apply the same contextual suppression
                    # used in add_aspect_indicators().
                    #
                    # This prevents the diagnostic examples
                    # from disagreeing with the aspect flags.

                    scan_body = (
                        re.sub(
                            r"\bin\s+return\s+for\b",
                            " ",
                            body,
                            flags=re.IGNORECASE,
                        )
                        if aspect == "service_returns"
                        else body
                    )

                    match = regex.search(scan_body)

                    if match is None:
                        raise ValueError(
                            "Mismatch between aspect flag "
                            "and match example."
                        )

                    rows.append({
                        "row_index": int(idx),

                        "category": category,

                        "parent_asin": reviews.iloc[
                            int(idx)
                        ]["parent_asin"],

                        "rating_group": group,

                        "aspect": aspect,

                        "matched_expression": (
                            match.group(0)
                        ),

                        "review_excerpt": body[:250],
                    })

    return pd.DataFrame(rows)


# --------------------------------------------------
# 10. Plot within-product aspect gaps
# --------------------------------------------------

def plot_gaps(summary, path):

    part = summary.loc[
        summary["scope"] == "ALL"
    ].copy()

    part = part.sort_values(
        "mean_gap_pp",
        ascending=True,
    )

    x = part["mean_gap_pp"].to_numpy()

    low = part[
        "bootstrap_95_low_pp"
    ].to_numpy()

    high = part[
        "bootstrap_95_high_pp"
    ].to_numpy()

    errors = np.vstack((
        np.maximum(
            0,
            x - low,
        ),

        np.maximum(
            0,
            high - x,
        ),
    ))

    y = np.arange(
        len(part)
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.barh(
        y,
        x,
        xerr=errors,
        capsize=3,
    )

    ax.axvline(
        0,
        linewidth=1,
    )

    ax.set_yticks(
        y,
        part["aspect"].str.replace(
            "_",
            " ",
        ),
    )

    ax.set_xlabel(
        "Mean (negative minus positive) mention rate, "
        "percentage points"
    )

    ax.set_title(
        "Within-product aspect mentions: "
        "equal product weights"
    )

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=160,
    )

    plt.close(fig)


# --------------------------------------------------
# 11. Main analysis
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
        "--bootstrap-seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.bootstrap < 100:
        parser.error(
            "At least 100 bootstrap replicates are required."
        )

    root = args.root.resolve()

    reviews, source_path = load_inputs(root)

    data = (
        root
        / "data"
        / "processed"
    )

    reports = (
        root
        / "reports"
        / "phase2"
    )

    figures = (
        root
        / "figures"
        / "phase2"
    )

    for directory in (
        data,
        reports,
        figures,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ----------------------------------------------
    # 12. Detect aspects and calculate gaps
    # ----------------------------------------------

    flags = add_aspect_indicators(reviews)

    products = compute_product_pairs(flags)

    summary, eligible = summarize_with_bootstrap(
        products,
        args.bootstrap,
        args.bootstrap_seed,
    )

    sensitivity = threshold_diagnostic(
        products
    )

    examples = matching_examples(
        reviews,
        flags,
    )

    # ----------------------------------------------
    # 13. Output paths
    # ----------------------------------------------

    destinations = {

        "aspect_flags": (
            data / "phase2_aspect_flags.csv"
        ),

        "product_pairs": (
            data / "phase2_aspect_product_pairs.csv"
        ),

        "match_examples": (
            data / "phase2_aspect_match_examples.csv"
        ),

        "lexicon": (
            reports / "aspect_lexicon.csv"
        ),

        "summary": (
            reports / "aspect_within_product_summary.csv"
        ),

        "threshold_sensitivity": (
            reports / "aspect_threshold_sensitivity.csv"
        ),

        "figure": (
            figures / "aspect_within_product_gaps.png"
        ),

        "audit": (
            reports / "aspect_within_product_audit.json"
        ),
    }

    # ----------------------------------------------
    # 14. Save outputs
    # ----------------------------------------------

    flags.to_csv(
        destinations["aspect_flags"],
        index=False,
    )

    products.to_csv(
        destinations["product_pairs"],
        index=False,
    )

    examples.to_csv(
        destinations["match_examples"],
        index=False,
    )

    pd.DataFrame([
        {
            "aspect": aspect,

            "definition": spec["definition"],

            "regex": spec["pattern"],
        }
        for aspect, spec in ASPECTS.items()
    ]).to_csv(
        destinations["lexicon"],
        index=False,
    )

    summary.to_csv(
        destinations["summary"],
        index=False,
    )

    sensitivity.to_csv(
        destinations["threshold_sensitivity"],
        index=False,
    )

    plot_gaps(
        summary,
        destinations["figure"],
    )

    # ----------------------------------------------
    # 15. Build audit report
    # ----------------------------------------------

    product_counts = (
        flags[KEYS]
        .drop_duplicates()
        .groupby("category")
        .size()
        .to_dict()
    )

    eligible_counts = (
        eligible[KEYS]
        .drop_duplicates()
        .groupby("category")
        .size()
        .to_dict()
    )

    per_review_coverage = (
        flags[list(ASPECTS)]
        .sum(axis=1)
    )

    report = {
        "step": "phase2_10_within_product_aspects",

        "source_sha256": sha256_file(
            source_path
        ),

        "reviews_total": len(reviews),

        "products_total": int(
            flags[KEYS]
            .drop_duplicates()
            .shape[0]
        ),

        "products_total_by_category": {
            category: int(
                product_counts.get(
                    category,
                    0,
                )
            )
            for category in CATEGORIES
        },

        "products_eligible_min_1_positive_and_1_negative": int(
            eligible[KEYS]
            .drop_duplicates()
            .shape[0]
        ),

        "eligible_by_category": {
            category: int(
                eligible_counts.get(
                    category,
                    0,
                )
            )
            for category in CATEGORIES
        },

        "products_excluded_no_pos_or_no_neg": int(
            flags[KEYS]
            .drop_duplicates()
            .shape[0]
            -
            eligible[KEYS]
            .drop_duplicates()
            .shape[0]
        ),

        "total_neutral_reviews_excluded_from_pairs": int(
            (
                flags["rating_group"]
                == "neutral"
            ).sum()
        ),

        "reviews_without_any_detected_aspect": int(
            (
                per_review_coverage == 0
            ).sum()
        ),

        "duplicate_candidate_rows_preserved": (
            int(
                reviews["duplicate_candidate"]
                .str.lower()
                .eq("true")
                .sum()
            )
            if "duplicate_candidate" in reviews
            else None
        ),

        "aspects": list(ASPECTS),

        "aspect_definition": (
            "Binary regex mention in prepared review body; "
            "multiple aspects per review allowed."
        ),

        "contrast": (
            "Mean over eligible products of "
            "[negative mention % minus positive mention %]."
        ),

        "neutral_reviews_used_in_contrast": False,

        "product_key": KEYS,

        "product_weighting": (
            "equal per eligible product, "
            "not pooled reviews"
        ),

        "bootstrap": {
            "replicates": args.bootstrap,

            "seed": args.bootstrap_seed,

            "unit": "product",

            "pooled_bootstrap_stratified_by_category": True,

            "interval": (
                "2.5th to 97.5th empirical percentiles; "
                "descriptive only"
            ),
        },

        "thresholds_checked": [
            1,
            2,
            3,
        ],

        "outputs": {
            key: value.relative_to(
                root
            ).as_posix()
            for key, value in destinations.items()
        },

        "limitations": [
            "Aspect detection uses a manually defined, "
            "unvalidated English keyword dictionary.",

            "Mention is not aspect-level sentiment, "
            "satisfaction or causality.",

            "Multiple aspects can be counted "
            "in a single review.",

            "One-review-per-group products have "
            "noisy individual prevalence estimates.",

            "Products and reviews were purposefully sampled; "
            "confidence intervals do not imply "
            "population representativeness.",

            "Reservoir sample quotas cap reviews "
            "per rating group per product.",

            "Potential duplicate signatures remain; "
            "none were silently removed.",

            "Only review body (text_prepared) is scanned; "
            "review titles are excluded.",

            "Cross-category patterns require "
            "separate evaluation in Step 11.",

            "No test-set prediction or leakage-safe "
            "generalization evaluation is claimed.",
        ],
    }

    destinations["audit"].write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ----------------------------------------------
    # 16. Print summary
    # ----------------------------------------------

    print(
        f"Reviews: {len(reviews):,}"
    )

    print(
        "Selected products: "
        f"{report['products_total']:,}"
    )

    print(
        "Eligible paired products: "
        f"{report['products_eligible_min_1_positive_and_1_negative']:,}"
    )

    print(
        "Eligible products by category:"
    )

    for category, n in report[
        "eligible_by_category"
    ].items():

        print(
            f"  {category}: {n:,}"
        )

    print(
        "\nWithin-product gaps (pp): "
        "negative minus positive, "
        "equal product weights"
    )

    columns = [
        "aspect",
        "eligible_products",
        "mean_gap_pp",
        "bootstrap_95_low_pp",
        "bootstrap_95_high_pp",
    ]

    print(
        summary.loc[
            summary["scope"] == "ALL",
            columns,
        ].to_string(index=False)
    )

    print(
        "\nMinimum reviews per group "
        "threshold diagnostic:"
    )

    print(
        sensitivity.pivot(
            index="aspect",
            columns="minimum_reviews_per_group",
            values="mean_gap_pp",
        ).to_string()
    )

    print(
        "\nAudit:",
        destinations["audit"]
        .relative_to(root)
        .as_posix(),
    )

    print(
        "Figure:",
        destinations["figure"]
        .relative_to(root)
        .as_posix(),
    )


if __name__ == "__main__":
    main()
