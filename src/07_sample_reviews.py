
import csv
import gzip
import html
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]

SEED = 42
MIN_WORDS = 20

HIGH_N = 200
LOW_N = 100

MAX_PER_GROUP = {
    "positive": 8,
    "negative": 8,
    "neutral": 4,
}


def open_reviews(category):
    plain = RAW_DIR / f"{category}.jsonl"
    compressed = RAW_DIR / f"{category}.jsonl.gz"

    if plain.exists():
        return open(plain, "rt", encoding="utf-8")

    if compressed.exists():
        return gzip.open(compressed, "rt", encoding="utf-8")

    raise FileNotFoundError(category)


def clean_text(value):
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def select_products(category):
    path = (
        PROCESSED_DIR
        / f"{category}_product_disagreement.csv"
    )

    df = pd.read_csv(
        path, dtype={"parent_asin": str}
    )

    df = df.drop_duplicates("parent_asin")
    df = df.sort_values("parent_asin")

    high = df[
        (df["review_count"] >= 20)
        & (df["rating_std"] >= 1.2)
        & (df["eligible_for_aspect_analysis"] == 1)
    ]

    low = df[
        (df["review_count"] >= 20)
        & (df["rating_std"] <= 0.8)
    ]

    high_sample = high.sample(
        n=min(HIGH_N, len(high)),
        random_state=SEED
    ).copy()

    low_sample = low.sample(
        n=min(LOW_N, len(low)),
        random_state=SEED + 1
    ).copy()

    high_sample["selection_group"] = "high"
    low_sample["selection_group"] = "low"

    selected = pd.concat(
        [high_sample, low_sample],
        ignore_index=True
    )

    selected["category"] = category

    print(
        f"{category}: "
        f"{len(high_sample)} high-disagreement, "
        f"{len(low_sample)} low-disagreement products"
    )

    return selected


def rating_group(rating):
    if rating in (4, 5):
        return "positive"
    if rating in (1, 2):
        return "negative"
    if rating == 3:
        return "neutral"
    return None


def sample_category(category, selected, rng):
    product_groups = dict(
        zip(
            selected["parent_asin"],
            selected["selection_group"]
        )
    )

    # Reservoir sampling: bounded samples per product/group
    samples = defaultdict(list)
    seen_counts = defaultdict(int)

    with open_reviews(category) as file:
        for line in file:
            if not line.strip():
                continue

            review = json.loads(line)
            pid = review.get("parent_asin")

            if pid not in product_groups:
                continue

            group = rating_group(review.get("rating"))

            if group is None:
                continue

            text = clean_text(review.get("text"))

            if len(text.split()) < MIN_WORDS:
                continue

            key = (pid, group)
            seen_counts[key] += 1

            row = {
                "category": category,
                "selection_group": product_groups[pid],
                "parent_asin": pid,
                "asin": review.get("asin"),
                "rating": review.get("rating"),
                "rating_group": group,
                "title": clean_text(review.get("title")),
                "text": text,
                "timestamp": review.get("timestamp"),
                "verified_purchase": review.get(
                    "verified_purchase"
                ),
                "helpful_vote": review.get("helpful_vote"),
            }

            bucket = samples[key]
            limit = MAX_PER_GROUP[group]

            if len(bucket) < limit:
                bucket.append(row)
            else:
                # Uniform reservoir sampling
                index = rng.randrange(seen_counts[key])

                if index < limit:
                    bucket[index] = row

    result = []

    for key in sorted(samples):
        result.extend(samples[key])

    return result


def main():
    rng = random.Random(SEED)

    PROCESSED_DIR.mkdir(
        parents=True, exist_ok=True
    )
    REPORT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    all_rows = []
    selected_tables = []

    for category in CATEGORIES:
        print(f"\nProcessing {category}...", flush=True)

        selected = select_products(category)
        selected_tables.append(selected)

        rows = sample_category(category, selected, rng)
        all_rows.extend(rows)

        print(
            f"Selected reviews: {len(rows):,}",
            flush=True
        )

    output = (
        PROCESSED_DIR / "phase1_text_sample.csv"
    )

    pd.DataFrame(all_rows).to_csv(
        output, index=False, encoding="utf-8"
    )

    selected_products = pd.concat(
        selected_tables, ignore_index=True
    )

    selected_products[
        [
            "category",
            "selection_group",
            "parent_asin",
            "review_count",
            "mean_rating",
            "rating_std",
        ]
    ].to_csv(
        REPORT_DIR / "phase1_selected_products.csv",
        index=False
    )

    summary = (
        pd.DataFrame(all_rows)
        .groupby(
            ["category", "selection_group", "rating_group"]
        )
        .size()
        .reset_index(name="sampled_reviews")
    )

    summary.to_csv(
        REPORT_DIR / "phase1_sampling_summary.csv",
        index=False
    )

    print("\n" + "=" * 55)
    print(f"Total sampled reviews: {len(all_rows):,}")
    print(
        "Total selected products: "
        f"{len(selected_products):,}"
    )
    print("\nSampling completed successfully!")


if __name__ == "__main__":
    main()
