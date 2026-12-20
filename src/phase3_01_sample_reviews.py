
"""Phase 3, Step 1: Create an independent review sample."""

import html
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data/raw"
PROCESSED_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "reports/phase3"

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]

SEED = 42
PRODUCTS_PER_CATEGORY = 1000
REVIEWS_PER_PRODUCT = 20


# 1. Read raw reviews without loading the entire dataset into memory.
def read_reviews(category):
    path = RAW_DIR / f"{category}.jsonl"

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                yield line_number, json.loads(line)


# 2. Clean text and check basic review eligibility.
def clean_text(value):
    if not isinstance(value, str):
        return ""

    text = html.unescape(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unicodedata.normalize("NFC", text)

    return " ".join(text.split())


def valid_review_text(review):
    rating = review.get("rating")

    if isinstance(rating, bool) or rating not in (1, 2, 3, 4, 5):
        return ""

    return clean_text(review.get("text"))


# 3. Count eligible reviews for each product.
def count_reviews(category, excluded_products):
    counts = Counter()

    for _, review in read_reviews(category):
        parent = review.get("parent_asin")

        if not isinstance(parent, str) or not parent.strip():
            continue

        if parent in excluded_products:
            continue

        if valid_review_text(review):
            counts[parent] += 1

    return counts


# 4. Randomly select reviews from the chosen products.
def sample_reviews(category, selected_counts, rng):
    positions = {
        parent: set(rng.sample(range(count), REVIEWS_PER_PRODUCT))
        for parent, count in selected_counts.items()
    }

    seen = Counter()
    rows = []

    for line_number, review in read_reviews(category):
        parent = review.get("parent_asin")

        if not isinstance(parent, str) or parent not in positions:
            continue

        text = valid_review_text(review)

        if not text:
            continue

        position = seen[parent]
        seen[parent] += 1

        if position not in positions[parent]:
            continue

        rows.append({
            "review_id": f"{category}:{line_number}",
            "category": category,
            "parent_asin": parent,
            "asin": review.get("asin"),
            "user_id": review.get("user_id"),
            "rating": int(review["rating"]),
            "title": clean_text(review.get("title")),
            "text_prepared": text,
            "timestamp": review.get("timestamp"),
            "verified_purchase": review.get("verified_purchase"),
        })

    expected = len(selected_counts) * REVIEWS_PER_PRODUCT

    if len(rows) != expected or seen != Counter(selected_counts):
        raise ValueError(f"Inconsistent sampling results: {category}")

    return rows


# 5. Build the independent Phase 3 dataset.
def main():
    rng = random.Random(SEED)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    previous_products = pd.read_csv(
        ROOT / "reports/phase1_selected_products.csv",
        dtype={"parent_asin": str},
    )

    excluded_products = set(previous_products["parent_asin"])

    print(f"Excluded exploratory products: {len(excluded_products):,}")

    # First pass: count valid reviews.
    category_counts = {}

    for category in CATEGORIES:
        print(f"Counting reviews: {category}", flush=True)

        category_counts[category] = count_reviews(
            category, excluded_products
        )

    # Identify products shared between categories.
    parent_categories = Counter(
        parent
        for counts in category_counts.values()
        for parent in counts
    )

    all_rows = []
    selected_products = []
    audit = {
        "seed": SEED,
        "products_per_category": PRODUCTS_PER_CATEGORY,
        "reviews_per_product": REVIEWS_PER_PRODUCT,
        "excluded_exploratory_products": len(excluded_products),
        "by_category": {},
    }

    # Second pass: sample products and reviews.
    for category in CATEGORIES:
        counts = category_counts[category]

        eligible_products = sorted(
            parent
            for parent, count in counts.items()
            if count >= REVIEWS_PER_PRODUCT
            and parent_categories[parent] == 1
        )

        if len(eligible_products) < PRODUCTS_PER_CATEGORY:
            raise ValueError(f"Insufficient eligible products: {category}")

        selected = rng.sample(
            eligible_products, PRODUCTS_PER_CATEGORY
        )

        selected_counts = {
            parent: counts[parent] for parent in selected
        }

        rows = sample_reviews(category, selected_counts, rng)
        all_rows.extend(rows)

        selected_products.extend({
            "category": category,
            "parent_asin": parent,
            "eligible_review_count": counts[parent],
        } for parent in selected)

        audit["by_category"][category] = {
            "eligible_products": len(eligible_products),
            "selected_products": len(selected),
            "sampled_reviews": len(rows),
        }

        print(
            f"{category}: {len(selected):,} products, "
            f"{len(rows):,} reviews",
            flush=True,
        )

    sample = pd.DataFrame(all_rows)
    products = pd.DataFrame(selected_products)

    if products["parent_asin"].duplicated().any():
        raise ValueError("Shared products detected in sample.")

    if set(products["parent_asin"]) & excluded_products:
        raise ValueError("Overlap with exploratory sample detected.")

    audit["total_products"] = len(products)
    audit["total_reviews"] = len(sample)

    sample.to_csv(
        PROCESSED_DIR / "phase3_review_sample.csv",
        index=False,
    )

    products.to_csv(
        REPORT_DIR / "selected_products.csv",
        index=False,
    )

    (REPORT_DIR / "sampling_audit.json").write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    print(f"\nTotal products: {len(products):,}")
    print(f"Total reviews: {len(sample):,}")
    print("Phase 3 sampling completed successfully.")


if __name__ == "__main__":
    main()
