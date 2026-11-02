
import gzip
import json
import random
import html
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

CATEGORY = "Health_and_Personal_Care"


def open_jsonl(name):
    plain = RAW_DIR / f"{name}.jsonl"
    compressed = RAW_DIR / f"{name}.jsonl.gz"

    if plain.exists():
        return open(plain, "rt", encoding="utf-8")

    if compressed.exists():
        return gzip.open(compressed, "rt", encoding="utf-8")

    raise FileNotFoundError(name)


def find_contrasting_pair(df):
    """Use the same selection method as step 12."""

    selected = df[
        (df["review_count"] >= 50)
        & df["mean_rating"].between(2.5, 4.5)
        & (df["eligible_for_aspect_analysis"] == 1)
    ].copy()

    selected["mean_group"] = (
        selected["mean_rating"].round(1)
    )

    best_pair = None
    best_difference = -1

    for _, group in selected.groupby("mean_group"):
        if len(group) < 2:
            continue

        low = group.loc[group["rating_std"].idxmin()]
        high = group.loc[group["rating_std"].idxmax()]

        if abs(
            low["mean_rating"] - high["mean_rating"]
        ) > 0.05:
            continue

        difference = (
            high["rating_std"] - low["rating_std"]
        )

        if difference > best_difference:
            best_difference = difference
            best_pair = (low, high)

    if best_pair is None:
        raise ValueError("No suitable product pair found.")

    return best_pair


def clean_text(text):
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_metadata(product_ids):
    products = {}

    with open_jsonl(f"meta_{CATEGORY}") as file:
        for line in file:
            if not line.strip():
                continue

            item = json.loads(line)
            parent = item.get("parent_asin")

            if parent in product_ids:
                products[parent] = item

            if len(products) == len(product_ids):
                break

    return products


def load_reviews(product_ids):
    reviews = {parent: [] for parent in product_ids}

    with open_jsonl(CATEGORY) as file:
        for line in file:
            if not line.strip():
                continue

            review = json.loads(line)
            parent = review.get("parent_asin")

            if parent in product_ids:
                reviews[parent].append(review)

    return reviews


def show_review_samples(reviews, positive):
    if positive:
        selected = [
            r for r in reviews
            if r.get("rating") in (4, 5)
            and len(clean_text(r.get("text")).split()) >= 20
        ]
        label = "POSITIVE REVIEWS"
    else:
        selected = [
            r for r in reviews
            if r.get("rating") in (1, 2)
            and len(clean_text(r.get("text")).split()) >= 20
        ]
        label = "NEGATIVE REVIEWS"

    # Reproducible random sampling
    rng = random.Random(42)
    samples = rng.sample(selected, min(3, len(selected)))

    print(f"\n{label}")
    print("-" * 50)

    for i, review in enumerate(samples, 1):
        text = clean_text(review.get("text"))
        print(f"\nReview {i}")
        print(f"Rating: {review.get('rating')}")
        print(f"Title: {clean_text(review.get('title'))}")
        print(f"Text: {text[:500]}...")


def main():
    path = (
        PROCESSED_DIR
        / f"{CATEGORY}_product_disagreement.csv"
    )

    df = pd.read_csv(
        path, dtype={"parent_asin": str}
    )

    low, high = find_contrasting_pair(df)

    selected_products = [
        ("LOWER DISAGREEMENT", low),
        ("HIGHER DISAGREEMENT", high),
    ]

    ids = {
        str(low["parent_asin"]),
        str(high["parent_asin"]),
    }

    metadata = load_metadata(ids)
    reviews = load_reviews(ids)

    for label, product in selected_products:
        parent = str(product["parent_asin"])
        info = metadata.get(parent, {})

        print("\n" + "=" * 65)
        print(label)
        print("=" * 65)

        print(f"Parent ASIN: {parent}")
        print(f"Product: {info.get('title', 'Unknown')}")
        print(f"Brand/Store: {info.get('store')}")
        print(f"Price: {info.get('price')}")

        print(f"Review count: {product['review_count']}")
        print(f"Mean rating: {product['mean_rating']:.3f}")
        print(f"Standard deviation: {product['rating_std']:.3f}")

        print("\nRating distribution:")
        for star in range(1, 6):
            print(
                f"  {star} stars: "
                f"{int(product[f'star_{star}'])}"
            )

        show_review_samples(reviews[parent], positive=True)
        show_review_samples(reviews[parent], positive=False)

    print("\nProduct review inspection completed!")


if __name__ == "__main__":
    main()
