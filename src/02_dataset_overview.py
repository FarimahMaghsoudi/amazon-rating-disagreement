
import json
import gzip
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "reports"

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]


def open_jsonl(name):
    """Open JSONL file, compressed or uncompressed."""
    plain = DATA_DIR / f"{name}.jsonl"
    compressed = DATA_DIR / f"{name}.jsonl.gz"

    if plain.exists():
        return open(plain, "rt", encoding="utf-8")

    if compressed.exists():
        return gzip.open(compressed, "rt", encoding="utf-8")

    raise FileNotFoundError(f"Dataset not found: {name}")


def analyze_category(category):
    print(f"\nAnalyzing {category}...", flush=True)

    total_reviews = 0
    products = set()
    users = set()
    ratings = {star: 0 for star in range(1, 6)}

    # Read all reviews, one record at a time
    with open_jsonl(category) as file:
        for line in file:
            if not line.strip():
                continue

            review = json.loads(line)
            total_reviews += 1

            parent_asin = review.get("parent_asin")
            user_id = review.get("user_id")
            rating = review.get("rating")

            if parent_asin:
                products.add(parent_asin)

            if user_id:
                users.add(user_id)

            if rating in ratings:
                ratings[rating] += 1

    # Count metadata records
    metadata_count = 0

    with open_jsonl(f"meta_{category}") as file:
        for line in file:
            if line.strip():
                metadata_count += 1

    valid_ratings = sum(ratings.values())

    mean_rating = (
        sum(star * count for star, count in ratings.items())
        / valid_ratings
        if valid_ratings else None
    )

    result = {
        "category": category,
        "total_reviews": total_reviews,
        "unique_products": len(products),
        "unique_users": len(users),
        "metadata_records": metadata_count,
        "mean_rating": mean_rating,
        "rating_distribution": ratings,
    }

    print(f"Total reviews: {total_reviews:,}")
    print(f"Unique products: {len(products):,}")
    print(f"Unique users: {len(users):,}")
    print(f"Metadata records: {metadata_count:,}")
    print(f"Mean rating: {mean_rating:.3f}")

    print("Rating distribution:")
    for star, count in ratings.items():
        percentage = 100 * count / valid_ratings
        print(f"  {star} stars: {count:,} ({percentage:.2f}%)")

    return result


def main():
    results = []

    for category in CATEGORIES:
        results.append(analyze_category(category))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "phase1_dataset_overview.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("Analysis completed successfully!")
    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
