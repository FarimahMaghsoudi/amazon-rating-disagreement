
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]


def open_reviews(category):
    plain = DATA_DIR / f"{category}.jsonl"
    compressed = DATA_DIR / f"{category}.jsonl.gz"

    if plain.exists():
        return open(plain, "rt", encoding="utf-8")

    if compressed.exists():
        return gzip.open(compressed, "rt", encoding="utf-8")

    raise FileNotFoundError(category)


def calculate_metrics(star_counts):
    n = sum(star_counts)

    mean = sum(
        (i + 1) * count
        for i, count in enumerate(star_counts)
    ) / n

    variance = sum(
        count * ((i + 1) - mean) ** 2
        for i, count in enumerate(star_counts)
    ) / n

    entropy = -sum(
        (count / n) * math.log(count / n)
        for count in star_counts
        if count > 0
    ) / math.log(5)

    return mean, variance, math.sqrt(variance), entropy


def analyze_category(category):
    print(f"\nAnalyzing {category}...", flush=True)

    # Five rating counts + two long-text counts
    products = defaultdict(lambda: [0] * 7)

    total_reviews = 0
    skipped_reviews = 0

    with open_reviews(category) as file:
        for line in file:
            if not line.strip():
                continue

            review = json.loads(line)
            total_reviews += 1

            parent = review.get("parent_asin")
            rating = review.get("rating")

            if (
                not parent
                or type(rating) not in (int, float)
                or rating not in (1, 2, 3, 4, 5)
            ):
                skipped_reviews += 1
                continue

            star = int(rating)
            counts = products[parent]

            # Count each star
            counts[star - 1] += 1

            # Count sufficiently informative reviews
            text = review.get("text") or ""
            word_count = len(str(text).split())

            if word_count >= 20:
                if star >= 4:
                    counts[5] += 1
                elif star <= 2:
                    counts[6] += 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        PROCESSED_DIR / f"{category}_product_disagreement.csv"
    )

    summary = {
        "category": category,
        "total_reviews": total_reviews,
        "unique_products": len(products),
        "products_with_20_reviews": 0,
        "products_with_positive_and_negative": 0,
        "products_with_1_and_5_stars": 0,
        "eligible_for_aspect_analysis": 0,
        "skipped_reviews": skipped_reviews,
    }

    columns = [
        "parent_asin",
        "review_count",
        "mean_rating",
        "rating_variance",
        "rating_std",
        "normalized_entropy",
        "star_1",
        "star_2",
        "star_3",
        "star_4",
        "star_5",
        "positive_long_reviews",
        "negative_long_reviews",
        "eligible_for_aspect_analysis",
    ]

    with open(
        output_path, "w", newline="", encoding="utf-8"
    ) as output:

        writer = csv.writer(output)
        writer.writerow(columns)

        for parent, counts in products.items():
            stars = counts[:5]
            n = sum(stars)

            positive = stars[3] + stars[4]
            negative = stars[0] + stars[1]

            mean, variance, std, entropy = (
                calculate_metrics(stars)
            )

            if n >= 20:
                summary["products_with_20_reviews"] += 1

            if positive > 0 and negative > 0:
                summary[
                    "products_with_positive_and_negative"
                ] += 1

            if stars[0] > 0 and stars[4] > 0:
                summary["products_with_1_and_5_stars"] += 1

            eligible = (
                n >= 20
                and counts[5] >= 3
                and counts[6] >= 3
            )

            if eligible:
                summary["eligible_for_aspect_analysis"] += 1

            writer.writerow([
                parent, n,
                round(mean, 4),
                round(variance, 4),
                round(std, 4),
                round(entropy, 4),
                *stars,
                counts[5],
                counts[6],
                int(eligible),
            ])

    for key, value in summary.items():
        print(f"{key}: {value}", flush=True)

    return summary


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summaries = [
        analyze_category(category)
        for category in CATEGORIES
    ]

    output_path = (
        REPORT_DIR / "phase1_disagreement_summary.csv"
    )

    with open(
        output_path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(summaries[0].keys())
        )
        writer.writeheader()
        writer.writerows(summaries)

    print("\nAnalysis completed successfully!")
    print(f"Summary saved to: {output_path}")


if __name__ == "__main__":
    main()
