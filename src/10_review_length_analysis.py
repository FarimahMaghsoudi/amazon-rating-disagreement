
import csv
import gzip
import html
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"
FIGURES_DIR = ROOT / "figures"

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]

RATINGS = [1, 2, 3, 4, 5]
MIN_WORDS = 20


def open_reviews(category):
    plain = RAW_DIR / f"{category}.jsonl"
    compressed = RAW_DIR / f"{category}.jsonl.gz"

    if plain.exists():
        return open(plain, "rt", encoding="utf-8")

    if compressed.exists():
        return gzip.open(
            compressed, "rt", encoding="utf-8"
        )

    raise FileNotFoundError(category)



def word_count(value):
    if not isinstance(value, str):
        return 0

    text = html.unescape(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    # Use the same missing-value convention
    # as the data quality audit.
    missing_values = {
        "", "none", "null", "nan", "n/a"
    }

    if text.lower() in missing_values:
        return 0

    return len(text.split())


def percentile_from_counts(counts, percentile):
    total = sum(counts.values())

    if total == 0:
        return 0

    target = math.ceil(percentile * total)
    cumulative = 0

    for length in sorted(counts):
        cumulative += counts[length]

        if cumulative >= target:
            return length

    return 0


def summarize(category, rating, counts):
    total = sum(counts.values())

    if total == 0:
        return None

    at_least_20 = sum(
        count
        for length, count in counts.items()
        if length >= MIN_WORDS
    )

    under_5 = sum(
        count
        for length, count in counts.items()
        if length < 5
    )

    total_words = sum(
        length * count
        for length, count in counts.items()
    )

    return {
        "category": category,
        "rating": rating,
        "total_reviews": total,
        "empty_text": counts[0],
        "under_5_words": under_5,
        "under_20_words": total - at_least_20,
        "at_least_20_words": at_least_20,
        "at_least_20_pct": round(
            100 * at_least_20 / total, 2
        ),
        "mean_words": round(
            total_words / total, 2
        ),
        "median_words": percentile_from_counts(
            counts, 0.5
        ),
        "p90_words": percentile_from_counts(
            counts, 0.9
        ),
    }


def analyze_category(category):
    print(f"\nProcessing {category}...", flush=True)

    frequencies = {
        rating: Counter()
        for rating in RATINGS
    }

    frequencies["ALL"] = Counter()

    with open_reviews(category) as file:
        for line in file:
            if not line.strip():
                continue

            review = json.loads(line)
            rating = review.get("rating")

            if rating not in RATINGS:
                continue

            length = word_count(
                review.get("text")
            )

            frequencies[rating][length] += 1
            frequencies["ALL"][length] += 1

    rows = []

    for rating in ["ALL"] + RATINGS:
        result = summarize(
            category,
            rating,
            frequencies[rating]
        )

        if result is not None:
            rows.append(result)

            print(
                f"Rating={str(rating):>3} | "
                f"Reviews={result['total_reviews']:>9,} | "
                f"Median={result['median_words']:>3} | "
                f">=20 words={result['at_least_20_pct']:>6.2f}%"
            )

    return rows, frequencies["ALL"]


def plot_coverage(rows):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    x = np.arange(5)
    width = 0.25

    for i, category in enumerate(CATEGORIES):
        subset = {
            int(row["rating"]): row
            for row in rows
            if row["category"] == category
            and row["rating"] != "ALL"
        }

        values = [
            subset[r]["at_least_20_pct"]
            for r in RATINGS
        ]

        ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=category.replace("_", " ")
        )

    ax.set_xticks(x)
    ax.set_xticklabels(RATINGS)

    ax.set_xlabel("Star Rating")
    ax.set_ylabel("Reviews with >=20 Words (%)")
    ax.set_title(
        "Review Text Coverage by Star Rating"
    )
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    output = (
        FIGURES_DIR
        / "phase1_review_20word_coverage.png"
    )
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print(f"Saved: {output.name}")


def plot_length_distribution(all_frequencies):
    bins = [
        (0, 4, "0-4"),
        (5, 9, "5-9"),
        (10, 19, "10-19"),
        (20, 49, "20-49"),
        (50, 99, "50-99"),
        (100, None, "100+"),
    ]

    x = np.arange(len(bins))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for i, category in enumerate(CATEGORIES):
        counts = all_frequencies[category]
        total = sum(counts.values())

        percentages = []

        for lower, upper, _ in bins:
            number = sum(
                count
                for length, count in counts.items()
                if length >= lower
                and (upper is None or length <= upper)
            )

            percentages.append(
                100 * number / total
            )

        ax.bar(
            x + (i - 1) * width,
            percentages,
            width,
            label=category.replace("_", " ")
        )

    ax.set_xticks(x)
    ax.set_xticklabels([
        label for _, _, label in bins
    ])

    ax.set_xlabel("Review Length (Words)")
    ax.set_ylabel("Percentage of Reviews")
    ax.set_title(
        "Distribution of Review Text Length"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    output = (
        FIGURES_DIR
        / "phase1_review_length_distribution.png"
    )
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print(f"Saved: {output.name}")


def main():
    REPORT_DIR.mkdir(
        parents=True, exist_ok=True
    )
    FIGURES_DIR.mkdir(
        parents=True, exist_ok=True
    )

    all_rows = []
    all_frequencies = {}

    for category in CATEGORIES:
        rows, frequencies = analyze_category(
            category
        )

        all_rows.extend(rows)
        all_frequencies[category] = frequencies

    output = (
        REPORT_DIR / "phase1_review_length_summary.csv"
    )

    with open(
        output, "w",
        newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(all_rows)

    plot_coverage(all_rows)
    plot_length_distribution(all_frequencies)

    print("\nReview length analysis completed!")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
