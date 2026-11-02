
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]

FIELDS = {
    "reviews": [
        "rating", "title", "text", "images",
        "asin", "parent_asin", "user_id",
        "timestamp", "helpful_vote", "verified_purchase",
    ],
    "metadata": [
        "main_category", "title", "store", "price",
        "features", "description", "images",
        "categories", "parent_asin",
        "average_rating", "rating_number",
    ],
}


def is_missing(value):
    if value is None:
        return True

    if isinstance(value, (list, dict)) and not value:
        return True

    if isinstance(value, str):
        return value.strip().lower() in {
            "", "none", "null", "nan", "n/a"
        }

    return False


def open_jsonl(name):
    plain = RAW / f"{name}.jsonl"
    compressed = RAW / f"{name}.jsonl.gz"

    if plain.exists():
        return open(plain, "rt", encoding="utf-8")

    if compressed.exists():
        return gzip.open(
            compressed, "rt", encoding="utf-8"
        )

    raise FileNotFoundError(name)


def valid_nonnegative_integer(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
        and value == int(value)
    )


def audit(category, source):
    filename = (
        category if source == "reviews"
        else f"meta_{category}"
    )

    counts = Counter()
    missing_fields = Counter()

    # Track duplicate signatures without storing full reviews
    seen = set()

    with open_jsonl(filename) as file:
        for line in file:
            if not line.strip():
                continue

            counts["nonempty_lines"] += 1

            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("Not a JSON object")

            except (json.JSONDecodeError, ValueError):
                counts["malformed_lines"] += 1
                continue

            counts["records"] += 1

            # Missingness for expected fields
            for field in FIELDS[source]:
                if is_missing(item.get(field)):
                    missing_fields[field] += 1

            # Shared image type validation
            images = item.get("images")
            if (
                not is_missing(images)
                and not isinstance(images, list)
            ):
                counts["unexpected_images_type"] += 1

            if source == "reviews":

                rating = item.get("rating")

                if not is_missing(rating):
                    if not (
                        isinstance(rating, (int, float))
                        and not isinstance(rating, bool)
                        and math.isfinite(rating)
                        and rating in (1, 2, 3, 4, 5)
                    ):
                        counts["invalid_rating"] += 1

                timestamp = item.get("timestamp")

                if not is_missing(timestamp):
                    if not (
                        valid_nonnegative_integer(timestamp)
                        and timestamp > 0
                    ):
                        counts["invalid_timestamp"] += 1

                helpful = item.get("helpful_vote")

                if not is_missing(helpful):
                    if not valid_nonnegative_integer(helpful):
                        counts["invalid_helpful_vote"] += 1

                verified = item.get("verified_purchase")

                if not is_missing(verified):
                    if not isinstance(verified, bool):
                        counts["unexpected_verified_type"] += 1

                body = item.get("text")

                if not is_missing(body):
                    if not isinstance(body, str):
                        counts["nonstring_review_text"] += 1
                    else:
                        words = len(body.split())

                        if words < 5:
                            counts["short_text_under_5_words"] += 1

                        if words >= 1000:
                            counts["long_text_1000_plus_words"] += 1

                # Potential duplicate review signature
                identity_fields = (
                    "user_id", "asin",
                    "parent_asin", "timestamp"
                )

                if all(
                    not is_missing(item.get(key))
                    for key in identity_fields
                ):
                    values = [
                        item.get(key)
                        for key in (
                            "user_id", "asin", "parent_asin",
                            "timestamp", "rating",
                            "title", "text"
                        )
                    ]

                    encoded = json.dumps(
                        values, ensure_ascii=False
                    ).encode("utf-8")

                    signature = hashlib.blake2b(
                        encoded, digest_size=12
                    ).digest()

                    if signature in seen:
                        counts["potential_duplicate_reviews"] += 1
                    else:
                        seen.add(signature)

            else:
                # Metadata checks
                parent = item.get("parent_asin")

                if not is_missing(parent):
                    if parent in seen:
                        counts["repeated_parent_asin"] += 1
                    else:
                        seen.add(parent)

                price = item.get("price")

                if not is_missing(price):
                    try:
                        value = float(
                            str(price)
                            .replace("$", "")
                            .replace(",", "")
                        )

                        if not math.isfinite(value) or value < 0:
                            counts["invalid_price"] += 1

                    except ValueError:
                        counts["unparseable_price"] += 1

                average = item.get("average_rating")

                if not is_missing(average):
                    if not (
                        isinstance(average, (int, float))
                        and not isinstance(average, bool)
                        and math.isfinite(average)
                        and 1 <= average <= 5
                    ):
                        counts["invalid_average_rating"] += 1

                number = item.get("rating_number")

                if not is_missing(number):
                    if not valid_nonnegative_integer(number):
                        counts["invalid_rating_number"] += 1

    summary = dict(counts)
    summary["category"] = category
    summary["source"] = source

    missingness = []

    for field in FIELDS[source]:
        total = counts["records"]
        missing_count = missing_fields[field]

        missingness.append({
            "category": category,
            "source": source,
            "field": field,
            "missing_count": missing_count,
            "missing_pct": round(
                100 * missing_count / total, 2
            ) if total else 0.0,
        })

    return summary, missingness


def main():
    REPORTS.mkdir(
        parents=True, exist_ok=True
    )

    summaries = []
    missingness = []

    for category in CATEGORIES:
        for source in ("reviews", "metadata"):

            print(
                f"\nAuditing {category} / {source}...",
                flush=True
            )

            summary, rows = audit(category, source)

            summaries.append(summary)
            missingness.extend(rows)

            print(
                f"Records: {summary['records']:,}",
                flush=True
            )

            print(
                f"Malformed: "
                f"{summary.get('malformed_lines', 0):,}",
                flush=True
            )

    columns = [
        "category", "source", "records",
        "nonempty_lines", "malformed_lines",
        "invalid_rating", "invalid_timestamp",
        "invalid_helpful_vote",
        "unexpected_verified_type",
        "unexpected_images_type",
        "nonstring_review_text",
        "short_text_under_5_words",
        "long_text_1000_plus_words",
        "potential_duplicate_reviews",
        "repeated_parent_asin",
        "invalid_price", "unparseable_price",
        "invalid_average_rating",
        "invalid_rating_number",
    ]

    summary_path = (
        REPORTS / "phase1_quality_summary.csv"
    )

    with open(
        summary_path, "w",
        newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=columns
        )
        writer.writeheader()

        for summary in summaries:
            writer.writerow({
                field: summary.get(field, 0)
                for field in columns
            })

    missing_path = (
        REPORTS / "phase1_missingness.csv"
    )

    with open(
        missing_path, "w",
        newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category", "source", "field",
                "missing_count", "missing_pct"
            ]
        )
        writer.writeheader()
        writer.writerows(missingness)

    print("\nQuality audit completed successfully!")
    print(f"Saved: {summary_path}")
    print(f"Saved: {missing_path}")


if __name__ == "__main__":
    main()
