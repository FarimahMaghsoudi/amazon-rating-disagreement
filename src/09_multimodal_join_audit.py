
import csv
import gzip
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


def open_jsonl(name):
    path = RAW / f"{name}.jsonl"
    gz_path = RAW / f"{name}.jsonl.gz"

    if path.exists():
        return open(path, "rt", encoding="utf-8")

    if gz_path.exists():
        return gzip.open(gz_path, "rt", encoding="utf-8")

    raise FileNotFoundError(name)


def has_content(value):
    if value is None:
        return False

    if isinstance(value, str):
        return bool(value.strip())

    if isinstance(value, (list, dict)):
        return bool(value)

    return True


def has_image_url(images):
    if not isinstance(images, list):
        return False

    for image in images:
        if isinstance(image, str):
            if image.startswith(("http://", "https://")):
                return True

        elif isinstance(image, dict):
            for key in ("hi_res", "large", "thumb"):
                url = image.get(key)

                if isinstance(url, str):
                    if url.startswith(
                        ("http://", "https://")
                    ):
                        return True

    return False


def has_valid_price(value):
    if value is None or isinstance(value, bool):
        return False

    try:
        number = float(
            str(value)
            .replace("$", "")
            .replace(",", "")
            .strip()
        )

        return math.isfinite(number) and number >= 0

    except (ValueError, TypeError):
        return False


def load_metadata(category):
    products = {}

    with open_jsonl(f"meta_{category}") as file:
        for line in file:
            if not line.strip():
                continue

            item = json.loads(line)
            parent = item.get("parent_asin")

            if not parent:
                continue

            products[parent] = {
                "image": has_image_url(
                    item.get("images")
                ),
                "price": has_valid_price(
                    item.get("price")
                ),
                "description": has_content(
                    item.get("description")
                ),
                "features": has_content(
                    item.get("features")
                ),
                "title": has_content(
                    item.get("title")
                ),
            }

    return products


def percentage(number, total):
    return round(
        100 * number / total, 2
    ) if total else 0.0


def audit_category(category):
    print(f"\nProcessing {category}...", flush=True)

    metadata = load_metadata(category)
    counts = Counter()

    review_products = set()
    matched_products = set()

    with open_jsonl(category) as file:
        for line in file:
            if not line.strip():
                continue

            review = json.loads(line)
            counts["total_reviews"] += 1

            parent = review.get("parent_asin")

            if parent:
                review_products.add(parent)

            text = review.get("text")
            has_text = (
                isinstance(text, str)
                and bool(text.strip())
            )

            if has_text:
                counts["reviews_with_text"] += 1

            if has_content(review.get("images")):
                counts["reviews_with_own_images"] += 1

            info = metadata.get(parent)

            if info is None:
                continue

            counts["matched_reviews"] += 1
            matched_products.add(parent)

            if info["image"]:
                counts["reviews_with_product_image"] += 1

                if has_text:
                    counts["reviews_with_text_image"] += 1

                    if info["price"]:
                        counts[
                            "reviews_with_text_image_price"
                        ] += 1

            if info["description"] and has_text:
                counts["reviews_with_text_description"] += 1

            if info["features"] and has_text:
                counts["reviews_with_text_features"] += 1

    # Product-level coverage, not review-weighted
    matched_with_image = sum(
        metadata[pid]["image"]
        for pid in matched_products
    )

    matched_with_price = sum(
        metadata[pid]["price"]
        for pid in matched_products
    )

    matched_with_description = sum(
        metadata[pid]["description"]
        for pid in matched_products
    )

    matched_with_features = sum(
        metadata[pid]["features"]
        for pid in matched_products
    )

    n = counts["total_reviews"]
    np = len(review_products)
    nm = len(matched_products)

    result = {
        "category": category,
        "total_reviews": n,
        "review_products": np,
        "metadata_products": len(metadata),

        "matched_reviews": counts["matched_reviews"],
        "matched_reviews_pct": percentage(
            counts["matched_reviews"], n
        ),

        "matched_products": nm,
        "matched_products_pct": percentage(nm, np),

        "reviews_with_text": counts["reviews_with_text"],
        "reviews_with_text_pct": percentage(
            counts["reviews_with_text"], n
        ),

        "reviews_with_own_images":
            counts["reviews_with_own_images"],
        "reviews_with_own_images_pct": percentage(
            counts["reviews_with_own_images"], n
        ),

        "reviews_with_product_image":
            counts["reviews_with_product_image"],
        "reviews_with_product_image_pct": percentage(
            counts["reviews_with_product_image"], n
        ),

        "reviews_with_text_image":
            counts["reviews_with_text_image"],
        "reviews_with_text_image_pct": percentage(
            counts["reviews_with_text_image"], n
        ),

        "reviews_with_text_image_price":
            counts["reviews_with_text_image_price"],
        "reviews_with_text_image_price_pct": percentage(
            counts["reviews_with_text_image_price"], n
        ),

        "reviews_with_text_description":
            counts["reviews_with_text_description"],
        "reviews_with_text_description_pct": percentage(
            counts["reviews_with_text_description"], n
        ),

        "reviews_with_text_features":
            counts["reviews_with_text_features"],
        "reviews_with_text_features_pct": percentage(
            counts["reviews_with_text_features"], n
        ),

        "matched_products_with_image":
            matched_with_image,
        "matched_products_with_image_pct":
            percentage(matched_with_image, nm),

        "matched_products_with_price":
            matched_with_price,
        "matched_products_with_price_pct":
            percentage(matched_with_price, nm),

        "matched_products_with_description":
            matched_with_description,
        "matched_products_with_description_pct":
            percentage(matched_with_description, nm),

        "matched_products_with_features":
            matched_with_features,
        "matched_products_with_features_pct":
            percentage(matched_with_features, nm),
    }

    print(f"Reviews: {n:,}")
    print(
        f"Matched reviews: "
        f"{result['matched_reviews_pct']:.2f}%"
    )
    print(
        f"Matched products: "
        f"{result['matched_products_pct']:.2f}%"
    )
    print(
        f"Text + product image URL: "
        f"{result['reviews_with_text_image_pct']:.2f}%"
    )
    print(
        f"Text + image URL + price: "
        f"{result['reviews_with_text_image_price_pct']:.2f}%"
    )

    return result


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)

    results = [
        audit_category(category)
        for category in CATEGORIES
    ]

    output = (
        REPORTS / "phase1_multimodal_coverage.csv"
    )

    with open(
        output, "w",
        newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nMultimodal coverage audit completed!")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
