
import csv
import gzip
import html
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"

CATEGORY = "Health_and_Personal_Care"
MIN_WORDS = 20

# Products selected in Step 13
PRODUCTS = {
    "B001DYM622": {
        "name": "Tobacco Pouch",
        "aspects": {
            "Closure and seal":
                r"\b(?:zipper|zip|seal|airtight|closure)\b",
            "Size and capacity":
                r"\b(?:size|small|large|fit|fits|room)\b",
            "Material and quality":
                r"\b(?:leather|vinyl|material|quality|flimsy|stitching)\b",
            "Storage and convenience":
                r"\b(?:storage|pocket|carry|convenient|portable)\b",
            "Moisture protection":
                r"\b(?:moisture|moist|humidifier|dry|dried)\b",
            "Price and value":
                r"\b(?:price|value|cost|money|worth|expensive)\b",
        },
    },
    "B0084UBZW0": {
        "name": "Panasonic Battery",
        "aspects": {
            "Battery life":
                r"\b(?:last|lasts|lasted|lasting|longevity|"
                r"life|dead|died|dies|drain|drained)\b",
            "Performance":
                r"\b(?:work|works|worked|working|"
                r"performance|power|voltage)\b",
            "Price and value":
                r"\b(?:price|value|cost|money|worth|"
                r"cheap|expensive)\b",
            "Compatibility":
                r"\b(?:compatible|compatibility|fit|fits|"
                r"replacement|replace)\b",
            "Authenticity and age":
                r"\b(?:fake|counterfeit|expired|"
                r"expiration|old stock|date code)\b",
            "Shipping and packaging":
                r"\b(?:shipping|delivery|arrived|"
                r"packaging|package|seller)\b",
        },
    },
}

# Compile regex patterns once
for product in PRODUCTS.values():
    product["patterns"] = {
        aspect: re.compile(pattern, re.IGNORECASE)
        for aspect, pattern in product["aspects"].items()
    }


def open_reviews():
    plain = RAW_DIR / f"{CATEGORY}.jsonl"
    compressed = RAW_DIR / f"{CATEGORY}.jsonl.gz"

    if plain.exists():
        return open(plain, "rt", encoding="utf-8")

    if compressed.exists():
        return gzip.open(compressed, "rt", encoding="utf-8")

    raise FileNotFoundError(CATEGORY)


def clean_text(value):
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main():
    totals = {
        pid: Counter()
        for pid in PRODUCTS
    }

    mentions = {
        pid: {
            group: Counter()
            for group in ("positive", "negative")
        }
        for pid in PRODUCTS
    }

    with open_reviews() as file:
        for line in file:
            if not line.strip():
                continue

            review = json.loads(line)
            pid = review.get("parent_asin")

            if pid not in PRODUCTS:
                continue

            rating = review.get("rating")

            if rating in (4, 5):
                group = "positive"
            elif rating in (1, 2):
                group = "negative"
            else:
                continue

            totals[pid][f"{group}_all"] += 1

            text = clean_text(
                f"{review.get('title') or ''} "
                f"{review.get('text') or ''}"
            )

            if len(text.split()) < MIN_WORDS:
                continue

            totals[pid][group] += 1

            # Count each aspect at most once per review
            for aspect, pattern in PRODUCTS[pid]["patterns"].items():
                if pattern.search(text):
                    mentions[pid][group][aspect] += 1

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORT_DIR / "phase1_aspect_exploration.csv"

    rows = []

    for pid, product in PRODUCTS.items():
        pos_n = totals[pid]["positive"]
        neg_n = totals[pid]["negative"]

        print("\n" + "=" * 65)
        print(product["name"])
        print(f"Parent ASIN: {pid}")
        print(
            f"Positive reviews: {pos_n} / "
            f"{totals[pid]['positive_all']}"
        )
        print(
            f"Negative reviews: {neg_n} / "
            f"{totals[pid]['negative_all']}"
        )

        print("\nAspect mention rates:")
        print("-" * 65)

        for aspect in product["patterns"]:
            pos_count = mentions[pid]["positive"][aspect]
            neg_count = mentions[pid]["negative"][aspect]

            pos_pct = 100 * pos_count / pos_n if pos_n else 0
            neg_pct = 100 * neg_count / neg_n if neg_n else 0

            rows.append({
                "parent_asin": pid,
                "product": product["name"],
                "aspect": aspect,
                "positive_reviews": pos_n,
                "negative_reviews": neg_n,
                "positive_mentions": pos_count,
                "negative_mentions": neg_count,
                "positive_pct": round(pos_pct, 2),
                "negative_pct": round(neg_pct, 2),
                "difference_pp": round(neg_pct - pos_pct, 2),
            })

            print(
                f"{aspect}: "
                f"Positive={pos_pct:.1f}% | "
                f"Negative={neg_pct:.1f}%"
            )

    with open(output, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nAspect exploration completed!")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
