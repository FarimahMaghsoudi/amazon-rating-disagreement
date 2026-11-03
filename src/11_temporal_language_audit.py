
import csv
import gzip
import json
import math
import random
import re
import unicodedata

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
REPORTS = ROOT / "reports"

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]

SEED = 42
LANGUAGE_SAMPLE_SIZE = 1000
MIN_LANGUAGE_WORDS = 20

DetectorFactory.seed = SEED

CONTROL_PATTERN = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)


def open_reviews(category):
    plain = RAW / f"{category}.jsonl"
    compressed = RAW / f"{category}.jsonl.gz"

    if plain.exists():
        return open(plain, "rt", encoding="utf-8")

    if compressed.exists():
        return gzip.open(
            compressed, "rt", encoding="utf-8"
        )

    raise FileNotFoundError(category)


def clean_text(value):
    if not isinstance(value, str):
        return ""

    text = value.strip()

    if text.lower() in {
        "none", "null", "nan", "n/a"
    }:
        return ""

    return text


def parse_timestamp(value):
    if isinstance(value, bool):
        return None

    try:
        timestamp = float(value)

        if not math.isfinite(timestamp):
            return None

        # Amazon Reviews'23 normally uses milliseconds.
        if abs(timestamp) >= 1e11:
            timestamp /= 1000

        return datetime.fromtimestamp(
            timestamp, tz=timezone.utc
        )

    except (
        TypeError, ValueError,
        OverflowError, OSError
    ):
        return None


def contains_non_latin_letters(text):
    for char in text:
        if ord(char) <= 127:
            continue

        category = unicodedata.category(char)

        if category.startswith("L"):
            name = unicodedata.name(char, "")

            if not name.startswith("LATIN"):
                return True

    return False


def write_csv(path, rows, columns):
    with open(
        path, "w",
        newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(rows)


def pct(number, total):
    return round(
        100 * number / total, 2
    ) if total else 0.0


def analyze_category(category, seed):
    rng = random.Random(seed)

    counts = Counter()
    years = Counter()

    sample = []
    eligible_seen = 0

    first_date = None
    last_date = None

    print(f"\nProcessing {category}...", flush=True)

    with open_reviews(category) as file:
        for line in file:
            if not line.strip():
                continue

            review = json.loads(line)
            counts["total_reviews"] += 1

            # ---- Timestamp audit ----
            date = parse_timestamp(
                review.get("timestamp")
            )

            if date is None:
                counts["invalid_timestamp"] += 1
            else:
                years[date.year] += 1

                if first_date is None or date < first_date:
                    first_date = date

                if last_date is None or date > last_date:
                    last_date = date

            # ---- Character audit ----
            text = clean_text(
                review.get("text")
            )

            if not text:
                counts["empty_text"] += 1
                continue

            if not text.isascii():
                counts["non_ascii_text"] += 1

                if contains_non_latin_letters(text):
                    counts["non_latin_letters"] += 1

            if CONTROL_PATTERN.search(text):
                counts["control_characters"] += 1

            # ---- Language sample ----
            if len(text.split()) < MIN_LANGUAGE_WORDS:
                continue

            eligible_seen += 1

            if len(sample) < LANGUAGE_SAMPLE_SIZE:
                sample.append(text)
            else:
                index = rng.randrange(eligible_seen)

                if index < LANGUAGE_SAMPLE_SIZE:
                    sample[index] = text

    languages = Counter()

    print(
        f"Detecting languages in "
        f"{len(sample):,} sampled reviews...",
        flush=True
    )

    for text in sample:
        try:
            language = detect(text)
        except LangDetectException:
            language = "undetermined"

        languages[language] += 1

    total = counts["total_reviews"]

    summary = {
        "category": category,
        "total_reviews": total,
        "first_review_utc": (
            first_date.date().isoformat()
            if first_date else ""
        ),
        "last_review_utc": (
            last_date.date().isoformat()
            if last_date else ""
        ),
        "invalid_timestamp":
            counts["invalid_timestamp"],
        "non_ascii_reviews":
            counts["non_ascii_text"],
        "non_ascii_pct":
            pct(counts["non_ascii_text"], total),
        "non_latin_reviews":
            counts["non_latin_letters"],
        "non_latin_pct":
            pct(counts["non_latin_letters"], total),
        "control_character_reviews":
            counts["control_characters"],
        "empty_text": counts["empty_text"],
        "language_sample_size": len(sample),
    }

    year_rows = [
        {
            "category": category,
            "year": year,
            "reviews": count,
        }
        for year, count in sorted(years.items())
    ]

    language_rows = [
        {
            "category": category,
            "language": language,
            "sampled_reviews": count,
            "sample_pct": pct(count, len(sample)),
        }
        for language, count in languages.most_common()
    ]

    print(
        f"Date range: "
        f"{summary['first_review_utc']} to "
        f"{summary['last_review_utc']}"
    )

    print(
        f"Non-ASCII text: "
        f"{summary['non_ascii_pct']:.2f}%"
    )

    print(
        f"Non-Latin letters: "
        f"{summary['non_latin_pct']:.2f}%"
    )

    print(
        f"Detected languages: "
        f"{languages.most_common(5)}"
    )

    return summary, year_rows, language_rows


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)

    summaries = []
    all_years = []
    all_languages = []

    for i, category in enumerate(CATEGORIES):
        summary, years, languages = analyze_category(
            category, SEED + i
        )

        summaries.append(summary)
        all_years.extend(years)
        all_languages.extend(languages)

    write_csv(
        REPORTS / "phase1_temporal_text_audit.csv",
        summaries,
        list(summaries[0].keys())
    )

    write_csv(
        REPORTS / "phase1_review_years.csv",
        all_years,
        ["category", "year", "reviews"]
    )

    write_csv(
        REPORTS / "phase1_language_sample.csv",
        all_languages,
        [
            "category", "language",
            "sampled_reviews", "sample_pct"
        ]
    )

    print("\nTemporal and language audit completed!")


if __name__ == "__main__":
    main()
