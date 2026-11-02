
import json
import gzip
from pathlib import Path

# مسیر پوشه اصلی دیتاست‌ها
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# سه دسته انتخاب‌شده
CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]


def read_first_record(file_path):
    """خواندن اولین رکورد از فایل JSONL، بدون بارگذاری کل دیتاست."""

    opener = gzip.open if file_path.suffix == ".gz" else open

    with opener(file_path, "rt", encoding="utf-8") as file:
        first_line = file.readline()
        return json.loads(first_line)


def inspect_file(category, is_metadata=False):

    prefix = "meta_" if is_metadata else ""
    name = f"{prefix}{category}"

    # پشتیبانی از فایل فشرده و غیرفشرده
    candidates = [
        DATA_DIR / f"{name}.jsonl",
        DATA_DIR / f"{name}.jsonl.gz",
    ]

    file_path = next((p for p in candidates if p.exists()), None)

    if file_path is None:
        print(f"File not found: {name}")
        return

    record = read_first_record(file_path)

    print(f"\nFile: {file_path.name}")
    print(f"Columns: {list(record.keys())}")

    if is_metadata:
        print(f"Product: {record.get('title')}")
    else:
        print(f"Rating: {record.get('rating')}")
        print(f"Review text: {str(record.get('text', ''))[:120]}...")

    print(f"Parent ASIN: {record.get('parent_asin')}")


for category in CATEGORIES:
    print("\n" + "=" * 60)
    print(f"CATEGORY: {category}")
    print("=" * 60)

    inspect_file(category, is_metadata=False)
    inspect_file(category, is_metadata=True)

print("\nInspection completed!")
