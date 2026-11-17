
"""Check Amazon Reviews'23 inputs before Phase 2 preprocessing."""

import argparse
import gzip
import json
from pathlib import Path

CATEGORIES = [
    "All_Beauty",
    "Health_and_Personal_Care",
    "Appliances",
]


def find_file(raw_dir, basename):
    for extension in (".jsonl", ".jsonl.gz"):
        path = raw_dir / f"{basename}{extension}"

        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Missing: {basename}.jsonl "
        f"(or .jsonl.gz) in {raw_dir}"
    )


def check_file(path, kind, sample_rows):
    if kind == "reviews":
        required = ("parent_asin", "rating")
        optional = ("text", "timestamp", "asin")
    else:
        required = ("parent_asin",)
        optional = ("title", "price", "images")

    result = {
        "file": path.name,
        "type": kind,
        "file_size_bytes": path.stat().st_size,
        "rows_checked": 0,
        "missing_required": {
            key: 0 for key in required
        },
        "missing_optional": {
            key: 0 for key in optional
        },
        "invalid_rating_count": 0,
        "sample_only": True,
    }

    opener = gzip.open if path.suffix == ".gz" else open

    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if result["rows_checked"] >= sample_rows:
                break

            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON: {path.name}, "
                    f"line {line_number}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object: {path.name}, "
                    f"line {line_number}"
                )

            result["rows_checked"] += 1

            for key in required:
                value = record.get(key)
                if value is None or value == "":
                    result["missing_required"][key] += 1

            for key in optional:
                value = record.get(key)
                if value is None or value == "":
                    result["missing_optional"][key] += 1

            if kind == "reviews":
                try:
                    rating = float(record.get("rating"))
                    if (
                        not rating.is_integer()
                        or not 1 <= rating <= 5
                    ):
                        result["invalid_rating_count"] += 1
                except (TypeError, ValueError):
                    result["invalid_rating_count"] += 1

    if result["rows_checked"] == 0:
        raise ValueError(
            f"No reviewable JSON rows found in {path}"
        )

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Check inputs for Phase 2"
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports/phase2/input_preflight.json"),
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=1000,
    )
    args = parser.parse_args()

    if args.sample_rows <= 0:
        parser.error(
            "--sample-rows must be a positive integer"
        )

    report = {
        "purpose": "phase2_input_preflight",
        "sample_rows_per_file": args.sample_rows,
        "warning": (
            "First N nonempty rows only; "
            "NOT a random or full-dataset quality audit."
        ),
        "files": [],
        "status": "ok",
    }

    for category in CATEGORIES:
        pairs = (
            (category, "reviews"),
            (f"meta_{category}", "metadata"),
        )

        for basename, kind in pairs:
            path = find_file(args.raw_dir, basename)
            info = check_file(
                path, kind, args.sample_rows
            )

            report["files"].append(info)

            if (
                any(info["missing_required"].values())
                or info["invalid_rating_count"]
            ):
                report["status"] = "warning"

            print(
                f"{info['file']}: "
                f"checked {info['rows_checked']} rows"
            )

    args.out.parent.mkdir(
        parents=True, exist_ok=True
    )
    args.out.write_text(
        json.dumps(
            report, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )

    print(
        f"Status: {report['status']} "
        f"| Report: {args.out}"
    )

    if report["status"] != "ok":
        print(
            "Review warning counts before sampling."
        )


if __name__ == "__main__":
    main()
