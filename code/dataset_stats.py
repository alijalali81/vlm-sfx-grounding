"""Validate and summarise single- or multi-book COO datasets.

Usage:
    python code/dataset_stats.py --data-root /path/to/Manga109s_released_2023_12_07
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_sources import load_pages_from_root
from data_split import SPLIT_NAMES, load_official_book_splits

__all__ = ["collect_dataset_stats", "format_stats", "main"]

DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


def _split_counts(pages):
    return {
        "books": len({page["book"] for page in pages}),
        "pages": len(pages),
        "annotated_pages": sum(1 for page in pages if page["boxes"]),
        "empty_pages": sum(1 for page in pages if not page["boxes"]),
        "polygons": sum(len(page["boxes"]) for page in pages),
    }


def collect_dataset_stats(pages, book_splits=None):
    """Return a JSON-serialisable summary of page records."""
    books = sorted({page.get("book") for page in pages})
    total_polygons = 0
    annotated_pages = 0
    malformed_polygons = 0
    missing_images = 0

    for page in pages:
        boxes = page["boxes"]
        if boxes:
            annotated_pages += 1
        total_polygons += len(boxes)
        malformed_polygons += sum(
            1 for box in boxes if len(box["polygon"]) < 3
        )
        image_path = page.get("image_path")
        if not image_path or not Path(image_path).exists():
            missing_images += 1

    stats = {
        "books": len(books),
        "pages": len(pages),
        "annotated_pages": annotated_pages,
        "empty_pages": len(pages) - annotated_pages,
        "polygons": total_polygons,
        "malformed_polygons": malformed_polygons,
        "missing_images": missing_images,
        "instances_per_annotated_page": (
            round(total_polygons / annotated_pages, 3)
            if annotated_pages
            else 0.0
        ),
    }

    if book_splits is not None:
        split_stats = {}
        known_books = set()
        for name in SPLIT_NAMES:
            split_books = set(book_splits[name])
            known_books |= split_books
            split_pages = [
                page for page in pages if page.get("book") in split_books
            ]
            split_stats[name] = _split_counts(split_pages)

        unassigned_pages = [
            page for page in pages if page.get("book") not in known_books
        ]
        split_stats["unassigned"] = {
            **_split_counts(unassigned_pages),
            "books": sorted(
                {page.get("book") for page in unassigned_pages}
            ),
        }
        stats["splits"] = split_stats

    return stats


def format_stats(stats):
    lines = [
        f"books: {stats['books']}",
        f"pages: {stats['pages']} "
        f"(annotated: {stats['annotated_pages']}, "
        f"empty: {stats['empty_pages']})",
        f"polygons: {stats['polygons']} "
        f"(mean per annotated page: {stats['instances_per_annotated_page']})",
        f"malformed polygons: {stats['malformed_polygons']}",
        f"missing images: {stats['missing_images']}",
    ]
    for name, split in stats.get("splits", {}).items():
        if name == "unassigned":
            books = split["books"]
            lines.append(
                f"unassigned: {split['pages']} pages, {split['polygons']} "
                f"polygons" + (f", books: {books}" if books else "")
            )
            continue
        lines.append(
            f"{name}: {split['books']} books, {split['pages']} pages "
            f"({split['annotated_pages']} annotated), "
            f"{split['polygons']} polygons"
        )
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=(
            "Dataset root containing annotations/ (or annotations_COO/) and "
            "images/<book>/."
        ),
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=None,
        help="Directory with books_{train,val,test}.txt (default: bundled COO lists).",
    )
    parser.add_argument(
        "--no-splits",
        action="store_true",
        help="Skip the official split summary.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the stats as JSON instead of a human-readable summary.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 if images are missing or polygons malformed.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        pages, _ = load_pages_from_root(args.data_root)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc))

    book_splits = None
    if not args.no_splits:
        try:
            book_splits = load_official_book_splits(args.split_dir)
        except FileNotFoundError as exc:
            print(f"Warning: {exc}; split summary skipped.")

    stats = collect_dataset_stats(pages, book_splits=book_splits)
    if args.json:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    else:
        print(format_stats(stats))

    if args.strict and (stats["missing_images"] or stats["malformed_polygons"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
