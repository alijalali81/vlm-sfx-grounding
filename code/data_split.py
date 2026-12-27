"""Deterministic train/validation splits (book-disjoint or page-level)."""

from __future__ import annotations

import random
from pathlib import Path

__all__ = [
    "DEFAULT_SPLIT_DIR",
    "load_official_book_splits",
    "split_pages",
    "split_pages_by_books",
]

DEFAULT_SPLIT_DIR = Path(__file__).resolve().parents[1] / "splits" / "coo"
SPLIT_NAMES = ("train", "val", "test")


def _page_key(page):
    return (page.get("book"), page["index"])


def split_pages(pages, val_ratio: float = 0.2, seed: int = 42):
    """Split pages into disjoint train and validation sets.

    The split is deterministic for a given ``seed`` and independent of the
    input ordering (pages are sorted by ``(book, index)`` before shuffling).
    Pages themselves are never broken across splits.

    Args:
        pages: sequence of page dictionaries with an integer ``"index"`` and
            optional ``"book"``.
        val_ratio: fraction of pages assigned to validation. Must be strictly
            between 0 and 1.
        seed: RNG seed.

    Returns:
        ``(train_pages, val_pages)`` as new lists sorted by page key.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio!r}")

    ordered = sorted(pages, key=_page_key)
    if len(ordered) < 2:
        raise ValueError(
            "Need at least 2 annotated pages to create a train/validation "
            f"split, found {len(ordered)}."
        )

    keys = [_page_key(page) for page in ordered]
    if len(set(keys)) != len(keys):
        raise ValueError("Page (book, index) keys must be unique to build a split.")

    positions = list(range(len(ordered)))
    random.Random(seed).shuffle(positions)

    num_val = int(round(len(ordered) * val_ratio))
    num_val = min(max(num_val, 1), len(ordered) - 1)
    val_positions = set(positions[:num_val])

    train_pages = [
        page for pos, page in enumerate(ordered) if pos not in val_positions
    ]
    val_pages = [
        page for pos, page in enumerate(ordered) if pos in val_positions
    ]
    return train_pages, val_pages


def load_official_book_splits(split_dir=None):
    """Load official COO book-disjoint split lists.

    Returns a dict ``{"train": set[str], "val": set[str], "test": set[str]}``.
    Defaults to the bundled lists in ``splits/coo/``.
    """
    directory = Path(split_dir) if split_dir is not None else DEFAULT_SPLIT_DIR
    splits = {}
    for name in SPLIT_NAMES:
        path = directory / f"books_{name}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing COO split file: {path}")
        splits[name] = {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    overlaps = (
        (splits["train"] & splits["val"])
        | (splits["train"] & splits["test"])
        | (splits["val"] & splits["test"])
    )
    if overlaps:
        raise ValueError(
            f"Official split lists overlap: {sorted(overlaps)[:5]}"
        )
    return splits


def split_pages_by_books(pages, book_splits, strict: bool = True):
    """Select train and validation pages using official book splits.

    Test books are intentionally excluded from both returned sets.  With
    ``strict=True`` any page whose book is absent from all official splits
    raises ``ValueError``.
    """
    train_books = set(book_splits["train"])
    val_books = set(book_splits["val"])
    known_books = train_books | val_books | set(book_splits.get("test", ()))

    page_books = set()
    for page in pages:
        book = page.get("book")
        if not book:
            raise ValueError("Every page needs a 'book' to use book-disjoint splits.")
        page_books.add(book)

    unknown = page_books - known_books
    if strict and unknown:
        raise ValueError(
            "Books not present in the official COO split lists: "
            f"{sorted(unknown)[:10]}"
        )

    train_pages = [page for page in pages if page["book"] in train_books]
    val_pages = [page for page in pages if page["book"] in val_books]
    return train_pages, val_pages
