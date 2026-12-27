"""Deterministic page-level train/validation splits."""

from __future__ import annotations

import random

__all__ = ["split_pages"]


def split_pages(pages, val_ratio: float = 0.2, seed: int = 42):
    """Split pages into disjoint train and validation sets.

    The split is deterministic for a given ``seed`` and independent of the
    input ordering (pages are sorted by ``index`` before shuffling).  Pages
    themselves are never broken across splits, which keeps annotations from
    the same page out of both training and validation.

    Args:
        pages: sequence of page dictionaries with an integer ``"index"``.
        val_ratio: fraction of pages assigned to validation. Must be strictly
            between 0 and 1.
        seed: RNG seed.

    Returns:
        ``(train_pages, val_pages)`` as new lists sorted by page index.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio!r}")

    ordered = sorted(pages, key=lambda page: page["index"])
    if len(ordered) < 2:
        raise ValueError(
            "Need at least 2 annotated pages to create a train/validation "
            f"split, found {len(ordered)}."
        )

    indices = [page["index"] for page in ordered]
    if len(set(indices)) != len(indices):
        raise ValueError("Page indices must be unique to build a page split.")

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
