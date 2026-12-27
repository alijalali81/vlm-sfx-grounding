"""Discovery and loading helpers for single- and multi-book COO datasets."""

from __future__ import annotations

from pathlib import Path

from annotations import parse_annotation

__all__ = ["ANNOTATION_DIR_NAMES", "load_pages_from_root", "resolve_dataset_layout"]

ANNOTATION_DIR_NAMES = ("annotations_COO", "annotations")


def resolve_dataset_layout(data_root) -> tuple[Path, Path]:
    """Locate the annotations directory and images root under ``data_root``.

    Supports both the repo layout (``annotations/``) and the Manga109s /
    Manga109 release layout (``annotations_COO/``), with images under
    ``images/<book>/{index:03d}.jpg``.
    """
    root = Path(data_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Data root does not exist: {root}")

    annotations_dir = next(
        (root / name for name in ANNOTATION_DIR_NAMES if (root / name).is_dir()),
        None,
    )
    if annotations_dir is None:
        raise ValueError(
            f"Could not find an annotations directory under {root}. Expected "
            f"one of: {', '.join(ANNOTATION_DIR_NAMES)}."
        )

    images_root = root / "images"
    if not images_root.is_dir():
        raise ValueError(f"Could not find images directory: {images_root}")

    return annotations_dir, images_root


def load_pages_from_root(data_root, books=None):
    """Load all page records from multi-book XML annotations.

    Each page receives a canonical ``"book"`` (the XML filename stem, matching
    the image directory name) and an ``"image_path"`` pointing at
    ``images/<book>/{index:03d}.jpg``.  Empty pages are preserved here and
    filtered later by the dataset if desired.

    Returns:
        ``(pages, images_root)``.
    """
    annotations_dir, images_root = resolve_dataset_layout(data_root)
    xml_files = sorted(annotations_dir.glob("*.xml"))
    if books is not None:
        wanted = set(books)
        xml_files = [path for path in xml_files if path.stem in wanted]

    pages = []
    for xml_path in xml_files:
        book = xml_path.stem
        for page in parse_annotation(xml_path):
            record = dict(page)
            record["book"] = book
            record["image_path"] = str(
                images_root / book / f"{page['index']:03d}.jpg"
            )
            pages.append(record)

    pages.sort(key=lambda page: (page["book"], page["index"]))
    return pages, images_root
