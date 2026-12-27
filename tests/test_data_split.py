import pytest

from data_split import (
    load_official_book_splits,
    split_pages,
    split_pages_by_books,
)


def _pages(indices):
    return [{"index": index} for index in indices]


def test_split_is_disjoint_and_covers_all_pages():
    pages = _pages(range(10))

    train, val = split_pages(pages, val_ratio=0.2, seed=42)

    train_ids = {page["index"] for page in train}
    val_ids = {page["index"] for page in val}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(range(10))
    assert len(val_ids) == 2
    assert len(train_ids) == 8


def test_split_is_deterministic_and_order_independent():
    pages = _pages(range(12))

    train_a, val_a = split_pages(pages, val_ratio=0.25, seed=7)
    train_b, val_b = split_pages(list(reversed(pages)), val_ratio=0.25, seed=7)

    assert [p["index"] for p in train_a] == [p["index"] for p in train_b]
    assert [p["index"] for p in val_a] == [p["index"] for p in val_b]
    assert [p["index"] for p in train_a] == sorted(p["index"] for p in train_a)
    assert [p["index"] for p in val_a] == sorted(p["index"] for p in val_a)


def test_split_seed_changes_assignment():
    pages = _pages(range(20))

    _, val_a = split_pages(pages, val_ratio=0.2, seed=1)
    _, val_b = split_pages(pages, val_ratio=0.2, seed=2)

    assert {p["index"] for p in val_a} != {p["index"] for p in val_b}


def test_split_always_keeps_at_least_one_train_and_val_page():
    train, val = split_pages(_pages([0, 1, 2]), val_ratio=0.9, seed=0)

    assert len(train) == 1
    assert len(val) == 2


def test_split_validates_inputs():
    with pytest.raises(ValueError, match="at least 2"):
        split_pages(_pages([0]), val_ratio=0.2)

    with pytest.raises(ValueError, match="val_ratio"):
        split_pages(_pages([0, 1]), val_ratio=0.0)

    with pytest.raises(ValueError, match="val_ratio"):
        split_pages(_pages([0, 1]), val_ratio=1.0)

    with pytest.raises(ValueError, match="unique"):
        split_pages(_pages([0, 0]), val_ratio=0.5)


def _book_pages():
    return [
        {"book": "A", "index": 0},
        {"book": "A", "index": 1},
        {"book": "B", "index": 0},
        {"book": "C", "index": 0},
        {"book": "C", "index": 1},
        {"book": "D", "index": 0},
    ]


def test_split_pages_by_books_selects_train_and_val_and_excludes_test():
    book_splits = {"train": {"A", "B"}, "val": {"C"}, "test": {"D"}}

    train, val = split_pages_by_books(_book_pages(), book_splits)

    assert [(p["book"], p["index"]) for p in train] == [
        ("A", 0),
        ("A", 1),
        ("B", 0),
    ]
    assert [(p["book"], p["index"]) for p in val] == [("C", 0), ("C", 1)]


def test_split_pages_by_books_rejects_unknown_books_when_strict():
    book_splits = {"train": {"A"}, "val": {"C"}, "test": {"D"}}
    pages = _book_pages() + [{"book": "Unknown", "index": 0}]

    with pytest.raises(ValueError, match="Unknown"):
        split_pages_by_books(pages, book_splits, strict=True)

    # Non-strict mode simply ignores pages from unrecognised books.
    train, val = split_pages_by_books(pages, book_splits, strict=False)
    assert {p["book"] for p in train} | {p["book"] for p in val} == {"A", "C"}

    with pytest.raises(ValueError, match="needs a 'book'"):
        split_pages_by_books([{"index": 0}], book_splits)


def test_load_official_book_splits_reads_and_validates_files(tmp_path):
    for name in ("train", "val", "test"):
        (tmp_path / f"books_{name}.txt").write_text(
            f"{name}-book\n\n", encoding="utf-8"
        )

    splits = load_official_book_splits(tmp_path)

    assert splits == {
        "train": {"train-book"},
        "val": {"val-book"},
        "test": {"test-book"},
    }

    with pytest.raises(FileNotFoundError, match="Missing COO split file"):
        load_official_book_splits(tmp_path / "missing")

    (tmp_path / "books_val.txt").write_text("train-book\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        load_official_book_splits(tmp_path)


def test_bundled_official_splits_are_disjoint_and_complete():
    splits = load_official_book_splits()

    assert len(splits["train"]) == 89
    assert len(splits["val"]) == 10
    assert len(splits["test"]) == 10
    assert "RisingGirl" in splits["train"]
    all_books = splits["train"] | splits["val"] | splits["test"]
    assert len(all_books) == 109
