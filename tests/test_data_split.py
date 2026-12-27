import pytest

from data_split import split_pages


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
