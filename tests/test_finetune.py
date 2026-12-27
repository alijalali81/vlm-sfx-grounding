from pathlib import Path

import pytest
from PIL import Image

from finetune import _ensure_input_embeddings_api, build_dataloaders


def _write_dataset(root: Path, page_indices, with_images=True):
    annotations = root / "annotations"
    images = root / "images" / "RisingGirl"
    annotations.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)

    pages_xml = []
    for index in page_indices:
        pages_xml.append(
            f'<page index="{index}" width="200" height="100">'
            f'<onomatopoeia id="id-{index}" x0="10" y0="20" x1="50" y1="20" '
            f'x2="50" y2="60" x3="10" y3="60">ドン</onomatopoeia>'
            f"</page>"
        )
        if with_images:
            Image.new("RGB", (200, 100), color=(255, 255, 255)).save(
                images / f"{index:03d}.jpg"
            )

    xml = "<root><pages>" + "".join(pages_xml) + "</pages></root>"
    (annotations / "RisingGirl.xml").write_text(xml, encoding="utf-8")


def test_build_dataloaders_creates_disjoint_page_split(tmp_path):
    _write_dataset(tmp_path, range(5))

    train_loader, val_loader = build_dataloaders(
        tmp_path, batch_size=2, val_ratio=0.2, seed=42
    )

    train_ids = {page["index"] for page in train_loader.dataset.pages}
    val_ids = {page["index"] for page in val_loader.dataset.pages}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(range(5))
    assert len(train_ids) == 4
    assert len(val_ids) == 1


def test_validation_pipeline_preserves_original_coordinates(tmp_path):
    _write_dataset(tmp_path, range(5))

    train_loader, val_loader = build_dataloaders(
        tmp_path, batch_size=2, val_ratio=0.2, seed=42
    )

    assert train_loader.dataset.transform.augment is True
    assert train_loader.dataset.transform.resize is None
    assert val_loader.dataset.transform.augment is False
    assert val_loader.dataset.transform.resize is None

    val_sample = val_loader.dataset[0]
    assert val_sample["image"].size == (200, 100)
    assert val_sample["boxes"].tolist() == [[10.0, 20.0, 50.0, 60.0]]
    assert val_sample["prompt"] == "onomatopoeia"

    train_sample = train_loader.dataset[0]
    assert train_sample["image"].size == (200, 100)
    assert train_sample["boxes"].shape == (1, 4)


def test_split_is_reproducible_for_same_seed(tmp_path):
    _write_dataset(tmp_path, range(8))

    _, val_a = build_dataloaders(tmp_path, val_ratio=0.25, seed=11)
    _, val_b = build_dataloaders(tmp_path, val_ratio=0.25, seed=11)

    assert [p["index"] for p in val_a.dataset.pages] == [
        p["index"] for p in val_b.dataset.pages
    ]


def test_build_dataloaders_requires_at_least_two_pages(tmp_path):
    _write_dataset(tmp_path, [0])

    with pytest.raises(ValueError, match="at least 2"):
        build_dataloaders(tmp_path)

    empty_root = tmp_path / "empty"
    _write_dataset(empty_root, [], with_images=False)
    with pytest.raises(ValueError, match="No annotated pages"):
        build_dataloaders(empty_root)


def _write_multibook_dataset(root: Path, books):
    annotations = root / "annotations_COO"
    annotations.mkdir(parents=True, exist_ok=True)
    for book, indices in books.items():
        images = root / "images" / book
        images.mkdir(parents=True, exist_ok=True)
        pages_xml = []
        for index in indices:
            pages_xml.append(
                f'<page index="{index}" width="200" height="100">'
                f'<onomatopoeia id="{book}-{index}" x0="10" y0="20" '
                f'x1="50" y1="20" x2="50" y2="60" x3="10" y3="60">'
                f"ドン</onomatopoeia></page>"
            )
            Image.new("RGB", (200, 100)).save(images / f"{index:03d}.jpg")
        (annotations / f"{book}.xml").write_text(
            "<book><pages>" + "".join(pages_xml) + "</pages></book>",
            encoding="utf-8",
        )


def _write_splits(root: Path, train, val, test):
    root.mkdir(parents=True, exist_ok=True)
    for name, books in (("train", train), ("val", val), ("test", test)):
        (root / f"books_{name}.txt").write_text(
            "\n".join(books) + "\n", encoding="utf-8"
        )


def test_build_dataloaders_uses_official_book_split_when_available(tmp_path):
    data_root = tmp_path / "data"
    _write_multibook_dataset(
        data_root,
        {
            "TrainBookA": [0, 1, 2],
            "TrainBookB": [0, 1],
            "ValBook": [0, 1],
            "TestBook": [0],
        },
    )
    split_dir = tmp_path / "splits"
    _write_splits(split_dir, ["TrainBookA", "TrainBookB"], ["ValBook"], ["TestBook"])

    train_loader, val_loader = build_dataloaders(
        data_root, split_strategy="auto", split_dir=split_dir, batch_size=2
    )

    assert {p["book"] for p in train_loader.dataset.pages} == {
        "TrainBookA",
        "TrainBookB",
    }
    assert len(train_loader.dataset) == 5
    assert {p["book"] for p in val_loader.dataset.pages} == {"ValBook"}
    assert len(val_loader.dataset) == 2
    assert val_loader.dataset.pages[0]["image_path"].endswith(
        "images/ValBook/000.jpg"
    )
    assert val_loader.dataset[0]["book"] == "ValBook"


def test_build_dataloaders_book_strategy_excludes_test_and_validates(tmp_path):
    data_root = tmp_path / "data"
    _write_multibook_dataset(
        data_root,
        {"TrainBook": [0, 1], "ValBook": [0], "TestBook": [0]},
    )
    split_dir = tmp_path / "splits"
    _write_splits(split_dir, ["TrainBook"], ["ValBook"], ["TestBook"])

    train_loader, val_loader = build_dataloaders(
        data_root, split_strategy="books", split_dir=split_dir
    )
    all_books = {p["book"] for p in train_loader.dataset.pages} | {
        p["book"] for p in val_loader.dataset.pages
    }
    assert all_books == {"TrainBook", "ValBook"}

    # A local dataset without any official validation book cannot use "books".
    no_val_root = tmp_path / "only_train"
    _write_multibook_dataset(no_val_root, {"TrainBook": [0, 1]})
    with pytest.raises(ValueError, match="empty train or validation"):
        build_dataloaders(
            no_val_root, split_strategy="books", split_dir=split_dir
        )

    # Unknown books are rejected in strict book mode.
    unknown_root = tmp_path / "unknown"
    _write_multibook_dataset(unknown_root, {"UnknownBook": [0, 1]})
    with pytest.raises(ValueError, match="not present in the official"):
        build_dataloaders(
            unknown_root, split_strategy="books", split_dir=split_dir
        )


def test_build_dataloaders_auto_falls_back_to_page_split(tmp_path):
    data_root = tmp_path / "data"
    _write_multibook_dataset(data_root, {"TrainBook": [0, 1, 2, 3, 4]})
    split_dir = tmp_path / "splits"
    _write_splits(split_dir, ["TrainBook"], ["ValBook"], [])

    train_loader, val_loader = build_dataloaders(
        data_root, split_strategy="auto", split_dir=split_dir, val_ratio=0.2
    )

    train_ids = {p["index"] for p in train_loader.dataset.pages}
    val_ids = {p["index"] for p in val_loader.dataset.pages}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids | val_ids == set(range(5))
    assert len(val_ids) == 1


def test_build_dataloaders_pages_strategy_ignores_official_books(tmp_path):
    data_root = tmp_path / "data"
    _write_multibook_dataset(
        data_root, {"TrainBook": [0, 1, 2], "ValBook": [0, 1]}
    )
    split_dir = tmp_path / "splits"
    _write_splits(split_dir, ["TrainBook"], ["ValBook"], [])

    train_loader, val_loader = build_dataloaders(
        data_root,
        split_strategy="pages",
        split_dir=split_dir,
        val_ratio=0.4,
        seed=1,
    )

    books_in_train = {p["book"] for p in train_loader.dataset.pages}
    books_in_val = {p["book"] for p in val_loader.dataset.pages}
    # Pages are pooled across books rather than assigned by official book split.
    assert books_in_train | books_in_val == {"TrainBook", "ValBook"}
    assert len(train_loader.dataset) + len(val_loader.dataset) == 5
    assert len(val_loader.dataset) == 2


def test_input_embeddings_shim_supports_peft_check():
    import torch
    from torch import nn

    class _TextBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.Embedding(10, 4)

        def get_input_embeddings(self):
            return self.embeddings

    class _FakeGDino(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = object()
            self.model = nn.Module()
            self.model.text_backbone = _TextBackbone()

        def get_input_embeddings(self):
            raise NotImplementedError("not auto-handled")

    model = _FakeGDino()
    _ensure_input_embeddings_api(model)

    embeddings = model.get_input_embeddings()
    assert embeddings is model.model.text_backbone.embeddings
    assert isinstance(embeddings, nn.Embedding)
