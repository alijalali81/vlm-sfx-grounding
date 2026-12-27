import pytest

from data_sources import load_pages_from_root, resolve_dataset_layout


def _write_book(root, book, pages, annotations_dir="annotations"):
    ann_dir = root / annotations_dir
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_dir = root / "images" / book
    img_dir.mkdir(parents=True, exist_ok=True)
    page_xml = []
    for index, has_ono in pages:
        ono = (
            f'<onomatopoeia id="{book}-{index}" x0="1" y0="2" '
            'x1="3" y1="4" x2="5" y2="6">ドン</onomatopoeia>'
            if has_ono
            else ""
        )
        page_xml.append(
            f'<page index="{index}" width="100" height="80">{ono}</page>'
        )
    xml = f'<book title="{book}"><pages>{"".join(page_xml)}</pages></book>'
    (ann_dir / f"{book}.xml").write_text(xml, encoding="utf-8")


def test_resolve_dataset_layout_supports_single_and_multibook(tmp_path):
    _write_book(tmp_path, "RisingGirl", [(0, True)])
    ann_dir, images_root = resolve_dataset_layout(tmp_path)
    assert ann_dir == tmp_path / "annotations"
    assert images_root == tmp_path / "images"

    multi = tmp_path / "multi"
    _write_book(multi, "ARMS", [(0, True)], annotations_dir="annotations_COO")
    ann_dir, images_root = resolve_dataset_layout(multi)
    assert ann_dir == multi / "annotations_COO"
    assert images_root == multi / "images"


def test_resolve_dataset_layout_rejects_missing_directories(tmp_path):
    with pytest.raises(FileNotFoundError, match="Data root does not exist"):
        resolve_dataset_layout(tmp_path / "missing")

    with pytest.raises(ValueError, match="annotations directory"):
        resolve_dataset_layout(tmp_path)

    (tmp_path / "annotations").mkdir()
    with pytest.raises(ValueError, match="images directory"):
        resolve_dataset_layout(tmp_path)


def test_load_pages_from_root_reads_multiple_books_sorted(tmp_path):
    _write_book(tmp_path, "Zeta", [(1, True)], annotations_dir="annotations_COO")
    _write_book(
        tmp_path,
        "Alpha",
        [(2, False), (0, True)],
        annotations_dir="annotations_COO",
    )

    pages, images_root = load_pages_from_root(tmp_path)

    assert images_root == tmp_path / "images"
    assert [(p["book"], p["index"]) for p in pages] == [
        ("Alpha", 0),
        ("Alpha", 2),
        ("Zeta", 1),
    ]
    assert pages[0]["image_path"] == str(
        tmp_path / "images" / "Alpha" / "000.jpg"
    )
    assert pages[1]["boxes"] == []
    assert pages[2]["image_path"] == str(
        tmp_path / "images" / "Zeta" / "001.jpg"
    )


def test_load_pages_from_root_filters_books_and_prefers_coo_dir(tmp_path):
    _write_book(tmp_path, "Alpha", [(0, True)], annotations_dir="annotations")
    _write_book(tmp_path, "Alpha", [(1, True)], annotations_dir="annotations_COO")
    _write_book(tmp_path, "Beta", [(0, True)], annotations_dir="annotations_COO")

    pages, _ = load_pages_from_root(tmp_path)
    assert [p["index"] for p in pages if p["book"] == "Alpha"] == [1]

    only_beta, _ = load_pages_from_root(tmp_path, books=["Beta"])
    assert {p["book"] for p in only_beta} == {"Beta"}
