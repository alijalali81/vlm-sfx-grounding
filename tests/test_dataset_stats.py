import json

import dataset_stats
from dataset_stats import collect_dataset_stats, format_stats


def _page(book, index, n_boxes=1, image_exists=True, tmp_path=None):
    boxes = [
        {
            "id": f"{book}-{index}-{i}",
            "text": "ドン",
            "polygon": [(0, 0), (5, 0), (5, 5)],
        }
        for i in range(n_boxes)
    ]
    image_path = ""
    if tmp_path is not None:
        path = tmp_path / f"{book}-{index}.jpg"
        if image_exists:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
        image_path = str(path)
    return {
        "book": book,
        "index": index,
        "width": 100,
        "height": 100,
        "boxes": boxes,
        "image_path": image_path,
    }


def test_collect_dataset_stats_counts_pages_and_splits(tmp_path):
    pages = [
        _page("A", 0, n_boxes=2, tmp_path=tmp_path),
        _page("A", 1, n_boxes=0, tmp_path=tmp_path),
        _page("V", 0, n_boxes=1, tmp_path=tmp_path),
        _page("T", 0, n_boxes=3, image_exists=False, tmp_path=tmp_path),
        _page("Z", 0, n_boxes=1, tmp_path=tmp_path),
    ]
    splits = {
        "train": {"A"},
        "val": {"V"},
        "test": {"T"},
    }

    stats = collect_dataset_stats(pages, book_splits=splits)

    assert stats["books"] == 4
    assert stats["pages"] == 5
    assert stats["annotated_pages"] == 4
    assert stats["empty_pages"] == 1
    assert stats["polygons"] == 7
    assert stats["malformed_polygons"] == 0
    assert stats["missing_images"] == 1
    assert stats["instances_per_annotated_page"] == 1.75
    assert stats["splits"]["train"] == {
        "books": 1,
        "pages": 2,
        "annotated_pages": 1,
        "empty_pages": 1,
        "polygons": 2,
    }
    assert stats["splits"]["test"]["polygons"] == 3
    assert stats["splits"]["unassigned"]["pages"] == 1
    assert stats["splits"]["unassigned"]["books"] == ["Z"]

    text = format_stats(stats)
    assert "train: 1 books, 2 pages" in text
    assert "unassigned: 1 pages" in text


def test_dataset_stats_cli_json_and_strict(tmp_path, capsys):
    ann = tmp_path / "annotations"
    ann.mkdir()
    (tmp_path / "images").mkdir()
    (ann / "RisingGirl.xml").write_text(
        "<book><pages>"
        '<page index="0" width="10" height="10">'
        '<onomatopoeia id="a" x0="1" y0="1" x1="2" y1="2">ドン</onomatopoeia>'
        "</page>"
        "</pages></book>",
        encoding="utf-8",
    )  # no image written -> missing_images = 1

    status = dataset_stats.main(
        ["--data-root", str(tmp_path), "--json", "--strict", "--no-splits"]
    )
    payload = json.loads(capsys.readouterr().out)

    assert status == 1
    assert payload["pages"] == 1
    assert payload["missing_images"] == 1
    assert "splits" not in payload
