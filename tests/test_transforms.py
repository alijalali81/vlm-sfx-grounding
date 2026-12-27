import random

import torch
from PIL import Image

import transforms as transforms_module
from transforms import DetectionTransforms


def test_resize_preserves_aspect_ratio_and_scales_boxes_and_polygons():
    image = Image.new("RGB", (200, 100), color=(12, 34, 56))
    boxes = torch.tensor([[10.0, 20.0, 50.0, 60.0]])
    polygons = [[(10, 20), (50, 20), (50, 60), (10, 60)]]

    transform = DetectionTransforms(resize=(800, 800), augment=False)
    out_img, out_boxes, out_polygons = transform(image, boxes, polygons)

    assert isinstance(out_img, Image.Image)
    assert out_img.size == (800, 400)
    assert out_boxes.tolist() == [[40.0, 80.0, 200.0, 240.0]]
    assert out_polygons == [[(40, 80), (200, 80), (200, 240), (40, 240)]]


def test_resize_none_keeps_original_resolution_and_coordinates():
    image = Image.new("RGB", (200, 100), color=(12, 34, 56))
    boxes = torch.tensor([[10.0, 20.0, 50.0, 60.0]])
    polygons = [[(10, 20), (50, 20), (50, 60), (10, 60)]]

    transform = DetectionTransforms(resize=None, augment=False)
    out_img, out_boxes, out_polygons = transform(image, boxes, polygons)

    assert out_img.size == (200, 100)
    assert out_boxes.tolist() == [[10.0, 20.0, 50.0, 60.0]]
    assert out_polygons == [[(10, 20), (50, 20), (50, 60), (10, 60)]]


def test_horizontal_flip_updates_boxes_and_polygons(monkeypatch):
    monkeypatch.setattr(transforms_module.random, "random", lambda: 0.0)
    image = Image.new("RGB", (200, 100), color=(12, 34, 56))
    boxes = torch.tensor([[10.0, 20.0, 50.0, 60.0]])
    polygons = [[(10, 20), (50, 20), (50, 60), (10, 60)]]

    transform = DetectionTransforms(resize=(800, 800), augment=True)
    out_img, out_boxes, out_polygons = transform(image, boxes, polygons)

    assert isinstance(out_img, Image.Image)
    assert out_img.size == (800, 400)
    assert out_boxes.tolist() == [[600.0, 80.0, 760.0, 240.0]]
    assert out_polygons == [[(760, 80), (600, 80), (600, 240), (760, 240)]]


def test_horizontal_flip_without_resize_uses_original_width(monkeypatch):
    monkeypatch.setattr(transforms_module.random, "random", lambda: 0.0)
    image = Image.new("RGB", (200, 100))
    boxes = torch.tensor([[10.0, 20.0, 50.0, 60.0]])
    polygons = [[(10, 20), (50, 20), (50, 60), (10, 60)]]

    transform = DetectionTransforms(resize=None, augment=True)
    out_img, out_boxes, out_polygons = transform(image, boxes, polygons)

    assert out_img.size == (200, 100)
    assert out_boxes.tolist() == [[150.0, 20.0, 190.0, 60.0]]
    assert out_polygons == [[(190, 20), (150, 20), (150, 60), (190, 60)]]


def test_no_flip_when_random_draw_is_high(monkeypatch):
    monkeypatch.setattr(transforms_module.random, "random", lambda: 0.99)
    image = Image.new("RGB", (100, 100))
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    polygons = [[(0, 0), (10, 0), (10, 10)]]

    transform = DetectionTransforms(resize=(100, 100), augment=True)
    _, out_boxes, _ = transform(image, boxes, polygons)

    assert out_boxes.tolist() == [[0.0, 0.0, 10.0, 10.0]]
    assert random.random() == 0.99


def test_invalid_resize_is_rejected():
    import pytest

    with pytest.raises(ValueError, match="resize"):
        DetectionTransforms(resize=(0, 800))
