import pytest
import torch

from metrics import box_iou, compute_detection_metrics


def test_box_iou_matches_known_values():
    boxes1 = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    boxes2 = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]])

    iou = box_iou(boxes1, boxes2)

    assert torch.allclose(iou, torch.tensor([[1.0, 1.0 / 3.0]]), atol=1e-6)


def test_box_iou_handles_empty_inputs():
    empty = torch.empty((0, 4))
    boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])

    assert box_iou(empty, boxes).shape == (0, 1)
    assert box_iou(boxes, empty).shape == (1, 0)
    assert box_iou(empty, empty).shape == (0, 0)


def test_perfect_predictions_get_perfect_metrics():
    predictions = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 90.0, 90.0]]),
            "scores": torch.tensor([0.9, 0.8]),
        },
        {
            "boxes": torch.tensor([[0.0, 0.0, 20.0, 20.0]]),
            "scores": torch.tensor([0.7]),
        },
    ]
    targets = [
        {"boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 90.0, 90.0]])},
        {"boxes": torch.tensor([[0.0, 0.0, 20.0, 20.0]])},
    ]

    metrics = compute_detection_metrics(predictions, targets, score_threshold=0.3)

    assert metrics["map50"] == pytest.approx(1.0)
    assert metrics["map75"] == pytest.approx(1.0)
    assert metrics["map50_95"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["tp"] == 3
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["num_ground_truth"] == 3
    assert metrics["num_predictions"] == 3


def test_duplicate_predictions_count_as_false_positive():
    predictions = [
        {
            "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]]),
            "scores": torch.tensor([0.9, 0.8]),
        }
    ]
    targets = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]])}]

    metrics = compute_detection_metrics(predictions, targets, score_threshold=0.3)

    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 0
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(2.0 / 3.0)
    # All-point AP for one GT with ranks TP, FP is 1.0.
    assert metrics["map50"] == pytest.approx(1.0)


def test_missing_predictions_and_empty_target_pages_count_errors():
    predictions = [
        {"boxes": torch.empty((0, 4)), "scores": torch.empty(0)},
        {"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "scores": torch.tensor([0.9])},
    ]
    targets = [
        {"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]])},
        {"boxes": torch.empty((0, 4))},
    ]

    metrics = compute_detection_metrics(predictions, targets, score_threshold=0.3)

    assert metrics["tp"] == 0
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["map50_95"] == pytest.approx(0.0)


def test_iou_threshold_sensitivity():
    predictions = [
        {
            "boxes": torch.tensor([[1.0, 0.0, 11.0, 10.0]]),
            "scores": torch.tensor([0.9]),
        }
    ]
    targets = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]])}]
    # Intersection 9x10=90, union 110 -> IoU ~= 0.818.

    metrics = compute_detection_metrics(
        predictions, targets, iou_thresholds=[0.5, 0.75, 0.9]
    )

    assert metrics["ap_per_iou"]["0.50"] == pytest.approx(1.0)
    assert metrics["ap_per_iou"]["0.75"] == pytest.approx(1.0)
    assert metrics["ap_per_iou"]["0.90"] == pytest.approx(0.0)
    assert metrics["map50_95"] == pytest.approx(2.0 / 3.0)


def test_operating_metrics_respect_score_threshold_while_ap_does_not():
    predictions = [
        {
            "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]]),
            "scores": torch.tensor([0.9, 0.1]),
        }
    ]
    targets = [{"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]])}]

    metrics = compute_detection_metrics(predictions, targets, score_threshold=0.3)

    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["tp"] == 1
    assert metrics["fp"] == 0
    assert metrics["num_predictions"] == 2


def test_metrics_validate_shapes_and_thresholds():
    with pytest.raises(ValueError, match="same number of pages"):
        compute_detection_metrics([], [{"boxes": torch.empty((0, 4))}])

    with pytest.raises(ValueError, match="same length"):
        compute_detection_metrics(
            [{"boxes": torch.zeros((2, 4)), "scores": torch.zeros(1)}],
            [{"boxes": torch.zeros((1, 4))}],
        )

    with pytest.raises(ValueError, match="must not be empty"):
        compute_detection_metrics([], [], iou_thresholds=[])

    with pytest.raises(ValueError, match="IoU threshold"):
        compute_detection_metrics([], [], iou_thresholds=[0.0])
