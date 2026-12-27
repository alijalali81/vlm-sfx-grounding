"""Detection metrics for single-class Grounding DINO evaluation.

All boxes are expected in the same coordinate space, namely ``(x1, y1, x2,
y2)`` pixels in the original (un-distorted) image.  This matches the targets
built from annotated polygons and the boxes returned by Grounding DINO's
post-processing with ``target_sizes`` set to the original image size.
"""

from __future__ import annotations

import torch

__all__ = ["box_iou", "compute_detection_metrics"]

_DEFAULT_IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU between two sets of ``xyxy`` boxes."""
    boxes1 = boxes1.reshape(-1, 4)
    boxes2 = boxes2.reshape(-1, 4)
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros(
            (boxes1.shape[0], boxes2.shape[0]),
            dtype=torch.promote_types(boxes1.dtype, boxes2.dtype),
            device=boxes1.device,
        )

    x1 = torch.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = torch.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = torch.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = torch.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (
        boxes1[:, 3] - boxes1[:, 1]
    ).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (
        boxes2[:, 3] - boxes2[:, 1]
    ).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def _match_page(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    iou_threshold: float,
    score_threshold: float | None = None,
):
    """Greedily match predictions on one page, highest score first.

    Returns ``(records, false_negatives)`` where each record is
    ``(score, is_true_positive)`` for a retained prediction.
    """
    pred_boxes = pred_boxes.reshape(-1, 4)
    pred_scores = pred_scores.reshape(-1)
    gt_boxes = gt_boxes.reshape(-1, 4)
    records: list[tuple[float, bool]] = []
    num_gt = gt_boxes.shape[0]
    if pred_boxes.shape[0] == 0:
        return records, num_gt

    order = torch.argsort(pred_scores, descending=True, stable=True).tolist()
    matched_gt = torch.zeros(num_gt, dtype=torch.bool, device=gt_boxes.device)
    ious = box_iou(pred_boxes, gt_boxes)

    for pred_idx in order:
        score = float(pred_scores[pred_idx].item())
        if score_threshold is not None and score < score_threshold:
            continue

        is_true_positive = False
        if num_gt > 0 and not bool(matched_gt.all()):
            row = ious[pred_idx].masked_fill(matched_gt, -1.0)
            best_iou, best_gt = row.max(dim=0)
            if float(best_iou.item()) >= iou_threshold:
                matched_gt[best_gt] = True
                is_true_positive = True

        records.append((score, is_true_positive))

    false_negatives = int((~matched_gt).sum().item()) if num_gt else 0
    return records, false_negatives


def _average_precision(records: list[tuple[float, bool]], num_gt: int) -> float:
    """All-point interpolated average precision for one IoU threshold."""
    if num_gt == 0 or not records:
        return 0.0

    ordered = sorted(records, key=lambda item: item[0], reverse=True)
    tp = torch.tensor(
        [1.0 if is_true_positive else 0.0 for _, is_true_positive in ordered],
        dtype=torch.float64,
    )
    fp = 1.0 - tp
    cum_tp = torch.cumsum(tp, dim=0)
    cum_fp = torch.cumsum(fp, dim=0)
    recall = cum_tp / float(num_gt)
    precision = cum_tp / (cum_tp + cum_fp).clamp(min=1e-12)

    mrec = torch.cat(
        [torch.zeros(1, dtype=recall.dtype), recall, torch.ones(1, dtype=recall.dtype)]
    )
    mpre = torch.cat(
        [torch.zeros(1, dtype=precision.dtype), precision, torch.zeros(1, dtype=precision.dtype)]
    )
    for i in range(mpre.numel() - 2, -1, -1):
        mpre[i] = torch.maximum(mpre[i], mpre[i + 1])

    return float(torch.sum((mrec[1:] - mrec[:-1]) * mpre[1:]).item())


def compute_detection_metrics(
    predictions,
    targets,
    iou_thresholds=None,
    score_threshold: float = 0.3,
):
    """Compute single-class detection metrics.

    Args:
        predictions: list of per-page dicts with ``"boxes"`` (``[N, 4]`` xyxy)
            and ``"scores"`` (``[N]``).
        targets: list of per-page dicts with ``"boxes"`` (``[M, 4]`` xyxy).
        iou_thresholds: IoU thresholds for mAP; defaults to 0.50:0.05:0.95.
        score_threshold: operating threshold used for precision/recall/F1.
            Average precision itself uses all supplied predictions ranked by
            confidence score.

    Returns:
        Dictionary with ``map50``, ``map75``, ``map50_95`` (mean AP over
        ``iou_thresholds``), ``ap_per_iou``, operating ``precision``,
        ``recall``, ``f1``, and prediction/ground-truth counts.
    """
    if len(predictions) != len(targets):
        raise ValueError(
            "predictions and targets must have the same number of pages, "
            f"got {len(predictions)} and {len(targets)}."
        )

    if iou_thresholds is None:
        iou_thresholds = _DEFAULT_IOU_THRESHOLDS
    iou_thresholds = [float(t) for t in iou_thresholds]
    if not iou_thresholds:
        raise ValueError("iou_thresholds must not be empty.")
    for threshold in iou_thresholds:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"IoU threshold must be in (0, 1], got {threshold}.")

    normalized_predictions = []
    normalized_targets = []
    for page_idx, (prediction, target) in enumerate(zip(predictions, targets)):
        pred_boxes = torch.as_tensor(prediction.get("boxes", []), dtype=torch.float64)
        pred_boxes = pred_boxes.reshape(-1, 4)
        pred_scores = torch.as_tensor(
            prediction.get("scores", []), dtype=torch.float64
        ).reshape(-1)
        if pred_boxes.shape[0] != pred_scores.shape[0]:
            raise ValueError(
                f"Page {page_idx}: boxes ({pred_boxes.shape[0]}) and scores "
                f"({pred_scores.shape[0]}) must have the same length."
            )
        gt_boxes = torch.as_tensor(target.get("boxes", []), dtype=torch.float64)
        gt_boxes = gt_boxes.reshape(-1, 4)
        normalized_predictions.append((pred_boxes, pred_scores))
        normalized_targets.append(gt_boxes)

    num_gt = int(sum(gt.shape[0] for gt in normalized_targets))
    num_pred = int(sum(pred.shape[0] for pred, _ in normalized_predictions))

    ap_per_iou: dict[float, float] = {}
    for threshold in iou_thresholds:
        records: list[tuple[float, bool]] = []
        for (pred_boxes, pred_scores), gt_boxes in zip(
            normalized_predictions, normalized_targets
        ):
            page_records, _ = _match_page(
                pred_boxes, pred_scores, gt_boxes, threshold
            )
            records.extend(page_records)
        ap_per_iou[threshold] = _average_precision(records, num_gt)

    true_positives = 0
    false_positives = 0
    false_negatives = 0
    operating_threshold = 0.5
    for (pred_boxes, pred_scores), gt_boxes in zip(
        normalized_predictions, normalized_targets
    ):
        page_records, page_fn = _match_page(
            pred_boxes,
            pred_scores,
            gt_boxes,
            operating_threshold,
            score_threshold=score_threshold,
        )
        true_positives += sum(1 for _, is_tp in page_records if is_tp)
        false_positives += sum(1 for _, is_tp in page_records if not is_tp)
        false_negatives += page_fn

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives > 0
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives > 0
        else 0.0
    )
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "map50": ap_per_iou.get(0.5),
        "map75": ap_per_iou.get(0.75),
        "map50_95": float(sum(ap_per_iou.values()) / len(ap_per_iou)),
        "ap_per_iou": {f"{threshold:.2f}": value for threshold, value in ap_per_iou.items()},
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "score_threshold": float(score_threshold),
        "tp": int(true_positives),
        "fp": int(false_positives),
        "fn": int(false_negatives),
        "num_predictions": num_pred,
        "num_ground_truth": num_gt,
    }
