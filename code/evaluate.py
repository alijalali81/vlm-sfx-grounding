"""Evaluation helpers that keep predictions and targets coordinate-aligned."""

from __future__ import annotations

import torch

from gdino_inference import postprocess
from gdino_utils import resolve_device
from metrics import compute_detection_metrics

__all__ = ["evaluate_model", "predict_image"]


def _image_size_hw(image) -> tuple[int, int]:
    if hasattr(image, "size") and isinstance(image.size, tuple):
        width, height = image.size
        return int(height), int(width)
    if torch.is_tensor(image):
        height, width = image.shape[-2:]
        return int(height), int(width)
    height, width = image.shape[:2]
    return int(height), int(width)


def _to_device(inputs, device):
    if hasattr(inputs, "to"):
        return inputs.to(device)
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }


@torch.no_grad()
def predict_image(
    model,
    processor,
    image,
    prompt: str,
    device=None,
    box_threshold: float = 0.0,
    text_threshold: float = 0.0,
):
    """Predict boxes for one image in the original image's pixel coordinates."""
    device = resolve_device(device)
    inputs = _to_device(
        processor(images=image, text=prompt, return_tensors="pt"), device
    )
    outputs = model(**inputs)
    orig_h, orig_w = _image_size_hw(image)
    return postprocess(
        outputs,
        processor,
        orig_size=(orig_h, orig_w),
        box_threshold=box_threshold,
        input_ids=inputs["input_ids"],
        text_threshold=text_threshold,
    )


def evaluate_model(
    gdino,
    loader,
    score_threshold: float = 0.3,
    collect_threshold: float = 0.0,
    text_threshold: float = 0.0,
    iou_thresholds=None,
):
    """Evaluate a GroundingDINO wrapper on a dataloader.

    The loader must yield original-resolution images and GT boxes in original
    pixel coordinates (the validation transform does not resize or flip).
    Predictions are post-processed back to those same original coordinates,
    so the metric compares like with like.
    """
    model = gdino.model
    processor = gdino.processor
    device = gdino.device

    was_training = model.training
    model.eval()

    predictions = []
    targets = []
    try:
        for batch in loader:
            for image, prompt, gt_boxes in zip(
                batch["images"], batch["prompts"], batch["boxes"]
            ):
                result = predict_image(
                    model,
                    processor,
                    image,
                    prompt,
                    device=device,
                    box_threshold=collect_threshold,
                    text_threshold=text_threshold,
                )
                predictions.append(
                    {
                        "boxes": result["boxes"].detach().cpu(),
                        "scores": result["scores"].detach().cpu(),
                    }
                )
                targets.append({"boxes": gt_boxes.detach().cpu()})
    finally:
        model.train(was_training)

    metrics = compute_detection_metrics(
        predictions,
        targets,
        iou_thresholds=iou_thresholds,
        score_threshold=score_threshold,
    )
    metrics["pages"] = len(predictions)
    return metrics
