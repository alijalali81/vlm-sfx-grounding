import torch
from PIL import ImageDraw


def postprocess(
    outputs,
    processor,
    orig_size,
    box_threshold=0.05,
    input_ids=None,
    text_threshold=None,
):
    """
    outputs: model output dict for ONE image
    orig_size: (H, W) of original image
    """
    target_sizes = torch.tensor([orig_size])
    kwargs = {
        "threshold": box_threshold,
        "target_sizes": target_sizes,
    }
    if input_ids is not None:
        kwargs["input_ids"] = input_ids
    if text_threshold is not None:
        kwargs["text_threshold"] = text_threshold

    # HF processor handles box decoding and maps boxes to orig_size pixels.
    results = processor.post_process_grounded_object_detection(
        outputs,
        **kwargs,
    )[0]

    # results contains:
    # - "scores": [N]
    # - "labels": [N]
    # - "boxes": [N, 4] in xyxy pixel coords

    return results


def draw_predictions(image, results):
    draw = ImageDraw.Draw(image)

    for score, box in zip(results["scores"], results["boxes"]):
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, y1), f"{score:.2f}", fill="red")

    return image


def run_inference(
    gdino,
    processor,
    image,
    prompt,
    box_threshold=0.3,
    text_threshold=0.05,
):
    """
    image: PIL image
    prompt: string
    """
    orig_w, orig_h = image.size

    # 1. Processor
    inputs = processor(
        images=image,
        text=prompt,
        return_tensors="pt",
    ).to(gdino.device)

    # 2. Model
    with torch.no_grad():
        outputs = gdino.model(**inputs)

    # 3. Post-process
    results = postprocess(
        outputs,
        processor,
        orig_size=(orig_h, orig_w),
        box_threshold=box_threshold,
        input_ids=inputs["input_ids"],
        text_threshold=text_threshold,
    )

    # 4. Draw
    vis = draw_predictions(image.copy(), results)

    return vis, results
