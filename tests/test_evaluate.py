from types import SimpleNamespace

import torch
from PIL import Image

from evaluate import evaluate_model


class _Inputs(dict):
    def to(self, device):
        return self


class _FakeModel:
    def __init__(self):
        self.training = True
        self.calls = []

    def __call__(self, **inputs):
        self.calls.append(inputs)
        return {"logits": torch.zeros(1, 2, 3)}

    def eval(self):
        self.training = False
        return self

    def train(self, mode=True):
        self.training = mode
        return self


class _FakeProcessor:
    """Post-processes normalized boxes back to target_sizes pixels."""

    def __init__(self, normalized_boxes, scores):
        self.normalized_boxes = normalized_boxes
        self.scores = scores
        self.target_sizes_seen = []

    def __call__(self, images, text, return_tensors="pt"):
        return _Inputs(
            input_ids=torch.tensor([[101, 2000, 102]]),
            pixel_values=torch.zeros(1, 3, 8, 8),
        )

    def post_process_grounded_object_detection(
        self, outputs, input_ids, threshold, text_threshold, target_sizes
    ):
        self.target_sizes_seen.append(target_sizes.tolist())
        height, width = target_sizes[0].tolist()
        scale = torch.tensor([width, height, width, height], dtype=torch.float32)
        boxes = self.normalized_boxes * scale
        return [{"boxes": boxes, "scores": self.scores}]


def test_evaluate_model_aligns_predictions_with_original_pixel_targets():
    # Original image is 200x100; normalized box [0.05, 0.2, 0.25, 0.6]
    # corresponds to [10, 20, 50, 60] in original pixels.
    model = _FakeModel()
    processor = _FakeProcessor(
        normalized_boxes=torch.tensor([[0.05, 0.2, 0.25, 0.6]]),
        scores=torch.tensor([0.9]),
    )
    gdino = SimpleNamespace(model=model, processor=processor, device="cpu")
    image = Image.new("RGB", (200, 100))
    loader = [
        {
            "images": [image],
            "prompts": ["onomatopoeia"],
            "boxes": [torch.tensor([[10.0, 20.0, 50.0, 60.0]])],
        }
    ]

    metrics = evaluate_model(gdino, loader, score_threshold=0.3)

    assert processor.target_sizes_seen == [[[100, 200]]]
    assert metrics["pages"] == 1
    assert metrics["map50"] == 1.0
    assert metrics["map50_95"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    # evaluate_model restores the previous training mode.
    assert model.training is True
