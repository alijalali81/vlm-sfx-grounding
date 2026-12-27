# transforms.py

import random

import torchvision.transforms.functional as F


class DetectionTransforms:
    """Optional aspect-preserving resize and random horizontal flip.

    Resize keeps the image aspect ratio (fitting inside ``resize=(max_w,
    max_h)``) and updates boxes/polygons accordingly.  ``resize=None`` keeps
    the original resolution so the Grounding DINO processor can perform the
    single model-side resize, avoiding distortion and double-resizing.  The
    image is returned as a PIL image; the processor handles normalization and
    tensor conversion.
    """

    def __init__(self, resize=None, augment=True):
        if resize is not None:
            if len(resize) != 2 or resize[0] <= 0 or resize[1] <= 0:
                raise ValueError(
                    f"resize must be None or (max_width, max_height) > 0, got {resize!r}"
                )
        self.resize = resize
        self.augment = augment

    def __call__(self, img, boxes, polygons):
        orig_w, orig_h = img.size
        new_w, new_h = orig_w, orig_h

        if self.resize is not None:
            max_w, max_h = self.resize
            scale = min(max_w / orig_w, max_h / orig_h)
            new_w = max(1, round(orig_w * scale))
            new_h = max(1, round(orig_h * scale))
            img = F.resize(img, (new_h, new_w))

        scale_x = new_w / orig_w
        scale_y = new_h / orig_h

        boxes = boxes.clone()
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

        new_polygons = [
            [(x * scale_x, y * scale_y) for (x, y) in poly]
            for poly in polygons
        ]

        # Flip
        if self.augment and random.random() < 0.5:
            img = F.hflip(img)
            boxes[:, [0, 2]] = new_w - boxes[:, [2, 0]]
            new_polygons = [
                [(new_w - x, y) for (x, y) in poly]
                for poly in new_polygons
            ]

        # IMPORTANT: return PIL image, not tensor
        return img, boxes, new_polygons
