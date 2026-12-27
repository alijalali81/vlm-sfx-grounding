# mangadataloader.py

from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset

# -----------------------------
# Polygon → Bounding Box
# -----------------------------
def polygon_to_bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


# -----------------------------
# Text Prompt Builder
# -----------------------------
# Prompts must be generic: they must never contain ground-truth label text,
# otherwise evaluation is oracle-conditioned and leaks the answer.
PROMPT_TEMPLATES = {
    "category": "onomatopoeia",
    "generic": "onomatopoeia. sound effect",
    "japanese": "オノマトペ. 効果音",
}


def build_text_prompt(mode="category"):
    """Return a label-free detection prompt for the given mode.

    mode: "category" (English class name), "generic" (English synonyms) or
    "japanese" (Japanese synonyms; requires a Japanese-capable text encoder).
    """
    if mode in PROMPT_TEMPLATES:
        return PROMPT_TEMPLATES[mode]

    raise ValueError(f"Unknown prompt mode: {mode}")


# -----------------------------
# Dataset Class
# -----------------------------
class MangaOnomatopoeiaDataset(Dataset):
    def __init__(self, pages, img_dir=None, transform=None, prompt_mode="category"):
        """
        pages: parsed XML structure; multi-book page records may carry an
            explicit ``image_path`` instead of relying on ``img_dir``.
        img_dir: path to a single book's image directory (``{index:03d}.jpg``).
            Optional when every page has ``image_path``.
        transform: DetectionTransforms instance
        prompt_mode: label-free prompt template ("category", "generic",
            "japanese"). Ground-truth label strings are never placed in prompts.
        """
        if prompt_mode not in PROMPT_TEMPLATES:
            raise ValueError(f"Unknown prompt mode: {prompt_mode}")
        if img_dir is None and any(
            not p.get("image_path") for p in pages
        ):
            raise ValueError(
                "img_dir is required when pages do not provide image_path."
            )

        self.img_dir = Path(img_dir) if img_dir is not None else None
        self.transform = transform
        self.prompt_mode = prompt_mode

        # Filter pages:
        # 1. Must have at least one polygon
        # 2. Must have a corresponding image
        filtered = []
        for p in pages:
            if len(p["boxes"]) == 0:
                continue  # skip empty pages

            img_path = self._image_path(p)
            if not img_path.exists():
                continue  # skip missing images

            filtered.append(p)

        self.pages = filtered

    def _image_path(self, page):
        if page.get("image_path"):
            return Path(page["image_path"]).expanduser()
        if self.img_dir is None:
            raise ValueError(
                f"Page {page.get('book')!r}:{page['index']} has no image_path "
                "and no img_dir was given."
            )
        return self.img_dir / f"{page['index']:03d}.jpg"

    def __len__(self):
        return len(self.pages)

    def __getitem__(self, idx):
        page = self.pages[idx]
        img_path = self._image_path(page)

        img = Image.open(img_path).convert("RGB")

        boxes = []
        labels = []
        polygons = []

        for box in page["boxes"]:
            poly = box["polygon"]

            # Safety: skip malformed polygons
            if len(poly) < 3:
                continue

            polygons.append(poly)
            boxes.append(polygon_to_bbox(poly))
            labels.append(box["text"])

        # Convert to tensor AFTER filtering.  Keep a stable shape even if a
        # page only contains malformed polygons.
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)

        # Apply transforms
        if self.transform:
            img, boxes, polygons = self.transform(img, boxes, polygons)

        # Build a label-free text prompt (never inject ground-truth text).
        prompt = build_text_prompt(mode=self.prompt_mode)

        return {
            "image": img,
            "boxes": boxes,
            "labels": labels,
            "polygons": polygons,
            "book": page.get("book"),
            "page_index": page["index"],
            "prompt": prompt
        }


# -----------------------------
# Collate Function
# -----------------------------
def detection_collate_fn(batch):
    images = []
    boxes = []
    labels = []
    polygons = []
    books = []
    page_indices = []
    prompts = []

    for sample in batch:
        images.append(sample["image"])
        boxes.append(sample["boxes"])
        labels.append(sample["labels"])
        polygons.append(sample["polygons"])
        books.append(sample.get("book"))
        page_indices.append(sample["page_index"])
        prompts.append(sample["prompt"])

    return {
        "images": images,
        "boxes": boxes,
        "labels": labels,
        "polygons": polygons,
        "books": books,
        "page_indices": page_indices,
        "prompts": prompts
    }
