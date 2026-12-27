# VLM SFX Grounding

[![tests](https://github.com/alijalali81/vlm-sfx-grounding/actions/workflows/tests.yml/badge.svg)](https://github.com/alijalali81/vlm-sfx-grounding/actions/workflows/tests.yml)

Grounding DINO experiments for detecting manga onomatopoeia and sound-effect
polygons. The repository contains the data pipeline, annotation visualisation,
inference helpers, and a LoRA fine-tuning prototype.

> **Status:** research prototype. Dataset parsing, transforms, batching,
> box matching, label-free prompts, multilingual text-encoder loading, and
> visualisation are covered by tests. The LoRA training loop is experimental
> and has not been benchmarked end-to-end.

## What is included

- `annotations.py` — parses polygon-level XML annotations into page records
  tagged with their book title.
- `data_sources.py` — discovers single-book (`annotations/`) and multi-book
  COO/Manga109s (`annotations_COO/`) layouts and loads all page records with
  per-page image paths.
- `data_split.py` — deterministic page-level split and selection by the
  official book-disjoint COO train/validation/test lists.
- `dataset_stats.py` — CLI that validates a dataset and reports book, page,
  polygon, split, and missing-image statistics.
- `mangadataloader.py` — PyTorch dataset, polygon-to-bbox conversion, and
  **label-free** prompt templates (`category`, `generic`, `japanese`).
  Ground-truth label text is never placed in prompts. Pages can come from many
  books through per-page `image_path` values.
- `text_encoder.py` — swaps Grounding DINO's English-only BERT text encoder for
  a multilingual BERT encoder (`bert-base-multilingual-cased` by default),
  rebuilds the processor with the matching tokenizer, and updates phrase
  delimiters.
- `transforms.py` — horizontal-flip augmentation and optional aspect-preserving
  resize that keeps boxes and polygons aligned. Training and validation use
  original-resolution images and let the Grounding DINO processor resize once.
- `splits/coo/` — tracked official COO book-disjoint split lists
  (`books_train.txt`, `books_val.txt`, `books_test.txt`); annotation/split
  license and citation are in `splits/coo/README.md`.
- `metrics.py` — single-class box detection metrics (mAP@0.5, mAP@0.75,
  mAP@0.5:0.95, precision/recall/F1 at a score threshold).
- `evaluate.py` — validation loop that decodes predictions back to original
  image pixels and scores them against polygon-derived GT boxes in the same
  coordinate space.
- `gdino_wrapper.py`, `gdino_inference.py`, `gdino_utils.py` — Hugging Face
  Grounding DINO input preparation, inference, and prediction drawing.
- `matcher.py`, `gdino_loss.py` — Hungarian matching with L1 + GIoU costs and
  an auxiliary token-level loss used by the training prototype.
- `finetune.py` — LoRA fine-tuning prototype targeting all linear layers, with
  held-out validation, metric tracking, and best-checkpoint saving.
- `imageplot.py` — renders annotated polygons on a page.
- `code/*.ipynb` — original exploratory notebooks, kept for provenance with
  outputs cleared.

## Label-free prompts and multilingual text encoder

Prompts are fixed templates independent of the ground-truth annotations:

| `prompt_mode` | Prompt |
|---|---|
| `category` (default) | `onomatopoeia` |
| `generic` | `onomatopoeia. sound effect` |
| `japanese` | `オノマトペ. 効果音` |

The original oracle-style modes that injected label text into the prompt
(`hybrid`, label-list `japanese`) were removed. Ground-truth labels are still
returned as dataset metadata for supervision/OCR, never as input text.

Grounding DINO's default text encoder (`bert-base-uncased`) is English-only.
`load_multilingual_gdino()` replaces it with `bert-base-multilingual-cased`
(768-hidden, BERT-compatible) and configures the phrase delimiters for the new
tokenizer (`.`/`?` token ids differ from the English BERT vocabulary):

```python
from text_encoder import load_multilingual_gdino

model, processor = load_multilingual_gdino(device="mps")
```

Because the original vision-text fusion layers were trained with the English
BERT features, zero-shot scores can drop right after swapping; the new encoder
is meant to be fine-tuned (the LoRA prototype wraps its linear layers).

## Data and licensing

The manga pages and annotations are third-party material distributed under
their own licenses. **They are not redistributed in this repository.** The
`data/` directory is gitignored (apart from `data/README.md`), and notebook
outputs were cleared so embedded page renderings are not committed either.

The pipeline supports both a single book and multi-book COO/Manga109s layouts.
Place a licensed copy at:

```text
data/
├── annotations_COO/          # or annotations/ for a single book
│   ├── RisingGirl.xml
│   ├── ARMS.xml
│   └── ...
└── images/
    ├── RisingGirl/
    │   ├── 000.jpg
    │   └── ...
    ├── ARMS/
    │   └── ...
    └── ...
```

- COO polygon annotations are CC BY 4.0 (Baek et al., ECCV 2022); the same XML
  format is used across all volumes (109 books / 61,465 polygons in full COO).
- Manga109/Manga109s images require obtaining them from
  <http://www.manga109.org/en/download.html> and following their research
  license. For example, a local `Manga109s_released_2023_12_07` copy contains
  87 of the 109 COO books: 8,519 pages, 6,952 annotated pages, and 45,422
  polygons, covering 74 train / 7 validation / 6 test books from the official
  COO split.
- See [`data/README.md`](data/README.md) for the annotation/image schema and
  license details.

Check a local dataset and print per-split statistics:

```bash
python code/dataset_stats.py --data-root /path/to/Manga109s_released_2023_12_07
```

Example output on that release:

```text
books: 87
pages: 8519 (annotated: 6952, empty: 1567)
polygons: 45422 (mean per annotated page: 6.534)
train: 74 books, 7301 pages (6034 annotated), 40299 polygons
val: 7 books, 668 pages (469 annotated), 2462 polygons
test: 6 books, 550 pages (449 annotated), 2661 polygons
unassigned: 0 pages, 0 polygons
```

Use `--json` for machine-readable output and `--strict` to fail on missing
images or malformed polygons.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

For a CPU-only PyTorch install (as used in CI):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

## Usage

### Visualise an annotated page

```bash
python code/imageplot.py --book RisingGirl --page-index 3 --output annotated.png
```

Omit `--output` to display the page interactively with matplotlib. The default
data root is `./data`; override it with `--data-root`. Use `--book` to select
any volume under `annotations_COO/` or `annotations/`.

### Inspect a dataset sample

```bash
PYTHONPATH=code python - <<'PY'
from data_sources import load_pages_from_root
from mangadataloader import MangaOnomatopoeiaDataset, detection_collate_fn

pages, _ = load_pages_from_root("data")
dataset = MangaOnomatopoeiaDataset(pages, prompt_mode="category")
sample = dataset[0]
print(sample["book"], sample["page_index"], sample["labels"], sample["prompt"])
print(sample["boxes"].shape)
PY
```

### LoRA fine-tuning (experimental)

```bash
python code/finetune.py --data-root /path/to/Manga109s_released_2023_12_07 \
  --split-strategy auto --epochs 5 --batch-size 2 --seed 42
```

This downloads `IDEA-Research/grounding-dino-base` and
`bert-base-multilingual-cased` from Hugging Face, swaps the text encoder for
the multilingual BERT model, wraps its linear layers with LoRA adapters, and
saves the adapter to `gdino_lora_adapter/`. Use `--text-encoder` to choose a
different BERT-compatible encoder. Devices are auto-detected in the order
CUDA → MPS → CPU, so the prototype also runs on Apple Silicon; a CUDA GPU is
still recommended for real training runs. For the single-book legacy layout,
`--data-root data` still works and selects the page-level split.

### Split, validation metrics, and coordinate alignment

- **Split strategy (`--split-strategy`):**
  - `auto` (default) uses the official COO book-disjoint split when the local
    data contains both an official train book and an official validation book;
    test books are excluded. If only one volume/side is present (for example
    only `RisingGirl`), it falls back to a deterministic page-level split.
  - `books` requires the official book-disjoint split and fails if validation
    or training books are missing, or if unknown books are present.
  - `pages` forces a deterministic page-level split across all loaded pages.
- **Split integrity:** both strategies keep a page in at most one split. Book
  splits prevent same-volume pages from leaking across train and validation.
  For page-level splits, `--val-ratio` defaults to `0.2` and `--seed` to `42`.
- **Metrics:** after each epoch the model is evaluated on the held-out pages.
  Reported metrics are single-class box mAP@0.5, mAP@0.75, mAP@0.5:0.95 over
  IoU thresholds 0.50:0.05:0.95, and precision/recall/F1 at
  `--score-threshold` (default `0.3`). The best adapter by validation
  mAP@0.5:0.95 (ties broken by mAP@0.5, then F1) is saved to the output
  directory together with `val_metrics.json` containing the metric history.
- **Target/metric alignment:** Ground truth is the bounding box of each
  annotated polygon in the original page's pixel coordinates. Validation and
  evaluation use original-resolution, unflipped pages; the processor's
  aspect-preserving resize is the only resize, and post-processing maps
  predictions back to the original image size before matching against those
  same GT boxes. Training uses the same original-resolution coordinate system
  (with horizontal-flip augmentation only), so loss targets, post-processed
  boxes, and metric targets all share one coordinate space.

The adapter-only checkpoint does not contain the swapped text-encoder weights:
when reloading it, reconstruct the model with the same
`load_multilingual_gdino()`/`swap_text_encoder()` call before loading the
adapter. The loss is a simplified Hungarian-matching criterion rather than the
official Grounding DINO loss, so treat this as a starting point rather than a
validated training recipe.

### Tests

```bash
pytest -q
```

The test suite covers XML parsing, dataset filtering/collation, transform
alignment, GIoU/Hungarian matching, coordinate conversion and loss behaviour,
inference helpers, and annotation plotting. Tests use synthetic data only and
do not require downloading model weights. CI runs the same suite on CPU.

## Limitations

- Full COO covers 109 books, but a local Manga109s release may only contain a
  subset of the official split books (the 2023-12-07 copy has 87 books: 74
  train / 7 val / 6 test). The test books are excluded from the training and
  validation dataloaders; evaluate them explicitly for held-out test numbers.
- Unannotated (zero-box) pages are filtered out by the dataset, so false
  positives on blank pages are not currently scored.
- Metrics evaluate axis-aligned boxes (the bounding box of each polygon), not
  polygon IoU.
- The LoRA training prototype uses a simplified classification loss and has not
  been validated for convergence or detection quality on the scaled dataset.
- No pretrained weights or model checkpoints are stored in the repository.
- The dataset is not included, so examples and tests requiring real pages must
  be run with a locally obtained licensed copy. Manga109 images also carry a
  research license that restricts redistribution of pages.

## License

Source code and documentation in this repository are released under the
[MIT License](LICENSE). That license does **not** apply to the excluded
`data/` dataset, which remains under its own creative license.
