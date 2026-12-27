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

- `annotations.py` — parses polygon-level XML annotations into page records.
- `mangadataloader.py` — PyTorch dataset, polygon-to-bbox conversion, and
  **label-free** prompt templates (`category`, `generic`, `japanese`).
  Ground-truth label text is never placed in prompts.
- `text_encoder.py` — swaps Grounding DINO's English-only BERT text encoder for
  a multilingual BERT encoder (`bert-base-multilingual-cased` by default),
  rebuilds the processor with the matching tokenizer, and updates phrase
  delimiters.
- `transforms.py` — horizontal-flip augmentation and optional aspect-preserving
  resize that keeps boxes and polygons aligned. Training and validation use
  original-resolution images and let the Grounding DINO processor resize once.
- `data_split.py` — deterministic, page-disjoint train/validation split.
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

The manga pages and annotations are third-party material distributed under a
separate creative license. **They are not redistributed in this repository.**
The `data/` directory is gitignored (apart from `data/README.md`), and notebook
outputs were cleared so embedded page renderings are not committed either.

To run the examples locally, place a licensed copy at:

```text
data/
├── annotations/
│   └── RisingGirl.xml
└── images/
    └── RisingGirl/
        ├── 000.jpg
        ├── 001.jpg
        └── ...
```

See [`data/README.md`](data/README.md) for the annotation/image schema.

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
python code/imageplot.py --page-index 3 --output annotated.png
```

Omit `--output` to display the page interactively with matplotlib. The default
data root is `./data`; override it with `--data-root`.

### Inspect a dataset sample

```bash
PYTHONPATH=code python - <<'PY'
from annotations import parse_annotation
from mangadataloader import MangaOnomatopoeiaDataset, detection_collate_fn

pages = parse_annotation("data/annotations/RisingGirl.xml")
dataset = MangaOnomatopoeiaDataset(
    pages, "data/images/RisingGirl", prompt_mode="category"
)
sample = dataset[0]
print(sample["page_index"], sample["labels"], sample["prompt"])
print(sample["boxes"].shape)
PY
```

### LoRA fine-tuning (experimental)

```bash
python code/finetune.py --data-root data --epochs 5 --batch-size 2 --val-ratio 0.2 --seed 42
```

This downloads `IDEA-Research/grounding-dino-base` and
`bert-base-multilingual-cased` from Hugging Face, swaps the text encoder for
the multilingual BERT model, wraps its linear layers with LoRA adapters, and
saves the adapter to `gdino_lora_adapter/`. Use `--text-encoder` to choose a
different BERT-compatible encoder. Devices are auto-detected in the order
CUDA → MPS → CPU, so the prototype also runs on Apple Silicon; a CUDA GPU is
still recommended for real training runs.

### Split, validation metrics, and coordinate alignment

- **Split:** annotated pages are split deterministically (seeded, page-level)
  into train and validation sets; a page is never in both. `--val-ratio`
  defaults to `0.2` and `--seed` defaults to `42`.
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

- Only one annotated sample volume (`RisingGirl`) is referenced; validation is
  a page-level split within that single volume, so results do not measure
  cross-volume generalization. Unannotated (zero-box) pages are filtered out
  by the dataset, so false positives on blank pages are not currently scored.
- Metrics evaluate axis-aligned boxes (the bounding box of each polygon), not
  polygon IoU.
- The LoRA training prototype uses a simplified classification loss and has not
  been validated for convergence or detection quality.
- No pretrained weights or model checkpoints are stored in the repository.
- The dataset is not included, so examples and tests requiring real pages must
  be run with a locally obtained licensed copy.

## License

Source code and documentation in this repository are released under the
[MIT License](LICENSE). That license does **not** apply to the excluded
`data/` dataset, which remains under its own creative license.
