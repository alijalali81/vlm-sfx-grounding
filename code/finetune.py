"""LoRA fine-tuning prototype for Grounding DINO on manga onomatopoeia."""

import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader

from annotations import parse_annotation
from data_split import split_pages
from evaluate import evaluate_model
from gdino_loss import GroundingDINOLoss, build_targets
from gdino_utils import resolve_device
from gdino_wrapper import GroundingDINOWrapper
from mangadataloader import MangaOnomatopoeiaDataset, detection_collate_fn
from matcher import HungarianMatcher
from text_encoder import (
    DEFAULT_MODEL_ID,
    DEFAULT_TEXT_ENCODER,
    load_multilingual_gdino,
)
from transforms import DetectionTransforms


def _ensure_input_embeddings_api(model):
    """Expose the text backbone embeddings for PEFT's weight-tying check.

    Transformers 5 does not auto-implement ``get_input_embeddings`` for
    Grounding DINO, but PEFT queries it during adapter injection.
    """
    try:
        model.get_input_embeddings()
        return model
    except (AttributeError, NotImplementedError) as exc:
        text_backbone = getattr(getattr(model, "model", None), "text_backbone", None)
        if text_backbone is None or not hasattr(
            text_backbone, "get_input_embeddings"
        ):
            raise exc
        model.get_input_embeddings = lambda: text_backbone.get_input_embeddings()
        return model


def create_lora_model(
    gdino: GroundingDINOWrapper,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.1,
    target_modules: str = "all-linear",
):
    """Wrap a Grounding DINO model with LoRA adapters."""
    lora_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=target_modules,
        task_type=None,
    )
    _ensure_input_embeddings_api(gdino.model)
    lora_model = get_peft_model(gdino.model, lora_config)
    if hasattr(lora_model, "print_trainable_parameters"):
        lora_model.print_trainable_parameters()
    return lora_model


def train_lora(
    loader: DataLoader,
    num_epochs: int = 5,
    lr: float = 1e-4,
    device: str | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    text_encoder_id: str = DEFAULT_TEXT_ENCODER,
    output_dir: str | Path = "gdino_lora_adapter",
    val_loader: DataLoader | None = None,
    score_threshold: float = 0.3,
):
    device = resolve_device(device)

    model, processor = load_multilingual_gdino(
        model_id=model_id,
        text_encoder_id=text_encoder_id,
    )
    gdino = GroundingDINOWrapper(model, processor, device=device)

    gdino.model = create_lora_model(gdino).to(device)

    matcher = HungarianMatcher(cost_bbox=1.0, cost_giou=2.0)
    loss_fn = GroundingDINOLoss(matcher)

    trainable_params = [p for p in gdino.model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=lr)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_score = None
    best_metrics = None
    best_epoch = 0
    history = []

    for epoch in range(num_epochs):
        gdino.model.train()
        total_loss = 0.0
        count = 0

        for batch in loader:
            outputs = gdino.forward(batch)
            targets = build_targets(batch, device)

            loss = loss_fn(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            count += 1

        avg_loss = total_loss / max(count, 1)
        epoch_record = {"epoch": epoch + 1, "train_loss": avg_loss}
        message = f"[LoRA] Epoch {epoch + 1}/{num_epochs} - train loss: {avg_loss:.4f}"

        if val_loader is not None:
            metrics = evaluate_model(
                gdino,
                val_loader,
                score_threshold=score_threshold,
            )
            map50 = metrics.get("map50") or 0.0
            map50_95 = metrics["map50_95"]
            message += (
                f" - val mAP50: {map50:.4f}"
                f" - val mAP50-95: {map50_95:.4f}"
                f" - P/R/F1@{score_threshold:g}:"
                f" {metrics['precision']:.3f}/{metrics['recall']:.3f}/{metrics['f1']:.3f}"
            )
            epoch_record["val"] = metrics

            score_key = (map50_95, map50, metrics["f1"])
            if best_score is None or score_key > best_score:
                best_score = score_key
                best_metrics = metrics
                best_epoch = epoch + 1
                gdino.model.save_pretrained(output_dir)
        elif epoch == num_epochs - 1:
            gdino.model.save_pretrained(output_dir)

        history.append(epoch_record)
        print(message)

    if val_loader is not None and best_metrics is not None:
        payload = {
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "history": history,
        }
        (output_dir / "val_metrics.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        map50 = best_metrics.get("map50") or 0.0
        print(
            f"Best epoch {best_epoch}: val mAP50={map50:.4f}, "
            f"mAP50-95={best_metrics['map50_95']:.4f}"
        )

    print(f"Saved LoRA adapter to {output_dir}/")
    return gdino.model


def build_dataloaders(
    data_root: Path,
    batch_size: int = 2,
    num_workers: int = 0,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    """Build page-disjoint train/validation dataloaders.

    Training images use horizontal-flip augmentation and keep original
    resolution so processor resizing is the only resize.  Validation images
    are deterministic (no resize, no flip) with boxes in original-image
    pixels, matching post-processing and metric targets.
    """
    xml_path = data_root / "annotations" / "RisingGirl.xml"
    img_dir = data_root / "images" / "RisingGirl"

    pages = parse_annotation(xml_path)
    eligible = MangaOnomatopoeiaDataset(pages, img_dir, prompt_mode="category")
    if len(eligible) == 0:
        raise ValueError(
            f"No annotated pages found under {data_root}. "
            "Place the licensed dataset there before training."
        )

    train_pages, val_pages = split_pages(
        eligible.pages, val_ratio=val_ratio, seed=seed
    )

    train_dataset = MangaOnomatopoeiaDataset(
        pages=train_pages,
        img_dir=img_dir,
        transform=DetectionTransforms(resize=None, augment=True),
        prompt_mode="category",
    )
    val_dataset = MangaOnomatopoeiaDataset(
        pages=val_pages,
        img_dir=img_dir,
        transform=DetectionTransforms(resize=None, augment=False),
        prompt_mode="category",
    )

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
    )
    return train_loader, val_loader


def parse_args(argv=None):
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=root / "data",
        help="Directory containing annotations/ and images/ (gitignored).",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--text-encoder",
        default=DEFAULT_TEXT_ENCODER,
        help="BERT-compatible text encoder id (default: multilingual BERT).",
    )
    parser.add_argument("--output-dir", type=Path, default=root / "gdino_lora_adapter")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Fraction of annotated pages held out for validation (page-disjoint).",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.3,
        help="Score threshold for validation precision/recall/F1 reporting.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    try:
        train_loader, val_loader = build_dataloaders(
            args.data_root,
            batch_size=args.batch_size,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    except ValueError as exc:
        raise SystemExit(str(exc))

    print(
        f"Train pages: {len(train_loader.dataset)} | "
        f"Validation pages: {len(val_loader.dataset)}"
    )

    train_lora(
        loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        model_id=args.model_id,
        text_encoder_id=args.text_encoder,
        output_dir=args.output_dir,
        score_threshold=args.score_threshold,
    )


if __name__ == "__main__":
    main()
