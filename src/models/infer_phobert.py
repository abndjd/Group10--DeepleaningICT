"""Restore a Week 1 PhoBERT checkpoint and run four-class inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import yaml

from src.models.phobert import resolve_device, segment_text


class PhoBertPredictor:
    """Apply the checkpoint's exact segmentation/tokenization policy."""

    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        max_length: int,
        segmentation_mode: str,
    ):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.segmentation_mode = segmentation_mode

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[dict]:
        if not texts or any(
            not isinstance(text, str) or not text.strip() for text in texts
        ):
            raise ValueError("texts must contain non-empty strings")
        segmented = [
            segment_text(text, self.segmentation_mode) for text in texts
        ]
        encoded = self.tokenizer(
            segmented,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        model_inputs = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        start = time.perf_counter()
        logits = self.model(**model_inputs).logits
        inference_time_ms = (time.perf_counter() - start) * 1000
        if logits.ndim != 2 or logits.shape[1] != 4:
            raise RuntimeError(f"checkpoint must return four logits, got {tuple(logits.shape)}")
        probabilities = torch.softmax(logits, dim=-1).cpu().tolist()
        per_item_ms = inference_time_ms / len(texts)
        return [
            {
                "text": text,
                "predicted_label": int(max(range(4), key=probs.__getitem__)),
                "probabilities": probs,
                "inference_time_ms": per_item_ms,
            }
            for text, probs in zip(texts, probabilities)
        ]


def load_predictor(
    checkpoint_dir: str | Path,
    device_name: str = "auto",
) -> PhoBertPredictor:
    """Load model, tokenizer, and input policy from one checkpoint directory."""

    checkpoint = Path(checkpoint_dir)
    config_path = checkpoint / "resolved_config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"checkpoint config not found: {config_path}")
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("checkpoint config must be a YAML mapping")
    missing = {"max_length", "segmentation"} - set(config)
    if missing:
        raise ValueError(f"checkpoint config is missing: {sorted(missing)}")
    device = resolve_device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    if model.config.num_labels != 4:
        raise ValueError("checkpoint is not a four-class model")
    return PhoBertPredictor(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=int(config["max_length"]),
        segmentation_mode=str(config["segmentation"]),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run four-class inference from a saved PhoBERT checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        default="outputs/phobert_smoke/checkpoint",
        help="Directory created by train_phobert.py.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="One Vietnamese review to classify.")
    source.add_argument(
        "--input-file",
        help="UTF-8 text file containing one review per non-empty line.",
    )
    parser.add_argument("--output-file", help="Optional JSON output path.")
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Inference device; auto prefers CUDA, then MPS, then CPU.",
    )
    return parser.parse_args(argv)


def _read_texts(args: argparse.Namespace) -> list[str]:
    if args.text is not None:
        return [args.text]
    lines = Path(args.input_file).read_text(encoding="utf-8").splitlines()
    texts = [line.strip() for line in lines if line.strip()]
    if not texts:
        raise ValueError("input file contains no non-empty reviews")
    return texts


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    predictor = load_predictor(args.checkpoint, args.device)
    results = predictor.predict(_read_texts(args))
    rendered = json.dumps(results, ensure_ascii=False, indent=2)
    if args.output_file:
        Path(args.output_file).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
