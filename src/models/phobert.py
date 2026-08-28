"""Reusable PhoBERT data and model components.

The split and labels come from M1's shared ``SpamReviewDataset``.  This module
only adds model-specific sampling, segmentation, tokenization, and device
selection.
"""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import random

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.data_loader import SpamReviewDataset


FROZEN_SPLITS = ("train", "dev")
VALID_LABELS = {0, 1, 2, 3}


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest for a file without loading it all at once."""

    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_m1_datasets(
    csv_path: str | Path,
    allowed_splits: tuple[str, ...] = FROZEN_SPLITS,
) -> dict[str, SpamReviewDataset]:
    """Load train/dev through M1's dataset class without touching test."""

    if "test" in allowed_splits:
        raise ValueError("test split is held out and cannot be used for tuning")
    unsupported = set(allowed_splits) - set(FROZEN_SPLITS)
    if unsupported:
        raise ValueError(f"unsupported tuning splits: {sorted(unsupported)}")

    frame = pd.read_csv(csv_path)
    required = {"type", "Comment", "Label", "SpamLabel"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    try:
        labels = set(frame["SpamLabel"].astype(int))
    except (TypeError, ValueError) as error:
        raise ValueError("SpamLabel must contain only integer labels 0, 1, 2, 3") from error
    if not labels.issubset(VALID_LABELS):
        raise ValueError("SpamLabel must contain only integer labels 0, 1, 2, 3")

    datasets = {
        split: SpamReviewDataset(frame, split_name=split) for split in allowed_splits
    }
    empty = [name for name, dataset in datasets.items() if len(dataset) == 0]
    if empty:
        raise ValueError(f"empty frozen split: {empty}")
    return datasets


def select_smoke_indices(
    dataset: SpamReviewDataset,
    limit: int | None,
    seed: int,
) -> list[int]:
    """Select a deterministic within-split sample covering every present class."""

    total = len(dataset.spam_labels)
    if limit is None or limit >= total:
        return list(range(total))
    if limit <= 0:
        raise ValueError("sample limit must be positive")

    by_label: dict[int, list[int]] = defaultdict(list)
    for index, label in enumerate(dataset.spam_labels):
        by_label[int(label)].append(index)
    if limit < len(by_label):
        raise ValueError("sample limit is too small to cover present classes")

    rng = random.Random(seed)
    selected = [rng.choice(by_label[label]) for label in sorted(by_label)]
    selected_set = set(selected)
    remaining = [index for index in range(total) if index not in selected_set]
    selected.extend(rng.sample(remaining, limit - len(selected)))
    return sorted(selected)


def segment_text(text: str, mode: str) -> str:
    """Apply the configured PhoBERT word-segmentation policy."""

    if mode == "none":
        return text
    if mode == "underthesea":
        from underthesea import word_tokenize

        return word_tokenize(text, format="text")
    raise ValueError(f"unsupported segmentation mode: {mode}")


class PhoBertCollator:
    """Dynamically tokenize and pad M1 dataset examples for PhoBERT."""

    def __init__(self, tokenizer, max_length: int, segmentation_mode: str):
        if max_length <= 0:
            raise ValueError("max_length must be positive")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.segmentation_mode = segmentation_mode

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        texts = [
            segment_text(item["text"], self.segmentation_mode) for item in examples
        ]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": torch.tensor(
                [item["SpamLabel"] for item in examples], dtype=torch.long
            ),
        }


def resolve_device(requested: str) -> torch.device:
    """Resolve auto/CUDA/MPS/CPU without silently ignoring explicit requests."""

    normalized = requested.lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if normalized == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is unavailable")
    if normalized not in {"cuda", "mps", "cpu"}:
        raise ValueError(f"unsupported device: {requested}")
    return torch.device(normalized)


def build_tokenizer(model_name: str):
    """Load the tokenizer saved with the requested PhoBERT checkpoint."""

    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def build_model(model_name: str, num_labels: int = 4):
    """Load PhoBERT with a four-logit sequence-classification head."""

    if num_labels != 4:
        raise ValueError("the main task requires exactly four labels")
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={index: str(index) for index in range(num_labels)},
        label2id={str(index): index for index in range(num_labels)},
    )
