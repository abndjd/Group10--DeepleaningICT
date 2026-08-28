from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from src.models.phobert import (
    PhoBertCollator,
    load_m1_datasets,
    resolve_device,
    segment_text,
    select_smoke_indices,
    sha256_file,
)


FROZEN_SHA256 = "5dc108e1b78453fc929d9a6a34885aa00baffe57c6fb5f62daaf945f7345431b"


class RecordingTokenizer:
    def __init__(self):
        self.last_texts = None
        self.last_options = None

    def __call__(self, texts, **options):
        self.last_texts = texts
        self.last_options = options
        batch_size = len(texts)
        return {
            "input_ids": torch.ones((batch_size, 3), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, 3), dtype=torch.long),
        }


def write_csv(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "m1.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_m1_datasets_preserves_frozen_splits(tmp_path):
    path = write_csv(
        tmp_path,
        [
            {"type": "train", "Comment": "train zero", "Label": 0, "SpamLabel": 0},
            {"type": "train", "Comment": "train one", "Label": 1, "SpamLabel": 1},
            {"type": "dev", "Comment": "dev two", "Label": 1, "SpamLabel": 2},
            {"type": "test", "Comment": "test three", "Label": 1, "SpamLabel": 3},
        ],
    )

    datasets = load_m1_datasets(path)

    assert list(datasets) == ["train", "dev"]
    assert datasets["train"][0]["text"] == "train zero"
    assert datasets["dev"][0]["SpamLabel"] == 2


def test_load_m1_datasets_rejects_test_as_tuning_split(tmp_path):
    path = write_csv(
        tmp_path,
        [{"type": "test", "Comment": "held out", "Label": 1, "SpamLabel": 3}],
    )

    with pytest.raises(ValueError, match="test split is held out"):
        load_m1_datasets(path, allowed_splits=("test",))


def test_load_m1_datasets_rejects_invalid_spam_label(tmp_path):
    path = write_csv(
        tmp_path,
        [
            {"type": "train", "Comment": "bad label", "Label": 1, "SpamLabel": 4},
            {"type": "dev", "Comment": "valid", "Label": 0, "SpamLabel": 0},
        ],
    )

    with pytest.raises(ValueError, match="SpamLabel must contain only"):
        load_m1_datasets(path)


def test_select_smoke_indices_is_seeded_and_covers_present_classes():
    dataset = SimpleNamespace(spam_labels=[0, 0, 1, 1, 2, 2, 3, 3])

    first = select_smoke_indices(dataset, limit=4, seed=42)
    second = select_smoke_indices(dataset, limit=4, seed=42)

    assert first == second
    assert {dataset.spam_labels[index] for index in first} == {0, 1, 2, 3}


def test_select_smoke_indices_rejects_limit_too_small_for_classes():
    dataset = SimpleNamespace(spam_labels=[0, 1, 2, 3])

    with pytest.raises(ValueError, match="too small to cover"):
        select_smoke_indices(dataset, limit=3, seed=42)


def test_frozen_file_matches_locked_hash():
    path = Path("data/processed/ViSpamReviews_Co_Type.csv")

    assert sha256_file(path) == FROZEN_SHA256


def test_segment_text_none_preserves_text():
    assert segment_text("Áo rất đẹp", mode="none") == "Áo rất đẹp"


def test_segment_text_rejects_unknown_mode():
    with pytest.raises(ValueError, match="unsupported segmentation mode"):
        segment_text("Áo rất đẹp", mode="unknown")


def test_collator_emits_model_fields_and_spam_labels():
    tokenizer = RecordingTokenizer()
    collator = PhoBertCollator(
        tokenizer=tokenizer,
        max_length=16,
        segmentation_mode="none",
    )

    batch = collator(
        [
            {"text": "bình thường", "SpamLabel": 0},
            {"text": "quảng cáo", "SpamLabel": 2},
        ]
    )

    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert batch["labels"].tolist() == [0, 2]
    assert tokenizer.last_texts == ["bình thường", "quảng cáo"]
    assert tokenizer.last_options == {
        "padding": True,
        "truncation": True,
        "max_length": 16,
        "return_tensors": "pt",
    }


def test_resolve_device_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")
