from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.models.phobert import load_m1_datasets, select_smoke_indices, sha256_file


FROZEN_SHA256 = "5dc108e1b78453fc929d9a6a34885aa00baffe57c6fb5f62daaf945f7345431b"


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
