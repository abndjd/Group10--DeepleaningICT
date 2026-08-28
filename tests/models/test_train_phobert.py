import csv
import json
import math
from types import SimpleNamespace

import pytest
import torch

from src.models.train_phobert import (
    REQUIRED_LOG_COLUMNS,
    evaluate,
    load_config,
    train_one_epoch,
    write_run_artifacts,
)


class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Linear(3, 4)

    def forward(self, input_ids, attention_mask, labels=None):
        logits = self.classifier(input_ids.float() * attention_mask.float())
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(logits, labels)
        return SimpleNamespace(loss=loss, logits=logits)


def tiny_loader():
    return [
        {
            "input_ids": torch.tensor([[1, 2, 3], [3, 2, 1]]),
            "attention_mask": torch.ones((2, 3), dtype=torch.long),
            "labels": torch.tensor([0, 3]),
        },
        {
            "input_ids": torch.tensor([[2, 1, 2], [1, 3, 1]]),
            "attention_mask": torch.ones((2, 3), dtype=torch.long),
            "labels": torch.tensor([1, 2]),
        },
    ]


def test_train_one_epoch_performs_backward_and_optimizer_steps():
    torch.manual_seed(42)
    model = TinyClassifier()
    loader = tiny_loader()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    before = model.classifier.weight.detach().clone()

    loss, optimizer_steps = train_one_epoch(
        model, loader, optimizer, torch.device("cpu")
    )

    assert math.isfinite(loss)
    assert optimizer_steps == len(loader)
    assert not torch.equal(before, model.classifier.weight.detach())


def test_train_one_epoch_honors_max_batches():
    model = TinyClassifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)

    _, optimizer_steps = train_one_epoch(
        model,
        tiny_loader(),
        optimizer,
        torch.device("cpu"),
        max_batches=1,
    )

    assert optimizer_steps == 1


def test_evaluate_returns_four_class_macro_f1_without_gradients():
    result = evaluate(TinyClassifier(), tiny_loader(), torch.device("cpu"))

    assert set(result) == {"val_loss", "val_macro_f1", "predictions", "labels"}
    assert 0.0 <= result["val_macro_f1"] <= 1.0
    assert len(result["predictions"]) == len(result["labels"]) == 4


def test_load_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model_name: example\nunknown_option: true\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(path)


def test_write_run_artifacts_has_required_week1_fields(tmp_path):
    row = {
        "train_loss": 1.2,
        "val_loss": 1.1,
        "val_macro_f1": 0.25,
        "epoch": 1,
        "learning_rate": 2e-5,
        "batch_size": 2,
        "max_length": 128,
        "runtime": 3.5,
        "GPU": "none",
    }
    metrics = {"optimizer_steps": 2, "best_val_macro_f1": 0.25}

    write_run_artifacts(tmp_path, [row], metrics, {"batch_size": 2})

    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    with (tmp_path / "training_log.csv").open(newline="", encoding="utf-8") as stream:
        columns = csv.DictReader(stream).fieldnames
    assert saved["optimizer_steps"] == 2
    assert columns == REQUIRED_LOG_COLUMNS
    assert (tmp_path / "resolved_config.yaml").exists()
    assert b"\r\n" not in (tmp_path / "training_log.csv").read_bytes()
