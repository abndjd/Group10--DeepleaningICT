"""Train and validate the Week 1 four-class PhoBERT smoke pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from sklearn.metrics import f1_score
import torch
from torch.utils.data import DataLoader, Subset
import transformers
import yaml

from src.models.phobert import (
    PhoBertCollator,
    build_model,
    build_tokenizer,
    load_m1_datasets,
    resolve_device,
    select_smoke_indices,
    sha256_file,
)


REQUIRED_LOG_COLUMNS = [
    "train_loss",
    "val_loss",
    "val_macro_f1",
    "epoch",
    "learning_rate",
    "batch_size",
    "max_length",
    "runtime",
    "GPU",
]

CONFIG_KEYS = {
    "model_name",
    "data_path",
    "output_dir",
    "seed",
    "train_sample_limit",
    "dev_sample_limit",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "epochs",
    "max_length",
    "max_train_batches",
    "max_val_batches",
    "device",
    "segmentation",
    "num_workers",
}

REQUIRED_CONFIG_KEYS = {
    "model_name",
    "data_path",
    "output_dir",
    "seed",
    "batch_size",
    "learning_rate",
    "weight_decay",
    "epochs",
    "max_length",
    "device",
    "segmentation",
}


def load_config(path: str | Path) -> dict[str, Any]:
    """Read and validate the explicit YAML experiment configuration."""

    config_path = Path(path)
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("config must be a YAML mapping")
    unknown = set(config) - CONFIG_KEYS
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    missing = REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        raise ValueError(f"missing config keys: {sorted(missing)}")
    for key in ("batch_size", "epochs", "max_length"):
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("train_sample_limit", "dev_sample_limit", "max_train_batches", "max_val_batches"):
        value = config.get(key)
        if value is not None and (not isinstance(value, int) or value <= 0):
            raise ValueError(f"{key} must be null or a positive integer")
    return config


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch RNGs used by the smoke pipeline."""

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device) for name, tensor in batch.items()}


def train_one_epoch(
    model,
    loader,
    optimizer,
    device: torch.device,
    max_batches: int | None = None,
    losses_out: list[float] | None = None,
) -> tuple[float, int]:
    """Run forward, backward, and optimizer steps for one epoch."""

    model.train()
    total_loss = 0.0
    steps = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        optimizer.zero_grad(set_to_none=True)
        output = model(**move_batch(batch, device))
        if output.loss is None or not torch.isfinite(output.loss):
            raise RuntimeError("training produced a missing or non-finite loss")
        output.loss.backward()
        optimizer.step()
        loss_value = float(output.loss.detach().cpu())
        if losses_out is not None:
            losses_out.append(loss_value)
        total_loss += loss_value
        steps += 1
    if steps == 0:
        raise RuntimeError("training produced zero optimizer steps")
    return total_loss / steps, steps


@torch.no_grad()
def evaluate(
    model,
    loader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float | list[int]]:
    """Run held-out dev inference and return four-class Macro-F1."""

    model.eval()
    losses: list[float] = []
    predictions: list[int] = []
    labels: list[int] = []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        output = model(**move_batch(batch, device))
        if output.loss is None or not torch.isfinite(output.loss):
            raise RuntimeError("validation produced a missing or non-finite loss")
        losses.append(float(output.loss.detach().cpu()))
        predictions.extend(output.logits.argmax(dim=-1).cpu().tolist())
        labels.extend(batch["labels"].cpu().tolist())
    if not losses:
        raise RuntimeError("validation produced zero batches")
    return {
        "val_loss": sum(losses) / len(losses),
        "val_macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "predictions": predictions,
        "labels": labels,
    }


def write_run_artifacts(
    output_dir: str | Path,
    rows: list[dict[str, Any]],
    metrics: dict[str, Any],
    resolved_config: dict[str, Any],
) -> None:
    """Persist the stable Week 1 metric, log, and config schemas."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "training_log.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=REQUIRED_LOG_COLUMNS, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    (destination / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (destination / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def describe_accelerator(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple Metal Performance Shaders (unified memory)"
    return "none (CPU)"


def collect_environment(device: torch.device) -> dict[str, Any]:
    return {
        "execution_environment": "local",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(device),
        "GPU": describe_accelerator(device),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ),
    }


def _save_checkpoint(model, tokenizer, checkpoint_dir: Path, config: dict) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint_dir)
    (checkpoint_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    (checkpoint_dir / "label_mapping.json").write_text(
        json.dumps({str(index): index for index in range(4)}, indent=2),
        encoding="utf-8",
    )


def run_training(config: dict[str, Any]) -> dict[str, Any]:
    """Execute a complete train/dev smoke run and save the best dev checkpoint."""

    seed_everything(int(config["seed"]))
    device = resolve_device(str(config["device"]))
    environment = collect_environment(device)
    data_path = Path(config["data_path"])
    datasets = load_m1_datasets(data_path)
    train_indices = select_smoke_indices(
        datasets["train"], config.get("train_sample_limit"), int(config["seed"])
    )
    dev_indices = select_smoke_indices(
        datasets["dev"], config.get("dev_sample_limit"), int(config["seed"])
    )

    tokenizer = build_tokenizer(str(config["model_name"]))
    collator = PhoBertCollator(
        tokenizer,
        max_length=int(config["max_length"]),
        segmentation_mode=str(config["segmentation"]),
    )
    generator = torch.Generator().manual_seed(int(config["seed"]))
    train_loader = DataLoader(
        Subset(datasets["train"], train_indices),
        batch_size=int(config["batch_size"]),
        shuffle=True,
        generator=generator,
        num_workers=int(config.get("num_workers", 0)),
        collate_fn=collator,
    )
    dev_loader = DataLoader(
        Subset(datasets["dev"], dev_indices),
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config.get("num_workers", 0)),
        collate_fn=collator,
    )

    model = build_model(str(config["model_name"]), num_labels=4).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    output_dir = Path(config["output_dir"])
    checkpoint_dir = output_dir / "checkpoint"
    start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    batch_losses: list[float] = []
    best_macro_f1 = -1.0
    best_epoch = 0
    total_optimizer_steps = 0

    for epoch_index in range(int(config["epochs"])):
        train_loss, optimizer_steps = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            max_batches=config.get("max_train_batches"),
            losses_out=batch_losses,
        )
        total_optimizer_steps += optimizer_steps
        validation = evaluate(
            model,
            dev_loader,
            device,
            max_batches=config.get("max_val_batches"),
        )
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "train_loss": train_loss,
                "val_loss": validation["val_loss"],
                "val_macro_f1": validation["val_macro_f1"],
                "epoch": epoch_index + 1,
                "learning_rate": config["learning_rate"],
                "batch_size": config["batch_size"],
                "max_length": config["max_length"],
                "runtime": elapsed,
                "GPU": environment["GPU"],
            }
        )
        if float(validation["val_macro_f1"]) > best_macro_f1:
            best_macro_f1 = float(validation["val_macro_f1"])
            best_epoch = epoch_index + 1
            _save_checkpoint(model, tokenizer, checkpoint_dir, config)

    runtime_seconds = time.perf_counter() - start
    processed_train_samples = min(
        len(train_indices),
        (config.get("max_train_batches") or len(train_loader))
        * int(config["batch_size"]),
    )
    metrics = {
        "status": "smoke_test_complete",
        "task": "SpamLabel_4_class",
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_macro_f1,
        "final_train_loss": rows[-1]["train_loss"],
        "final_val_loss": rows[-1]["val_loss"],
        "first_batch_loss": batch_losses[0],
        "last_batch_loss": batch_losses[-1],
        "loss_decreased_across_smoke": batch_losses[-1] < batch_losses[0],
        "optimizer_steps": total_optimizer_steps,
        "forward_pass": True,
        "backward_pass": True,
        "validation_inference": True,
        "runtime_seconds": runtime_seconds,
        "dataset_path": str(data_path),
        "dataset_sha256": sha256_file(data_path),
        "frozen_split_counts": {
            "train": len(datasets["train"]),
            "dev": len(datasets["dev"]),
        },
        "smoke_sample_counts": {
            "train": len(train_indices),
            "dev": len(dev_indices),
        },
        "processed_train_samples": processed_train_samples,
        "seed": int(config["seed"]),
        "environment": environment,
    }
    write_run_artifacts(output_dir, rows, metrics, config)
    tokenizer_info = {
        "model_name": config["model_name"],
        "tokenizer_class": tokenizer.__class__.__name__,
        "vocab_size": len(tokenizer),
        "max_length": config["max_length"],
        "segmentation": config["segmentation"],
        "padding": "dynamic_per_batch",
        "truncation": True,
    }
    (output_dir / "tokenizer_info.json").write_text(
        json.dumps(tokenizer_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a four-class PhoBERT smoke model on M1's frozen train/dev splits."
    )
    parser.add_argument(
        "--config",
        default="configs/phobert_base.yaml",
        help="Path to the YAML experiment config.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    metrics = run_training(config)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
