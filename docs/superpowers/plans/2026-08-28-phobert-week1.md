# PhoBERT Week 1 Smoke Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a reproducible PhoBERT four-class smoke pipeline that uses M1's frozen splits, trains and validates end to end, restores a checkpoint for inference, and records the Week 1 environment and run artifacts.

**Architecture:** Reuse M1's `SpamReviewDataset` as the split/label source, wrap it with PhoBERT-specific segmentation and token collation, and use a transparent PyTorch training loop around `AutoModelForSequenceClassification`. Keep all run choices in YAML and use one checkpoint contract for both training and inference.

**Tech Stack:** Python 3.11, PyTorch, Hugging Face Transformers, underthesea, pandas, scikit-learn, PyYAML, pytest, Git LFS.

**Spec:** `docs/superpowers/specs/2026-08-28-phobert-week1-design.md`

## Global Constraints

- The frozen source is `data/processed/ViSpamReviews_Co_Type.csv`, with 19,757 parsed rows and SHA-256 `5dc108e1b78453fc929d9a6a34885aa00baffe57c6fb5f62daaf945f7345431b`.
- Keep `data/processed/vispamreviews_clean.csv` unchanged.
- Use `Comment` and four-class `SpamLabel`; never create new splits or alter labels.
- Training may load only `train` and `dev`; it must reject `test` as a tuning split.
- The checked-in config uses `vinai/phobert-base-v2` and `underthesea` word segmentation.
- Checkpoint selection uses dev Macro-F1 only; no Week 1 test metric is computed.
- Work only on `m3/week1-phobert`; do not merge into `main`.

---

## File Map

- `src/models/phobert.py`: frozen split adapter, deterministic smoke sampling, segmentation, token collator, model/device construction.
- `src/models/train_phobert.py`: YAML config, training/evaluation loops, metric and artifact persistence, CLI.
- `src/models/infer_phobert.py`: checkpoint restoration, batch prediction API, CLI.
- `configs/phobert_base.yaml`: default smoke configuration.
- `tests/models/test_phobert.py`: data, sampling, segmentation, collator, and device behaviors.
- `tests/models/test_train_phobert.py`: optimization, evaluation, and artifact schemas.
- `tests/models/test_infer_phobert.py`: restored inference and probability contract.
- `docs/phobert_setup.md`: M2 runbook and compute plan.
- `requirements-phobert.txt`: pinned-compatible dependency ranges.
- `outputs/phobert_smoke/`: measured metrics, log, tokenizer metadata, resolved config, and checkpoint.

### Task 1: Frozen M1 Data Contract and Deterministic Smoke Sampling

**Files:**
- Copy: `/Users/mathew/Downloads/ViSpamReviews_Co_Type.csv` -> `data/processed/ViSpamReviews_Co_Type.csv`
- Create: `tests/models/test_phobert.py`
- Create: `src/models/phobert.py`
- Create: `src/models/__init__.py`
- Create: `requirements-phobert.txt`

**Interfaces:**
- Consumes: `src.data.data_loader.SpamReviewDataset(df: pandas.DataFrame, split_name: str)`.
- Produces: `load_m1_datasets(csv_path: str | Path, allowed_splits: tuple[str, ...] = ("train", "dev")) -> dict[str, SpamReviewDataset]`.
- Produces: `select_smoke_indices(dataset: SpamReviewDataset, limit: int | None, seed: int) -> list[int]`.
- Produces: `sha256_file(path: str | Path) -> str`.

- [ ] **Step 1: Copy and verify the frozen file without transforming it**

Run:

```bash
cp /Users/mathew/Downloads/ViSpamReviews_Co_Type.csv data/processed/ViSpamReviews_Co_Type.csv
shasum -a 256 data/processed/ViSpamReviews_Co_Type.csv
```

Expected: hash `5dc108e1b78453fc929d9a6a34885aa00baffe57c6fb5f62daaf945f7345431b`.

- [ ] **Step 2: Write failing data-contract tests**

```python
def test_load_m1_datasets_preserves_frozen_splits(tmp_path):
    path = write_csv(tmp_path, [
        {"type": "train", "Comment": "train zero", "Label": 0, "SpamLabel": 0},
        {"type": "train", "Comment": "train one", "Label": 1, "SpamLabel": 1},
        {"type": "dev", "Comment": "dev two", "Label": 1, "SpamLabel": 2},
        {"type": "test", "Comment": "test three", "Label": 1, "SpamLabel": 3},
    ])
    datasets = load_m1_datasets(path)
    assert list(datasets) == ["train", "dev"]
    assert datasets["train"][0]["text"] == "train zero"
    assert datasets["dev"][0]["SpamLabel"] == 2


def test_load_m1_datasets_rejects_test_as_tuning_split(tmp_path):
    path = write_csv(tmp_path, [
        {"type": "test", "Comment": "held out", "Label": 1, "SpamLabel": 3},
    ])
    with pytest.raises(ValueError, match="test split is held out"):
        load_m1_datasets(path, allowed_splits=("test",))


def test_select_smoke_indices_is_seeded_and_covers_present_classes():
    dataset = SimpleNamespace(spam_labels=[0, 0, 1, 1, 2, 2, 3, 3])
    first = select_smoke_indices(dataset, limit=4, seed=42)
    second = select_smoke_indices(dataset, limit=4, seed=42)
    assert first == second
    assert {dataset.spam_labels[index] for index in first} == {0, 1, 2, 3}
```

- [ ] **Step 3: Run the tests and verify RED**

Run: `python -m pytest tests/models/test_phobert.py -v`

Expected: collection fails because `src.models.phobert` does not exist.

- [ ] **Step 4: Implement the minimal frozen-data functions**

```python
FROZEN_SPLITS = ("train", "dev")
VALID_LABELS = {0, 1, 2, 3}


def load_m1_datasets(csv_path, allowed_splits=FROZEN_SPLITS):
    if "test" in allowed_splits:
        raise ValueError("test split is held out and cannot be used for tuning")
    frame = pd.read_csv(csv_path)
    required = {"type", "Comment", "SpamLabel"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    if not set(frame["SpamLabel"].astype(int)).issubset(VALID_LABELS):
        raise ValueError("SpamLabel must contain only 0, 1, 2, 3")
    datasets = {split: SpamReviewDataset(frame, split) for split in allowed_splits}
    empty = [name for name, dataset in datasets.items() if len(dataset) == 0]
    if empty:
        raise ValueError(f"empty frozen split: {empty}")
    return datasets


def select_smoke_indices(dataset, limit, seed):
    total = len(dataset)
    if limit is None or limit >= total:
        return list(range(total))
    if limit <= 0:
        raise ValueError("sample limit must be positive")
    by_label = defaultdict(list)
    for index, label in enumerate(dataset.spam_labels):
        by_label[int(label)].append(index)
    if limit < len(by_label):
        raise ValueError("sample limit is too small to cover present classes")
    rng = random.Random(seed)
    selected = [rng.choice(by_label[label]) for label in sorted(by_label)]
    remaining = [index for index in range(total) if index not in set(selected)]
    selected.extend(rng.sample(remaining, limit - len(selected)))
    return sorted(selected)
```

- [ ] **Step 5: Run tests and verify GREEN**

Run: `python -m pytest tests/models/test_phobert.py -v`

Expected: all Task 1 tests pass.

- [ ] **Step 6: Verify the real frozen counts through the adapter**

Run:

```bash
python -c "from src.models.phobert import load_m1_datasets; d=load_m1_datasets('data/processed/ViSpamReviews_Co_Type.csv'); print(len(d['train']), len(d['dev']))"
```

Expected: `14247 1577`.

- [ ] **Step 7: Commit Task 1**

```bash
git add data/processed/ViSpamReviews_Co_Type.csv requirements-phobert.txt src/models tests/models/test_phobert.py
git commit -m "feat: add frozen M1 PhoBERT data contract"
```

### Task 2: PhoBERT Segmentation, Token Collation, Model, and Device Selection

**Files:**
- Modify: `tests/models/test_phobert.py`
- Modify: `src/models/phobert.py`

**Interfaces:**
- Consumes: `SpamReviewDataset` and the index list from Task 1.
- Produces: `segment_text(text: str, mode: str) -> str`.
- Produces: `PhoBertCollator(tokenizer, max_length: int, segmentation_mode: str)` callable returning `dict[str, torch.Tensor]`.
- Produces: `resolve_device(requested: str) -> torch.device`.
- Produces: `build_model(model_name: str, num_labels: int = 4)`.

- [ ] **Step 1: Write failing segmentation and collator tests**

```python
def test_segment_text_none_preserves_text():
    assert segment_text("Áo rất đẹp", mode="none") == "Áo rất đẹp"


def test_collator_emits_model_fields_and_spam_labels():
    tokenizer = RecordingTokenizer()
    collator = PhoBertCollator(tokenizer, max_length=16, segmentation_mode="none")
    batch = collator([
        {"text": "bình thường", "SpamLabel": 0},
        {"text": "quảng cáo", "SpamLabel": 2},
    ])
    assert set(batch) == {"input_ids", "attention_mask", "labels"}
    assert batch["labels"].tolist() == [0, 2]
    assert tokenizer.last_options == {
        "padding": True, "truncation": True, "max_length": 16,
        "return_tensors": "pt",
    }


def test_resolve_device_rejects_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")
```

- [ ] **Step 2: Run the new tests and verify RED**

Run: `python -m pytest tests/models/test_phobert.py -v`

Expected: failures name the missing `segment_text`, `PhoBertCollator`, and `resolve_device` behaviors.

- [ ] **Step 3: Implement segmentation, collation, device, and model construction**

```python
def segment_text(text, mode):
    if mode == "none":
        return text
    if mode == "underthesea":
        from underthesea import word_tokenize
        return word_tokenize(text, format="text")
    raise ValueError(f"unsupported segmentation mode: {mode}")


class PhoBertCollator:
    def __init__(self, tokenizer, max_length, segmentation_mode):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.segmentation_mode = segmentation_mode

    def __call__(self, examples):
        texts = [segment_text(item["text"], self.segmentation_mode) for item in examples]
        encoded = self.tokenizer(
            texts, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": torch.tensor([item["SpamLabel"] for item in examples], dtype=torch.long),
        }


def resolve_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is unavailable")
    return torch.device(requested)


def build_model(model_name, num_labels=4):
    return AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={index: str(index) for index in range(num_labels)},
        label2id={str(index): index for index in range(num_labels)},
    )
```

- [ ] **Step 4: Run Task 2 tests and the full unit file**

Run: `python -m pytest tests/models/test_phobert.py -v`

Expected: all tests pass.

- [ ] **Step 5: Commit Task 2**

```bash
git add src/models/phobert.py tests/models/test_phobert.py
git commit -m "feat: add PhoBERT token and device pipeline"
```

### Task 3: Configured Training, Validation, Metrics, and Artifacts

**Files:**
- Create: `configs/phobert_base.yaml`
- Create: `tests/models/test_train_phobert.py`
- Create: `src/models/train_phobert.py`

**Interfaces:**
- Consumes: Task 1 datasets/sampling and Task 2 collator/device/model.
- Produces: `load_config(path: str | Path) -> dict`.
- Produces: `train_one_epoch(model, loader, optimizer, device, max_batches=None) -> tuple[float, int]` where the integer is optimizer steps.
- Produces: `evaluate(model, loader, device, max_batches=None) -> dict[str, float | list[int]]`.
- Produces: `run_training(config: dict) -> dict`.

- [ ] **Step 1: Write failing optimizer/evaluation tests with a tiny real model**

```python
def test_train_one_epoch_performs_backward_and_optimizer_steps():
    model = TinyClassifier()
    loader = tiny_loader()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    before = model.classifier.weight.detach().clone()
    loss, optimizer_steps = train_one_epoch(model, loader, optimizer, torch.device("cpu"))
    assert math.isfinite(loss)
    assert optimizer_steps == len(loader)
    assert not torch.equal(before, model.classifier.weight.detach())


def test_evaluate_returns_four_class_macro_f1_without_gradients():
    result = evaluate(TinyClassifier(), tiny_loader(), torch.device("cpu"))
    assert set(result) == {"val_loss", "val_macro_f1", "predictions", "labels"}
    assert 0.0 <= result["val_macro_f1"] <= 1.0
    assert len(result["predictions"]) == len(result["labels"])
```

- [ ] **Step 2: Run tests and verify RED**

Run: `python -m pytest tests/models/test_train_phobert.py -v`

Expected: import fails because `src.models.train_phobert` is absent.

- [ ] **Step 3: Implement the minimal train and evaluation loops**

```python
def move_batch(batch, device):
    return {name: tensor.to(device) for name, tensor in batch.items()}


def train_one_epoch(model, loader, optimizer, device, max_batches=None):
    model.train()
    total_loss = 0.0
    steps = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        optimizer.zero_grad(set_to_none=True)
        output = model(**move_batch(batch, device))
        output.loss.backward()
        optimizer.step()
        total_loss += float(output.loss.detach().cpu())
        steps += 1
    if steps == 0:
        raise RuntimeError("training produced zero optimizer steps")
    return total_loss / steps, steps


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):
    model.eval()
    losses, predictions, labels = [], [], []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        output = model(**move_batch(batch, device))
        losses.append(float(output.loss.detach().cpu()))
        predictions.extend(output.logits.argmax(dim=-1).cpu().tolist())
        labels.extend(batch["labels"].cpu().tolist())
    return {
        "val_loss": sum(losses) / len(losses),
        "val_macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        "predictions": predictions,
        "labels": labels,
    }
```

- [ ] **Step 4: Run loop tests and verify GREEN**

Run: `python -m pytest tests/models/test_train_phobert.py -v`

Expected: the optimizer-step and evaluation tests pass.

- [ ] **Step 5: Write failing run-artifact test**

```python
def test_write_run_artifacts_has_required_week1_fields(tmp_path):
    row = make_epoch_row()
    metrics = make_metrics()
    write_run_artifacts(tmp_path, [row], metrics, {"batch_size": 2})
    saved = json.loads((tmp_path / "metrics.json").read_text())
    with (tmp_path / "training_log.csv").open(newline="") as stream:
        columns = csv.DictReader(stream).fieldnames
    assert saved["optimizer_steps"] == 2
    assert columns == [
        "train_loss", "val_loss", "val_macro_f1", "epoch",
        "learning_rate", "batch_size", "max_length", "runtime_seconds",
        "device", "gpu",
    ]
```

- [ ] **Step 6: Run artifact test and verify RED**

Run: `python -m pytest tests/models/test_train_phobert.py::test_write_run_artifacts_has_required_week1_fields -v`

Expected: failure because `write_run_artifacts` is missing.

- [ ] **Step 7: Implement config loading, orchestration, checkpointing, and artifact writers**

Implementation must:

```python
REQUIRED_LOG_COLUMNS = [
    "train_loss", "val_loss", "val_macro_f1", "epoch", "learning_rate",
    "batch_size", "max_length", "runtime_seconds", "device", "gpu",
]


def write_run_artifacts(output_dir, rows, metrics, resolved_config):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=REQUIRED_LOG_COLUMNS).to_csv(
        output_dir / "training_log.csv", index=False
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8"
    )
```

`run_training` must build `Subset` objects from `select_smoke_indices`, create train/dev DataLoaders with the shared collator, run configured epochs, select the best checkpoint by dev Macro-F1, call `save_pretrained` for both model and tokenizer, and store `optimizer_steps`, dataset hash/counts, seed, device/GPU, runtime, and best dev values in `metrics.json`.

- [ ] **Step 8: Add the checked-in smoke config**

```yaml
model_name: vinai/phobert-base-v2
data_path: data/processed/ViSpamReviews_Co_Type.csv
output_dir: outputs/phobert_smoke
seed: 42
train_sample_limit: 128
dev_sample_limit: 64
batch_size: 2
learning_rate: 2.0e-5
weight_decay: 0.01
epochs: 1
max_length: 128
max_train_batches: null
max_val_batches: null
device: auto
segmentation: underthesea
num_workers: 0
```

- [ ] **Step 9: Run all training unit tests and CLI help**

Run:

```bash
python -m pytest tests/models/test_train_phobert.py -v
python src/models/train_phobert.py --help
```

Expected: tests pass and help documents `--config`.

- [ ] **Step 10: Commit Task 3**

```bash
git add configs/phobert_base.yaml src/models/train_phobert.py tests/models/test_train_phobert.py
git commit -m "feat: add reproducible PhoBERT smoke training"
```

### Task 4: Checkpoint Inference Contract

**Files:**
- Create: `tests/models/test_infer_phobert.py`
- Create: `src/models/infer_phobert.py`

**Interfaces:**
- Consumes: checkpoint created by Task 3 and `segment_text` from Task 2.
- Produces: `load_predictor(checkpoint_dir: str | Path, device_name: str = "auto") -> PhoBertPredictor`.
- Produces: `PhoBertPredictor.predict(texts: list[str]) -> list[dict]` with keys `text`, `predicted_label`, `probabilities`.

- [ ] **Step 1: Write failing probability-shape test**

```python
def test_predict_returns_four_probabilities_that_sum_to_one():
    predictor = PhoBertPredictor(
        model=FixedLogitModel(), tokenizer=RecordingTokenizer(),
        device=torch.device("cpu"), max_length=16, segmentation_mode="none",
    )
    result = predictor.predict(["sản phẩm tốt"])[0]
    assert result["predicted_label"] == 3
    assert len(result["probabilities"]) == 4
    assert sum(result["probabilities"]) == pytest.approx(1.0)
```

- [ ] **Step 2: Run test and verify RED**

Run: `python -m pytest tests/models/test_infer_phobert.py -v`

Expected: import fails because `src.models.infer_phobert` is absent.

- [ ] **Step 3: Implement predictor and checkpoint loader**

```python
class PhoBertPredictor:
    def __init__(self, model, tokenizer, device, max_length, segmentation_mode):
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        self.segmentation_mode = segmentation_mode

    @torch.no_grad()
    def predict(self, texts):
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("texts must contain non-empty strings")
        segmented = [segment_text(text, self.segmentation_mode) for text in texts]
        encoded = self.tokenizer(
            segmented, padding=True, truncation=True,
            max_length=self.max_length, return_tensors="pt",
        )
        logits = self.model(**{k: v.to(self.device) for k, v in encoded.items()}).logits
        probabilities = torch.softmax(logits, dim=-1).cpu().tolist()
        return [
            {
                "text": text,
                "predicted_label": int(max(range(4), key=probs.__getitem__)),
                "probabilities": probs,
            }
            for text, probs in zip(texts, probabilities)
        ]
```

`load_predictor` must require `resolved_config.yaml`, load model/tokenizer from the checkpoint directory with Hugging Face `from_pretrained`, and use the saved `max_length` and segmentation mode.

- [ ] **Step 4: Run inference unit tests and CLI help**

Run:

```bash
python -m pytest tests/models/test_infer_phobert.py -v
python src/models/infer_phobert.py --help
```

Expected: tests pass; CLI exposes `--checkpoint`, mutually exclusive `--text`/`--input-file`, and optional `--output-file`.

- [ ] **Step 5: Commit Task 4**

```bash
git add src/models/infer_phobert.py tests/models/test_infer_phobert.py
git commit -m "feat: add PhoBERT checkpoint inference"
```

### Task 5: M2 Runbook, Environment Probe, and Repository Entry Point

**Files:**
- Create: `docs/phobert_setup.md`
- Create: `README.md`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: commands and artifact schema from Tasks 1-4.
- Produces: copy-paste setup/train/infer commands for local, Colab, and Kaggle.

- [ ] **Step 1: Add a focused M2 runbook**

Document these exact commands:

```bash
python3.11 -m venv .venv-phobert
source .venv-phobert/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-phobert.txt
python src/models/train_phobert.py --config configs/phobert_base.yaml
python src/models/infer_phobert.py \
  --checkpoint outputs/phobert_smoke/checkpoint \
  --text "Sản phẩm rất tốt"
```

The runbook must state where batch size, learning rate, max length, sample limits, and output directory are changed; explain CUDA/MPS/CPU selection; list every artifact; explain OOM recovery; and keep test usage prohibited for tuning.

- [ ] **Step 2: Record measured host facts and bounded Week 2 planning**

Record local Apple M5, 10-core integrated Metal GPU, 16 GB unified RAM, actual `torch` MPS/CUDA probe, measured smoke runtime, observed stable batch size/max length, and a clearly labeled estimate for a full epoch. Give three or four purposeful Week 2 configurations varying one main choice at a time.

- [ ] **Step 3: Add a short root README entry point and safe ignores**

The root README links to `docs/phobert_setup.md` and gives the one-line train command. `.gitignore` excludes virtual environments, Python caches, Hugging Face caches, and transient partial output while retaining finalized `outputs/phobert_smoke` artifacts.

- [ ] **Step 4: Check documentation commands and repository diff**

Run:

```bash
python src/models/train_phobert.py --help
python src/models/infer_phobert.py --help
git diff --check
```

Expected: both CLIs exit 0 and the diff has no whitespace errors.

- [ ] **Step 5: Commit Task 5**

```bash
git add README.md .gitignore docs/phobert_setup.md
git commit -m "docs: add PhoBERT setup and compute runbook"
```

### Task 6: Real PhoBERT Smoke Run, Checkpoint Restore, and Final Verification

**Files:**
- Create: `outputs/phobert_smoke/metrics.json`
- Create: `outputs/phobert_smoke/training_log.csv`
- Create: `outputs/phobert_smoke/tokenizer_info.json`
- Create: `outputs/phobert_smoke/resolved_config.yaml`
- Create: `outputs/phobert_smoke/checkpoint/*`
- Modify: `docs/phobert_setup.md` with measured runtime and hardware results.
- Modify: `.gitattributes` for Git LFS model weights when the checkpoint contains files over GitHub's normal file limit.

**Interfaces:**
- Consumes: the real frozen data, config, training CLI, and inference CLI.
- Produces: measured proof of forward/loss/backward/optimizer/validation/checkpoint/inference.

- [ ] **Step 1: Install the isolated Python environment**

Run:

```bash
python3.11 -m venv .venv-phobert
source .venv-phobert/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-phobert.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())"
```

Expected: imports succeed and actual CUDA/MPS availability is printed.

- [ ] **Step 2: Run the complete unit suite before downloading the model**

Run: `python -m pytest -v`

Expected: all tests pass with zero failures.

- [ ] **Step 3: Execute the real smoke training**

Run: `python src/models/train_phobert.py --config configs/phobert_base.yaml`

Expected: exit 0, at least one optimizer step, finite train/dev losses, dev Macro-F1 in `[0, 1]`, and all declared artifacts exist.

- [ ] **Step 4: Restore the real checkpoint and infer**

Run:

```bash
python src/models/infer_phobert.py \
  --checkpoint outputs/phobert_smoke/checkpoint \
  --text "Sản phẩm rất tốt, đóng gói cẩn thận"
```

Expected: JSON contains one predicted label in `0..3` and four probabilities summing approximately to one.

- [ ] **Step 5: Validate artifact schemas and held-out-test absence**

Run:

```bash
python - <<'PY'
import csv, json
from pathlib import Path
out = Path('outputs/phobert_smoke')
metrics = json.loads((out / 'metrics.json').read_text())
assert metrics['optimizer_steps'] > 0
assert 0 <= metrics['best_val_macro_f1'] <= 1
assert 'test' not in json.dumps(metrics).lower()
with (out / 'training_log.csv').open(newline='') as stream:
    rows = list(csv.DictReader(stream))
assert rows and all(float(row['train_loss']) >= 0 for row in rows)
assert (out / 'checkpoint' / 'resolved_config.yaml').exists()
print('artifact verification passed')
PY
```

Expected: `artifact verification passed`.

- [ ] **Step 6: Configure Git LFS for oversized checkpoint weights**

Run:

```bash
git lfs install
git lfs track "outputs/phobert_smoke/checkpoint/*.safetensors"
git lfs track "outputs/phobert_smoke/checkpoint/*.bin"
git add .gitattributes
```

Expected: weight patterns appear in `.gitattributes`. If no checkpoint file exceeds 100 MB, retain the patterns for future full checkpoints anyway.

- [ ] **Step 7: Update measured compute documentation and run fresh verification**

Update `docs/phobert_setup.md` only with values observed in Steps 1-4. Then run:

```bash
python -m pytest -v
python src/models/infer_phobert.py \
  --checkpoint outputs/phobert_smoke/checkpoint \
  --text "Sản phẩm rất tốt, đóng gói cẩn thận"
git diff --check
git status --short
```

Expected: all tests pass, inference exits 0, no whitespace errors, and only intended artifacts/docs are uncommitted.

- [ ] **Step 8: Commit verified outputs**

```bash
git add .gitattributes docs/phobert_setup.md outputs/phobert_smoke
git commit -m "test: record verified PhoBERT smoke run"
```

- [ ] **Step 9: Push the review branch and verify the remote head**

```bash
git push -u origin m3/week1-phobert
git ls-remote --heads origin refs/heads/m3/week1-phobert
```

Expected: the remote hash equals local `HEAD`; do not merge into `main`.
