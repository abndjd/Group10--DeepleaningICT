# PhoBERT Week 1 Smoke Pipeline Design

## Scope

Build M3's Week 1 PhoBERT pipeline for the four-class `SpamLabel` task. The
pipeline must train and validate end to end on a small sample, save reproducible
artifacts, and be runnable by M2 without help from M3. Full training, test-set
evaluation, hyperparameter search, robustness, LIME, and error analysis are out
of scope.

## Data Contract

- Copy the user-supplied M1 frozen file to
  `data/processed/ViSpamReviews_Co_Type.csv` without modifying its bytes and use
  it as the default input. It contains 19,757 parsed rows and has SHA-256
  `5dc108e1b78453fc929d9a6a34885aa00baffe57c6fb5f62daaf945f7345431b`.
- Keep the existing `data/processed/vispamreviews_clean.csv` unchanged. It has
  19,750 parsed rows and is therefore not interchangeable with the frozen file
  named in the revised proposal.
- Preserve M1's frozen `type` column. `train` is used for optimization and
  `dev` for validation. Training must reject `test` as a tuning split and must
  not load it during a normal smoke run.
- Use `Comment` as text and `SpamLabel` as the integer target. Valid labels are
  exactly `0, 1, 2, 3`.
- Do not create a new split, alter labels, or write a modified dataset.
- Sampling for the smoke test happens only after filtering each frozen split,
  uses a fixed seed, and never moves a row between splits.
- PhoBERT-specific word segmentation is a model input transform, not a dataset
  rewrite. It is applied consistently in training and inference.

## Architecture

`src/models/phobert.py` owns reusable model-side components: device selection,
Vietnamese word segmentation, tokenization, a dataset/collator that emits
`input_ids`, `attention_mask`, and `labels`, and construction of
`AutoModelForSequenceClassification` with four logits.

`src/models/train_phobert.py` owns the training CLI and orchestration. It reads
the YAML config, seeds all random generators, reads only configured train/dev
splits through M1's data contract, constructs DataLoaders, runs a plain PyTorch
optimization loop, evaluates Macro-F1 on dev, and saves all run artifacts.
Cross-entropy loss from the Hugging Face sequence-classification model is used
for the four-class objective.

`src/models/infer_phobert.py` owns the inference CLI and reusable prediction
function. It restores the saved checkpoint/tokenizer/config, applies the same
segmentation and tokenization path, and returns class IDs plus four softmax
probabilities.

`configs/phobert_base.yaml` is the single editable run configuration. It holds
model name, data path, output path, seed, sample limits, batch size, learning
rate, epochs, max length, weight decay, device mode, and segmentation mode.

## PhoBERT Input Pipeline

The default model is `vinai/phobert-base-v2`. `underthesea.word_tokenize` with
`format="text"` supplies underscore-delimited word segmentation before the
PhoBERT tokenizer. The same transform is used for both train and inference.
Tokenization uses truncation, configurable `max_length`, and dynamic padding in
the batch collator. The model receives only `input_ids`, `attention_mask`, and
`labels` during training.

The segmentation mode is recorded in the saved config and tokenizer metadata.
An explicit `none` mode remains available for tests and diagnosis, but the
checked-in smoke configuration uses `underthesea`.

## Outputs and Logging

The default run directory is `outputs/phobert_smoke/` and contains:

- `metrics.json`: final validation metrics, environment data, runtime, sample
  counts, dataset hash, and run configuration;
- `training_log.csv`: one row per epoch with `train_loss`, `val_loss`,
  `val_macro_f1`, `epoch`, `learning_rate`, `batch_size`, `max_length`, runtime,
  and GPU/device;
- `checkpoint/`: Hugging Face model and tokenizer files plus the resolved config
  and label mapping;
- `tokenizer_info.json`: tokenizer class, vocabulary size, model name, maximum
  length, and segmentation mode.

Checkpoint replacement is based only on dev Macro-F1. No test metric is
computed or stored during Week 1.

## Error Handling

The CLI fails early with a clear message when required columns are absent,
split names are invalid, labels fall outside `0..3`, a split is empty, the
configured device is unavailable, or dependencies/checkpoint files are
missing. `device: auto` selects CUDA first, then Apple MPS, then CPU and records
the actual selection. An out-of-memory failure is not silently retried with a
different scientific configuration; the runbook explains which config values
M2 may reduce.

## Verification Strategy

Development follows test-driven development. Unit tests use small in-memory
frames and lightweight fake tokenizer/model objects so they run without a
network or GPU. They cover frozen split selection, target validation, smoke
sampling, token batch fields, device fallback, log/artifact schemas, checkpoint
loading, and inference probability shape.

After unit tests pass, an integration smoke run downloads the real PhoBERT
checkpoint and trains approximately 100-500 train samples for one epoch (or a
few configured batches), then performs dev inference. Completion evidence must
show a forward pass, finite loss, backward pass, optimizer step, validation
Macro-F1, saved checkpoint, and successful inference from the saved checkpoint.

## Environment and Compute Record

The first verified run is performed locally on the current Apple M5 MacBook Pro
with 16 GB unified memory. The pipeline probes MPS/CUDA availability and records
the actual device. Documentation separates measured local smoke-test runtime
from estimates for a free Kaggle/Colab GPU. It also records a conservative
starting batch size and max length, explains where to change them, and gives a
bounded Week 2 plan of three to four purposeful PhoBERT configurations rather
than a grid search.

## Repository and Delivery

All work is committed and pushed to `m3/week1-phobert`. It is not merged into
`main`; the team leader reviews and merges it. The root README receives a short
M3 entry point, while `docs/phobert_setup.md` contains environment setup,
training, inference, artifact locations, troubleshooting, and Colab/Kaggle
instructions.
