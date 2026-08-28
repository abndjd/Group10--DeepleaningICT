# M3 Week 1 - PhoBERT Setup and Runbook

This runbook is the handoff contract for M2. It covers the four-class
`SpamLabel` smoke pipeline only. Full-data training, final test evaluation,
robustness, LIME, and error analysis are outside Week 1.

## 1. Frozen data protocol

The source of truth is:

```text
data/processed/ViSpamReviews_Co_Type.csv
SHA-256: 5dc108e1b78453fc929d9a6a34885aa00baffe57c6fb5f62daaf945f7345431b
```

Parsed counts:

| Split | Rows | Class 0 | Class 1 | Class 2 | Class 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 14,247 | 10,559 | 192 | 1,081 | 2,415 |
| dev | 1,577 | 1,150 | 26 | 127 | 274 |
| test | 3,933 | 2,852 | 61 | 316 | 704 |

`src/models/phobert.py` uses M1's `SpamReviewDataset`. It reads `Comment` and
uses `SpamLabel` as the target. The smoke sampler selects rows only after the
frozen split is loaded. It never moves rows between splits. The training CLI
loads `train` and `dev` only and rejects `test` as a tuning split.

The existing `data/processed/vispamreviews_clean.csv` contains 19,750 parsed
rows and is intentionally not used by this run. Do not replace one file with
the other without a new group-level data version decision.

## 2. Local environment

Python 3.11 is recommended. From the repository root:

```bash
python3.11 -m venv .venv-phobert
source .venv-phobert/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-phobert.txt
```

Check accelerator availability:

```bash
python - <<'PY'
import platform
import torch

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("MPS:", torch.backends.mps.is_available())
PY
```

`device: auto` chooses CUDA, then Apple MPS, then CPU. An explicit unavailable
device fails instead of silently changing the run.

## 3. Train the smoke model

```bash
python src/models/train_phobert.py --config configs/phobert_base.yaml
```

The checked-in Week 1 configuration uses:

| Setting | Value | Where to change it |
| --- | ---: | --- |
| model | `vinai/phobert-base-v2` | `model_name` |
| train/dev smoke samples | 128 / 64 | `train_sample_limit`, `dev_sample_limit` |
| batch size | 2 | `batch_size` |
| learning rate | 2e-5 | `learning_rate` |
| epochs | 1 | `epochs` |
| max length | 128 | `max_length` |
| word segmentation | `underthesea` | `segmentation` |
| checkpoint/output | `outputs/phobert_smoke` | `output_dir` |

The PhoBERT tokenizer receives Vietnamese text segmented with
`underthesea.word_tokenize(..., format="text")`. Padding is dynamic per batch;
truncation uses `max_length`. Training batches contain `input_ids`,
`attention_mask`, and four-class `labels`.

## 4. Run inference

One review:

```bash
python src/models/infer_phobert.py \
  --checkpoint outputs/phobert_smoke/checkpoint \
  --text "Sản phẩm rất tốt, đóng gói cẩn thận"
```

One review per line:

```bash
python src/models/infer_phobert.py \
  --checkpoint outputs/phobert_smoke/checkpoint \
  --input-file reviews.txt \
  --output-file predictions.json
```

Each prediction contains `predicted_label`, four probabilities ordered
`[0, 1, 2, 3]`, and inference time.

## 5. Outputs

`outputs/phobert_smoke/` contains:

- `metrics.json`: smoke status, train/dev losses, dev Macro-F1, optimizer-step
  evidence, environment, runtime, seed, dataset hash, and sample counts;
- `training_log.csv`: `train_loss`, `val_loss`, `val_macro_f1`, `epoch`,
  `learning_rate`, `batch_size`, `max_length`, `runtime`, and `GPU`;
- `tokenizer_info.json`: tokenizer class, vocabulary size, max length,
  segmentation, padding, and truncation;
- `resolved_config.yaml`: exact configuration used;
- `checkpoint/`: model, tokenizer, label mapping, and checkpoint-local config.

Large checkpoint weights are stored with Git LFS. Install Git LFS before
cloning/pulling this branch, or run `git lfs pull` after installation.

## 6. Colab and Kaggle

### Google Colab Free

Select **Runtime > Change runtime type > T4 GPU**, clone the repository, check
out `m3/week1-phobert`, then run:

```bash
!pip install -r requirements-phobert.txt
!python src/models/train_phobert.py --config configs/phobert_base.yaml
```

Confirm the log reports a CUDA device. Colab GPU assignment is not guaranteed;
if CUDA is false, reconnect to a GPU runtime or use the local MPS/CPU fallback.

### Kaggle GPU

Create a notebook with Internet enabled for the first model download and choose
a GPU accelerator. Clone the repository, check out the same branch, install the
requirements, and run the identical training command. Write outputs inside the
working repository so Kaggle includes them in notebook output.

## 7. Out-of-memory recovery

Change one compute setting at a time in `configs/phobert_base.yaml`:

1. Reduce `batch_size` from 2 to 1.
2. Reduce `max_length` from 128 to 96 or 64.
3. Set `max_train_batches` and `max_val_batches` to a small positive number for
   a pipeline-only smoke check.

Do not change splits, preprocess the CSV again, use test for selection, or hide
the changed config. Gradient accumulation can be added in Week 2 if a larger
effective batch is needed; it is not required for the Week 1 smoke test.

## 8. Measured local environment

The verified host is a local MacBook Pro with Apple M5, a 10-core integrated
Metal GPU, and 16 GB unified RAM. The created environment reports Python
3.11.15, PyTorch 2.13.0, Transformers 4.57.6, CUDA unavailable, and MPS
available.

Measured main smoke run (`batch_size=2`, `max_length=128`, 128 train and 64 dev
samples):

| Measurement | Result |
| --- | ---: |
| cold first-run runtime | 26.66 seconds |
| warm verified rerun runtime | 11.13 seconds |
| optimizer steps | 64 |
| first / last batch loss | 1.3636 / 0.9500 |
| validation loss | 0.6735 |
| validation Macro-F1 | 0.3591 |
| restored first-inference time | 862 ms |

The score is pipeline evidence, not a Week 1 model-quality claim. The smoke run
completed forward, backward, optimizer, validation inference, checkpoint save,
and independent checkpoint restore.

An additional compute-only probe completed on MPS with `batch_size=16` and
`max_length=128` for two train batches plus one dev batch. Batch 16 is therefore
the **largest tested stable batch size** on this host; it is not claimed to be
the absolute hardware maximum. The checked-in conservative smoke config stays
at batch 2 so M2 can reproduce it on smaller free-tier GPUs.

After the Week 1 smoke run, estimate one full epoch conservatively as:

```text
full_epoch_seconds ~= smoke_runtime_seconds
                     * 14247 / processed_train_samples
```

Using the conservative cold first run yields approximately 2,966 seconds, or
49.4 minutes, for one full 14,247-row training epoch on this local MPS machine.
The warm-cache rerun projects about 20.6 minutes, so Week 2 should budget the
conservative 49.4-minute estimate until a real full epoch is measured. These
are planning estimates, not benchmarks: padding lengths, data loading, thermal
behavior, caching, and accelerator utilization are nonlinear. Colab/Kaggle GPU
runtime must be measured separately because no CUDA GPU was available in the
verified local environment.

## 9. Week 2 controlled configurations

Run three configurations first and a fourth only if quota remains. Keep seed,
split, metric code, and checkpoint selection fixed.

| Run | Learning rate | Batch size | Max length | Purpose |
| --- | ---: | ---: | ---: | --- |
| A | 2e-5 | largest stable | 128 | base run |
| B | 3e-5 | same as A | 128 | learning-rate comparison |
| C | 2e-5 | reduce if needed | 256 | longer-context comparison |
| D | 1e-5 | same as A | 128 | conservative optional run |

Do not run a broad grid search. Select only by dev Macro-F1; run final test only
after the team locks the model and configuration.

## 10. Verification commands

```bash
python -m pytest -v
python src/models/train_phobert.py --help
python src/models/infer_phobert.py --help
```

For a real handoff check, M2 should restore the committed smoke checkpoint and
run the one-review inference command in Section 4.
