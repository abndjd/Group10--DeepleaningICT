# Group 10 - Vietnamese Spam Review Detection

This repository compares TF-IDF + Logistic Regression, BiLSTM, and PhoBERT on
M1's frozen four-class ViSpamReviews protocol.

## M3 Week 1 - PhoBERT

The reproducible smoke pipeline trains only on `train`, selects checkpoints
only on `dev`, and does not load `test` for tuning.

```bash
python src/models/train_phobert.py --config configs/phobert_base.yaml
```

Environment setup, inference, output locations, compute planning, and recovery
instructions are in [docs/phobert_setup.md](docs/phobert_setup.md).
