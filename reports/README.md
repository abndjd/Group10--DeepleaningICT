# Vietnamese E-commerce Spam Review Detection

Deep Learning final project for Vietnamese spam review classification.

The project compares:
- TF-IDF + Logistic Regression
- BiLSTM
- PhoBERT

The main task is 4-class spam review classification using ViSpamReviews.

## Project Structure

```text
.
├── app/               # Minimal web demo
├── configs/           # Experiment configurations
├── data/              # Dataset and split information
├── outputs/           # Logs, metrics, figures and checkpoints
├── reports/           # Report and presentation assets
├── src/
│   ├── data/          # Data loading and preprocessing
│   └── models/        # Model implementations and common interface
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/abndjd/Group10--DeepleaningICT.git
cd Group10--DeepleaningICT
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Demo

```bash
streamlit run app/app.py
```

The Week 1 demo currently uses a placeholder model.

## Prediction Interface

All models connected to the demo should return:

```python
{
    "predicted_class": 0,
    "probabilities": [0.7, 0.1, 0.1, 0.1],
    "inference_time": 0.01
}
```

## Main Classes

- `0`: NO-SPAM
- `1`: SPAM-1
- `2`: SPAM-2
- `3`: SPAM-3
