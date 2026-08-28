from types import SimpleNamespace

import pytest
import torch

from src.models.infer_phobert import PhoBertPredictor


class FixedLogitModel:
    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask):
        batch_size = input_ids.shape[0]
        logits = torch.tensor([[0.0, 1.0, 2.0, 4.0]]).repeat(batch_size, 1)
        return SimpleNamespace(logits=logits.to(self.device))


class RecordingTokenizer:
    def __init__(self):
        self.last_texts = None

    def __call__(self, texts, **options):
        self.last_texts = texts
        batch_size = len(texts)
        return {
            "input_ids": torch.ones((batch_size, 3), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, 3), dtype=torch.long),
        }


def make_predictor():
    return PhoBertPredictor(
        model=FixedLogitModel(),
        tokenizer=RecordingTokenizer(),
        device=torch.device("cpu"),
        max_length=16,
        segmentation_mode="none",
    )


def test_predict_returns_four_probabilities_that_sum_to_one():
    result = make_predictor().predict(["sản phẩm tốt"])[0]

    assert result["text"] == "sản phẩm tốt"
    assert result["predicted_label"] == 3
    assert len(result["probabilities"]) == 4
    assert sum(result["probabilities"]) == pytest.approx(1.0)


def test_predict_handles_a_batch_without_changing_order():
    predictor = make_predictor()

    results = predictor.predict(["câu đầu", "câu sau"])

    assert [result["text"] for result in results] == ["câu đầu", "câu sau"]
    assert predictor.tokenizer.last_texts == ["câu đầu", "câu sau"]


@pytest.mark.parametrize("texts", [[], [""], ["   "]])
def test_predict_rejects_empty_inputs(texts):
    with pytest.raises(ValueError, match="non-empty strings"):
        make_predictor().predict(texts)
