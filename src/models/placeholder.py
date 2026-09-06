import time

from src.models.base import BaseModel, PredictionResult


class PlaceholderModel(BaseModel):

    def predict(self, text: str) -> PredictionResult:
        start_time = time.perf_counter()

        probabilities = [0.0, 0.0, 0.0, 0.0]

        inference_time = time.perf_counter() - start_time

        return {
            "predicted_class": None,
            "probabilities": probabilities,
            "inference_time": inference_time,
        }
