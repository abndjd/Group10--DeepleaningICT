from abc import ABC, abstractmethod
from typing import List, Optional, TypedDict


class PredictionResult(TypedDict):
    predicted_class: Optional[int]
    probabilities: List[float]
    inference_time: float


class BaseModel(ABC):

    @abstractmethod
    def predict(self, text: str) -> PredictionResult:
        pass
