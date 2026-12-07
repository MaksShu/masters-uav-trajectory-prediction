from typing import Protocol
import numpy as np


class Predictor(Protocol):
    def predict(self, history: np.ndarray, width: int, height: int) -> np.ndarray:
        """Return future pixel coordinates for a history of normalized positions."""
        ...
