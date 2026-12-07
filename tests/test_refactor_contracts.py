"""Boundary contracts for batching, lazy loading and predictor fallback."""

import numpy as np
import pytest

from App.config.settings import AppConfig
from App.services.prediction_service import PredictionService


class BatchPredictor:
    def __init__(self):
        self.batch_sizes = []

    def predict_batch(self, histories, width, height):
        self.batch_sizes.append(len(histories))
        return np.repeat(histories[:, -1:, :] * [width, height], 60, axis=1)


@pytest.mark.parametrize("track_count", [0, 1, 32, 33, 65])
def test_batching_preserves_track_identity_and_pixel_coordinates(track_count):
    predictor = BatchPredictor()
    service = PredictionService(AppConfig(), transformer=predictor)
    histories = {
        100 + index: np.full((30, 2), index + 1.0) for index in range(track_count)
    }
    outputs, timings = service.predict_many(histories, 1920, 1080)
    assert list(outputs) == list(histories)
    assert sum(predictor.batch_sizes) == track_count
    assert all(size <= 32 for size in predictor.batch_sizes)
    for track_id, history in histories.items():
        np.testing.assert_allclose(
            outputs[track_id]["transformer"], np.repeat(history[-1:], 60, axis=0)
        )
    assert ("transformer_ms" in timings) == bool(track_count)


def test_failed_transformer_is_not_retried_until_replaced():
    class UnavailablePredictor:
        calls = 0

        def predict(self, history, width, height):
            self.calls += 1
            raise RuntimeError("checkpoint unavailable")

    predictor = UnavailablePredictor()
    service = PredictionService(AppConfig(), transformer=predictor)
    history = np.zeros((30, 2))
    assert service.predict(history, 100, 100)[0] == {}
    assert service.failed
    assert "checkpoint unavailable" in service.error
    assert service.predict(history, 100, 100)[0] == {}
    assert predictor.calls == 1


def test_single_history_adapter_retains_nonbatched_predictors():
    class SinglePredictor:
        def predict(self, history, width, height):
            return np.repeat(history[-1:] * [width, height], 60, axis=0)

    service = PredictionService(AppConfig(), transformer=SinglePredictor())
    history = np.full((30, 2), 25.0)
    outputs, _ = service.predict(history, 100, 200)
    np.testing.assert_allclose(outputs["transformer"], np.full((60, 2), 25.0))
