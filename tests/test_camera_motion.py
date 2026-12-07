from dataclasses import replace
from time import monotonic
import cv2
import numpy as np
import pytest
from App.config.settings import AppConfig
from App.services.camera_motion import CameraMotion, transform_points
from App.core.pipeline import ProcessingPipeline
from App.core.frame_packet import FramePacket


def texture():
    rng = np.random.default_rng(5)
    gray = rng.integers(0, 256, (240, 320), dtype=np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(gray, (3, 3), 0), cv2.COLOR_GRAY2BGR)


def test_background_translation_rotation_zoom_and_roundtrip():
    frame = texture()
    camera = CameraMotion()
    camera.update(frame)
    A = cv2.getRotationMatrix2D((160, 120), 2, 1.01)
    A[:, 2] += [4, -3]
    moved = cv2.warpAffine(frame, A, (320, 240))
    camera.update(moved, [[140, 100, 170, 140]])
    assert camera.ready and not camera.rebase
    assert camera.last_transform[:2] == pytest.approx(A, abs=0.35)
    points = [[30, 40], [100, 90]]
    assert transform_points(
        transform_points(points, camera.reference_to_image),
        np.linalg.inv(camera.reference_to_image),
    ) == pytest.approx(np.array(points))


def test_textureless_and_resolution_changes_rebase():
    camera = CameraMotion()
    blank = np.zeros((240, 320, 3), np.uint8)
    camera.update(blank)
    camera.update(blank)
    assert not camera.ready and camera.rebase
    assert camera.reference_to_image == pytest.approx(np.eye(3))
    camera.update(np.zeros((200, 300, 3), np.uint8))
    assert camera.state == "Resolution changed"


class Detector:
    def detect(self, frame):
        return [[100, 100, 110, 110, 0.9, 0]]


class Tracker:
    def update(self, detections, frame):
        return [[100, 100, 110, 110, 1, 0, 0.9]]

    def reset(self):
        pass


class Predictions:
    state = "Ready"

    def __init__(self):
        self.calls = 0

    def predict_many(self, histories, width, height):
        self.calls += 1
        return {
            tid: {"imm": np.array([history[-1] + [i, 0] for i in range(1, 7)])}
            for tid, history in histories.items()
        }, {}


def test_realtime_cadence_does_not_retimestamp_stale_forecasts():
    config = replace(
        AppConfig(),
        mode="realtime",
        prediction_hz=5,
        model_hz=30,
        history_points=2,
        forecast_points=6,
    )
    predictions = Predictions()
    pipeline = ProcessingPipeline(config, Detector(), Tracker(), predictions)
    frame = np.zeros((240, 320, 3), np.uint8)
    results = [
        pipeline.process(FramePacket(frame, i, i / 30, 30, monotonic()))
        for i in range(5)
    ]
    assert predictions.calls == 1
    assert results[1].imm[1][0] == pytest.approx([106, 105])
    assert results[2].imm[1][0] == pytest.approx([107, 105])
    assert len(results[2].imm[1]) == 5
    pipeline.reset()
    assert not pipeline.forecasts


def test_failed_compensation_suppresses_predictions():
    config = replace(AppConfig(), camera_mode="compensated", history_points=2)
    predictions = Predictions()
    pipeline = ProcessingPipeline(config, Detector(), Tracker(), predictions)
    blank = np.zeros((240, 320, 3), np.uint8)
    for i in range(5):
        result = pipeline.process(FramePacket(blank, i, i / 30, 30, monotonic()))
        assert not result.imm and not result.transformer
    assert predictions.calls == 0 and result.camera_state != "Compensated"


def test_pipeline_stabilizes_object_history_during_camera_pan():
    config = replace(AppConfig(), camera_mode="compensated", history_points=3)
    predictions = Predictions()

    class MovingDetector:
        offset = 0

        def detect(self, frame):
            return [[100 + self.offset, 100, 110 + self.offset, 110, 0.9, 0]]

    class MovingTracker(Tracker):
        def update(self, detections, frame):
            row = detections[0]
            return [[*row[:4], 1, 0, 0.9]]

    detector = MovingDetector()
    pipeline = ProcessingPipeline(config, detector, MovingTracker(), predictions)
    background = texture()
    for i in range(8):
        detector.offset = i * 2
        frame = cv2.warpAffine(
            background, np.float32([[1, 0, i * 2], [0, 1, 0]]), (320, 240)
        )
        result = pipeline.process(FramePacket(frame, i, i / 30, 30, monotonic()))
    history = pipeline.store.history(1)
    assert np.ptp(history[:, 0]) < 0.4
    assert result.trails[1][-1] == pytest.approx([119, 105], abs=0.3)
    assert result.camera_state == "Compensated"


def test_detection_masks_prevent_foreground_only_motion():
    camera = CameraMotion()
    frame = texture()
    camera.update(frame, [[0, 0, 320, 240]])
    camera.update(frame, [[0, 0, 320, 240]])
    assert not camera.ready and camera.rebase


def test_camera_transforms_and_epochs_are_recorded(tmp_path):
    from App.core.session import SessionRepository
    from App.core.frame_packet import FrameResult
    import csv

    config = replace(AppConfig(), camera_mode="compensated", output_directory=tmp_path)
    repository = SessionRepository(config)
    frame = np.zeros((240, 320, 3), np.uint8)
    result = FrameResult(
        FramePacket(frame, 0, 0, 30, monotonic()),
        camera_state="Compensated",
        camera_transform=np.eye(3).tolist(),
        camera_epoch=2,
    )
    repository.append(result)
    repository.close()
    rows = list(csv.DictReader((repository.path / "camera.csv").open()))
    assert rows[0]["epoch"] == "2" and rows[0]["m00"] == "1.0"


def test_track_disappearance_clears_reusable_forecast():
    config = replace(AppConfig(), mode="realtime", history_points=2)
    predictions = Predictions()

    class VanishingTracker(Tracker):
        visible = True

        def update(self, detections, frame):
            return super().update(detections, frame) if self.visible else []

    tracker = VanishingTracker()
    pipeline = ProcessingPipeline(config, Detector(), tracker, predictions)
    frame = np.zeros((240, 320, 3), np.uint8)
    for i in range(2):
        pipeline.process(FramePacket(frame, i, i / 30, 30, monotonic()))
    assert pipeline.forecasts
    tracker.visible = False
    result = pipeline.process(FramePacket(frame, 2, 2 / 30, 30, monotonic()))
    assert not result.imm and not pipeline.forecasts


@pytest.mark.parametrize("mode", ["analysis", "realtime"])
def test_only_runs_selected_predictor_and_switches(mode):
    from App.services.prediction_service import PredictionService

    class FakePredictor:
        def __init__(self):
            self.calls = 0

        def predict(self, history, width, height):
            self.calls += 1
            return np.zeros((60, 2))

    transformer, imm = FakePredictor(), FakePredictor()
    config = replace(AppConfig(), mode=mode)
    service = PredictionService(config, transformer, imm)
    history = np.zeros((30, 2))
    result, _ = service.predict(history, 640, 480)
    assert "transformer" in result and "imm" not in result
    assert transformer.calls == 1 and imm.calls == 0
    service.active_predictor = "imm"
    result, _ = service.predict(history, 640, 480)
    assert "imm" in result and "transformer" not in result
    assert transformer.calls == 1 and imm.calls == 1


def test_transformer_failure_never_runs_imm_until_selected():
    from App.services.prediction_service import PredictionService
    from unittest.mock import MagicMock

    transformer, imm = MagicMock(spec=["predict"]), MagicMock(spec=["predict"])
    transformer.predict.side_effect = RuntimeError("model failed")
    imm.predict.return_value = np.zeros((60, 2))
    service = PredictionService(AppConfig(), transformer, imm)
    result, _ = service.predict(np.zeros((30, 2)), 640, 480)
    assert not result
    imm.predict.assert_not_called()
    service.active_predictor = "imm"
    result, _ = service.predict(np.zeros((30, 2)), 640, 480)
    assert set(result) == {"imm"}
    assert imm.predict.call_count == 1
