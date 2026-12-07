from unittest.mock import patch, MagicMock
from dataclasses import replace
import pytest
from App.predictors.device import select_device
from App.services.detector import Detector
from App.config.settings import AppConfig


def test_intel_mac_defaults_to_cpu():
    with (
        patch("App.predictors.device.sys.platform", "darwin"),
        patch("App.predictors.device.platform.machine", return_value="x86_64"),
    ):
        assert select_device() == "cpu"


def test_arm_mac_can_select_mps():
    with (
        patch("App.predictors.device.sys.platform", "darwin"),
        patch("App.predictors.device.platform.machine", return_value="arm64"),
        patch("torch.cuda.is_available", return_value=False),
        patch("torch.backends.mps.is_available", return_value=True),
    ):
        assert select_device() == "mps"


def test_unsupported_mps_detection_retries_same_frame_on_cpu():
    detector = Detector(AppConfig())
    detector.device = "mps"
    detector.model = MagicMock()
    detector.model.predict.side_effect = NotImplementedError(
        "torchvision::nms is not currently implemented for the MPS device"
    )
    replacement = MagicMock()
    replacement.predict.return_value = [MagicMock()]
    frame = object()
    with patch("ultralytics.YOLO", return_value=replacement):
        detector.detect(frame)
        detector.detect(frame)
    assert detector.device == "cpu"
    assert replacement.predict.call_count == 2
    assert replacement.predict.call_args.args[0] is frame
    assert replacement.predict.call_args.kwargs["device"] == "cpu"


def test_unrelated_inference_errors_are_not_hidden():
    detector = Detector(AppConfig())
    detector.device = "mps"
    detector.model = MagicMock()
    detector.model.predict.side_effect = RuntimeError("Invalid model input")
    with pytest.raises(RuntimeError, match="Invalid model input"):
        detector.detect(object())

def test_explicit_mps_on_intel_mac():
    with (
        patch("App.predictors.device.platform.machine", return_value="x86_64"),
        patch("torch.backends.mps.is_available", return_value=True),
    ):
        assert select_device("mps") == "mps"


def test_explicit_mps_never_retries_on_cpu():
    detector = Detector(AppConfig(device="mps"))
    detector.device = "mps"
    detector.model = MagicMock()
    detector.model.predict.side_effect = NotImplementedError("MPS not implemented")
    with pytest.raises(NotImplementedError, match="MPS not implemented"):
        detector.detect(object())


def test_mps_result_coordinates_match_cpu():
    import numpy as np
    import torch
    from types import SimpleNamespace
    from ultralytics.models.yolo.detect import DetectionPredictor

    from App.services.detector import _mps_detection_predictor

    if not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")

    predictor = _mps_detection_predictor()()
    predictor.model = SimpleNamespace(names={0: "uav"})
    frame = np.zeros((480, 852, 3), dtype=np.uint8)
    image = torch.empty((1, 3, 384, 640))
    boxes = torch.tensor([[360.0, 120.0, 402.0, 133.0, 0.8, 0.0]])
    reference = DetectionPredictor.construct_result(
        predictor, boxes.clone(), image, frame, "frame"
    )
    result = predictor.construct_result(boxes.to("mps"), image, frame, "frame")
    torch.testing.assert_close(result.boxes.data, reference.boxes.data)
