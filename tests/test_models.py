from dataclasses import replace
import csv
import json
from time import monotonic, sleep
import numpy as np
import pytest
from App.config.settings import AppConfig
from App.core.controller import AppController
from App.core.pipeline import ProcessingPipeline
from App.services.prediction_service import PredictionService
from App.services.tracker import Tracker
from App.predictors.transformer import TransformerPredictor
from App.sources.video_source import VideoSource
from experiments.train import train


def test_real_checkpoint_shape_and_lazy_loading():
    config = AppConfig()
    predictor = TransformerPredictor(config.trajectory_weights, "cpu")
    assert predictor.model is None
    forecast = predictor.predict(np.linspace([0.1, 0.2], [0.3, 0.4], 30), 640, 480)
    assert forecast.shape == (60, 2) and np.isfinite(forecast).all()
    incompatible = TransformerPredictor(config.trajectory_weights, "cpu", model_hz=25)
    with pytest.raises(ValueError, match="sampling rate"):
        incompatible.predict(np.zeros((30, 2)), 640, 480)


@pytest.mark.parametrize("selected", ["transformer", "imm"])
def test_video_to_real_bytetrack_to_selected_model(tmp_path, selected):
    import cv2

    filename = tmp_path / "video.avi"
    writer = cv2.VideoWriter(
        str(filename), cv2.VideoWriter_fourcc(*"MJPG"), 30, (100, 100)
    )
    assert writer.isOpened()
    for _ in range(32):
        writer.write(np.zeros((100, 100, 3), np.uint8))
    writer.release()

    class Detector:
        def detect(self, frame):
            return [[20, 20, 40, 40, 0.95, 0]]

    config = replace(
        AppConfig(),
        output_directory=tmp_path,
        device="cpu",
        realtime_predictor=selected,
    )
    controller = AppController(
        config,
        lambda _: VideoSource(filename),
        lambda: ProcessingPipeline(
            config, Detector(), Tracker(config), PredictionService(config)
        ),
    )
    controller.start(filename)
    controller.join(timeout=15)
    assert controller.finished.is_set() and controller.error is None
    assert controller.processed == 32
    last = controller.poll()
    assert len(last.tracks) == 1
    assert len(getattr(last, selected)) == 1
    assert not getattr(last, "imm" if selected == "transformer" else "transformer")
    rows = list(csv.DictReader((controller.session_path / "predictions.csv").open()))
    assert {row["predictor"] for row in rows} == {selected}


def test_training_checkpoint_can_be_loaded_for_each_representation(tmp_path):
    files = []
    rng = np.random.default_rng(7)
    for split in ("train", "validation", "test"):
        x = rng.random((2, 30, 2), dtype=np.float32)
        y = rng.random((2, 60, 2), dtype=np.float32)
        np.savez(tmp_path / f"{split}.npz", X=x, Y=y)
        files.append({"path": f"{split}.npz", "group": split, "split": split})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": files}))
    for representation in ("absolute", "relative", "velocity"):
        checkpoint = train(
            manifest,
            tmp_path / representation,
            epochs=1,
            patience=1,
            representation=representation,
            device="cpu",
        )
        predictor = TransformerPredictor(checkpoint, "cpu")
        output = predictor.predict(np.zeros((30, 2)), 640, 480)
        assert output.shape == (60, 2) and np.isfinite(output).all()
        assert predictor.representation == representation


def test_transformer_batch_matches_individual_forecasts():
    config = AppConfig()
    predictor = TransformerPredictor(config.trajectory_weights, "cpu")
    histories = np.stack(
        [
            np.linspace([0.1, 0.2], [0.3, 0.4], 30),
            np.linspace([0.5, 0.6], [0.4, 0.3], 30),
        ]
    )
    batched = predictor.predict_batch(histories, 640, 480)
    single = np.array([predictor.predict(history, 640, 480) for history in histories])
    assert batched.shape == (2, 60, 2)
    assert batched == pytest.approx(single, abs=0.001)
