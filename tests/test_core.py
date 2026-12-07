from dataclasses import replace
from time import monotonic, sleep
import csv
import json
import numpy as np
import pytest
from App.config.settings import AppConfig
from App.core.frame_packet import FramePacket, TrackObservation
from App.core.pipeline import ProcessingPipeline
from App.core.session import SessionRepository
from App.core.controller import AppController
from App.services.trajectory_store import resample_history, TrajectoryStore
from App.services.prediction_service import PredictionService
from App.services.metrics_service import trajectory_metrics
from App.sources.video_source import VideoSource
from experiments.data import load_manifest
from experiments.representation import encode, decode


@pytest.mark.parametrize("fps", [24, 25, 30, 60])
def test_resampling_preserves_time_at_various_fps(fps):
    timestamps = np.arange(fps * 2 + 1) / fps
    samples = [(t, 100 * t, 20 * t) for t in timestamps]
    history = resample_history(samples, 30, 30, 0.25)
    assert history.shape == (30, 2)
    assert np.allclose(history[:, 0], (2 - np.arange(29, -1, -1) / 30) * 100)


def test_gap_and_insufficient_history_block_prediction():
    assert resample_history([(0, 0, 0), (0.1, 1, 1)], 30, 30, 0.25) is None
    assert resample_history([(0, 0, 0), (2, 1, 1)], 30, 30, 0.25) is None
    with pytest.raises(ValueError):
        resample_history([(0, 0, 0), (0, 1, 1)], 30, 30, 0.25)


def test_bounded_store_expires_old_ids():
    config = AppConfig(history_capacity=30)
    store = TrajectoryStore(config)
    for index in range(300):
        store.add(TrackObservation(1, (index, 0, index + 2, 2), 0.9, 0, index / 30))
    assert len(store.buffers[1]) == 30
    assert store.count(1) == 30
    store.expire(20)
    assert not store.buffers


class FakeDetector:
    def detect(self, frame):
        return [[0, 0, 10, 10, 0.9, 0]]


class FakeTracker:
    def __init__(self):
        self.enabled = True

    def update(self, detections, frame):
        return [[0, 0, 10, 10, 1, 0, 0.9]] if self.enabled else []

    def reset(self):
        pass


class FakePredictor:
    def predict(self, history, width, height):
        assert np.allclose(history[-1], [0.05, 0.05])
        return np.tile([6.0, 6.0], (60, 1))


def make_pipeline(config):
    return ProcessingPipeline(
        config,
        FakeDetector(),
        FakeTracker(),
        PredictionService(config, FakePredictor(), FakePredictor()),
    )


def packet(index, segment=0):
    return FramePacket(
        np.zeros((100, 100, 3), np.uint8), index, index / 30, 30, monotonic(), segment
    )


def test_pipeline_forecasts_live_without_total_frame_count_and_clears_stale():
    pipeline = make_pipeline(AppConfig())
    for index in range(30):
        result = pipeline.process(packet(index))
    assert result.packet.frame_index == 29
    assert len(result.transformer[1]) == 60
    assert not result.imm
    pipeline.tracker.enabled = False
    result = pipeline.process(packet(30))
    assert (
        not result.tracks
        and not result.transformer
        and not result.imm
        and not result.trails
    )


def test_repository_keeps_segments_and_forecast_time(tmp_path):
    config = replace(AppConfig(), output_directory=tmp_path)
    pipeline = make_pipeline(config)
    repository = SessionRepository(config)
    for index in range(30):
        repository.append(pipeline.process(packet(index, 2)))
    repository.close({"dropped_frames": 4})
    repository.close()
    rows = list(csv.DictReader((repository.path / "predictions.csv").open()))
    assert len(rows) == 60
    assert rows[0]["segment"] == "2"
    assert float(rows[0]["future_timestamp"]) == pytest.approx(1)
    assert float(rows[59]["future_timestamp"]) == pytest.approx(29 / 30 + 2)
    metrics = json.loads((repository.path / "metrics.json").read_text())
    assert metrics["processed_frames"] == 30 and metrics["dropped_frames"] == 4


class FakeSource:
    def __init__(self, count=60, live=False):
        self.fps, self.total_frames, self.index, self.segment = 30, count, 0, 0
        self.live, self.seekable, self.closed = live, not live, False

    def read(self):
        if self.index >= self.total_frames:
            return None
        value = packet(self.index, self.segment)
        self.index += 1
        return value

    def seek(self, index):
        self.index = index
        self.segment += 1

    def close(self):
        self.closed = True


def test_analysis_workers_process_every_frame_and_close_source(tmp_path):
    config = replace(AppConfig(), output_directory=tmp_path)
    source = FakeSource()
    controller = AppController(config, lambda _: source, lambda: make_pipeline(config))
    controller.start("fixture")
    controller.join(timeout=5)
    assert controller.finished.is_set() and controller.error is None
    assert controller.processed == 60 and controller.dropped == 0 and source.closed
    frames = list(csv.DictReader((controller.session_path / "frames.csv").open()))
    assert [int(row["frame_index"]) for row in frames] == list(range(60))


def test_realtime_queue_discards_old_frames(tmp_path):
    config = replace(
        AppConfig(), output_directory=tmp_path, mode="realtime", playback_speed=1000000
    )
    source = FakeSource(count=100)
    pipeline = make_pipeline(config)
    original = pipeline.process

    def slow(packet):
        sleep(0.01)
        return original(packet)

    pipeline.process = slow
    controller = AppController(config, lambda _: source, lambda: pipeline)
    controller.start("fixture")
    controller.join(timeout=5)
    assert controller.error is None
    assert controller.dropped > 0 and controller.processed < 100
    assert controller.poll().packet.frame_index == 99


def test_seek_while_paused_steps_exactly_one_result(tmp_path):
    config = replace(AppConfig(), output_directory=tmp_path)
    source = FakeSource(count=1000)
    controller = AppController(config, lambda _: source, lambda: make_pipeline(config))
    controller.paused.set()
    controller.start("fixture")
    deadline = monotonic() + 3
    while not controller.seekable and monotonic() < deadline:
        sleep(0.01)
    assert controller.step(25)
    result = None
    while result is None and monotonic() < deadline:
        result = controller.poll()
        sleep(0.01)
    assert (
        result is not None
        and result.packet.frame_index == 25
        and result.packet.segment == 1
    )
    assert result.history_counts[1] == 1
    sleep(0.05)
    assert controller.processed == 1 and controller.paused.is_set()
    controller.stop()
    controller.join(timeout=3)
    assert controller.finished.is_set()


def test_real_file_seek_and_invalid_live_seek(tmp_path):
    import cv2

    filename = tmp_path / "fixture.avi"
    writer = cv2.VideoWriter(
        str(filename), cv2.VideoWriter_fourcc(*"MJPG"), 25, (32, 32)
    )
    assert writer.isOpened()
    for index in range(10):
        writer.write(np.full((32, 32, 3), index * 20, np.uint8))
    writer.release()
    source = VideoSource(filename)
    try:
        assert source.read().frame_index == 0
        source.seek(7)
        result = source.read()
        assert result.frame_index == 7 and result.timestamp == pytest.approx(7 / 25)
        assert result.segment == 1
        assert result.frame.mean() == pytest.approx(140, abs=2)
        source.live, source.seekable = True, False
        with pytest.raises(ValueError):
            source.seek(0)
    finally:
        source.close()


@pytest.mark.parametrize("representation", ["absolute", "relative", "velocity"])
def test_representations_roundtrip(representation):
    history = np.arange(60).reshape(30, 2) / 100
    future = np.arange(60, 180).reshape(60, 2) / 100
    _, target = encode(history, future, representation)
    assert np.allclose(decode(history, target, representation), future)


def test_manifest_rejects_duplicate_content_across_splits(tmp_path):
    np.savez(tmp_path / "data.npz", X=np.zeros((1, 30, 2)), Y=np.ones((1, 60, 2)))
    manifest = {
        "files": [
            {"path": "data.npz", "group": split, "split": split}
            for split in ("train", "validation", "test")
        ]
    }
    filename = tmp_path / "manifest.json"
    filename.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(filename)


def test_metrics_have_explicit_coordinate_rmse():
    actual = np.zeros((2, 3, 2))
    forecast = np.tile([3, 4], (2, 3, 1))
    metrics = trajectory_metrics(actual, forecast)
    assert metrics["ade"] == metrics["fde"] == 5
    assert metrics["rmse"] == pytest.approx(np.sqrt(12.5))
