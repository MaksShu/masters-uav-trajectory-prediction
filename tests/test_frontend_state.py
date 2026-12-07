from dataclasses import replace, FrozenInstanceError
from threading import Event
from time import monotonic, sleep
import numpy as np
import pytest
from App.config.settings import AppConfig
from App.core.controller import AppController
from App.core.frame_packet import FramePacket, FrameResult, TrackObservation
from App.services.diagnostics import redact, display_source
from App.services.session_actions import ExportJob
from App.ui.state import SessionCoordinator, ObjectRegistry, control_availability
from App.ui.rendering import FramePreparer, map_points, video_rectangle
from test_core import FakeSource, make_pipeline, packet


def wait_for(predicate, seconds=3):
    deadline = monotonic() + seconds
    while not predicate() and monotonic() < deadline:
        sleep(0.01)
    assert predicate()


def paused_controller(tmp_path):
    config = replace(AppConfig(), output_directory=tmp_path)
    controller = AppController(
        config, lambda _: FakeSource(1000), lambda: make_pipeline(config)
    )
    controller.paused.set()
    controller.start("fixture")
    wait_for(lambda: controller.snapshot().can_seek)
    return controller


def test_paused_seek_preview_and_coalesced_latest_request(tmp_path):
    c = paused_controller(tmp_path)
    try:
        assert c.seek(10)
        wait_for(lambda: c.processed == 1)
        assert c.poll().packet.frame_index == 10
        assert c.snapshot().state == "paused"
        for index in range(20, 50):
            c.seek(index)
        target_generation = c.snapshot().generation
        wait_for(lambda: c.snapshot().state == "paused")
        result = c.poll()
        assert (
            result.packet.frame_index == 49
            and result.packet.segment == target_generation
        )
        assert result.history_counts[1] == 1
        assert c.snapshot().config.mode == "analysis"
        with pytest.raises(FrozenInstanceError):
            c.snapshot().state = "wrong"
    finally:
        c.stop()
        c.join(3)
    assert (
        c.finished.is_set() and c.capture_done.is_set() and c.processing_done.is_set()
    )


def test_coordinator_waits_for_capture_and_keeps_completed_path(tmp_path):
    gate = Event()
    config = replace(AppConfig(), output_directory=tmp_path)
    instances = []

    class BlockingSource(FakeSource):
        def close(self):
            gate.wait(2)
            super().close()

    def factory(config):
        source = BlockingSource(1000) if not instances else FakeSource(1000)
        c = AppController(config, lambda _: source, lambda: make_pipeline(config))
        c.paused.set()
        instances.append(c)
        return c

    coordinator = SessionCoordinator(factory)
    assert coordinator.open(config, "first")
    wait_for(lambda: instances[0].snapshot().can_seek)
    assert not coordinator.open(config, "second")
    wait_for(lambda: instances[0].processing_done.is_set())
    assert not instances[0].finished.is_set()
    assert not coordinator.pump() and len(instances) == 1
    gate.set()
    wait_for(lambda: instances[0].finished.is_set())
    assert coordinator.pump() and len(instances) == 2
    assert coordinator.completed_path == instances[0].session_path
    coordinator.stop()
    instances[1].join(3)
    assert instances[1].finished.is_set()


def test_live_resume_discards_inflight_pre_pause_frame(tmp_path):
    config = replace(AppConfig(), output_directory=tmp_path)

    class LiveSource(FakeSource):
        def read(self):
            sleep(0.005)
            return super().read()

    source = LiveSource(10000, live=True)
    c = AppController(config, lambda _: source, lambda: make_pipeline(config))
    c.start("fixture")
    try:
        wait_for(lambda: c.processed >= 2)
        c.toggle_pause()
        generation = c.generation
        index = source.index
        sleep(0.06)
        assert source.index > index
        resumed_at = monotonic()
        c.toggle_pause()
        assert c.generation == generation + 1
        result = None
        deadline = monotonic() + 3
        while result is None and monotonic() < deadline:
            result = c.poll()
            sleep(0.01)
        assert result is not None
        assert (
            result.packet.segment == c.generation
            and result.packet.captured_at >= resumed_at
        )
    finally:
        c.stop()
        c.join(3)
    assert c.error is None


def test_live_disconnect_and_source_failure_are_actionable_and_sanitized(tmp_path):
    config = replace(AppConfig(), output_directory=tmp_path)
    c = AppController(
        config, lambda _: FakeSource(1, live=True), lambda: make_pipeline(config)
    )
    c.start("rtsp://alice:password@example.test/video?token=secret")
    c.join(3)
    s = c.snapshot()
    assert s.state == "error" and s.finished and "Retry" in s.error
    assert "password" not in s.source and "secret" not in s.source
    assert (
        redact("rtsp://alice:password@host/path?token=secret")
        == "rtsp://[credentials]@host/path?token=[redacted]"
    )
    assert (
        display_source("rtsp://alice:password@host/path?token=secret")
        == "rtsp://host/path"
    )


def test_control_capabilities_for_live_completed_and_settings(tmp_path):
    c = paused_controller(tmp_path)
    try:
        s = c.snapshot()
        assert control_availability(s, True)["step"]
        assert not control_availability(s)["settings"]
        live = replace(s, live=True, seekable=False)
        assert not control_availability(live, True)["step"]
        assert not control_availability(live)["restart"]
    finally:
        c.stop()
        c.join(3)
    allowed = control_availability(c.snapshot(), True)
    assert allowed["settings"] and allowed["export"] and not allowed["pause"]


def scene(timestamp, with_track=True, segment=0):
    p = replace(packet(int(timestamp * 30)), timestamp=timestamp, segment=segment)
    track = TrackObservation(7, (0, 0, 20, 20), 0.9, 0, timestamp)
    return FrameResult(
        p,
        (track,) if with_track else (),
        trails={7: [(0, 0), (10, 10)]} if with_track else {},
        transformer={7: [(20, 20)]} if with_track else {},
        history_counts={7: 30},
    )


def test_selected_lost_object_retention_and_segment_reset():
    registry = ObjectRegistry(retention=2)
    registry.update(scene(1))
    registry.select(7)
    registry.update(scene(1.5, False))
    assert (
        registry.selected == 7
        and registry.objects[7].lost
        and not registry.objects[7].predicting
    )
    registry.update(scene(2))
    assert registry.selected == 7 and not registry.objects[7].lost
    registry.update(scene(4.1, False))
    assert not registry.objects and registry.selected is None
    registry.update(scene(5))
    registry.select(7)
    registry.update(scene(0, segment=1))
    assert registry.selected is None


def test_letterboxing_mapping_matches_video_rectangle():
    assert video_rectangle((0, 0, 200, 200), (400, 200)) == (0, 50, 0.5)
    assert map_points([(0, 0), (400, 200)], (0, 0, 200, 200), (400, 200)) == [
        0,
        150,
        200,
        50,
    ]
    assert map_points([(0, 0), (200, 400)], (10, 20, 200, 200), (200, 400)) == [
        60,
        220,
        160,
        20,
    ]


def test_frame_preparation_is_bounded_and_skips_hidden_thumbnails():
    preparer = FramePreparer()
    try:
        for index in range(100):
            preparer.submit((scene(index / 30), False))
        wait_for(lambda: not preparer.output.empty())
        deadline = monotonic() + 2
        latest = None
        while monotonic() < deadline:
            output = preparer.poll()
            if output:
                latest = output
            if latest and latest.result.packet.frame_index == 99:
                break
            sleep(0.01)
        assert latest.result.packet.frame_index == 99 and not latest.thumbnails
        assert preparer.input.maxsize == preparer.output.maxsize == 1
    finally:
        preparer.close()
    assert not preparer.thread.is_alive()


def test_export_reports_failure_and_prevents_duplicate_jobs(tmp_path):
    gate = Event()

    def fail(path):
        gate.wait(2)
        raise PermissionError("Cannot write output")

    job = ExportJob(fail)
    assert job.start(None, tmp_path)
    assert not job.start(None, tmp_path)
    gate.set()
    job.thread.join(3)
    events = job.poll()
    assert any(
        kind == "error" and "PermissionError" in message for kind, message, _ in events
    )
    assert not job.busy
    completed = ExportJob(lambda _: None)
    assert completed.start(None, tmp_path)
    completed.thread.join(3)
    assert any(kind == "success" for kind, _, _ in completed.poll())


def test_dash_segments_keep_gaps_across_polyline_vertices():
    from App.ui.rendering import dashed_segments

    assert dashed_segments([0, 0, 10, 0, 20, 0], 4, 2) == [
        [0, 0, 4, 0],
        [6, 0, 10, 0],
        [12, 0, 16, 0],
        [18, 0, 20, 0],
    ]
    assert dashed_segments([0, 0, 10, 0], 0, 0) == [[0, 0, 10, 0]]


def test_export_saved_session_creates_both_plots(tmp_path):
    from App.core.session import SessionRepository

    config = replace(AppConfig(), output_directory=tmp_path)
    repository = SessionRepository(config)
    repository.append(scene(1))
    repository.close()
    job = ExportJob()
    assert job.start(None, repository.path)
    job.thread.join(15)
    events = job.poll()
    assert any(kind == "success" for kind, _, _ in events)
    assert (repository.path / "trajectories.png").is_file()
    assert (repository.path / "forecasts.png").is_file()


def test_missing_detector_weights_surface_useful_error(tmp_path):
    config = replace(
        AppConfig(), output_directory=tmp_path, detector_weights=tmp_path / "missing.pt"
    )
    from App.services.detector import Detector
    from App.services.tracker import Tracker
    from App.core.pipeline import ProcessingPipeline
    from App.services.prediction_service import PredictionService

    c = AppController(
        config,
        lambda _: FakeSource(5),
        lambda: ProcessingPipeline(
            config, Detector(config), Tracker(config), PredictionService(config)
        ),
    )
    c.start("fixture")
    c.join(5)
    assert c.finished.is_set() and "Missing detector weights" in c.snapshot().error
    assert c.snapshot().state == "error"


def test_transformer_failure_does_not_run_unselected_imm(tmp_path):
    from test_core import FakeDetector, FakeTracker, FakePredictor
    from App.core.pipeline import ProcessingPipeline
    from App.services.prediction_service import PredictionService

    config = replace(
        AppConfig(),
        output_directory=tmp_path,
        trajectory_weights=tmp_path / "missing.pth",
    )
    c = AppController(
        config,
        lambda _: FakeSource(35),
        lambda: ProcessingPipeline(
            config,
            FakeDetector(),
            FakeTracker(),
            PredictionService(config, imm=FakePredictor()),
        ),
    )
    c.start("fixture")
    c.join(5)
    snapshot = c.snapshot()
    assert snapshot.finished and snapshot.error is None
    assert "FileNotFoundError" in snapshot.model_error
    assert "select IMM" in snapshot.model_state
    result = c.poll()
    assert not result.transformer and not result.imm


def test_object_retention_stays_bounded_as_ids_accumulate():
    registry = ObjectRegistry(2)
    for index in range(2500):
        result = scene(index / 30)
        observation = replace(result.tracks[0], track_id=index)
        registry.update(replace(result, tracks=(observation,)))
        assert len(registry.objects) <= 62
    assert len(registry.objects) <= 62
