"""Capture and processing workers expose an atomic presentation snapshot."""

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Queue, Empty, Full
from threading import Event, Thread, RLock
from time import monotonic
import logging
from App.core.pipeline import ProcessingPipeline
from App.core.session import SessionRepository
from App.services.prediction_service import PredictionService
from App.sources.video_source import open_source
from App.services.diagnostics import safe_message, display_source

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ControllerSnapshot:
    state: str
    config: object
    source: str
    source_fps: float
    total_frames: int
    live: bool
    seekable: bool
    processed: int
    dropped: int
    processing_fps: float
    rolling_fps: float
    device: str
    model_state: str
    session_path: object
    error: object
    generation: int
    paused: bool
    finished: bool
    model_error: object = None

    @property
    def can_seek(self):
        return self.seekable and self.state in {"running", "paused", "seeking"}

    @property
    def can_pause(self):
        return self.state in {"running", "paused", "seeking"}


@dataclass(frozen=True)
class SeekRequest:
    index: int
    generation: int
    preview: bool


@dataclass(frozen=True)
class EndOfSource:
    generation: int


class AppController:
    def __init__(self, config, source_factory=None, pipeline_factory=None):
        self.config = config
        self.predictor_choice = config.realtime_predictor
        self.source_factory = source_factory or (
            lambda location: open_source(location, config)
        )
        self.pipeline_factory = pipeline_factory or self._make_pipeline
        self.frames, self.results, self.commands = Queue(2), Queue(1), Queue(1)
        self.lock = RLock()
        self.stopping, self.paused, self.finished = Event(), Event(), Event()
        self.capture_done, self.processing_done = Event(), Event()
        self.state, self.status, self.error = "idle", "Not loaded", None
        self.source_fps, self.total_frames, self.live, self.seekable = (
            0,
            -1,
            False,
            False,
        )
        self.dropped = self.processed = 0
        self.processing_fps = self.rolling_fps = 0.0
        self.session_path = None
        self.threads = []
        self.generation = 0
        self.step_pending = Event()
        self.preview_generation = None
        self.device = "Loading"
        self.source_label = "No source"
        self.model_error = None
        self.recent = deque(maxlen=120)

    def _make_pipeline(self):
        from App.services.detector import Detector
        from App.services.tracker import Tracker

        return ProcessingPipeline(
            self.config,
            Detector(self.config),
            Tracker(self.config),
            PredictionService(self.config),
        )

    def snapshot(self):
        with self.lock:
            return ControllerSnapshot(
                self.state,
                self.config,
                self.source_label,
                self.source_fps,
                self.total_frames,
                self.live,
                self.seekable,
                self.processed,
                self.dropped,
                self.processing_fps,
                self.rolling_fps,
                self.device,
                self.status,
                self.session_path,
                self.error,
                self.generation,
                self.paused.is_set(),
                self.finished.is_set(),
                self.model_error,
            )

    def start(self, location):
        with self.lock:
            if self.threads:
                raise RuntimeError("Create a new controller for a new session")
            self.state, self.status = "opening", "Opening source"
            self.source_label = display_source(location)
            self.threads = [
                Thread(
                    target=self._capture, args=(location,), daemon=True, name="capture"
                ),
                Thread(target=self._process, daemon=True, name="processing"),
            ]
        for thread in self.threads:
            thread.start()

    def _fail(self, error):
        message = safe_message(error)
        log.error("Session failed: %s", message)
        with self.lock:
            self.error = message
            self.state = "error"
        self.stopping.set()

    def _done(self, event):
        with self.lock:
            event.set()
            if self.capture_done.is_set() and self.processing_done.is_set():
                if self.state != "error":
                    self.state = "completed"
                self.finished.set()

    @staticmethod
    def _drain(queue):
        while True:
            try:
                queue.get_nowait()
            except Empty:
                return

    def _enqueue(self, value, lossy):
        while not self.stopping.is_set():
            with self.lock:
                generation = (
                    value.generation
                    if isinstance(value, EndOfSource)
                    else value.segment
                )
                if generation != self.generation:
                    return False
                if lossy:
                    try:
                        self.frames.put_nowait(value)
                        return True
                    except Full:
                        try:
                            self.frames.get_nowait()
                            self.dropped += 1
                        except Empty:
                            pass
                        continue
            try:
                self.frames.put(value, timeout=0.02)
                return True
            except Full:
                continue
        return False

    def _capture(self, location):
        source = None
        try:
            source = self.source_factory(location)
            with self.lock:
                self.source_fps, self.total_frames = source.fps, source.total_frames
                self.live, self.seekable = source.live, source.seekable
                if not self.stopping.is_set():
                    self.state = "paused" if self.paused.is_set() else "running"
            anchor = (
                monotonic() - source.index / source.fps / self.config.playback_speed
            )
            pause_started, preview, eof = None, False, False
            while not self.stopping.is_set():
                try:
                    request = self.commands.get_nowait()
                except Empty:
                    request = None
                if request is not None:
                    with self.lock:
                        if request.generation != self.generation:
                            continue
                    source.seek(request.index)
                    preview, eof = request.preview, False
                    anchor = (
                        monotonic()
                        - source.index / source.fps / self.config.playback_speed
                    )
                    pause_started = monotonic() if self.paused.is_set() else None
                if eof or (self.paused.is_set() and not source.live and not preview):
                    if self.paused.is_set() and pause_started is None:
                        pause_started = monotonic()
                    self.stopping.wait(0.01)
                    continue
                if pause_started is not None:
                    anchor += monotonic() - pause_started
                    pause_started = None
                if not source.live and self.config.mode == "realtime" and not preview:
                    wait = (
                        anchor
                        + source.index / source.fps / self.config.playback_speed
                        - monotonic()
                    )
                    # Check commands and pause often, even for very slow playback.
                    if wait > 0:
                        self.stopping.wait(min(wait, 0.02))
                        continue
                with self.lock:
                    generation = self.generation
                packet = source.read()
                if packet is None:
                    if self.stopping.is_set():
                        break
                    if source.live:
                        raise ConnectionError(
                            "Live source disconnected. Retry to reconnect."
                        )
                    self._enqueue(EndOfSource(generation), False)
                    eof = True
                    continue
                packet = replace(packet, segment=generation)
                if self.paused.is_set() and not preview:
                    with self.lock:
                        self.dropped += 1
                    continue
                self._enqueue(packet, source.live or self.config.mode == "realtime")
                preview = False
        except Exception as error:
            self._fail(error)
        finally:
            try:
                if source is not None:
                    source.close()
            except Exception as error:
                self._fail(error)
            self._done(self.capture_done)

    def _process(self):
        repository = None
        started, segment = monotonic(), None
        try:
            repository = SessionRepository(self.config)
            with self.lock:
                self.session_path = repository.path
                self.status = "Loading processing components"
            pipeline = self.pipeline_factory()
            while not self.stopping.is_set():
                if self.paused.is_set() and not self.step_pending.is_set():
                    self.stopping.wait(0.01)
                    continue
                try:
                    packet = self.frames.get(timeout=0.02)
                except Empty:
                    continue
                generation = (
                    packet.generation
                    if isinstance(packet, EndOfSource)
                    else packet.segment
                )
                with self.lock:
                    if generation != self.generation:
                        continue
                    if isinstance(packet, EndOfSource):
                        break
                    if segment is not None and generation != segment:
                        pipeline.reset()
                    segment = generation
                    if getattr(pipeline.detector, "model", True) is None:
                        self.status = "Loading detector"
                    elif getattr(
                        pipeline.predictions, "transformer", True
                    ) is None and any(
                        pipeline.store.history(tid) is not None
                        for tid in pipeline.store.buffers
                    ):
                        self.status = "Loading Transformer"
                with self.lock:
                    predictor_choice = self.predictor_choice
                if hasattr(pipeline, "set_predictor"):
                    pipeline.set_predictor(predictor_choice)
                result = pipeline.process(packet)
                with self.lock:
                    if generation != self.generation:
                        continue
                    repository.append(result)
                    self.device = getattr(pipeline.detector, "device", "cpu")
                    self.processed += 1
                    now = monotonic()
                    self.processing_fps = self.processed / max(now - started, 1e-9)
                    self.recent.append(now)
                    self.rolling_fps = (
                        (len(self.recent) - 1) / max(now - self.recent[0], 1e-9)
                        if len(self.recent) > 1
                        else 0
                    )
                    self.status = result.model_state
                    self.model_error = getattr(pipeline.predictions, "error", None)
                    self._drain(self.results)
                    self.results.put_nowait(result)
                    if self.preview_generation == generation:
                        self.preview_generation = None
                        self.step_pending.clear()
                    self.state = "paused" if self.paused.is_set() else "running"
        except Exception as error:
            self._fail(error)
        finally:
            self.stopping.set()
            try:
                if repository is not None:
                    snapshot = self.snapshot()
                    repository.close(
                        {
                            "dropped_frames": snapshot.dropped,
                            "processing_fps": snapshot.processing_fps,
                            "source_fps": snapshot.source_fps,
                            "status": "error" if snapshot.error else "completed",
                            "error": snapshot.error,
                        }
                    )
            except Exception as error:
                self._fail(error)
            self._done(self.processing_done)

    def set_predictor(self, name):
        if name not in {"transformer", "imm"}:
            raise ValueError("Invalid predictor")
        with self.lock:
            self.predictor_choice = name

    def poll(self):
        with self.lock:
            try:
                result = self.results.get_nowait()
                return result if result.packet.segment == self.generation else None
            except Empty:
                return None

    def seek(self, frame_index):
        with self.lock:
            if not self.snapshot().can_seek:
                return False
            self.generation += 1
            preview = self.paused.is_set()
            self.preview_generation = self.generation if preview else None
            self.step_pending.set() if preview else self.step_pending.clear()
            self._drain(self.frames)
            self._drain(self.results)
            self._drain(self.commands)
            self.commands.put_nowait(
                SeekRequest(int(frame_index), self.generation, preview)
            )
            self.state = "seeking"
            return True

    def step(self, frame_index):
        with self.lock:
            if not self.snapshot().can_seek:
                return False
            self.paused.set()
            return self.seek(frame_index)

    def toggle_pause(self):
        with self.lock:
            if not self.snapshot().can_pause:
                return False
            if self.paused.is_set():
                if self.live:
                    self.generation += 1
                    self._drain(self.frames)
                    self._drain(self.results)
                self.recent.clear()
                self.rolling_fps = 0
                self.paused.clear()
                self.state = "running"
            else:
                self.paused.set()
                self.state = "paused"
            return True

    def stop(self):
        with self.lock:
            if not self.finished.is_set() and self.state != "error":
                self.state = "stopping"
            self.stopping.set()
            self.paused.clear()

    def join(self, timeout=None):
        deadline = monotonic() + timeout if timeout is not None else None
        for thread in self.threads:
            thread.join(
                max(0, deadline - monotonic()) if deadline is not None else None
            )
