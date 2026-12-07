"""Presentation state independent of Kivy, including session replacement and retention."""

from dataclasses import dataclass
from time import monotonic


class SessionCoordinator:
    def __init__(self, factory):
        self.factory = factory
        self.controller = None
        self.pending = None
        self.completed_path = None
        self.started_at = 0.0

    def open(self, config, location):
        self.pending = config, location
        if self.controller and not self.controller.finished.is_set():
            self.controller.stop()
        return self.pump()

    def pump(self):
        if self.controller:
            snapshot = self.controller.snapshot()
            if snapshot.finished and snapshot.session_path:
                self.completed_path = snapshot.session_path
        if self.pending and (
            self.controller is None or self.controller.finished.is_set()
        ):
            config, location = self.pending
            self.pending = None
            self.controller = self.factory(config)
            self.started_at = monotonic()
            self.controller.start(location)
            return True
        return False

    def stop(self):
        self.pending = None
        if self.controller:
            self.controller.stop()

    @property
    def session_path(self):
        return (
            self.controller.snapshot().session_path if self.controller else None
        ) or self.completed_path


@dataclass
class ObjectState:
    observation: object
    last_seen: float
    history: int
    duration: float
    predicting: bool
    lost: bool = False


class ObjectRegistry:
    def __init__(self, retention=2.0):
        self.retention = retention
        self.objects = {}
        self.selected = None
        self.segment = None

    def update(self, result):
        if self.segment != result.packet.segment:
            self.clear()
            self.segment = result.packet.segment
        now = result.packet.timestamp
        active = set()
        for observation in result.tracks:
            tid = observation.track_id
            active.add(tid)
            self.objects[tid] = ObjectState(
                observation,
                now,
                result.history_counts.get(tid, 0),
                result.track_durations.get(tid, 0),
                tid in result.transformer or tid in result.imm,
            )
        for tid, item in list(self.objects.items()):
            if tid not in active:
                item.lost, item.predicting = True, False
                if now - item.last_seen >= self.retention:
                    del self.objects[tid]
                    if self.selected == tid:
                        self.selected = None

    def select(self, tid):
        self.selected = None if self.selected == tid else tid

    def clear(self):
        self.objects.clear()
        self.selected = None
        self.segment = None


def control_availability(snapshot, has_frame=False, exporting=False):
    if snapshot is None:
        return dict(
            pause=False,
            restart=False,
            step=False,
            stop=False,
            screenshot=False,
            export=False,
            settings=True,
        )
    return dict(
        pause=snapshot.can_pause,
        restart=snapshot.seekable
        and snapshot.state in {"running", "paused", "seeking", "completed"},
        step=snapshot.can_seek and has_frame,
        stop=snapshot.state in {"opening", "running", "paused", "seeking"},
        screenshot=has_frame and snapshot.session_path is not None,
        export=snapshot.session_path is not None and not exporting,
        settings=snapshot.state in {"completed", "error", "idle"},
    )
