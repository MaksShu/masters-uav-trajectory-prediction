from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class FramePacket:
    frame: Any  # BGR throughout processing; converted only at the UI boundary
    frame_index: int
    timestamp: float
    source_fps: float
    captured_at: float
    segment: int = 0


@dataclass(frozen=True)
class TrackObservation:
    track_id: int
    bbox: tuple
    confidence: float
    class_id: int
    timestamp: float

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)


@dataclass(frozen=True)
class FrameResult:
    packet: FramePacket
    tracks: tuple = ()
    trails: dict = field(default_factory=dict)
    transformer: dict = field(default_factory=dict)
    imm: dict = field(default_factory=dict)
    history_counts: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    model_state: str = "Ready"
    track_durations: dict = field(default_factory=dict)
    camera_state: str = "Static"
    camera_transform: Any = None
    camera_epoch: int = 0
