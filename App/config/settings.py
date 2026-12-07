"""Portable, validated settings shared by the UI, workers and experiments."""

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AppConfig:
    detector_weights: Path = ROOT / "models/yolo/best.pt"
    trajectory_weights: Path = ROOT / "models/trajectory/multiscale_v19/best.pth"
    output_directory: Path = ROOT / "runs"
    mode: str = "analysis"
    playback_speed: float = 1.0
    device: str = "auto"
    detector_confidence: float = 0.1
    detector_iou: float = 0.3
    track_high_threshold: float = 0.25
    track_low_threshold: float = 0.1
    new_track_threshold: float = 0.25
    track_match_threshold: float = 0.8
    track_buffer: int = 30
    model_hz: float = 30.0
    history_points: int = 30
    forecast_points: int = 60
    history_capacity: int = 600
    trail_points: int = 60
    max_gap_seconds: float = 0.25
    track_ttl_seconds: float = 3.0
    fallback_fps: float = 30.0
    transformer_enabled: bool = True
    imm_enabled: bool = True
    camera_mode: str = "static"
    prediction_hz: float = 10.0
    realtime_predictor: str = "transformer"

    def __post_init__(self):
        if self.mode not in {"analysis", "realtime"}:
            raise ValueError("mode must be analysis or realtime")
        if self.camera_mode not in {"static", "compensated"}:
            raise ValueError("camera_mode must be static or compensated")
        if self.realtime_predictor not in {"transformer", "imm"}:
            raise ValueError("Invalid realtime predictor")
        if self.device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("Unsupported device")
        for name in (
            "prediction_hz",
            "model_hz",
            "fallback_fps",
            "max_gap_seconds",
            "track_ttl_seconds",
            "playback_speed",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        for name in (
            "history_points",
            "forecast_points",
            "history_capacity",
            "trail_points",
            "track_buffer",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        if self.history_capacity < self.history_points:
            raise ValueError("History capacity is smaller than the model input")
        if not 0 <= self.detector_confidence <= 1 or not 0 <= self.detector_iou <= 1:
            raise ValueError("Detector thresholds must be in [0, 1]")
        if not 0 <= self.track_low_threshold <= self.track_high_threshold <= 1:
            raise ValueError("Invalid tracking thresholds")
        if (
            not 0 <= self.new_track_threshold <= 1
            or not 0 <= self.track_match_threshold <= 1
        ):
            raise ValueError("Invalid new-track or matching threshold")

    def to_dict(self):
        return {
            key: str(value) if isinstance(value, Path) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        values = json.loads(path.read_text(encoding="utf-8"))
        for key in ("detector_weights", "trajectory_weights", "output_directory"):
            if key in values:
                candidate = Path(values[key]).expanduser()
                values[key] = (
                    candidate if candidate.is_absolute() else path.parent / candidate
                )
        return cls(**values)
