"""Append-only session data; no GUI dependencies or unbounded RAM archive."""

import csv
import json
from datetime import datetime, timezone
from uuid import uuid4
from pathlib import Path


TIMING_FIELDS = (
    "detector_ms",
    "tracking_ms",
    "camera_ms",
    "transformer_ms",
    "imm_ms",
    "processing_ms",
    "end_to_end_ms",
)


class SessionRepository:
    def __init__(self, config):
        self.path = Path(config.output_directory) / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_"
            + uuid4().hex[:8]
        )
        self.path.mkdir(parents=True)
        (self.path / "screenshots").mkdir()
        (self.path / "config.json").write_text(
            json.dumps(config.to_dict(), indent=2), encoding="utf-8"
        )
        self.config = config
        self.files = [
            open(self.path / name, "w", newline="", encoding="utf-8")
            for name in ("tracks.csv", "predictions.csv", "frames.csv", "camera.csv")
        ]
        self.tracks, self.predictions, self.frames, self.camera = map(
            csv.writer, self.files
        )
        self.tracks.writerow(
            [
                "segment",
                "frame_index",
                "timestamp",
                "track_id",
                "x1",
                "y1",
                "x2",
                "y2",
                "confidence",
                "class_id",
            ]
        )
        self.predictions.writerow(
            [
                "segment",
                "frame_index",
                "timestamp",
                "track_id",
                "predictor",
                "step",
                "future_timestamp",
                "x",
                "y",
            ]
        )
        self.frames.writerow(
            [
                "segment",
                "frame_index",
                "timestamp",
                "source_fps",
                "tracks",
                *TIMING_FIELDS,
            ]
        )
        self.camera.writerow(
            [
                "segment",
                "frame_index",
                "timestamp",
                "epoch",
                "state",
                *[f"m{row}{col}" for row in range(3) for col in range(3)],
            ]
        )
        self.count = 0
        self.totals = {}
        self.closed = False

    def append(self, result):
        packet = result.packet
        if result.camera_transform is not None:
            self.camera.writerow(
                [
                    packet.segment,
                    packet.frame_index,
                    packet.timestamp,
                    result.camera_epoch,
                    result.camera_state,
                    *(value for row in result.camera_transform for value in row),
                ]
            )
        for track in result.tracks:
            self.tracks.writerow(
                [
                    packet.segment,
                    packet.frame_index,
                    packet.timestamp,
                    track.track_id,
                    *track.bbox,
                    track.confidence,
                    track.class_id,
                ]
            )
        for name in ("transformer", "imm"):
            for track_id, positions in getattr(result, name).items():
                for step, (x, y) in enumerate(positions, 1):
                    self.predictions.writerow(
                        [
                            packet.segment,
                            packet.frame_index,
                            packet.timestamp,
                            track_id,
                            name,
                            step,
                            packet.timestamp + step / self.config.model_hz,
                            x,
                            y,
                        ]
                    )
        keys = TIMING_FIELDS
        self.frames.writerow(
            [
                packet.segment,
                packet.frame_index,
                packet.timestamp,
                packet.source_fps,
                len(result.tracks),
                *(result.timings.get(key, 0) for key in keys),
            ]
        )
        self.count += 1
        for key, value in result.timings.items():
            self.totals[key] = self.totals.get(key, 0) + value
        if self.count % 30 == 0:
            self.flush()

    def flush(self, metadata=None):
        for handle in self.files:
            handle.flush()
        metrics = {
            "processed_frames": self.count,
            "mean_timings": {
                key: value / max(1, self.count) for key, value in self.totals.items()
            },
            "accuracy_metrics": None,
            "accuracy_note": "Ground truth is required for RMSE/ADE/FDE",
            "camera_mode": self.config.camera_mode,
            "forecast_coordinates": "Current image basis; future camera motion is not extrapolated",
            "camera_transforms": "camera.csv maps reference to image; epoch changes reset the reference",
        }
        metrics.update(metadata or {})
        target = self.path / "metrics.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        temporary.replace(target)

    def close(self, metadata=None):
        if self.closed:
            return
        self.flush(metadata)
        for handle in self.files:
            handle.close()
        self.closed = True
