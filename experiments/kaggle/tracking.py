"""Optional detector + ByteTrack export; no detector download or training.

Coordinates are pixels. Matching is an evaluation-only association and must
never replace detector coordinates with reference annotations.
"""

import csv
import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
import numpy as np

FIELDS = [
    "video_id",
    "source_group_id",
    "split",
    "track_id",
    "frame_index",
    "timestamp_s",
    "x",
    "y",
    "x1",
    "y1",
    "x2",
    "y2",
    "confidence",
    "class_id",
    "width",
    "height",
    "coordinate_source",
]


def _digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def extract_tracks(archive, sources_csv, weights, output_csv, max_videos=None):
    """Stream source archive videos through supplied local YOLO weights.

    A fresh YOLO instance per video resets ByteTrack IDs. Every source frame is
    processed in order. Missing detections yield no rows (no invented samples).
    Ultralytics defaults use ByteTrack tracker configuration explicitly.
    """
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(
            "Supply existing local detector weights; downloads are disabled"
        )
    if max_videos is not None and max_videos < 1:
        raise ValueError("max_videos must be positive")
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with open(sources_csv, encoding="utf-8") as stream:
        sources = list(csv.DictReader(stream))
    if max_videos is not None:
        sources = sources[:max_videos]
    if len({s["video_id"] for s in sources}) != len(sources):
        raise ValueError("Duplicate source video_id")
    provenance = {
        "status": "running",
        "started_at_unix": time.time(),
        "weights_sha256": _digest(weights),
        "weights_file": weights.name,
        "archive_sha256": _digest(archive),
        "sources_sha256": _digest(sources_csv),
        "tracker": "bytetrack.yaml",
        "coordinate_units": "pixels",
        "timestamp_policy": "frame_index / source_fps",
        "detector_confidence": 0.1,
        "detector_iou": 0.7,
        "detector_image_size": 640,
        "videos": [],
    }
    log = output.with_suffix(".provenance.json")

    def save():
        log.write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    save()
    try:
        # Optional dependencies load only on explicit extraction, after status setup.
        import cv2
        import ultralytics
        from ultralytics import YOLO

        provenance.update(ultralytics=ultralytics.__version__, opencv=cv2.__version__)
        save()
        with (
            zipfile.ZipFile(archive) as bundle,
            tempfile.TemporaryDirectory(prefix="trajectory-track-") as temp,
            output.open("w", newline="", encoding="utf-8") as stream,
        ):
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for source in sources:
                member = source["archive_member"]
                path = Path(temp) / "source.mp4"
                with (
                    bundle.open(member) as source_stream,
                    path.open("wb") as target_stream,
                ):
                    shutil.copyfileobj(source_stream, target_stream)
                if source.get("sha256") and _digest(path) != source["sha256"]:
                    raise ValueError("Source video checksum mismatch")
                fps = float(source["fps"])
                if not np.isfinite(fps) or fps <= 0:
                    raise ValueError("Invalid source FPS")
                model = YOLO(str(weights))
                capture = cv2.VideoCapture(str(path))
                index, count = 0, 0
                if not capture.isOpened():
                    raise ValueError(f"Cannot decode {member}")
                try:
                    while True:
                        okay, frame = capture.read()
                        if not okay:
                            break
                        height, width = frame.shape[:2]
                        if width != int(source["width"]) or height != int(
                            source["height"]
                        ):
                            raise ValueError(
                                "Frame dimensions differ from source inventory"
                            )
                        results = model.track(
                            frame,
                            persist=True,
                            tracker="bytetrack.yaml",
                            verbose=False,
                            conf=0.1,
                            iou=0.7,
                            imgsz=640,
                        )
                        boxes = results[0].boxes
                        if boxes is not None and boxes.id is not None:
                            for box, track_id, confidence, class_id in zip(
                                boxes.xyxy.cpu().numpy(),
                                boxes.id.cpu().numpy(),
                                boxes.conf.cpu().numpy(),
                                boxes.cls.cpu().numpy(),
                            ):
                                x1, y1, x2, y2 = map(float, box)
                                writer.writerow(
                                    dict(
                                        video_id=source["video_id"],
                                        source_group_id=source["source_group_id"],
                                        split=source["split"],
                                        track_id=int(track_id),
                                        frame_index=index,
                                        timestamp_s=index / fps,
                                        x=(x1 + x2) / 2,
                                        y=(y1 + y2) / 2,
                                        x1=x1,
                                        y1=y1,
                                        x2=x2,
                                        y2=y2,
                                        confidence=float(confidence),
                                        class_id=int(class_id),
                                        width=width,
                                        height=height,
                                        coordinate_source="yolo_bytetrack",
                                    )
                                )
                                count += 1
                        index += 1
                finally:
                    capture.release()
                provenance["videos"].append(
                    {
                        "video_id": source["video_id"],
                        "frames_decoded": index,
                        "detections": count,
                        "status": "completed" if index else "empty",
                    }
                )
                save()
                path.unlink()
        provenance["status"] = "completed"
        save()
        return provenance
    except Exception as error:
        provenance.update(status="failed", error=str(error))
        save()
        raise


def iou(box_a, box_b):
    """Intersection-over-union for x1,y1,x2,y2 boxes."""
    a, b = np.asarray(box_a, float), np.asarray(box_b, float)
    intersection = np.maximum(
        0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    ).prod()
    area_a = np.maximum(0, a[2:] - a[:2]).prod()
    area_b = np.maximum(0, b[2:] - b[:2]).prod()
    union = area_a + area_b - intersection
    return float(intersection / union) if union else 0.0


def match_frame_for_evaluation(
    observed, reference, method="iou", min_iou=0.3, max_distance_px=30.0
):
    """One-to-one greedy association within a single video/frame only.

    Returns observed/reference indices and score; unmatched references count as
    missing coverage. Reference rows are used ONLY to evaluate correspondence.
    Association must be established on history at/before forecast anchor; never
    use future targets to select a forecast input track. No coordinates change.
    """
    if method not in {"iou", "nearest"}:
        raise ValueError("Unknown matching method")
    if not 0 <= min_iou <= 1 or max_distance_px <= 0:
        raise ValueError("Invalid matching threshold")
    for row in list(observed) + list(reference):
        if row.get("video_id") is None or row.get("frame_index") is None:
            raise ValueError("Matching requires explicit video_id and frame_index")
    candidates = []
    for observed_index, observation in enumerate(observed):
        for reference_index, reference_row in enumerate(reference):
            if observation.get("video_id") != reference_row.get(
                "video_id"
            ) or observation.get("frame_index") != reference_row.get("frame_index"):
                continue
            if method == "iou":
                score = iou(
                    [observation[k] for k in ("x1", "y1", "x2", "y2")],
                    [reference_row[k] for k in ("x1", "y1", "x2", "y2")],
                )
                if score >= min_iou:
                    candidates.append((-score, observed_index, reference_index, score))
            else:
                distance = float(
                    np.linalg.norm(
                        [
                            float(observation["x"]) - float(reference_row["x"]),
                            float(observation["y"]) - float(reference_row["y"]),
                        ]
                    )
                )
                if distance <= max_distance_px:
                    candidates.append(
                        (distance, observed_index, reference_index, distance)
                    )
    used_observed, used_reference, matches = set(), set(), []
    for _, observed_index, reference_index, score in sorted(candidates):
        if (
            observed_index not in used_observed
            and reference_index not in used_reference
        ):
            matches.append(
                {
                    "observed_index": observed_index,
                    "reference_index": reference_index,
                    "score": score,
                }
            )
            used_observed.add(observed_index)
            used_reference.add(reference_index)
    return {
        "matches": matches,
        "unmatched_observed": [
            i for i in range(len(observed)) if i not in used_observed
        ],
        "unmatched_reference": [
            i for i in range(len(reference)) if i not in used_reference
        ],
        "method": method,
    }
