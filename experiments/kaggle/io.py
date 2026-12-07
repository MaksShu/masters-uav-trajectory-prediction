"""Read immutable dataset bundles and crop common anchors to an experiment's L/H."""

import hashlib
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_splits(manifest_path, L=30, H=60, splits=("train", "validation", "test")):
    manifest_path = Path(manifest_path).resolve()
    manifest = read_json(manifest_path)
    raw_name = manifest.get(
        "arrays",
        manifest.get(
            "master_path",
            manifest.get("master_file", manifest.get("data_file", "master.npz")),
        ),
    )
    path = (manifest_path.parent / raw_name).resolve()
    if not path.is_relative_to(manifest_path.parent):
        raise ValueError("Dataset file must be inside the bundle")
    if (
        manifest.get("sha256")
        and hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]
    ):
        raise ValueError("Dataset checksum mismatch")
    with np.load(path, allow_pickle=False) as raw:
        x, y = raw["X"], raw["Y"]
        if (
            x.ndim != 3
            or y.ndim != 3
            or x.shape[-1] != 2
            or y.shape[-1] != 2
            or len(x) != len(y)
        ):
            raise ValueError("Invalid trajectory dimensions")
        if not (
            isinstance(L, int)
            and isinstance(H, int)
            and 2 <= L <= x.shape[1]
            and 1 <= H <= y.shape[1]
        ):
            raise ValueError("L/H outside the prepared dataset limits")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Nonfinite coordinates")
        labels = raw["split"].astype(str)
        groups = raw["source_group_id"].astype(str)
        for key in ("split", "source_group_id", "window_id", "width", "height"):
            if raw[key].shape != (len(x),):
                raise ValueError(f"Invalid metadata length: {key}")
        if set(labels) - {"train", "validation", "test"} or np.any(groups == ""):
            raise ValueError("Invalid split label or empty source group")
        if len(np.unique(raw["window_id"])) != len(x):
            raise ValueError("Window IDs must be unique")
        dimensions = np.column_stack((raw["width"], raw["height"]))
        if not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
            raise ValueError("Invalid frame dimensions")
        _validate_split_integrity(x, y, labels, groups)
        result = {}
        for split in splits:
            mask = labels == split
            if not mask.any():
                raise ValueError(f"Empty requested split: {split}")
            entry = {
                key: raw[key][mask]
                for key in raw.files
                if raw[key].ndim and len(raw[key]) == len(x)
            }
            entry.update(
                X=x[mask, -L:].astype(np.float32),
                Y=y[mask, :H].astype(np.float32),
                groups=groups[mask],
                window_ids=raw["window_id"][mask].astype(str),
            )
            entry["widths"] = entry["width"]
            entry["heights"] = entry["height"]
            result[split] = entry
    return result


def _validate_split_integrity(x, y, labels, groups):
    for group in np.unique(groups):
        if len(np.unique(labels[groups == group])) != 1:
            raise ValueError(f"Source group crosses splits: {group}")
    # Verify exact duplicate trajectories cannot cross the split boundary.
    fingerprints = {}
    for index, (past, future) in enumerate(zip(x, y)):
        key = hashlib.sha256(past.tobytes() + future.tobytes()).hexdigest()
        if key in fingerprints and fingerprints[key] != labels[index]:
            raise ValueError("Identical trajectory crosses splits")
        fingerprints[key] = labels[index]
