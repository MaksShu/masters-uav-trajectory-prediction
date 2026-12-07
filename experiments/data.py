"""Explicit source grouping prevents sliding windows from crossing dataset splits."""
import hashlib
import json
from pathlib import Path
import numpy as np


def load_manifest(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    groups, hashes, windows = {}, {}, {}
    data = {"train": [], "validation": [], "test": []}
    for item in manifest["files"]:
        split, group = item["split"], item["group"]
        if split not in data or not group:
            raise ValueError("Each file needs train/validation/test and a source group")
        if group in groups and groups[group] != split:
            raise ValueError(f"Source group {group} crosses splits")
        groups[group] = split
        filename = path.parent / item["path"]
        digest = hashlib.sha256(filename.read_bytes()).hexdigest()
        if digest in hashes and hashes[digest] != split:
            raise ValueError("Duplicate dataset content crosses splits")
        hashes[digest] = split
        with np.load(filename, allow_pickle=False) as sample:
            x, y = sample["X"].astype(np.float32), sample["Y"].astype(np.float32)
        if (x.ndim != 3 or y.ndim != 3 or x.shape[-1] != 2 or y.shape[-1] != 2
                or len(x) != len(y) or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError(f"Invalid trajectories in {filename}")
        for past, future in zip(x, y):
            fingerprint = hashlib.sha256(past.tobytes() + future.tobytes()).hexdigest()
            if fingerprint in windows and windows[fingerprint] != split:
                raise ValueError("An identical trajectory window crosses splits")
            windows[fingerprint] = split
        data[split].append((x, y))
    if any(not samples for samples in data.values()):
        raise ValueError("Manifest needs all three nonempty splits")
    merged = {split: (np.concatenate([v[0] for v in samples]), np.concatenate([v[1] for v in samples]))
              for split, samples in data.items()}
    shapes = {(x.shape[1:], y.shape[1:]) for x, y in merged.values()}
    if len(shapes) != 1:
        raise ValueError("All splits must use the same history and forecast lengths")
    return merged, manifest
