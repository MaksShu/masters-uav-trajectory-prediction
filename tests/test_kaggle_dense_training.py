"""Training densification must never change or borrow held-out trajectories."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.kaggle.dense_training import build_dense_training, load_dense_training


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fixture(directory, gap=False, future_change=None, heldout_invalid=False):
    directory.mkdir(parents=True, exist_ok=True)
    sources, annotations = [], []
    for i, split in enumerate(("train", "validation", "test")):
        sources.append(
            dict(
                video_id=f"v{i}",
                source_group_id=f"g{i}",
                split=split,
                width=1920,
                height=1080,
                provenance_verified=1,
                fps=20,
                sha256=f"video-{i}",
            )
        )
        for step in range(141):
            t = step / 20
            if gap and i == 0 and 2 <= t < 3:
                continue
            x, y = 200 + 10 * t + i, 100 + 20 * t + i
            if future_change is not None and i == 0 and t > future_change:
                x += 400
            if heldout_invalid and i != 0:
                t, x, y = "not parsed", "not parsed", "not parsed"
            annotations.append(
                dict(
                    video_id=f"v{i}",
                    object_id="uav",
                    timestamp_s=t,
                    x=x,
                    y=y,
                    verified=1,
                )
            )
    write_csv(directory / "sources.csv", sources)
    write_csv(directory / "annotations.csv", annotations)
    # The reference master is a sealed evaluation artifact. The densifier has
    # no reason to load or rewrite any of its coordinates.
    np.savez_compressed(
        directory / "master.npz",
        X=np.zeros((3, 60, 2)),
        Y=np.zeros((3, 90, 2)),
        split=np.array(["train", "validation", "test"]),
    )
    manifest = dict(
        arrays="master.npz",
        sha256=digest(directory / "master.npz"),
        sources_sha256=digest(directory / "sources.csv"),
        annotations_sha256=digest(directory / "annotations.csv"),
        hz=30.0,
        max_gap_s=0.25,
        max_history=60,
        max_horizon=90,
        coordinate_units="frame_normalized_xy",
    )
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def update_manifest_hash(reference, field, filename):
    manifest = json.loads(reference.read_text())
    manifest[field] = digest(reference.parent / filename)
    reference.write_text(json.dumps(manifest))


def test_native_anchors_keep_full_30hz_horizon_and_original_master(tmp_path):
    reference = fixture(tmp_path / "reference")
    original_bytes = (reference.parent / "master.npz").read_bytes()
    path = build_dense_training(reference, tmp_path / "dense")
    data = load_dense_training(path)
    assert data["X"].shape == (81, 30, 2)
    assert data["Y"].shape == (81, 60, 2)
    anchors = data["anchor_s"]
    assert anchors[0] == pytest.approx(1.0) and anchors[-1] == pytest.approx(5.0)
    assert np.allclose(anchors * 20, np.round(anchors * 20))
    # Every native timestamp is allowed, including those off the old global
    # 30 Hz phase; the prediction grid itself is still exactly 30 Hz.
    assert np.any(np.abs(anchors * 30 - np.round(anchors * 30)) > 0.1)
    history_t = anchors[:, None] - np.arange(29, -1, -1) / 30
    future_t = anchors[:, None] + np.arange(1, 61) / 30
    expected_x = np.stack(
        [(200 + 10 * history_t) / 1920, (100 + 20 * history_t) / 1080], axis=-1
    )
    expected_y = np.stack(
        [(200 + 10 * future_t) / 1920, (100 + 20 * future_t) / 1080], axis=-1
    )
    assert np.allclose(data["X"], expected_x, atol=1e-7)
    assert np.allclose(data["Y"], expected_y, atol=1e-7)
    assert (reference.parent / "master.npz").read_bytes() == original_bytes
    assert set(data["groups"]) == {"g0"} and set(data["split"]) == {"train"}
    assert np.array_equal(data["groups"], data["source_group_id"])
    assert np.array_equal(data["window_ids"], data["window_id"])


def test_heldout_annotation_values_are_never_parsed_or_retained(tmp_path):
    reference = fixture(tmp_path / "reference", heldout_invalid=True)
    path = build_dense_training(reference, tmp_path / "dense")
    data = load_dense_training(path)
    assert set(data["video_id"]) == {"v0"}
    manifest = json.loads(path.with_name("dense_manifest.json").read_text())
    assert manifest["heldout_annotation_rows_skipped"] == 282
    assert manifest["retained_training_annotations"] == 141
    assert manifest["train_source_groups"] == ["g0"]
    assert manifest["split_counts"] == {"train": 81}
    assert np.isfinite(data["X"]).all() and np.isfinite(data["Y"]).all()


def test_future_changes_cannot_change_history_at_observed_anchor(tmp_path):
    original = fixture(tmp_path / "original")
    changed = fixture(tmp_path / "changed", future_change=1.05)
    a = load_dense_training(build_dense_training(original, tmp_path / "dense_a"))
    b = load_dense_training(build_dense_training(changed, tmp_path / "dense_b"))
    ia, ib = (
        np.flatnonzero(np.isclose(a["anchor_s"], 1.05))[0],
        np.flatnonzero(np.isclose(b["anchor_s"], 1.05))[0],
    )
    assert np.array_equal(a["X"][ia], b["X"][ib])
    assert not np.array_equal(a["Y"][ia], b["Y"][ib])


def test_windows_never_cross_native_observation_gaps(tmp_path):
    reference = fixture(tmp_path / "reference", gap=True)
    data = load_dense_training(build_dense_training(reference, tmp_path / "dense"))
    # Neither segment before the gap has enough context/future for this task;
    # the first eligible anchor is one second into the post-gap segment.
    assert data["anchor_s"].min() == pytest.approx(4.0)
    assert np.all(data["anchor_s"] - 29 / 30 >= 3 - 1e-8)
    assert len(data["X"]) == 21


@pytest.mark.parametrize("filename", ["master.npz", "sources.csv", "annotations.csv"])
def test_reference_checksums_are_required_before_building(tmp_path, filename):
    reference = fixture(tmp_path / "reference")
    path = reference.parent / filename
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        build_dense_training(reference, tmp_path / "dense")
    assert not (tmp_path / "dense").exists()


def test_source_group_overlap_is_rejected(tmp_path):
    reference = fixture(tmp_path / "reference")
    path = reference.parent / "sources.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    rows[1]["source_group_id"] = rows[0]["source_group_id"]
    write_csv(path, rows)
    update_manifest_hash(reference, "sources_sha256", "sources.csv")
    with pytest.raises(ValueError, match="crosses splits"):
        build_dense_training(reference, tmp_path / "dense")


def test_duplicate_training_timestamp_is_rejected(tmp_path):
    reference = fixture(tmp_path / "reference")
    path = reference.parent / "annotations.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    rows.append(rows[0].copy())
    write_csv(path, rows)
    update_manifest_hash(reference, "annotations_sha256", "annotations.csv")
    with pytest.raises(ValueError, match="Duplicate/non-increasing"):
        build_dense_training(reference, tmp_path / "dense")


def test_cache_is_reused_only_for_same_immutable_training_spec(tmp_path):
    reference = fixture(tmp_path / "reference")
    path = build_dense_training(reference, tmp_path / "dense")
    before = path.stat().st_mtime_ns
    assert build_dense_training(reference, path.parent) == path
    assert path.stat().st_mtime_ns == before
    with pytest.raises(ValueError, match="plan changed"):
        build_dense_training(reference, path.parent, L=20)
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_dense_training(path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        build_dense_training(reference, path.parent)


@pytest.mark.parametrize(
    "updates", [{"L": True}, {"L": 0}, {"H": 1.5}, {"H": 0}, {"L": 61}]
)
def test_invalid_requested_lengths_fail(tmp_path, updates):
    reference = fixture(tmp_path / "reference")
    with pytest.raises(ValueError):
        build_dense_training(reference, tmp_path / "dense", **updates)


def test_missing_usable_training_data_fails_explicitly(tmp_path):
    reference = fixture(tmp_path / "reference")
    path = reference.parent / "annotations.csv"
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["video_id"] == "v0":
            row["verified"] = "0"
    write_csv(path, rows)
    update_manifest_hash(reference, "annotations_sha256", "annotations.csv")
    with pytest.raises(ValueError, match="No eligible"):
        build_dense_training(reference, tmp_path / "dense")
