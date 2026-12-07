"""Auditable coordinate dataset preparation; this module never trains models.

CSV schema: sources: video_id,source_group_id,split,width,height,provenance_verified.
Annotations: video_id,object_id,timestamp_s,x,y,verified (centres in pixels).
Archive labels are publisher annotations, not independently human re-verified.
"""

from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter, defaultdict
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _true(value):
    return str(value).lower() in ("1", "true", "yes")


def build_dataset(
    annotations_csv,
    sources_csv,
    output_dir,
    histories=(10, 20, 30, 60),
    horizons=(15, 30, 60, 90),
    hz=30,
    stride=15,
    max_gap_s=0.25,
):
    """Build common-anchor master.npz. X[:,-L:], Y[:,:H] serve every L/H.

    Linear resampling uses only measurements at/before anchor for X. Future Y
    uses ground truth only, and neither side bridges gaps > max_gap_s. All
    source groups must have one explicitly assigned split. Unknown sources fail.
    """
    if (
        not isinstance(stride, (int, np.integer))
        or isinstance(stride, bool)
        or stride <= 0
        or not np.isfinite(hz)
        or hz <= 0
        or not np.isfinite(max_gap_s)
        or max_gap_s <= 0
        or not histories
        or not horizons
        or any(
            not isinstance(video_id, (int, np.integer))
            or isinstance(video_id, bool)
            or video_id < 1
            for video_id in (*histories, *horizons)
        )
    ):
        raise ValueError(
            "Finite positive sampling values and integer lengths/stride required"
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with open(sources_csv, encoding="utf-8") as stream:
        sources = list(csv.DictReader(stream))
    source_by_video, groups = _index_sources(sources)
    tracks = defaultdict(list)
    rejected = Counter()
    with open(annotations_csv, encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["video_id"] not in source_by_video:
                raise ValueError("Annotation source missing")
            if not _true(r["verified"]):
                rejected["unverified_annotations"] += 1
                continue
            t, x, y = map(float, (r["timestamp_s"], r["x"], r["y"]))
            if not np.isfinite([t, x, y]).all():
                raise ValueError("Non-finite annotation")
            source = source_by_video[r["video_id"]]
            frame_width, frame_height = float(source["width"]), float(source["height"])
            if not (0 <= x <= frame_width and 0 <= y <= frame_height):
                rejected["outside_frame_annotations"] += 1
                continue
            tracks[(r["video_id"], r["object_id"])].append(
                (t, x / frame_width, y / frame_height)
            )
    ml, mh = max(histories), max(horizons)
    X, Y, metadata = [], [], []

    def sample(t, xy, q, anchor=None):
        if anchor is not None:
            keep = t <= anchor + 1e-9
            t, xy = t[keep], xy[keep]
        right = np.searchsorted(t, q, side="left")
        right = np.clip(right, 0, len(t) - 1)
        exact = np.isclose(t[right], q, rtol=0, atol=1e-8)
        left = np.where(exact, right, right - 1)
        if np.any(left < 0) or np.any(q > t[-1] + 1e-8):
            return None
        if np.any((t[right] - t[left]) > max_gap_s + 1e-8):
            return None
        return np.column_stack([np.interp(q, t, xy[:, c]) for c in (0, 1)])

    past_steps = np.arange(ml - 1, -1, -1)
    future_steps = np.arange(1, mh + 1)
    for (video, obj), rows in sorted(tracks.items()):
        a = np.asarray(sorted(rows))
        t, xy = a[:, 0], a[:, 1:]
        if np.any(np.diff(t) <= 0):
            raise ValueError("Duplicate/non-increasing track timestamps")
        start = int(np.ceil(t[0] * hz - 1e-8)) + ml - 1
        stop = int(np.floor(t[-1] * hz + 1e-8)) - mh
        # Start on a grid point that coincides with a recorded observation.
        while start <= stop and not np.any(
            np.isclose(t, start / hz, rtol=0, atol=1e-8)
        ):
            start += 1
        for k in range(start, stop + 1, stride):
            anchor = k / hz
            past = sample(t, xy, (k - past_steps) / hz, anchor)
            future = sample(t, xy, (k + future_steps) / hz)
            if past is None or future is None:
                rejected["gap_or_noncausal_windows"] += 1
                continue
            source = source_by_video[video]
            idx = len(X)
            X.append(past)
            Y.append(future)
            metadata.append(
                dict(
                    window_id=f"w{idx:09d}",
                    video_id=video,
                    object_id=obj,
                    source_group_id=source["source_group_id"],
                    split=source["split"],
                    anchor_s=anchor,
                    width=float(source["width"]),
                    height=float(source["height"]),
                )
            )
    if not X:
        raise ValueError("No eligible common-anchor windows")
    arrays = dict(X=np.asarray(X, dtype=np.float32), Y=np.asarray(Y, dtype=np.float32))
    for key in metadata[0]:
        arrays[key] = np.asarray([m[key] for m in metadata])
    # Reject duplicate trajectory windows that appear in different splits.
    fingerprints = {}
    for x, y, m in zip(arrays["X"], arrays["Y"], metadata):
        fp = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
        if fp in fingerprints and fingerprints[fp] != m["split"]:
            raise ValueError("Identical windows cross splits")
        fingerprints[fp] = m["split"]
    for split in ("train", "validation", "test"):
        arrays[split + "_indices"] = np.flatnonzero(arrays["split"] == split)
        if not len(arrays[split + "_indices"]):
            raise ValueError(f"Empty split: {split}")
    np.savez_compressed(output / "master.npz", **arrays)
    _csv(output / "windows.csv", metadata, list(metadata[0]))
    manifest = dict(
        schema_version=1,
        status="publisher_annotations_pending_independent_review",
        arrays="master.npz",
        sha256=sha256(output / "master.npz"),
        histories=list(histories),
        horizons=list(horizons),
        max_history=ml,
        max_horizon=mh,
        hz=hz,
        stride=stride,
        max_gap_s=max_gap_s,
        coordinate_units="frame_normalized_xy",
        sources_sha256=sha256(sources_csv),
        annotations_sha256=sha256(annotations_csv),
        windows=len(X),
        split_counts=dict(Counter(m["split"] for m in metadata)),
        source_groups=dict(Counter(groups.values())),
        rejections=dict(rejected),
    )
    manifest["annotation_policy"] = (
        "publisher labels accepted; not independent manual verification"
    )
    manifest["source_group_independence"] = (
        "conservative date_time grouping inferred from archive names"
    )
    manifest["source_fps"] = sorted(
        {float(source["fps"]) for source in sources if source.get("fps")}
    )
    manifest["resampling"] = (
        "linear interpolation; anchors are observed source timestamps; history is causal"
    )
    per_video = []
    for video_id, source in sorted(source_by_video.items()):
        vm = [m for m in metadata if m["video_id"] == video_id]
        per_video.append(
            dict(
                video_id=video_id,
                source_group_id=source["source_group_id"],
                split=source["split"],
                windows=len(vm),
                sha256=source.get("sha256"),
                source_fps=source.get("fps"),
            )
        )
    audit = dict(
        status="passed_automated_checks_pending_independent_review",
        group_overlap=False,
        duplicate_windows_across_splits=False,
        duplicate_source_sha_across_splits=False,
        per_video=per_video,
        rejections=dict(rejected),
        master_sha256=manifest["sha256"],
    )
    (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return output / "manifest.json"


def import_antiuav_zip(archive, output_dir, modality="visible"):
    """Read publisher boxes and probe actual MP4 headers, one temp file at a time.

    Trailing clip number is removed for conservative source groups. Official
    group conflicts are rejected. No arbitrary frame rate or resolution assumed.
    Original labels are accepted as publisher ground truth, not manual review.
    """
    if modality not in ("visible", "infrared", "both"):
        raise ValueError("Unknown modality")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sources = []
    rows = []
    audit = {
        "archive": str(Path(archive).resolve()),
        "archive_sha256": sha256(archive),
        "annotation_origin": "publisher ground-truth boxes; not independently re-verified",
        "group_rule": "first two underscore-delimited sequence tokens (recording date/time)",
        "timestamp_origin": "frame_index / probed nominal FPS; original capture timestamps unavailable",
        "excluded": dict(),
        "group_conflicts": [],
    }
    with zipfile.ZipFile(archive) as z:
        names = [
            n for n in z.namelist() if n.endswith(("/visible.json", "/infrared.json"))
        ]
        names = [
            n
            for n in names
            if modality == "both" or n.endswith("/" + modality + ".json")
        ]
        group_splits = defaultdict(set)
        for n in names:
            split, seq, _ = n.split("/")
            group_splits["_".join(seq.split("_")[:2])].add(
                {"val": "validation"}.get(split, split)
            )
        conflicts = {g: source for g, source in group_splits.items() if len(source) > 1}
        audit["group_conflicts"] = {
            g: sorted(source) for g, source in conflicts.items()
        }
        if conflicts:
            # Deterministic group split supersedes official clip splits to prevent leakage.
            gids = sorted(
                group_splits,
                key=lambda g: hashlib.sha256(
                    ("trajectory-v1:" + g).encode()
                ).hexdigest(),
            )
            n = len(gids)
            assigned = {
                g: (
                    "train"
                    if i < int(0.7 * n)
                    else "validation" if i < int(0.85 * n) else "test"
                )
                for i, g in enumerate(gids)
            }
            audit["split_policy"] = (
                "deterministic SHA256-ranked source groups 70/15/15; official clip splits retained as metadata"
            )
        else:
            assigned = {g: next(iter(source)) for g, source in group_splits.items()}
            audit["split_policy"] = (
                "official splits, checked at conservative source-group level"
            )
        for n in sorted(names):
            original_split, seq, filename = n.split("/")
            mode = filename[:-5]
            group = "_".join(seq.split("_")[:2])
            video = n[:-5] + ".mp4"
            label = json.loads(z.read(n))
            rects, exists = label["gt_rect"], label["exist"]
            if len(rects) != len(exists):
                raise ValueError("Box/existence count mismatch")
            with tempfile.TemporaryDirectory() as temp:
                local = Path(temp) / "video.mp4"
                with z.open(video) as fi, open(local, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                info = json.loads(
                    subprocess.check_output(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-select_streams",
                            "v:0",
                            "-show_entries",
                            "stream=width,height,avg_frame_rate,nb_frames",
                            "-of",
                            "json",
                            str(local),
                        ]
                    )
                )["streams"][0]
                num, den = map(float, info["avg_frame_rate"].split("/"))
                fps = num / den
                digest = sha256(local)
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Invalid FPS")
            nf = info.get("nb_frames")
            if nf is not None and nf != "N/A" and int(nf) != len(rects):
                raise ValueError(f"Frame/annotation mismatch: {video}")
            vid = seq + "_" + mode
            sources.append(
                dict(
                    video_id=vid,
                    source_group_id=group,
                    split=assigned[group],
                    width=info["width"],
                    height=info["height"],
                    provenance_verified=1,
                    original_split=original_split,
                    archive_member=video,
                    sha256=digest,
                    fps=fps,
                    annotation_frames=len(rects),
                    modality=mode,
                )
            )
            for i, (box, exists_i) in enumerate(zip(rects, exists)):
                if not exists_i or len(box) != 4:
                    audit["excluded"]["absent_or_invalid_box"] = (
                        audit["excluded"].get("absent_or_invalid_box", 0) + 1
                    )
                    continue
                x, y, writer, h = map(float, box)
                if writer <= 0 or h <= 0:
                    continue
                rows.append(
                    dict(
                        video_id=vid,
                        object_id="uav",
                        timestamp_s=i / fps,
                        x=x + writer / 2,
                        y=y + h / 2,
                        verified=1,
                        frame_index=i,
                        annotation_origin="publisher",
                        independent_review=0,
                    )
                )
    _csv(output / "sources.csv", sources, list(sources[0]))
    _csv(output / "annotations.csv", rows, list(rows[0]))
    audit["videos"] = len(sources)
    audit["groups"] = len(group_splits)
    audit["annotations"] = len(rows)
    audit["splits"] = dict(Counter(source["split"] for source in sources))
    (output / "import_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return output / "annotations.csv", output / "sources.csv"


def audit_legacy(root, output_json):
    """Inventory only: legacy tracks are quarantined, never assigned benchmark splits."""
    entries = []
    hashes = defaultdict(list)
    for path in sorted(Path(root).rglob("*.npz")):
        digest = sha256(path)
        hashes[digest].append(str(path))
        try:
            with np.load(path, allow_pickle=False) as z:
                shapes = {k: list(z[k].shape) for k in z.files}
            error = None
        except Exception as e:
            shapes = {}
            error = str(e)
        entries.append(
            dict(
                path=str(path),
                sha256=digest,
                bytes=path.stat().st_size,
                shapes=shapes,
                error=error,
            )
        )
    result = dict(
        status="quarantined_unknown_provenance",
        files=entries,
        duplicate_groups=[p for p in hashes.values() if len(p) > 1],
    )
    Path(output_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("import-antiuav")
    a.add_argument("archive")
    a.add_argument("output")
    a.add_argument(
        "--modality", default="visible", choices=["visible", "infrared", "both"]
    )
    chunk = sub.add_parser("build")
    chunk.add_argument("annotations")
    chunk.add_argument("sources")
    chunk.add_argument("output")
    chunk.add_argument("--stride", type=int, default=15)
    chunk.add_argument("--hz", type=float, default=30)
    chunk.add_argument(
        "--histories",
        type=lambda x: tuple(map(int, x.split(","))),
        default=(10, 20, 30, 60),
    )
    chunk.add_argument(
        "--horizons",
        type=lambda x: tuple(map(int, x.split(","))),
        default=(15, 30, 60, 90),
    )
    chunk.add_argument("--max-gap", type=float, default=0.25)
    c = sub.add_parser("audit-legacy")
    c.add_argument("root")
    c.add_argument("output")
    args = p.parse_args()
    if args.action == "import-antiuav":
        print(import_antiuav_zip(args.archive, args.output, args.modality))
    elif args.action == "build":
        print(
            build_dataset(
                args.annotations,
                args.sources,
                args.output,
                histories=args.histories,
                horizons=args.horizons,
                hz=args.hz,
                stride=args.stride,
                max_gap_s=args.max_gap,
            )
        )
    else:
        audit_legacy(args.root, args.output)


def _index_sources(sources):
    source_by_video, groups, hashes = {}, {}, {}
    for source in sources:
        video_id, g, split = (
            source["video_id"],
            source["source_group_id"],
            source["split"],
        )
        if (
            video_id in source_by_video
            or not g
            or split not in ("train", "validation", "test")
            or not _true(source["provenance_verified"])
        ):
            raise ValueError(
                "Unique videos, verified provenance and explicit splits required"
            )
        if g in groups and groups[g] != split:
            raise ValueError("Source group crosses splits")
        groups[g] = split
        source_by_video[video_id] = source
        digest = source.get("sha256")
        if digest and digest in hashes and hashes[digest] != split:
            raise ValueError("Duplicate source video crosses splits")
        if digest:
            hashes[digest] = split
        if (
            not np.isfinite([float(source["width"]), float(source["height"])]).all()
            or float(source["width"]) <= 0
            or float(source["height"]) <= 0
        ):
            raise ValueError("Invalid dimensions")
    return source_by_video, groups


if __name__ == "__main__":
    main()
