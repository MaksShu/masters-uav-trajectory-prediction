"""Training-only native-observation anchors for the unchanged resampled task.

The prepared master and its validation/test windows are read-only. Source CSV
membership is checked before any annotation coordinates are parsed, so held-out
trajectories never enter the dense training arrays. Dense anchors increase the
number of overlapping training examples, not the number of independent sources.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from .dataset import _true, sha256

_TOL = 1e-8


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _reference(reference_manifest, L, H):
    reference_manifest = Path(reference_manifest).resolve()
    manifest = json.loads(reference_manifest.read_text(encoding='utf-8'))
    hz, gap = float(manifest['hz']), float(manifest['max_gap_s'])
    if not math.isfinite(hz) or hz <= 0 or not math.isfinite(gap) or gap <= 0:
        raise ValueError('Reference frequency and gap limit must be positive and finite')
    if L > manifest.get('max_history', L) or H > manifest.get('max_horizon', H):
        raise ValueError('Requested L/H exceeds the prepared reference limits')
    if manifest.get('coordinate_units') != 'frame_normalized_xy':
        raise ValueError('Reference must use frame-normalized image coordinates')
    array = (reference_manifest.parent / manifest.get('arrays', 'master.npz')).resolve()
    if not array.is_relative_to(reference_manifest.parent):
        raise ValueError('Reference arrays must remain inside their dataset bundle')
    sources = reference_manifest.with_name('sources.csv')
    annotations = reference_manifest.with_name('annotations.csv')
    for path, key in ((array, 'sha256'), (sources, 'sources_sha256'), (annotations, 'annotations_sha256')):
        if not manifest.get(key) or sha256(path) != manifest[key]:
            raise ValueError(f'Reference checksum mismatch: {key}')
    spec = dict(schema_version=1, dataset_type='dense_training_only', L=L, H=H,
                hz=hz, max_gap_s=gap, coordinate_units='frame_normalized_xy',
                reference_manifest_sha256=sha256(reference_manifest),
                reference_dataset_sha256=manifest['sha256'],
                sources_sha256=manifest['sources_sha256'],
                annotations_sha256=manifest['annotations_sha256'],
                builder_sha256=sha256(__file__),
                anchor_policy='Every eligible verified in-frame native training observation timestamp',
                resampling='30 Hz relative to each native anchor' if hz == 30 else f'{hz:g} Hz relative to each native anchor',
                scope='Training only; validation/test master windows remain unchanged')
    return sources, annotations, spec


def _sources(path):
    videos, groups, digests = {}, {}, {}
    with path.open(encoding='utf-8', newline='') as handle:
        for source in csv.DictReader(handle):
            video, group, split = source['video_id'], source['source_group_id'], source['split']
            if (not video or video in videos or not group or split not in ('train', 'validation', 'test')
                    or not _true(source['provenance_verified'])):
                raise ValueError('Unique videos, verified provenance and explicit source splits required')
            if group in groups and groups[group] != split:
                raise ValueError('Source group crosses splits')
            groups[group] = split
            digest = source.get('sha256')
            if digest and digest in digests and digests[digest] != split:
                raise ValueError('Duplicate source video crosses splits')
            if digest:
                digests[digest] = split
            width, height = float(source['width']), float(source['height'])
            if not np.isfinite([width, height]).all() or width <= 0 or height <= 0:
                raise ValueError('Invalid source image dimensions')
            videos[video] = dict(group=group, split=split, width=width, height=height)
    if not any(s['split'] == 'train' for s in videos.values()):
        raise ValueError('Reference has no training sources')
    return videos


def _sample_segment(t, xy, queries, anchor_indices=None):
    """Vectorized interpolation with an explicit history-side information bound."""
    right = np.searchsorted(t, queries, side='left')
    right = np.clip(right, 0, len(t) - 1)
    exact = np.abs(t[right] - queries) <= _TOL
    left = np.where(exact, right, right - 1)
    valid = ((left >= 0) & (queries <= t[-1] + _TOL)).all(axis=1)
    if anchor_indices is not None:
        # Even a query just below the anchor cannot borrow a later observation.
        valid &= (right <= anchor_indices[:, None]).all(axis=1)
    left = np.clip(left, 0, len(t) - 1)
    dt = t[right] - t[left]
    fraction = np.divide(queries - t[left], dt, out=np.zeros_like(queries), where=dt > 0)
    values = xy[left] + fraction[..., None] * (xy[right] - xy[left])
    return values, valid


def build_dense_training(reference_manifest, output_dir, L=30, H=60):
    """Return dense_train.npz; validate original CSV/data hashes before building.

    The returned file is accompanied by dense_manifest.json. Repeat calls reuse
    only an identical, checksum-verified build. A changed plan or partial output
    fails explicitly rather than silently replacing an experiment's training set.
    """
    L, H = _positive_integer(L, 'L'), _positive_integer(H, 'H')
    sources_path, annotations_path, spec = _reference(reference_manifest, L, H)
    output = Path(output_dir).resolve()
    arrays_path, metadata_path = output / 'dense_train.npz', output / 'dense_manifest.json'
    if arrays_path.exists() or metadata_path.exists():
        if not arrays_path.is_file() or not metadata_path.is_file():
            raise ValueError('Incomplete dense training output; preserve and inspect before rebuilding')
        saved = json.loads(metadata_path.read_text(encoding='utf-8'))
        if saved.get('spec') != spec:
            raise ValueError('Dense training plan changed; use a new output directory')
        if sha256(arrays_path) != saved.get('sha256'):
            raise ValueError('Dense training output checksum mismatch')
        return arrays_path
    sources = _sources(sources_path)
    tracks, rejected = defaultdict(list), Counter()
    annotation_rows, retained_rows, heldout_rows = 0, 0, 0
    with annotations_path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            annotation_rows += 1
            video = row['video_id']
            if video not in sources:
                raise ValueError('Annotation source missing from the verified source manifest')
            source = sources[video]
            # Do not parse or retain timestamps, labels or coordinates for any
            # validation/test row. Only source membership is needed to skip it.
            if source['split'] != 'train':
                heldout_rows += 1
                continue
            if not _true(row['verified']):
                rejected['unverified_training_annotations'] += 1
                continue
            t, x, y = map(float, (row['timestamp_s'], row['x'], row['y']))
            if not np.isfinite([t, x, y]).all():
                raise ValueError('Non-finite training annotation')
            if not (0 <= x <= source['width'] and 0 <= y <= source['height']):
                rejected['outside_frame_training_annotations'] += 1
                continue
            if not row['object_id']:
                raise ValueError('Training object IDs must be nonempty')
            tracks[(video, row['object_id'])].append((t, x / source['width'], y / source['height']))
            retained_rows += 1
    hz, gap = spec['hz'], spec['max_gap_s']
    past_offsets = np.arange(L - 1, -1, -1) / hz
    future_offsets = np.arange(1, H + 1) / hz
    x_parts, y_parts, metadata = [], [], []
    window_count, native_anchors = 0, 0
    per_video, per_group = Counter(), Counter()
    for (video, obj), rows in sorted(tracks.items()):
        observations = np.asarray(sorted(rows), dtype=np.float64)
        t, xy = observations[:, 0], observations[:, 1:]
        if np.any(np.diff(t) <= 0):
            raise ValueError('Duplicate/non-increasing training track timestamps')
        source = sources[video]
        # A segment boundary forbids crossing a long gap even if every sampled
        # query happens to coincide exactly with a native observation.
        boundaries = np.r_[0, np.flatnonzero(np.diff(t) > gap + _TOL) + 1, len(t)]
        native_anchors += len(t)
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            ts, points = t[start:stop], xy[start:stop]
            eligible = np.flatnonzero((ts - past_offsets[0] >= ts[0] - _TOL)
                                      & (ts + future_offsets[-1] <= ts[-1] + _TOL))
            for offset in range(0, len(eligible), 2048):
                indices = eligible[offset:offset + 2048]
                anchors = ts[indices]
                past, past_valid = _sample_segment(ts, points, anchors[:, None] - past_offsets, indices)
                future, future_valid = _sample_segment(ts, points, anchors[:, None] + future_offsets)
                valid = past_valid & future_valid
                rejected['noncausal_or_unbracketed_candidates'] += int((~valid).sum())
                if not valid.any():
                    continue
                anchors = anchors[valid]
                count = len(anchors)
                x_parts.append(past[valid].astype(np.float32))
                y_parts.append(future[valid].astype(np.float32))
                metadata.append(dict(video_id=np.full(count, video), object_id=np.full(count, obj),
                                     groups=np.full(count, source['group']), anchor_s=anchors,
                                     widths=np.full(count, source['width']),
                                     heights=np.full(count, source['height'])))
                per_video[video] += count
                per_group[source['group']] += count
                window_count += count
    if not window_count:
        raise ValueError('No eligible dense training windows')
    arrays = dict(X=np.concatenate(x_parts), Y=np.concatenate(y_parts))
    arrays.update({key: np.concatenate([part[key] for part in metadata]) for key in metadata[0]})
    arrays['window_ids'] = np.asarray([f'dense_train_{i:09d}' for i in range(window_count)])
    arrays['split'] = np.full(window_count, 'train')
    train_groups = sorted({source['group'] for source in sources.values() if source['split'] == 'train'})
    result = dict(spec=spec, arrays=arrays_path.name, windows=window_count, split_counts={'train': window_count},
                  train_source_groups=train_groups, source_groups_with_windows=sorted(per_group),
                  training_tracks=len(tracks), input_annotation_rows=annotation_rows,
                  heldout_annotation_rows_skipped=heldout_rows, retained_training_annotations=retained_rows,
                  native_training_anchor_candidates=native_anchors,
                  rejections=dict(rejected), windows_per_video=dict(sorted(per_video.items())),
                  windows_per_source_group=dict(sorted(per_group.items())),
                  independent_source_count=len(per_group),
                  note='Dense overlapping training windows are not new independent trajectories.')
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output, prefix='.dense_train_', suffix='.npz', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        result['sha256'] = sha256(temporary)
        os.replace(temporary, arrays_path)
    finally:
        temporary.unlink(missing_ok=True)
    temporary_metadata = metadata_path.with_suffix('.json.tmp')
    temporary_metadata.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary_metadata, metadata_path)
    return arrays_path


def load_dense_training(npz_path):
    """Load and verify the dense train entry accepted by training.train_run."""
    npz_path = Path(npz_path).resolve()
    metadata = json.loads(npz_path.with_name('dense_manifest.json').read_text(encoding='utf-8'))
    if metadata.get('arrays') != npz_path.name or sha256(npz_path) != metadata.get('sha256'):
        raise ValueError('Dense training output checksum mismatch')
    with np.load(npz_path, allow_pickle=False) as raw:
        entry = {key: raw[key] for key in raw.files}
    count = metadata['windows']
    if (entry['X'].shape != (count, metadata['spec']['L'], 2)
            or entry['Y'].shape != (count, metadata['spec']['H'], 2)
            or not np.isfinite(entry['X']).all() or not np.isfinite(entry['Y']).all()):
        raise ValueError('Invalid dense training coordinate arrays')
    for key in ('groups', 'window_ids', 'widths', 'heights', 'split', 'video_id', 'object_id', 'anchor_s'):
        if entry[key].shape != (count,):
            raise ValueError(f'Invalid dense training metadata: {key}')
    if (not count or set(entry['split'].astype(str)) != {'train'}
            or not set(entry['groups'].astype(str)).issubset(metadata['train_source_groups'])
            or len(np.unique(entry['window_ids'])) != count
            or not np.isfinite(entry['anchor_s']).all()
            or not np.isfinite(entry['widths']).all() or not np.isfinite(entry['heights']).all()
            or np.any(entry['widths'] <= 0) or np.any(entry['heights'] <= 0)):
        raise ValueError('Invalid dense training provenance or image dimensions')
    # Match both the public train_run keys and the original dataset aliases.
    entry.update(source_group_id=entry['groups'], window_id=entry['window_ids'],
                 width=entry['widths'], height=entry['heights'])
    return entry
