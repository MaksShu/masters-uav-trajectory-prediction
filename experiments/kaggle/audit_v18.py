"""V18 preflight: independently recompute frozen baseline horizon errors.

Reads validation predictions only by default. No fitting or test selection.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def error_profile(actual, predicted, width, height):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.ndim != 3 or actual.shape[-1] != 2:
        raise ValueError("Expected aligned N,H,2 coordinates")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Nonfinite coordinates")
    scale = np.stack([width, height], axis=-1)[:, None, :]
    if np.any(scale <= 0):
        raise ValueError("Invalid frame dimensions")
    return np.linalg.norm(
        (predicted.astype(float) - actual.astype(float)) * scale, axis=-1
    )


def audit(root, output):
    data = root / "research/dataset/external_uav_2d_v13"
    manifest = json.loads((data / "manifest.json").read_text())
    assert (
        hashlib.sha256((data / "master.npz").read_bytes()).hexdigest()
        == manifest["sha256"]
    )
    with np.load(data / "master.npz", allow_pickle=False) as arrays:
        mask = arrays["split"].astype(str) == "validation"
        original = {
            k: arrays[k][mask]
            for k in ("Y", "window_id", "source_group_id", "width", "height")
        }
    study = (
        root
        / "research/kaggle_download/trajectory-staged-residual-v17-new/trajectory_staged_v17_new/staged_residual_v17"
    )
    rows, horizons = [], []
    for run in sorted((study / "models").iterdir()):
        config = json.loads((run / "config.json").read_text())
        with np.load(
            run / "evaluations/validation/predictions.npz", allow_pickle=False
        ) as arrays:
            assert np.array_equal(arrays["window_ids"], original["window_id"])
            assert np.array_equal(arrays["actual"], original["Y"][:, :60])
            assert np.array_equal(
                arrays["groups"].astype(str), original["source_group_id"].astype(str)
            )
            distances = error_profile(
                arrays["actual"],
                arrays["predicted"],
                original["width"],
                original["height"],
            )
        profile = distances.mean(axis=0)
        rows.append(
            dict(
                variant=config["variant"],
                seed=config["seed"],
                split="validation",
                windows=len(distances),
                ADE=float(distances.mean()),
                FDE=float(profile[-1]),
                first_error=float(profile[0]),
                last_to_first=float(profile[-1] / profile[0]),
                endpoint_under20_fraction=float((distances[:, -1] < 20).mean()),
            )
        )
        horizons.extend(
            dict(
                variant=config["variant"],
                seed=config["seed"],
                point=i + 1,
                time_s=(i + 1) / 30,
                error_px=float(e),
            )
            for i, e in enumerate(profile)
        )
    output.mkdir(parents=True, exist_ok=True)
    for name, values in [
        ("baseline_per_seed.csv", rows),
        ("baseline_horizon.csv", horizons),
    ]:
        with (output / name).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    independent = json.loads((data / "independent_audit.json").read_text())
    with (data / "sources.csv").open() as stream:
        sources = list(csv.DictReader(stream))
    result = dict(
        dataset_sha256=manifest["sha256"],
        evaluations=len(rows),
        split="validation",
        native_pixels=True,
        all_window_ids_and_targets_match=True,
        horizon=60,
        hz=manifest["hz"],
        history=30,
        timing=dict(
            fps=sorted(set(float(source["fps"]) for source in sources)),
            variable_timing_sequences=sum(
                source["variable_timing"] == "1" for source in sources
            ),
        ),
        independent_audit=independent,
        limits=[
            "Incomplete recovered official release",
            "Recording-session independence unverified",
            "Existing test repeatedly inspected; exploratory only",
            "No camera compensation in frozen XY baselines",
        ],
    )
    (output / "preflight.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument(
        "--output", type=Path, default=Path("reports/kaggle_results/v18-preflight")
    )
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.output), indent=2))
