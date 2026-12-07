"""Validation-only causal persistence/linear-velocity diagnostics, no fitting."""

import argparse, json
from pathlib import Path
import numpy as np
from .io import load_splits, write_json
from .evaluation import evaluate_predictions


def run(manifest, output):
    validation = load_splits(manifest, L=30, H=60, splits=("validation",))["validation"]
    histories = validation["X"].astype(float)
    targets = validation["Y"].astype(float)
    groups = validation["groups"]
    size = np.c_[validation["widths"], validation["heights"]][:, None]
    predictions = {"persistence": np.repeat(histories[:, -1:], 60, axis=1)}
    for history_length in (2, 10, 30):
        times = np.arange(history_length, dtype=float)
        times -= times.mean()
        slope = (histories[:, -history_length:] * times[None, :, None]).sum(1) / (
            times * times
        ).sum()
        predictions[f"linear_velocity_{history_length}"] = (
            histories[:, -1:] + np.arange(1, 61)[None, :, None] * slope[:, None]
        )
    rows = []
    for name, prediction in predictions.items():
        units = {}
        for unit, scale in [
            ("native_pixels", size),
            ("reference_1920x1080_pixels", np.array([1920.0, 1080.0])),
            (
                "fraction_frame_diagonal",
                size / np.linalg.norm(size, axis=-1, keepdims=True),
            ),
        ]:
            metrics = evaluate_predictions(
                targets * scale, prediction * scale, groups, bootstrap_samples=0
            )
            units[unit] = {
                history_length: metrics[history_length]
                for history_length in ("ADE", "FDE", "macro_ADE", "macro_FDE")
            }
        rows.append(dict(variant=name, **units))
    result = dict(
        split="validation",
        window_count=len(histories),
        H=60,
        hz=30,
        models_fit=False,
        test_inspected=False,
        results=rows,
    )
    write_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    prediction = argparse.ArgumentParser()
    prediction.add_argument("--manifest", required=True)
    prediction.add_argument("--output", required=True)
    a = prediction.parse_args()
    run(Path(a.manifest), Path(a.output))
