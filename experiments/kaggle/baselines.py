"""Training-free baselines. All models consume exactly the supplied history."""

from types import SimpleNamespace
from pathlib import Path
import json
import csv
import time
import numpy as np


def predict_baseline(name, history, horizon, hz=30, width=1, height=1):
    history = np.asarray(history, dtype=float)
    if history.ndim != 2 or history.shape[1] != 2 or len(history) < 2:
        raise ValueError("Expected history [L,2], L >= 2")
    if horizon < 1 or hz <= 0 or not np.isfinite(history).all():
        raise ValueError("Invalid horizon, frequency or coordinates")
    scale = np.array([width, height], dtype=float)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid frame dimensions")
    name = name.lower()
    if name == "imm":
        from App.predictors.imm import IMMPredictor

        scale = np.array([width, height], dtype=float)
        return (
            IMMPredictor(SimpleNamespace(model_hz=hz, forecast_points=horizon)).predict(
                history, width, height
            )
            / scale
        )
    history = history * scale
    # Least-squares fit uses the full available L for every classical baseline.
    t = np.arange(1 - len(history), 1, dtype=float) / hz
    future = np.arange(1, horizon + 1, dtype=float) / hz
    if name in ("cv", "ca"):
        degree = 1 if name == "cv" or len(history) < 3 else 2
        coefficients = np.polynomial.polynomial.polyfit(t, history, degree)
        fitted = np.polynomial.polynomial.polyval(future, coefficients).T
        # Anchor extrapolation at the actual final observation.
        return (fitted + history[-1] - coefficients[0]) / scale
    if name == "ctrv":
        return _predict_turn(history, t, future, hz, scale)
    raise ValueError(f"Unknown baseline: {name}")


def evaluate_baseline(name, split_data, output_dir, hz=30):
    from .evaluation import save_evaluation

    x, y = split_data["X"], split_data["Y"]
    predictions = np.full_like(y, np.nan, dtype=float)
    failures = []
    timings = []
    for i, history in enumerate(x):
        start = time.perf_counter()
        try:
            width = np.asarray(split_data.get("widths", np.ones(len(x))))[i]
            height = np.asarray(split_data.get("heights", np.ones(len(x))))[i]
            if name.lower() == "imm" and (
                "widths" not in split_data or "heights" not in split_data
            ):
                raise ValueError(
                    "IMM requires true frame widths/heights for pixel-domain process noise"
                )
            predictions[i] = predict_baseline(
                name, history, y.shape[1], hz, width, height
            )
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            failures.append({"index": i, "error": str(exc)})
        timings.append(
            {
                "window_index": i,
                "latency_ms": (time.perf_counter() - start) * 1000,
                "status": "ok" if np.isfinite(predictions[i]).all() else "failed",
            }
        )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "timings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["window_index", "latency_ms", "status"]
        )
        writer.writeheader()
        writer.writerows(timings)
    times = [t["latency_ms"] for t in timings if t["status"] == "ok"]
    latency = {
        "n_valid": len(times),
        "latency_ms_p50": float(np.median(times)) if times else None,
        "latency_ms_p95": float(np.quantile(times, 0.95)) if times else None,
        "latency_ms_mean": float(np.mean(times)) if times else None,
        "scope": "CPU per window full-history assimilation and forecast; no warmup; excludes metrics and disk IO",
    }
    (output / "latency.json").write_text(
        json.dumps(latency, indent=2), encoding="utf-8"
    )
    return save_evaluation(
        output_dir,
        y,
        predictions,
        split_data["groups"],
        split_data.get("window_ids"),
        metadata={
            "model": name,
            "L": x.shape[1],
            "H": y.shape[1],
            "model_hz": hz,
            "failures": failures,
        },
        widths=split_data.get("widths"),
        heights=split_data.get("heights"),
    )


def _predict_turn(history, t, future, hz, scale):
    velocity = np.diff(history, axis=0) * hz
    speed = float(np.mean(np.linalg.norm(velocity, axis=1)))
    headings = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
    omega = (
        float(np.polyfit((t[1:] + t[:-1]) / 2, headings, 1)[0])
        if len(headings) > 1
        else 0.0
    )
    heading = float(headings[-1] + omega / (2 * hz))
    if abs(omega) < 1e-8:
        return (
            history[-1]
            + future[:, None] * speed * np.array([np.cos(heading), np.sin(heading)])
        ) / scale
    angles = heading + omega * future
    return (
        history[-1]
        + speed
        / omega
        * np.column_stack(
            (np.sin(angles) - np.sin(heading), np.cos(heading) - np.cos(angles))
        )
    ) / scale
