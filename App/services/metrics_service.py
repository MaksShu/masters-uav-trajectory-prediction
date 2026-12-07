import numpy as np


def trajectory_metrics(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(
        predicted, dtype=float
    )
    if (
        actual.shape != predicted.shape
        or actual.ndim < 2
        or actual.shape[-1] != 2
        or actual.size == 0
    ):
        raise ValueError("Expected matching nonempty (..., steps, 2) trajectories")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require finite coordinates")
    delta = actual - predicted
    distances = np.linalg.norm(delta, axis=-1)
    return {
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "ade": float(distances.mean()),
        "fde": float(distances[..., -1].mean()),
    }
