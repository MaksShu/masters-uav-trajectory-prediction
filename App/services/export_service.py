"""Generate review plots from archived CSVs after a session has closed."""

import csv
from pathlib import Path


def export_plots(session_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(session_path)
    tracks = {}
    with (path / "tracks.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["segment"], row["track_id"])
            tracks.setdefault(key, []).append(
                (
                    (float(row["x1"]) + float(row["x2"])) / 2,
                    (float(row["y1"]) + float(row["y2"])) / 2,
                )
            )
    figure, axes = plt.subplots(figsize=(10, 6))
    for key, points in tracks.items():
        axes.plot(*zip(*points), label=f"Segment {key[0]}, ID {key[1]}")
    axes.set(xlabel="x (pixels)", ylabel="y (pixels)", title="Observed trajectories")
    target = path / "trajectories.png"
    _save_plot(plt, figure, axes, target, bool(tracks))
    forecasts = {}
    with (path / "predictions.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["segment"], row["track_id"], row["predictor"])
            if int(row["step"]) == 1:
                forecasts[key] = []
            forecasts.setdefault(key, []).append((float(row["x"]), float(row["y"])))
    figure, axes = plt.subplots(figsize=(10, 6))
    for key, points in tracks.items():
        axes.plot(
            *zip(*points), alpha=0.6, label=f"Observed segment {key[0]}, ID {key[1]}"
        )
    for key, points in forecasts.items():
        axes.plot(
            *zip(*points),
            linestyle="--" if key[2] == "transformer" else ":",
            label=f"{key[2]} segment {key[0]}, ID {key[1]}",
        )
    axes.set(
        xlabel="x (pixels)",
        ylabel="y (pixels)",
        title="Observed paths and latest forecasts",
    )
    _save_plot(plt, figure, axes, path / "forecasts.png", bool(tracks or forecasts))
    return target


def _save_plot(plt, figure, axes, target, show_legend):
    axes.invert_yaxis()
    if show_legend:
        axes.legend()
    figure.tight_layout()
    figure.savefig(target, dpi=150)
    plt.close(figure)
