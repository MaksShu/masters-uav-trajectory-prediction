"""Auditable coordinate metrics, source-cluster inference and causal corruptions."""

import csv
import json
import time
from pathlib import Path
import numpy as np


def _arrays(actual, predicted, groups):
    actual, predicted, groups = (
        np.asarray(actual, float),
        np.asarray(predicted, float),
        np.asarray(groups).astype(str),
    )
    if (
        actual.shape != predicted.shape
        or actual.ndim != 3
        or actual.shape[2] != 2
        or actual.shape[1] == 0
    ):
        raise ValueError("Expected matching [N,H,2] arrays")
    if len(groups) != len(actual) or not np.isfinite(actual).all():
        raise ValueError("Targets must be finite and groups aligned")
    return actual, predicted, groups


def evaluate_predictions(actual, predicted, groups, bootstrap_samples=2000, seed=42):
    actual, predicted, groups = _arrays(actual, predicted, groups)
    valid = np.isfinite(predicted).all(axis=(1, 2))
    error = predicted[valid] - actual[valid]
    distances = np.linalg.norm(error, axis=2)
    result = {
        "n_total": len(actual),
        "n_valid": int(valid.sum()),
        "coverage": float(valid.mean()) if len(valid) else 0.0,
        "units": "normalized_xy",
        "ADE": None,
        "FDE": None,
        "RMSE": None,
        "p90_euclidean": None,
        "macro_ADE": None,
        "macro_FDE": None,
        "macro_RMSE": None,
        "E_k": [],
        "per_source": [],
        "bootstrap_macro_ADE_95": None,
    }
    if not valid.any():
        result["per_source"] = [
            {
                "source_group_id": str(g),
                "n_total": int((groups == g).sum()),
                "n_valid": 0,
                "coverage": 0.0,
                "ADE": None,
                "FDE": None,
                "RMSE": None,
            }
            for g in np.unique(groups)
        ]
        result["n_sources_without_predictions"] = len(result["per_source"])
        return result
    result.update(
        ADE=float(distances.mean()),
        FDE=float(distances[:, -1].mean()),
        RMSE=float(np.sqrt(np.mean(error**2))),
        E_k=distances.mean(axis=0).tolist(),
        p90_euclidean=float(np.quantile(distances, 0.9)),
    )
    for group in np.unique(groups):
        mask = groups[valid] == group
        count = int(mask.sum())
        row = {
            "source_group_id": str(group),
            "n_total": int((groups == group).sum()),
            "n_valid": count,
            "coverage": count / int((groups == group).sum()),
            "ADE": None,
            "FDE": None,
            "RMSE": None,
        }
        if count:
            row.update(
                ADE=float(distances[mask].mean()),
                FDE=float(distances[mask, -1].mean()),
                RMSE=float(np.sqrt(np.mean(error[mask] ** 2))),
            )
        result["per_source"].append(row)
    for key in ("ADE", "FDE", "RMSE"):
        values = [r[key] for r in result["per_source"] if r[key] is not None]
        result["macro_" + key] = float(np.mean(values))
    values = np.array([r["ADE"] for r in result["per_source"] if r["ADE"] is not None])
    result["bootstrap_macro_ADE_95"] = _bootstrap_mean_interval(
        values, bootstrap_samples, seed
    )
    result["n_sources_without_predictions"] = sum(
        r["n_valid"] == 0 for r in result["per_source"]
    )
    return result


def paired_cluster_bootstrap(
    actual, predicted_a, predicted_b, groups, samples=2000, seed=42
):
    """Macro ADE(A)-ADE(B), paired on identical finite windows in each source."""
    actual, a, groups = _arrays(actual, predicted_a, groups)
    _, b, _ = _arrays(actual, predicted_b, groups)
    valid = np.isfinite(a).all((1, 2)) & np.isfinite(b).all((1, 2))
    differences = np.linalg.norm(a[valid] - actual[valid], axis=2).mean(
        1
    ) - np.linalg.norm(b[valid] - actual[valid], axis=2).mean(1)
    values = np.array(
        [differences[groups[valid] == g].mean() for g in np.unique(groups[valid])]
    )
    result = {
        "difference_macro_ADE": float(values.mean()) if len(values) else None,
        "n_paired": int(valid.sum()),
        "n_groups": len(values),
        "ci95": None,
    }
    result["ci95"] = _bootstrap_mean_interval(values, samples, seed)
    return result


def _csv(path, rows):
    rows = list(rows)
    if rows:
        with Path(path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save_evaluation(
    output_dir,
    actual,
    predicted,
    groups,
    window_ids=None,
    metadata=None,
    widths=None,
    heights=None,
):
    actual, predicted, groups = _arrays(actual, predicted, groups)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    ids = (
        np.arange(len(actual)).astype(str)
        if window_ids is None
        else np.asarray(window_ids).astype(str)
    )
    if len(ids) != len(actual):
        raise ValueError("window_ids must align")
    metrics = evaluate_predictions(actual, predicted, groups)
    metadata = dict(metadata or {})
    metrics["metadata"] = metadata
    np.savez_compressed(
        output / "predictions.npz",
        actual=actual,
        predicted=predicted,
        groups=groups,
        window_ids=ids,
    )
    rows = []
    for i, (target, pred) in enumerate(zip(actual, predicted)):
        valid = bool(np.isfinite(pred).all())
        error = pred - target
        distance = np.linalg.norm(error, axis=1)
        row = {
            "window_id": ids[i],
            "source_group_id": groups[i],
            "status": "ok" if valid else "failed",
            "ADE": float(distance.mean()) if valid else None,
            "FDE": float(distance[-1]) if valid else None,
            "RMSE": float(np.sqrt(np.mean(error**2))) if valid else None,
        }
        rows.append(row)
    _csv(output / "per_window.csv", rows)
    _csv(output / "per_source.csv", metrics["per_source"])
    _csv(
        output / "horizon.csv",
        ({"step": k + 1, "E_k": v} for k, v in enumerate(metrics["E_k"])),
    )
    if widths is not None and heights is not None:
        scale = np.column_stack((widths, heights))[:, None, :]
        if (
            scale.shape[0] != len(actual)
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
        ):
            raise ValueError("Invalid frame dimensions")
        pixel = evaluate_predictions(
            actual * scale, predicted * scale, groups, bootstrap_samples=0
        )
        diagonal = np.linalg.norm(scale, axis=2)[:, :, None]
        diag = evaluate_predictions(
            actual * scale / diagonal, predicted * scale / diagonal, groups
        )
        pixel["units"] = "pixels"
        diag["units"] = "fraction_frame_diagonal"
        metrics["pixels"] = pixel
        metrics["diagonal"] = diag
        _csv(output / "per_source_diagonal.csv", diag["per_source"])
        _csv(
            output / "horizon_diagonal.csv",
            ({"step": k + 1, "E_k": v} for k, v in enumerate(diag["E_k"])),
        )
    (output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return metrics


def corrupt_history(
    x, noise_std=0.0, dropout_probability=0.0, gap_length=0, max_gap=7, seed=42
):
    """Causal linear extrapolation from previous observations only; no targets.

    Leading missing samples and gaps longer than max_gap reject the whole window.
    The missing sample at the anchor is never silently removed or shifted.
    """
    x = np.asarray(x, float)
    if (
        x.ndim != 3
        or x.shape[-1] != 2
        or min(noise_std, dropout_probability, gap_length, max_gap) < 0
        or dropout_probability > 1
    ):
        raise ValueError("Invalid corruption parameters")
    rng = np.random.default_rng(seed)
    corrupted = x.copy() + rng.normal(0, noise_std, x.shape)
    missing = rng.random(x.shape[:2]) < dropout_probability
    if gap_length:
        for row in missing:
            start = int(rng.integers(0, max(1, len(row) - gap_length + 1)))
            row[start : start + gap_length] = True
    missing |= ~np.isfinite(x).all(axis=2)
    valid = np.ones(len(x), bool)
    for i in range(len(x)):
        observed = []
        gap = 0
        for j in range(x.shape[1]):
            if not missing[i, j]:
                observed.append(j)
                gap = 0
                continue
            gap += 1
            if not observed or gap > max_gap:
                valid[i] = False
                break
            last = observed[-1]
            velocity = (
                (corrupted[i, last] - corrupted[i, observed[-2]])
                / (last - observed[-2])
                if len(observed) > 1
                else np.zeros(2)
            )
            corrupted[i, j] = corrupted[i, last] + (j - last) * velocity
        if not valid[i]:
            corrupted[i] = np.nan
    return corrupted, valid


def forward_benchmark(predict, inputs, repeats=100, warmup=10, synchronize=None):
    """Callable must include required device transfer; synchronize CUDA explicitly."""
    synchronize_device = synchronize or (lambda: None)
    for _ in range(warmup):
        predict(inputs)
    synchronize_device()
    times = []
    for _ in range(repeats):
        synchronize_device()
        start = time.perf_counter()
        predict(inputs)
        synchronize_device()
        times.append((time.perf_counter() - start) * 1000)
    return {
        "repeats": repeats,
        "latency_ms_p50": float(np.median(times)),
        "latency_ms_p95": float(np.quantile(times, 0.95)),
        "latency_ms_mean": float(np.mean(times)),
    }


def summarize_runs(root, output):
    rows = []
    for path in sorted(Path(root).rglob("metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        row = {"run": str(path.parent.relative_to(root)), **data.get("metadata", {})}
        row = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
        row.update(
            {
                k: data.get(k)
                for k in (
                    "n_total",
                    "n_valid",
                    "coverage",
                    "ADE",
                    "FDE",
                    "RMSE",
                    "macro_ADE",
                    "macro_FDE",
                    "macro_RMSE",
                )
            }
        )
        for unit in ("diagonal", "pixels"):
            unit_metrics = data.get(unit, {})
            for key in (
                "ADE",
                "FDE",
                "RMSE",
                "macro_ADE",
                "macro_FDE",
                "p90_euclidean",
            ):
                row[unit + "_" + key] = unit_metrics.get(key)
            interval = unit_metrics.get("bootstrap_macro_ADE_95") or [None, None]
            row[unit + "_macro_ADE_ci95_low"], row[unit + "_macro_ADE_ci95_high"] = (
                interval
            )
        row["p90_euclidean"] = data.get("p90_euclidean")
        timing = data.get("timings", data.get("latency", {}))
        for timing_name in ("timings.json", "latency.json"):
            timing_path = path.parent / timing_name
            if timing_path.exists():
                timing.update(json.loads(timing_path.read_text(encoding="utf-8")))
        for key in ("latency_ms_p50", "latency_ms_p95", "latency_ms_mean"):
            row[key] = timing.get(key, data.get(key, row.get(key)))
        rows.append(row)
    columns = sorted(set().union(*(r.keys() for r in rows))) if rows else ["run"]
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_summary(root, output_dir):
    """Create separate plots for each L/H/split/corruption protocol.

    Comparisons use frame-diagonal units and never combine horizons or histories.
    Returns saved PNG paths. Matplotlib is imported only when requested.
    """
    import re
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    root, output_dir = Path(root), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    protocols = {}
    for path in sorted(root.rglob("metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data.get("metadata", {})
        if "diagonal" not in data:
            continue
        key = tuple(
            str(meta.get(field, "unknown"))
            for field in ("L", "H", "split", "corruption", "input_source")
        )
        protocols.setdefault(key, []).append((str(path.parent.relative_to(root)), data))
    saved = []
    for protocol, entries in protocols.items():
        history, horizon, split, corruption, source = protocol
        title = f"L={history}, H={horizon}, split={split}, corruption={corruption}, input={source}"
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(protocol))
        labels = []
        for run, data in entries:
            meta = data.get("metadata", {})
            model = str(meta.get("model", run))
            variant = str(meta.get("variant", model))
            label = model if model == variant else model + " / " + variant
            if "seed" in meta:
                label += " / seed " + str(meta["seed"])
            labels.append(label)
        eligible = [
            (label, d)
            for label, (_, d) in zip(labels, entries)
            if d["diagonal"].get("macro_ADE") is not None
        ]
        if not eligible:
            continue
        fig, ax = plt.subplots(figsize=(max(7, len(eligible) * 1.2), 5))
        values = [d["diagonal"]["macro_ADE"] for _, d in eligible]
        positions = np.arange(len(values))
        ax.bar(positions, values)
        for i, (_, data) in enumerate(eligible):
            ci = data["diagonal"].get("bootstrap_macro_ADE_95")
            if ci:
                ax.vlines(i, ci[0], ci[1], color="black", linewidth=1.5)
                ax.plot([i - 0.08, i + 0.08], [ci[0], ci[0]], color="black")
                ax.plot([i - 0.08, i + 0.08], [ci[1], ci[1]], color="black")
        ax.set_xticks(positions)
        ax.set_xticklabels([label for label, _ in eligible], rotation=35, ha="right")
        ax.set_ylabel("Macro ADE / frame diagonal")
        ax.set_title(title)
        fig.tight_layout()
        target = output_dir / f"{stem}_comparison.png"
        fig.savefig(target, dpi=140)
        plt.close(fig)
        saved.append(str(target))
        fig, ax = plt.subplots(figsize=(8, 5))
        for label, data in eligible:
            curve = data["diagonal"].get("E_k", [])
            hz = data.get("metadata", {}).get("model_hz")
            steps = np.arange(1, len(curve) + 1)
            x = steps / float(hz) if hz else steps
            ax.plot(x, curve, label=label)
        ax.set_xlabel(
            "Forecast time (s)"
            if all(d.get("metadata", {}).get("model_hz") for _, d in eligible)
            else "Forecast step"
        )
        ax.set_ylabel("Mean Euclidean error / frame diagonal")
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        target = output_dir / f"{stem}_horizon.png"
        fig.savefig(target, dpi=140)
        plt.close(fig)
        saved.append(str(target))
    return saved


def _bootstrap_mean_interval(values, samples, seed):
    """Resample source means in a fixed order for a reproducible 95% interval."""
    if len(values) < 2 or samples <= 0:
        return None
    rng = np.random.default_rng(seed)
    means = np.array(
        [rng.choice(values, len(values), replace=True).mean() for _ in range(samples)]
    )
    return np.quantile(means, [0.025, 0.975]).tolist()
