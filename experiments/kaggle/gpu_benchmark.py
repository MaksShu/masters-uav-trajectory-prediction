"""Kaggle CUDA inference benchmark for every research architecture and ablation.

No training or accuracy evaluation. Defaults cover the planned neural baseline,
architecture, ablation and L/H configurations. Classical NumPy models stay CPU.
"""

import argparse
import contextlib
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from .io import load_splits, read_json, write_json
from .suites import make_suite


INFERENCE_KEYS = (
    "model",
    "L",
    "H",
    "hidden_size",
    "num_layers",
    "num_heads",
    "ff_ratio",
    "positional_encoding",
    "pooling",
    "output_mode",
    "ar_decoder",
    "attention",
    "representation",
    "dropout",
)


def select_specs(suite="all", checkpoints_root=None, include_slow_ar=False):
    if checkpoints_root:
        import torch

        specs = []
        for path in sorted(Path(checkpoints_root).rglob("best.pth")):
            state = torch.load(path, map_location="cpu", weights_only=True)
            config = state["config"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            specs.append(
                dict(
                    id=hashlib.sha256((digest + path.parent.name).encode()).hexdigest()[
                        :16
                    ],
                    label=f"{config.get('model','transformer')}/{config.get('variant','checkpoint')}/seed{config.get('seed','?')}/{path.parent.name[-6:]}",
                    config=config,
                    checkpoint=str(path.resolve()),
                    checkpoint_sha256=digest,
                    weights="loaded_checkpoint",
                    aliases=[path.parent.name],
                )
            )
        if not specs:
            raise ValueError("No best.pth checkpoints found")
        return specs
    suites = (
        ("baseline", "ablation", "architecture", "lh") if suite == "all" else (suite,)
    )
    by_key = {}
    for name in suites:
        for config in make_suite(name, seeds=(42,)):
            config = dict(config)
            if config.get("output_mode") == "ar":
                config["ar_decoder"] = "gru"
            shape = {key: config[key] for key in INFERENCE_KEYS if key in config}
            key = hashlib.sha256(
                json.dumps(shape, sort_keys=True).encode()
            ).hexdigest()[:16]
            alias = f"{name}/{config['variant']}/L{config['L']}/H{config['H']}"
            if key in by_key:
                by_key[key]["aliases"].append(alias)
            else:
                by_key[key] = dict(
                    id=key,
                    label=alias,
                    config=config,
                    checkpoint=None,
                    weights="random_initialization_for_timing_only",
                    aliases=[alias],
                )
    if include_slow_ar:
        for spec in list(by_key.values()):
            if spec["config"].get("output_mode") == "ar":
                config = dict(spec["config"], ar_decoder="shared_window")
                key = hashlib.sha256(
                    json.dumps(
                        {k: config[k] for k in INFERENCE_KEYS if k in config},
                        sort_keys=True,
                    ).encode()
                ).hexdigest()[:16]
                label = "ablation/autoregressive_shared_window"
                by_key[key] = dict(
                    id=key,
                    label=label,
                    config=config,
                    checkpoint=None,
                    weights="random_initialization_for_timing_only",
                    aliases=[label],
                )
    return list(by_key.values())


def compatible_plans(left, right):
    def normalize(value):
        copy = json.loads(json.dumps(value))
        for spec in copy.get("specs", []):
            spec.pop(
                "checkpoint", None
            )  # Moving identical saved weights between sessions is allowed.
        return copy

    return normalize(left) == normalize(right)


def summarize_samples(samples, batch, horizon):
    values = np.asarray(samples, dtype=float)
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or np.any(values <= 0)
    ):
        raise ValueError("Expected positive finite timing samples")
    p50 = float(np.quantile(values, 0.5))
    return dict(
        latency_ms_mean=float(values.mean()),
        latency_ms_std=float(values.std()),
        latency_ms_p50=p50,
        latency_ms_p95=float(np.quantile(values, 0.95)),
        latency_ms_p99=float(np.quantile(values, 0.99)),
        forecasts_per_second=batch * 1000 / p50,
        future_points_per_second=batch * horizon * 1000 / p50,
        amortized_ms_per_track=p50 / batch,
        samples=len(values),
    )


def timed_samples(call, repeats, warmup, device, cuda_events=False):
    import torch

    for _ in range(warmup):
        call()
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(repeats):
        if cuda_events:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            call()
            end.record()
            end.synchronize()
            samples.append(float(start.elapsed_time(end)))
        else:
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            call()
            torch.cuda.synchronize(device)
            samples.append((time.perf_counter() - start) * 1000)
    return samples, dict(
        baseline_allocated_bytes=baseline,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        additional_peak_allocated_bytes=max(
            0, torch.cuda.max_memory_allocated(device) - baseline
        ),
    )


def save_outputs(output, rows, raw, environment, plan, errors, raw_append_from=None):
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("summary", rows), ("raw_samples", raw), ("errors", errors)):
        columns = (
            sorted(set().union(*(row.keys() for row in records)))
            if records
            else ["status"]
        )
        for suffix, delimiter in (("csv", ","), ("tsv", "\t"), ("txt", "\t")):
            path = output / f"{name}.{suffix}"
            append = (
                name == "raw_samples"
                and raw_append_from is not None
                and raw_append_from > 0
                and path.exists()
            )
            selected = records[raw_append_from:] if append else records
            with path.open(
                "a" if append else "w", newline="", encoding="utf-8"
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=columns, delimiter=delimiter)
                if not append:
                    writer.writeheader()
                writer.writerows(selected)
    temporary = output / "benchmark.json.tmp"
    write_json(
        temporary,
        dict(
            environment=environment,
            plan=plan,
            rows=rows,
            errors=errors,
            training_executed=False,
            accuracy_evaluated=False,
        ),
    )
    temporary.replace(output / "benchmark.json")


def plots(output, rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    protocols = {
        tuple(row[k] for k in ("device", "scope", "L", "H"))
        for row in rows
        if row.get("status") == "ok"
    }
    for device, scope, L, H in sorted(protocols):
        selected = [
            r
            for r in rows
            if r.get("status") == "ok"
            and (r["device"], r["scope"], r["L"], r["H"]) == (device, scope, L, H)
        ]
        labels = sorted({r["label"] for r in selected})
        for start in range(0, len(labels), 10):
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            for label in labels[start : start + 10]:
                data = sorted(
                    (r for r in selected if r["label"] == label),
                    key=lambda r: r["batch_size"],
                )
                axes[0].plot(
                    [r["batch_size"] for r in data],
                    [r["latency_ms_p50"] for r in data],
                    marker="o",
                    label=label,
                )
                axes[1].plot(
                    [r["batch_size"] for r in data],
                    [r["forecasts_per_second"] for r in data],
                    marker="o",
                    label=label,
                )
            axes[0].set(
                xlabel="Batch size / simultaneous tracks",
                ylabel="Median batch latency (ms)",
            )
            axes[1].set(
                xlabel="Batch size / simultaneous tracks", ylabel="Forecasts per second"
            )
            for axis in axes:
                axis.grid(alpha=0.3)
            axes[1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1, 1))
            fig.suptitle(f"{device}: {scope}, L={L}, H={H}")
            fig.tight_layout()
            fig.savefig(
                folder
                / f'{device.replace(":","_")}_{scope}_L{L}_H{H}_part{start//10+1}.png',
                dpi=150,
            )
            plt.close(fig)


def benchmark(args):
    import torch
    from .models import build_model, encode_history, decode_prediction

    specs = select_specs(args.suite, args.checkpoints_root, args.include_slow_ar)
    plan = dict(
        specs=specs,
        batches=args.batches,
        repeats=args.repeats,
        warmup=args.warmup,
        precision=args.precision,
        input=(
            "validation_histories"
            if args.manifest
            else "synthetic_normalized_coordinates"
        ),
        dataset_sha256=read_json(args.manifest)["sha256"] if args.manifest else None,
        model_code_sha256=hashlib.sha256(
            (Path(__file__).parent / "models.py").read_bytes()
        ).hexdigest(),
        benchmark_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    if args.dry_run:
        write_json(args.output / "plan.json", plan)
        print(
            f"Planned {len(specs)} neural configurations; no inference or training executed"
        )
        return
    device, environment = _configure_gpu(torch, args)
    rows = []
    raw = []
    errors = []
    args.output.mkdir(parents=True, exist_ok=True)
    completed = set()
    if args.resume and (args.output / "benchmark.json").exists():
        old = read_json(args.output / "benchmark.json")
        if old["environment"] != environment or not compatible_plans(old["plan"], plan):
            raise ValueError(
                "Cannot mix benchmark hardware, parameters, or model versions; use a new output folder"
            )
        rows = old["rows"]
        errors = old["errors"]
        with (args.output / "raw_samples.csv").open(newline="") as stream:
            raw = list(csv.DictReader(stream))
        completed = {
            (r["spec_id"], r["batch_size"], r["scope"])
            for r in rows
            if r["status"] == "ok"
        }
        raw = [
            r
            for r in raw
            if (r["spec_id"], int(r["batch_size"]), r["scope"]) in completed
        ]
        save_outputs(args.output, rows, raw, environment, plan, errors)
    elif (args.output / "benchmark.json").exists():
        raise FileExistsError(
            "Results already exist; pass --resume or choose another output folder"
        )
    raw_saved = len(raw)

    def persist():
        nonlocal raw_saved
        save_outputs(
            args.output, rows, raw, environment, plan, errors, raw_append_from=raw_saved
        )
        raw_saved = len(raw)

    for spec in specs:
        config = spec["config"]
        model = None
        tensor = None
        torch.manual_seed(42)
        try:
            model = build_model(config)
            if spec["checkpoint"]:
                state = torch.load(
                    spec["checkpoint"], map_location="cpu", weights_only=True
                )
                model.load_state_dict(state["model_state_dict"], strict=True)
            model = model.to(device).eval()
            weights_bytes = sum(
                p.numel() * p.element_size() for p in model.parameters()
            )
            for batch in args.batches:
                if args.manifest:
                    data = load_splits(
                        args.manifest, config["L"], config["H"], splits=("validation",)
                    )["validation"]["X"]
                    host = np.ascontiguousarray(
                        data[np.arange(batch) % len(data)], dtype=np.float32
                    )
                else:
                    host = (
                        np.random.default_rng(42)
                        .uniform(0, 1, (batch, config["L"], 2))
                        .astype(np.float32)
                    )
                tensor = torch.from_numpy(host).to(device)
                representation = config.get("representation", "absolute")
                encoded = encode_history(tensor, representation)

                def amp():
                    return (
                        torch.autocast("cuda", dtype=torch.float16)
                        if args.precision == "amp16"
                        else contextlib.nullcontext()
                    )

                def forward():
                    with amp():
                        return model(encoded)

                def full_call():
                    with amp():
                        history = torch.from_numpy(host).to(device)
                        prediction = model(encode_history(history, representation))
                        return (
                            decode_prediction(history, prediction, representation)
                            .float()
                            .cpu()
                            .numpy()
                        )

                with torch.inference_mode():
                    output = forward()
                    if (
                        output.shape != (batch, config["H"], 2)
                        or not torch.isfinite(output).all()
                    ):
                        raise ValueError("Invalid model output for benchmark")
                    del output
                    for scope, call, events in (
                        ("gpu_forward", forward, True),
                        ("wall_forward", forward, False),
                        ("full_call", full_call, False),
                    ):
                        if (spec["id"], batch, scope) in completed:
                            continue
                        samples, memory = timed_samples(
                            call, args.repeats, args.warmup, device, events
                        )
                        row = dict(
                            spec_id=spec["id"],
                            label=spec["label"],
                            model=config.get("model", "transformer"),
                            L=config["L"],
                            H=config["H"],
                            batch_size=batch,
                            device=str(device),
                            scope=scope,
                            gpu_name=environment["gpu_name"],
                            torch_version=str(torch.__version__),
                            cuda_version=torch.version.cuda,
                            precision=args.precision,
                            weights=spec["weights"],
                            checkpoint=spec["checkpoint"] or "",
                            parameters=sum(p.numel() for p in model.parameters()),
                            weights_bytes=weights_bytes,
                            warmup=args.warmup,
                            status="ok",
                            **summarize_samples(samples, batch, config["H"]),
                            **memory,
                        )
                        row.update(
                            {
                                key: config.get(key, "")
                                for key in INFERENCE_KEYS
                                if key not in {"model", "L", "H"}
                            }
                        )
                        rows.append(row)
                        raw.extend(
                            dict(
                                spec_id=spec["id"],
                                batch_size=batch,
                                scope=scope,
                                repeat=i,
                                latency_ms=value,
                            )
                            for i, value in enumerate(samples)
                        )
                        completed.add((spec["id"], batch, scope))
                        persist()
                        print(
                            f"{spec['label']} batch={batch} {scope}: p50={row['latency_ms_p50']:.3f} ms",
                            flush=True,
                        )
        except (RuntimeError, ValueError) as error:
            errors.append(
                dict(
                    spec_id=spec["id"],
                    label=spec["label"],
                    error_type=type(error).__name__,
                    error=str(error),
                )
            )
            persist()
            print(f"FAILED {spec['label']}: {error}", flush=True)
        finally:
            model = tensor = None
            # Closures may retain a GPU input after a failed scenario; remove references before empty_cache.
            if "encoded" in locals():
                del encoded
            if "output" in locals():
                del output
            torch.cuda.empty_cache()
    persist()
    plots(args.output, rows)
    (args.output / "README.txt").write_text(
        "Inference speed only; no training or accuracy evaluation.\n"
        "gpu_forward: CUDA events, resident GPU input, encoder/decoder operations only.\n"
        "wall_forward: synchronized wall time for the same forward, including dispatch.\n"
        "full_call: input transfer + representation + forward + decode + output transfer.\n"
        "amortized_ms_per_track is batch latency / batch size, not single-request latency.\n"
        "Memory is measured per scenario after warmup; allocated and reserved memory differ.\n"
        "CV/CA/CTRV/IMM are NumPy CPU implementations and are not falsely reported as GPU models.\n",
        encoding="utf-8",
    )
    if errors:
        print(
            f"Finished with {len(errors)} failed configurations; inspect errors.csv. Successful timings preserved."
        )


def _configure_gpu(torch, args):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU unavailable. Enable GPU in Kaggle Settings. No CPU fallback is used."
        )
    if args.gpu_index >= torch.cuda.device_count():
        raise ValueError("Requested GPU index unavailable")
    device = torch.device(f"cuda:{args.gpu_index}")
    torch.cuda.set_device(device)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device_properties = torch.cuda.get_device_properties(device)
    environment = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu_name=device_properties.name,
        gpu_index=args.gpu_index,
        gpu_total_memory_bytes=device_properties.total_memory,
        cpu_threads=args.cpu_threads,
        precision=args.precision,
        tf32=False,
        gpu_count=torch.cuda.device_count(),
        one_gpu_at_a_time=True,
    )
    return device, environment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Optional real validation inputs; synthetic inputs otherwise",
    )
    parser.add_argument(
        "--suite",
        choices=("all", "baseline", "ablation", "architecture", "lh"),
        default="all",
    )
    parser.add_argument(
        "--checkpoints-root",
        type=Path,
        help="Optional campaign models folder; overrides suite",
    )
    parser.add_argument(
        "--batches",
        type=lambda s: [int(v) for v in s.split(",")],
        default=[1, 5, 10, 20],
    )
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--precision", choices=("fp32", "amp16"), default="fp32")
    parser.add_argument("--include-slow-ar", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (
        args.repeats < 1
        or args.warmup < 0
        or not args.batches
        or min(args.batches) < 1
        or args.gpu_index < 0
        or args.cpu_threads < 1
    ):
        parser.error("Invalid timing counts, batches or device settings")
    if len(set(args.batches)) != len(args.batches):
        parser.error("Batch sizes must be unique")
    benchmark(args)


if __name__ == "__main__":
    main()
