"""Stage-gated CLI. Training never runs without --allow-training.

Examples:
  python -m experiments.kaggle.run plan --output plans --suite lh
  python -m experiments.kaggle.run check --manifest dataset/manifest.json --output checks
  python -m experiments.kaggle.run baselines --manifest dataset/manifest.json --output results
"""
import argparse
import csv
from pathlib import Path
import platform
import time

import numpy as np

from .io import load_splits, read_json, write_json
from .suites import BASE, classical_suite, make_suite, run_id


def select_configs(args):
    if args.config:
        raw = read_json(args.config)
        return raw if isinstance(raw, list) else [raw]
    seeds = tuple(int(s) for s in args.seeds.split(","))
    configs = make_suite(args.suite, seeds=seeds, trials=args.trials)
    return configs[:args.limit] if args.limit else configs


def environment():
    import torch
    return dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                platform=platform.platform(), cuda_available=torch.cuda.is_available(),
                device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")


def check(manifest, output):
    """Exercise all model variants, loss values and shapes WITHOUT backward/optimizers."""
    import torch
    from .models import build_model, encode_history, encode_target, decode_prediction, trajectory_loss
    torch.set_num_threads(2)
    arrays = load_splits(manifest, splits=("train", "validation"))
    x = torch.from_numpy(arrays["validation"]["X"][:2])
    y = torch.from_numpy(arrays["validation"]["Y"][:2])
    rows = []
    configs = make_suite("baseline", seeds=(42,)) + make_suite("ablation", seeds=(42,)) + make_suite("architecture", seeds=(42,))
    configs.append(dict(BASE,experiment='ablation',variant='gru_ar',output_mode='ar',ar_decoder='gru'))
    with torch.inference_mode():
        for config in configs:
            torch.manual_seed(config["seed"])
            model = build_model(config).eval()
            representation = config["representation"]
            predicted = model(encode_history(x, representation))
            loss = trajectory_loss(predicted, encode_target(x, y, representation), config)
            decoded = decode_prediction(x, predicted, representation)
            if decoded.shape != y.shape or not torch.isfinite(decoded).all() or not torch.isfinite(loss):
                raise ValueError(f"Invalid forward: {config}")
            rows.append(dict(variant=config["variant"], model=config["model"],
                             parameters=sum(p.numel() for p in model.parameters()),
                             output_shape=list(decoded.shape), status="forward_only_passed"))
    report = dict(status="passed", training_executed=False, optimizer_steps=0,
                  evaluation_of_random_weights=False, environment=environment(), variants=rows)
    write_json(Path(output) / "checks.json", report)
    return report


def evaluate_checkpoint(config, checkpoint_path, split_data, output_dir, metadata):
    import torch
    from .models import build_model, encode_history, decode_prediction
    from .evaluation import save_evaluation, forward_benchmark
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Files here are locally produced experiment checkpoints, not arbitrary uploads.
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if state["config"] != config:
        raise ValueError("Checkpoint configuration mismatch")
    model = build_model(config).to(device).eval()
    model.load_state_dict(state["model_state_dict"], strict=True)
    representation = config.get("representation", "absolute")
    def predict(inputs):
        with torch.inference_mode():
            x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
            return decode_prediction(x, model(encode_history(x, representation)), representation).cpu().numpy()
    valid = np.isfinite(split_data["X"]).all(axis=(1,2))
    predictions = np.full_like(split_data["Y"], np.nan, dtype=float)
    if valid.any():
        inputs = split_data["X"][valid]
        predictions[valid] = np.concatenate([predict(inputs[i:i+64]) for i in range(0, len(inputs), 64)])
    metrics = save_evaluation(output_dir, split_data["Y"], predictions, split_data["groups"],
                             window_ids=split_data["window_ids"], metadata=metadata,
                             widths=split_data["widths"], heights=split_data["heights"])
    sync = torch.cuda.synchronize if device.type == "cuda" else None
    timing_input = split_data["X"][valid][:1]
    latency = forward_benchmark(predict, timing_input, repeats=500, warmup=50, synchronize=sync) if len(timing_input) else dict(status="no_valid_inputs")
    latency.update(environment=environment(), parameters=sum(p.numel() for p in model.parameters()),
                   includes_input_transfer_and_output_decode=True, batch_size=1)
    write_json(Path(output_dir) / "latency.json", latency)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "check", "train", "evaluate", "baselines", "summarize", "select"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--suite", choices=("baseline", "lh", "ablation", "architecture", "search"), default="baseline")
    parser.add_argument("--config", type=Path, help="Single config or JSON list; overrides --suite")
    parser.add_argument("--seeds", default="17,42,73")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--allow-training", action="store_true")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--grid", action="store_true", help="All 16 L/H pairs for classical models")
    parser.add_argument("--models", default="cv,ca,ctrv,imm", help="Classical baseline filter")
    parser.add_argument("--observed", type=Path, help="Observed history bundle from observed.py; evaluation only")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "train" and not args.allow_training:
        parser.error("Training disabled. Explicit --allow-training is required; use it only in Kaggle.")
    if args.observed and args.stage not in {"evaluate", "baselines"}:
        parser.error("--observed is for evaluation; do not train on incomplete observed arrays")
    if args.split == "test" and not args.allow_test:
        parser.error("Test is locked until protocol selection is complete. Explicit --allow-test required.")
    if args.stage == "plan":
        configs = select_configs(args)
        write_json(args.output / f"{args.suite}.json", configs)
        print(f"Planned {len(configs)} runs; no training performed")
        return
    if args.stage == "summarize":
        from .evaluation import summarize_runs
        print(f"Summarized {len(summarize_runs(args.output, args.output / 'summary.csv'))} evaluations")
        return
    if args.stage == "select":
        if args.suite == "lh":
            parser.error("Select at a fixed L/H; horizons have different difficulty")
        rows = []
        for path in sorted(args.output.glob("*/status.json")):
            status = read_json(path)
            config = read_json(path.parent / "config.json")
            if (status.get("status") == "completed" and status.get("selection_split") == "validation"
                    and config.get("experiment") == args.suite):
                rows.append((status["validation_macro_ade"], config))
        if len({(config['L'], config['H']) for _, config in rows}) > 1:
            parser.error("Selection requires one fixed L/H")
        # Rank per family rather than favoring a family assigned more search trials.
        winners = {}
        for score, config in sorted(rows, key=lambda item: item[0]):
            family = config["model"]
            winners.setdefault(family, dict(score=score, config=config))
        write_json(args.output / "selected.json", winners)
        print(f"Validation-only selection across {len(rows)} completed runs")
        return
    if not args.manifest:
        parser.error("--manifest is required")
    if args.stage == "check":
        check(args.manifest, args.output)
        print("Forward-only checks passed; no training or backward passes")
        return
    from .baselines import evaluate_baseline
    configs = classical_suite(args.grid) if args.stage == "baselines" else select_configs(args)
    if args.stage == "baselines":
        allowed = set(args.models.split(","))
        if allowed - {"cv", "ca", "ctrv", "imm"}:
            parser.error("Unknown classical model")
        configs = [config for config in configs if config["model"] in allowed]
    manifest = read_json(args.manifest)
    for config in configs:
        config = dict(config)
        if config.get("model_hz", 30) != manifest["hz"]:
            raise ValueError("Model frequency must match dataset time grid")
        destination = args.output / run_id(config)
        if args.stage == "train":
            if (destination / "status.json").exists():
                if args.skip_existing and read_json(destination / "status.json").get("status") == "completed":
                    continue
                raise FileExistsError(f"Run already exists; use a new output directory: {destination}")
            from .training import train_run
            data = load_splits(args.manifest, config["L"], config["H"], splits=("train", "validation"))
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / "dataset_manifest.json", manifest)
            train_run(config, data, destination)
        else:
            output = destination / ("observed" if args.observed else "publisher_gt") / args.split
            if args.skip_existing and (output / "metrics.json").exists():
                continue
            data = load_splits(args.manifest, config["L"], config["H"], splits=(args.split,))[args.split]
            if args.observed:
                with np.load(args.observed,allow_pickle=False) as observed:
                    if str(observed['dataset_sha256'].item()) != manifest.get('sha256'):
                        raise ValueError('Observed histories use a different dataset version')
                    indices = {str(key):i for i,key in enumerate(observed['window_ids'])}
                    if len(indices) != len(observed['window_ids']):
                        raise ValueError('Duplicate observed window IDs')
                    selected = [indices[str(key)] for key in data['window_ids']]
                    data['X'] = observed['X'][selected,-config['L']:].astype(np.float32)
            if args.stage == "baselines":
                # Classical baselines never fit model weights.
                evaluate_baseline(config["model"], data, output, hz=config["model_hz"])
                metrics = read_json(output / "metrics.json")
                metrics["metadata"].update(config, split=args.split, dataset_sha256=manifest.get("sha256"),
                                           input_source="observed" if args.observed else "publisher_gt",
                                           training_executed=False, evaluated_at_unix=time.time())
                write_json(output / "metrics.json", metrics)
                latency_path = output / "latency.json"
                if latency_path.exists():
                    latency = read_json(latency_path)
                    latency["environment"] = environment()
                    write_json(latency_path, latency)
            else:
                trained_manifest = read_json(destination / "dataset_manifest.json")
                if trained_manifest.get("sha256") != manifest.get("sha256"):
                    raise ValueError("Checkpoint dataset version differs from evaluation dataset")
                evaluate_checkpoint(config, destination / "best.pth", data, output,
                                    dict(config, split=args.split,input_source="observed" if args.observed else "publisher_gt",
                                         dataset_sha256=manifest.get("sha256")))
        print(f"Completed {args.stage}: {destination.name}", flush=True)


if __name__ == "__main__":
    main()
