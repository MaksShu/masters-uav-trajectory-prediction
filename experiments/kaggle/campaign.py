"""A resumable GPU campaign: plan -> train/validation -> frozen test -> publication.

No stage starts training implicitly. Test is locked until all planned fits and
their validation evaluations complete. Identical fits share learned weights.
"""

import argparse
import csv
import hashlib
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import load_splits, read_json, write_json
from .suites import make_suite, run_id, classical_suite


def fit_key(config, dataset_sha):
    settings = {k: v for k, v in config.items() if k not in {"experiment", "variant"}}
    digest = hashlib.sha256(
        json.dumps([dataset_sha, settings], sort_keys=True).encode()
    ).hexdigest()[:16]
    return f"{config['model']}_L{config['L']}_H{config['H']}_s{config['seed']}_{digest}"


def create_plan(manifest, profile="full"):
    configs = []
    if profile == "smoke":
        configs = make_suite("baseline", seeds=(42,))[:1]
        configs = [dict(c, epochs=2, patience=2) for c in configs]
    elif profile == "full":
        for suite in ("search", "architecture", "baseline", "lh", "ablation"):
            configs.extend(make_suite(suite))
    else:
        raise ValueError("Unknown campaign profile")
    fits = {}
    logical = []
    for config in configs:
        config = dict(config, device="cuda")
        if config.get("output_mode") == "ar":
            # Explicit, preregistered AR head; original shared-window AR remains available.
            config["ar_decoder"] = "gru"
        key = fit_key(config, manifest["sha256"])
        fits.setdefault(key, config)
        logical.append(dict(run_id=run_id(config), fit_id=key, config=config))
    return dict(
        schema_version=1,
        profile=profile,
        dataset_sha256=manifest["sha256"],
        code_sha256={
            name: hashlib.sha256(
                (Path(__file__).parent / name).read_bytes()
            ).hexdigest()
            for name in (
                "campaign.py",
                "training.py",
                "models.py",
                "suites.py",
                "io.py",
                "evaluation.py",
                "run.py",
                "robustness.py",
            )
        },
        logical_runs=logical,
        fits=fits,
        logical_count=len(logical),
        fit_count=len(fits),
        ar_protocol="encode once, free-running GRUCell decoder; parameters reported",
        selection="mean validation frame-diagonal macro-ADE across training seeds; FDE tie-break",
        test_policy="all predeclared non-search runs and validation-winning search variant per family",
    )


def ensure_plan(manifest_path, output, profile):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = read_json(manifest_path)
    proposed = create_plan(manifest, profile)
    path = output / "campaign_plan.json"
    if path.exists():
        saved = read_json(path)
        if saved != proposed:
            raise ValueError(
                "Campaign plan changed; use another output folder or restore the original code/profile/dataset"
            )
    else:
        write_json(path, proposed)
    return proposed


def progress(plan, output):
    rows = []
    for key, config in plan["fits"].items():
        folder = output / "models" / key
        status = (
            read_json(folder / "status.json")
            if (folder / "status.json").exists()
            else {"status": "pending"}
        )
        current = (
            read_json(folder / "progress.json")
            if (folder / "progress.json").exists()
            else {}
        )
        rows.append(
            dict(
                fit_id=key,
                model=config["model"],
                L=config["L"],
                H=config["H"],
                seed=config["seed"],
                status=status["status"],
                epoch=current.get("epoch", 0),
                epochs=config["epochs"],
                best_validation_macro_ade=current.get(
                    "best_validation_macro_ade", status.get("validation_macro_ade")
                ),
                duration_s=status.get("duration_s", current.get("duration_s", 0)),
            )
        )
    with (output / "progress.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    counts = {
        status: sum(row["status"] == status for row in rows)
        for status in ("pending", "running", "paused", "failed", "completed")
    }
    summary = dict(
        planned_fits=plan["fit_count"], logical_runs=plan["logical_count"], **counts
    )
    write_json(output / "campaign_status.json", summary)
    (output / "STATUS.txt").write_text(
        "\n".join(f"{key}: {value}" for key, value in summary.items()) + "\n",
        encoding="utf-8",
    )
    return summary


def validate_saved_fit(folder, config, manifest):
    if read_json(folder / "config.json") != config:
        raise ValueError("Saved fit configuration mismatch")
    if read_json(folder / "dataset_manifest.json")["sha256"] != manifest["sha256"]:
        raise ValueError("Saved fit dataset mismatch")


def validate_fit(plan, key, manifest_path, output):
    from .run import evaluate_checkpoint

    config = plan["fits"][key]
    logical = [item for item in plan["logical_runs"] if item["fit_id"] == key]
    primary = (
        output / "evaluations" / logical[0]["run_id"] / "publisher_gt" / "validation"
    )
    if not (primary / "metrics.json").exists():
        data = load_splits(
            manifest_path, config["L"], config["H"], splits=("validation",)
        )["validation"]
        evaluate_checkpoint(
            config,
            output / "models" / key / "best.pth",
            data,
            primary,
            dict(
                logical[0]["config"],
                split="validation",
                input_source="publisher_gt",
                dataset_sha256=plan["dataset_sha256"],
                fit_id=key,
            ),
        )
    for item in logical[1:]:
        target = output / "evaluations" / item["run_id"] / "publisher_gt" / "validation"
        alias_evaluation(primary, target, item, plan, "validation")


def alias_evaluation(source, target, item, plan, split):
    if (target / "metrics.json").exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file():
            shutil.copy2(path, target / path.name)
    metrics = read_json(target / "metrics.json")
    metrics["metadata"] = dict(
        item["config"],
        split=split,
        input_source="publisher_gt",
        dataset_sha256=plan["dataset_sha256"],
        fit_id=item["fit_id"],
        shared_fit_reference=str(source.relative_to(target.parents[3])),
    )
    write_json(target / "metrics.json", metrics)


def freeze(plan, output):
    """Freeze search winners after complete validation, without reading test data."""
    candidates = defaultdict(list)
    for item in plan["logical_runs"]:
        path = (
            output
            / "evaluations"
            / item["run_id"]
            / "publisher_gt"
            / "validation"
            / "metrics.json"
        )
        if not path.exists():
            raise ValueError("All validation evaluations must finish before freezing")
        metrics = read_json(path)
        if item["config"]["experiment"] == "search":
            c = item["config"]
            candidates[(c["model"], c["variant"])].append(
                (
                    item,
                    metrics["diagonal"]["macro_ADE"],
                    metrics["diagonal"]["macro_FDE"],
                )
            )
    winners = _select_search_winners(candidates)
    selected = [
        item["run_id"]
        for item in plan["logical_runs"]
        if item["config"]["experiment"] != "search"
        or winners[item["config"]["model"]]["variant"] == item["config"]["variant"]
    ]
    frozen = dict(
        dataset_sha256=plan["dataset_sha256"],
        profile=plan["profile"],
        search_winners=winners,
        test_run_ids=selected,
        selection_split="validation",
        training_seeds_aggregated=True,
    )
    existing = output / "frozen_protocol.json"
    if existing.exists() and read_json(existing) != frozen:
        raise ValueError("Frozen protocol changed; do not mix with an existing test")
    write_json(existing, frozen)
    return frozen


def train(plan, manifest_path, output, resume=False, budget_hours=0):
    from .training import train_run

    manifest = read_json(manifest_path)
    deadline = time.monotonic() + budget_hours * 3600 if budget_hours else float("inf")
    for key, config in plan["fits"].items():
        if time.monotonic() >= deadline:
            break
        folder = output / "models" / key
        status = (
            read_json(folder / "status.json")
            if (folder / "status.json").exists()
            else None
        )
        if status:
            validate_saved_fit(folder, config, manifest)
        if not status or status["status"] != "completed":
            if status and not resume:
                raise ValueError("Existing interrupted fit found; pass --resume")
            if status and not (folder / "last.pth").exists():
                # Preserve pre-epoch failures; restart them rather than discarding logs.
                attempts = output / "attempts" / f"{key}_{time.time_ns()}"
                attempts.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(folder), str(attempts))
                status = None
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / "dataset_manifest.json", manifest)
            progress(plan, output)
            print(f"Training {key}", flush=True)
            data = load_splits(
                manifest_path, config["L"], config["H"], splits=("train", "validation")
            )
            result = train_run(
                config,
                data,
                folder,
                resume=bool(status),
                should_stop=lambda: time.monotonic() >= deadline,
            )
            del data
            progress(plan, output)
            if result["status"] == "paused":
                print(
                    "Session budget reached at epoch boundary; checkpoint is ready for --resume",
                    flush=True,
                )
                break
        validate_fit(plan, key, manifest_path, output)
        progress(plan, output)
    status = progress(plan, output)
    if status["completed"] == plan["fit_count"]:
        freeze(plan, output)
        print(
            "Training and validation complete; frozen protocol saved. Test remains a separate stage.",
            flush=True,
        )
    return status


def test(
    plan, manifest_path, output, include_classical=False, include_robustness=False
):
    from .run import evaluate_checkpoint

    frozen_path = output / "frozen_protocol.json"
    if not frozen_path.exists():
        raise ValueError("Complete train/validation first; frozen protocol missing")
    frozen = freeze(plan, output)
    if progress(plan, output)["completed"] != plan["fit_count"]:
        raise ValueError("All fits must finish before test")
    selected = [
        item
        for item in plan["logical_runs"]
        if item["run_id"] in frozen["test_run_ids"]
    ]
    tested = {}
    for item in selected:
        key = item["fit_id"]
        config = plan["fits"][key]
        target = output / "evaluations" / item["run_id"] / "publisher_gt" / "test"
        if key in tested:
            alias_evaluation(tested[key], target, item, plan, "test")
        elif not (target / "metrics.json").exists():
            validate_saved_fit(
                output / "models" / key, config, read_json(manifest_path)
            )
            data = load_splits(
                manifest_path, config["L"], config["H"], splits=("test",)
            )["test"]
            evaluate_checkpoint(
                config,
                output / "models" / key / "best.pth",
                data,
                target,
                dict(
                    item["config"],
                    split="test",
                    input_source="publisher_gt",
                    dataset_sha256=plan["dataset_sha256"],
                    fit_id=key,
                ),
            )
        tested[key] = target
        print(f'Tested {item["run_id"]}', flush=True)
    if include_classical:
        from .baselines import evaluate_baseline

        for config in classical_suite(grid=True):
            for split in ("validation", "test"):
                target = output / "classical" / run_id(config) / "publisher_gt" / split
                if (target / "metrics.json").exists():
                    continue
                data = load_splits(
                    manifest_path, config["L"], config["H"], splits=(split,)
                )[split]
                evaluate_baseline(config["model"], data, target, hz=config["model_hz"])
                metrics = read_json(target / "metrics.json")
                metrics["metadata"].update(
                    config,
                    split=split,
                    input_source="publisher_gt",
                    dataset_sha256=plan["dataset_sha256"],
                )
                write_json(target / "metrics.json", metrics)
    if include_robustness:
        from .robustness import main as robustness_main

        for family, winner in frozen["search_winners"].items():
            for item in plan["logical_runs"]:
                c = item["config"]
                if (
                    c["experiment"] == "search"
                    and c["model"] == family
                    and c["variant"] == winner["variant"]
                ):
                    target = output / "robustness" / item["run_id"]
                    if (target / "gap_10" / "metrics.json").exists():
                        continue
                    robustness_main(
                        [
                            "--manifest",
                            str(manifest_path),
                            "--output",
                            str(target),
                            "--model",
                            "checkpoint",
                            "--checkpoint",
                            str(output / "models" / item["fit_id"] / "best.pth"),
                            "--seed",
                            str(c["seed"]),
                            "--split",
                            "test",
                            "--allow-test",
                        ]
                    )
        for model in ("cv", "imm"):
            target = output / "robustness" / model
            if not (target / "gap_10" / "metrics.json").exists():
                robustness_main(
                    [
                        "--manifest",
                        str(manifest_path),
                        "--output",
                        str(target),
                        "--model",
                        model,
                        "--split",
                        "test",
                        "--allow-test",
                    ]
                )
    write_json(
        output / "test_status.json",
        dict(
            status="completed",
            logical_evaluations=len(selected),
            unique_neural_evaluations=len(tested),
            classical=include_classical,
            robustness=include_robustness,
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--stage", choices=("plan", "train", "test", "report"), default="plan"
    )
    parser.add_argument("--profile", choices=("full", "smoke"), default="full")
    parser.add_argument("--allow-training", action="store_true")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--time-budget-hours", type=float, default=4)
    parser.add_argument("--include-classical", action="store_true")
    parser.add_argument("--include-robustness", action="store_true")
    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Skip large text trajectory exports in intermediate reports",
    )
    args = parser.parse_args(argv)
    if not np.isfinite(args.time_budget_hours) or args.time_budget_hours < 0:
        parser.error("Time budget must be finite and nonnegative; 0 means unlimited")
    if args.stage == "train" and not args.allow_training:
        parser.error("Explicit --allow-training required")
    if args.stage == "test" and (not args.allow_test or args.profile == "smoke"):
        parser.error("Test requires full profile and explicit --allow-test")
    plan = ensure_plan(args.manifest, args.output, args.profile)
    if args.stage in ("train", "test"):
        import torch

        if not torch.cuda.is_available():
            parser.error(
                "CUDA GPU unavailable. Enable a Kaggle GPU before training/testing."
            )
        torch.set_num_threads(2)
    if args.stage == "train":
        train(
            plan,
            args.manifest,
            args.output,
            resume=args.resume,
            budget_hours=args.time_budget_hours,
        )
    elif args.stage == "test":
        test(
            plan,
            args.manifest,
            args.output,
            args.include_classical,
            args.include_robustness,
        )
    elif args.stage == "report":
        from .publication import generate_publication

        generate_publication(
            args.output,
            args.output / "publication",
            export_predictions=not args.no_predictions,
        )
    status = progress(plan, args.output)
    print(json.dumps(status, ensure_ascii=False), flush=True)


def _select_search_winners(candidates):
    winners = {}
    for (family, variant), items in candidates.items():
        ade = float(np.mean([entry[1] for entry in items]))
        fde = float(np.mean([entry[2] for entry in items]))
        if family not in winners or (ade, fde) < (
            winners[family]["validation_macro_ADE"],
            winners[family]["validation_macro_FDE"],
        ):
            winners[family] = dict(
                variant=variant,
                validation_macro_ADE=ade,
                validation_macro_FDE=fde,
                seeds=[entry[0]["config"]["seed"] for entry in items],
            )
    return winners


if __name__ == "__main__":
    main()
