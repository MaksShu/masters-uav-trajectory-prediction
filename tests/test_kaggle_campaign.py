"""Campaign safety and dependency tests; no training/optimizer steps."""

import json
from pathlib import Path

import pytest

from experiments.kaggle.campaign import (
    create_plan,
    fit_key,
    ensure_plan,
    freeze,
    progress,
    main,
    alias_evaluation,
)
from experiments.kaggle.io import write_json


def test_full_campaign_counts_reuse_and_explicit_ar():
    plan = create_plan({"sha256": "dataset-v1"})
    assert plan["logical_count"] == 261
    assert plan["fit_count"] == 249
    assert len(set(item["run_id"] for item in plan["logical_runs"])) == 261
    assert all(
        c["ar_decoder"] == "gru"
        for c in plan["fits"].values()
        if c["output_mode"] == "ar"
    )
    assert all(c["device"] == "cuda" for c in plan["fits"].values())


def test_fit_identity_excludes_labels_but_includes_seed_and_dataset():
    c = create_plan({"sha256": "d"}, "smoke")["logical_runs"][0]["config"]
    assert fit_key(c, "d") == fit_key(dict(c, experiment="other", variant="other"), "d")
    assert fit_key(c, "d") != fit_key(dict(c, seed=73), "d")
    assert fit_key(c, "d") != fit_key(c, "other-dataset")


def test_existing_plan_cannot_change_dataset(tmp_path):
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"sha256": "a"})
    ensure_plan(manifest, tmp_path / "out", "smoke")
    write_json(manifest, {"sha256": "b"})
    with pytest.raises(ValueError, match="changed"):
        ensure_plan(manifest, tmp_path / "out", "smoke")


def test_freeze_uses_seed_mean_not_single_best_seed(tmp_path):
    logical = []
    for variant, values in [("unstable", [0.01, 0.5]), ("stable", [0.1, 0.11])]:
        for seed, score in enumerate(values):
            run = f"{variant}_{seed}"
            config = dict(
                experiment="search", model="transformer", variant=variant, seed=seed
            )
            logical.append(dict(run_id=run, fit_id=run, config=config))
            path = (
                tmp_path
                / "evaluations"
                / run
                / "publisher_gt"
                / "validation"
                / "metrics.json"
            )
            write_json(path, {"diagonal": {"macro_ADE": score, "macro_FDE": score * 2}})
    plan = dict(logical_runs=logical, dataset_sha256="d", profile="full")
    frozen = freeze(plan, tmp_path)
    assert frozen["search_winners"]["transformer"]["variant"] == "stable"
    assert frozen["test_run_ids"] == ["stable_0", "stable_1"]
    assert not (tmp_path / "test").exists()


def test_freeze_refuses_missing_validation(tmp_path):
    plan = dict(
        logical_runs=[dict(run_id="missing", config={})],
        dataset_sha256="d",
        profile="full",
    )
    with pytest.raises(ValueError, match="validation"):
        freeze(plan, tmp_path)


def test_training_and_test_gates_before_loading_data(tmp_path):
    common = [
        "--manifest",
        str(tmp_path / "missing"),
        "--output",
        str(tmp_path / "out"),
    ]
    with pytest.raises(SystemExit):
        main(common + ["--stage", "train"])
    with pytest.raises(SystemExit):
        main(common + ["--stage", "test"])
    with pytest.raises(SystemExit):
        main(common + ["--stage", "test", "--allow-test", "--profile", "smoke"])


def test_plan_on_cpu_is_safe_and_reports_pending(tmp_path):
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"sha256": "d"})
    main(
        [
            "--manifest",
            str(manifest),
            "--output",
            str(tmp_path / "out"),
            "--profile",
            "smoke",
        ]
    )
    state = json.loads((tmp_path / "out/campaign_status.json").read_text())
    assert state["pending"] == 1 and state["completed"] == 0
    assert not list(tmp_path.rglob("*.pth"))


def test_cpu_training_cannot_start(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    manifest = tmp_path / "manifest.json"
    write_json(manifest, {"sha256": "d"})
    with pytest.raises(SystemExit):
        main(
            [
                "--manifest",
                str(manifest),
                "--output",
                str(tmp_path / "out"),
                "--profile",
                "smoke",
                "--stage",
                "train",
                "--allow-training",
            ]
        )
    assert not list(tmp_path.rglob("*.pth"))
