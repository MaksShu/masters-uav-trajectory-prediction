"""Integration contracts; never invoke training/backward or optimizer steps."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.kaggle.io import load_splits
from experiments.kaggle.run import main
from experiments.kaggle.suites import make_suite, run_id


def fixture_bundle(tmp_path, overlap=False):
    # Distinct sources and windows in all splits.
    x = np.arange(3 * 60 * 2, dtype=np.float32).reshape(3, 60, 2) / 1000
    y = np.arange(3 * 90 * 2, dtype=np.float32).reshape(3, 90, 2) / 1000
    np.savez(
        tmp_path / "master.npz",
        X=x,
        Y=y,
        split=np.array(["train", "validation", "test"]),
        source_group_id=np.array(["a", "a" if overlap else "b", "c"]),
        window_id=np.array(["a1", "b1", "c1"]),
        width=np.array([1920] * 3),
        height=np.array([1080] * 3),
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"arrays": "master.npz", "hz": 30}))
    return path


def test_common_anchors_crop_and_metadata(tmp_path):
    arrays = load_splits(fixture_bundle(tmp_path), L=10, H=15, splits=("validation",))[
        "validation"
    ]
    assert arrays["X"].shape == (1, 10, 2)
    assert arrays["Y"].shape == (1, 15, 2)
    assert arrays["X"][0, -1, 0] == pytest.approx(0.238)
    assert arrays["groups"].tolist() == ["b"]
    assert arrays["widths"].tolist() == [1920]


def test_loader_rejects_source_leak(tmp_path):
    with pytest.raises(ValueError, match="crosses splits"):
        load_splits(fixture_bundle(tmp_path, overlap=True))


def test_loader_rejects_checksum_mismatch(tmp_path):
    path = fixture_bundle(tmp_path)
    value = json.loads(path.read_text())
    value["sha256"] = "wrong"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="checksum"):
        load_splits(path)


def test_training_and_test_guards(tmp_path):
    with pytest.raises(SystemExit):
        main(["train", "--output", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["baselines", "--split", "test", "--output", str(tmp_path)])
    assert not list(tmp_path.rglob("*.pth"))


def test_deterministic_unique_suite_ids():
    runs = make_suite("lh")
    assert len(runs) == 96
    assert len(set(map(run_id, runs))) == 96
    assert make_suite("search") == make_suite("search")


def test_plan_needs_no_dataset_or_training(tmp_path):
    main(["plan", "--suite", "ablation", "--output", str(tmp_path)])
    plan = json.loads((tmp_path / "ablation.json").read_text())
    assert len(plan) == 27
    assert not list(tmp_path.rglob("*.pth"))


def test_every_suite_builds_without_training():
    from experiments.kaggle.models import build_model

    for name in ("baseline", "lh", "ablation", "architecture", "search"):
        for config in make_suite(name, seeds=(42,)):
            model = build_model(config)
            assert model.input_len == config["L"]
            assert model.pred_len == config["H"]
