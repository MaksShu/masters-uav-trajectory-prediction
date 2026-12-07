import csv
import gzip
import json
from pathlib import Path
import numpy as np
from experiments.kaggle.evaluation import save_evaluation
from experiments.kaggle.publication import generate_publication


def _evaluation(root, name, seed=1, **updates):
    config = dict(
        experiment="baseline",
        variant="transformer",
        model="transformer",
        L=2,
        H=3,
        split="validation",
        seed=seed,
        model_hz=30,
        lr=0.001,
        augmentation={},
    )
    config.update(updates)
    y = np.zeros((2, 3, 2))
    p = y + 0.1 * seed
    save_evaluation(
        root / name / "validation",
        y,
        p,
        ["a", "b"],
        metadata=config,
        widths=[640, 640],
        heights=[480, 480],
    )
    return config


def test_text_exports_and_config_seed_aggregation(tmp_path, monkeypatch):
    import experiments.kaggle.publication as module

    monkeypatch.setattr(module, "_plots", lambda *args: [])
    root = tmp_path / "results"
    out = tmp_path / "publication"
    _evaluation(root, "seed1", 1)
    _evaluation(root, "seed2", 2)
    _evaluation(root, "different_lr", 3, lr=0.002)
    result = generate_publication(root, out)
    assert result["evaluations"] == 3
    with (out / "seed_aggregates.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert sorted(int(r["n_seeds"]) for r in rows) == [1, 2]
    assert (out / "evaluations.tsv").exists() and (out / "evaluations.txt").exists()
    with gzip.open(
        out / "predictions" / "seed1" / "validation" / "predictions.csv.gz", "rt"
    ) as handle:
        predictions = list(csv.DictReader(handle))
    assert len(predictions) == 6 and predictions[0]["status"] == "ok"
    assert "Основна метрика" in (out / "summary.uk.md").read_text()
    assert (out / "metrics_long.csv").stat().st_size > 100


def test_validation_only_search_and_pending_statuses(tmp_path, monkeypatch):
    import experiments.kaggle.publication as module

    monkeypatch.setattr(module, "_plots", lambda *args: [])
    root = tmp_path / "results"
    out = tmp_path / "publication"
    config = _evaluation(root, "valid", experiment="search")
    _evaluation(root, "test", experiment="search", split="test")
    (root / "valid" / "status.json").write_text(json.dumps({"status": "completed"}))
    (root / "valid" / "config.json").write_text(json.dumps(config))
    (root / "failed").mkdir()
    (root / "failed" / "status.json").write_text(json.dumps({"status": "failed"}))
    (root / "plans.json").write_text(json.dumps([dict(config, variant="future")]))
    result = generate_publication(root, out)
    assert result["training_status_counts"]["failed"] == 1
    assert result["training_status_counts"]["planned_not_started"] == 1
    with (out / "hyperparameter_search_validation.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and rows[0]["split"] == "validation"


def test_ablation_pairs_seed_and_partial_empty(tmp_path, monkeypatch):
    import experiments.kaggle.publication as module

    monkeypatch.setattr(module, "_plots", lambda *args: [])
    root = tmp_path / "results"
    root.mkdir()
    out = tmp_path / "publication"
    assert generate_publication(root, out)["evaluations"] == 0
    _evaluation(root, "full", experiment="ablation", variant="full")
    _evaluation(root, "removed", experiment="ablation", variant="no_position")
    _evaluation(root, "unpaired", seed=2, experiment="ablation", variant="no_position")
    generate_publication(root, out)
    with (out / "ablations.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and float(rows[0]["delta_macro_ADE"]) == 0


def test_publication_plot_smoke(tmp_path):
    root = tmp_path / "results"
    out = tmp_path / "publication"
    _evaluation(root, "lh", experiment="lh")
    _evaluation(root, "base")
    result = generate_publication(root, out)
    assert len(result["figures"]) >= 2
    assert all((out / f).exists() for f in result["figures"])


def test_interim_no_predictions_and_seed_fit_ids(tmp_path, monkeypatch):
    import experiments.kaggle.publication as module

    monkeypatch.setattr(module, "_plots", lambda *args: [])
    root = tmp_path / "results"
    out = tmp_path / "publication"
    for seed in (17, 42, 73):
        _evaluation(
            root,
            str(seed),
            seed=seed,
            fit_id=f"fit_{seed}",
            shared_fit_reference=f"/fits/{seed}",
        )
    result = generate_publication(root, out, export_predictions=False)
    assert not result["prediction_export_enabled"]
    assert result["prediction_exports"] == 0
    assert not (out / "predictions").exists()
    with (out / "seed_aggregates.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and int(rows[0]["n_seeds"]) == 3
    result = generate_publication(root, out, export_predictions=True)
    assert result["prediction_exports"] == 3


def test_same_output_root_rejected(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="differ"):
        generate_publication(tmp_path, tmp_path)
