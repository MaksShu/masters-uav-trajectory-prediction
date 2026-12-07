"""GPU benchmark contracts; tests do not require CUDA or run training."""

import json
import numpy as np
import pytest

from experiments.kaggle.gpu_benchmark import (
    select_specs,
    summarize_samples,
    timed_samples,
    save_outputs,
    compatible_plans,
    main,
)


def test_all_families_variants_and_lh_present_without_duplicate_configs():
    specs = select_specs()
    assert {s["config"]["model"] for s in specs} >= {
        "transformer",
        "gru",
        "lstm",
        "tcn",
        "mlp",
    }
    assert len({s["id"] for s in specs}) == len(specs)
    for family in ("transformer", "gru"):
        assert {
            (s["config"]["L"], s["config"]["H"])
            for s in specs
            if s["config"]["model"] == family
        } >= {(L, H) for L in (10, 20, 30, 60) for H in (15, 30, 60, 90)}
    assert any(s["config"].get("attention") is False for s in specs)
    assert any(s["config"].get("positional_encoding") == "none" for s in specs)
    assert any(s["config"].get("ar_decoder") == "gru" for s in specs)
    assert all(s["weights"] == "random_initialization_for_timing_only" for s in specs)


def test_legacy_ar_explicit_optional_variant():
    normal = select_specs()
    slow = select_specs(include_slow_ar=True)
    assert len(slow) == len(normal) + 1
    assert any(s["config"].get("ar_decoder") == "shared_window" for s in slow)


def test_quantiles_throughput_are_for_batch_not_single_request():
    row = summarize_samples([1, 2, 3], batch=10, horizon=60)
    assert row["latency_ms_p50"] == 2
    assert row["forecasts_per_second"] == 5000
    assert row["future_points_per_second"] == 300000
    assert row["amortized_ms_per_track"] == 0.2
    with pytest.raises(ValueError):
        summarize_samples([0], 1, 1)


def test_gpu_event_timing_includes_sync_and_separate_memory(monkeypatch):
    import torch

    calls = []

    class Event:
        def __init__(self, **kw):
            pass

        def record(self):
            calls.append("record")

        def synchronize(self):
            calls.append("event_sync")

        def elapsed_time(self, other):
            return 2.5

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device: calls.append("device_sync")
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 180)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 256)
    values, memory = timed_samples(
        lambda: calls.append("forward"), 3, 2, "cuda:0", True
    )
    assert values == [2.5] * 3
    assert calls.count("forward") == 5 and calls.count("event_sync") == 3
    assert "device_sync" in calls
    assert memory["additional_peak_allocated_bytes"] == 80


def test_dry_run_needs_neither_gpu_nor_dataset(tmp_path):
    main(["--output", str(tmp_path), "--dry-run"])
    data = json.loads((tmp_path / "plan.json").read_text())
    assert len(data["specs"]) > 40
    assert not (tmp_path / "summary.csv").exists()


def test_no_gpu_refuses_cpu_fallback(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="No CPU fallback"):
        main(["--output", str(tmp_path)])
    assert not (tmp_path / "summary.csv").exists()


def test_text_saving_and_no_training_claims(tmp_path):
    rows = [dict(model="gru", status="ok", latency_ms_p50=2.5)]
    save_outputs(
        tmp_path,
        rows,
        [dict(repeat=0, latency_ms=2.5)],
        {"gpu_name": "synthetic-test"},
        {},
        [],
    )
    for ext in ("csv", "tsv", "txt"):
        assert (tmp_path / f"summary.{ext}").is_file()
        assert (tmp_path / f"raw_samples.{ext}").is_file()
    report = json.loads((tmp_path / "benchmark.json").read_text())
    assert not report["training_executed"] and not report["accuracy_evaluated"]


def test_each_planned_config_can_construct_model():
    from experiments.kaggle.models import build_model

    for spec in select_specs():
        model = build_model(spec["config"])
        assert (
            model.input_len == spec["config"]["L"]
            and model.pred_len == spec["config"]["H"]
        )


def test_incremental_raw_export_preserves_one_copy_per_sample(tmp_path):
    import csv

    first = dict(
        spec_id="a", batch_size=1, scope="gpu_forward", repeat=0, latency_ms=1.0
    )
    second = dict(first, repeat=1, latency_ms=2.0)
    save_outputs(tmp_path, [], [first], {}, {}, [], raw_append_from=0)
    save_outputs(tmp_path, [], [first, second], {}, {}, [], raw_append_from=1)
    save_outputs(tmp_path, [], [first, second], {}, {}, [], raw_append_from=2)
    with (tmp_path / "raw_samples.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 2


def test_same_checkpoint_can_move_but_changed_weights_cannot_resume():
    a = {"specs": [{"checkpoint": "/old/a.pth", "checkpoint_sha256": "a"}]}
    b = {"specs": [{"checkpoint": "/new/a.pth", "checkpoint_sha256": "a"}]}
    c = {"specs": [{"checkpoint": "/new/a.pth", "checkpoint_sha256": "b"}]}
    assert compatible_plans(a, b)
    assert not compatible_plans(a, c)


def test_checkpoint_discovery_uses_weights_not_location_for_id(tmp_path):
    import shutil, torch
    from experiments.kaggle.models import build_model

    config = dict(
        model="transformer", L=2, H=3, hidden_size=8, num_layers=1, num_heads=2, seed=42
    )
    original = tmp_path / "old" / "same_model" / "best.pth"
    original.parent.mkdir(parents=True)
    torch.save(
        {"config": config, "model_state_dict": build_model(config).state_dict()},
        original,
    )
    copied = tmp_path / "new" / "same_model" / "best.pth"
    copied.parent.mkdir(parents=True)
    shutil.copy2(original, copied)
    first = select_specs(checkpoints_root=tmp_path / "old")[0]
    second = select_specs(checkpoints_root=tmp_path / "new")[0]
    assert first["id"] == second["id"] and first["checkpoint"] != second["checkpoint"]
