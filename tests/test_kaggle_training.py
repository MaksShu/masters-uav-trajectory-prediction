"""Training infrastructure checks without executing optimization."""

import random
import numpy as np
import pytest
import torch
from experiments.kaggle.training import (
    _rng_state,
    _restore_rng,
    _checkpoint,
    _metric,
    train_run,
)


def test_rng_checkpoint_weights_only_roundtrip(tmp_path):
    generator = torch.Generator().manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    _checkpoint(tmp_path / "last.pth", {"rng_state": _rng_state(generator)})
    expected = (
        random.random(),
        np.random.random(),
        torch.rand(3),
        torch.rand(3, generator=generator),
    )
    state = torch.load(tmp_path / "last.pth", weights_only=True)["rng_state"]
    _restore_rng(state, generator)
    actual = (
        random.random(),
        np.random.random(),
        torch.rand(3),
        torch.rand(3, generator=generator),
    )
    assert expected[:2] == actual[:2]
    assert torch.equal(expected[2], actual[2]) and torch.equal(expected[3], actual[3])


def test_validation_macro_aspect_ratio():
    truth = np.zeros((3, 1, 2))
    pred = np.array([[[1, 0]], [[1, 0]], [[0, 1]]])
    score = _metric(
        pred,
        truth,
        {
            "groups": ["long", "long", "short"],
            "widths": np.array([4, 4, 4]),
            "heights": np.array([3, 3, 3]),
        },
    )
    assert score == pytest.approx(0.7)


@pytest.mark.parametrize("value", [0, -1, float("inf")])
def test_invalid_positive_configuration_fails_before_dataset_access(tmp_path, value):
    with pytest.raises(ValueError):
        train_run({"epochs": value}, {}, tmp_path / "run")


def test_pause_only_after_first_committed_epoch():
    from experiments.kaggle.training import _pause_requested

    calls = []

    def stop():
        calls.append(1)
        return True

    assert not _pause_requested([], stop)
    assert calls == []
    assert _pause_requested([{"epoch": 1}], stop)
    assert calls == [1]
    assert not _pause_requested([{"epoch": 1}], None)
    assert not _pause_requested([{"epoch": 1}], lambda: False)


@pytest.mark.parametrize("saved_count,current_count", [(2, 1), (1, 2)])
def test_cuda_rng_count_change_resumes_available_devices(
    monkeypatch, saved_count, current_count
):
    generator = torch.Generator().manual_seed(42)
    state = _rng_state(generator)
    state["cuda"] = [
        torch.tensor([index], dtype=torch.uint8) for index in range(saved_count)
    ]
    restored = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: current_count)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state",
        lambda rng, device: restored.append((rng.tolist(), device)),
    )
    with pytest.warns(RuntimeWarning, match="device count changed"):
        _restore_rng(state, generator)
    assert restored == [
        ([index], index) for index in range(min(saved_count, current_count))
    ]
