"""Analytic and gradient checks; no optimizer, fitting, or dataset access."""

import math

import pytest
import torch

from experiments.kaggle.models import TrajectoryModel
from experiments.kaggle.models_v2 import MotionTransformer, build_model


def config(**kwargs):
    return dict(
        model="motion_transformer",
        L=5,
        H=7,
        hidden_size=8,
        num_heads=2,
        num_layers=1,
        **kwargs,
    )


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("prior", [False, True])
def test_shape_translation_equivariance_and_stationary_initialization(local, prior):
    model = build_model(config(v2_local_motion=local, v2_motion_prior=prior)).eval()
    x = torch.rand(3, 5, 2)
    # Exercise the learned correction too, beyond its initial zero values.
    torch.nn.init.normal_(model.decoder[-1].weight, std=0.02)
    shift = torch.tensor([0.3, -0.2])
    with torch.inference_mode():
        y, translated = model(x), model(x + shift)
    assert y.shape == (3, 7, 2)
    assert torch.allclose(translated, y + shift, atol=2e-6)
    assert torch.isfinite(y).all()
    fresh = build_model(config(v2_motion_prior=prior)).eval()
    stationary = torch.full((2, 5, 2), 0.3)
    with torch.inference_mode():
        assert torch.equal(fresh(stationary), torch.full((2, 7, 2), 0.3))


def test_initial_prediction_is_analytic_damped_velocity_prior():
    tau = 3.0
    model = build_model(config(v2_prior_tau=tau)).eval()
    velocity = torch.tensor([0.01, -0.02])
    x = 0.5 + torch.arange(5)[:, None] * velocity
    expected = x[-1:] + velocity * (
        tau * (1 - torch.exp(-torch.arange(1, 8)[:, None] / tau))
    )
    with torch.inference_mode():
        assert torch.allclose(model(x[None])[0], expected, atol=1e-6)


def test_no_prior_zero_head_starts_at_last_observation():
    model = build_model(config(v2_motion_prior=False)).eval()
    x = torch.rand(2, 5, 2)
    with torch.inference_mode():
        assert torch.equal(model(x), x[:, -1:].expand(-1, 7, -1))


def test_single_observation_and_odd_width():
    model = build_model(
        dict(
            model="motion_transformer",
            L=1,
            H=1,
            hidden_size=9,
            num_heads=3,
            num_layers=1,
        )
    ).eval()
    x = torch.tensor([[[0.7, 0.2]]])
    with torch.inference_mode():
        assert torch.equal(model(x), x)


def test_finite_gradient_through_learned_motion_features():
    model = build_model(config())
    # Zero initialization intentionally blocks upstream gradients on the first
    # optimization step. A nonzero head lets this check cover the entire graph.
    torch.nn.init.normal_(model.decoder[-1].weight, std=0.02)
    x = torch.rand(2, 5, 2, requires_grad=True)
    model(x).square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert model.input_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"L": 0},
        {"H": 1.5},
        {"hidden_size": 7, "num_heads": 2},
        {"representation": "relative"},
        {"output_mode": "ar"},
        {"dropout": 1},
        {"dropout": float("nan")},
        {"v2_feature_scale": 0},
        {"v2_velocity_window": 0},
        {"v2_prior_tau": -1},
        {"frame_width": float("inf")},
        {"frame_height": -10},
        {"v2_motion_prior": "false"},
        {"v2_local_motion": 1},
    ],
)
def test_invalid_configuration(overrides):
    cfg = config()
    cfg.update(overrides)
    with pytest.raises(ValueError):
        build_model(cfg)


def test_forward_rejects_wrong_history_length():
    with pytest.raises(ValueError, match="shape"):
        build_model(config())(torch.zeros(2, 4, 2))


def test_legacy_dispatch_keeps_original_model():
    model = build_model(dict(L=3, H=2, hidden_size=8, num_heads=2, num_layers=1))
    assert isinstance(model, TrajectoryModel)
