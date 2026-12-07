"""Analytical inference and ablation invariants; no research-model training."""

import copy
import pytest
import torch
from experiments.kaggle.models_v10 import (
    ContextTransformer,
    build_model,
    BOX_INDICES,
    CAMERA_INDICES,
)
from experiments.kaggle.models_v4 import build_model as build_flat


def cfg(**updates):
    c = dict(
        model="context_transformer",
        L=30,
        H=60,
        input_features=27,
        hidden_size=16,
        num_layers=1,
        num_heads=4,
        dropout=0.0,
        v10_knots=12,
        v10_decoder_layers=1,
    )
    c.update(updates)
    return c


def active(model):
    torch.nn.init.normal_(model.head[-1].weight, std=0.1)
    torch.nn.init.normal_(model.linear_skip[-1].weight, std=0.1)
    return model.eval()


@pytest.mark.parametrize("L,H,knots", [(1, 1, 1), (30, 60, 12), (60, 60, 24)])
def test_initial_persistence_and_full_shape(L, H, knots):
    m = build_model(cfg(L=L, H=H, v10_knots=knots)).eval()
    x = torch.rand(2, L, 27)
    y = m(x)
    assert y.shape == (2, H, 2) and torch.isfinite(y).all()
    assert torch.equal(y, x[:, -1:, :2].expand(-1, H, -1))


@pytest.mark.parametrize(
    "mode,indices",
    [("none", range(25)), ("box", CAMERA_INDICES), ("camera", BOX_INDICES)],
)
def test_ablations_mask_every_path_after_nonzero_normalized_heads(mode, indices):
    torch.manual_seed(17)
    m = active(ContextTransformer(cfg(context_mode=mode)))
    m.set_normalization(torch.randn(27), torch.rand(27) + 0.2)
    x = torch.rand(2, 30, 27)
    altered = x.clone()
    for i in indices:
        altered[..., i + 2] += torch.randn(2, 30) * 100
    assert torch.equal(m(x), m(altered))
    # An allowed coordinate channel still influences the prediction.
    altered = x.clone()
    altered[:, 0, 0] += 0.1
    assert not torch.equal(m(x), m(altered))


def test_normalization_checkpoint_and_validation():
    m = ContextTransformer(cfg()).eval()
    mean = torch.linspace(-1, 1, 27)
    std = torch.linspace(0, 2, 27)
    m.set_normalization(mean, std)
    assert torch.equal(m.norm_mean, mean)
    assert m.norm_std.min() >= 1e-3
    restored = ContextTransformer(cfg()).eval()
    restored.load_state_dict(copy.deepcopy(m.state_dict()), strict=True)
    x = torch.rand(2, 30, 27)
    assert torch.equal(m(x), restored(x))
    assert torch.equal(m.norm_std, restored.norm_std)
    for a, b in [
        (torch.zeros(26), torch.ones(27)),
        (torch.zeros(27), -torch.ones(27)),
        (torch.full((27,), float("nan")), torch.ones(27)),
    ]:
        with pytest.raises(ValueError):
            m.set_normalization(a, b)


def test_all_history_sensitivity_and_finite_backward():
    torch.manual_seed(2)
    m = active(ContextTransformer(cfg(L=60)))
    x = torch.rand(2, 60, 27, requires_grad=True)
    m(x).square().mean().backward()
    assert torch.isfinite(x.grad).all() and (x.grad.abs().sum((0, 2)) > 0).all()
    for p in m.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    altered = x.detach().clone()
    altered[:, :-1] = altered[:, :-1].flip(1)
    assert not torch.equal(m(x), m(altered))


def test_linear_knots_decode_all_future_points():
    m = ContextTransformer(cfg())
    v = torch.tensor([2.0, -3.0])
    t = torch.arange(1, 13).float() / 12 * 2
    knots = t[None, :, None] * v
    expected = torch.arange(1, 61).float()[None, :, None] / 30 * v
    assert torch.allclose(m.decode_knots(knots), expected, atol=1e-6)
    assert torch.equal(m.decode_knots(knots)[:, -1], knots[:, -1])
    assert torch.allclose(m.interpolation.sum(1), torch.ones(60))


def test_large_six_layer_model_finite_shape():
    m = ContextTransformer(cfg(L=60, hidden_size=256, num_heads=8, num_layers=6)).eval()
    with torch.inference_mode():
        y = m(torch.rand(1, 60, 27))
    assert y.shape == (1, 60, 2) and torch.isfinite(y).all()
    assert sum(p.numel() for p in m.parameters()) > 5_000_000


def test_reference_fallback_exact_state_and_input_slice():
    c = dict(
        model="flat_residual_mlp", L=30, H=60, hidden_size=16, num_layers=2, dropout=0.0
    )
    original = build_flat(c).eval()
    wrapped = build_model(c).eval()
    wrapped.load_state_dict(copy.deepcopy(original.state_dict()), strict=True)
    x = torch.rand(2, 30, 27)
    assert torch.equal(original(x[..., :2]), wrapped(x))


@pytest.mark.parametrize(
    "updates",
    [
        dict(input_features=21),
        dict(context_mode="future"),
        dict(hidden_size=15),
        dict(dropout=True),
        dict(dropout=1.0),
        dict(representation="relative"),
        dict(output_mode="ar"),
    ],
)
def test_invalid_configuration(updates):
    with pytest.raises(ValueError):
        ContextTransformer(cfg(**updates))
