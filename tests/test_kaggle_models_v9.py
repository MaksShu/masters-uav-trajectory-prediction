"""Analytical model invariants; no research training in these tests."""

import copy
import pytest
import torch
from experiments.kaggle.models_v9 import (
    TemporalSpline,
    CausalTemporalBlock,
    build_model,
)
from experiments.kaggle.models_v4 import FlatResidualMLP


def cfg(**overrides):
    return dict(
        dict(
            model="temporal_spline",
            L=30,
            H=60,
            hidden_size=16,
            num_layers=3,
            dropout=0.0,
            v9_knots=12,
        ),
        **overrides,
    )


@pytest.mark.parametrize("L,H", [(1, 1), (30, 60), (45, 60), (60, 60)])
def test_initial_persistence_and_shape(L, H):
    m = build_model(cfg(L=L, H=H)).eval()
    x = torch.rand(2, L, 2)
    y = m(x)
    assert y.shape == (2, H, 2)
    assert torch.equal(y, x[:, -1:].expand(-1, H, -1))
    assert torch.isfinite(y).all()


def test_linear_spline_exact_for_constant_velocity():
    m = TemporalSpline(cfg())
    times = torch.arange(1, 13).float() / 12 * 2
    velocity = torch.tensor([3.0, -4.0])
    knots = times[None, :, None] * velocity
    result = m.decode_knots(knots)
    expected = torch.arange(1, 61).float()[None, :, None] / 30 * velocity
    assert torch.allclose(result, expected, atol=1e-6)
    assert torch.allclose(m.interpolation.sum(1), torch.ones(60))
    assert torch.equal(result[:, -1], knots[:, -1])


def test_gradients_checkpoint_and_complete_history_sensitivity():
    torch.manual_seed(17)
    m = TemporalSpline(cfg(L=60)).eval()
    torch.nn.init.normal_(m.head[-1].weight, std=0.1)
    torch.nn.init.normal_(m.linear_skip[-1].weight, std=0.1)
    x = torch.rand(2, 60, 2, requires_grad=True)
    m(x).square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert (x.grad.abs().sum((0, 2)) > 0).all()
    for p in m.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    restored = TemporalSpline(cfg(L=60)).eval()
    restored.load_state_dict(copy.deepcopy(m.state_dict()), strict=True)
    assert torch.equal(m(x), restored(x))
    reordered = x.detach().clone()
    reordered[:, :-1] = reordered[:, :-1].flip(1)
    assert not torch.allclose(m(x), m(reordered))


def test_temporal_block_is_causal():
    torch.manual_seed(2)
    m = CausalTemporalBlock(8, 4, 0.0).eval()
    x = torch.randn(2, 30, 8)
    altered = x.clone()
    altered[:, 20:] += 10
    assert torch.equal(m(x)[:, :20], m(altered)[:, :20])


def test_geometry_slopes_and_anchor():
    m = TemporalSpline(cfg())
    velocity = torch.tensor([0.02, -0.03])
    x = 0.5 + torch.arange(30).float()[None, :, None] / 30 * velocity
    tokens, geo = m.features(x)
    expected = velocity * m.coordinate_scale
    assert torch.allclose(
        geo[:, -len(m.slope_weights) * 2 :].reshape(1, -1, 2),
        expected.expand(1, len(m.slope_weights), 2),
        atol=1e-5,
    )
    assert torch.allclose(
        tokens[..., -2:], ((x[:, -1:] - 0.5) * m.coordinate_scale).expand(-1, 30, -1)
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("L", 0),
        ("H", -1),
        ("v9_knots", 0),
        ("hidden_size", 0),
        ("num_layers", 0),
        ("v9_rank", 0),
        ("dropout", float("nan")),
        ("dropout", 1),
        ("representation", "relative"),
        ("output_mode", "ar"),
    ],
)
def test_invalid_config(key, value):
    with pytest.raises(ValueError):
        TemporalSpline(cfg(**{key: value}))


def test_bad_input_shape():
    with pytest.raises(ValueError):
        TemporalSpline(cfg())(torch.rand(2, 29, 2))


def test_original_fallback_unchanged():
    c = cfg(model="flat_residual_mlp")
    torch.manual_seed(17)
    original = FlatResidualMLP(c)
    torch.manual_seed(17)
    wrapped = build_model(c)
    assert isinstance(wrapped, FlatResidualMLP)
    assert all(
        torch.equal(value, wrapped.state_dict()[key])
        for key, value in original.state_dict().items()
    )
