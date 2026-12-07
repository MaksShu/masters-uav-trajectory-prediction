import copy
import pytest
import torch
from experiments.kaggle.models_v12 import HybridPatch, build_model


def cfg(**changes):
    config = dict(
        model="hybrid_patch",
        L=20,
        H=12,
        hidden_size=16,
        num_layers=1,
        num_heads=4,
        dropout=0.0,
        v12_patch=5,
        v12_revin=True,
        v12_stats=True,
        v12_geometry=True,
    )
    config.update(changes)
    return config


def activate(model):
    torch.nn.init.normal_(model.head[-1].weight, std=0.03)
    torch.nn.init.normal_(model.linear_skip.weight, std=0.03)
    return model.eval()


@pytest.mark.parametrize(
    "patch,revin,stats,geometry",
    [
        (1, False, True, False),
        (5, False, True, False),
        (5, True, False, False),
        (5, True, True, False),
        (5, True, True, True),
    ],
)
def test_shape_full_horizon_and_persistence_initialization(
    patch, revin, stats, geometry
):
    model = build_model(
        cfg(v12_patch=patch, v12_revin=revin, v12_stats=stats, v12_geometry=geometry)
    ).eval()
    x = torch.rand(3, 20, 27)
    prediction = model(x)
    assert prediction.shape == (3, 12, 2) and torch.isfinite(prediction).all()
    assert torch.equal(prediction, x[:, -1:, :2].expand(-1, 12, -1))


def test_forecaster_ignores_all_video_context_even_with_active_heads():
    model = activate(HybridPatch(cfg()))
    x = torch.rand(2, 20, 27)
    changed = x.clone()
    changed[..., 2:] = torch.randn_like(changed[..., 2:]) * 100
    assert torch.equal(model(x), model(changed))
    assert torch.equal(model(x), model(x[..., :2]))


def test_full_history_gradients_and_trainable_encoder():
    model = activate(HybridPatch(cfg()))
    x = torch.rand(2, 20, 2, requires_grad=True)
    model(x).square().sum().backward()
    assert torch.isfinite(x.grad).all() and (x.grad.abs().sum((0, 2)) > 0).all()
    assert model.patch_projection.weight.grad.abs().sum() > 0


def test_revin_uses_observed_channel_statistics_and_floor():
    model = HybridPatch(cfg())
    x = torch.full((2, 20, 2), 0.5, requires_grad=True)
    norm, mean, std, stats = model.normalize_observed(x)
    assert torch.allclose(norm, torch.zeros_like(norm)) and torch.allclose(
        std, torch.full_like(std, 0.05)
    )
    assert torch.allclose(mean, x[:, :1] * model.coordinate_scale)
    (norm.sum() + stats.sum()).backward()
    assert torch.isfinite(x.grad).all()
    varied = torch.rand(2, 20, 2)
    normalized, mean, std, stats = model.normalize_observed(varied)
    assert torch.allclose(
        normalized * std + mean, varied * model.coordinate_scale, atol=1e-6
    )


@pytest.mark.parametrize(
    "revin,stats", [(True, True), (True, False), (False, True), (False, False)]
)
def test_masked_reconstruction_has_no_hidden_value_leakage(revin, stats):
    model = HybridPatch(cfg(v12_revin=revin, v12_stats=stats)).eval()
    x = torch.rand(2, 20, 27)
    mask = torch.tensor([[False, True, True, False], [True, True, False, False]])
    before, points = model.masked_reconstruct(x, mask)
    after = x.clone()
    after[..., :2][points] = torch.randn_like(after[..., :2][points]) * 300
    changed, newpoints = model.masked_reconstruct(after, mask)
    assert torch.equal(points, newpoints) and torch.equal(before, changed)
    assert before.shape == (2, 20, 2) and torch.isfinite(before).all()


def test_masked_loss_is_finite_weighted_and_updates_shared_encoder():
    model = HybridPatch(cfg(v12_ssl_weight=0.2))
    x = torch.rand(3, 20, 27)
    torch.manual_seed(5)
    loss = model.auxiliary_loss(x)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert model.patch_projection.weight.grad.abs().sum() > 0
    assert model.reconstruction_head.weight.grad.abs().sum() > 0
    zero = HybridPatch(cfg(v12_ssl_weight=0.0))
    assert zero.auxiliary_loss(x).item() == 0


def test_masked_loss_rng_reproducible():
    model = HybridPatch(cfg(v12_ssl_weight=0.1)).eval()
    x = torch.rand(3, 20, 2)
    torch.manual_seed(7)
    a = model.auxiliary_loss(x)
    torch.manual_seed(7)
    b = model.auxiliary_loss(x)
    assert torch.equal(a, b)


def test_geometry_branch_rotation_and_translation_equivariance_in_pixels():
    model = HybridPatch(cfg()).eval()
    with torch.no_grad():
        model.geometry_gain.fill_(0.6)
        torch.nn.init.normal_(model.geometry_head[-1].weight, std=0.02)
    x = torch.rand(2, 20, 2) * 0.3 + 0.3
    angle = 0.7
    rotation = torch.tensor(
        [
            [torch.cos(torch.tensor(angle)), -torch.sin(torch.tensor(angle))],
            [torch.sin(torch.tensor(angle)), torch.cos(torch.tensor(angle))],
        ]
    )
    pixels = x * model.coordinate_scale
    moved = (pixels @ rotation.T + torch.tensor([2.0, -1.0])) / model.coordinate_scale
    expected = (model.geometry_forecast(x) * model.coordinate_scale) @ rotation.T
    got = model.geometry_forecast(moved) * model.coordinate_scale
    assert torch.allclose(got, expected, atol=2e-5, rtol=2e-5)


def test_checkpoint_roundtrip_preserves_flags_buffers_and_predictions():
    model = activate(HybridPatch(cfg()))
    other = HybridPatch(cfg()).eval()
    other.load_state_dict(copy.deepcopy(model.state_dict()), strict=True)
    x = torch.rand(2, 20, 2)
    assert torch.equal(model(x), other(x))


@pytest.mark.parametrize(
    "changes",
    [
        dict(L=21, v12_patch=5),
        dict(hidden_size=15),
        dict(dropout=1.0),
        dict(v12_mask_ratio=1.0),
        dict(v12_ssl_weight=-1.0),
        dict(v12_stats=1),
        dict(representation="relative"),
        dict(output_mode="ar"),
    ],
)
def test_invalid_configurations(changes):
    with pytest.raises(ValueError):
        HybridPatch(cfg(**changes))


def test_mask_rejects_hidden_anchor_and_bad_shape():
    model = HybridPatch(cfg())
    x = torch.rand(2, 20, 2)
    with pytest.raises(ValueError):
        model.masked_reconstruct(x, torch.ones(2, 4, dtype=torch.bool))
    with pytest.raises(ValueError):
        model.masked_reconstruct(x, torch.zeros(2, 3, dtype=torch.bool))
    with pytest.raises(ValueError):
        model.masked_reconstruct(x, torch.zeros(2, 4))


def test_previous_coordinate_control_remains_usable():
    c = dict(
        model="flat_residual_mlp", L=20, H=12, hidden_size=16, num_layers=1, dropout=0.0
    )
    model = build_model(c).eval()
    x = torch.rand(2, 20, 27)
    assert model(x).shape == (2, 12, 2)
