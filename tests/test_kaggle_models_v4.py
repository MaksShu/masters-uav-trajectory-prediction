"""Geometry and inference contracts for the fast MLP; no optimization runs."""

import pytest
import torch

from experiments.kaggle.models import TrajectoryModel
from experiments.kaggle.models_v3 import MotionQueryTransformer
from experiments.kaggle.models_v4 import FlatResidualMLP, build_model


def config(**updates):
    return dict(
        dict(
            model="flat_residual_mlp",
            L=5,
            H=7,
            hidden_size=12,
            num_layers=2,
            dropout=0.0,
            model_hz=30.0,
        ),
        **updates,
    )


@pytest.mark.parametrize(
    "updates",
    [
        {},
        {"v4_motion_features": False},
        {"v4_linear_skip": False},
        {"v4_motion_features": False, "v4_linear_skip": False},
        {"hidden_size": 9, "num_layers": 3},
        {"L": 1, "H": 1},
    ],
)
def test_shape_finite_output_and_initial_persistence(updates):
    cfg = config(**updates)
    model = build_model(cfg).eval()
    x = torch.rand(2, cfg["L"], 2)
    with torch.inference_mode():
        actual = model(x)
    assert actual.shape == (2, cfg["H"], 2)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, x[:, -1:].expand(-1, cfg["H"], -1))


def test_absolute_anchor_information_can_affect_displacement():
    model = build_model(config()).eval()
    # Expose an exact absolute-position dependence through the direct path.
    # Translation equivariance would forbid this behavior, which is intended.
    with torch.no_grad():
        model.linear_skip.weight[0::2, 0] = 1.0
        model.linear_skip.weight[1::2, 1] = 1.0
    x = torch.full((1, 5, 2), 0.5)
    offset = torch.tensor([0.1, -0.2])
    with torch.inference_mode():
        baseline = model(x)
        shifted = model(x + offset)
    assert torch.allclose(shifted - baseline, 2 * offset, atol=1e-6)


def test_full_history_order_is_preserved_by_linear_skip():
    model = build_model(config(v4_motion_features=False)).eval()
    with torch.no_grad():
        # Base features are absolute anchor, then the complete ordered history.
        model.linear_skip.weight[0::2, 2] = 1.0
    x = torch.full((1, 5, 2), 0.5)
    x[:, 0, 0] = 0.4
    permuted = x.clone()
    permuted[:, [0, 1]] = permuted[:, [1, 0]]
    with torch.inference_mode():
        assert not torch.equal(model(x), model(permuted))


def test_output_units_are_isotropic_pixels():
    model = build_model(config()).eval()
    with torch.no_grad():
        # A 0.1-unit correction is ten pixels on either image axis.
        model.head.bias.fill_(0.1)
    x = torch.full((2, 5, 2), 0.5)
    with torch.inference_mode():
        pixel_displacement = (model(x) - x[:, -1:]) * torch.tensor([1920.0, 1080.0])
    assert torch.allclose(pixel_displacement, torch.full((2, 7, 2), 10.0), atol=1e-4)


def test_motion_slopes_have_known_velocity_scale():
    model = build_model(config()).eval()
    times = torch.arange(5).float() / 30
    slope = torch.tensor([0.2, -0.1])
    history = times[:, None] * slope
    calculated = torch.einsum("wl,lc->wc", model.slope_weights, history)
    assert torch.allclose(calculated, slope.expand_as(calculated), atol=1e-6)


@pytest.mark.parametrize(
    "updates",
    [
        {},
        {"v4_motion_features": False},
        {"L": 1, "H": 1},
        {"L": 30, "frame_width": 1280.0, "frame_height": 720.0},
    ],
)
def test_fused_geometry_matches_direct_cpu_reference(updates):
    cfg = config(**updates)
    model = build_model(cfg)
    generator = torch.Generator().manual_seed(42)
    x = torch.rand(4, cfg["L"], 2, generator=generator)
    centered = (x - x[:, -1:]) * model.coordinate_scale
    anchor = (x[:, -1] - model.frame_center) * model.coordinate_scale
    pieces = [anchor, centered.flatten(1)]
    if model.motion_features:
        velocity = torch.diff(centered, dim=1, prepend=centered[:, :1]) * model.hz
        slopes = torch.einsum("wl,blc->bwc", model.slope_weights, centered)
        pieces += [velocity.flatten(1), slopes.flatten(1)]
    reference = torch.cat(pieces, dim=1)
    fused = torch.nn.functional.linear(
        x.flatten(1), model.feature_matrix, model.feature_bias
    )
    # Fused coefficients reorder floating-point products/subtractions; compare
    # within float32 rounding tolerance rather than requiring bitwise equality.
    assert torch.allclose(fused, reference, atol=2e-4, rtol=2e-5)
    torch.nn.init.normal_(model.head.weight, std=0.01)
    if model.linear_skip is not None:
        torch.nn.init.normal_(model.linear_skip.weight, std=0.01)
    output = model.head(model.encoder(reference))
    if model.linear_skip is not None:
        output += model.linear_skip(reference[:, : model.base_feature_count])
    expected = x[:, -1:] + output.reshape(4, cfg["H"], 2) / model.coordinate_scale
    assert torch.allclose(model(x), expected, atol=2e-6, rtol=2e-6)


def test_gradients_cover_absolute_history_and_motion_paths():
    model = build_model(config())
    # The intentional zero head blocks upstream gradients only before the first
    # update. A nonzero head exercises all learned encoder paths in this check.
    torch.nn.init.normal_(model.head.weight, std=0.03)
    x = torch.rand(2, 5, 2, requires_grad=True)
    model(x).square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad[:, :-1].abs().sum() > 0
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert model.encoder[0].weight.grad.abs().sum() > 0


def test_checkpoint_roundtrip_preserves_trained_nonzero_head(tmp_path):
    cfg = config(dropout=0.1)
    model = build_model(cfg).eval()
    torch.nn.init.normal_(model.head.weight, std=0.03)
    torch.nn.init.normal_(model.linear_skip.weight, std=0.03)
    x = torch.rand(2, 5, 2)
    with torch.inference_mode():
        expected = model(x)
    path = tmp_path / "state.pth"
    torch.save(model.state_dict(), path)
    restored = build_model(cfg).eval()
    restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
    with torch.inference_mode():
        assert torch.equal(restored(x), expected)


@pytest.mark.parametrize(
    "updates",
    [
        {"L": 0},
        {"H": 1.5},
        {"hidden_size": -1},
        {"num_layers": 0},
        {"representation": "relative"},
        {"output_mode": "ar"},
        {"dropout": float("nan")},
        {"dropout": 1.0},
        {"model_hz": 0},
        {"v4_pixel_unit": 0},
        {"frame_height": float("inf")},
        {"v4_motion_features": "false"},
        {"v4_linear_skip": 1},
    ],
)
def test_invalid_configurations(updates):
    with pytest.raises(ValueError):
        build_model(config(**updates))


def test_unexpected_shape_is_rejected():
    with pytest.raises(ValueError, match="shape"):
        build_model(config())(torch.zeros(2, 4, 2))


def test_existing_factories_are_available():
    old = build_model(
        dict(model="transformer", L=5, H=7, hidden_size=12, num_heads=3, num_layers=1)
    )
    v3 = build_model(
        dict(
            model="motion_query_transformer",
            L=5,
            H=7,
            hidden_size=12,
            num_heads=3,
            num_layers=1,
            v3_knots=3,
        )
    )
    assert isinstance(old, TrajectoryModel)
    assert isinstance(v3, MotionQueryTransformer)
