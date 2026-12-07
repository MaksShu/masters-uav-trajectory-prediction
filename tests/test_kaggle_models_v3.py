import pytest
import torch

from experiments.kaggle.models_v3 import build_model, trajectory_loss


def config(**updates):
    return dict(
        dict(
            model="motion_query_transformer",
            L=8,
            H=7,
            hidden_size=12,
            num_heads=3,
            num_layers=1,
            dropout=0.0,
            v3_knots=3,
        ),
        **updates,
    )


@pytest.mark.parametrize(
    "updates",
    [{}, {"v3_motion_prior": False}, {"v3_knots": 7}, {"model": "anchored_linear"}],
)
def test_shape_translation_equivariance_and_checkpoint(tmp_path, updates):
    cfg = config(**updates)
    model = build_model(cfg).eval()
    # Exercise trained, nonzero weights rather than only the initial baseline.
    if hasattr(model, "residual"):
        torch.nn.init.normal_(model.residual.weight, std=0.03)
    else:
        torch.nn.init.normal_(model.projection.weight, std=0.03)
    x = torch.randn(2, 8, 2) * 0.01 + 0.5
    offset = torch.tensor([0.125, -0.25])
    with torch.inference_mode():
        pred = model(x)
        assert pred.shape == (2, 7, 2) and torch.isfinite(pred).all()
        assert torch.allclose(model(x + offset), pred + offset, atol=2e-6)
    path = tmp_path / "checkpoint.pth"
    torch.save(model.state_dict(), path)
    restored = build_model(cfg).eval()
    restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
    with torch.inference_mode():
        assert torch.equal(restored(x), pred)


def test_motion_expert_continues_constant_velocity_without_future_truth():
    model = build_model(config()).eval()
    with torch.no_grad():
        model.gate.bias.fill_(-80.0)
        model.gate.bias[1] = 80.0  # First linear-velocity expert.
    t = torch.arange(8).float()[None, :, None]
    velocity = torch.tensor([[[0.001, -0.002]]])
    x = 0.5 + t * velocity
    expected = x[:, -1:] + torch.arange(1, 8)[None, :, None] * velocity
    with torch.inference_mode():
        assert torch.allclose(model(x), expected, atol=2e-6)


def test_stationary_history_has_zero_initial_forecast_displacement():
    model = build_model(config()).eval()
    x = torch.full((2, 8, 2), 0.5)
    with torch.inference_mode():
        assert torch.equal(model(x), torch.full((2, 7, 2), 0.5))


def test_interpolation_preserves_constant_knots_and_endpoint():
    model = build_model(config())
    assert torch.allclose(model.interpolation.sum(1), torch.ones(7))
    assert model.interpolation[-1, -1] == 1
    assert torch.equal(
        build_model(config(v3_knots=7)).interpolation[:, 1:], torch.eye(7)
    )


def test_every_learned_path_has_finite_gradient():
    model = build_model(config())
    torch.nn.init.normal_(model.residual.weight, std=0.03)
    x = torch.rand(2, 8, 2, requires_grad=True)
    loss = trajectory_loss(model(x), torch.rand(2, 7, 2), {"loss": "pixel_motion"})
    loss.backward()
    assert torch.isfinite(x.grad).all()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert model.input_proj.weight.grad.abs().sum() > 0
    assert model.queries.grad.abs().sum() > 0


def test_pixel_loss_is_isotropic_and_zero_error_has_finite_gradient():
    cfg = {"loss": "pixel_motion"}
    zero = torch.zeros(2, 7, 2)
    x_error, y_error = zero.clone(), zero.clone()
    x_error[..., 0] = 10 / 1920
    y_error[..., 1] = 10 / 1080
    assert trajectory_loss(x_error, zero, cfg) == pytest.approx(
        float(trajectory_loss(y_error, zero, cfg))
    )
    perfect = zero.clone().requires_grad_()
    loss = trajectory_loss(perfect, zero, cfg)
    loss.backward()
    assert loss == 0 and torch.isfinite(perfect.grad).all()


def test_endpoint_and_late_forecast_error_are_penalized():
    cfg = {"loss": "pixel_motion"}
    truth = torch.zeros(1, 8, 2)
    early, late = truth.clone(), truth.clone()
    early[:, 0, 0] = late[:, -1, 0] = 0.01
    assert trajectory_loss(late, truth, cfg) > trajectory_loss(early, truth, cfg)


@pytest.mark.parametrize(
    "updates",
    [
        {"v3_knots": 8},
        {"v3_knots": 0},
        {"hidden_size": 11},
        {"representation": "relative"},
        {"output_mode": "ar"},
        {"model_hz": 0},
        {"dropout": float("nan")},
        {"v3_motion_prior": "false"},
        {"v3_pixel_unit": -1},
    ],
)
def test_reject_invalid_model_configuration(updates):
    with pytest.raises(ValueError):
        build_model(config(**updates))


@pytest.mark.parametrize("value", [-1, float("nan"), True])
def test_reject_invalid_loss_weights(value):
    with pytest.raises(ValueError):
        trajectory_loss(
            torch.zeros(1, 1, 2),
            torch.zeros(1, 1, 2),
            {"loss": "pixel_motion", "v3_tail_weight": value},
        )
